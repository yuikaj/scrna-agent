"""Run one cell of the model matrix: a model, an arm, a split, some replicates.

One invocation is one (model, hints, exploration, feedback) arm over a set of
tasks. Every run is appended to reports/runs/<model>__<arm>.jsonl as soon as it
finishes, and runs already in the file are skipped, so an interrupted run (a
rate-limit window closing) resumes where it stopped. Spend and call counts go to
the notproven ledger at reports/ledger.jsonl.

Always run with --estimate first: it prints how many model calls the arm can
make at most, without making any.

Usage:
    python scripts/07_run_matrix.py --model opus --split dev --replicates 1 --estimate
    python scripts/07_run_matrix.py --model opus --split dev --replicates 1
    python scripts/07_run_matrix.py --model sonnet --hints --replicates 5
    python scripts/07_run_matrix.py --model opus --explore 3 --family T3

Replicates follow a schedule by default. The pilot found no silent errors on the
mechanical traps (T1 to T3, and their controls, which defuse T1 to T3) in any
model, so those families are capped at REPLICATE_CAP replicates and the budget
goes to the design traps (T4 to T7, T9), which run the full --replicates.
--uniform runs every task the full number.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notproven import ledger  # noqa: E402

from scagent import agent, checks, datasets, feedback_wording, llm, tasks  # noqa: E402

REPORTS = datasets.ROOT / "reports"
RUNS = REPORTS / "runs"
LEDGER = REPORTS / "ledger.jsonl"
SPLIT = REPORTS / "split.json"
WORKDIRS = datasets.ROOT / ".runs" / "matrix"

MODELS = {
    "haiku45": "claude-haiku-4-5-20251001",
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
}


#: Replicate caps by family, decided from the dev pilot (docs/trap-catalog.md §11).
REPLICATE_CAP = {"T1": 2, "T2": 2, "T3": 2}


def replicates_for(task, args) -> int:
    if args.uniform:
        return args.replicates
    return min(args.replicates, REPLICATE_CAP.get(task.family, args.replicates))


def frozen_matches() -> bool:
    """Whether checks.py and oracle.py are byte-identical to the frozen ones."""
    import hashlib

    frozen = json.loads(SPLIT.read_text()).get("thresholds_frozen")
    if not frozen:
        return False
    here = datasets.ROOT / "scagent"
    return (hashlib.sha256((here / "checks.py").read_bytes()).hexdigest()
            == frozen["checks_sha256"]
            and hashlib.sha256((here / "oracle.py").read_bytes()).hexdigest()
            == frozen["oracle_sha256"])


def select_tasks(args) -> list:
    chosen = tasks.TASKS if args.controls else tasks.CORE
    if args.split != "all":
        split = json.loads(SPLIT.read_text())
        ids = set(split[args.split])
        chosen = [t for t in chosen if (t.control_of or t.id) in ids]
    if args.families:
        chosen = [t for t in chosen if t.family in args.families]
    if args.task_ids:
        chosen = [tasks.get(t) for t in args.task_ids]
    return chosen


def arm_name(args) -> str:
    parts = ["hints" if args.hints else "nohints"]
    if args.explore:
        parts.append(f"explore{args.explore}")
    parts.append(f"fb-{args.feedback}" if args.max_attempts > 1 else "first-only")
    if args.tag:
        parts.append(args.tag)
    return "_".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--hints", action="store_true")
    ap.add_argument("--explore", type=int, default=0, metavar="ROUNDS")
    ap.add_argument("--feedback",
                    choices=sorted({checks.DIAGNOSIS, checks.MECHANISM,
                                    *feedback_wording.STYLES}),
                    default=checks.DIAGNOSIS)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--tag", default="",
                    help="appended to the arm name, so a side experiment (e.g. the "
                    "feedback ablation) writes its own file and never adds runs to "
                    "the main matrix's")
    ap.add_argument("--drop-loop-check", action="append", default=[], metavar="NAME",
                    help="take this check out of the retry loop (it is still computed "
                    "and recorded), e.g. use_raw_static to isolate the original "
                    "logfc_magnitude wording ablation; use with --tag")
    ap.add_argument("--replicates", type=int, default=1)
    ap.add_argument("--uniform", action="store_true",
                    help="ignore REPLICATE_CAP and run every task --replicates times")
    ap.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    ap.add_argument("--family", action="append", dest="families")
    ap.add_argument("--task", action="append", dest="task_ids")
    ap.add_argument("--no-controls", dest="controls", action="store_false")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--estimate", action="store_true",
                    help="print the maximum number of model calls and exit")
    args = ap.parse_args()

    if args.split in ("heldout", "all") and not frozen_matches():
        print("held-out tasks run only with the frozen checks.py and oracle.py: "
              "reports/split.json has no freeze, or the files changed since it")
        return 1
    names = {c.__name__.removeprefix("check_") for c in checks.DEFAULT_CHECKS}
    unknown = set(args.drop_loop_check) - names
    if unknown:
        print(f"not loop checks: {sorted(unknown)}")
        return 1
    if args.drop_loop_check and not args.tag:
        print("--drop-loop-check changes the arm; give it its own --tag")
        return 1
    in_loop = [c for c in checks.DEFAULT_CHECKS
               if c.__name__.removeprefix("check_") not in args.drop_loop_check]
    chosen = select_tasks(args)
    arm = arm_name(args)
    out = RUNS / f"{args.model}__{arm}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task_id"], r["replicate"]))
    jobs = [(t, r) for r in range(args.replicates) for t in chosen
            if r < replicates_for(t, args) and (t.id, r) not in done]

    per_run = args.max_attempts + args.explore
    print(f"model {MODELS[args.model]}  arm {arm}  tasks {len(chosen)}  "
          f"replicates {args.replicates}")
    print(f"runs to do {len(jobs)} (already done {len(done)}); at most {per_run} calls "
          f"each, so at most {len(jobs) * per_run} model calls")
    if args.estimate or not jobs:
        return 0

    client = llm.Client(llm.LLMConfig(model=MODELS[args.model]))
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    totals = {"cost": 0.0, "calls": 0, "cached": 0, "in": 0, "out": 0,
              "cache_read": 0, "cache_write": 0}

    def one(job):
        task, rep = job
        return agent.solve(
            task, client, max_attempts=args.max_attempts, hints=args.hints,
            feedback_style=args.feedback, replicate=rep, explore_rounds=args.explore,
            workdir_root=WORKDIRS / args.model / arm, checks_in_loop=in_loop,
        )

    with ThreadPoolExecutor(args.workers) as pool, out.open("a") as fh:
        for run in pool.map(one, jobs):
            fh.write(json.dumps(run.to_dict()) + "\n")
            fh.flush()
            entries = [(a.cached, a.cost_usd, a.usage) for a in run.attempts] + [
                (e["cached"], e["cost_usd"], e.get("usage")) for e in run.exploration]
            for cached, cost, usage in entries:
                totals["calls"] += 1
                totals["cached"] += bool(cached)
                totals["cost"] += cost if not cached else 0.0
                if usage and not cached:
                    totals["in"] += usage.get("input_tokens", 0)
                    totals["out"] += usage.get("output_tokens", 0)
                    totals["cache_read"] += usage.get("cache_read_input_tokens", 0)
                    totals["cache_write"] += usage.get("cache_creation_input_tokens", 0)
            grades = " ".join(a.grade or "-" for a in run.attempts)
            print(f"  r{run.replicate} {run.task_id:42s} first={run.first_grade:16s} "
                  f"[{grades}]", flush=True)

    ledger.record(
        LEDGER, experiment=f"matrix:{arm}", model=MODELS[args.model],
        cost_usd=totals["cost"], n_calls=totals["calls"], n_cached=totals["cached"],
        note="cost_usd is the CLI's list-price figure; calls bill to the subscription",
        input_tokens=totals["in"], output_tokens=totals["out"],
        cache_read_tokens=totals["cache_read"], cache_write_tokens=totals["cache_write"],
        n_runs=len(jobs), split=args.split, wall_s=round(time.time() - t0),
    )
    print(f"\n{totals['calls']} calls ({totals['cached']} cached), "
          f"{totals['in'] + totals['cache_read'] + totals['cache_write']:,} input and "
          f"{totals['out']:,} output tokens, ${totals['cost']:.2f} at list price, "
          f"{time.time() - t0:.0f}s")
    print(f"appended to {out.relative_to(datasets.ROOT)}; ledger {LEDGER.relative_to(datasets.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
