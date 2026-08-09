"""Does naming the mechanism in a failure message fix more analyses than naming
the diagnosis?

The loop's first version told the model that its fold changes implied the test
"was almost certainly run on raw counts rather than normalized values". That is
true, and on the liver task it did not work: the model responded competently,
copying ``.raw.X`` into ``.X`` and running ``normalize_total`` and ``log1p``, and
the fold change came back 301, identical to the digit. The pipeline it built was
correct. The test never looked at it, because ``rank_genes_groups`` still
defaulted to ``use_raw=True``. The message named the symptom's apparent cause
while the defect sat in a default argument.

So the two arms differ in exactly one string: the diagnosis, or the mechanism
spelled out including the parameter name. Everything else, prompts, task set,
attempt budget, model, is identical, and the first attempt of each task is
literally the same call in both arms, served from cache. Any difference in
outcome is attributable to the wording alone.

Two things are measured, not one. Whether the run ended up passing is the outcome
of interest but it is confounded by unrelated crashes, so the direct measure is
whether the next script the model wrote actually stopped the call from reading
``.raw``. A wording can teach the fix and still leave the run failing for some
other reason, and that is worth seeing separately.

**Replicates are the point of this version.** The first pass ran each arm once
over five tasks and produced a one-task difference, which is inside the
run-to-run noise of a stochastic model and supports nothing. Each arm now runs
several independent replicates, and the difference is reported with a bootstrap
interval resampled over *tasks*, not over chains: the five tasks are the sample
being generalised from, and their replicates are repeated measures of the same
task rather than independent evidence. Resampling chains would treat five tasks
as twenty-five and shrink the interval to a width the design cannot support.

Usage:
    python scripts/03_feedback_ablation.py [--replicates 5] [--workers 2]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import agent, checks, datasets, llm, tasks  # noqa: E402

REPORTS = datasets.ROOT / "reports"

#: Ways of stopping the call from reading .raw. Any one of them is the fix; the
#: model is never told which to use, so all three have to count.
_FIX_PATTERNS = [
    re.compile(r"use_raw\s*=\s*False"),
    re.compile(r"\.raw\s*=\s*None"),
    re.compile(r"del\s+\w+\.raw"),
]

#: Fixed so the interval is reproducible. Resampling is over tasks; see module
#: docstring for why not over chains.
BOOTSTRAP_SEED = 20260808
BOOTSTRAP_ROUNDS = 10000


def applied_fix(code: str) -> bool:
    return any(p.search(code) for p in _FIX_PATTERNS)


def summarise_chain(run) -> dict:
    """Reduce one retry chain to the three facts the comparison needs."""
    fired = [
        i for i, a in enumerate(run.attempts)
        if a.check_statuses.get("logfc_magnitude") == checks.FAIL
    ]
    triggered = bool(fired)
    corrected = False
    if triggered:
        # Only attempts written *after* the message can have responded to it.
        corrected = any(applied_fix(a.code) for a in run.attempts[fired[0] + 1:])
    return {
        "task_id": run.task_id,
        "replicate": run.replicate,
        "triggered": triggered,
        "corrected": corrected,
        "solved": run.solved,
        "attempts": run.n_attempts,
        "cost_usd": run.cost_usd,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2,
                    help="concurrent chains; each sandbox run peaks near 1.7 GB")
    args = ap.parse_args()

    client = llm.Client()
    jobs = [
        (style, task, rep)
        for style in (checks.DIAGNOSIS, checks.MECHANISM)
        for rep in range(args.replicates)
        for task in tasks.TASKS
    ]
    print(f"{len(jobs)} chains: 2 arms x {args.replicates} replicates x "
          f"{len(tasks.TASKS)} tasks, {args.workers} at a time\n", flush=True)

    def run_one(job):
        style, task, rep = job
        run = agent.solve(
            task, client, max_attempts=args.max_attempts,
            feedback_style=style, replicate=rep,
        )
        row = summarise_chain(run)
        row["style"] = style
        print(f"  {style:10s} r{rep} {task.id:30s} "
              f"{'solved' if run.solved else 'unsolved':9s} "
              f"trig={'y' if row['triggered'] else 'n'} "
              f"fix={'y' if row['corrected'] else 'n'} "
              f"${run.cost_usd:.3f}", flush=True)
        return run, row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_one, jobs))

    rows = [row for _, row in results]
    for style in (checks.DIAGNOSIS, checks.MECHANISM):
        agent.save_runs(
            [run for run, row in results if row["style"] == style],
            REPORTS / f"runs-feedback-{style}.json",
        )

    summary = _compare(rows)
    print("\n" + summary["text"])
    out = REPORTS / "feedback-ablation.json"
    out.write_text(json.dumps({"rows": rows, **summary["data"]}, indent=2) + "\n")
    print(f"\nwrote {out.relative_to(datasets.ROOT)}")
    return 0


def _rate(rows: list[dict], key: str) -> tuple[int, int]:
    """Numerator and denominator of ``key`` among the chains that triggered."""
    fired = [r for r in rows if r["triggered"]]
    return sum(1 for r in fired if r[key]), len(fired)


def _bootstrap_difference(rows: list[dict], key: str) -> tuple[float, float, float]:
    """Point estimate and 95% interval for mechanism minus diagnosis.

    Resamples tasks, carrying all of a task's replicates with it, because the
    replicates are repeated measures of one task and not independent evidence
    about the next task.
    """
    task_ids = sorted({r["task_id"] for r in rows})
    by_task: dict[str, list[dict]] = {t: [] for t in task_ids}
    for r in rows:
        by_task[r["task_id"]].append(r)

    def diff(sample_tasks: list[str]) -> float | None:
        sampled = [r for t in sample_tasks for r in by_task[t]]
        rates = {}
        for style in (checks.DIAGNOSIS, checks.MECHANISM):
            num, den = _rate([r for r in sampled if r["style"] == style], key)
            if den == 0:
                return None
            rates[style] = num / den
        return rates[checks.MECHANISM] - rates[checks.DIAGNOSIS]

    point = diff(task_ids)
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_ROUNDS):
        resampled = [rng.choice(task_ids) for _ in task_ids]
        d = diff(resampled)
        if d is not None:
            draws.append(d)
    draws.sort()
    lo = draws[int(0.025 * len(draws))]
    hi = draws[int(0.975 * len(draws)) - 1]
    return point, lo, hi


def _compare(rows: list[dict]) -> dict:
    lines = ["Chains that hit the check are the only ones carrying information."]
    data: dict = {"arms": {}, "differences": {}}
    for style in (checks.DIAGNOSIS, checks.MECHANISM):
        arm = [r for r in rows if r["style"] == style]
        c_num, den = _rate(arm, "corrected")
        s_num, _ = _rate(arm, "solved")
        data["arms"][style] = {
            "n_chains": len(arm),
            "n_triggered": den,
            "corrected": c_num,
            "solved": s_num,
            "corrected_rate": round(c_num / den, 4) if den else None,
            "solved_rate": round(s_num / den, 4) if den else None,
            "cost_usd": round(sum(r["cost_usd"] for r in arm), 4),
        }
        rate = f"{c_num}/{den}" if den else "0/0"
        lines.append(
            f"  {style:10s} triggered on {den} of {len(arm)} chains; "
            f"corrected the call {rate}, ended up passing {s_num}/{den}"
        )

    for key, label in [("corrected", "corrected the call"), ("solved", "passed")]:
        point, lo, hi = _bootstrap_difference(rows, key)
        data["differences"][key] = {
            "mechanism_minus_diagnosis": round(point, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }
        crosses = lo <= 0 <= hi
        lines.append(
            f"\n{label}: mechanism minus diagnosis = {point:+.0%} "
            f"(95% CI {lo:+.0%} to {hi:+.0%}, bootstrap over tasks)"
            + ("\n  The interval contains zero, so this design does not "
               "establish an effect." if crosses else
               "\n  The interval excludes zero.")
        )
    return {"text": "\n".join(lines), "data": data}


if __name__ == "__main__":
    raise SystemExit(main())
