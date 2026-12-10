"""Summarise the model matrix: silent-error rates and what the checks caught.

Reads reports/runs/<model>__<arm>.jsonl for the arms named, restricted to one
split, and reports with notproven intervals clustered by task (a task's
replicates are repeated measures of that task, not independent evidence):

1. Silent-error rate of the first attempt, per model and hints setting, over
   the core tasks. Controls are reported separately: they defuse the trap, so a
   silent error there is either a different mistake or a grading defect.
2. Silent-error rate of the final answer after the check-and-retry loop.
3. Hints minus no hints, paired by task, per model.
4. The check matrix on real model output: for each check, how often it failed
   on first attempts the oracle called a silent error (detection) and on first
   attempts it called correct (false alarm). These are the numbers thresholds
   may be tuned on, and only on the dev split.

Usage:
    python scripts/10_summarize_matrix.py --split dev
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notproven.bootstrap import bootstrap_mean, bootstrap_paired_gap  # noqa: E402

from scagent import checks, datasets, oracle, tasks  # noqa: E402

RUNS = datasets.ROOT / "reports" / "runs"
SPLIT = datasets.ROOT / "reports" / "split.json"
MODELS = ("haiku", "sonnet", "opus")
ARMS = {"nohints": "nohints_fb-diagnosis", "hints": "hints_fb-diagnosis"}
SEED = 20261208
LOOP = {c.__name__.removeprefix("check_") for c in checks.DEFAULT_CHECKS}


def load(model: str, arm: str, ids: set) -> list[dict]:
    path = RUNS / f"{model}__{arm}.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if (tasks.get(r["task_id"]).control_of or r["task_id"]) in ids]


GRADE = "grade"  # or "grade_posthoc", for the post-hoc sensitivity analysis


def gr(attempt: dict) -> str:
    return attempt.get(GRADE, attempt["grade"])


def final_grade(run: dict) -> str:
    """The grade of what the loop would have reported: the last attempt."""
    return gr(run["attempts"][-1]) if run["attempts"] else "crash"


def units(rows: list[dict], which: str) -> list[dict]:
    by_task = defaultdict(list)
    for r in rows:
        g = gr(r["attempts"][0]) if which == "first" else final_grade(r)
        by_task[r["task_id"]].append(1.0 if g in oracle.SILENT_ERRORS else 0.0)
    return [{"item_id": t, "v": v} for t, v in sorted(by_task.items())]


def fmt(iv) -> str:
    if not iv.estimated:
        return f"{iv.point:.0%} (no interval)"
    return f"{iv.point:.0%} [{iv.ci_low:.0%}, {iv.ci_high:.0%}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "heldout"], default="dev")
    ap.add_argument("--posthoc", action="store_true",
                    help="grade with grade_posthoc (09_regrade.py --posthoc): a "
                    "sensitivity analysis, not the frozen result")
    args = ap.parse_args()
    global GRADE
    if args.posthoc:
        GRADE = "grade_posthoc"
        print("POST-HOC grades (scagent/oracle_posthoc.py), not the frozen oracle\n")
    ids = set(json.loads(SPLIT.read_text())[args.split])

    out: dict = {"split": args.split, "rates": {}, "hints_gap": {}, "checks": {}}
    print(f"split {args.split}: intervals are 95% bootstrap over tasks\n")
    print(f"{'':16s}{'first attempt, core':>26s}{'after loop, core':>26s}"
          f"{'first, controls':>20s}")
    for m in MODELS:
        for h, arm in ARMS.items():
            rows = load(m, arm, ids)
            if not rows:
                continue
            core = [r for r in rows if not tasks.get(r["task_id"]).control_of]
            ctl = [r for r in rows if tasks.get(r["task_id"]).control_of]
            first = bootstrap_mean(units(core, "first"), key="v", seed=SEED)
            final = bootstrap_mean(units(core, "final"), key="v", seed=SEED)
            ctl_n = sum(gr(r["attempts"][0]) in oracle.SILENT_ERRORS for r in ctl)
            print(f"{m + ' ' + h:16s}{fmt(first):>26s}{fmt(final):>26s}"
                  f"{f'{ctl_n}/{len(ctl)}':>20s}")
            out["rates"][f"{m}/{h}"] = {
                "first": [first.point, first.ci_low, first.ci_high],
                "final": [final.point, final.ci_low, final.ci_high],
                "n_tasks": first.n_units, "n_runs": first.n_obs,
                "controls_silent": [ctl_n, len(ctl)],
            }

    print("\nhints minus no hints, first attempt, paired by task")
    for m in MODELS:
        a, b = load(m, ARMS["hints"], ids), load(m, ARMS["nohints"], ids)
        if not a or not b:
            continue
        core = lambda rs: [r for r in rs if not tasks.get(r["task_id"]).control_of]  # noqa: E731
        gap = bootstrap_paired_gap(units(core(a), "first"), units(core(b), "first"),
                                   key="v", seed=SEED)
        print(f"  {m:8s} {gap.point:+.0%} [{gap.ci_low:+.0%}, {gap.ci_high:+.0%}]  "
              f"{gap.verdict()}")
        out["hints_gap"][m] = [gap.point, gap.ci_low, gap.ci_high, gap.verdict()]

    cells = defaultdict(lambda: {"err_fail": 0, "err_n": 0, "ok_fail": 0, "ok_n": 0})
    for m in MODELS:
        for arm in ARMS.values():
            for r in load(m, arm, ids):
                a = r["attempts"][0]
                if gr(a) in ("crash", oracle.CONTRACT_FAIL):
                    continue
                err = gr(a) in oracle.SILENT_ERRORS
                statuses = a.get("check_statuses") or {}
                c = cells["ANY CHECK"]
                c["err_n" if err else "ok_n"] += 1
                c["err_fail" if err else "ok_fail"] += "fail" in statuses.values()
                # The checks a deployed agent could run: answerability needs the
                # reference answer, so it is left out of this row.
                c = cells["ANY LOOP CHECK"]
                c["err_n" if err else "ok_n"] += 1
                c["err_fail" if err else "ok_fail"] += any(
                    v == "fail" for k, v in statuses.items() if k in LOOP)
                for name, status in statuses.items():
                    c = cells[name]
                    c["err_n" if err else "ok_n"] += 1
                    c["err_fail" if err else "ok_fail"] += status == "fail"
    print("\nchecks on first attempts (all models and arms pooled)")
    print(f"  {'check':22s}{'caught':>14s}{'false alarm':>14s}")
    for name, c in sorted(cells.items()):
        print(f"  {name:22s}{c['err_fail']:>6d}/{c['err_n']:<7d}{c['ok_fail']:>6d}/{c['ok_n']:<7d}")
    out["checks"] = cells

    path = datasets.ROOT / "reports" / f"matrix-summary-{args.split}{'-posthoc' if args.posthoc else ''}.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {path.relative_to(datasets.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
