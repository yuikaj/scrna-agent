"""Choose which saved analyses are reviewed, and freeze the held-out design.

Recounts the errors, the correct runs and the check results from reports/runs,
then writes reports/review/sample-<name>.json. The pilot takes ten dev runs.
The held-out sample takes every error and as many correct runs, stratified by
task and author, with weights back to all correct runs.

Usage:
    python scripts/15_review_sample.py --counts            # recount only
    python scripts/15_review_sample.py --pilot             # --pilot2: ten other runs
    python scripts/15_review_sample.py --heldout
    python scripts/15_review_sample.py --freeze            # after the plan is approved
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import review, review_metrics as rm  # noqa: E402


def counts(split: str) -> dict:
    items = review.load_items(split)
    err = [i for i in items if i["error"]]
    ok = [i for i in items if not i["error"]]
    per_task = Counter(i["base_task"] for i in err)
    miss = Counter(i["base_task"] for i in err if not i["flagged_by_checks"])
    sample = review.matched_sample(items)
    drawn = [i for i in sample if not i["error"]]
    need = Counter((i["base_task"], i["author"]) for i in err)
    have = Counter((i["base_task"], i["author"]) for i in ok)
    return {
        "errors": len(err), "correct": len(ok),
        "errors_posthoc": sum(i["error_posthoc"] for i in items),
        "caught_by_checks": sum(i["flagged_by_checks"] for i in err),
        "false_alarms_of_checks": sum(i["flagged_by_checks"] for i in ok),
        "missed_by_checks": sum(miss.values()),
        "missed_in_sex_tasks": sum(miss[t] for t in review.SEX_TASKS),
        "tasks_with_errors": len(per_task), "tasks_with_misses": len(miss),
        "effective_tasks_errors": round(rm.effective_tasks(per_task.values()), 1),
        "effective_tasks_misses": round(rm.effective_tasks(miss.values()), 1),
        "effective_tasks_misses_without_sex_tasks": round(rm.effective_tasks(
            n for t, n in miss.items() if t not in review.SEX_TASKS), 1),
        "errors_by_author": Counter(i["author"] for i in err),
        "errors_from_hints_arm": sum(i["hints"] for i in err),
        "errors_that_declined": sum(i["declined"] for i in err),
        "correct_that_declined": sum(i["declined"] for i in ok),
        "matched_on_task_and_author": sum(min(n, have[s]) for s, n in need.items()),
        "correct_runs_in_sample": len(drawn),
        "largest_weight": round(max(i["weight"] for i in drawn), 1),
        "effective_correct_runs": round(
            sum(i["weight"] for i in drawn) ** 2 / sum(i["weight"] ** 2 for i in drawn)),
        "errors_per_task": dict(per_task.most_common()),
        "misses_per_task": dict(miss.most_common()),
    }


def write(name: str, items: list[dict]) -> None:
    review.OUT.mkdir(parents=True, exist_ok=True)
    path = review.OUT / f"sample-{name}.json"
    path.write_text(json.dumps(items, indent=1) + "\n")
    print(f"wrote {path.relative_to(review.datasets.ROOT)}: "
          f"{sum(i['error'] for i in items)} errors, "
          f"{sum(not i['error'] for i in items)} correct")


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for flag in ("counts", "pilot", "pilot2", "heldout", "freeze"):
        g.add_argument(f"--{flag}", action="store_true")
    args = ap.parse_args()

    if args.counts:
        out = {s: counts(s) for s in ("dev", "heldout")}
        review.OUT.mkdir(parents=True, exist_ok=True)
        (review.OUT / "counts.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out, indent=1))
    elif args.pilot or args.pilot2:
        before = (json.loads((review.OUT / "sample-pilot.json").read_text())
                  if args.pilot2 else ())
        items = review.pilot_sample(review.load_items("dev"), used_before=before)
        write("pilot2" if args.pilot2 else "pilot", items)
        for i in items:
            print(f"  {'error  ' if i['error'] else 'correct'} {i['family']} "
                  f"{i['author']:6s} {'hints  ' if i['hints'] else 'nohints'} "
                  f"{i['task_id']}")
    elif args.heldout:
        write("heldout", review.matched_sample(review.load_items("heldout")))
    else:
        now = review.digests()
        missing = sorted(set(review.FROZEN) - set(now))
        if missing:
            print(f"cannot freeze, missing: {missing}")
            return 1
        path = review.OUT / "freeze.json"
        if path.exists():
            print("already frozen")
            return 1
        plan = review.datasets.ROOT / "notes" / "review-plan.md"
        path.write_text(json.dumps({"sha256": now,
                                    "plan_sha256": hashlib.sha256(
                                        plan.read_bytes()).hexdigest(), "reviewers": review.REVIEWERS,
                                    "reason_judge": review.REASON_JUDGE,
                                    "effort": review.EFFORT}, indent=1) + "\n")
        print(f"froze {len(now)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
