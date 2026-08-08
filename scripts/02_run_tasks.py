"""Run the agent over the task set and record every attempt.

What this measures is not "can a model write scanpy code". It is how often the
first attempt is wrong in a way that matters, and whether the checks turn those
attempts into corrections. So the per-attempt record is the output, and the
success rate is a summary of it rather than the point.

``--hints`` switches the schema card to the version that names this schema's
traps outright. Running both regimes over the same tasks separates two questions
that are easy to conflate: how often the model errs when nothing warns it, and
how much of that a warning removes. Neither number means much without the other.

Usage:
    python scripts/02_run_tasks.py [--hints] [--max-attempts 3] [--task ID]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import agent, datasets, llm, tasks  # noqa: E402

REPORTS = datasets.ROOT / "reports"
WORKDIRS = datasets.ROOT / ".runs"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hints", action="store_true",
                    help="tell the model about this schema's traps up front")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--task", action="append", dest="task_ids",
                    help="run only these task ids (repeatable)")
    args = ap.parse_args()

    selected = (
        [tasks.get(t) for t in args.task_ids] if args.task_ids else tasks.TASKS
    )
    regime = "hints" if args.hints else "no-hints"
    client = llm.Client()
    print(f"regime: {regime}   tasks: {len(selected)}   "
          f"max attempts: {args.max_attempts}\n")

    runs = []
    for task in selected:
        print(f"{task.id} ({task.dataset})"
              + ("  [unanswerable]" if task.unanswerable else ""))
        run = agent.solve(
            task,
            client,
            max_attempts=args.max_attempts,
            hints=args.hints,
            workdir_root=WORKDIRS / regime,
            verbose=True,
        )
        runs.append(run)
        verdict = (
            f"solved on attempt {run.attempts_to_solve}"
            if run.solved
            else f"unsolved after {run.n_attempts}"
        )
        print(f"    -> {verdict}   ${run.cost_usd:.4f}\n")

    _summarise(runs, regime)
    out = REPORTS / f"runs-{regime}.json"
    agent.save_runs(runs, out)
    print(f"\nwrote {out.relative_to(datasets.ROOT)}")
    return 0


def _summarise(runs: list, regime: str) -> None:
    solved = [r for r in runs if r.solved]
    first_try = [r for r in solved if r.attempts_to_solve == 1]
    print("=" * 62)
    print(f"regime {regime}: {len(solved)}/{len(runs)} solved, "
          f"{len(first_try)} of them on the first attempt, "
          f"${sum(r.cost_usd for r in runs):.3f} total")

    # Which checks did the work. A check that never fires on real output is not
    # earning its place, whatever the ablation says it could catch in principle.
    fired: dict[str, int] = {}
    for run in runs:
        for attempt in run.attempts:
            for name, status in attempt.check_statuses.items():
                if status == "fail":
                    fired[name] = fired.get(name, 0) + 1
    if fired:
        print("\nchecks that failed at least once, by count:")
        for name, n in sorted(fired.items(), key=lambda kv: -kv[1]):
            print(f"  {n:3d}  {name}")
    else:
        print("\nno check ever failed on real output.")

    stuck = [r for r in runs if not r.solved]
    if stuck:
        print("\nunsolved:")
        for r in stuck:
            last = r.attempts[-1] if r.attempts else None
            reason = (last.failure.splitlines()[0] if last and last.failure
                      else "no attempts recorded")
            print(f"  {r.task_id}: {reason[:90]}")


if __name__ == "__main__":
    raise SystemExit(main())
