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

Usage: python scripts/03_feedback_ablation.py [--max-attempts 3]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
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


def applied_fix(code: str) -> bool:
    return any(p.search(code) for p in _FIX_PATTERNS)


def triggered_logfc(run) -> bool:
    """Whether this run ever hit the check whose wording is under test.

    Tasks that never trigger it carry no information about the wording, and
    averaging them in would dilute the effect toward zero.
    """
    return any(
        a.check_statuses.get("logfc_magnitude") == checks.FAIL for a in run.attempts
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-attempts", type=int, default=3)
    args = ap.parse_args()

    client = llm.Client()
    arms = {}
    for style in (checks.DIAGNOSIS, checks.MECHANISM):
        print(f"\n{'=' * 66}\nfeedback style: {style}\n{'=' * 66}")
        runs = []
        for task in tasks.TASKS:
            run = agent.solve(
                task, client, max_attempts=args.max_attempts,
                feedback_style=style, verbose=False,
            )
            runs.append(run)
            state = (
                f"solved on {run.attempts_to_solve}" if run.solved
                else f"unsolved after {run.n_attempts}"
            )
            fixed = any(applied_fix(a.code) for a in run.attempts)
            print(f"  {task.id:30s} {state:20s} "
                  f"fix in code: {'yes' if fixed else 'no ':3s}  ${run.cost_usd:.3f}")
        arms[style] = runs
        agent.save_runs(runs, REPORTS / f"runs-feedback-{style}.json")

    summary = _compare(arms)
    print("\n" + summary["text"])
    out = REPORTS / "feedback-ablation.json"
    out.write_text(json.dumps(summary["data"], indent=2) + "\n")
    print(f"\nwrote {out.relative_to(datasets.ROOT)}")
    return 0


def _compare(arms: dict) -> dict:
    lines = ["Only the tasks that actually hit the check carry information:"]
    data = {}
    for style, runs in arms.items():
        relevant = [r for r in runs if triggered_logfc(r)]
        # Did the retry that followed the message change the call? Look only at
        # attempts written after the check first fired.
        fixed_after_feedback = 0
        for r in relevant:
            first_fire = next(
                i for i, a in enumerate(r.attempts)
                if a.check_statuses.get("logfc_magnitude") == checks.FAIL
            )
            later = r.attempts[first_fire + 1:]
            if any(applied_fix(a.code) for a in later):
                fixed_after_feedback += 1
        solved = [r for r in relevant if r.solved]
        data[style] = {
            "n_triggered": len(relevant),
            "n_fixed_after_feedback": fixed_after_feedback,
            "n_solved": len(solved),
            "cost_usd": round(sum(r.cost_usd for r in runs), 4),
            "tasks_triggered": [r.task_id for r in relevant],
        }
        lines.append(
            f"  {style:10s} triggered on {len(relevant)}/{len(runs)} tasks; "
            f"of those, {fixed_after_feedback} produced a corrected call afterwards "
            f"and {len(solved)} ended up passing"
        )
    lines.append(
        "\n'corrected call' means the next script used use_raw=False, set .raw to "
        "None, or deleted it. The model is never told which."
    )
    return {"text": "\n".join(lines), "data": data}


if __name__ == "__main__":
    raise SystemExit(main())
