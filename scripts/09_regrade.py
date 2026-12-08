"""Regrade saved model runs with the current oracle, without calling a model.

A run is graded when it finishes. When the oracle changes (a defensible design
it did not know, a reference rebuilt), every saved result must be graded again
by the same code, or old and new runs are not comparable. The grade a run was
first given is kept as ``grade_at_run`` the first time it is overwritten.

Usage:
    python scripts/09_regrade.py reports/runs/*.jsonl
    python scripts/09_regrade.py --posthoc reports/runs/*.jsonl

With --posthoc the frozen grade is left alone and the post-hoc oracle
(scagent/oracle_posthoc.py) writes ``grade_posthoc`` next to it, for the
sensitivity analysis.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import oracle, oracle_posthoc, tasks  # noqa: E402


def main(paths: list[str]) -> int:
    posthoc = "--posthoc" in paths
    paths = [p for p in paths if p != "--posthoc"]
    for path in map(Path, paths):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        changed = Counter()
        for r in rows:
            task = tasks.get(r["task_id"])
            for a in r["attempts"]:
                if posthoc:
                    if a.get("result") is None:
                        a["grade_posthoc"], a["grade_posthoc_reasons"] = a.get("grade"), []
                        continue
                    g = oracle_posthoc.grade(task, a["result"])
                    if g.category != a.get("grade"):
                        changed[(a.get("grade"), g.category)] += 1
                    a["grade_posthoc"], a["grade_posthoc_reasons"] = g.category, g.reasons
                    continue
                if a.get("result") is None:
                    continue
                g = oracle.grade(task, a["result"])
                a.setdefault("grade_at_run", a.get("grade"))
                if g.category != a.get("grade"):
                    changed[(a.get("grade"), g.category)] += 1
                a["grade"], a["grade_reasons"] = g.category, g.reasons
            if r["attempts"] and not posthoc:
                r["first_grade"] = r["attempts"][0]["grade"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(path.name, dict(changed) or "no changes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
