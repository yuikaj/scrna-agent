"""Re-run the checks on saved model outputs, without calling a model.

Each attempt keeps the code and result.json it produced, which is everything a
check reads. When a check changes during tuning on the dev split, this puts
the new version to the same outputs, so detection and false-alarm rates are
measured on real model output rather than on the hand-written variants alone.
The statuses recorded at run time are kept as ``check_statuses_at_run`` the
first time they are overwritten. The retry loop already ran with the old
checks; this changes what is measured, not what the model was told.

Usage:
    python scripts/11_recheck.py reports/runs/*.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import checks, tasks  # noqa: E402


def main(paths: list[str]) -> int:
    for path in map(Path, paths):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        n = 0
        for r in rows:
            task = tasks.get(r["task_id"])
            for a in r["attempts"]:
                if a.get("result") is None:
                    continue
                ctx = {**task.context(), "code": a.get("code") or ""}
                report = checks.run_checks(a["result"], ctx, checks=checks.ALL_CHECKS)
                a.setdefault("check_statuses_at_run", a.get("check_statuses"))
                a["check_statuses"] = {c.name: c.status for c in report.results}
                n += 1
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{path.name}: rechecked {n} attempts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
