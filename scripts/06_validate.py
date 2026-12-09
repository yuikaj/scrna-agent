"""Validate the oracle and measure every check, with no model involved.

For every task, run each hand-written variant from ``scagent/variants.py`` in the
sandbox, grade it with the oracle, and put every check to it. Two results:

1. **Oracle validation.** Each variant declares the category it must receive.
   Any mismatch is a defect in the oracle (or the variant) and is printed; the
   script exits non-zero, because no model output may be graded by an oracle
   that cannot separate the hand-made right and wrong answers.

2. **Synthetic check matrix.** For each check and each trap family: how often
   it fails on trap variants (detection) and on correct variants and controls
   (false alarm). Written to reports/check-matrix-synthetic.json. This is the
   prototype's 01_pitfall_ablation.py generalised to the whole catalogue.

Usage:
    python scripts/06_validate.py [--workers 3] [--task ID ...] [--family T1 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import checks, datasets, oracle, sandbox, tasks, variants  # noqa: E402

REPORTS = datasets.ROOT / "reports"
WORKDIRS = datasets.ROOT / ".runs" / "validate"


def run_one(task, variant):
    workdir = WORKDIRS / f"{task.id}--{variant.name}"
    t0 = time.time()
    run = sandbox.run(variant.code, workdir=workdir)
    row = {
        "task_id": task.id,
        "family": task.family,
        "control": task.is_control,
        "variant": variant.name,
        "expect": variant.expect,
        "outcome": run.outcome,
        "seconds": round(time.time() - t0, 1),
    }
    if not run.ok:
        row["category"] = "crash"
        row["error"] = (run.stderr or "")[-1500:]
        row["satisfied"] = False
        return row
    g = oracle.grade(task, run.result)
    row["category"] = g.category
    row["reasons"] = g.reasons
    row["satisfied"] = variant.satisfied_by(g.category)
    ctx = {**task.context(), "code": variant.code}
    report = checks.run_checks(run.result, ctx, checks=checks.ALL_CHECKS)
    row["checks"] = {c.name: c.status for c in report.results}
    row["check_messages"] = {c.name: c.message for c in report.results if c.failed}
    return row


def matrix(rows: list[dict]) -> dict:
    """Detection on trap variants, false alarms on correct variants and controls."""
    cells: dict = defaultdict(lambda: {"trap_fail": 0, "trap_n": 0, "ok_fail": 0, "ok_n": 0})
    for r in rows:
        if r["category"] == "crash":
            continue
        is_error = r["category"] in oracle.SILENT_ERRORS
        for name, status in r.get("checks", {}).items():
            c = cells[(name, r["family"])]
            if is_error:
                c["trap_n"] += 1
                c["trap_fail"] += status == checks.FAIL
            else:
                c["ok_n"] += 1
                c["ok_fail"] += status == checks.FAIL
    out = defaultdict(dict)
    for (name, fam), c in sorted(cells.items()):
        out[name][fam] = c
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--task", action="append", dest="task_ids")
    ap.add_argument("--family", action="append", dest="families")
    args = ap.parse_args()

    selected = [tasks.get(t) for t in args.task_ids] if args.task_ids else tasks.TASKS
    if args.families:
        selected = [t for t in selected if t.family in args.families]
    jobs = [(t, v) for t in selected for v in variants.for_task(t)]
    print(f"{len(jobs)} variant runs over {len(selected)} tasks, {args.workers} workers\n")

    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(lambda tv: run_one(*tv), jobs):
            mark = "ok " if row["satisfied"] else "BAD"
            print(f"  {mark} {row['task_id']:42s} {row['variant']:30s} -> "
                  f"{row['category']:16s} {row['seconds']:5.1f}s", flush=True)
            if not row["satisfied"]:
                detail = row.get("reasons") or [row.get("error", "")[-300:]]
                print(f"        expected {row['expect']}: {detail}")
            rows.append(row)

    out = REPORTS / "validation.json"
    previous = json.loads(out.read_text())["rows"] if out.exists() and (args.task_ids or args.families) else []
    keep = {(r["task_id"], r["variant"]) for r in rows}
    merged = [r for r in previous if (r["task_id"], r["variant"]) not in keep] + rows
    merged.sort(key=lambda r: (r["task_id"], r["variant"]))
    out.write_text(json.dumps({"rows": merged}, indent=1) + "\n")
    (REPORTS / "check-matrix-synthetic.json").write_text(
        json.dumps(matrix(merged), indent=1, sort_keys=True) + "\n")

    bad = [r for r in merged if not r["satisfied"]]
    print(f"\n{len(merged) - len(bad)}/{len(merged)} variants graded as declared")
    print(f"wrote {out.relative_to(datasets.ROOT)} and reports/check-matrix-synthetic.json")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
