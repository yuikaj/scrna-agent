"""Compute the reference answer for every core task and check the hand-written parts.

Large per-gene tables go to .cache/references (rebuildable, not committed); the
summary that a reader needs goes to reports/references.json (committed).

Two kinds of number in tasks.py are written by hand, the expected count of mice
per group and the accepted group sizes. This script recomputes the first from
the data and refuses to finish if they disagree, so the oracle can never grade
against a count nobody re-derived.

Usage: python scripts/05_build_references.py [task_id ...]
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import reference, tasks  # noqa: E402

warnings.filterwarnings("ignore")


def main(argv: list[str]) -> int:
    selected = [tasks.get(t) for t in argv[1:]] or tasks.CORE
    summary = (
        json.loads(reference.SUMMARY_PATH.read_text())
        if reference.SUMMARY_PATH.exists() else {}
    )
    problems = []
    for task in selected:
        t0 = time.time()
        ref = reference.build(task)
        reference.save(task.id, ref)
        summary[task.id] = reference.public_summary(ref)
        line = f"  {task.id:40s} {task.kind:12s} {time.time() - t0:5.1f}s"
        if task.kind == "condition_de":
            got = ref["mice_with_min_cells"]
            expected = task.spec.get("expected_units") or {}
            line += f"  mice {ref['mice_per_level']} (>= {reference.MIN_CELLS_PER_MOUSE} cells: {got})"
            for lv, want in expected.items():
                # An int is the count of mice with enough cells; a [lo, hi] range
                # runs from that count to every distinct mouse in the level.
                lo, hi = (want, want) if isinstance(want, int) else want
                hi_got = got[lv] if isinstance(want, int) else ref["mice_per_level"][lv]
                if (got[lv], hi_got) != (lo, hi):
                    problems.append(
                        f"{task.id}: expected {lv} units {want}, data gives "
                        f"{got[lv]} with >= {reference.MIN_CELLS_PER_MOUSE} cells, "
                        f"{ref['mice_per_level'][lv]} in all"
                    )
            if "n_significant" in ref:
                line += f"  n_sig {ref['n_significant']}/{ref['n_tested']}"
        elif task.kind == "de" and "group_sizes" in ref:
            line += f"  sizes {ref['group_sizes']}  n_sig {ref['n_significant']}  max|lfc| {ref['max_abs_lfc']:.1f}"
        elif task.kind == "gene_query":
            line += f"  {ref['fraction_expressing']:.3f} of {ref['n_cells']}"
        print(line, flush=True)
    reference.SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if problems:
        print("\nhand-written expectations disagree with the data:")
        for p in problems:
            print("  " + p)
        return 1
    print(f"\nwrote {reference.SUMMARY_PATH.relative_to(reference.datasets.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
