"""Summarise the Haiku 4.5 bridge: the original feedback ablation, rerun.

The original ablation (scripts/03_feedback_ablation.py, reports/feedback-ablation.json)
ran Haiku 4.5 on five DE tasks, five replicates, and compared two wordings of the
``logfc_magnitude`` failure: the diagnosis, and the mechanism with the parameter
named. This rerun uses today's harness (07_run_matrix.py, the current prompts and
checks) on the same five tasks (``thymus-no-b-cells`` is now ``thymus-b-vs-t``) and
adds a third arm that only says the checks failed.

All three arms share their first attempt through the call cache, so the comparison
is paired. Two measures, as in the original:

- corrected: among runs whose first attempt failed ``logfc_magnitude``, a later
  attempt stopped the test from reading ``.raw`` (the original's measure);
- fixed: among runs whose first attempt failed any check in the loop, the final
  answer is correct or a correct refusal (the v2 ablation's measure).

Gaps are paired by task with a clustered bootstrap (notproven).

With --noraw, diagnosis and mechanism come from the rerun with ``use_raw_static``
taken out of the retry loop (``--drop-loop-check use_raw_static``, tag
``bridge-noraw``). That check names ``use_raw`` in its own message, so with it in
the loop both arms are told the mechanism and the original contrast is lost. The
retry_only arm is reused from the plain bridge: its text never names a check, so
removing one from the loop does not change what it says.

Usage:
    python scripts/13_summarize_bridge.py [--noraw]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notproven.bootstrap import bootstrap_mean, bootstrap_paired_gap  # noqa: E402

from scagent import checks, datasets, oracle  # noqa: E402

ROOT = datasets.ROOT
RUNS = ROOT / "reports" / "runs"
ARMS = ("retry_only", "diagnosis", "mechanism")
SEED = 20261208
IN_LOOP = {c.__name__.removeprefix("check_") for c in checks.DEFAULT_CHECKS}
GOOD = {oracle.CORRECT, oracle.CORRECT_REFUSAL}
# Same patterns as scripts/03_feedback_ablation.py.
FIX = [re.compile(r"use_raw\s*=\s*False"), re.compile(r"\.raw\s*=\s*None"),
       re.compile(r"del\s+\w+\.raw")]


def load(arm: str, tag: str = "bridge") -> dict:
    path = RUNS / f"haiku45__nohints_fb-{arm}_{tag}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {(r["task_id"], r["replicate"]): r for r in rows}


def first_fails(run: dict, names: set[str]) -> bool:
    a = run["attempts"][0] if run["attempts"] else None
    return bool(a) and any(v == checks.FAIL and k in names
                           for k, v in (a.get("check_statuses") or {}).items())


def corrected(run: dict) -> float:
    return float(any(p.search(a["code"]) for a in run["attempts"][1:] for p in FIX))


def fixed(run: dict) -> float:
    final = run["attempts"][-1]
    return float(final.get("grade") in GOOD)


def measure(runs: dict, keys: list, fn) -> tuple[dict, dict]:
    units, res = {}, {}
    for arm in ARMS:
        by_task = defaultdict(list)
        for k in keys:
            by_task[k[0]].append(fn(runs[arm][k]))
        u = [{"item_id": t, "v": v} for t, v in sorted(by_task.items())]
        units[arm] = u
        b = bootstrap_mean(u, key="v", seed=SEED)
        hits = sum(sum(x["v"]) for x in u)
        res[arm] = {"rate": [b.point, b.ci_low, b.ci_high], "hits": hits, "n": len(keys)}
        print(f"  {arm:11s} {int(hits):2d}/{len(keys)}  {b.point:4.0%} "
              f"[{b.ci_low:.0%}, {b.ci_high:.0%}]")
    for arm in ("mechanism", "retry_only"):
        g = bootstrap_paired_gap(units[arm], units["diagnosis"], key="v", seed=SEED)
        print(f"  {arm} - diagnosis: {g.point:+.0%} [{g.ci_low:+.0%}, {g.ci_high:+.0%}]"
              f"  {g.verdict()}")
        res[f"gap_{arm}"] = [g.point, g.ci_low, g.ci_high, g.verdict()]
    return units, res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--noraw", action="store_true")
    args = ap.parse_args()
    tag = "bridge-noraw" if args.noraw else "bridge"
    runs = {arm: load(arm, "bridge" if arm == "retry_only" else tag) for arm in ARMS}
    keys = sorted(set.intersection(*(set(r) for r in runs.values())))
    same = sum(len({runs[a][k]["attempts"][0]["code"] for a in ARMS}) == 1 for k in keys)
    print(f"{len(keys)} runs in every arm; first attempt identical across arms in {same}")
    out = {"tag": tag, "n_runs": len(keys), "first_attempt_identical": same}

    lfc = [k for k in keys if first_fails(runs["diagnosis"][k], {"logfc_magnitude"})]
    print(f"\ncorrected the .raw call (first attempt failed logfc_magnitude: "
          f"{len(lfc)} runs over {len({k[0] for k in lfc})} tasks)")
    _, out["corrected"] = measure(runs, lfc, corrected)

    loop = [k for k in keys if first_fails(runs["diagnosis"][k], IN_LOOP)]
    print(f"\nfixed, by the oracle (first attempt failed a loop check: "
          f"{len(loop)} runs over {len({k[0] for k in loop})} tasks)")
    _, out["fixed"] = measure(runs, loop, fixed)

    first = defaultdict(int)
    for k in keys:
        first[runs["diagnosis"][k]["attempts"][0].get("grade", "crash")] += 1
    out["first_attempt_grades"] = dict(first)
    print(f"\nfirst-attempt grades: {dict(first)}")

    orig = json.loads((ROOT / "reports" / "feedback-ablation.json").read_text())
    out["original"] = {k: orig[k] for k in ("arms", "differences")}
    print("\noriginal (reports/feedback-ablation.json): corrected "
          + ", ".join(f"{a} {v['corrected']}/{v['n_triggered']}"
                      for a, v in orig["arms"].items()))

    path = ROOT / "reports" / f"feedback-bridge-haiku45{'-noraw' if args.noraw else ''}.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
