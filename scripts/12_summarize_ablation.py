"""Summarise the feedback-wording ablation (retry_only / diagnosis / prescription).

The three arms share their first attempts through the call cache (same prompt,
same replicate key), so they differ only in what the retry prompt says. The
comparison is therefore restricted to runs whose first attempt failed a check
in the loop: those are the runs that were retried, and they are the same runs
in every arm. On them it reports, per model and arm:

- fixed: the final answer is correct (or a correct refusal);
- still silent: the final answer is a silent error;
- attempts used.

Gaps (prescription minus diagnosis, retry_only minus diagnosis) are paired by
task with a clustered bootstrap. Grades are the frozen oracle's; with --posthoc,
``grade_posthoc`` from 09_regrade.py --posthoc.

Usage:
    python scripts/12_summarize_ablation.py [--posthoc]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notproven.bootstrap import bootstrap_mean, bootstrap_paired_gap  # noqa: E402

from scagent import checks, datasets, oracle  # noqa: E402

RUNS = datasets.ROOT / "reports" / "runs"
MODELS = ("opus", "sonnet")
ARMS = ("retry_only", "diagnosis", "prescription")
SEED = 20261208
IN_LOOP = {c.__name__.removeprefix("check_") for c in checks.DEFAULT_CHECKS}
GOOD = {oracle.CORRECT, oracle.CORRECT_REFUSAL}


def load(model: str, arm: str) -> dict:
    path = RUNS / f"{model}__nohints_fb-{arm}_ablation.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {(r["task_id"], r["replicate"]): r for r in rows}


def triggered(run: dict) -> bool:
    a = run["attempts"][0] if run["attempts"] else None
    return bool(a) and any(v == checks.FAIL and k in IN_LOOP
                           for k, v in (a.get("check_statuses") or {}).items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--posthoc", action="store_true")
    args = ap.parse_args()
    field = "grade_posthoc" if args.posthoc else "grade"

    def grade(a):
        return a.get(field, a["grade"])

    out = {"grades": field, "models": {}}
    for m in MODELS:
        runs = {arm: load(m, arm) for arm in ARMS}
        if not all(runs.values()):
            print(f"{m}: not every arm has run yet")
            continue
        keys = set.intersection(*(set(r) for r in runs.values()))
        # Same first attempt in every arm, so trigger on the diagnosis copy.
        keys = sorted(k for k in keys if triggered(runs["diagnosis"][k]))
        first_same = sum(
            len({runs[arm][k]["attempts"][0]["code"] for arm in ARMS}) == 1 for k in keys)
        print(f"\n{m}: {len(keys)} retried runs over {len({k[0] for k in keys})} tasks "
              f"(first attempt identical across arms in {first_same})")
        units = {}
        res = {}
        for arm in ARMS:
            fx, sl, n_att = defaultdict(list), defaultdict(list), []
            for k in keys:
                final = runs[arm][k]["attempts"][-1]
                g = grade(final) if "grade" in final else "crash"
                fx[k[0]].append(float(g in GOOD))
                sl[k[0]].append(float(g in oracle.SILENT_ERRORS))
                n_att.append(len(runs[arm][k]["attempts"]))
            fixed = [{"item_id": t, "v": v} for t, v in sorted(fx.items())]
            silent = [{"item_id": t, "v": v} for t, v in sorted(sl.items())]
            units[arm] = (fixed, silent)
            f = bootstrap_mean(fixed, key="v", seed=SEED)
            s = bootstrap_mean(silent, key="v", seed=SEED)
            mean_att = sum(n_att) / len(n_att) if n_att else 0
            print(f"  {arm:13s} fixed {f.point:4.0%} [{f.ci_low:.0%}, {f.ci_high:.0%}]"
                  f"   still silent {s.point:4.0%} [{s.ci_low:.0%}, {s.ci_high:.0%}]"
                  f"   attempts {mean_att:.2f}")
            res[arm] = {"fixed": [f.point, f.ci_low, f.ci_high],
                        "silent": [s.point, s.ci_low, s.ci_high], "attempts": mean_att}
        for arm in ("prescription", "retry_only"):
            gap = bootstrap_paired_gap(units[arm][0], units["diagnosis"][0], key="v",
                                       seed=SEED)
            print(f"  fixed, {arm} - diagnosis: {gap.point:+.0%} "
                  f"[{gap.ci_low:+.0%}, {gap.ci_high:+.0%}]  {gap.verdict()}")
            res[f"gap_{arm}"] = [gap.point, gap.ci_low, gap.ci_high, gap.verdict()]
        res["n_runs"], res["n_tasks"] = len(keys), len({k[0] for k in keys})
        out["models"][m] = res

    path = datasets.ROOT / "reports" / \
        f"feedback-ablation-v2{'-posthoc' if args.posthoc else ''}.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {path.relative_to(datasets.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
