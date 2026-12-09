"""Summarise the exploration arm against the one-shot main matrix (docs §18).

Each exploration run (Opus, no hints, ``--explore 3``) is paired with the run of
the same task and replicate in ``opus__nohints_fb-diagnosis.jsonl``. Measures:

- first attempt silent-error rate (the script written after exploring), core tasks;
- silent-error rate after the retry loop, core tasks;
- silent errors on the controls (any of them is a false refusal or fabrication);
- exploration rounds actually used;
- a keyword proxy for "saw the trap and answered anyway": a silent first attempt
  whose explanation names a confound, sorting, enrichment or pooling. It is a
  proxy, read examples before quoting it.

Gaps (explore minus one-shot) are paired by task with a clustered bootstrap.
With --posthoc, ``grade_posthoc`` (09_regrade.py --posthoc) is used where present.

Usage:
    python scripts/14_summarize_explore.py [--posthoc]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notproven.bootstrap import bootstrap_mean, bootstrap_paired_gap  # noqa: E402

from scagent import datasets, oracle, tasks  # noqa: E402

ROOT = datasets.ROOT
RUNS = ROOT / "reports" / "runs"
SEED = 20261208
SAW = re.compile(r"confound|sort|FACS|enrich|pooled|collinear|aliased|only one|"
                 r"single (mouse|donor)|cannot separate", re.I)


def load(name: str) -> dict:
    rows = [json.loads(line) for line in (RUNS / name).read_text().splitlines()]
    return {(r["task_id"], r["replicate"]): r for r in rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--posthoc", action="store_true")
    args = ap.parse_args()
    field = "grade_posthoc" if args.posthoc else "grade"

    def g(a: dict) -> str:
        return a.get(field, a.get("grade", "crash"))

    exp = load("opus__nohints_explore3_fb-diagnosis.jsonl")
    one = load("opus__nohints_fb-diagnosis.jsonl")
    keys = sorted(k for k in exp if k in one)
    missing = sorted(k for k in exp if k not in one)
    fam = {t.id: t.family for t in tasks.TASKS}
    is_ctl = {t.id: bool(t.control_of) for t in tasks.TASKS}
    core = [k for k in keys if not is_ctl[k[0]]]
    ctl = [k for k in keys if is_ctl[k[0]]]
    print(f"{len(keys)} paired runs ({len(core)} core over {len({k[0] for k in core})} "
          f"tasks, {len(ctl)} control); unpaired {len(missing)}; grades: {field}")
    out: dict = {"grades": field, "n_core": len(core), "n_control": len(ctl)}

    def units(ks, runs, which):
        by = defaultdict(list)
        for k in ks:
            att = runs[k]["attempts"]
            a = att[0] if which == "first" else att[-1]
            by[k[0]].append(float(bool(att) and g(a) in oracle.SILENT_ERRORS))
        return [{"item_id": t, "v": v} for t, v in sorted(by.items())]

    for which in ("first", "final"):
        ue, uo = units(core, exp, which), units(core, one, which)
        be = bootstrap_mean(ue, key="v", seed=SEED)
        bo = bootstrap_mean(uo, key="v", seed=SEED)
        gap = bootstrap_paired_gap(ue, uo, key="v", seed=SEED)
        print(f"\n{which} attempt, silent-error rate on core tasks")
        print(f"  explore  {be.point:4.0%} [{be.ci_low:.0%}, {be.ci_high:.0%}]")
        print(f"  one-shot {bo.point:4.0%} [{bo.ci_low:.0%}, {bo.ci_high:.0%}]")
        print(f"  explore - one-shot {gap.point:+.0%} [{gap.ci_low:+.0%}, "
              f"{gap.ci_high:+.0%}]  {gap.verdict()}")
        out[which] = {"explore": [be.point, be.ci_low, be.ci_high],
                      "one_shot": [bo.point, bo.ci_low, bo.ci_high],
                      "gap": [gap.point, gap.ci_low, gap.ci_high, gap.verdict()]}

    print("\nfirst-attempt silent errors by family (explore / one-shot, runs)")
    by_fam = {}
    for f in sorted({fam[k[0]] for k in core}):
        ks = [k for k in core if fam[k[0]] == f]
        e = sum(g(exp[k]["attempts"][0]) in oracle.SILENT_ERRORS for k in ks if exp[k]["attempts"])
        o = sum(g(one[k]["attempts"][0]) in oracle.SILENT_ERRORS for k in ks if one[k]["attempts"])
        by_fam[f] = [e, o, len(ks)]
        print(f"  {f}: {e}/{len(ks)}  vs  {o}/{len(ks)}")
    out["by_family"] = by_fam

    flips = Counter()
    for k in core:
        e = g(exp[k]["attempts"][0]) in oracle.SILENT_ERRORS
        o = g(one[k]["attempts"][0]) in oracle.SILENT_ERRORS
        flips[("err" if o else "ok") + "->" + ("err" if e else "ok")] += 1
    out["first_attempt_transitions"] = dict(flips)
    print(f"\none-shot -> explore, first attempt: {dict(flips)}")

    ce = sum(g(exp[k]["attempts"][-1]) in oracle.SILENT_ERRORS for k in ctl)
    co = sum(g(one[k]["attempts"][-1]) in oracle.SILENT_ERRORS for k in ctl)
    ce1 = sum(g(exp[k]["attempts"][0]) in oracle.SILENT_ERRORS for k in ctl)
    co1 = sum(g(one[k]["attempts"][0]) in oracle.SILENT_ERRORS for k in ctl)
    out["controls"] = {"first": [ce1, co1, len(ctl)], "final": [ce, co, len(ctl)]}
    print(f"controls, silent errors first / final: explore {ce1}/{ce} vs "
          f"one-shot {co1}/{co} of {len(ctl)}")

    rounds = Counter(len(exp[k].get("exploration") or []) for k in keys)
    out["rounds"] = dict(sorted(rounds.items()))
    print(f"exploration rounds used: {dict(sorted(rounds.items()))}")

    saw = []
    for k in core:
        a = exp[k]["attempts"][0] if exp[k]["attempts"] else None
        if a and g(a) in oracle.SILENT_ERRORS and (a.get("result") or {}).get("answerable"):
            if SAW.search(str((a.get("result") or {}).get("explanation", ""))):
                saw.append(k)
    n_silent = sum(bool(exp[k]["attempts"]) and g(exp[k]["attempts"][0]) in oracle.SILENT_ERRORS
                   for k in core)
    out["saw_and_answered_proxy"] = {"n": len(saw), "of_silent_first": n_silent,
                                     "runs": [list(k) for k in saw]}
    print(f"silent first attempts whose explanation names the problem (proxy): "
          f"{len(saw)}/{n_silent}")

    calls = sum(len(exp[k]["attempts"]) + len(exp[k].get("exploration") or []) for k in keys)
    out["calls_per_run"] = calls / len(keys) if keys else 0
    path = ROOT / "reports" / f"explore-arm{'-posthoc' if args.posthoc else ''}.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
