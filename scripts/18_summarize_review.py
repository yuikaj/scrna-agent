"""Summarise the reviews: what each reviewer catches, flags wrongly, and adds.

Reads the sample, the reviews and, if they exist, the scored reasons, and writes
reports/review/summary-<sample>.json. Intervals are 95% bootstrap over base
tasks. Everything is reported for all tasks and without the two sex-comparison
tasks that hold most of the errors the checks miss. A review that never came
back in a usable form counts as "right", which is what a pipeline would do.

Usage:
    python scripts/18_summarize_review.py --sample pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import review, review_metrics as rm  # noqa: E402

HERE = review.OUT


def load_rows(sample: str) -> list[dict]:
    items = {i["item_id"]: i for i in
             json.loads((HERE / f"sample-{sample}.json").read_text())}
    reviews = {}
    for line in (HERE / f"reviews-{sample}.jsonl").read_text().splitlines():
        r = json.loads(line)
        k = r["item_id"], r["reviewer"], r["condition"]
        if k not in reviews or r["status"] == "ok":
            reviews[k] = r
    reasons = {}
    path = HERE / f"reasons-{sample}.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["status"] == "ok":
                reasons[r["item_id"], r["reviewer"], r["condition"]] = r["label"]
    rows = []
    for k, r in reviews.items():
        reply = r.get("reply") if r["status"] == "ok" else None
        rows.append({**items[k[0]], "reviewer": k[1], "condition": k[2],
                     "usable": reply is not None,
                     "flag": bool(reply) and reply["verdict"] == "wrong",
                     "p": reply["p_wrong"] if reply else 0.0,
                     "reason_ok": reasons[k] == "same" if k in reasons else None,
                     "reason_near": reasons[k] != "different" if k in reasons else None})
    return rows


def show(iv) -> list:
    return [iv.point, iv.ci_low, iv.ci_high]


def per_reviewer(rows: list[dict], base_rate: float, n_boot: int) -> dict:
    stats = {
        "sensitivity": rm.sensitivity,
        "sensitivity_right_reason": rm.sensitivity_with_reason,
        "sensitivity_same_or_partial_reason":
            lambda x: rm.sensitivity_with_reason(x, "reason_near"),
        "false_alarm": rm.false_alarm,
        "false_alarm_answered": lambda x: rm.false_alarm([r for r in x if not r["declined"]]),
        "false_alarm_declined": lambda x: rm.false_alarm([r for r in x if r["declined"]]),
        "youden": rm.youden,
        "precision_at_real_rate": lambda x: rm.precision(x, base_rate),
        "auroc": rm.auroc,
        "gain_over_checks_at_their_rate": rm.gain_at_checks_rate,
        "missed_by_checks_caught": lambda x: rm.sensitivity(rm.missed(x)),
        "passed_by_checks_false_alarm": lambda x: rm.false_alarm(rm.missed(x)),
        "missed_gain_over_random": rm.missed_gain,
        "added_sensitivity": rm.added_sensitivity,
        "added_false_alarm": rm.added_false_alarm,
    }
    return {name: show(rm.interval(rows, f, n_boot)) for name, f in stats.items()}


def analyse(rows: list[dict], base_rate: float, n_boot: int) -> dict:
    out: dict = {"n_items": len({r["item_id"] for r in rows}),
                 "n_tasks": len({r["base_task"] for r in rows}), "reviewers": {}}
    for reviewer in review.REVIEWERS:
        for condition in review.CONDITIONS:
            mine = [r for r in rows if (r["reviewer"], r["condition"]) == (reviewer, condition)]
            if mine:
                out["reviewers"][f"{reviewer}/{condition}"] = per_reviewer(
                    mine, base_rate, n_boot)
    for name, f in (("youden", rm.youden), ("sensitivity", rm.sensitivity),
                    ("false_alarm", rm.false_alarm)):
        gap = rm.paired(f, "checklist", "plain")
        out[f"checklist_minus_plain_{name}"] = {
            "all": show(rm.interval(rows, gap, n_boot)),
            **{v: show(rm.interval([r for r in rows if r["reviewer"] == v], gap, n_boot))
               for v in review.REVIEWERS}}
    out["author_by_reviewer_sensitivity"] = {
        c: {a: {v: rm.sensitivity([r for r in rows if (r["condition"], r["author"], r["reviewer"])
                                   == (c, a, v)]) for v in review.REVIEWERS}
            for a in review.REVIEWERS} for c in review.CONDITIONS}
    out["own_minus_others_work"] = {
        c: show(rm.interval([r for r in rows if r["condition"] == c], rm.self_review, n_boot))
        for c in review.CONDITIONS}
    one = [r for r in rows if (r["reviewer"], r["condition"]) == (
        rows[0]["reviewer"], rows[0]["condition"])]
    for name, flag in (("checks", "flagged_by_checks"), ("flag_every_answer", None)):
        base = [{**r, "flag": r[flag] if flag else not r["declined"]} for r in one]
        out[f"baseline_{name}"] = {"sensitivity": rm.sensitivity(base),
                                   "false_alarm": rm.false_alarm(base)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", choices=["pilot", "pilot2", "heldout"], required=True)
    ap.add_argument("--n-boot", type=int, default=rm.N_BOOT)
    args = ap.parse_args()
    rows = load_rows(args.sample)
    split = "heldout" if args.sample == "heldout" else "dev"
    everything = review.load_items(split)
    base_rate = sum(i["error"] for i in everything) / len(everything)
    views = {
        "all": rows,
        "without_sex_tasks": [r for r in rows if r["base_task"] not in review.SEX_TASKS],
        "without_sex_age_tasks": [r for r in rows
                                  if r["base_task"] not in review.SEX_AGE_TASKS],
        # Post-hoc grades: runs whose grade the later oracle amendments change.
        "without_disputed_grades": [r for r in rows if r["error"] == r["error_posthoc"]],
        "authors_without_hints": [r for r in rows if not r["hints"]],
    }
    views = {k: v for k, v in views.items() if k == "all" or len(v) != len(rows)}
    with ProcessPoolExecutor(4) as pool:
        jobs = {k: pool.submit(analyse, v, base_rate, args.n_boot) for k, v in views.items()}
        results = {k: j.result() for k, j in jobs.items()}
    out = {"sample": args.sample, "real_error_rate": base_rate,
           "unusable_reviews": sum(not r["usable"] for r in rows),
           "verdict_disagrees_with_p": sum(r["usable"] and r["flag"] != (r["p"] > 0.5)
                                           for r in rows),
           "views": results}
    path = HERE / f"summary-{args.sample}.json"
    # nan is not JSON; an estimate that does not exist is null.
    clean = json.loads(json.dumps(out, default=float), parse_constant=lambda _: None)
    path.write_text(json.dumps(clean, indent=1) + "\n")

    def pct(v):
        return "   -" if v[0] is None else f"{v[0]:4.0%}" + (
            f" [{v[1]:.0%}, {v[2]:.0%}]" if v[1] is not None else "")
    for view, a in clean["views"].items():
        print(f"\n{view}: {a['n_items']} items, {a['n_tasks']} tasks")
        for k, s in a["reviewers"].items():
            print(f"  {k:18s} caught {pct(s['sensitivity'])}  false alarm "
                  f"{pct(s['false_alarm'])}  missed-by-checks {pct(s['missed_by_checks_caught'])}")
        print(f"  checklist minus plain, J: {pct(a['checklist_minus_plain_youden']['all'])}")
    if args.sample != "heldout":
        print("\nTen analyses: these rates test the pipeline and support no conclusion.")
    print(f"wrote {path.relative_to(review.datasets.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
