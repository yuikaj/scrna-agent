"""Score whether a reviewer that flagged an error named the right error.

For each error a reviewer called wrong, a judge model that neither wrote nor
reviewed any analysis compares the stated reason with the known one and answers
same, partial or different. Only "same" counts. The judge does not see who the
reviewer was or whether it had the checklist.

--sheet writes 30 scored cases for reading by hand, balanced over the judge's
labels and spread over reviewers and tasks. The sheet leaves out the judge's
label, the reviewer and the condition; they go to a separate key file. --agree
compares the filled-in sheet with the judge.

Usage:
    python scripts/17_score_review_reasons.py --sample heldout --estimate
    python scripts/17_score_review_reasons.py --sample heldout
    python scripts/17_score_review_reasons.py --sample heldout --sheet
    python scripts/17_score_review_reasons.py --sample heldout --agree

--false-alarms writes a random 20 correct runs that were flagged, with the stated
problem, to be read by hand as a real flaw or not.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notproven import ledger  # noqa: E402

from scagent import review, tasks  # noqa: E402

NOTES = review.datasets.ROOT / "notes"
LABELS = ("same", "partial", "different")
N_SHEET = 30
N_FALSE_ALARMS = 20


def load(sample: str):
    items = {i["item_id"]: i for i in
             json.loads((review.OUT / f"sample-{sample}.json").read_text())}
    rows = [json.loads(x) for x in
            (review.OUT / f"reviews-{sample}.jsonl").read_text().splitlines()]
    caught = [r for r in rows if r["status"] == "ok" and r["reply"]["verdict"] == "wrong"
              and items[r["item_id"]]["error"]]
    return items, caught


def key(r: dict) -> tuple:
    return r["item_id"], r["reviewer"], r["condition"]


def read_scores(path: Path) -> dict:
    if not path.exists():
        return {}
    return {key(r): r for r in map(json.loads, path.read_text().splitlines())
            if r["status"] == "ok"}


def pick(scored: list[dict], items: dict, n: int = N_SHEET) -> list[dict]:
    """n cases, one label after the other, preferring tasks and reviewers used least."""
    rng = random.Random(review.SEED)
    pools = {label: [r for r in scored if r["label"] == label] for label in LABELS}
    for p in pools.values():
        p.sort(key=key)
        rng.shuffle(p)
    used, chosen = Counter(), []
    while len(chosen) < n and any(pools.values()):
        for label in LABELS:
            if pools[label] and len(chosen) < n:
                best = min(pools[label], key=lambda r: (
                    used[items[r["item_id"]]["base_task"]], used[r["reviewer"]]))
                pools[label].remove(best)
                used[items[best["item_id"]]["base_task"]] += 1
                used[best["reviewer"]] += 1
                chosen.append(best)
    rng.shuffle(chosen)
    return chosen


def kappa(pairs: list[tuple]) -> float:
    n = len(pairs)
    a, b = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(a[k] * b[k] for k in a) / n ** 2
    observed = sum(x == y for x, y in pairs) / n
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", choices=["pilot", "pilot2", "heldout"], required=True)
    g = ap.add_mutually_exclusive_group()
    for flag in ("estimate", "sheet", "agree", "false-alarms"):
        g.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--task", action="append", help="score only this task (pilots)")
    ap.add_argument("--workers", type=int, default=4, choices=[1, 2, 3, 4])
    args = ap.parse_args()

    if args.task and args.sample == "heldout":
        print("--task is for the pilots; held-out reasons are all scored")
        return 1
    if args.sample == "heldout" and not review.frozen_ok():
        print("the frozen design is missing or a file changed since the freeze")
        return 1
    items, caught = load(args.sample)
    path = review.OUT / f"reasons-{args.sample}.jsonl"
    scores = read_scores(path)
    sheet = NOTES / f"review-spotcheck-{args.sample}.csv"
    answers = NOTES / f"review-spotcheck-{args.sample}-key.json"

    if args.false_alarms:
        path = NOTES / f"review-false-alarms-{args.sample}.csv"
        if path.exists():
            print(f"{path.name} exists and may be filled in; not overwritten")
            return 1
        rows = [json.loads(x) for x in
                (review.OUT / f"reviews-{args.sample}.jsonl").read_text().splitlines()]
        rows = sorted((r for r in rows if r["status"] == "ok" and not items[
            r["item_id"]]["error"] and r["reply"]["verdict"] == "wrong"), key=key)
        rows = random.Random(review.SEED).sample(rows, min(N_FALSE_ALARMS, len(rows)))
        NOTES.mkdir(exist_ok=True)
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["case", "item_id", "question", "stated_problem", "step",
                        "real flaw (yes / no)", "comment"])
            for n, r in enumerate(rows, 1):
                w.writerow([n, r["item_id"],
                            tasks.get(items[r["item_id"]]["task_id"]).question,
                            r["reply"]["main_problem"], r["reply"]["step"], "", ""])
        print(f"wrote {len(rows)} false alarms to {path.relative_to(review.datasets.ROOT)}")
        return 0

    if args.sheet:
        by = {key(r): r for r in caught}
        rows = pick([{**by[k], "label": s["label"]} for k, s in scores.items()], items)
        NOTES.mkdir(exist_ok=True)
        if sheet.exists():
            print(f"{sheet.name} exists and may be filled in; not overwritten")
            return 1
        with sheet.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["case", "question", "known_error", "reviewer_reason", "step",
                        "label (same / partial / different)", "comment"])
            for n, r in enumerate(rows, 1):
                item = items[r["item_id"]]
                w.writerow([n, tasks.get(item["task_id"]).question,
                            review.error_key(item, review.attempt_of(item)),
                            r["reply"]["main_problem"], r["reply"]["step"], "", ""])
        answers.write_text(json.dumps(
            [{"case": n, "key": key(r), "judge": r["label"]} for n, r in enumerate(rows, 1)],
            indent=1) + "\n")
        print(f"wrote {len(rows)} cases to {sheet.relative_to(review.datasets.ROOT)}")
        return 0

    if args.agree:
        judge = {a["case"]: a["judge"] for a in json.loads(answers.read_text())}
        with sheet.open(newline="") as fh:
            hand = {int(r["case"]): r["label (same / partial / different)"].strip().lower()
                    for r in csv.DictReader(fh)}
        pairs = [(hand[c], judge[c]) for c in judge if hand.get(c) in LABELS]
        two = [(a == "same", b == "same") for a, b in pairs]
        # The sheet is balanced over the judge's labels, so agreement is also
        # reported per label, which the balancing does not distort.
        per = defaultdict(list)
        for a, b in pairs:
            per[b].append(a == b)
        print(f"{len(pairs)} of {len(judge)} cases labelled")
        if pairs:
            print(f"same or not: agree {sum(a == b for a, b in two)}/{len(two)}, "
                  f"kappa {kappa(two):.2f}")
            print("by judge label:", {k: f"{sum(v)}/{len(v)}" for k, v in per.items()})
        return 0

    todo = [r for r in caught if key(r) not in scores
            and (not args.task or items[r["item_id"]]["task_id"] in args.task)]
    print(f"{len(caught)} caught errors, {len(todo)} reasons to score")
    if args.estimate or not todo:
        return 0
    if not review.billing()["subscription"]:
        print("the CLI would not use the subscription; stopping before any call")
        return 1
    system = review.text("reason_system.txt").strip()
    schema = review.schema("reason_schema.json")
    lock, made = threading.Lock(), []

    def one(r):
        item = items[r["item_id"]]
        prompt = review.reason_prompt(item, review.attempt_of(item), r["reply"])
        for n in range(12):
            start = time.time()
            s = review.ask(prompt, review.REASON_JUDGE, system, schema)
            if s["status"] == "limit":
                time.sleep(min(60 * 2 ** n, 1800))
                continue
            row = {"item_id": r["item_id"], "reviewer": r["reviewer"],
                   "condition": r["condition"], "seconds": round(time.time() - start, 1),
                   "label": (s.get("reply") or {}).get("label"), **s}
            with lock, path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
                made.append(row)
            if s["status"] == "ok" or n >= 2:
                return

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))
    use = [r.get("usage") or {} for r in made]
    ledger.record(review.OUT / "ledger.jsonl", experiment=f"reasons:{args.sample}",
                  model=review.REASON_JUDGE, n_calls=len(made), n_cached=0,
                  cost_usd=sum(r.get("list_price_usd") or 0 for r in made),
                  note="cost_usd is the CLI's list-price figure; calls bill to the subscription",
                  output_tokens=sum(u.get("output_tokens", 0) for u in use),
                  cache_write_tokens=sum(u.get("cache_creation_input_tokens", 0) for u in use))
    print(Counter(r["label"] for r in made))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
