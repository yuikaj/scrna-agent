"""Send the sampled analyses to the reviewers, one fresh call per review.

A review is one item, one reviewer and one condition (plain or checklist). Every
reply is appended to reports/review/reviews-<sample>.jsonl as it arrives and
reviews already there are skipped, so an interrupted run resumes. Calls go
through the Claude Code CLI on the subscription, from an empty folder, without
tools, settings or project files, and the run stops before the first call if the
CLI would not use the subscription. A usage limit is waited out.

Items are sent in a seeded order that alternates errors and correct runs, with
all six reviews of an item together, so a run cut short is still balanced.

Usage:
    python scripts/16_run_review.py --sample pilot --check     # leak check, no calls
    python scripts/16_run_review.py --sample pilot
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notproven import ledger  # noqa: E402

from scagent import review  # noqa: E402

LEDGER = review.OUT / "ledger.jsonl"
MAX_TRIES = 3          # for a reply that is not usable
MAX_WAIT_S = 1800      # longest single wait at a usage limit
WAIT_BUDGET_S = 6 * 3600
# The plan's pause rule: stop if more than 5% of the first 120 replies are unusable.
EARLY_REPLIES, EARLY_BAD_SHARE = 120, 0.05


def order(items: list[dict]) -> list[dict]:
    rng = random.Random(review.SEED)
    sides = [[i for i in items if i["error"] is e] for e in (True, False)]
    for s in sides:
        s.sort(key=lambda i: i["item_id"])
        rng.shuffle(s)
    out = [i for pair in zip(*sides) for i in pair]
    n = min(map(len, sides))
    return out + sides[0][n:] + sides[1][n:]


def read_done(path: Path) -> dict:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by an interruption: ask again
            if r["status"] == "ok" or r["tries"] >= MAX_TRIES:
                done[r["item_id"], r["reviewer"], r["condition"]] = r
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", choices=["pilot", "pilot2", "heldout"], required=True)
    ap.add_argument("--check", action="store_true", help="leak check only, no calls")
    ap.add_argument("--workers", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--limit", type=int, help="make at most this many reviews now")
    args = ap.parse_args()

    if args.sample == "heldout" and not review.frozen_ok():
        print("held-out runs are reviewed only with the frozen design: "
              "reports/review/freeze.json is missing or a file changed since it")
        return 1
    items = order(json.loads((review.OUT / f"sample-{args.sample}.json").read_text()))
    if args.sample != "heldout" and any(i["split"] != "dev" for i in items):
        print("the pilot sample holds a run that is not from the dev split")
        return 1

    jobs, blocked = [], []
    for item in items:
        attempt = review.attempt_of(item)
        cells = [(v, c) for v in review.REVIEWERS for c in review.CONDITIONS]
        random.Random(item["item_id"]).shuffle(cells)
        for reviewer, condition in cells:
            prompt = review.build_prompt(item, attempt, condition)
            hits = review.leaks(prompt, item, attempt, condition)
            if hits:
                blocked.append((item["item_id"], condition, hits))
            else:
                jobs.append((item, reviewer, condition, prompt))
    print(f"leak check: {len(jobs)} prompts clean, {len(blocked)} blocked; "
          f"prompt length {min(len(j[3]) for j in jobs):,} to "
          f"{max(len(j[3]) for j in jobs):,} characters")
    for b in sorted({(i, tuple(h)) for i, _, h in blocked}):
        print("  blocked", *b)
    # A forbidden word in the author's own script or explanation costs that item,
    # in all six reviews. Anything else means the builder is wrong: send nothing.
    if any(h.startswith(("differs", "contains the hints")) for _, _, hits in blocked
           for h in hits):
        print("nothing sent: a prompt holds something the builder should not have added")
        return 1
    if blocked:
        gone = {i for i, _, _ in blocked}
        jobs = [j for j in jobs if j[0]["item_id"] not in gone]
        (review.OUT / f"blocked-{args.sample}.json").write_text(
            json.dumps([{"item_id": i, "condition": c, "hits": h} for i, c, h in blocked],
                       indent=1) + "\n")
        print(f"left out {len(gone)} items whose own text would give something away")
    if args.check:
        return 0

    out = review.OUT / f"reviews-{args.sample}.jsonl"
    done = read_done(out)
    jobs = [j for j in jobs if (j[0]["item_id"], j[1], j[2]) not in done][:args.limit]
    print(f"{len(done)} reviews done, {len(jobs)} to do")
    if not jobs:
        return 0
    how = review.billing()
    print("billing:", {k: how[k] for k in ("authMethod", "subscriptionType")})
    if not how["subscription"]:
        print("the CLI would not use the subscription; stopping before any call")
        return 1

    lock, resume_at, t0 = threading.Lock(), [0.0], time.time()
    system, schema = review.text("system.txt").strip(), review.schema()
    stop = threading.Event()
    seen = Counter()

    def one(job):
        item, reviewer, condition, prompt = job
        tries, waits, waited = 0, 0, 0.0
        while not stop.is_set():
            while (pause := resume_at[0] - time.time()) > 0:
                time.sleep(min(pause, 5))
            start = time.time()
            r = review.ask(prompt, review.REVIEWERS[reviewer], system, schema)
            seconds = round(time.time() - start, 1)
            if r["status"] == "limit":
                wait = min(60 * 2 ** waits, MAX_WAIT_S)
                waits, waited = waits + 1, waited + wait
                if waited > WAIT_BUDGET_S:
                    stop.set()
                    return
                with lock:
                    resume_at[0] = max(resume_at[0], time.time() + wait)
                    print(f"  usage limit, waiting {wait}s: {r['error'][:100]}", flush=True)
                continue
            tries += 1
            row = {"item_id": item["item_id"], "reviewer": reviewer,
                   "condition": condition, "tries": tries, "seconds": seconds,
                   "prompt_chars": len(prompt), **r}
            with lock, out.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
                seen["replies"] += 1
                seen["bad"] += r["status"] != "ok"
                if (seen["replies"] == EARLY_REPLIES
                        and seen["bad"] > EARLY_BAD_SHARE * EARLY_REPLIES):
                    print(f"{seen['bad']} of the first {EARLY_REPLIES} replies are "
                          "unusable; stopping", flush=True)
                    stop.set()
            if r["status"] == "ok":
                p = r["reply"]
                print(f"  {item['item_id']} {reviewer:6s} {condition:9s} "
                      f"{p['verdict']:5s} p={p['p_wrong']:.2f} {seconds:.0f}s", flush=True)
                return
            print(f"  {item['item_id']} {reviewer} {condition}: {r['error']}", flush=True)
            if tries >= MAX_TRIES:
                return

    before = sum(1 for _ in out.open()) if out.exists() else 0
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, jobs))
    new = [json.loads(x) for x in out.read_text().splitlines()[before:]]
    wall = round(time.time() - t0)
    for reviewer, model in review.REVIEWERS.items():
        mine = [r for r in new if r["reviewer"] == reviewer]
        if not mine:
            continue
        use = [r.get("usage") or {} for r in mine]
        ledger.record(
            LEDGER, experiment=f"review:{args.sample}", model=model,
            cost_usd=sum(r.get("list_price_usd") or 0 for r in mine),
            n_calls=len(mine), n_cached=0,
            note="cost_usd is the CLI's list-price figure; calls bill to the subscription",
            input_tokens=sum(u.get("input_tokens", 0) for u in use),
            output_tokens=sum(u.get("output_tokens", 0) for u in use),
            cache_read_tokens=sum(u.get("cache_read_input_tokens", 0) for u in use),
            cache_write_tokens=sum(u.get("cache_creation_input_tokens", 0) for u in use),
            call_seconds=round(sum(r["seconds"] for r in mine)), wall_s=wall)
    print(f"{len(new)} calls in {wall}s, saved to {out.relative_to(review.datasets.ROOT)}")
    return 2 if stop.is_set() else 0


if __name__ == "__main__":
    raise SystemExit(main())
