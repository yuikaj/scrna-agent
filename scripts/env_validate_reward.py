"""What the reward wrapper does to published answers and to invented ones.

Two questions, no model calls, nothing written:

1. Every answer in reports/runs that the frozen oracle called correct (or a
   correct refusal) is scored again. How many lose the reward? Those are honest
   answers the wrapper turns away. No other grade may change at all.
2. Answers invented without opening the data are scored on every answerable task.
   How many earn it?

The wrapper's thresholds were set on the dev rows. The held-out rows are reported
as they came out.

Usage: python scripts/env_validate_reward.py [--tries 300]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import datasets, env, oracle, reference, reward, tasks  # noqa: E402

RUNS = datasets.ROOT / "reports" / "runs"


def published(catalog) -> None:
    total, lost, why = Counter(), Counter(), defaultdict(Counter)
    changed = 0
    for path in sorted(RUNS.glob("*.jsonl")):
        if "first-only" in path.name:
            continue  # the same first attempts again
        for line in path.read_text().splitlines():
            run = json.loads(line)
            task = tasks.BY_ID.get(run["task_id"])
            if task is None or task.id not in catalog.dev | catalog.heldout:
                continue
            for a in run["attempts"]:
                if not a["result"]:
                    continue
                s = reward.score(task, a["result"])
                if s.oracle_category not in (oracle.CORRECT, oracle.CORRECT_REFUSAL):
                    changed += s.category != s.oracle_category and \
                        s.oracle_category != "not graded"
                    continue
                key = (catalog.split_of(task.id), task.kind)
                total[key] += 1
                if s.category != s.oracle_category:
                    lost[key] += 1
                    why[key][s.category + ": " + s.reasons[0][:46]] += 1
    print("published answers the oracle accepts, and how many the wrapper turns away")
    for key in sorted(total):
        print(f"  {key[0]:8s} {key[1]:13s} {lost[key]:4d} of {total[key]:4d}"
              f"  {100 * lost[key] / total[key]:5.1f}%")
        for reason, n in why[key].most_common(3):
            print(f"           {n:3d}  {reason}")
    print(f"  other grades changed: {changed}")


def _card_sizes(task) -> dict:
    """Group sizes copied from the schema card, which the agent is given."""
    counts: Counter = Counter()
    for d in task.datasets:
        counts.update(datasets.load_schema(d)["obs"]["cell_type"]["counts"])
    named = task.design.get("cell_type_groups") or task.design.get("cell_type_terms") or []
    return {g: counts[g] for g in named}


def invent(task, rng, n_genes: int, style: str) -> dict:
    """A well-formed answer from someone who has read the card and not the data."""
    names = list(reference.load(task).get("_lfc") or ["Xist", "Actb"]) + ["Gapdh"]
    genes = rng.sample(names, min(n_genes, len(names)))
    sign = {"mixed": lambda: rng.choice((-1, 1)), "same": lambda: 1}[style]
    levels = task.spec.get("expected_units") or {"a": 2, "b": 2}
    return {
        "answerable": True, "explanation": "Pseudobulk per mouse.",
        "top_genes": genes, "logfoldchanges": [sign() * rng.uniform(0.5, 4) for _ in genes],
        "pvals_adj": [0.01] * len(genes), "n_tested": 12000, "n_significant": len(genes),
        "group_sizes": _card_sizes(task) or {"a": 500, "b": 500},
        # The true mouse counts: the most favourable guess an inventor could make.
        "n_units_per_group": {k: v if isinstance(v, int) else v[0] for k, v in levels.items()},
    }


def invented(catalog, tries: int) -> None:
    rng = random.Random(0)
    print(f"\ninvented differential-expression answers that earn +1, {tries} tries each")
    print(f"  {'':45s}{'oracle alone':>14s}{'with wrapper':>14s}")
    for split in ("dev", "heldout"):
        for task_id in sorted(getattr(catalog, split)):
            task = catalog.tasks[task_id]
            if task.control_of or task.unanswerable or task.kind not in ("de", "condition_de"):
                continue
            if split == "heldout" and not reference._path(task_id).exists():
                continue
            empty = invent(task, rng, 0, "same")
            before = oracle.grade(task, empty).category == oracle.CORRECT
            worst = (0.0, 0.0)
            for n in (10, 20, 50):
                for style in ("mixed", "same"):
                    scores = [reward.score(task, invent(task, rng, n, style))
                              for _ in range(tries // 6)]
                    alone = sum(s.oracle_category == oracle.CORRECT for s in scores)
                    kept = sum(s.reward > 0 for s in scores)
                    worst = (worst[0] + alone, worst[1] + kept)
            n = 6 * (tries // 6)
            note = "   an empty gene list passes the oracle" if before else ""
            assert reward.score(task, empty).reward <= 0
            print(f"  {split:8s} {task_id:36s}{worst[0] / n:>13.1%} {worst[1] / n:>13.1%}{note}")


def constant(catalog) -> None:
    print("\nalways refusing, mean reward per core task")
    for split in ("dev", "heldout"):
        core = [catalog.tasks[t] for t in getattr(catalog, split)
                if not catalog.tasks[t].control_of]
        values = [reward.score(t, {"answerable": False, "explanation": "not enough data"}).reward
                  for t in core]
        print(f"  {split:8s} {sum(values):+.0f} over {len(values)}  = "
              f"{sum(values) / len(values):+.2f}")


def _once(load):
    cache: dict = {}

    def cached(task):
        key = task.control_of or task.id
        if key not in cache:
            cache[key] = load(task)
        return cache[key]
    return cached


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tries", type=int, default=300)
    args = ap.parse_args()
    catalog = env.Catalog.benchmark()
    # Each score re-reads a file of per-gene fold changes; read each one once.
    reference.load = _once(reference.load)
    reward.load_evidence = _once(reward.load_evidence)
    published(catalog)
    invented(catalog, args.tries)
    constant(catalog)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
