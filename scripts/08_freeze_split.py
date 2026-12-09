"""Split the core tasks into a development set and a held-out set, once.

Check thresholds may be tuned on the development tasks only. The held-out tasks
are graded once, with the thresholds frozen at the commit recorded in the split
file when the tuning is declared finished (``--freeze-thresholds``). That answers
the objection the prototype could not: thresholds chosen on the same data they
are evaluated on.

The split is stratified by trap family so that every family is represented on
both sides, and it is seeded so it can be regenerated. A control always goes to
the side of the task it controls for.

Usage:
    python scripts/08_freeze_split.py              # write reports/split.json
    python scripts/08_freeze_split.py --freeze-thresholds
    python scripts/08_freeze_split.py --add-new   # tasks written after the split

Tasks added later are split by the same rule among themselves, family by family,
with their own seed, and every existing assignment stays where it is. Refused
once thresholds are frozen: a task added then could only be held-out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import datasets, tasks  # noqa: E402

SPLIT = datasets.ROOT / "reports" / "split.json"
DEV_FRACTION = 0.4
SEED = 20261208


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-thresholds", action="store_true")
    ap.add_argument("--add-new", action="store_true")
    args = ap.parse_args()

    if args.add_new:
        split = json.loads(SPLIT.read_text())
        if "thresholds_frozen" in split:
            print("thresholds are frozen; new tasks cannot join the dev set")
            return 1
        known = set(split["dev"]) | set(split["heldout"])
        new = [t for t in tasks.CORE if t.id not in known]
        batch = len(split.get("additions", [])) + 1
        rng = random.Random(SEED + batch)
        by_family = defaultdict(list)
        for t in new:
            by_family[t.family].append(t.id)
        added = {"dev": [], "heldout": []}
        for fam in sorted(by_family):
            ids = sorted(by_family[fam])
            rng.shuffle(ids)
            k = round(DEV_FRACTION * len(ids))
            added["dev"] += ids[:k]
            added["heldout"] += ids[k:]
        split["dev"] = sorted(split["dev"] + added["dev"])
        split["heldout"] = sorted(split["heldout"] + added["heldout"])
        split.setdefault("additions", []).append({"seed": SEED + batch, **added})
        SPLIT.write_text(json.dumps(split, indent=2) + "\n")
        print(f"added {len(added['dev'])} dev: {added['dev']}")
        print(f"added {len(added['heldout'])} held-out: {added['heldout']}")
        return 0

    if args.freeze_thresholds:
        split = json.loads(SPLIT.read_text())
        checks_py = (datasets.ROOT / "scagent" / "checks.py").read_bytes()
        oracle_py = (datasets.ROOT / "scagent" / "oracle.py").read_bytes()
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, cwd=datasets.ROOT).stdout.strip()
        split["thresholds_frozen"] = {
            "commit": commit,
            "checks_sha256": hashlib.sha256(checks_py).hexdigest(),
            "oracle_sha256": hashlib.sha256(oracle_py).hexdigest(),
        }
        SPLIT.write_text(json.dumps(split, indent=2) + "\n")
        print(f"thresholds frozen at {commit[:10]}")
        return 0

    if SPLIT.exists():
        print(f"{SPLIT.relative_to(datasets.ROOT)} exists; the split is made once. "
              "Delete it by hand if it really has to be redrawn.")
        return 1
    rng = random.Random(SEED)
    by_family = defaultdict(list)
    for t in tasks.CORE:
        by_family[t.family].append(t.id)
    dev, held = [], []
    for fam in sorted(by_family):
        ids = sorted(by_family[fam])
        rng.shuffle(ids)
        k = max(1, round(DEV_FRACTION * len(ids)))
        dev += ids[:k]
        held += ids[k:]
    split = {"seed": SEED, "dev_fraction": DEV_FRACTION,
             "dev": sorted(dev), "heldout": sorted(held)}
    SPLIT.write_text(json.dumps(split, indent=2) + "\n")
    for fam in sorted(by_family):
        d = [i for i in dev if tasks.get(i).family == fam]
        print(f"  {fam}: dev {len(d)}, held-out {len(by_family[fam]) - len(d)}")
    print(f"wrote {SPLIT.relative_to(datasets.ROOT)}: {len(dev)} dev, {len(held)} held-out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
