"""Build the reference answers the environment grades against, from the data.

Writes only to .cache/references. Unlike 05_build_references.py it leaves
reports/ alone, so it can run in a container or on a checkout whose published
results must not move. Existing files are kept unless --force is given.

Usage: python scripts/env_build_references.py [--split dev|heldout|all] [--force]
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import env, reference, reward  # noqa: E402

warnings.filterwarnings("ignore")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    catalog = env.Catalog.benchmark()
    ids = {"dev": catalog.dev, "heldout": catalog.heldout,
           "all": catalog.dev | catalog.heldout}[args.split]
    for task_id in sorted(ids):
        task = catalog.tasks[task_id]
        if task.control_of:
            continue  # shares its parent's reference
        t0, did = time.time(), []
        if args.force or not reference._path(task_id).exists():
            reference.save(task_id, reference.build(task))
            did.append("reference")
        if task.spec.get("units_only") and (
                args.force or not reward._evidence_path(task).exists()):
            reward.build_evidence(task)
            did.append("evidence")
        print(f"  {task_id:42s} {' + '.join(did) or 'kept':22s} {time.time() - t0:5.1f}s",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
