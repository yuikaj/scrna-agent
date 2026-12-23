"""Run hand-written right and wrong scripts through full episodes, on the real data.

``scagent/variants.py`` holds, for every task, scripts whose oracle grade is known by
construction. Each is submitted as the final answer of an episode, in a container,
and the category that comes back is compared with the one it must get. No model is
involved and nothing is written.

Usage: python scripts/env_validate_episodes.py [--task ID ...] [--controls] [--workers 2]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import env, reward, variants  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", action="append")
    ap.add_argument("--controls", action="store_true",
                    help="also the trap-free controls (needs data/derived)")
    ap.add_argument("--workers", type=int, default=2,
                    help="containers at once, each allowed 2 CPUs and 6 GB")
    args = ap.parse_args()
    catalog = env.Catalog.benchmark()
    ids = args.task or sorted(t for t in catalog.dev
                              if args.controls or not catalog.tasks[t].control_of)
    jobs = [(t, v) for t in ids for v in variants.for_task(catalog.tasks[t])]

    def episode(job):
        task_id, variant = job
        e = env.ScAgentEnv(catalog=catalog)
        e.reset(task_id)
        obs, r, terminated, _, info = e.step(variant.code)
        return task_id, variant, info.get("category", obs["outcome"]), r, info, obs

    wrong = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for task_id, variant, got, r, info, obs in pool.map(episode, jobs):
            ok = variant.satisfied_by(got) and r == reward.REWARDS.get(got)
            wrong += not ok
            print(f"  {'ok ' if ok else 'BAD'} {task_id:38s} {variant.name:26s} "
                  f"{got:16s} {r:+.0f}  {info['duration_s']:5.1f}s {info['peak_rss_mb']:5d} MB"
                  + ("" if ok else f"  expected {variant.expect} {obs['stderr'][-300:]}"),
                  flush=True)
    print(f"\n{len(jobs) - wrong} of {len(jobs)} as expected")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
