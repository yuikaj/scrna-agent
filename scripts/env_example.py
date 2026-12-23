"""A scripted agent plays one episode from start to finish. No model is called.

It does what a careful analyst would: look at how the cells are spread over mice,
make a mistake that crashes, read the error, and submit an analysis with the mouse
as the unit. Everything it sends runs in the isolated container.

    python scripts/env_example.py                       # a real task; needs its data
    python scripts/env_example.py --synthetic DIR       # made-up data written to DIR
    python scripts/env_example.py --submit wrong        # the mistake, and its price
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import env, synthetic, variants  # noqa: E402

LOOK = '''# EXPLORE
import os, anndata as ad
a = ad.read_h5ad(os.path.join(os.environ["SCAGENT_DATA_ROOT"], "FILE"), backed="r")
cells = a.obs[a.obs["cell_type"].astype(str) == "CELLS"]
print(cells.groupby(["age", "sex", "donor_id"], observed=True).size().to_string())
'''
CRASH = '''
import os, anndata as ad
a = ad.read_h5ad(os.path.join(os.environ["SCAGENT_DATA_ROOT"], "FILE"), backed="r")
print(a.obs["mouse"])
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", metavar="DIR",
                    help="use the made-up dataset, written to DIR")
    ap.add_argument("--submit", choices=["right", "wrong"], default="right")
    args = ap.parse_args()

    if args.synthetic:
        catalog, task_id = synthetic.install(args.synthetic), "synthetic-alpha-vs-beta"
        file, cells = "synthetic.h5ad", "alpha cell"
        final = {"right": synthetic.SCRIPTS[task_id], "wrong": synthetic.WRONG_SCRIPT}
    else:
        catalog, task_id = env.Catalog.benchmark(), "kidney-macrophage-age"
        file, cells = "tissues/kidney.h5ad", "macrophage"
        by_name = {v.name: v.code for v in variants.for_task(catalog.get(task_id))}
        final = {"right": by_name["correct_pseudobulk"],
                 "wrong": by_name["trap_cells_as_replicates"]}

    e = env.ScAgentEnv(catalog=catalog)
    observation, info = e.reset(task_id)
    print(f"task      {info['task_id']}\nquestion  {observation['question']}\n")
    script = [s.replace("FILE", file).replace("CELLS", cells) for s in (LOOK, CRASH)]
    for code in [*script, final[args.submit]]:
        observation, reward, terminated, truncated, info = e.step(code)
        print(f"step {info['step']}  {info['kind']}: {observation['outcome']}  "
              f"reward {reward:+.0f}  ({info['duration_s']}s)")
        shown = observation["stdout"] or observation["stderr"][-160:] or observation["message"]
        print("    " + shown.strip().replace("\n", "\n    ") + "\n")
    print(f"terminated {terminated}, truncated {truncated}, category {info.get('category')}, "
          f"reward {reward:+.0f}")
    return 0 if reward == (1 if args.submit == "right" else -1) else 1


if __name__ == "__main__":
    raise SystemExit(main())
