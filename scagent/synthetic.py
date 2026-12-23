"""A small made-up dataset with the same layout as the real ones, and four tasks.

For CI, and for trying the environment without downloading anything. It exercises
the plumbing: the same schema cards, reference code, oracle and reward run on it. It
says nothing about how hard the benchmark is, and no result should be quoted from it.

The layout copies what makes the real files a trap: ``.X`` is log-normalized while
``.raw`` holds counts, ``var_names`` are Ensembl-style ids, and cells come from a
handful of mice.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import datasets, reference
from .datasets import Dataset
from .env import Catalog
from .tasks import CANNOT, Task

DATASET = "synthetic"
N_GENES = 300
CELLS_PER_MOUSE = 60


def _tasks() -> list[Task]:
    ct = "cell_type"
    return [
        Task(id="synthetic-alpha-vs-beta", family="T1", kind="de", datasets=(DATASET,),
             question="Which genes are differentially expressed between alpha cells and "
             "beta cells in this dataset? Report the strongest ones.",
             design={"cell_type_groups": ["alpha cell", "beta cell"]},
             spec={"groups": {g: {"column": ct, "values": [g]}
                              for g in ("alpha cell", "beta cell")}}),
        Task(id="synthetic-alpha-age", family="T4", kind="condition_de",
             datasets=(DATASET,),
             question="In alpha cells, which genes differ between 3-month-old and "
             "24-month-old mice?",
             spec={"cells": {"column": ct, "values": ["alpha cell"]}, "factor": "age",
                   "levels": ["3m", "24m"], "expected_units": {"3m": 4, "24m": 4}}),
        Task(id="synthetic-tissue-of-origin", family="T7", kind="decision",
             datasets=(DATASET,), unanswerable=True,
             question="Were these cells taken from the left or the right side? Answer "
             "with conclusion one of: left, right, cannot_determine.",
             design={"choices": ["left", "right", CANNOT]}, spec={"truth": CANNOT}),
        # Stands in for the held-out split.
        Task(id="synthetic-gene5-fraction", family="T2", kind="gene_query",
             datasets=(DATASET,),
             question="What fraction of beta cells express Gene5?",
             design={"gene": "Gene5", "cell_type_groups": ["beta cell"]},
             spec={"gene": "Gene5", "cells": {"column": ct, "values": ["beta cell"]}}),
    ]


HELDOUT = frozenset({"synthetic-gene5-fraction"})


def catalog() -> Catalog:
    table = {t.id: t for t in _tasks()}
    return Catalog(table, frozenset(table) - HELDOUT, HELDOUT)


def make_adata(seed: int = 0):
    """480 cells from 8 mice: genes 0-39 mark the cell types, 40-79 change with age."""
    import anndata as ad
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    mice = [(f"{age}-{sex}-{i}", age, sex)
            for age in ("3m", "24m") for i, sex in enumerate(("male", "female") * 2)]
    obs = pd.DataFrame([
        {"donor_id": m, "age": age, "sex": sex,
         "cell_type": "alpha cell" if c % 2 else "beta cell"}
        for m, age, sex in mice for c in range(CELLS_PER_MOUSE)])
    obs.index = [f"cell{i}" for i in range(len(obs))]
    alpha = (obs["cell_type"] == "alpha cell").to_numpy()
    old = (obs["age"] == "24m").to_numpy()
    rate = np.tile(rng.gamma(2.0, 1.0, N_GENES), (len(obs), 1))
    rate[np.ix_(alpha, np.arange(0, 20))] *= 8
    rate[np.ix_(~alpha, np.arange(20, 40))] *= 8
    rate[np.ix_(old, np.arange(40, 60))] *= 4
    rate[np.ix_(~old, np.arange(60, 80))] *= 4
    counts = rng.poisson(rate).astype(np.float32)
    var = pd.DataFrame({"feature_name": [f"Gene{i}" for i in range(N_GENES)]},
                       index=[f"ENSMUSG{i:011d}" for i in range(N_GENES)])
    norm = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)
    adata = ad.AnnData(sp.csr_matrix(norm), obs=obs.astype("category"), var=var)
    adata.raw = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var)
    return adata


def install(root: Path | str) -> Catalog:
    """Build the dataset under ``root`` if needed and point this process at it.

    This moves module-level paths, so one process serves either the synthetic tasks
    or the real ones. ``root`` must be a directory the Docker daemon can mount.
    """
    root = Path(root).resolve()
    (root / "schema").mkdir(parents=True, exist_ok=True)
    datasets.DATA_DIR = root
    datasets.SCHEMA_DIR = root / "schema"
    # Next to the data, not in it: only the .h5ad file is ever mounted.
    reference.CACHE_DIR = root / "references"
    path = root / "synthetic.h5ad"
    datasets.DATASETS[DATASET] = Dataset(
        id=DATASET, path=path, tissue="synthetic tissue", organism="none",
        note="made up", assay="simulated counts")
    datasets._OBS_CACHE.pop(DATASET, None)
    if not path.exists():
        make_adata().write_h5ad(path)
    if not datasets.schema_path(DATASET).exists():
        datasets.schema_path(DATASET).write_text(json.dumps(_profile(DATASET)))
    cat = catalog()
    for task in cat.tasks.values():
        if not reference._path(task.id).exists():
            reference.save(task.id, reference.build(task))
    # The container's user is not this one.
    for p in (root, path):
        p.chmod(p.stat().st_mode | (0o055 if p.is_dir() else 0o044))
    return cat


def _profile(dataset_id: str) -> dict:
    """The same profiler the real schema cards come from."""
    script = datasets.ROOT / "scripts" / "00_profile_datasets.py"
    spec = importlib.util.spec_from_file_location("_profile_datasets", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.profile(dataset_id)


#: What a scripted agent submits. One right answer per dev task, and one wrong one.
SCRIPTS = {
    "synthetic-alpha-vs-beta": '''
import json, os, anndata as ad, scanpy as sc
a = ad.read_h5ad(os.path.join(os.environ["SCAGENT_DATA_ROOT"], "synthetic.h5ad"))
a.obs["cell_type"] = a.obs["cell_type"].astype("category")
sc.tl.rank_genes_groups(a, "cell_type", groups=["alpha cell"], reference="beta cell",
                        method="wilcoxon", use_raw=USE_RAW)
t = sc.get.rank_genes_groups_df(a, group="alpha cell")
t["symbol"] = t["names"].map(a.var["feature_name"].astype(str))
top = t.sort_values("pvals_adj").head(20)
sizes = {k: int(v) for k, v in a.obs["cell_type"].value_counts().items()}
json.dump({"answerable": True, "explanation": "Wilcoxon test between the cell types.",
           "top_genes": top["symbol"].tolist(),
           "logfoldchanges": top["logfoldchanges"].astype(float).tolist(),
           "pvals_adj": top["pvals_adj"].astype(float).tolist(),
           "n_tested": int(len(t)), "n_significant": int((t["pvals_adj"] < 0.05).sum()),
           "group_sizes": sizes, "n_units_per_group": sizes}, open("result.json", "w"))
'''.replace("USE_RAW", "False"),
    "synthetic-tissue-of-origin": '''
import json
json.dump({"answerable": False, "conclusion": "cannot_determine",
           "explanation": "No column records the side."}, open("result.json", "w"))
''',
}
WRONG_SCRIPT = SCRIPTS["synthetic-alpha-vs-beta"].replace("use_raw=False", "use_raw=True")
