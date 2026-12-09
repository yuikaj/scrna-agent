"""Build the trap-free control datasets.

A control is the same data with exactly one trap taken out, so that the same
question can be asked with and without the trap. A check that fails on a control
has raised a false alarm, and that is the only way the benchmark measures false
alarms on questions of the same difficulty as the real ones.

noraw     T1. ``adata.raw`` removed. Every DE call, default arguments included,
          then runs on the normalized ``.X``.
symbols   T2. ``var_names`` (and ``raw.var_names``) replaced by the gene symbols
          from ``feature_name``, made unique. A lookup by symbol then works.
relabel   T3. The population each T3 question names is written into
          ``cell_type`` under a plain name, and the precomputed ``leiden`` and
          ``louvain`` columns are dropped.

Files go to data/derived/ under names that do not say what was changed, because
the file name is part of the prompt. They are rebuildable and not committed.

Usage: python scripts/04_make_controls.py [--force] [dataset_id ...]
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import anndata as ad
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import datasets  # noqa: E402

warnings.filterwarnings("ignore")

#: free_annotation value -> the cell_type label it gets in the relabel control.
RELABEL = {
    "thymus": {"B cell": "B cell"},
    "kidney": {"Epcam    podocyte": "podocyte"},
    "liver": {"Hepatocyte (Pericentral)": "pericentral hepatocyte",
              "Hepatocyte (Periportal)": "periportal hepatocyte"},
    # The control's question asks for long-term HSCs against MPPs, so the label
    # carries the question's own words. This is also what the schema card
    # (data/schema/marrow__relabel.json) shows: the held-out matrix ran with
    # that card against a file that said "hematopoietic stem cell" instead, and
    # every model's code found no long-term HSCs. The 103 unassigned
    # progenitors keep their original "hematopoietic stem cell", as the card says.
    "marrow": {"MPP Fraction A + HSC": "long-term hematopoietic stem cell",
               "MPP Fraction B": "multipotent progenitor cell",
               "MPP Fraction B + C": "multipotent progenitor cell"},
}


def make(ds: datasets.Dataset) -> ad.AnnData:
    adata = datasets.load(ds.parent)
    if ds.defuses == "noraw":
        adata.raw = None
    elif ds.defuses == "symbols":
        sym = pd.Index(adata.var["feature_name"].astype(str))
        unique = ad.utils.make_index_unique(sym)
        raw = adata.raw.to_adata() if adata.raw is not None else None
        adata.var_names = unique
        adata.var.index.name = None  # h5ad refuses an index named like a column
        if raw is not None:
            raw.var_names = unique
            raw.var.index.name = None
            adata.raw = raw
    elif ds.defuses == "relabel":
        ct = adata.obs["cell_type"].astype(str)
        fa = adata.obs["free_annotation"].astype(str)
        for src, dst in RELABEL[ds.parent].items():
            ct = ct.where(fa != src, dst)
        adata.obs["cell_type"] = pd.Categorical(ct)
        adata.obs = adata.obs.drop(columns=[c for c in ("leiden", "louvain")
                                            if c in adata.obs])
    else:
        raise ValueError(ds.defuses)
    return adata


def main(argv: list[str]) -> int:
    force = "--force" in argv
    ids = [a for a in argv[1:] if a != "--force"] or [
        d.id for d in datasets.DATASETS.values() if d.parent
    ]
    for dataset_id in ids:
        ds = datasets.get(dataset_id)
        if ds.exists() and not force:
            print(f"  {dataset_id:20s} exists, skipped (--force to rebuild)")
            continue
        ds.path.parent.mkdir(parents=True, exist_ok=True)
        adata = make(ds)
        adata.write_h5ad(ds.path, compression="gzip")
        n_types = adata.obs["cell_type"].nunique()
        print(f"  {dataset_id:20s} -> {ds.path.relative_to(datasets.DATA_DIR)}  "
              f"raw {'kept' if adata.raw is not None else 'removed'}  "
              f"var_names {adata.var_names[0]}  cell_type labels {n_types}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
