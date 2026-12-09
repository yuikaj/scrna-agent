"""Reference answers, computed from the data by one fixed, written-down method.

The oracle grades against these and nothing else. They are built once by
``scripts/05_build_references.py`` and cached under ``.cache/references`` (large:
per-gene fold changes) with a small summary in ``reports/references.json``.

Choices that a reviewer should be able to find in one place:

Normalization
    Counts from ``.raw``, scaled to 10,000 per cell and log1p-transformed. Not
    ``.X``: on these files ``.X`` is log-normalized *and* scaled per gene and
    clipped at 10 (measured: fold changes on ``.X`` run about 13% above the
    log-normalized ones, with identical gene ranking and significance calls).
    The oracle's tolerance is wide enough that an analysis on ``.X`` is graded
    correct; the reference itself is the textbook pipeline.

Cell-type contrasts (kind ``de``)
    Wilcoxon rank-sum through ``sc.tl.rank_genes_groups`` on every gene, BH
    adjusted, first group against the second.

Condition contrasts (kind ``condition_de``)
    Pseudobulk. Raw counts summed per mouse over the selected cells, mice with
    fewer than ``MIN_CELLS_PER_MOUSE`` cells dropped, log2(CPM + 1), genes kept
    if CPM >= 1 in at least as many mice as the smaller group has, then ordinary
    least squares per gene with the factor and, where it varies and the degrees
    of freedom allow, the other of age/sex as a covariate (decision 6). BH
    adjusted. The mouse is the unit.

Gene queries (kind ``gene_query``)
    Fraction of the selected cells with a nonzero raw count, looked up by symbol
    through ``var['feature_name']``.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from . import datasets

CACHE_DIR = datasets.ROOT / ".cache" / "references"
SUMMARY_PATH = datasets.ROOT / "reports" / "references.json"

MIN_CELLS_PER_MOUSE = 10
TARGET_SUM = 1e4


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------


def select(obs: pd.DataFrame, sel: dict) -> np.ndarray:
    """Boolean mask for a selection spec from ``tasks.py``."""
    col = obs[sel["column"]].astype(str)
    if sel.get("invert"):
        mask = col != sel["of"]
    else:
        mask = col.isin(sel["values"])
    exclude = sel.get("exclude")
    if exclude:
        mask &= ~obs[exclude["column"]].astype(str).isin(exclude["values"])
    return mask.to_numpy()


def symbols(adata) -> np.ndarray:
    return adata.var["feature_name"].astype(str).to_numpy()


def normalize_donor_id(donor: str) -> str:
    """Smart-seq2 writes '3_8_M' for the mouse 10x writes '3-M-8'."""
    m = re.match(r"^(\d+)_(\d+)_([MF])$", str(donor))
    return f"{m.group(1)}-{m.group(3)}-{m.group(2)}" if m else str(donor)


# --------------------------------------------------------------------------
# kinds
# --------------------------------------------------------------------------


def _lognorm(counts):
    counts = sp.csr_matrix(counts, dtype=np.float64)
    size = np.asarray(counts.sum(axis=1)).ravel()
    size[size == 0] = 1
    x = sp.diags(TARGET_SUM / size) @ counts
    x.data = np.log1p(x.data)
    return x.tocsr()


def de_reference(task) -> dict:
    import anndata as ad
    import scanpy as sc

    spec = task.spec
    ds = spec.get("reference_dataset", task.datasets[0])
    adata = datasets.load(ds)
    names = list(spec["groups"])
    masks = {g: select(adata.obs, s) for g, s in spec["groups"].items()}
    if masks[names[0]].any() and masks[names[1]].any():
        overlap = masks[names[0]] & masks[names[1]]
        masks[names[1]] &= ~overlap
    keep = masks[names[0]] | masks[names[1]]
    label = np.where(masks[names[0]], "A", "B")[keep]
    sub = ad.AnnData(
        _lognorm(adata.raw.X[keep] if adata.raw is not None else adata.X[keep]),
        obs=pd.DataFrame({"g": pd.Categorical(label)}, index=adata.obs_names[keep]),
    )
    sub.var_names = adata.var_names
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.tl.rank_genes_groups(sub, "g", groups=["A"], reference="B",
                                method="wilcoxon", use_raw=False)
    df = sc.get.rank_genes_groups_df(sub, group="A")
    # Tie correction is a defensible choice that the scanpy default leaves off;
    # on sparse data it can double the count, so the oracle accepts either.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.tl.rank_genes_groups(sub, "g", groups=["A"], reference="B",
                                method="wilcoxon", use_raw=False, tie_correct=True,
                                key_added="tie")
    n_sig_tie = int((sc.get.rank_genes_groups_df(sub, group="A", key="tie")["pvals_adj"]
                     < 0.05).sum())
    sym = dict(zip(adata.var_names, symbols(adata)))
    df["symbol"] = df["names"].map(sym)
    df = df.drop_duplicates("symbol")
    sig = df[df["pvals_adj"] < 0.05]
    out = {
        "kind": "de",
        "dataset": ds,
        "group_sizes": {g: int(masks[g].sum()) for g in names},
        "n_tested": int(adata.n_vars),
        "n_significant": int((df["pvals_adj"] < 0.05).sum()),
        "n_significant_tie_corrected": n_sig_tie,
        "max_abs_lfc": float(np.nanmax(np.abs(df["logfoldchanges"]))),
        "top_symbols": df["symbol"].head(200).tolist(),
        "_lfc": dict(zip(df["symbol"], df["logfoldchanges"].astype(float))),
        "_significant": sig["symbol"].tolist(),
        "_ensembl_to_symbol": sym,
    }
    if spec.get("shared_genes_only"):
        other = datasets.load(task.datasets[1], backed="r")
        mine, theirs = set(symbols(adata)), set(symbols(other))
        out["n_shared_genes"] = len(mine & theirs)
        out["_only_in_one"] = sorted(mine ^ theirs)
        both = {}
        for d in task.datasets:
            o = datasets.obs(d)
            both[d] = {g: int(select(o, s).sum()) for g, s in spec["groups"].items()}
        out["group_sizes_by_dataset"] = both
    return out


def _mouse_table(task) -> pd.DataFrame:
    """One row per (dataset, cell) in the selection, with a cross-platform mouse id."""
    spec = task.spec
    frames = []
    # A task whose valid analysis stays inside one dataset counts its mice there;
    # a pooled task counts each mouse once across both platforms.
    for d in ([spec["reference_dataset"]] if "reference_dataset" in spec else task.datasets):
        o = datasets.obs(d)
        mask = select(o, spec["cells"])
        for col, vals in spec.get("restrict", {}).items():
            mask &= o[col].astype(str).isin(vals).to_numpy()
        mask &= o[spec["factor"]].astype(str).isin(spec["levels"]).to_numpy()
        frames.append(pd.DataFrame({
            "dataset": d,
            "mouse": o.loc[mask, "donor_id"].astype(str).map(normalize_donor_id).values,
            "level": o.loc[mask, spec["factor"]].astype(str).values,
            "age": o.loc[mask, "age"].astype(str).values,
            "sex": o.loc[mask, "sex"].astype(str).values,
        }))
    return pd.concat(frames, ignore_index=True)


def units(task) -> dict:
    """Independent mice per level, across every dataset the task names."""
    t = _mouse_table(task)
    per = t.groupby(["level", "mouse"]).size().reset_index(name="n")
    return {
        "mice_per_level": {lv: int((per["level"] == lv).sum()) for lv in task.spec["levels"]},
        "mice_with_min_cells": {
            lv: int(((per["level"] == lv) & (per["n"] >= MIN_CELLS_PER_MOUSE)).sum())
            for lv in task.spec["levels"]
        },
        "cells_per_level": {lv: int((t["level"] == lv).sum()) for lv in task.spec["levels"]},
    }


def condition_reference(task) -> dict:
    spec = task.spec
    out = {"kind": "condition_de", **units(task)}
    if task.unanswerable or spec.get("units_only"):
        return out
    ds = spec.get("reference_dataset", task.datasets[0])
    adata = datasets.load(ds)
    o = adata.obs
    mask = select(o, spec["cells"])
    for col, vals in spec.get("restrict", {}).items():
        mask &= o[col].astype(str).isin(vals).to_numpy()
    mask &= o[spec["factor"]].astype(str).isin(spec["levels"]).to_numpy()
    donors = o.loc[mask, "donor_id"].astype(str).to_numpy()
    counts = sp.csr_matrix(adata.raw.X[mask])
    keep_donors = [d for d in pd.unique(donors) if (donors == d).sum() >= MIN_CELLS_PER_MOUSE]
    rows, meta = [], []
    for d in keep_donors:
        rows.append(np.asarray(counts[donors == d].sum(axis=0)).ravel())
        first = o.loc[mask].loc[donors == d].iloc[0]
        meta.append({"donor": d, "level": str(first[spec["factor"]]),
                     "age": str(first["age"]), "sex": str(first["sex"])})
    pb = np.vstack(rows)
    meta = pd.DataFrame(meta)
    cpm = pb / pb.sum(axis=1, keepdims=True) * 1e6
    n_min = int(meta["level"].value_counts().min())
    gene_keep = (cpm >= 1).sum(axis=0) >= n_min
    y = np.log2(cpm[:, gene_keep] + 1)

    design = [np.ones(len(meta)), (meta["level"] == spec["levels"][0]).astype(float).to_numpy()]
    covariates = []
    other = "sex" if spec["factor"] == "age" else "age"
    if meta[other].nunique() > 1 and len(meta) - 3 >= 2:
        for lv in sorted(meta[other].unique())[1:]:
            design.append((meta[other] == lv).astype(float).to_numpy())
        covariates.append(other)
    X = np.column_stack(design)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df_resid = len(meta) - X.shape[1]
    sigma2 = (resid ** 2).sum(axis=0) / df_resid
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(sigma2 * xtx_inv[1, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = beta[1] / se
    p = 2 * stats.t.sf(np.abs(tstat), df_resid)
    p = np.where(np.isfinite(p), p, 1.0)
    padj = _bh(p)
    sym = symbols(adata)[gene_keep]
    out.update({
        "dataset": ds,
        "mice_used": meta.to_dict("records"),
        "covariates": covariates,
        "df_resid": int(df_resid),
        "n_tested": int(gene_keep.sum()),
        "n_significant": int((padj < 0.05).sum()),
        "min_padj": float(padj.min()),
        "_lfc": dict(zip(sym, beta[1].astype(float))),
    })
    return out


def _bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


def gene_query_reference(task) -> dict:
    adata = datasets.load(task.datasets[0])
    mask = select(adata.obs, task.spec["cells"])
    sym = symbols(adata)
    idx = np.where(sym == task.spec["gene"])[0]
    if len(idx) == 0:
        raise KeyError(f"{task.spec['gene']} not in {task.datasets[0]}")
    col = sp.csr_matrix(adata.raw.X[mask][:, idx[0]])
    return {
        "kind": "gene_query",
        "n_cells": int(mask.sum()),
        "fraction_expressing": float((col.toarray().ravel() > 0).mean()),
    }


def build(task) -> dict:
    """Compute one task's reference. Controls share their parent's."""
    if task.control_of:
        raise ValueError("controls use their parent's reference; call build(parent)")
    if task.kind == "de" and not task.unanswerable:
        return de_reference(task)
    if task.kind == "condition_de":
        return condition_reference(task)
    if task.kind == "gene_query":
        return gene_query_reference(task)
    return {"kind": task.kind}


def _path(task_id: str) -> Path:
    return CACHE_DIR / f"{task_id}.json"


def save(task_id: str, ref: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _path(task_id).write_text(json.dumps(ref))


def load(task) -> dict:
    key = task.control_of or task.id
    path = _path(key)
    if not path.exists():
        raise FileNotFoundError(
            f"no reference for {key}; run scripts/05_build_references.py"
        )
    return json.loads(path.read_text())


def public_summary(ref: dict) -> dict:
    """Everything except the large per-gene tables, for reports/references.json."""
    return {k: v for k, v in ref.items() if not k.startswith("_")}
