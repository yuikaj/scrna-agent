"""Profile every dataset once and cache the result as JSON.

The schema card that goes into each prompt is rendered from these files rather
than by opening the .h5ad, for three reasons: prompts stay byte-identical across
runs (so caching and replication mean something), building a prompt costs
milliseconds instead of half a minute, and the exact description the model saw is
committed alongside the results.

Value ranges are computed on the full matrix, not a sample. Reading them from a
head slice was the first version and it under-reported the maximum, which is the
single number a reader needs to tell counts from log-normalized values.

Usage: python scripts/00_profile_datasets.py [dataset_id ...]
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scagent import datasets  # noqa: E402

warnings.filterwarnings("ignore")

#: Above this many distinct values a column is an identifier, not a grouping
#: variable, and listing its values would flood the prompt.
MAX_CATEGORIES = 60


def _matrix_stats(X) -> dict:
    """Min, max and integrality of a matrix, without densifying it."""
    if sp.issparse(X):
        data = X.data
        # An all-explicit-nonzero sparse matrix still has implicit zeros.
        lo = float(min(data.min(), 0.0)) if data.size else 0.0
        hi = float(max(data.max(), 0.0)) if data.size else 0.0
        integral = bool(np.allclose(data, np.round(data))) if data.size else True
    else:
        A = np.asarray(X)
        lo, hi = float(A.min()), float(A.max())
        integral = bool(np.allclose(A, np.round(A)))
    return {
        "type": type(X).__name__,
        "dtype": str(X.dtype),
        "min": lo,
        "max": hi,
        "integer_valued": integral,
    }


def _obs_profile(obs: pd.DataFrame) -> dict:
    out: dict[str, dict] = {}
    for col in obs.columns:
        s = obs[col]
        if pd.api.types.is_numeric_dtype(s) and not isinstance(
            s.dtype, pd.CategoricalDtype
        ):
            out[col] = {
                "kind": "numeric",
                "dtype": str(s.dtype),
                "min": float(s.min()),
                "max": float(s.max()),
            }
            continue
        vc = s.astype(str).value_counts()
        if len(vc) > MAX_CATEGORIES:
            # Identifier-like; record the shape but not the values.
            out[col] = {
                "kind": "identifier",
                "dtype": str(s.dtype),
                "n_categories": int(len(vc)),
                "categories": [],
                "counts": {},
            }
            continue
        out[col] = {
            "kind": "categorical",
            "dtype": str(s.dtype),
            "n_categories": int(len(vc)),
            "categories": [str(k) for k in vc.index],
            "counts": {str(k): int(v) for k, v in vc.items()},
        }
    return out


def profile(dataset_id: str) -> dict:
    ds = datasets.get(dataset_id)
    adata = datasets.load(dataset_id)

    prof = {
        "id": ds.id,
        # Relative to the data root, which is the only path the sandbox exposes.
        "relpath": str(ds.path.relative_to(datasets.DATA_DIR)),
        "tissue": ds.tissue,
        "organism": ds.organism,
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "X": _matrix_stats(adata.X),
        "raw": None,
        "var_columns": [str(c) for c in adata.var.columns],
        "var_names_sample": [str(v) for v in adata.var_names[:3]],
        "obsm_keys": [str(k) for k in adata.obsm.keys()],
        "obs": _obs_profile(adata.obs),
    }
    if adata.raw is not None:
        prof["raw"] = {
            "shape": [int(adata.raw.shape[0]), int(adata.raw.shape[1])],
            **_matrix_stats(adata.raw.X),
        }
    if "feature_name" in adata.var.columns:
        prof["feature_name_sample"] = [
            str(v) for v in adata.var["feature_name"].astype(str)[:5]
        ]
    return prof


def main(argv: list[str]) -> int:
    ids = argv[1:] or list(datasets.DATASETS)
    datasets.SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    for dataset_id in ids:
        ds = datasets.get(dataset_id)
        if not ds.exists():
            print(f"  skip {dataset_id}: {ds.path} missing or empty")
            continue
        prof = profile(dataset_id)
        out = datasets.schema_path(dataset_id)
        out.write_text(json.dumps(prof, indent=2, sort_keys=True) + "\n")
        raw_desc = (
            f"raw max {prof['raw']['max']:.6g}" if prof["raw"] else "raw absent"
        )
        print(
            f"  {dataset_id:10s} {prof['n_obs']:6d} x {prof['n_vars']:5d}  "
            f"X max {prof['X']['max']:.4g}  {raw_desc}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
