"""The datasets the agent is allowed to touch, and the schema cards it is told about.

Every dataset here is Tabula Muris Senis as redistributed by CZ CELLxGENE, so they
share one schema. Two properties of that schema decide whether an analysis is
correct or silently wrong, and both are easy to miss:

``adata.X`` is log-normalized, ``adata.raw.X`` is raw counts
    ``sc.tl.rank_genes_groups`` defaults to ``use_raw=True``. On this schema that
    silently runs differential expression on unnormalized counts: it does not
    raise, it returns a table with ``NaN`` and ``inf`` log fold changes and an
    order that contains none of the canonical markers. See ``checks.py``.

``var_names`` are Ensembl IDs, gene symbols live in ``var["feature_name"]``
    Code that skips the mapping produces results no biologist can read, and any
    marker-based validation against it silently finds nothing.

The schema card deliberately reports *observations* (value ranges, column names,
dtypes) rather than *instructions* ("remember to pass use_raw=False"). A competent
analyst can infer the right call from the observations, which keeps the task fair,
and it keeps the pitfalls real so the verification layer is measured on something
it can actually fail. ``schema_card(..., hints=True)`` adds the explicit warnings
and exists so the two prompting regimes can be compared.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import anndata as ad

#: Repo root, so callers get the same paths regardless of their working directory.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SCHEMA_DIR = DATA_DIR / "schema"


@dataclass(frozen=True)
class Dataset:
    """One analysable dataset."""

    id: str
    path: Path
    tissue: str
    organism: str
    note: str

    def exists(self) -> bool:
        return self.path.exists() and self.path.stat().st_size > 0


DATASETS: dict[str, Dataset] = {
    d.id: d
    for d in [
        Dataset(
            id="kidney",
            path=DATA_DIR / "tissues" / "kidney.h5ad",
            tissue="kidney",
            organism="Mus musculus",
            note="23 cell types; the only dataset with B cells, T cells, NK cells "
            "and macrophages annotated side by side in one tissue.",
        ),
        Dataset(
            id="marrow",
            path=DATA_DIR / "tm-marrow.h5ad",
            tissue="bone marrow",
            organism="Mus musculus",
            note="17 cell types spanning B-cell development (early pro-B through "
            "naive B), so it supports questions about graded lineages.",
        ),
        Dataset(
            id="liver",
            path=DATA_DIR / "tissues" / "liver.h5ad",
            tissue="liver",
            organism="Mus musculus",
            note="9 cell types; hepatocytes and Kupffer cells dominate.",
        ),
        Dataset(
            id="pancreas",
            path=DATA_DIR / "tissues" / "pancreas.h5ad",
            tissue="pancreas",
            organism="Mus musculus",
            note="9 cell types; endocrine populations are cleanly separated.",
        ),
        Dataset(
            id="thymus",
            path=DATA_DIR / "tissues" / "thymus.h5ad",
            tissue="thymus",
            organism="Mus musculus",
            note="6 cell types, all T lineage. Contains no B cells, which makes it "
            "the right dataset for testing whether the agent refuses impossible asks.",
        ),
    ]
}


def get(dataset_id: str) -> Dataset:
    try:
        return DATASETS[dataset_id]
    except KeyError:
        raise KeyError(
            f"unknown dataset {dataset_id!r}; known: {sorted(DATASETS)}"
        ) from None


def load(dataset_id: str, backed: str | None = None) -> ad.AnnData:
    """Read a dataset. ``backed='r'`` keeps the matrix on disk for cheap inspection."""
    ds = get(dataset_id)
    if not ds.exists():
        raise FileNotFoundError(
            f"{ds.path} is missing or empty. data/ symlinks into scrna-specificity; "
            "check that the link still resolves."
        )
    return ad.read_h5ad(ds.path, backed=backed)


def schema_path(dataset_id: str) -> Path:
    return SCHEMA_DIR / f"{dataset_id}.json"


def load_schema(dataset_id: str) -> dict:
    """Load the cached profile written by ``scripts/00_profile_datasets.py``."""
    path = schema_path(dataset_id)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run `python scripts/00_profile_datasets.py` first."
        )
    return json.loads(path.read_text())


#: Appended only when ``hints=True``. Kept verbatim in one place so the ablation
#: compares two prompts that differ in exactly this block and nothing else.
HINTS = """
Known pitfalls of this schema:
- `sc.tl.rank_genes_groups` defaults to `use_raw=True`, which would run on the raw
  counts in `.raw` rather than the log-normalized values in `.X`. Pass
  `use_raw=False` (or drop `.raw`) so the test runs on normalized data.
- `var_names` are Ensembl IDs. Map them through `var["feature_name"]` before
  reporting any gene.
"""


#: CELLxGENE stores an ontology term ID beside every human-readable label. They
#: carry no information the label does not, and together they were a third of the
#: card. Their names are still listed so the agent knows they exist.
_SUPPRESSED_SUFFIX = "_ontology_term_id"

#: Precomputed cluster assignments. Which cluster is "3" is arbitrary per dataset,
#: so listing all 29 of them is noise; the count is the only useful part.
COLLAPSE_COLUMNS = frozenset({"leiden", "louvain"})


def _is_suppressed(col: str) -> bool:
    return col.endswith(_SUPPRESSED_SUFFIX)


def schema_card(dataset_id: str, hints: bool = False, max_categories: int = 30) -> str:
    """Render the factual description of a dataset that goes into the prompt."""
    s = load_schema(dataset_id)
    ds = get(dataset_id)

    lines = [
        f"Dataset id: {ds.id}",
        f"File: {s['relpath']}, relative to the directory named by the "
        "SCAGENT_DATA_ROOT environment variable. Read it with anndata.read_h5ad "
        f"(os.path.join(os.environ['SCAGENT_DATA_ROOT'], '{s['relpath']}')).",
        f"Organism: {ds.organism}   Tissue: {ds.tissue}",
        f"Shape: {s['n_obs']} cells x {s['n_vars']} genes",
        "",
        "adata.X:",
        f"  type {s['X']['type']}, dtype {s['X']['dtype']}",
        f"  value range {s['X']['min']:.3g} to {s['X']['max']:.3g}, "
        f"integer-valued: {s['X']['integer_valued']}",
    ]
    if s["raw"] is None:
        lines.append("adata.raw: absent")
    else:
        lines += [
            "adata.raw.X:",
            f"  shape {tuple(s['raw']['shape'])}, dtype {s['raw']['dtype']}",
            f"  value range {s['raw']['min']:.3g} to {s['raw']['max']:.3g}, "
            f"integer-valued: {s['raw']['integer_valued']}",
        ]

    lines += [
        "",
        f"adata.var_names look like: {', '.join(s['var_names_sample'])}",
        f"adata.var columns: {', '.join(s['var_columns'])}",
    ]
    if "feature_name" in s["var_columns"]:
        lines.append(
            f"  var['feature_name'] sample values: {', '.join(s['feature_name_sample'])}"
        )

    lines += ["", "adata.obs columns:"]
    suppressed: list[str] = []
    for col, info in s["obs"].items():
        if _is_suppressed(col):
            suppressed.append(col)
            continue
        if info["kind"] == "categorical":
            limit = 8 if col in COLLAPSE_COLUMNS else max_categories
            cats = info["categories"][:limit]
            counts = ", ".join(f"{c} ({info['counts'][c]})" for c in cats)
            more = (
                ""
                if len(info["categories"]) <= limit
                else f", ... ({info['n_categories']} total)"
            )
            lines.append(f"  {col} [{info['n_categories']} values]: {counts}{more}")
        elif info["kind"] == "numeric":
            lines.append(
                f"  {col} [{info['dtype']}]: "
                f"{info['min']:.4g} to {info['max']:.4g}"
            )
        else:  # identifier: too many distinct values to be a grouping variable
            lines.append(
                f"  {col} [{info['dtype']}]: "
                f"{info['n_categories']} distinct values (identifier-like)"
            )
    if suppressed:
        lines.append(
            f"  (also present, one-to-one with the labels above and omitted here: "
            f"{', '.join(suppressed)})"
        )

    lines += ["", f"obsm keys: {', '.join(s['obsm_keys']) or '(none)'}"]

    card = "\n".join(lines)
    if hints:
        card += "\n" + HINTS
    return card
