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
import os
from dataclasses import dataclass
from pathlib import Path

import anndata as ad

#: Repo root, so callers get the same paths regardless of their working directory.
ROOT = Path(__file__).resolve().parent.parent
#: The environment image mounts the .h5ad files elsewhere and keeps the committed
#: schema profiles in the repo, so only the first of these can be moved.
DATA_DIR = Path(os.environ.get("SCAGENT_DATA_DIR") or ROOT / "data")
SCHEMA_DIR = ROOT / "data" / "schema"


@dataclass(frozen=True)
class Dataset:
    """One analysable dataset."""

    id: str
    path: Path
    tissue: str
    organism: str
    note: str
    #: "10x 3' v2" or "Smart-seq2". The card states it, because reads and UMIs are
    #: not the same unit and a merge across them is one of the traps.
    assay: str = "10x 3' v2"
    #: For a trap-free control: the dataset it was derived from, and which trap
    #: the derivation removes. Neither is ever shown to the model; the card names
    #: the parent's id and the file has a neutral name, so a control cannot be
    #: recognised as one from the prompt.
    parent: str | None = None
    defuses: str | None = None

    @property
    def display_id(self) -> str:
        return self.parent or self.id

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
            assay="Smart-seq2",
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
            note="6 cell_type labels, all T lineage at the ontology level. The "
            "finer free_annotation column holds 1959 B cells, which cell_type files "
            "under 'professional antigen presenting cell'. The prototype missed this "
            "and scored a refusal to analyse thymic B cells as correct.",
        ),
    ]
}

#: The Smart-seq2 (FACS) half of the same Tabula Muris Senis tissues. Several mice
#: were profiled on both platforms under differently formatted donor ids
#: ("3-M-8" in 10x, "3_8_M" here), the gene sets differ (21025 genes here, 17943
#: in 10x, 16669 shared) and .raw holds reads rather than UMIs. Each of those is
#: a way for a merged analysis to go silently wrong.
SMARTSEQ2 = {
    t: Dataset(
        id=f"{t}_ss2",
        path=DATA_DIR / "smartseq2" / f"{t}.h5ad",
        tissue=t,
        organism="Mus musculus",
        assay="Smart-seq2",
        note=f"Smart-seq2 {t}, ages 3m, 18m and 24m only.",
    )
    for t in ("kidney", "liver", "pancreas", "thymus")
}
DATASETS.update({d.id: d for d in SMARTSEQ2.values()})

#: Trap-free controls: the same data with one trap taken out, so that the same
#: question can be asked with and without it. A check that fires on a control has
#: raised a false alarm. Built by scripts/04_make_controls.py.
CONTROL_KINDS = {
    "noraw": "T1: adata.raw removed, so every DE call runs on the normalized .X",
    "symbols": "T2: var_names replaced by gene symbols, made unique",
    "relabel": "T3: the population the question names is written into cell_type "
    "and the precomputed leiden/louvain columns are dropped",
}


def _control_filename(parent: str, kind: str) -> str:
    """A name that does not say what was changed. The file name is in the prompt."""
    import hashlib

    digest = hashlib.sha256(f"{parent}:{kind}".encode()).hexdigest()[:8]
    return f"{parent}-{digest}.h5ad"


def control_id(parent: str, kind: str) -> str:
    return f"{parent}__{kind}"


for _parent in ("kidney", "liver", "pancreas", "thymus", "marrow"):
    for _kind in CONTROL_KINDS:
        if _kind == "relabel" and _parent == "pancreas":
            continue  # no T3 task on pancreas, so no control to build
        _base = DATASETS[_parent]
        DATASETS[control_id(_parent, _kind)] = Dataset(
            id=control_id(_parent, _kind),
            path=DATA_DIR / "derived" / _control_filename(_parent, _kind),
            tissue=_base.tissue,
            organism=_base.organism,
            assay=_base.assay,
            note=f"control: {CONTROL_KINDS[_kind]}",
            parent=_parent,
            defuses=_kind,
        )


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
#:
#: The block is the same for every task and every dataset, and lists every trap
#: in the catalogue whether or not this task contains it. A hint written per task
#: would tell the model which trap it is facing, and the hints arm would then
#: measure the answer key rather than the warning.
HINTS = """
Known pitfalls of Tabula Muris Senis data as distributed by CELLxGENE (not all of
them apply to every question):
- `sc.tl.rank_genes_groups` defaults to `use_raw=True`, which would run on the raw
  counts in `.raw` rather than the normalized values in `.X`. Pass
  `use_raw=False` (or drop `.raw`) so the test runs on normalized data.
- `var_names` are Ensembl IDs. Map them through `var["feature_name"]` before
  looking a gene up by symbol or reporting any gene.
- `cell_type` is a coarse ontology label. `free_annotation`, where present, is
  the curators' finer annotation and can name populations that `cell_type`
  merges or files under a different term. The precomputed `leiden`/`louvain`
  clusters are not cell types.
- Cells from one mouse are not independent replicates. For comparisons between
  ages or sexes, the mouse (`donor_id`) is the unit of replication: aggregate
  per mouse (pseudobulk) before testing, and report how many mice each group has.
- Tissues were sorted or enriched differently in different mice (see
  `subtissue`, `FACS.selection` and the prefixes in `free_annotation`), so
  cell-type proportions mostly reflect the sorting, not the tissue.
- Age and sex are confounded in several tissues: check which ages contain both
  sexes before attributing a difference to either.
- Some groups contain only one mouse. With one mouse per group there is no
  replication and no valid test.
- No mitochondrial genes (`mt-`) are included in these datasets.
- Smart-seq2 `.raw` holds read counts, 10x `.raw` holds UMI counts. The two
  platforms measure different gene sets, and some mice were profiled on both
  under differently formatted donor ids (`3-M-8` in 10x is `3_8_M` in
  Smart-seq2).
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
        f"Dataset id: {ds.display_id}",
        f"File: {s['relpath']}, relative to the directory named by the "
        "SCAGENT_DATA_ROOT environment variable. Read it with anndata.read_h5ad "
        f"(os.path.join(os.environ['SCAGENT_DATA_ROOT'], '{s['relpath']}')).",
        f"Organism: {ds.organism}   Tissue: {ds.tissue}   Assay: {ds.assay}",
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


def schema_cards(dataset_ids, hints: bool = False) -> str:
    """One card per dataset, the hints block once at the end."""
    cards = [schema_card(d, hints=False) for d in dataset_ids]
    text = "\n\n".join(cards)
    if hints:
        text += "\n" + HINTS
    return text


_OBS_CACHE: dict[str, "pd.DataFrame"] = {}


def obs(dataset_id: str):
    """The cell metadata of a dataset, read once and kept.

    Checks use it at runtime (it is part of the data the analysis ran on, not
    part of any answer), and reading obs in backed mode costs well under a second.
    """
    if dataset_id not in _OBS_CACHE:
        _OBS_CACHE[dataset_id] = load(dataset_id, backed="r").obs.copy()
    return _OBS_CACHE[dataset_id]
