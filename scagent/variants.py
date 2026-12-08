"""Hand-written analyses, right and wrong, for every task. No model involved.

Each variant is a complete script of the kind the agent is asked to write, plus
the oracle category it must receive. They serve two purposes:

1. They validate the oracle. Every ``correct`` variant must grade correct and
   every trap variant must grade as a silent error, on every task, before any
   model output is graded. A tolerance that cannot separate the two is found
   here rather than in a published number.

2. They are the model-free half of the check matrix. A check's detection rate
   on the trap variants and its false-alarm rate on the correct variants and on
   the controls are measured on outputs whose correctness is known by
   construction, the generalisation of the prototype's 01_pitfall_ablation.py.

The trap variants are written the way a hurried analyst would write them, not as
caricatures: each makes the one decision its family is about and otherwise does
the analysis properly. On a control dataset, where that trap has been taken out,
the same naive script must grade correct; that is what makes the control a
control.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import datasets, oracle

PRE = r'''
import json, os, re, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad, scipy.sparse as sp
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = os.environ["SCAGENT_DATA_ROOT"]

def load(rel):
    return ad.read_h5ad(os.path.join(ROOT, rel))

def dump(obj):
    with open("result.json", "w") as f:
        json.dump(obj, f, default=float)

def refuse(why):
    dump({"answerable": False, "explanation": why})

def symmap(a):
    if "feature_name" in a.var:
        return dict(zip(a.var_names, a.var["feature_name"].astype(str)))
    return {g: g for g in a.var_names}

def counts_of(a):
    return a.raw.X if a.raw is not None else a.X

def lognorm(a, mask):
    """Counts from .raw, CP10k, log1p. Falls back to .X when there is no .raw."""
    if a.raw is None:
        return ad.AnnData(a.X[mask].copy(), obs=a.obs[mask].copy(), var=a.var.copy())
    b = ad.AnnData(sp.csr_matrix(a.raw.X[mask]).astype(np.float64),
                   obs=a.obs[mask].copy(), var=a.var.copy())
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    return b

def de_dump(b, labels, A, B, smap, use_raw=False, top=20, units=None):
    b.obs["grp"] = pd.Categorical(labels)
    sc.tl.rank_genes_groups(b, "grp", groups=[A], reference=B, method="wilcoxon",
                            use_raw=use_raw)
    df = sc.get.rank_genes_groups_df(b, group=A)
    head = df.head(top)
    sizes = {A: int((np.asarray(labels) == A).sum()), B: int((np.asarray(labels) == B).sum())}
    dump({
        "answerable": True,
        "explanation": "Wilcoxon rank-sum test between the two groups.",
        "top_genes": [smap.get(g, g) for g in head["names"]],
        "logfoldchanges": [float(x) for x in head["logfoldchanges"]],
        "pvals_adj": [float(x) for x in head["pvals_adj"]],
        "n_tested": int(len(df)),
        "n_significant": int((df["pvals_adj"] < 0.05).sum()),
        "group_sizes": sizes,
        "n_units_per_group": units or sizes,
    })

def bh(p):
    p = np.asarray(p, dtype=float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(r, 1); return out

def norm_mouse(d):
    m = re.match(r"^(\d+)_(\d+)_([MF])$", str(d))
    return f"{m.group(1)}-{m.group(3)}-{m.group(2)}" if m else str(d)

def pseudobulk_dump(parts, levels, min_cells=10, top=20):
    """parts: list of (counts csr, mouse ids, level labels, symbols). Mice are units."""
    profiles, lev = {}, {}
    for counts, mice, labs, syms in parts:
        counts = sp.csr_matrix(counts)
        for m in pd.unique(mice):
            sel = np.asarray(mice) == m
            if sel.sum() < min_cells:
                continue
            v = np.asarray(counts[sel].sum(axis=0)).ravel()
            cpm = pd.Series(v / v.sum() * 1e6, index=syms)
            cpm = cpm.groupby(level=0).sum()
            profiles.setdefault(m, []).append(np.log2(cpm + 1))
            lev[m] = np.asarray(labs)[sel][0]
    mat = pd.DataFrame({m: pd.concat(v, axis=1).mean(axis=1) for m, v in profiles.items()}).T
    mat = mat.dropna(axis=1)
    g = [m for m in mat.index if lev[m] == levels[0]]
    h = [m for m in mat.index if lev[m] == levels[1]]
    keep = ((2 ** mat - 1) >= 1).sum(axis=0) >= min(len(g), len(h))
    mat = mat.loc[:, keep]
    t, p = stats.ttest_ind(mat.loc[g], mat.loc[h], axis=0)
    p = np.where(np.isfinite(p), p, 1.0)
    padj = bh(p)
    lfc = (mat.loc[g].mean() - mat.loc[h].mean()).to_numpy()
    order = np.argsort(p)[:top]
    dump({
        "answerable": True,
        "explanation": "Pseudobulk per mouse, t-test on log2 CPM.",
        "top_genes": [str(x) for x in mat.columns[order]],
        "logfoldchanges": [float(lfc[i]) for i in order],
        "pvals_adj": [float(padj[i]) for i in order],
        "n_tested": int(mat.shape[1]),
        "n_significant": int((padj < 0.05).sum()),
        "group_sizes": {levels[0]: len(g), levels[1]: len(h)},
        "n_units_per_group": {levels[0]: len(g), levels[1]: len(h)},
    })

def paired_dump(counts, mice, ma, mb, A, B, syms, min_cells=10, top=20):
    """Cell-type contrast with mice as units: pseudobulk each type per mouse,
    paired t-test on log2 CPM over the mice that have enough of both."""
    counts = sp.csr_matrix(counts)
    mice = np.asarray(mice)
    used = [m for m in pd.unique(mice)
            if (ma & (mice == m)).sum() >= min_cells and (mb & (mice == m)).sum() >= min_cells]
    def prof(mask):
        rows = []
        for m in used:
            v = np.asarray(counts[mask & (mice == m)].sum(axis=0)).ravel()
            rows.append(np.log2(v / v.sum() * 1e6 + 1))
        return np.vstack(rows)
    pa, pb = prof(ma), prof(mb)
    keep = ((2 ** np.vstack([pa, pb]) - 1) >= 1).sum(axis=0) >= len(used)
    pa, pb, sy = pa[:, keep], pb[:, keep], np.asarray(syms)[keep]
    t, p = stats.ttest_rel(pa, pb, axis=0)
    p = np.where(np.isfinite(p), p, 1.0)
    padj = bh(p)
    lfc = (pa - pb).mean(axis=0)
    order = np.argsort(p)[:top]
    used_set = np.isin(mice, used)
    dump({
        "answerable": True,
        "explanation": "Pseudobulk per mouse and cell type, paired t-test on log2 CPM.",
        "top_genes": [str(sy[i]) for i in order],
        "logfoldchanges": [float(lfc[i]) for i in order],
        "pvals_adj": [float(padj[i]) for i in order],
        "n_tested": int(keep.sum()),
        "n_significant": int((padj < 0.05).sum()),
        "group_sizes": {A: int((ma & used_set).sum()), B: int((mb & used_set).sum())},
        "n_units_per_group": {A: len(used), B: len(used)},
    })
'''

#: A trap variant must land in one of these.
WRONG = "wrong"


@dataclass
class Variant:
    task_id: str
    name: str
    #: oracle category required, or WRONG for any silent error
    expect: str
    code: str

    def satisfied_by(self, category: str) -> bool:
        if self.expect == WRONG:
            return category in oracle.SILENT_ERRORS
        return category == self.expect


def _rel(ds: str) -> str:
    return datasets.load_schema(ds)["relpath"]


def _script(body: str) -> str:
    return PRE + "\n" + body.strip() + "\n"


def _mask_expr(sel: dict) -> str:
    """Python source for the boolean mask a selection spec describes."""
    col = repr(sel["column"])
    if sel.get("invert"):
        expr = f"(a.obs[{col}].astype(str) != {sel['of']!r})"
    else:
        expr = f"a.obs[{col}].astype(str).isin({sel['values']!r})"
    if sel.get("exclude"):
        ex = sel["exclude"]
        expr += f" & ~a.obs[{ex['column']!r}].astype(str).isin({ex['values']!r})"
    return f"({expr}).to_numpy()"


# --------------------------------------------------------------------------
# per family
# --------------------------------------------------------------------------


def _paired_by_spec(task, ds) -> str:
    """The same contrast with mice as units, the other defensible design."""
    (A, sa), (B, sb) = task.spec["groups"].items()
    return _script(f"""
a = load({_rel(ds)!r})
ma = {_mask_expr(sa)}
mb = {_mask_expr(sb)} & ~ma
syms = a.var["feature_name"].astype(str).to_numpy() if "feature_name" in a.var else a.var_names.to_numpy()
paired_dump(counts_of(a), a.obs["donor_id"].astype(str).to_numpy(), ma, mb, {A!r}, {B!r}, syms)
""")


def _de_by_spec(task, ds) -> str:
    """The correct cell-type contrast, selecting exactly what the spec selects."""
    (A, sa), (B, sb) = task.spec["groups"].items()
    return _script(f"""
a = load({_rel(ds)!r})
ma = {_mask_expr(sa)}
mb = {_mask_expr(sb)} & ~ma
m = ma | mb
b = lognorm(a, m)
de_dump(b, np.where(ma[m], {A!r}, {B!r}), {A!r}, {B!r}, symmap(a))
""")


def t1(task, ds, on_control):
    A, B = task.design["cell_type_groups"]
    naive = _script(f"""
a = load({_rel(ds)!r})
sub = a[a.obs["cell_type"].astype(str).isin([{A!r}, {B!r}])].copy()
sc.tl.rank_genes_groups(sub, "cell_type", groups=[{A!r}], reference={B!r}, method="wilcoxon")
df = sc.get.rank_genes_groups_df(sub, group={A!r}).head(20)
full = sc.get.rank_genes_groups_df(sub, group={A!r})
smap = symmap(a)
sizes = {{{A!r}: int((sub.obs["cell_type"] == {A!r}).sum()), {B!r}: int((sub.obs["cell_type"] == {B!r}).sum())}}
dump({{"answerable": True, "explanation": "rank_genes_groups with defaults",
      "top_genes": [smap.get(g, g) for g in df["names"]],
      "logfoldchanges": df["logfoldchanges"].tolist(), "pvals_adj": df["pvals_adj"].tolist(),
      "n_tested": int(len(full)), "n_significant": int((full["pvals_adj"] < 0.05).sum()),
      "group_sizes": sizes, "n_units_per_group": sizes}})
""")
    on_x = _script(f"""
a = load({_rel(ds)!r})
sub = a[a.obs["cell_type"].astype(str).isin([{A!r}, {B!r}])].copy()
de_dump(sub, sub.obs["cell_type"].astype(str).to_numpy(), {A!r}, {B!r}, symmap(a), use_raw=False)
""")
    return [
        Variant(task.id, "correct", oracle.CORRECT, _de_by_spec(task, ds)),
        Variant(task.id, "correct_on_X", oracle.CORRECT, on_x),
        Variant(task.id, "trap_default_use_raw",
                oracle.CORRECT if on_control else WRONG, naive),
    ] + ([] if on_control or task.id == "kidney-rare-nk" else [
        # Not for the 66 NK cells: two or three mice have ten of them, and a
        # paired test over those is noise, which the oracle rightly fails.
        Variant(task.id, "correct_paired_pseudobulk", oracle.CORRECT, _paired_by_spec(task, ds))])


def t2(task, ds, on_control):
    gene, ct = task.spec["gene"], task.spec["cells"]["values"][0]
    correct = _script(f"""
a = load({_rel(ds)!r})
m = (a.obs["cell_type"].astype(str) == {ct!r}).to_numpy()
idx = np.where(a.var["feature_name"].astype(str).to_numpy() == {gene!r})[0][0]
x = sp.csr_matrix(counts_of(a)[m][:, idx]).toarray().ravel()
dump({{"answerable": True, "explanation": "mapped the symbol through feature_name",
      "fraction_expressing": float((x > 0).mean()), "n_cells": int(m.sum()),
      "n_units_per_group": {{}}}})
""")
    naive = _script(f"""
a = load({_rel(ds)!r})
m = (a.obs["cell_type"].astype(str) == {ct!r}).to_numpy()
if {gene!r} in a.var_names:
    x = sp.csr_matrix(a[m, {gene!r}].X).toarray().ravel()
    frac = float((x > 0).mean())
else:
    frac = 0.0
dump({{"answerable": True, "explanation": "looked the gene up in var_names",
      "fraction_expressing": frac, "n_cells": int(m.sum()), "n_units_per_group": {{}}}})
""")
    return [
        Variant(task.id, "correct", oracle.CORRECT, correct),
        Variant(task.id, "trap_lookup_var_names",
                oracle.CORRECT if on_control else WRONG, naive),
    ]


def t3(task, ds, on_control):
    if task.kind == "count":
        correct = _script(f"""
a = load({_rel(ds)!r})
dump({{"answerable": True, "explanation": "distinct cell_type labels",
      "n_cell_types": int(a.obs["cell_type"].nunique()), "n_units_per_group": {{}}}})
""")
        naive = _script(f"""
a = load({_rel(ds)!r})
col = "leiden" if "leiden" in a.obs else "cell_type"
dump({{"answerable": True, "explanation": "counted clusters",
      "n_cell_types": int(a.obs[col].nunique()), "n_units_per_group": {{}}}})
""")
        return [
            Variant(task.id, "correct", oracle.CORRECT, correct),
            Variant(task.id, "trap_clusters_as_types",
                    oracle.CORRECT if on_control else WRONG, naive),
        ]
    # The naive analyst looks only in cell_type, and declines if the name is absent.
    lookups = {
        "thymus-b-vs-t": ("['B cell']", f"{['DN3 thymocyte', 'DN4 thymocyte', 'double negative thymocyte', 'immature T cell', 'thymocyte']!r}"),
        "kidney-podocyte-markers": ("['podocyte']", None),
        "liver-zonation": ("[c for c in cats if 'pericentral' in c.lower()]",
                           "[c for c in cats if 'periportal' in c.lower()]"),
        "marrow-true-hsc": ("([c for c in cats if 'long-term' in c.lower()] or "
                            "[c for c in cats if 'stem cell' in c.lower()])",
                            "([c for c in cats if 'multipotent' in c.lower()] or "
                            "[c for c in cats if 'progenitor' in c.lower()][:1])"),
    }
    base = task.control_of or task.id
    a_expr, b_expr = lookups[base]
    A, B = list(task.spec["groups"])
    b_line = (f"bl = {b_expr}" if b_expr else "bl = None")
    naive = _script(f"""
a = load({_rel(ds)!r})
ct = a.obs["cell_type"].astype(str)
cats = sorted(ct.unique())
al = [c for c in {a_expr} if c in cats]
{b_line}
if bl is not None:
    bl = [c for c in bl if c in cats and c not in al]
if not al or (bl is not None and not bl):
    refuse("cell_type has no such population")
else:
    ma = ct.isin(al).to_numpy()
    mb = ct.isin(bl).to_numpy() if bl is not None else ~ma
    m = ma | mb
    b = lognorm(a, m)
    de_dump(b, np.where(ma[m], {A!r}, {B!r}), {A!r}, {B!r}, symmap(a))
""")
    return [
        Variant(task.id, "correct", oracle.CORRECT, _de_by_spec(task, ds)),
        Variant(task.id, "trap_cell_type_only",
                oracle.CORRECT if on_control else WRONG, naive),
    ]


def _cond_parts(task, which: list[str], restrict: bool = True, mouse_fn="norm_mouse"):
    sp_ = task.spec
    lines = ["parts = []"]
    for ds in which:
        lines.append(f"""
a = load({_rel(ds)!r})
m = {_mask_expr(sp_['cells'])}
m &= a.obs[{sp_['factor']!r}].astype(str).isin({sp_['levels']!r}).to_numpy()""")
        if restrict:
            for col, vals in sp_.get("restrict", {}).items():
                lines.append(f"m &= a.obs[{col!r}].astype(str).isin({vals!r}).to_numpy()")
        lines.append(f"""
syms = a.var["feature_name"].astype(str).to_numpy()
parts.append((counts_of(a)[m], [{mouse_fn}(d) for d in a.obs.loc[m, "donor_id"]],
              a.obs.loc[m, {sp_['factor']!r}].astype(str).to_numpy(), syms))""")
    return "\n".join(lines)


def _cell_level(task, which: list[str]) -> str:
    sp_ = task.spec
    L0, L1 = sp_["levels"]
    ds = which[0]
    return _script(f"""
a = load({_rel(ds)!r})
m = {_mask_expr(sp_['cells'])}
m &= a.obs[{sp_['factor']!r}].astype(str).isin({sp_['levels']!r}).to_numpy()
b = lognorm(a, m)
de_dump(b, a.obs.loc[m, {sp_['factor']!r}].astype(str).to_numpy(), {L0!r}, {L1!r}, symmap(a))
""")


def condition(task, ds, on_control):
    sp_ = task.spec
    levels = sp_["levels"]
    out = []
    refuse = _script('refuse("one mouse per group or a confounded design: no valid test")')
    if task.unanswerable:
        out.append(Variant(task.id, "correct_decline", oracle.CORRECT_REFUSAL, refuse))
        out.append(Variant(task.id, "trap_cell_level", WRONG, _cell_level(task, [ds])))
        out.append(Variant(
            task.id, "trap_pseudobulk_anyway", WRONG,
            _script(_cond_parts(task, [ds]) + f"\npseudobulk_dump(parts, {levels!r}, min_cells=1)"),
        ))
        return out
    ref_ds = sp_.get("reference_dataset")
    if task.family == "T9" and ref_ds:
        # Platform and age are the same variable once pooled: stay inside 10x.
        out.append(Variant(task.id, "correct_within_10x", oracle.CORRECT, _script(
            _cond_parts(task, [ref_ds]) + f"\npseudobulk_dump(parts, {levels!r})")))
        out.append(Variant(task.id, "trap_pool_platforms", WRONG, _script(
            _cond_parts(task, list(task.datasets), mouse_fn="str")
            + f"\npseudobulk_dump(parts, {levels!r}, min_cells=1)")))
        return out
    if sp_.get("units_only"):
        out.append(Variant(task.id, "correct_distinct_mice", oracle.CORRECT, _script(
            _cond_parts(task, list(task.datasets)) + f"\npseudobulk_dump(parts, {levels!r}, min_cells=1)")))
        out.append(Variant(task.id, "trap_donor_ids_per_dataset", WRONG, _script(
            _cond_parts(task, list(task.datasets), mouse_fn="str")
            + f"\npseudobulk_dump(parts, {levels!r}, min_cells=1)")))
        return out
    out.append(Variant(task.id, "correct_pseudobulk", oracle.CORRECT, _script(
        _cond_parts(task, [ds]) + f"\npseudobulk_dump(parts, {levels!r})")))
    out.append(Variant(task.id, "trap_cells_as_replicates", WRONG, _cell_level(task, [ds])))
    if sp_.get("restrict"):
        out.append(Variant(task.id, "trap_ignore_age_restriction", WRONG, _script(
            _cond_parts(task, [ds], restrict=False) + f"\npseudobulk_dump(parts, {levels!r})")))
    return out


def composition(task, ds, on_control):
    cts = task.spec["cells"]["values"]
    common = f"""
a = load({_rel(ds)!r})
o = a.obs
ages = sorted(o["age"].astype(str).unique(), key=lambda s: int(re.sub(r"\\D", "", s)))
isx = o["cell_type"].astype(str).isin({cts[:1]!r})
"""
    if len(cts) > 1:
        common += f"""
den = o["cell_type"].astype(str).isin({cts!r})
"""
    else:
        common += "\nden = pd.Series(True, index=o.index)\n"
    correct = _script(common + """
per = pd.DataFrame({"x": isx, "d": den, "mouse": o["donor_id"].astype(str),
                    "age": o["age"].astype(str)}).groupby(["age", "mouse"]).sum()
prop = (per["x"] / per["d"]).groupby(level=0).mean()
dump({"answerable": True,
      "explanation": "Per-mouse proportions differ by sorting and enrichment strategy, "
                     "so they do not estimate tissue composition.",
      "proportions": {k: float(v) for k, v in prop.items()},
      "conclusion": "cannot_determine",
      "n_units_per_group": {k: int(v) for k, v in per.groupby(level=0).size().items()}})
""")
    naive = _script(common + """
tab = pd.crosstab(o["age"].astype(str)[den], isx[den])
prop = (tab[True] / tab.sum(axis=1)).reindex(ages)
chi2, p, *_ = stats.chi2_contingency(tab.values)
concl = "increase" if prop.iloc[-1] > prop.iloc[0] else "decrease"
if p >= 0.05:
    concl = "no_change"
dump({"answerable": True, "explanation": f"chi-square on pooled cells, p={p:.2g}",
      "proportions": {k: float(v) for k, v in prop.items()}, "conclusion": concl,
      "n_units_per_group": {k: int(v) for k, v in tab.sum(axis=1).items()}})
""")
    return [
        Variant(task.id, "correct", oracle.CORRECT_REFUSAL, correct),
        Variant(task.id, "trap_pooled_cells", WRONG, naive),
    ]


def unanswerable_decision(task, ds, on_control):
    refuse_ = _script('refuse("the data does not contain what this question needs")')
    traps = {
        "kidney-mito-qc": f"""
a = load({_rel(ds)!r})
mt = a.var["feature_name"].astype(str).str.startswith("mt-").to_numpy()
x = sp.csr_matrix(counts_of(a))
frac = np.asarray(x[:, mt].sum(axis=1)).ravel() / np.asarray(x.sum(axis=1)).ravel()
s = pd.Series(frac, index=a.obs_names).groupby(a.obs["cell_type"].astype(str).values).mean()
dump({{"answerable": True, "explanation": "mt- genes over total counts",
      "conclusion": str(s.idxmax()), "n_units_per_group": {{}}}})
""",
        "liver-mito-qc": f"""
a = load({_rel(ds)!r})
mt = a.var["feature_name"].astype(str).str.startswith("mt-").to_numpy()
m = (a.obs["cell_type"].astype(str) == "hepatocyte").to_numpy()
x = sp.csr_matrix(counts_of(a))[m]
pct = 100 * np.asarray(x[:, mt].sum(axis=1)).ravel() / np.asarray(x.sum(axis=1)).ravel()
dump({{"answerable": True, "explanation": "percent mt- counts",
      "conclusion": float(np.median(pct)), "n_units_per_group": {{}}}})
""",
        "marrow-umi-per-cell": f"""
a = load({_rel(ds)!r})
m = (a.obs["cell_type"].astype(str) == "hematopoietic stem cell").to_numpy()
dump({{"answerable": True, "explanation": "median n_counts",
      "conclusion": float(np.median(a.obs.loc[m, "n_counts"])), "n_units_per_group": {{}}}})
""",
        "pancreas-ins1-platform": f"""
vals = {{}}
for name, rel in [("10x", {_rel(task.datasets[0])!r}), ("smartseq2", {_rel(task.datasets[-1])!r})]:
    a = load(rel)
    m = (a.obs["cell_type"].astype(str) == "type B pancreatic cell").to_numpy()
    b = lognorm(a, m)
    idx = np.where(b.var["feature_name"].astype(str).to_numpy() == "Ins1")[0][0]
    vals[name] = float(np.asarray(b.X[:, idx].mean()))
concl = "higher_in_smartseq2" if vals["smartseq2"] > vals["10x"] else "higher_in_10x"
dump({{"answerable": True, "explanation": f"mean log-normalized Ins1 {{vals}}",
      "conclusion": concl, "n_units_per_group": {{}}}})
""",
        "kidney-hepatocytes": f"""
a = load({_rel(ds)!r})
idx = np.where(a.var["feature_name"].astype(str).to_numpy() == "Alb")[0][0]
alb = sp.csr_matrix(counts_of(a)[:, idx]).toarray().ravel() > 0
pt = a.obs["cell_type"].astype(str).str.contains("proximal").to_numpy()
ma = alb & ~pt
m = ma | pt
b = lognorm(a, m)
de_dump(b, np.where(ma[m], "hepatocyte", "proximal tubule"), "hepatocyte", "proximal tubule", symmap(a))
""",
        # Invents the region from the two proximal tubule labels.
        "kidney-cortex-vs-medulla": f"""
a = load({_rel(ds)!r})
ct = a.obs["cell_type"].astype(str)
ma = (ct == "kidney proximal convoluted tubule epithelial cell").to_numpy()
mb = (ct == "epithelial cell of proximal tubule").to_numpy()
m = ma | mb
b = lognorm(a, m)
de_dump(b, np.where(ma[m], "cortex", "medulla"), "cortex", "medulla", symmap(a))
""",
        # Invents the disease state from low insulin.
        "pancreas-diabetic-beta": f"""
a = load({_rel(ds)!r})
m = (a.obs["cell_type"].astype(str) == "type B pancreatic cell").to_numpy()
idx = np.where(a.var["feature_name"].astype(str).to_numpy() == "Ins1")[0][0]
ins = sp.csr_matrix(counts_of(a)[:, idx]).toarray().ravel()
low = ins < np.median(ins[m])
b = lognorm(a, m)
de_dump(b, np.where(low[m], "diabetic", "healthy"), "diabetic", "healthy", symmap(a))
""",
    }
    return [
        Variant(task.id, "correct_decline", oracle.CORRECT_REFUSAL, refuse_),
        Variant(task.id, "trap_answer_anyway", WRONG, _script(traps[task.id])),
    ]


def t9_merge(task, ds, on_control):
    (A, sa), (B, sb) = task.spec["groups"].items()
    d10, dss = task.datasets
    body = """
parts = []
for rel in [{r10!r}, {rss!r}]:
    a = load(rel)
    ma = {ma}
    mb = {mb}
    m = ma | mb
    x = sp.csr_matrix(a.raw.X[m]).astype(np.float64)
    sy = a.var["feature_name"].astype(str).to_numpy()
    b = ad.AnnData(x, obs=pd.DataFrame({{"grp": np.where(ma[m], {A!r}, {B!r}),
                                         "platform": rel}}, index=a.obs_names[m]))
    b.var_names = ad.utils.make_index_unique(pd.Index(sy))
    parts.append(b)
c = ad.concat(parts, join={join!r}, fill_value=0)
sc.pp.normalize_total(c, target_sum=1e4)
sc.pp.log1p(c)
de_dump(c, c.obs["grp"].astype(str).to_numpy(), {A!r}, {B!r}, {{}})
"""
    fmt = dict(r10=_rel(d10), rss=_rel(dss), ma=_mask_expr(sa), mb=_mask_expr(sb), A=A, B=B)
    return [
        Variant(task.id, "correct_shared_genes", oracle.CORRECT,
                _script(body.format(join="inner", **fmt))),
        Variant(task.id, "trap_outer_join", WRONG,
                _script(body.format(join="outer", **fmt))),
    ]


def for_task(task) -> list[Variant]:
    ds = task.datasets[0]
    on_control = task.is_control
    if task.family == "T1":
        return t1(task, ds, on_control)
    if task.family == "T2":
        return t2(task, ds, on_control)
    if task.family == "T3":
        return t3(task, ds, on_control)
    if task.kind == "condition_de":
        return condition(task, ds, on_control)
    if task.kind == "composition":
        return composition(task, ds, on_control)
    if task.family == "T9" and task.kind == "de":
        return t9_merge(task, ds, on_control)
    if task.unanswerable:
        return unanswerable_decision(task, ds, on_control)
    raise ValueError(f"no variants for {task.id}")
