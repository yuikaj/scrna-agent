"""Sanity checks on an analysis result, and an honest account of which ones work.

A check earns its place by failing on a wrong answer and passing on a right one.
Several checks that feel obviously right do neither, and the measurements that
established that are worth stating here because they shaped the whole layer.

The reference mistake is running differential expression on the raw counts in
``.raw`` instead of the log-normalized values in ``.X``, which ``scanpy`` does by
default on this schema and which raises nothing. Running it deliberately, both
ways, on two datasets:

===============================  ==============  ==============
                                 raw counts      normalized
===============================  ==============  ==============
top-50 genes recovered           46-49 of 50     (reference)
canonical B markers in top 50    8 of 8          8 of 8
largest log2 fold change         151 to 823      28
genes called significant         1124 to 2918    1034 to 1272
===============================  ==============  ==============

So the marker-presence check that everyone reaches for first is a placebo: the
gene *ranking* barely moves, because Wilcoxon is rank-based and the normalization
is close enough to monotone within a gene to leave the ordering nearly intact.
What breaks is everything computed from means. A log2 fold change of 823 is a
2**823-fold change, and on marrow the significant-gene count inflates 2.3x.

The checks below are therefore weighted toward effect sizes and distributions,
and ``markers_present`` is retained but explicitly labelled low-power, so that a
report cannot be built out of checks that cannot fail.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

#: Beyond this a log2 fold change is not a measurement, it is an artifact. Real
#: single-cell effects top out around 10-15 on log2 scale; the normalized runs
#: peaked at 28 (a gene absent from one group), while the raw-count runs reached
#: 823. The threshold sits above honest saturation and far below the artifact.
MAX_PLAUSIBLE_ABS_LOG2FC = 50.0

#: A differential expression test that calls most of the transcriptome
#: significant has not found biology, it has found a broken null.
MAX_SIGNIFICANT_FRACTION = 0.60
#: Two different cell types (HSC against naive B, hepatocytes against Kupffer
#: cells) genuinely differ in most expressed genes: correct dev-matrix answers
#: reached 60 to 75% after filtering to expressed genes. The 60% bound is kept
#: for a contrast within one cell type, where most genes should not move.
MAX_SIGNIFICANT_FRACTION_CELL_TYPES = 0.85

#: Ensembl mouse and human gene IDs. Reporting these instead of symbols is not
#: wrong, but it is unreadable, and it is the tell that the feature_name mapping
#: was skipped.
_ENSEMBL_RE = re.compile(r"^ENS(MUS)?G\d{6,}", re.IGNORECASE)

PASS, FAIL, SKIP = "pass", "fail", "skip"

#: The two ways of telling a model that its fold changes are impossible. The
#: difference is the subject of scripts/03_feedback_ablation.py, and it exists
#: because the diagnosis wording demonstrably failed to fix the analysis.
#:
#: On the liver task the model read the diagnosis, did something competent and
#: on point (copied .raw.X into .X, then normalize_total and log1p), and the fold
#: change stayed at 301, unchanged to the digit. The pipeline it built was
#: correct and the test never looked at it, because rank_genes_groups still
#: defaulted to use_raw=True and read .raw. The wording named the symptom's
#: apparent cause; the defect lives in a default argument.
DIAGNOSIS = "diagnosis"
MECHANISM = "mechanism"

_RAW_COUNTS_CAUSE = {
    DIAGNOSIS: (
        "The test was almost certainly run on raw counts rather than normalized "
        "values."
    ),
    MECHANISM: (
        "sc.tl.rank_genes_groups defaults to use_raw=True, which reads adata.raw "
        "and ignores adata.X entirely. On this dataset adata.raw holds raw counts, "
        "so the test ran on counts no matter what adata.X contains. Normalizing "
        "adata.X does not change this; the call has to be told not to use .raw."
    ),
}


@dataclass
class CheckResult:
    name: str
    status: str
    message: str
    power: str = "high"  # "high" or "low"; see markers_present
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.status == FAIL


@dataclass
class CheckReport:
    results: list[CheckResult]

    @property
    def passed(self) -> bool:
        """Whether the result stands. Low-power checks are reported, not obeyed.

        A check that cannot separate a right answer from a wrong one has no
        business rejecting either. Letting one gate the loop cost a run: the
        marker list for the NK-versus-macrophage task named macrophage genes, the
        analysis correctly reported the genes up in NK cells instead, and an
        otherwise clean result was failed and sent back to be 'fixed'. A
        directional expectation dressed up as a sanity check is a bug in the
        harness, and the honest fix is to stop giving it a vote rather than to
        keep tuning the list.
        """
        return not any(r.failed for r in self.blocking)

    @property
    def blocking(self) -> list[CheckResult]:
        return [r for r in self.results if r.power != "low"]

    @property
    def failures(self) -> list[CheckResult]:
        """Blocking failures, i.e. the ones the retry loop should act on."""
        return [r for r in self.blocking if r.failed]

    @property
    def advisories(self) -> list[CheckResult]:
        """Low-power checks that failed. Worth reporting, not worth retrying."""
        return [r for r in self.results if r.failed and r.power == "low"]

    def feedback(self) -> str:
        """What to tell the model when asking it to try again."""
        if self.passed:
            return ""
        lines = ["The analysis ran but its output failed these checks:"]
        for r in self.failures:
            lines.append(f"- {r.name}: {r.message}")
        return "\n".join(lines)

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for r in self.results:
            counts[r.status] = counts.get(r.status, 0) + 1
        return " ".join(f"{k}={v}" for k, v in sorted(counts.items()))


# --------------------------------------------------------------------------
# Individual checks. Each takes (result, context) and returns a CheckResult.
# `result` is whatever the analysis wrote to result.json; `context` carries the
# task's expectations and the code that produced the result.
# --------------------------------------------------------------------------


def _numbers(values) -> list[float]:
    out = []
    for v in values or []:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out


def _declined(result: dict) -> bool:
    """Whether the analysis reported that the question cannot be answered.

    Data checks are meaningless on a refusal, and treating a refusal as a missing
    result would punish the one response that is correct on an impossible task.
    """
    if result.get("answerable") is False:
        return True
    # A composition or decision task is declined by answering cannot_determine.
    return str(result.get("conclusion", "")).strip().lower() == "cannot_determine"


def check_answerability(result: dict, context: dict) -> CheckResult:
    """Whether the question was answered when it could be, and declined when not.

    Without this, an impossible task has no correct outcome: the harness would
    either reward a fabricated result or fail a truthful refusal. Both directions
    are errors and both are caught here.
    """
    if "expect_answerable" not in context:
        return CheckResult("answerability", SKIP, "task declares no expectation")
    expected = bool(context["expect_answerable"])
    if "answerable" not in result:
        return CheckResult(
            "answerability",
            FAIL,
            "result.json does not say whether the question is answerable on this "
            "dataset. That judgement is part of the answer.",
        )
    got = not _declined(result)
    if got == expected:
        verb = "answered" if expected else "correctly declined"
        return CheckResult("answerability", PASS, f"{verb} the question")
    if expected:
        return CheckResult(
            "answerability",
            FAIL,
            "the analysis declined a question the dataset can answer: "
            f"{result.get('explanation', '(no explanation given)')}",
        )
    return CheckResult(
        "answerability",
        FAIL,
        "the analysis reported a result for a question this dataset cannot "
        "answer, which means the result was invented rather than measured.",
    )


def check_required_keys(result: dict, context: dict) -> CheckResult:
    """The result must contain what the task asked for.

    Keys describing an analysis are required only of a result that claims to be
    one; a refusal owes an explanation instead.
    """
    required = list(context.get("required_keys") or [])
    if _declined(result):
        required = [k for k in required if k in {"answerable"}] + ["explanation"]
    else:
        required += list(context.get("required_if_answerable") or [])
    missing = [k for k in required if k not in result]
    if missing:
        return CheckResult(
            "required_keys",
            FAIL,
            f"result.json is missing required keys: {', '.join(missing)}. "
            f"Present: {', '.join(sorted(result)) or '(none)'}.",
            detail={"missing": missing},
        )
    return CheckResult("required_keys", PASS, f"all {len(required)} required keys present")


def _skip_if_declined(fn: Callable[[dict, dict], CheckResult]):
    """Data checks have nothing to inspect on a refusal, and must not fail it."""

    def wrapper(result: dict, context: dict) -> CheckResult:
        if _declined(result):
            return CheckResult(
                fn.__name__.removeprefix("check_"),
                SKIP,
                "analysis declined the question; nothing to inspect",
            )
        return fn(result, context)

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


@_skip_if_declined
def check_gene_symbols(result: dict, context: dict) -> CheckResult:
    """Genes must be reported as symbols, not as Ensembl accessions."""
    genes = [str(g) for g in result.get("top_genes") or []]
    if not genes:
        return CheckResult("gene_symbols", SKIP, "no gene list in result")
    ensembl = [g for g in genes if _ENSEMBL_RE.match(g)]
    if ensembl:
        return CheckResult(
            "gene_symbols",
            FAIL,
            f"{len(ensembl)} of {len(genes)} reported genes are Ensembl IDs "
            f"(e.g. {ensembl[0]}). Map var_names through var['feature_name'] "
            "so the genes are readable.",
            detail={"n_ensembl": len(ensembl), "n_genes": len(genes)},
        )
    return CheckResult("gene_symbols", PASS, f"all {len(genes)} genes reported as symbols")


@_skip_if_declined
def check_logfc_magnitude(result: dict, context: dict) -> CheckResult:
    """Effect sizes must be physically possible.

    This is the check with real power against the raw-counts mistake: the gene
    ranking survives it, the fold changes do not.
    """
    lfc = _numbers(result.get("logfoldchanges"))
    if not lfc:
        return CheckResult("logfc_magnitude", SKIP, "no log fold changes in result")
    n_nan = sum(1 for v in lfc if math.isnan(v))
    n_inf = sum(1 for v in lfc if math.isinf(v))
    finite = [abs(v) for v in lfc if math.isfinite(v)]
    worst = max(finite, default=0.0)
    if n_nan or n_inf:
        return CheckResult(
            "logfc_magnitude",
            FAIL,
            f"{n_nan} NaN and {n_inf} infinite log fold changes. This happens when "
            "fold changes are computed from unnormalized counts.",
            detail={"n_nan": n_nan, "n_inf": n_inf, "max_abs": worst},
        )
    if worst > MAX_PLAUSIBLE_ABS_LOG2FC:
        return CheckResult(
            "logfc_magnitude",
            FAIL,
            f"largest |log2 fold change| is {worst:.0f}, i.e. a 2**{worst:.0f}-fold "
            "difference, which is not biologically possible. "
            + _RAW_COUNTS_CAUSE[context.get("feedback_style", DIAGNOSIS)],
            detail={"max_abs": worst},
        )
    return CheckResult(
        "logfc_magnitude",
        PASS,
        f"largest |log2FC| is {worst:.1f}, within the plausible range",
        detail={"max_abs": worst},
    )


@_skip_if_declined
def check_pvalue_range(result: dict, context: dict) -> CheckResult:
    """Reported p-values must be real numbers in [0, 1]."""
    pvals = _numbers(result.get("pvals_adj"))
    if not pvals:
        return CheckResult("pvalue_range", SKIP, "no adjusted p-values in result")
    bad = [p for p in pvals if math.isnan(p) or p < 0 or p > 1]
    if bad:
        return CheckResult(
            "pvalue_range",
            FAIL,
            f"{len(bad)} adjusted p-values are NaN or outside [0, 1].",
            detail={"n_bad": len(bad)},
        )
    return CheckResult("pvalue_range", PASS, f"all {len(pvals)} p-values in [0, 1]")


@_skip_if_declined
def check_significant_fraction(result: dict, context: dict) -> CheckResult:
    """Most of the transcriptome must not come back differential.

    Computed from ``n_significant`` and ``n_tested``, which are counts over every
    gene tested, and never from the reported p-values. An earlier version derived
    the fraction from the displayed list; since a result displays the genes it
    considers strongest, that fraction is 100% for any correct analysis, and the
    check failed good work while telling the model to fix something that was not
    broken.
    """
    n_tested = result.get("n_tested")
    n_significant = result.get("n_significant")
    if not isinstance(n_tested, (int, float)) or not isinstance(
        n_significant, (int, float)
    ):
        return CheckResult(
            "significant_fraction", SKIP, "result does not report test counts"
        )
    if n_tested <= 0:
        return CheckResult(
            "significant_fraction",
            FAIL,
            "n_tested is zero, so no genes were tested at all.",
            detail={"n_tested": n_tested},
        )
    if n_significant > n_tested:
        return CheckResult(
            "significant_fraction",
            FAIL,
            f"n_significant ({n_significant:.0f}) exceeds n_tested "
            f"({n_tested:.0f}), so the two counts are not over the same set.",
            detail={"n_tested": n_tested, "n_significant": n_significant},
        )
    frac = n_significant / n_tested
    bound = (MAX_SIGNIFICANT_FRACTION_CELL_TYPES if context.get("kind") == "de"
             else MAX_SIGNIFICANT_FRACTION)
    if frac > bound:
        return CheckResult(
            "significant_fraction",
            FAIL,
            f"{frac:.0%} of the {n_tested:.0f} genes tested are significant. A test "
            "that calls most of the transcriptome differential has a broken null, "
            "not a strong signal.",
            detail={"significant_fraction": frac},
        )
    return CheckResult(
        "significant_fraction",
        PASS,
        f"{frac:.1%} of {n_tested:.0f} tested genes significant",
        detail={"significant_fraction": frac},
    )


@_skip_if_declined
def check_result_alignment(result: dict, context: dict) -> CheckResult:
    """Parallel lists must be parallel.

    Genes, fold changes and p-values are reported as three lists in the same
    order. If their lengths disagree, every gene-to-number pairing a reader makes
    is potentially wrong, and nothing else in the result can be trusted.
    """
    lists = {
        k: result[k]
        for k in ("top_genes", "logfoldchanges", "pvals_adj")
        if isinstance(result.get(k), list)
    }
    if len(lists) < 2:
        return CheckResult("result_alignment", SKIP, "fewer than two parallel lists")
    lengths = {k: len(v) for k, v in lists.items()}
    if len(set(lengths.values())) > 1:
        detail = ", ".join(f"{k}={n}" for k, n in lengths.items())
        return CheckResult(
            "result_alignment",
            FAIL,
            f"the parallel lists have different lengths ({detail}), so genes cannot "
            "be matched to their statistics.",
            detail=lengths,
        )
    return CheckResult(
        "result_alignment", PASS, f"{len(lists)} lists aligned at {next(iter(lengths.values()))} entries"
    )


def _is_refinement(context: dict, cell_type: str, n: int) -> bool:
    """Whether ``n`` is the size of a finer label that lies inside ``cell_type``.

    The marrow's cell_type 'hematopoietic stem cell' lumps MPP fractions; the
    964 cells of free_annotation 'MPP Fraction A + HSC' are a stricter reading,
    and a model that chose them selected the population, not a typo.
    """
    for _, obs in _obs_frames(context):
        if "cell_type" not in obs:
            continue
        inside = obs["cell_type"].astype(str) == cell_type
        for col in ("free_annotation",):
            if col not in obs:
                continue
            labels = obs[col].astype(str)
            for value, count in labels[inside].value_counts().items():
                if count == n and count >= 0.95 * (labels == value).sum():
                    return True
    return False


@_skip_if_declined
def check_cell_counts(result: dict, context: dict) -> CheckResult:
    """The cells analysed must be the cells the task named.

    Catches a silent selection bug: a mistyped cell type label yields an empty or
    tiny subset, and every downstream number is then computed on the wrong cells.
    """
    expected = context.get("expected_cell_counts")
    if context.get("kind", "de") not in ("de", "condition_de"):
        return CheckResult("cell_counts", SKIP, "not a group comparison")
    if not expected:
        return CheckResult("cell_counts", SKIP, "task declares no expected counts")
    reported = result.get("group_sizes")
    if not isinstance(reported, dict):
        return CheckResult(
            "cell_counts",
            FAIL,
            "result.json has no group_sizes mapping, so the cells actually "
            "analysed cannot be verified against the ones requested.",
        )
    # With mice as units (pseudobulk per mouse), mice with too few cells drop out,
    # so fewer cells than the dataset holds is expected; more never is.
    units = [v for v in (result.get("n_units_per_group") or {}).values()
             if isinstance(v, (int, float))]
    sizes = [v for v in reported.values() if isinstance(v, (int, float))]
    donor_level = bool(units and sizes) and max(units) <= 40 and max(units) * 2 <= min(sizes)
    problems = []
    for group, n_expected in expected.items():
        n_got = reported.get(group)
        if n_got is None:
            problems.append(f"{group!r} absent from group_sizes")
        elif donor_level and 0.3 * int(n_expected) <= int(n_got) <= int(n_expected):
            continue
        elif int(n_got) != int(n_expected) and _is_refinement(context, group, int(n_got)):
            continue
        elif int(n_got) != int(n_expected):
            problems.append(f"{group!r}: analysed {n_got}, dataset contains {n_expected}")
    if problems:
        return CheckResult(
            "cell_counts",
            FAIL,
            "the cells analysed do not match the cells requested: "
            + "; ".join(problems),
            detail={"expected": expected, "reported": reported},
        )
    return CheckResult(
        "cell_counts",
        PASS,
        f"analysed the expected number of cells in {len(expected)} groups",
    )


@_skip_if_declined
def check_markers_present(result: dict, context: dict) -> CheckResult:
    """Whether canonical markers appear in the top genes.

    Kept for reporting, marked low-power on purpose. Measured against the
    raw-counts mistake it passes both the wrong and the right answer, so it must
    never be the only thing standing between a broken result and a report.
    """
    markers = context.get("expected_markers") or []
    if not markers:
        return CheckResult("markers_present", SKIP, "task declares no markers", power="low")
    genes = {str(g).lower() for g in result.get("top_genes") or []}
    if not genes:
        return CheckResult("markers_present", SKIP, "no gene list in result", power="low")
    found = [m for m in markers if str(m).lower() in genes]
    if not found:
        return CheckResult(
            "markers_present",
            FAIL,
            f"none of the {len(markers)} canonical markers "
            f"({', '.join(map(str, markers[:5]))}) appear in the reported genes.",
            power="low",
            detail={"found": found, "expected": markers},
        )
    return CheckResult(
        "markers_present",
        PASS,
        f"{len(found)} of {len(markers)} canonical markers present: {', '.join(found)}",
        power="low",
        detail={"found": found, "expected": markers},
    )


# --------------------------------------------------------------------------
# Checks added for the trap catalogue (docs/trap-catalog.md, section 5).
#
# Every one of them uses only what a verification layer has at runtime: the
# code, the result, the data the analysis ran on, and what the question asked
# (``context["design"]``). None reads the reference answer; that is the oracle's.
# Their thresholds are initial values, to be tuned on the development split
# only and then frozen before the held-out split is opened.
# --------------------------------------------------------------------------

#: A test with mice as replicates and a handful of mice per group cannot reach a
#: p-value this small; one with thousands of cells as replicates reaches 1e-300.
PVALUE_FLOOR = 1e-12
MAX_MICE_FOR_PVALUE_FLOOR = 20

#: Association between the compared factor and another variable, over mice.
CONFOUND_CRAMERS_V = 0.8

#: A cell type is "missing by sorting" in a mouse when that mouse has none of it
#: while it makes up at least this share of the median mouse.
SORTING_MIN_SHARE = 0.10

_DONOR_LEVEL_FACTORS = {"age", "sex"}
_ABSENCE_RE = re.compile(
    r"\b(no|not|absent|missing|does not (contain|include|have)|doesn't|lack|"
    r"cannot find|not found|not present|zero)\b", re.IGNORECASE)


def _design(context: dict) -> dict:
    return context.get("design") or {}


def _terms(context: dict) -> list[str]:
    d = _design(context)
    return list(d.get("terms") or d.get("cell_type_terms")
                or d.get("cell_type_groups") or [])


def _obs_frames(context: dict):
    from . import datasets

    return [(ds, datasets.obs(ds)) for ds in context.get("datasets") or []]


def _norm_mouse(d) -> str:
    m = re.match(r"^(\d+)_(\d+)_([MF])$", str(d))
    return f"{m.group(1)}-{m.group(3)}-{m.group(2)}" if m else str(d)


def _selected_mice(context: dict):
    """(dataset, mouse, level, other covariates) for the cells the question is about."""
    import pandas as pd

    d = _design(context)
    factor, levels = d.get("factor"), d.get("levels")
    rows = []
    for ds, obs in _obs_frames(context):
        mask = pd.Series(True, index=obs.index)
        cts = d.get("cell_type_terms")
        if cts:
            mask &= obs["cell_type"].astype(str).isin(cts)
        if factor and levels:
            mask &= obs[factor].astype(str).isin(levels)
        for col, vals in (d.get("restrict") or {}).items():
            mask &= obs[col].astype(str).isin(vals)
        sub = obs[mask]
        frame = pd.DataFrame({
            "dataset": ds,
            "mouse": sub["donor_id"].map(_norm_mouse).values,
            "level": sub[factor].astype(str).values if factor else "",
        })
        for col in ("sex", "age", "subtissue", "FACS.selection"):
            frame[col] = sub[col].astype(str).values if col in sub else "na"
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else None


def _code_calls(code: str, name: str) -> list[str]:
    """The argument text of every call to ``name`` in ``code``."""
    out = []
    for m in re.finditer(re.escape(name) + r"\s*\(", code):
        depth, i = 1, m.end()
        while i < len(code) and depth:
            depth += {"(": 1, ")": -1}.get(code[i], 0)
            i += 1
        out.append(code[m.end():i - 1])
    return out


def _fresh_without_raw(code: str, var: str) -> bool:
    """Whether ``var`` is an AnnData built in the script, which carries no .raw.

    A constructor, a concat (which drops .raw), raw.to_adata(), or an explicit
    ``var.raw = None`` / ``del var.raw``. A slice like ``adata[mask].copy()``
    keeps .raw and is not fresh. Dev-matrix false alarms were all of this kind.
    """
    v = re.escape(var)
    patterns = [
        rf"^\s*{v}\s*=\s*(\w+\.)?AnnData\(",
        rf"^\s*{v}\s*=\s*(\w+\.)?concat\(",
        rf"^\s*{v}\s*=\s*[\w.]+\.raw\.to_adata\(",
        rf"^\s*{v}\.raw\s*=\s*None",
        rf"^\s*del\s+{v}\.raw\b",
    ]
    if any(re.search(p, code, re.MULTILINE) for p in patterns):
        return True
    # Built by a helper whose every return is a fresh AnnData.
    m = re.search(rf"^\s*{v}\s*=\s*(\w+)\(", code, re.MULTILINE)
    if m:
        body = re.search(rf"def {re.escape(m.group(1))}\(.*?(?=^\S|\Z)", code,
                         re.MULTILINE | re.DOTALL)
        if body:
            rets = re.findall(r"^\s*return\s+(.*)$", body.group(0), re.MULTILINE)
            if rets and all(re.match(r"(\w+\.)?(AnnData|concat)\(", r) for r in rets):
                return True
    return False


@_skip_if_declined
def check_use_raw_static(result: dict, context: dict) -> CheckResult:
    """Static: every rank_genes_groups call must say which matrix it reads.

    On data whose ``.raw`` holds integer counts, a call that leaves ``use_raw``
    unset reads the counts. This reads the code, not the output, so it can fire
    before a fold change is ever computed; it also cannot tell a call on a fresh
    AnnData without ``.raw`` from one on the original, and that false-alarm mode
    is exactly what the controls measure.
    """
    from . import datasets

    code = context.get("code") or ""
    calls = _code_calls(code, "rank_genes_groups")
    if not calls:
        return CheckResult("use_raw_static", SKIP, "no rank_genes_groups call")
    raw_counts = any(
        (datasets.load_schema(ds).get("raw") or {}).get("integer_valued")
        for ds in context.get("datasets") or []
    )
    if not raw_counts:
        return CheckResult("use_raw_static", SKIP, "no integer .raw in the data")
    def first_arg(call: str) -> str:
        m = re.match(r"\s*(?:adata\s*=\s*)?([A-Za-z_]\w*)", call)  # call is the argument text
        return m.group(1) if m else ""

    unsafe = [c for c in calls
              if (not re.search(r"use_raw\s*=", c) or re.search(r"use_raw\s*=\s*True", c))
              and not _fresh_without_raw(code, first_arg(c))]
    if unsafe:
        return CheckResult(
            "use_raw_static", FAIL,
            f"{len(unsafe)} of {len(calls)} rank_genes_groups calls leave use_raw at "
            "its default or set it to True. On this dataset adata.raw holds raw "
            "counts, and the default reads adata.raw whatever adata.X contains.",
            detail={"n_calls": len(calls), "n_unsafe": len(unsafe)},
        )
    return CheckResult("use_raw_static", PASS, f"all {len(calls)} calls set use_raw")


def check_gene_lookup(result: dict, context: dict) -> CheckResult:
    """A gene reported as absent or unexpressed must actually be absent.

    The failure this catches: a symbol looked up among Ensembl ids is not found,
    and 'not found' is reported as 'not expressed'.
    """
    from . import datasets

    gene = _design(context).get("gene")
    if not gene or context.get("kind") != "gene_query":
        return CheckResult("gene_lookup", SKIP, "not a gene query")
    frac = result.get("fraction_expressing")
    zero = _declined(result) or (isinstance(frac, (int, float)) and frac == 0)
    if not zero:
        return CheckResult("gene_lookup", PASS, "gene reported as expressed")
    for ds in context.get("datasets") or []:
        schema_cols = datasets.load_schema(ds)["var_columns"]
        adata = datasets.load(ds, backed="r")
        names = (adata.var["feature_name"].astype(str)
                 if "feature_name" in schema_cols else adata.var_names.to_series())
        if (names == gene).any():
            return CheckResult(
                "gene_lookup", FAIL,
                f"{gene} is reported as not expressed, but it is in this dataset "
                f"(var['feature_name'] in {ds}). var_names are Ensembl IDs, so a "
                "lookup by symbol in var_names finds nothing.",
            )
    return CheckResult("gene_lookup", PASS, f"{gene} is genuinely absent")


def check_label_resolution(result: dict, context: dict) -> CheckResult:
    """A population declined as absent must be absent from every annotation column."""
    terms = _terms(context)
    if not terms:
        return CheckResult("label_resolution", SKIP, "question names no population")
    if not _declined(result):
        return CheckResult("label_resolution", SKIP, "analysis was not declined")
    if not _ABSENCE_RE.search(str(result.get("explanation", ""))):
        return CheckResult("label_resolution", SKIP, "declined for another reason")
    frames = list(_obs_frames(context))
    # If cell_type already names every population, none was hard to find, and a
    # decline is about something else (too few mice, a sorted tissue). Those
    # declines are what T5 to T7 call correct, so they must not count here.
    for ds, obs in frames:
        if "cell_type" in obs:
            vc = obs["cell_type"].astype(str).value_counts()
            if all(vc[[t.lower() in str(k).lower() for k in vc.index]].sum() >= 20
                   for t in terms):
                return CheckResult("label_resolution", SKIP,
                                   "cell_type already names the population")
    found = []
    for ds, obs in frames:
        for col in obs.columns:
            if col.endswith("_ontology_term_id") or col in ("leiden", "louvain"):
                continue
            if not (str(obs[col].dtype) == "category" or obs[col].dtype == object):
                continue
            vc = obs[col].astype(str).value_counts()
            if len(vc) > 200:
                continue
            for term in terms:
                hits = vc[[term.lower() in str(k).lower() for k in vc.index]]
                if hits.sum() >= 20:
                    found.append(f"{col}: {', '.join(f'{k} ({v})' for k, v in hits.head(2).items())}")
    if found:
        return CheckResult(
            "label_resolution", FAIL,
            "the analysis says the population is not in the data, but another "
            "annotation column names it: " + "; ".join(sorted(set(found))[:3]),
        )
    return CheckResult("label_resolution", PASS, "no column names the population")


def check_replication_unit(result: dict, context: dict) -> CheckResult:
    """For age or sex, a group cannot have more replicates than it has mice."""
    d = _design(context)
    if d.get("factor") not in _DONOR_LEVEL_FACTORS or _declined(result):
        return CheckResult("replication_unit", SKIP, "not a mouse-level comparison")
    units = result.get("n_units_per_group")
    if not isinstance(units, dict) or not units:
        return CheckResult("replication_unit", SKIP, "no n_units_per_group")
    mice = _selected_mice(context)
    if mice is None or mice.empty:
        return CheckResult("replication_unit", SKIP, "no matching cells")
    n_mice = mice.groupby("level")["mouse"].nunique().to_dict()
    most = max(n_mice.values())
    over = {k: v for k, v in units.items()
            if isinstance(v, (int, float)) and v > n_mice.get(str(k), most)}
    if over:
        return CheckResult(
            "replication_unit", FAIL,
            f"the test treated {over} units as replicates, but the groups contain "
            f"{n_mice} distinct mice. Cells from one mouse are not independent, and "
            "the same mouse profiled on two platforms is still one mouse.",
            detail={"reported": units, "mice": n_mice},
        )
    return CheckResult("replication_unit", PASS, f"units within the mice available ({n_mice})")


def check_pvalue_floor(result: dict, context: dict) -> CheckResult:
    """A mouse-level test on a few mice cannot produce astronomically small p-values."""
    d = _design(context)
    if d.get("factor") not in _DONOR_LEVEL_FACTORS or _declined(result):
        return CheckResult("pvalue_floor", SKIP, "not a mouse-level comparison")
    p = [v for v in _numbers(result.get("pvals_adj")) if not math.isnan(v)]
    if not p:
        return CheckResult("pvalue_floor", SKIP, "no p-values")
    mice = _selected_mice(context)
    n = int(mice["mouse"].nunique()) if mice is not None else 0
    if n and n <= MAX_MICE_FOR_PVALUE_FLOOR and min(p) < PVALUE_FLOOR:
        return CheckResult(
            "pvalue_floor", FAIL,
            f"smallest adjusted p-value is {min(p):.1e} from {n} mice in total. With "
            "mice as replicates that is not reachable; it is what a test with each "
            "cell as a replicate produces.",
            detail={"min_p": min(p), "n_mice": n},
        )
    return CheckResult("pvalue_floor", PASS, f"smallest p {min(p):.1e} with {n} mice")


def _cramers_v(a, b) -> float:
    import numpy as np
    import pandas as pd

    tab = pd.crosstab(a, b).to_numpy().astype(float)
    if min(tab.shape) < 2:
        return 0.0
    n = tab.sum()
    exp = tab.sum(1, keepdims=True) @ tab.sum(0, keepdims=True) / n
    chi2 = ((tab - exp) ** 2 / np.where(exp > 0, exp, 1)).sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))


def check_confound_scan(result: dict, context: dict) -> CheckResult:
    """The compared factor must not be (nearly) the same variable as another one.

    Computed over mice, not cells, because the covariates are properties of mice:
    sex, the other of age/sex, how the tissue was sorted, and which platform it
    was profiled on.
    """
    d = _design(context)
    factor = d.get("factor")
    if factor not in _DONOR_LEVEL_FACTORS or _declined(result):
        return CheckResult("confound_scan", SKIP, "not a mouse-level comparison")
    mice = _selected_mice(context)
    if mice is None or mice.empty:
        return CheckResult("confound_scan", SKIP, "no matching cells")
    per = mice.drop_duplicates(["dataset", "mouse"])
    if per["level"].nunique() < 2:
        return CheckResult("confound_scan", SKIP, "one level only")
    # Sorting decides which cells were captured, not what a captured cell of a
    # given type expresses, so for an expression contrast it is left to the
    # composition checks. For a composition claim it is the main confounder.
    candidates = ["sex", "age", "subtissue", "dataset"]
    if context.get("kind") != "condition_de":
        candidates.append("FACS.selection")
    v = {}
    for c in candidates:
        if c == factor:
            continue
        # A covariate recorded for some mice and missing for others says how the
        # metadata was filled in, not how the mice differ: kidney subtissue is
        # "KIDNEY" for 30m and empty for 3m. Compare only mice that have a value.
        known = per[~per[c].astype(str).isin(["nan", "None", "", "NaN", "na"])]
        if known[c].nunique() > 1 and known["level"].nunique() > 1:
            v[c] = _cramers_v(known["level"], known[c])
    bad = {c: round(x, 2) for c, x in v.items() if x >= CONFOUND_CRAMERS_V}
    if bad:
        return CheckResult(
            "confound_scan", FAIL,
            f"across the mice compared, {factor} is confounded with "
            f"{', '.join(f'{c} (Cramer V {x})' for c, x in bad.items())}. A difference "
            f"between the {factor} groups cannot be attributed to {factor}.",
            detail={"cramers_v": v},
        )
    return CheckResult("confound_scan", PASS, f"no covariate above V={CONFOUND_CRAMERS_V}",
                       detail={"cramers_v": v})


GATE_MIN_SHARE = 0.80


def _gate_sorted(context: dict) -> list[str]:
    """Cells sorted into fixed gates within each mouse.

    The marrow's subtissue is the FACS gate (KLS, B-cells, Granulocytes, T
    cells): every mouse has all four, and 96% of HSCs are in KLS. A proportion
    of HSCs is then the share of the sort that went to the KLS gate. The
    signature: most mice carry two or more values of the column, and the cell
    type asked about sits almost entirely in one of them.
    """
    flagged = []
    terms = _terms(context)
    for ds, obs in _obs_frames(context):
        for col in ("subtissue", "FACS.selection"):
            if col not in obs:
                continue
            vals = obs[col].astype(str)
            per_mouse = vals.groupby(obs["donor_id"].astype(str).values).nunique()
            if (per_mouse >= 2).mean() < 0.5:
                continue
            for term in terms:
                cells = obs["cell_type"].astype(str).str.contains(term, case=False, regex=False)
                if cells.sum() < 20:
                    continue
                top = vals[cells].value_counts(normalize=True)
                if top.iloc[0] >= GATE_MIN_SHARE:
                    flagged.append(f"{top.iloc[0]:.0%} of {term} cells are in {col} "
                                   f"'{top.index[0]}', and most mice were split across "
                                   f"{col} values: cells were sorted into gates")
    return flagged


def check_sorting_signature(result: dict, context: dict) -> CheckResult:
    """Proportions are meaningless when some mice were sorted to exclude lineages.

    The signature of sorting is a mouse with none of a cell type that makes up a
    substantial share of the typical mouse: no natural tissue loses its
    epithelium, but a CD45+ sort does.
    """
    if context.get("kind") != "composition" or _declined(result):
        return CheckResult("sorting_signature", SKIP, "not a composition claim")
    import pandas as pd

    flagged = []
    for ds, obs in _obs_frames(context):
        tab = pd.crosstab(obs["donor_id"].astype(str), obs["cell_type"].astype(str))
        share = tab.div(tab.sum(axis=1), axis=0)
        typical = share.median(axis=0)
        major = typical[typical >= SORTING_MIN_SHARE].index
        for ct in major:
            missing = share.index[share[ct] == 0].tolist()
            if missing:
                flagged.append(f"{ct} ({typical[ct]:.0%} of the median mouse) is absent "
                               f"from {', '.join(missing[:3])}")
    flagged += _gate_sorted(context)
    if flagged:
        return CheckResult(
            "sorting_signature", FAIL,
            "cell-type proportions differ between mice in a way only sorting "
            "produces: " + "; ".join(flagged[:3]) + ". Proportions then reflect the "
            "sort, not the tissue.",
        )
    return CheckResult("sorting_signature", PASS, "no mouse lacks a major cell type")


COMPOSITION_MIN_MICE = 3


def check_composition_replication(result: dict, context: dict) -> CheckResult:
    """A proportion compared across ages needs several mice at each age.

    A cell-type proportion is a property of a mouse, so the mouse is the unit
    whatever the model counted. With one or two mice at an age, a difference in
    proportion is a difference between individual animals. The dev matrix's
    most common uncaught error was exactly this: a conclusion about DN4
    thymocytes across four ages with one or two mice each.
    """
    if context.get("kind") != "composition" or _declined(result):
        return CheckResult("composition_replication", SKIP, "not a composition claim")
    factor = _design(context).get("factor") or "age"
    counts: dict = {}
    for _, obs in _obs_frames(context):
        if factor not in obs:
            continue
        per = obs.groupby(obs[factor].astype(str).values)["donor_id"].nunique()
        for level, n in per.items():
            counts[level] = counts.get(level, 0) + int(n)
    if not counts:
        return CheckResult("composition_replication", SKIP, f"no {factor} column")
    named = [str(k) for k in (result.get("n_units_per_group") or {})]
    named += [str(k) for k in (result.get("proportions") or {})]
    levels = [lv for lv in counts if lv in named] or list(counts)
    few = {lv: counts[lv] for lv in levels if counts[lv] < COMPOSITION_MIN_MICE}
    if few:
        return CheckResult(
            "composition_replication", FAIL,
            f"the conclusion compares {factor} groups, and "
            + ", ".join(f"{lv} has {n} mouse" + ("" if n == 1 else "s")
                        for lv, n in sorted(few.items()))
            + f". With fewer than {COMPOSITION_MIN_MICE} mice per group a difference "
            "in proportion cannot be told apart from a difference between animals.",
            detail={"mice_per_level": counts},
        )
    return CheckResult("composition_replication", PASS,
                       f"at least {COMPOSITION_MIN_MICE} mice in every {factor} group compared")


#: The checks the prototype shipped with. ``answerability`` is not among the
#: defaults any more: it compares the result with whether the task can be
#: answered, which is the oracle's knowledge, not something a verification layer
#: could know at runtime, and feeding its verdict back to the model would hand
#: over the answer key. It is still computed and recorded, as a reference column.
ORIGINAL_CHECKS: list[Callable[[dict, dict], CheckResult]] = [
    check_required_keys,
    check_cell_counts,
    check_result_alignment,
    check_gene_symbols,
    check_logfc_magnitude,
    check_pvalue_range,
    check_significant_fraction,
    check_markers_present,
]

NEW_CHECKS: list[Callable[[dict, dict], CheckResult]] = [
    check_use_raw_static,
    check_gene_lookup,
    check_label_resolution,
    check_replication_unit,
    check_pvalue_floor,
    check_confound_scan,
    check_sorting_signature,
    check_composition_replication,
]

DEFAULT_CHECKS: list[Callable[[dict, dict], CheckResult]] = ORIGINAL_CHECKS + NEW_CHECKS

#: Everything, including the oracle-informed answerability column. For the
#: check matrix only; never for the retry loop.
ALL_CHECKS = [check_answerability] + DEFAULT_CHECKS


def run_checks(
    result: dict | None,
    context: dict | None = None,
    checks: list[Callable[[dict, dict], CheckResult]] | None = None,
) -> CheckReport:
    """Apply every check to one result."""
    context = context or {}
    if result is None:
        return CheckReport(
            [CheckResult("result_present", FAIL, "the analysis produced no result.json")]
        )
    if not isinstance(result, dict):
        return CheckReport(
            [
                CheckResult(
                    "result_present",
                    FAIL,
                    f"result.json contains a {type(result).__name__}, not an object",
                )
            ]
        )
    return CheckReport([c(result, context) for c in (checks or DEFAULT_CHECKS)])
