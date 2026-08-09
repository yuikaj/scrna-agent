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
    return result.get("answerable") is False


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
    got = bool(result["answerable"])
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
    if frac > MAX_SIGNIFICANT_FRACTION:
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


@_skip_if_declined
def check_cell_counts(result: dict, context: dict) -> CheckResult:
    """The cells analysed must be the cells the task named.

    Catches a silent selection bug: a mistyped cell type label yields an empty or
    tiny subset, and every downstream number is then computed on the wrong cells.
    """
    expected = context.get("expected_cell_counts")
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
    problems = []
    for group, n_expected in expected.items():
        n_got = reported.get(group)
        if n_got is None:
            problems.append(f"{group!r} absent from group_sizes")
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


#: Order matters only for readability of the report; checks are independent.
DEFAULT_CHECKS: list[Callable[[dict, dict], CheckResult]] = [
    check_answerability,
    check_required_keys,
    check_cell_counts,
    check_result_alignment,
    check_gene_symbols,
    check_logfc_magnitude,
    check_pvalue_range,
    check_significant_fraction,
    check_markers_present,
]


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
