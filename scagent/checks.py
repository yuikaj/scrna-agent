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
        return not any(r.failed for r in self.results)

    @property
    def failures(self) -> list[CheckResult]:
        return [r for r in self.results if r.failed]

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


def check_required_keys(result: dict, context: dict) -> CheckResult:
    """The result must contain what the task asked for."""
    required = context.get("required_keys") or []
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
            "difference, which is not biologically possible. The test was almost "
            "certainly run on raw counts rather than normalized values.",
            detail={"max_abs": worst},
        )
    return CheckResult(
        "logfc_magnitude",
        PASS,
        f"largest |log2FC| is {worst:.1f}, within the plausible range",
        detail={"max_abs": worst},
    )


def check_pvalue_sanity(result: dict, context: dict) -> CheckResult:
    """P-values must be in [0, 1] and must not all be significant."""
    pvals = _numbers(result.get("pvals_adj"))
    if not pvals:
        return CheckResult("pvalue_sanity", SKIP, "no adjusted p-values in result")
    bad = [p for p in pvals if math.isnan(p) or p < 0 or p > 1]
    if bad:
        return CheckResult(
            "pvalue_sanity",
            FAIL,
            f"{len(bad)} adjusted p-values are NaN or outside [0, 1].",
            detail={"n_bad": len(bad)},
        )
    frac = sum(1 for p in pvals if p < 0.05) / len(pvals)
    if frac > MAX_SIGNIFICANT_FRACTION:
        return CheckResult(
            "pvalue_sanity",
            FAIL,
            f"{frac:.0%} of tested genes are significant. A test that calls most of "
            "the transcriptome differential has a broken null, not a strong signal.",
            detail={"significant_fraction": frac},
        )
    return CheckResult(
        "pvalue_sanity",
        PASS,
        f"{frac:.1%} of tested genes significant, p-values in range",
        detail={"significant_fraction": frac},
    )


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
    check_required_keys,
    check_cell_counts,
    check_gene_symbols,
    check_logfc_magnitude,
    check_pvalue_sanity,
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
