"""What the retry prompt says about a failed check: the feedback-wording ablation.

Three arms, applied to check failures only (an execution error is passed on
verbatim in every arm, since a traceback is not the thing being varied):

retry_only    that the output failed the checks, and nothing about which or why
diagnosis     each failed check's own message: what is wrong and the evidence
prescription  the diagnosis plus one sentence per check on what to do instead

The diagnosis text is the check's message from ``checks.py``, unchanged. The
prescriptions live here rather than in ``checks.py`` so that the frozen file,
and its sha256 in reports/split.json, stay as they were.
"""

from __future__ import annotations

from . import checks

RETRY_ONLY = "retry_only"
DIAGNOSIS = checks.DIAGNOSIS
PRESCRIPTION = "prescription"
STYLES = (RETRY_ONLY, DIAGNOSIS, PRESCRIPTION)

RETRY_ONLY_TEXT = (
    "The analysis ran, but its output did not pass the automatic checks. "
    "Review the analysis and try again."
)

#: One sentence per check: what to do instead. Each says what a correct analysis
#: does, never what the answer is.
PRESCRIPTIONS = {
    "replication_unit": (
        "Aggregate counts per mouse (pseudobulk) and test with mice as the "
        "replicates; if there are too few mice per group for that, answer "
        "cannot_determine."
    ),
    "pvalue_floor": (
        "Recompute the test with mice, not cells, as the unit of replication, "
        "for example a pseudobulk test on per-mouse aggregates."
    ),
    "composition_replication": (
        "A difference in proportions needs at least 3 mice per group; with "
        "fewer, set conclusion to cannot_determine and say why."
    ),
    "sorting_signature": (
        "When cell-type proportions are shaped by sorting, they do not estimate "
        "the tissue's composition; do not compare them across groups, and answer "
        "cannot_determine if the question needs that comparison."
    ),
    "confound_scan": (
        "Compare only mice that differ in the factor asked about and agree on "
        "the confounder; if no such subset exists, answer cannot_determine."
    ),
    "label_resolution": (
        "Look for the population in every annotation column, including "
        "free_annotation, and analyse it from there before concluding it is "
        "absent."
    ),
    "logfc_magnitude": (
        "Pass use_raw=False to sc.tl.rank_genes_groups (or compute fold changes "
        "yourself on log-normalized values)."
    ),
    "use_raw_static": (
        "Pass use_raw=False to sc.tl.rank_genes_groups so the test reads the "
        "normalized adata.X."
    ),
    "cell_counts": (
        "Select the cells with the label the question names, and report "
        "group_sizes keyed by those labels."
    ),
}


def render(report: checks.CheckReport, style: str) -> str:
    """The failure text for the retry prompt, for a report with failures."""
    if report.passed:
        return ""
    if style == RETRY_ONLY:
        return RETRY_ONLY_TEXT
    text = report.feedback()
    if style != PRESCRIPTION:
        return text
    lines = ["The analysis ran but its output failed these checks:"]
    for r in report.failures:
        lines.append(f"- {r.name}: {r.message}")
        if r.name in PRESCRIPTIONS:
            lines.append(f"  What to do: {PRESCRIPTIONS[r.name]}")
    return "\n".join(lines)


def check_style(style: str) -> str:
    """The feedback_style the checks themselves see: theirs, or diagnosis."""
    return style if style in (checks.DIAGNOSIS, checks.MECHANISM) else checks.DIAGNOSIS
