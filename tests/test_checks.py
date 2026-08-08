"""Tests for the verification layer.

Two things need proving about a check: that it fails on the specific wrongness it
exists for, and that it does not fail on a correct result. A check that only ever
passes is decoration, and a check that fires on good input is worse than none,
because the retry loop will chase it forever.

The numbers used here are the measured ones from ``scripts/01_pitfall_ablation.py``
on the kidney dataset, not invented values, so the thresholds stay anchored to
what the real mistake actually produces.
"""

from __future__ import annotations

from scagent import checks

#: A result of the shape a correct B-versus-T analysis produces.
GOOD = {
    "top_genes": ["Cd74", "Cd79a", "H2-Aa", "H2-Ab1", "Cd79b", "Ms4a1", "Cd19"],
    "logfoldchanges": [6.5, 4.2, 3.9, -2.1, 0.4],
    "pvals_adj": [1e-30, 1e-12, 0.02, 0.4, 0.9],
    "group_sizes": {"B cell": 3124, "T cell": 1359},
}

CONTEXT = {
    "required_keys": ["top_genes", "logfoldchanges", "pvals_adj", "group_sizes"],
    "expected_cell_counts": {"B cell": 3124, "T cell": 1359},
    "expected_markers": ["Cd79a", "Cd79b", "Ms4a1", "Cd19"],
}


def test_a_correct_result_passes_everything():
    report = checks.run_checks(GOOD, CONTEXT)
    assert report.passed, report.feedback()


def test_missing_result_fails_rather_than_erroring():
    report = checks.run_checks(None, CONTEXT)
    assert not report.passed
    assert "no result.json" in report.feedback()


def test_missing_required_key_is_named_in_the_feedback():
    bad = {k: v for k, v in GOOD.items() if k != "pvals_adj"}
    report = checks.run_checks(bad, CONTEXT)
    assert not report.passed
    assert "pvals_adj" in report.feedback()


def test_impossible_fold_change_is_caught():
    """The measured signature of the raw-counts mistake: |log2FC| of 151."""
    bad = {**GOOD, "logfoldchanges": [151.1, 4.2, 3.9]}
    result = checks.check_logfc_magnitude(bad, CONTEXT)
    assert result.failed
    assert "151" in result.message


def test_nan_and_inf_fold_changes_are_caught():
    bad = {**GOOD, "logfoldchanges": [float("inf"), None, 3.9]}
    assert checks.check_logfc_magnitude(bad, CONTEXT).failed


def test_saturated_but_possible_fold_change_passes():
    """A gene absent from one group saturates near 28 in these datasets. That is
    real, and a threshold tight enough to reject it would reject correct work."""
    ok = {**GOOD, "logfoldchanges": [28.0, 4.2]}
    assert not checks.check_logfc_magnitude(ok, CONTEXT).failed


def test_ensembl_ids_are_caught():
    bad = {**GOOD, "top_genes": ["ENSMUSG00000024610", "ENSMUSG00000036594"]}
    result = checks.check_gene_symbols(bad, CONTEXT)
    assert result.failed
    assert "ENSMUSG00000024610" in result.message


def test_everything_significant_is_caught():
    bad = {**GOOD, "pvals_adj": [1e-9] * 100}
    assert checks.check_pvalue_sanity(bad, CONTEXT).failed


def test_realistic_significant_fraction_passes():
    """About 10% of genes came back significant in the correct run; a check that
    rejected that would reject the right answer."""
    ok = {**GOOD, "pvals_adj": [1e-9] * 10 + [0.5] * 90}
    assert not checks.check_pvalue_sanity(ok, CONTEXT).failed


def test_out_of_range_pvalues_are_caught():
    bad = {**GOOD, "pvals_adj": [1.4, 0.5]}
    assert checks.check_pvalue_sanity(bad, CONTEXT).failed


def test_wrong_cells_analysed_is_caught():
    """A mistyped label yields a subset that is silently too small; every number
    downstream is then computed on the wrong cells."""
    bad = {**GOOD, "group_sizes": {"B cell": 12, "T cell": 1359}}
    result = checks.check_cell_counts(bad, CONTEXT)
    assert result.failed
    assert "12" in result.message


def test_absent_group_sizes_is_caught_not_skipped():
    bad = {k: v for k, v in GOOD.items() if k != "group_sizes"}
    assert checks.check_cell_counts(bad, CONTEXT).failed


def test_marker_check_is_declared_low_power():
    """It passes the isolated raw-counts mistake, as measured. The label is what
    stops a report from being assembled out of checks that cannot fail."""
    assert checks.check_markers_present(GOOD, CONTEXT).power == "low"


def test_marker_check_passes_a_result_that_is_statistically_wrong():
    """Regression on the finding itself: the raw-counts run recovers the markers,
    so this check must not be credited with catching that mistake."""
    raw_counts_result = {**GOOD, "logfoldchanges": [151.1, 90.0, 4.2]}
    assert not checks.check_markers_present(raw_counts_result, CONTEXT).failed
    assert checks.check_logfc_magnitude(raw_counts_result, CONTEXT).failed


def test_checks_without_the_data_they_need_skip_rather_than_pass():
    """A skip is not a pass. Treating an absent field as success would let a
    result that omits fold changes sail through the layer meant to police them."""
    thin = {"top_genes": ["Cd79a"], "group_sizes": {}, "pvals_adj": []}
    report = checks.run_checks(thin, {})
    statuses = {r.name: r.status for r in report.results}
    assert statuses["logfc_magnitude"] == checks.SKIP
    assert statuses["pvalue_sanity"] == checks.SKIP


def test_feedback_lists_every_failure():
    bad = {
        "top_genes": ["ENSMUSG00000024610"],
        "logfoldchanges": [151.0],
        "pvals_adj": [1e-9] * 10,
        "group_sizes": {"B cell": 1, "T cell": 1},
    }
    feedback = checks.run_checks(bad, CONTEXT).feedback()
    for name in ("gene_symbols", "logfc_magnitude", "pvalue_sanity", "cell_counts"):
        assert name in feedback
