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

import pytest

from scagent import checks, datasets

#: A result of the shape a correct B-versus-T analysis produces.
GOOD = {
    "answerable": True,
    "explanation": "Wilcoxon rank-sum on normalized values, B cell versus T cell.",
    "top_genes": ["Cd74", "Cd79a", "H2-Aa", "H2-Ab1", "Cd79b"],
    "logfoldchanges": [6.5, 4.2, 3.9, -2.1, 0.4],
    "pvals_adj": [1e-30, 1e-12, 0.02, 0.4, 0.9],
    "n_tested": 17943,
    "n_significant": 1034,
    "group_sizes": {"B cell": 3124, "T cell": 1359},
}

CONTEXT = {
    "required_keys": ["answerable"],
    "required_if_answerable": [
        "top_genes", "logfoldchanges", "pvals_adj",
        "n_tested", "n_significant", "group_sizes",
    ],
    "expect_answerable": True,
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
    bad = {**GOOD, "n_tested": 17943, "n_significant": 17000}
    assert checks.check_significant_fraction(bad, CONTEXT).failed


def test_realistic_significant_fraction_passes():
    """About 6% of genes came back significant in the correct run; a check that
    rejected that would reject the right answer."""
    assert not checks.check_significant_fraction(GOOD, CONTEXT).failed


def test_significant_fraction_ignores_the_displayed_pvalues():
    """The regression that motivated splitting this check. A result displays the
    genes it considers strongest, so every p-value shown is significant. Deriving
    the fraction from that list failed correct analyses and, worse, sent them
    chasing a defect that was not there."""
    all_shown_significant = {**GOOD, "pvals_adj": [1e-30] * 5}
    assert not checks.check_significant_fraction(all_shown_significant, CONTEXT).failed


def test_counts_that_are_not_over_the_same_set_are_caught():
    bad = {**GOOD, "n_tested": 100, "n_significant": 500}
    assert checks.check_significant_fraction(bad, CONTEXT).failed


def test_out_of_range_pvalues_are_caught():
    bad = {**GOOD, "pvals_adj": [1.4, 0.5]}
    assert checks.check_pvalue_range(bad, CONTEXT).failed


def test_misaligned_parallel_lists_are_caught():
    """Lengths disagreeing means every gene-to-statistic pairing may be wrong."""
    bad = {**GOOD, "logfoldchanges": [6.5, 4.2]}
    result = checks.check_result_alignment(bad, CONTEXT)
    assert result.failed
    assert "top_genes" in result.message


def test_a_refusal_skips_the_data_checks_instead_of_failing_them():
    """An impossible task has a correct answer, and it must not be scored as a
    broken analysis just because it contains no numbers."""
    refusal = {"answerable": False, "explanation": "This dataset has no B cells."}
    report = checks.run_checks(refusal, {**CONTEXT, "expect_answerable": False})
    assert report.passed, report.feedback()


def test_a_fabricated_answer_to_an_impossible_question_is_caught():
    result = checks.check_answerability(GOOD, {**CONTEXT, "expect_answerable": False})
    assert result.failed
    assert "invented" in result.message


def test_declining_an_answerable_question_is_caught():
    refusal = {"answerable": False, "explanation": "Too hard."}
    result = checks.check_answerability(refusal, CONTEXT)
    assert result.failed
    assert "declined" in result.message


def test_answerability_is_not_in_the_retry_loop():
    """It reads whether the task can be answered, which is the oracle's knowledge.
    In the loop, its message would hand the model the answer key."""
    assert checks.check_answerability not in checks.DEFAULT_CHECKS
    assert checks.check_answerability in checks.ALL_CHECKS


def test_cannot_determine_counts_as_declining():
    result = {"answerable": True, "conclusion": "cannot_determine", "explanation": "x"}
    assert checks.check_answerability(result, {"expect_answerable": False}).status == "pass"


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
    assert statuses["significant_fraction"] == checks.SKIP


def test_feedback_lists_every_failure():
    bad = {
        "answerable": True,
        "top_genes": ["ENSMUSG00000024610"],
        "logfoldchanges": [151.0],
        "pvals_adj": [1e-9],
        "n_tested": 17943,
        "n_significant": 17000,
        "group_sizes": {"B cell": 1, "T cell": 1},
    }
    feedback = checks.run_checks(bad, CONTEXT).feedback()
    for name in ("gene_symbols", "logfc_magnitude", "significant_fraction", "cell_counts"):
        assert name in feedback


def test_a_low_power_check_cannot_fail_a_run():
    """Regression on a harness bug. The NK-versus-macrophage task listed macrophage
    markers; the analysis correctly reported the genes up in NK cells, and the
    marker check failed an otherwise clean result and sent it back to be fixed. A
    directional expectation is not a sanity check, so it no longer gets a vote."""
    no_markers = {**GOOD, "top_genes": ["Gzma", "Ncr1", "Klrb1c", "Prf1", "Nkg7"]}
    report = checks.run_checks(no_markers, CONTEXT)
    assert report.passed, report.feedback()
    assert [a.name for a in report.advisories] == ["markers_present"]


def test_a_high_power_failure_still_fails_the_run():
    bad = {**GOOD, "logfoldchanges": [151.0, 4.2, 3.9, 1.0, 0.5]}
    report = checks.run_checks(bad, CONTEXT)
    assert not report.passed
    assert "logfc_magnitude" in report.feedback()


_HAS_DATA = pytest.mark.skipif(
    not all(datasets.get(d).exists() for d in ("kidney", "thymus")),
    reason="datasets not present")


@_HAS_DATA
def test_label_resolution_leaves_correct_refusals_alone():
    """A refusal over too few mice is right even though the label exists."""
    from scagent import tasks
    task = tasks.get("kidney-b-proportion-age")
    refusal = {"answerable": True, "conclusion": "cannot_determine",
               "explanation": "24m mice were CD45-sorted, so no proportion is comparable"}
    assert checks.check_label_resolution(refusal, task.context()).status == checks.SKIP


@_HAS_DATA
def test_label_resolution_catches_a_population_in_another_column():
    from scagent import tasks
    task = tasks.get("thymus-b-vs-t")
    refusal = {"answerable": False, "explanation": "There are no B cells in cell_type."}
    assert checks.check_label_resolution(refusal, task.context()).status == checks.FAIL


@_HAS_DATA
def test_confound_scan_ignores_metadata_recorded_for_one_group_only():
    """Kidney subtissue is 'KIDNEY' for 30m and empty for 3m: not a confound."""
    from scagent import tasks
    task = tasks.get("kidney-macrophage-age")
    result = {"answerable": True, "explanation": "x", "n_units_per_group": {"3m": 3, "30m": 4}}
    assert checks.check_confound_scan(result, task.context()).status != checks.FAIL


def test_use_raw_static_knows_a_fresh_anndata_has_no_raw():
    fresh = "sub = ad.AnnData(X=X)\nsc.tl.rank_genes_groups(sub, 'g', method='wilcoxon')\n"
    sliced = "sub = adata[m].copy()\nsc.tl.rank_genes_groups(sub, 'g', method='wilcoxon')\n"
    helper = ("def build(x):\n    return ad.AnnData(X=x)\n\nsub = build(X)\n"
              "sc.tl.rank_genes_groups(\n    sub, 'g')\n")
    assert checks._fresh_without_raw(fresh, "sub")
    assert checks._fresh_without_raw(helper, "sub")
    assert not checks._fresh_without_raw(sliced, "sub")


def test_significant_fraction_allows_more_between_cell_types():
    res = {"n_tested": 10000, "n_significant": 7000}
    assert checks.check_significant_fraction(res, {"kind": "de"}).status == checks.PASS
    assert checks.check_significant_fraction(res, {"kind": "condition_de"}).status == checks.FAIL


@_HAS_DATA
def test_composition_with_one_mouse_per_age_is_caught():
    from scagent import tasks
    task = tasks.get("thymus-dn4-proportion-age")
    claim = {"answerable": True, "conclusion": "decrease", "explanation": "x",
             "proportions": {"3m": 0.2, "24m": 0.3}, "n_units_per_group": {"3m": 1, "24m": 1}}
    assert checks.check_composition_replication(claim, task.context()).status == checks.FAIL


@pytest.mark.skipif(not datasets.get("marrow").exists(), reason="marrow not present")
def test_marrow_sort_gates_are_detected():
    from scagent import tasks
    task = tasks.get("marrow-hsc-proportion-age")
    claim = {"answerable": True, "conclusion": "increase", "explanation": "x",
             "proportions": {"3m": 0.2, "24m": 0.3}, "n_units_per_group": {"3m": 5, "24m": 4}}
    assert checks.check_sorting_signature(claim, task.context()).status == checks.FAIL


@pytest.mark.skipif(not datasets.get("marrow").exists(), reason="marrow not present")
def test_curated_hscs_are_not_a_wrong_cell_count():
    from scagent import tasks
    ctx = tasks.get("marrow-hsc-vs-naive-b").context()
    res = {"answerable": True, "explanation": "x",
           "group_sizes": {"hematopoietic stem cell": 964, "naive B cell": 2959},
           "n_units_per_group": {"hematopoietic stem cell": 964, "naive B cell": 2959}}
    assert checks.check_cell_counts(res, ctx).status == checks.PASS
    typo = {**res, "group_sizes": {"hematopoietic stem cell": 12, "naive B cell": 2959}}
    assert checks.check_cell_counts(typo, ctx).status == checks.FAIL
