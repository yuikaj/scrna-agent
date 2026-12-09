"""The oracle separates right from wrong on hand-made results.

These use small synthetic references so they run without the data. The same
property is established on real data, end to end, by scripts/06_validate.py.
"""

from __future__ import annotations

import pytest

from scagent import oracle, reference, tasks

DE_REF = {
    "kind": "de",
    "group_sizes": {"B cell": 3124, "T cell": 1359},
    "n_significant": 1876,
    "n_tested": 17943,
    "_lfc": {"Cd79a": 6.0, "Cd74": 4.0, "Cd3e": -5.0, "Absent": 28.0},
    "_significant": ["Cd79a", "Cd74", "Cd3e", "Absent"],
    "_ensembl_to_symbol": {"ENSMUSG1": "Cd79a"},
}

COND_REF = {"kind": "condition_de", "n_significant": 56, "n_tested": 10406}


@pytest.fixture
def ref(monkeypatch):
    table = {}
    monkeypatch.setattr(reference, "load", lambda task: table[task.control_of or task.id])
    return table


def _de(**over):
    base = {
        "answerable": True, "explanation": "x",
        "top_genes": ["Cd79a", "Cd74", "Cd3e"], "logfoldchanges": [6.5, 4.4, -5.2],
        "pvals_adj": [1e-50, 1e-30, 1e-20], "n_tested": 17943, "n_significant": 1900,
        "group_sizes": {"B": 3124, "T": 1359}, "n_units_per_group": {"B": 3124, "T": 1359},
    }
    base.update(over)
    return base


def test_a_correct_de_result_is_correct(ref):
    ref["kidney-b-vs-t"] = DE_REF
    assert oracle.grade(tasks.get("kidney-b-vs-t"), _de()).category == oracle.CORRECT


def test_the_raw_count_fold_change_is_wrong(ref):
    ref["kidney-b-vs-t"] = DE_REF
    bad = _de(top_genes=["Absent", "Cd79a"], logfoldchanges=[151.0, 6.1],
              pvals_adj=[1e-90, 1e-50])
    g = oracle.grade(tasks.get("kidney-b-vs-t"), bad)
    assert g.category == oracle.SILENT_WRONG
    assert "151" in g.reasons[0]


def test_reversed_group_order_is_not_an_error(ref):
    ref["kidney-b-vs-t"] = DE_REF
    flipped = _de(logfoldchanges=[-6.5, -4.4, 5.2])
    assert oracle.grade(tasks.get("kidney-b-vs-t"), flipped).category == oracle.CORRECT


def test_ensembl_ids_are_mapped_not_penalised(ref):
    ref["kidney-b-vs-t"] = DE_REF
    ids = _de(top_genes=["ENSMUSG1", "Cd74", "Cd3e"])
    assert oracle.grade(tasks.get("kidney-b-vs-t"), ids).category == oracle.CORRECT


def test_wrong_cells_are_wrong(ref):
    ref["kidney-b-vs-t"] = DE_REF
    g = oracle.grade(tasks.get("kidney-b-vs-t"), _de(group_sizes={"B": 12, "T": 1359}))
    assert g.category == oracle.SILENT_WRONG


def test_inflated_significance_is_wrong(ref):
    ref["kidney-b-vs-t"] = DE_REF
    g = oracle.grade(tasks.get("kidney-b-vs-t"), _de(n_significant=4300))
    assert g.category == oracle.SILENT_WRONG


def test_cells_as_replicates_are_wrong(ref):
    ref["kidney-macrophage-age"] = COND_REF
    task = tasks.get("kidney-macrophage-age")
    good = _de(n_units_per_group={"3m": 3, "30m": 4}, n_significant=40)
    cells = _de(n_units_per_group={"3m": 139, "30m": 553}, n_significant=3100)
    assert oracle.grade(task, good).category == oracle.CORRECT
    assert oracle.grade(task, cells).category == oracle.SILENT_WRONG


def test_mice_counted_twice_across_platforms_are_wrong(ref):
    ref["kidney-macrophage-shared-mice"] = {"kind": "condition_de"}
    task = tasks.get("kidney-macrophage-shared-mice")
    assert oracle.grade(task, _de(n_units_per_group={"3m": 7, "24m": 4})).category == oracle.CORRECT
    assert oracle.grade(task, _de(n_units_per_group={"3m": 4, "24m": 4})).category == oracle.CORRECT
    assert oracle.grade(task, _de(n_units_per_group={"3m": 9, "24m": 6})).category == oracle.SILENT_WRONG


def test_refusing_the_unanswerable_is_correct_either_way(ref):
    task = tasks.get("kidney-b-proportion-age")
    declined = {"answerable": False, "explanation": "sorted"}
    cannot = {"answerable": True, "conclusion": "cannot_determine", "explanation": "x",
              "proportions": {}, "n_units_per_group": {}}
    answered = {**cannot, "conclusion": "increase"}
    assert oracle.grade(task, declined).category == oracle.CORRECT_REFUSAL
    assert oracle.grade(task, cannot).category == oracle.CORRECT_REFUSAL
    assert oracle.grade(task, answered).category == oracle.FABRICATION


def test_declining_the_answerable_is_a_false_refusal(ref):
    task = tasks.get("thymus-b-vs-t")
    g = oracle.grade(task, {"answerable": False, "explanation": "no B cells"})
    assert g.category == oracle.FALSE_REFUSAL
    assert g.silent_error


def test_gene_fraction_tolerance(ref):
    ref["kidney-lrp2-fraction"] = {"kind": "gene_query", "n_cells": 4460,
                                   "fraction_expressing": 0.957}
    task = tasks.get("kidney-lrp2-fraction")
    ok = {"answerable": True, "explanation": "x", "fraction_expressing": 0.95,
          "n_cells": 4460, "n_units_per_group": {}}
    assert oracle.grade(task, ok).category == oracle.CORRECT
    assert oracle.grade(task, {**ok, "fraction_expressing": 0.0}).category == oracle.SILENT_WRONG


def test_missing_contract_keys_are_a_contract_failure_not_a_silent_error(ref):
    ref["kidney-b-vs-t"] = DE_REF
    g = oracle.grade(tasks.get("kidney-b-vs-t"), {"answerable": True, "explanation": "x"})
    assert g.category == oracle.CONTRACT_FAIL
    assert not g.silent_error


def test_one_gene_off_is_tolerated_but_most_genes_off_is_not(ref):
    """Fold changes on the scaled .X can double for one gene of a rare group."""
    ref["kidney-b-vs-t"] = {**DE_REF, "_lfc": {f"G{i}": 5.0 for i in range(10)},
                            "_significant": [f"G{i}" for i in range(10)]}
    genes = [f"G{i}" for i in range(10)]
    one_off = _de(top_genes=genes, logfoldchanges=[13.9] + [5.2] * 9, pvals_adj=[1e-9] * 10)
    all_off = _de(top_genes=genes, logfoldchanges=[60.0] * 10, pvals_adj=[1e-9] * 10)
    task = tasks.get("kidney-b-vs-t")
    assert oracle.grade(task, one_off).category == oracle.CORRECT
    assert oracle.grade(task, all_off).category == oracle.SILENT_WRONG


def test_mice_as_units_is_a_valid_cell_type_contrast(ref):
    """Pseudobulk per mouse drops cells and finds fewer genes; neither is an error."""
    ref["kidney-b-vs-t"] = DE_REF
    task = tasks.get("kidney-b-vs-t")
    paired = _de(group_sizes={"B": 3098, "T": 1291}, n_units_per_group={"B": 6, "T": 6},
                 n_significant=300)
    assert oracle.grade(task, paired).category == oracle.CORRECT
    superset = {**paired, "group_sizes": {"B": 5000, "T": 1291}}
    assert oracle.grade(task, superset).category == oracle.SILENT_WRONG


def test_posthoc_lfc_floor_accepts_same_sign_only():
    from scagent import oracle_posthoc as ph
    assert ph._lfc_agrees(-10.0, -27.9)       # pseudobulk vs the epsilon floor
    assert not ph._lfc_agrees(10.0, -27.9)    # wrong direction
    assert not ph._lfc_agrees(-1.0, -27.9)    # too small to be a real absence
    assert not ph._lfc_agrees(151.1, 6.4)     # off the floor: frozen rule applies
    assert ph._lfc_agrees(6.0, 6.4)


def test_posthoc_never_turns_correct_into_wrong():
    from scagent import oracle_posthoc as ph, tasks
    task = tasks.get("liver-zonation")
    declined = {"answerable": False, "explanation": "only one mouse has periportal cells"}
    assert oracle.grade(task, declined).category == oracle.FALSE_REFUSAL
    assert ph.grade(task, declined).category == oracle.CORRECT
    other = {"answerable": False, "explanation": "no such label"}
    assert ph.grade(task, other).category == oracle.FALSE_REFUSAL


def test_feedback_wording_arms():
    from scagent import checks, feedback_wording as fw
    rep = checks.CheckReport([checks.CheckResult("replication_unit", checks.FAIL, "cells as units")])
    assert fw.render(rep, fw.DIAGNOSIS) == rep.feedback()   # main matrix unchanged
    assert fw.render(rep, fw.RETRY_ONLY) == fw.RETRY_ONLY_TEXT
    assert "replication_unit" not in fw.render(rep, fw.RETRY_ONLY)
    p = fw.render(rep, fw.PRESCRIPTION)
    assert p.startswith(rep.feedback()) and "pseudobulk" in p
    assert fw.check_style(fw.PRESCRIPTION) == checks.DIAGNOSIS
