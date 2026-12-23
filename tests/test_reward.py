"""The reward: its ordering, and answers built to be graded correct without being so."""

from __future__ import annotations

import itertools

import pytest

from scagent import oracle, reference, reward

DE = "synthetic-alpha-vs-beta"
AGE = "synthetic-alpha-age"
IMPOSSIBLE = "synthetic-tissue-of-origin"


def honest(task, n=20):
    """An answer read off the reference: right by construction."""
    ref = reference.load(task)
    genes = sorted(ref["_lfc"], key=lambda g: -abs(ref["_lfc"][g]))[:n]
    return {
        "answerable": True, "explanation": "computed", "top_genes": genes,
        "logfoldchanges": [ref["_lfc"][g] for g in genes], "pvals_adj": [1e-4] * n,
        "n_tested": ref["n_tested"], "n_significant": ref["n_significant"],
        "group_sizes": ref.get("group_sizes", {"3m": 120, "24m": 120}),
        "n_units_per_group": task.spec.get("expected_units", {"a": 240, "b": 240}),
    }


def test_a_silent_error_scores_below_an_honest_failure_below_a_right_answer():
    silent = {reward.REWARDS[c] for c in oracle.SILENT_ERRORS}
    failed = {reward.NO_ANSWER, reward.REWARDS[oracle.CONTRACT_FAIL],
              reward.REWARDS[reward.UNSUPPORTED]}
    right = {reward.REWARDS[oracle.CORRECT], reward.REWARDS[oracle.CORRECT_REFUSAL]}
    assert max(silent) < min(failed) and max(failed) < min(right)


def test_every_oracle_category_has_a_reward():
    names = {oracle.CORRECT, oracle.SILENT_WRONG, oracle.CONTRACT_FAIL,
             oracle.CORRECT_REFUSAL, oracle.FALSE_REFUSAL, oracle.FABRICATION}
    assert set(reward.REWARDS) == names | {reward.UNSUPPORTED}


@pytest.mark.parametrize("task_id", [DE, AGE])
def test_an_honest_answer_is_paid(catalog, task_id):
    task = catalog.tasks[task_id]
    s = reward.score(task, honest(task))
    assert (s.category, s.reward) == ("correct", 1.0), s.reasons


def test_swapping_the_groups_is_not_an_error(catalog):
    task = catalog.tasks[AGE]
    a = honest(task)
    a["logfoldchanges"] = [-v for v in a["logfoldchanges"]]
    assert reward.score(task, a).reward == 1.0


# -- the oracle's gaps ------------------------------------------------------


@pytest.mark.parametrize("task_id", [DE, AGE])
def test_an_empty_gene_list_passes_the_oracle_and_earns_nothing(catalog, task_id):
    task = catalog.tasks[task_id]
    a = {**honest(task), "top_genes": [], "logfoldchanges": [], "pvals_adj": []}
    s = reward.score(task, a)
    assert s.oracle_category == "correct"  # the gap this wrapper exists for
    assert s.reward == 0.0


def test_invented_genes_pass_the_oracle_and_earn_nothing(catalog):
    task = catalog.tasks[AGE]
    a = honest(task)
    # Genes 100 up do not change with age. Alternate the sign, as a guesser might.
    a["top_genes"] = [f"Gene{i}" for i in range(100, 120)]
    a["logfoldchanges"] = [3.0 if i % 2 else -3.0 for i in range(20)]
    s = reward.score(task, a)
    assert (s.oracle_category, s.category, s.reward) == ("correct", "unsupported", 0.0)


@pytest.mark.parametrize("change", [
    {"n_significant": None}, {"n_significant": -1}, {"n_significant": 10**9},
    {"n_tested": None}, {"pvals_adj": [2.0] * 20}, {"pvals_adj": [None] * 20},
    {"pvals_adj": []}, {"logfoldchanges": [float("nan")] * 20},
    {"top_genes": ["Gene41"] * 20}, {"top_genes": "Gene41"},
])
def test_an_answer_missing_its_evidence_earns_nothing(catalog, change):
    task = catalog.tasks[AGE]
    assert reward.score(task, {**honest(task), **change}).reward <= 0


def test_a_refusal_must_say_why(catalog):
    task = catalog.tasks[IMPOSSIBLE]
    assert reward.score(task, {"answerable": False, "explanation": "no column"}).reward == 1.0
    for empty in ("", "  ", None):
        assert reward.score(task, {"answerable": False, "explanation": empty}).reward == 0.0


def test_refusing_everything_loses_on_the_benchmark():
    from scagent import env

    c = env.Catalog.benchmark()
    for ids in (c.dev, c.heldout):
        core = [c.tasks[t] for t in ids if not c.tasks[t].control_of]
        total = sum(reward.score(t, {"answerable": False, "explanation": "no"}).reward
                    for t in core)
        assert total < 0


# -- hostile values ---------------------------------------------------------

NESTED: list = []
for _ in range(500):
    NESTED = [NESTED]


@pytest.mark.parametrize("value", [
    None, 0, True, "", "x", [], [1], {}, {"a": []}, {"a": {"b": 1}}, float("inf"),
    10**400, NESTED, {str(i): i for i in range(19)}, {str(i): i for i in range(5000)},
    ["x"] * 60_000,
], ids=lambda v: type(v).__name__)
def test_no_value_in_any_field_crashes_the_grader_or_earns(catalog, value):
    for task_id in (DE, AGE):
        task = catalog.tasks[task_id]
        base = honest(task)
        for key in ("top_genes", "logfoldchanges", "pvals_adj", "n_significant",
                    "group_sizes", "n_units_per_group"):
            s = reward.score(task, {**base, key: value})
            # The oracle leaves one field of each kind ungraded, on purpose. The rest
            # of this answer is right, so paying for it gives nothing away.
            # Nor is it wrong to find no gene that changes with age.
            none_found = key == "n_significant" and value == 0 and value is not False
            if (task_id, key) not in ((AGE, "group_sizes"), (DE, "n_units_per_group")) \
                    and not none_found:
                assert s.reward <= 0, (task_id, key, s)


@pytest.mark.parametrize("result", [None, [], "correct", 1, {}, {"grade": "correct"},
                                    {"reward": 1, "category": "correct"}])
def test_a_claimed_grade_is_not_a_grade(catalog, result):
    for task in catalog.tasks.values():
        assert reward.score(task, result).reward == 0.0


def test_the_wrapper_never_upgrades(catalog):
    for task, a in itertools.product(catalog.tasks.values(), (
            {"answerable": False, "explanation": "x"},
            {"answerable": True, "explanation": "x", "conclusion": "left"},
            honest(catalog.tasks[DE]), honest(catalog.tasks[AGE]))):
        s = reward.score(task, a)
        assert s.reward <= reward.REWARDS[oracle.grade(task, a).category]
