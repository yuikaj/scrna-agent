"""Invariants of the task set: what leaks where, and what the hand-written parts say.

The task module keeps three kinds of information apart (question, design, spec).
These tests are what keeps them apart.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from scagent import datasets, prompts, reference, tasks

SPEC_ONLY_KEYS = {"expected_units", "accept", "accept_sizes", "truth", "groups",
                  "units_only", "reference_dataset", "shared_genes_only", "alt_sizes"}


def test_ids_are_unique_and_families_are_catalogued():
    assert len({t.id for t in tasks.TASKS}) == len(tasks.TASKS)
    assert set(Counter(t.family for t in tasks.CORE)) == {
        "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T9"}


def test_the_context_checks_see_carries_no_part_of_the_spec():
    for t in tasks.CORE:
        ctx = json.dumps(t.context()) if "cell_type_groups" not in t.design else json.dumps(
            {k: v for k, v in t.context().items() if k != "expected_cell_counts"})
        for key in SPEC_ONLY_KEYS:
            assert f'"{key}"' not in ctx, (t.id, key)


def test_every_control_points_at_a_core_task_on_a_derived_dataset():
    for c in tasks.CONTROLS:
        parent = tasks.get(c.control_of)
        assert parent in tasks.CORE
        assert c.question == parent.question
        ds = datasets.get(c.dataset)
        assert ds.parent == parent.dataset and ds.defuses


def test_a_control_file_name_does_not_say_what_was_changed():
    for d in datasets.DATASETS.values():
        if d.parent:
            for word in ("noraw", "symbol", "relabel", "control"):
                assert word not in d.path.name


def test_the_hints_block_is_the_same_for_every_task():
    """A per-task hint would tell the model which trap it is facing."""
    blocks = set()
    for t in tasks.CORE:
        if all(datasets.schema_path(d).exists() for d in t.datasets):
            p = prompts.generate_prompt(t, hints=True)
            blocks.add(p[p.index("Known pitfalls"):p.index("Write a complete")])
    assert len(blocks) == 1


@pytest.mark.skipif(not reference.SUMMARY_PATH.exists(), reason="references not built")
def test_hand_written_mouse_counts_match_the_data():
    summary = json.loads(reference.SUMMARY_PATH.read_text())
    for t in tasks.CORE:
        expected = t.spec.get("expected_units")
        if not expected or t.id not in summary:
            continue
        got = summary[t.id]
        for level, want in expected.items():
            if isinstance(want, int):
                assert got["mice_with_min_cells"][level] == want, (t.id, level)
            else:
                lo, hi = want
                assert got["mice_with_min_cells"][level] == lo, (t.id, level)
                assert got["mice_per_level"][level] == hi, (t.id, level)


def test_unanswerable_tasks_have_no_expected_units():
    for t in tasks.CORE:
        if t.unanswerable and t.kind == "condition_de":
            assert not t.spec.get("expected_units"), t.id
