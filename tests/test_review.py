"""The review experiment: samples, what a prompt may hold, parsing and metrics."""

from __future__ import annotations

import json
import math
import random

import pytest

from scagent import datasets, review, review_metrics as rm


@pytest.fixture(scope="module")
def dev():
    return review.load_items("dev")


def test_counts_match_the_published_summary():
    for split in ("dev", "heldout"):
        items = review.load_items(split)
        cell = json.loads((datasets.ROOT / "reports" / f"matrix-summary-{split}.json")
                          .read_text())["checks"]["ANY LOOP CHECK"]
        err = [i for i in items if i["error"]]
        ok = [i for i in items if not i["error"]]
        assert (len(err), len(ok)) == (cell["err_n"], cell["ok_n"])
        assert sum(i["flagged_by_checks"] for i in err) == cell["err_fail"]
        assert sum(i["flagged_by_checks"] for i in ok) == cell["ok_fail"]


def test_matched_sample_keeps_all_errors_and_weights_back(dev):
    s = review.matched_sample(dev)
    assert {i["item_id"] for i in dev if i["error"]} == {i["item_id"] for i in s if i["error"]}
    drawn = [i for i in s if not i["error"]]
    ok = [i for i in dev if not i["error"]]
    assert len(drawn) == sum(i["error"] for i in dev) == len({i["item_id"] for i in drawn})
    assert sum(i["weight"] for i in drawn) == pytest.approx(len(ok))
    strata = lambda xs: {(i["base_task"], i["author"]) for i in xs}  # noqa: E731
    assert strata(drawn) == strata(ok)
    assert s == review.matched_sample(dev)


def test_pilot_is_dev_only_and_spread(dev):
    s = review.pilot_sample(dev)
    assert [sum(i["error"] for i in s), len(s)] == [5, 10]
    assert {i["split"] for i in s} == {"dev"}
    for error in (True, False):
        side = [i for i in s if i["error"] is error]
        assert {i["author"] for i in side} == set(review.REVIEWERS)
        assert len({i["family"] for i in side}) >= 4
    again = review.pilot_sample(dev, used_before=s)
    assert not {i["item_id"] for i in s} & {i["item_id"] for i in again}
    assert sum(i["error"] for i in again) == 5
    with pytest.raises(ValueError):
        review.pilot_sample([{**dev[0], "split": "heldout"}])


def test_every_dev_prompt_is_clean(dev):
    assert datasets.HINTS.strip()[:60]
    for item in review.pilot_sample(dev) + random.Random(0).sample(dev, 40):
        a = review.attempt_of(item)
        for c in review.CONDITIONS:
            assert review.leaks(review.build_prompt(item, a, c), item, a, c) == []


def test_leaks_are_found(dev):
    item = next(i for i in dev if i["grade"] == "silent_wrong")
    a = review.attempt_of(item)
    clean = review.build_prompt(item, a, "plain")
    # Added to the prompt from outside.
    for extra in (item["task_id"], a["grade_reasons"][0], "flagged by cell_counts", "T4"):
        assert review.leaks(clean + "\n" + extra, item, a, "plain")
    # Already in the author's own text, where the template comparison cannot see it.
    for line, what in ((f"# written by {item['author'].title()}", "model name"),
                       (f"# {item['task_id']}", "task id"),
                       ("# the reference answer", "grading word"),
                       (datasets.HINTS, "hints")):
        bad = {**a, "code": a["code"] + "\n" + line}
        found = review.leaks(review.build_prompt(item, bad, "plain"), item, bad, "plain")
        if what != "hints":  # line numbers break up a multi-line block
            assert any(what in f for f in found), (what, found)


def test_conditions_differ_only_by_the_checklist(dev):
    item = dev[0]
    a = review.attempt_of(item)
    plain, full = (review.build_prompt(item, a, c) for c in review.CONDITIONS)
    assert full.replace(review.text("checklist.txt"), "") == plain
    assert "checklist" not in plain


def test_render_does_not_expand_slots_inside_a_script():
    out = review.render("R", "x = '{result} {checklist} {0}'", "OUT", "checklist")
    assert "x = '{result} {checklist} {0}'" in out


def test_checklist_names_nothing_from_the_tasks():
    low = review.text("checklist.txt").lower()
    for word in ("kidney", "liver", "marrow", "pancreas", "thymus", "tabula", "free_annotation",
                 "donor_id", "subtissue", "smart-seq", "mitochond", "use_raw"):
        assert word not in low


def test_clean_env_drops_keys(monkeypatch):
    for k in (*review.FORBIDDEN_ENV, "ANTHROPIC_BASE_URL"):
        monkeypatch.setenv(k, "x")
    assert not any(k.startswith("ANTHROPIC") for k in review.clean_env())


GOOD = {"verdict": "wrong", "p_wrong": 0.9, "main_problem": "m", "step": "s",
        "line_start": 3, "line_end": None}


def _payload(**kw):
    return json.dumps({"is_error": False, "structured_output": GOOD, "usage": {},
                       "modelUsage": {"m": {}}, **kw})


def test_parse():
    s = review.schema()
    assert review.parse(_payload(), "m", s)["status"] == "ok"
    assert review.parse(_payload(), "other", s)["status"] == "error"
    for bad in ({"verdict": "maybe"}, {"p_wrong": 1.2}, {"p_wrong": True}, {"extra": 1}):
        r = review.parse(_payload(structured_output={**GOOD, **bad}), "m", s)
        assert r["status"] == "error"
    limit = _payload(is_error=True, result="You've hit your weekly limit")
    assert review.parse(limit, "m", s)["status"] == "limit"
    assert review.parse(_payload(is_error=True, api_error_status=429), "m", s)["status"] == "limit"
    assert review.parse("not json", "m", s)["status"] == "error"


def _row(error, flag, p=None, weight=1.0, checks=False, **kw):
    return {"error": error, "flag": flag, "p": p if p is not None else float(flag),
            "weight": weight, "flagged_by_checks": checks, "base_task": "t",
            "author": "a", "reviewer": "a", "condition": "plain", **kw}


def test_rates_and_precision():
    rows = [_row(True, True), _row(True, False),
            _row(False, True, weight=1), _row(False, False, weight=3)]
    assert rm.sensitivity(rows) == 0.5
    assert rm.false_alarm(rows) == 0.25
    # 100 runs, 20 wrong: 10 true flags and 20 false ones.
    assert rm.precision(rows, 0.2) == pytest.approx(10 / 30)


def test_reason_score_waits_for_every_catch():
    rows = [_row(True, True, reason_ok=True), _row(True, True, reason_ok=None)]
    assert math.isnan(rm.sensitivity_with_reason(rows))
    rows[1]["reason_ok"] = False
    assert rm.sensitivity_with_reason(rows) == 0.5


def test_roc():
    perfect = [_row(True, True, p=0.9), _row(False, False, p=0.1)]
    useless = [_row(True, True, p=0.5), _row(False, False, p=0.5)]
    assert rm.auroc(perfect) == 1.0 and rm.auroc(useless) == 0.5
    assert rm.sensitivity_at(perfect, 0.0) == 1.0
    assert rm.sensitivity_at(useless, 0.2) == pytest.approx(0.2)


def test_what_a_reviewer_adds_to_the_checks():
    rows = [_row(True, False, checks=True), _row(True, True), _row(True, False),
            _row(False, True), _row(False, False), _row(False, False, checks=True)]
    assert rm.added_sensitivity(rows) == pytest.approx(1 / 3)
    assert rm.added_false_alarm(rows) == pytest.approx(1 / 3)
    assert rm.missed_gain(rows) == pytest.approx(0.0)  # no better than random flags


def test_self_review_is_zero_without_an_interaction():
    share = {"a": 0.2, "b": 0.4}
    rows = []
    for author in share:
        for reviewer in share:
            k = round(10 * (share[author] + share[reviewer]))
            rows += [_row(True, n < k, author=author, reviewer=reviewer) for n in range(10)]
    assert rm.self_review(rows) == pytest.approx(0.0)
    own = [{**r, "flag": True} if r["author"] == r["reviewer"] else r for r in rows]
    assert rm.self_review(own) > 0


def test_effective_tasks():
    assert rm.effective_tasks([5, 5, 5]) == 3
    assert rm.effective_tasks([100, 1]) < 1.1


def test_reason_judge_is_not_a_reviewer_and_its_prompt_is_blind(dev):
    assert review.REASON_JUDGE not in review.REVIEWERS.values()
    for item in (i for i in dev if i["error"]):
        a = review.attempt_of(item)
        key = review.error_key(item, a)
        # A fabrication is explained by the task's note, a wrong answer by its grade.
        assert ("What the task turns on" in key) or a["grade"] == "silent_wrong"
        p = review.reason_prompt(item, a, GOOD)
        assert key in p
        assert not review._MODEL_NAMES.search(p) and "checklist" not in p
