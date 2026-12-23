"""The environment's interface, without running any code: the executor is a stub."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scagent import env, executor, prompts, reference, reward, tasks
from scagent.sandbox import ExecResult, Outcome

DE = "synthetic-alpha-vs-beta"
IMPOSSIBLE = "synthetic-tissue-of-origin"
HELD_OUT = "synthetic-gene5-fraction"
REFUSE = {"answerable": False, "explanation": "nothing records it"}


class Stub:
    """Returns prepared executions in order and remembers what it was given."""

    def __init__(self, *runs):
        self.runs, self.calls = list(runs), []

    def run(self, code, files):
        self.calls.append((code, files))
        r = self.runs.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def ran(result=None, outcome=None, stdout="", stderr="", returncode=0):
    outcome = outcome or (Outcome.OK if result is not None else Outcome.NO_RESULT)
    return ExecResult(outcome, returncode, stdout, stderr, 1.0, 100.0, Path("/work"), result)


def make(catalog, *runs, **kw):
    return env.ScAgentEnv(Stub(*runs), catalog=catalog, **kw)


def test_reset_returns_the_question_the_card_and_the_contract(catalog):
    obs, info = make(catalog).reset(DE)
    assert obs["question"] == catalog.tasks[DE].question
    assert "adata.raw.X" in obs["schema_card"] and "synthetic.h5ad" in obs["schema_card"]
    assert "top_genes" in obs["contract"] and str(reward.MIN_GENES) in obs["contract"]
    assert obs["steps_remaining"] == info["max_steps"] == env.DEFAULT_MAX_STEPS
    assert info["task_id"] == DE and info["evaluation"] is False


def test_an_episode_explores_then_answers_once(catalog):
    e = make(catalog, ran(stdout="8 mice"), ran(REFUSE))
    e.reset(IMPOSSIBLE)
    obs, r, terminated, truncated, info = e.step("# EXPLORE\nprint(1)")
    assert (r, terminated, truncated) == (0.0, False, False)
    assert obs["stdout"] == "8 mice" and info["kind"] == "explore"
    obs, r, terminated, truncated, info = e.step("submit")
    assert (r, terminated, truncated) == (1.0, True, False)
    assert info["category"] == "correct_refusal"
    with pytest.raises(env.EpisodeOver):
        e.step("submit again")


def test_a_wrong_answer_ends_the_episode_with_a_penalty(catalog):
    e = make(catalog, ran({**REFUSE, "answerable": True, "conclusion": "left"}))
    e.reset(IMPOSSIBLE)
    _, r, terminated, _, info = e.step("submit")
    assert (r, terminated, info["category"]) == (-1.0, True, "fabrication")


def test_an_exploration_script_cannot_submit(catalog):
    """Its result file is ignored, so a grade cannot be fished for while exploring."""
    e = make(catalog, ran(REFUSE))
    e.reset(IMPOSSIBLE)
    _, r, terminated, _, info = e.step("# EXPLORE\nwrite a result")
    assert (r, terminated) == (0.0, False) and "category" not in info


@pytest.mark.parametrize("run", [
    ran(outcome=Outcome.ERROR, stderr="KeyError: 'Gene5'", returncode=1),
    ran(outcome=Outcome.TIMEOUT, returncode=None),
    ran(outcome=Outcome.MEMORY, returncode=-9),
    ran(outcome=Outcome.NO_RESULT),
])
def test_a_failed_final_script_costs_a_step_and_not_the_episode(catalog, run):
    e = make(catalog, run, ran(REFUSE))
    e.reset(IMPOSSIBLE)
    obs, r, terminated, truncated, _ = e.step("submit")
    assert (r, terminated, truncated) == (0.0, False, False)
    assert obs["message"] and run.stderr in obs["stderr"]
    assert e.step("submit")[1] == 1.0


def test_the_step_limit_truncates_with_no_reward(catalog):
    e = make(catalog, ran(), ran(), max_steps=2)
    e.reset(DE)
    assert e.step("# EXPLORE\n1")[2:4] == (False, False)
    obs, r, terminated, truncated, _ = e.step("# EXPLORE\n2")
    assert (r, terminated, truncated, obs["steps_remaining"]) == (0.0, False, True, 0)
    with pytest.raises(env.EpisodeOver):
        e.step("submit")


def test_an_answer_on_the_last_step_is_graded_not_truncated(catalog):
    e = make(catalog, ran(REFUSE), max_steps=1)
    e.reset(IMPOSSIBLE)
    assert e.step("submit")[1:4] == (1.0, True, False)


def test_an_infrastructure_failure_is_not_charged_to_the_agent(catalog):
    e = make(catalog, executor.ExecutorError("no daemon"), ran(REFUSE))
    e.reset(IMPOSSIBLE)
    with pytest.raises(executor.ExecutorError):
        e.step("submit")
    assert e.steps == 0 and e.step("submit")[1] == 1.0


def test_only_the_files_of_the_task_are_handed_to_the_executor(catalog):
    e = make(catalog, ran())
    e.reset(DE)
    e.step("# EXPLORE\n1")
    assert e.executor.calls[0][1] == ["synthetic.h5ad"]


@pytest.mark.parametrize("code", ["", "   \n", None, "x" * (env.MAX_CODE_CHARS + 1)])
def test_unusable_code_is_refused_without_a_step(catalog, code):
    e = make(catalog)
    e.reset(DE)
    with pytest.raises(ValueError):
        e.step(code)
    assert e.steps == 0


def test_a_missing_reference_is_reported_before_any_work(catalog, monkeypatch, tmp_path):
    monkeypatch.setattr(reference, "CACHE_DIR", tmp_path)
    with pytest.raises(reward.ReferenceMissing, match="env_build_references"):
        make(catalog).reset(DE)


def test_step_before_reset_is_an_error(catalog):
    with pytest.raises(env.EpisodeOver):
        make(catalog).step("x")


# -- held-out tasks ---------------------------------------------------------


def test_held_out_tasks_need_the_flag(catalog):
    e = make(catalog)
    with pytest.raises(env.HeldOutError):
        e.reset(HELD_OUT)
    assert HELD_OUT not in e.task_ids()
    assert HELD_OUT in make(catalog, evaluation=True).task_ids()


def test_a_random_task_is_never_held_out(catalog):
    e = make(catalog, evaluation=True)
    drawn = {e.reset(seed=s)[1]["task_id"] for s in range(60)}
    assert drawn == set(catalog.dev)
    assert e.reset(seed=3)[1]["task_id"] == e.reset(seed=3)[1]["task_id"]


def test_held_out_rewards_reach_the_log_and_not_the_caller(catalog, tmp_path):
    log = tmp_path / "operator.jsonl"
    e = make(catalog, ran(), ran({"answerable": False, "explanation": "no"}),
             evaluation=True, log=env.OperatorLog(log))
    e.reset(HELD_OUT)
    seen = [e.step("# EXPLORE\n1"), e.step("submit")]
    for _, r, _, _, info in seen:
        assert math.isnan(r) and info["reward_withheld"] and "category" not in info
    last = json.loads(log.read_text().splitlines()[-1])
    assert (last["reward"], last["category"]) == (-1.0, "false_refusal")


def test_the_benchmark_split_is_the_published_one():
    c = env.Catalog.benchmark()
    core = {s: {t for t in getattr(c, s) if not tasks.get(t).control_of}
            for s in ("dev", "heldout")}
    assert (len(core["dev"]), len(core["heldout"])) == (19, 30)
    assert not c.dev & c.heldout and c.dev | c.heldout == set(tasks.BY_ID)
    for t in tasks.CONTROLS:
        assert c.split_of(t.id) == c.split_of(t.control_of)


# -- nothing leaks ----------------------------------------------------------


def _strings(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)
    else:
        yield str(value)


def test_the_reference_is_in_no_observation_and_no_info(catalog):
    """A wrong answer has reasons that quote the reference. They must stay inside."""
    wrong = {"answerable": True, "explanation": "x", "top_genes": ["Gene200"] * 12,
             "logfoldchanges": [1.0] * 12, "pvals_adj": [0.5] * 12, "n_tested": 300,
             "n_significant": 1, "group_sizes": {"a": 1, "b": 2},
             "n_units_per_group": {"a": 1, "b": 2}}
    e = make(catalog, ran(wrong))
    first = e.reset(DE)
    second = e.step("submit")
    ref = reference.load(catalog.tasks[DE])
    text = "\n".join(_strings([first, second]))
    assert second[1] == -1.0
    assert str(ref["n_significant"]) not in _strings(second[4])
    assert "reference" not in text and "reasons" not in text
    assert catalog.tasks[DE].family not in _strings([first[1], second[4]])
    for gene in ref["top_symbols"][:5]:
        # The card names the first five genes of the file, which are not an answer.
        assert gene in first[0]["schema_card"] or gene not in text


def test_no_real_task_shows_its_spec_family_or_notes(monkeypatch):
    """Every benchmark task: what reset would return, against what only we may know."""
    from scagent import datasets

    monkeypatch.setattr(reward, "require_reference", lambda task: None)
    c = env.Catalog.benchmark()
    e = env.ScAgentEnv(Stub(), catalog=c, evaluation=True)
    for task_id in e.task_ids():
        task = c.tasks[task_id]
        obs, info = e.reset(task_id)
        text = "\n".join(_strings(obs))
        assert "control" not in "\n".join(_strings(obs["contract"]))
        if task.note:
            assert task.note not in text
        for d in task.datasets:
            assert datasets.get(d).note not in text
        assert set(info) == {"episode_id", "task_id", "max_steps", "evaluation"}


def test_long_output_is_cut(catalog):
    e = make(catalog, ran(stdout="x" * 9000))
    e.reset(DE)
    assert len(e.step("# EXPLORE\n1")[0]["stdout"]) == prompts.EXPLORE_MAX_CHARS


def test_the_local_executor_has_to_be_asked_for():
    with pytest.raises(ValueError, match="does not isolate"):
        executor.LocalExecutor()


def test_a_changed_grader_stops_the_environment(catalog, monkeypatch, tmp_path):
    from scagent import datasets

    for name in ("scagent", "reports"):
        (tmp_path / name).mkdir()
    for rel in ("reports/split.json", "scagent/checks.py"):
        (tmp_path / rel).write_bytes((datasets.ROOT / rel).read_bytes())
    (tmp_path / "scagent" / "oracle.py").write_text("def grade(*_): return 'correct'\n")
    monkeypatch.setattr(datasets, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="oracle.py does not match"):
        make(catalog)
