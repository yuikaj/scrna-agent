"""The HTTP API: what it returns, what it refuses, and episodes that overlap."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from scagent import env, executor  # noqa: E402
from scagent.api import Settings, create_app  # noqa: E402
from scagent.sandbox import ExecResult, Outcome  # noqa: E402

DE = "synthetic-alpha-vs-beta"
IMPOSSIBLE = "synthetic-tissue-of-origin"
HELD_OUT = "synthetic-gene5-fraction"
REFUSE = json.dumps({"answerable": False, "explanation": "nothing records it"})
EXPLORE = "# EXPLORE\n"


class Echo:
    """Runs nothing. The code is the result, or the output if it explores."""

    def __init__(self):
        self.active = self.peak = 0
        self.gate, self.lock, self.broken = None, threading.Lock(), False

    def check(self):
        if self.broken:
            raise executor.ExecutorError("no daemon")

    def run(self, code, files):
        self.check()
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.gate:
                self.gate.wait(10)
            if code == "crash the server":
                raise RuntimeError("the reference value is 0.8415")
            if code.startswith(EXPLORE):
                return ExecResult(Outcome.NO_RESULT, 0, code[len(EXPLORE):], "", 0.1, 1.0,
                                  Path("/work"))
            return ExecResult(Outcome.OK, 0, "", "", 0.1, 1.0, Path("/work"), json.loads(code))
        finally:
            with self.lock:
                self.active -= 1


@pytest.fixture
def serve(catalog, tmp_path):
    def build(**kw):
        ex = kw.pop("executor", None) or Echo()
        log = tmp_path / "operator.jsonl"
        app = create_app(Settings(executor=ex, catalog=catalog, log=env.OperatorLog(log), **kw))
        client = TestClient(app, raise_server_exceptions=False)
        client.executor, client.log = ex, log
        return client
    return build


def start(client, task_id=IMPOSSIBLE, **kw):
    r = client.post("/episodes", json={"task_id": task_id, **kw})
    assert r.status_code == 201, r.text
    return r.json()["episode_id"]


def step(client, episode, code):
    return client.post(f"/episodes/{episode}/steps", json={"code": code})


def error(response):
    return response.status_code, response.json()["error"]["code"]


def test_an_episode_over_http(serve):
    c = serve()
    r = c.post("/episodes", json={"task_id": IMPOSSIBLE}).json()
    assert r["state"] == "waiting" and "left or the right" in r["observation"]["question"]
    e = r["episode_id"]
    r = step(c, e, EXPLORE + "8 mice").json()
    assert (r["reward"], r["terminated"], r["observation"]["stdout"]) == (0.0, False, "8 mice")
    r = step(c, e, REFUSE).json()
    assert (r["reward"], r["terminated"], r["category"]) == (1.0, True, "correct_refusal")
    s = c.get(f"/episodes/{e}").json()
    assert (s["state"], s["steps"], s["reward"]) == ("done", 2, 1.0)


def test_tasks_are_dev_only_by_default(serve):
    listed = {t["task_id"]: t for t in serve().get("/tasks").json()["tasks"]}
    assert HELD_OUT not in listed and DE in listed
    assert "family" not in listed[DE]
    listed = {t["task_id"]: t for t in serve(allow_heldout=True).get("/tasks").json()["tasks"]}
    assert listed[HELD_OUT]["evaluation_only"] is True


def test_held_out_needs_both_switches_and_returns_no_reward(serve):
    c = serve()
    assert error(c.post("/episodes", json={"task_id": HELD_OUT})) == (403, "held_out_task")
    assert error(c.post("/episodes", json={"task_id": HELD_OUT, "evaluation": True})) == \
        (403, "evaluation_disabled")
    c = serve(allow_heldout=True)
    assert error(c.post("/episodes", json={"task_id": HELD_OUT})) == (403, "held_out_task")
    e = start(c, HELD_OUT, evaluation=True)
    replies = [step(c, e, EXPLORE + "x"), step(c, e, REFUSE), c.get(f"/episodes/{e}")]
    for r in replies:
        assert r.json()["reward"] is None and r.json()["category"] is None
        assert "false_refusal" not in r.text
    assert replies[1].json()["terminated"] is True
    assert '"category": "false_refusal"' in c.log.read_text()


@pytest.mark.parametrize("body,status,code", [
    ({"task_id": "nope"}, 404, "unknown_task"),
    ({}, 422, "invalid_request"),
    ({"task_id": IMPOSSIBLE, "max_steps": 99}, 422, "invalid_request"),
])
def test_bad_episode_requests(serve, body, status, code):
    assert error(serve().post("/episodes", json=body)) == (status, code)


@pytest.mark.parametrize("body", [{}, {"code": ""}, {"code": "  "}, {"code": 1},
                                  {"code": "x" * (env.MAX_CODE_CHARS + 1)}])
def test_bad_steps_are_refused_and_not_counted(serve, body):
    c = serve()
    e = start(c)
    r = c.post(f"/episodes/{e}/steps", json=body)
    assert error(r) == (422, "invalid_request") and len(r.text) < 1000
    assert c.get(f"/episodes/{e}").json()["steps"] == 0


def test_unknown_and_finished_episodes(serve):
    c = serve()
    assert error(c.get("/episodes/none")) == (404, "unknown_episode")
    assert error(step(c, "none", "x")) == (404, "unknown_episode")
    assert error(c.get("/nowhere")) == (404, "http_error")
    e = start(c)
    step(c, e, REFUSE)
    assert error(step(c, e, REFUSE)) == (409, "episode_over")


def test_health_and_steps_when_docker_is_down(serve):
    c = serve()
    assert c.get("/health").json() == {"status": "ok"}
    e = start(c)
    c.executor.broken = True
    assert error(c.get("/health")) == (503, "executor_unavailable")
    assert error(step(c, e, REFUSE)) == (503, "executor_unavailable")
    c.executor.broken = False
    assert step(c, e, REFUSE).json()["reward"] == 1.0


def test_a_missing_reference_is_a_clear_error(serve, monkeypatch, tmp_path):
    c = serve()
    monkeypatch.setattr("scagent.reference.CACHE_DIR", tmp_path)
    assert error(c.post("/episodes", json={"task_id": DE})) == (503, "reference_missing")


def test_a_server_error_does_not_quote_itself(serve):
    c = serve()
    e = start(c)
    r = step(c, e, "crash the server")
    assert error(r) == (500, "internal_error") and "0.8415" not in r.text
    assert "0.8415" in c.log.read_text()
    assert step(c, e, REFUSE).json()["reward"] == 1.0  # and the episode is not stuck


def test_a_token_guards_everything_but_health(serve):
    c = serve(token="t0ken")
    assert c.get("/health").status_code == 200
    assert error(c.get("/tasks")) == (401, "unauthorised")
    assert error(c.post("/episodes", json={"task_id": DE})) == (401, "unauthorised")
    assert c.get("/tasks", headers={"Authorization": "Bearer t0ken"}).status_code == 200


# -- overlap ----------------------------------------------------------------


def test_episodes_do_not_see_each_other(serve):
    c = serve(max_concurrent_steps=8)
    ids = [start(c) for _ in range(12)]

    def play(i):
        first = step(c, ids[i], EXPLORE + f"I am {i}").json()
        return first["observation"]["stdout"], step(c, ids[i], REFUSE).json()

    with ThreadPoolExecutor(12) as pool:
        for i, (out, last) in enumerate(pool.map(play, range(12))):
            assert out == f"I am {i}"
            assert (last["episode_id"], last["steps"], last["reward"]) == (ids[i], 2, 1.0)
    assert len(set(ids)) == 12


def test_one_step_at_a_time_per_episode(serve):
    c = serve()
    c.executor.gate = threading.Event()
    e = start(c)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(step, c, e, REFUSE)
        _until(lambda: c.executor.active == 1)
        assert error(step(c, e, REFUSE)) == (409, "step_in_progress")
        assert c.get(f"/episodes/{e}").json()["state"] == "running"
        c.executor.gate.set()
        assert first.result().json()["reward"] == 1.0
    assert c.get(f"/episodes/{e}").json()["steps"] == 1


def test_containers_at_once_are_limited_and_the_queue_is_bounded(serve):
    c = serve(max_concurrent_steps=2, max_queued_steps=2)
    c.executor.gate = threading.Event()
    ids = [start(c) for _ in range(5)]
    with ThreadPoolExecutor(4) as pool:
        waiting = [pool.submit(step, c, e, REFUSE) for e in ids[:4]]
        _until(lambda: c.executor.active == 2 and sum(
            c.get(f"/episodes/{e}").json()["state"] == "running" for e in ids[:4]) == 4)
        time.sleep(0.1)
        assert error(step(c, ids[4], REFUSE)) == (503, "busy")
        c.executor.gate.set()
        assert [f.result().json()["reward"] for f in waiting] == [1.0] * 4
    assert c.executor.peak == 2
    assert step(c, ids[4], REFUSE).json()["reward"] == 1.0


def test_open_episodes_are_limited_and_idle_ones_expire(serve):
    c = serve(max_episodes=2, idle_ttl_s=0.2)
    old = start(c)
    start(c)
    assert error(c.post("/episodes", json={"task_id": DE})) == (429, "too_many_episodes")
    time.sleep(0.3)
    start(c)
    assert error(c.get(f"/episodes/{old}")) == (404, "unknown_episode")


def _until(condition, timeout=5):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out waiting"
        time.sleep(0.01)
