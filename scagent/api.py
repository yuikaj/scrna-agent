"""A small HTTP API over the environment.

It is meant for a training or evaluation harness on the same machine or a private
network, not for the open internet, and not for the agent itself: the agent sends
code through the harness and never needs a connection to this server.

State is in memory. Run one process (uvicorn's default); episodes are lost when it
stops.

Held-out tasks need two switches: the operator starts the server with
``SCAGENT_ALLOW_HELDOUT=1`` and the caller sets ``evaluation`` on the episode. Their
reward and category are always null in responses and are written to the operator's log.
"""

from __future__ import annotations

import math
import os
import secrets
import threading
import time
from dataclasses import dataclass, field

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import datasets
from .env import (DEFAULT_MAX_STEPS, MAX_CODE_CHARS, Catalog, HeldOutError, OperatorLog,
                  ScAgentEnv)
from .executor import DockerExecutor, ExecutorError
from .reward import ReferenceMissing


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


@dataclass
class Settings:
    executor: object
    catalog: Catalog
    log: OperatorLog = field(default_factory=lambda: OperatorLog(None))
    allow_heldout: bool = False
    #: Containers at once. Each may use 6 GB, so this is what protects the machine.
    max_concurrent_steps: int = 2
    #: How long a step waits for a slot before the caller is told to come back.
    queue_timeout_s: float = 60
    #: Steps allowed to wait. Waiting ties up a server thread, and with every thread
    #: waiting even /health would stop answering.
    max_queued_steps: int = 16
    max_episodes: int = 200
    idle_ttl_s: float = 3600
    max_steps: int = DEFAULT_MAX_STEPS
    token: str | None = None


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NewEpisode(_Strict):
    task_id: str = Field(max_length=200)
    evaluation: bool = False
    hints: bool = False


class NewStep(_Strict):
    code: str = Field(min_length=1, max_length=MAX_CODE_CHARS)


class Episode:
    """One environment, its lock, and what a status request may see."""

    def __init__(self, env: ScAgentEnv, observation: dict, info: dict):
        self.env, self.lock = env, threading.Lock()
        self.task_id = info["task_id"]
        self.evaluation = info["evaluation"]
        self.observation = observation
        self.terminated = self.truncated = False
        self.reward: float | None = None
        self.category: str | None = None
        self.used = time.monotonic()

    def status(self) -> dict:
        return {
            "episode_id": self.env.episode_id,
            "task_id": self.task_id,
            "evaluation": self.evaluation,
            "state": ("running" if self.lock.locked() else
                      "done" if self.terminated or self.truncated else "waiting"),
            "steps": self.env.steps,
            "steps_remaining": self.env.max_steps - self.env.steps,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "reward": self.reward,
            "category": self.category,
        }


class Episodes:
    """The table of episodes. Its lock is held only to look things up."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._table: dict[str, Episode] = {}
        self._lock = threading.Lock()

    def add(self, make) -> Episode:
        with self._lock:
            now = time.monotonic()
            for key, e in list(self._table.items()):
                if now - e.used > self.settings.idle_ttl_s and not e.lock.locked():
                    del self._table[key]
            if len(self._table) >= self.settings.max_episodes:
                raise ApiError(429, "too_many_episodes",
                               f"{self.settings.max_episodes} episodes are open")
            episode = make()
            self._table[episode.env.episode_id] = episode
            return episode

    def get(self, episode_id: str) -> Episode:
        with self._lock:
            episode = self._table.get(episode_id)
        if episode is None:
            raise ApiError(404, "unknown_episode",
                           "no such episode; it may have expired or the server restarted")
        return episode


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="scrna-agent environment", docs_url="/docs", redoc_url=None)
    episodes = Episodes(settings)
    slots = threading.BoundedSemaphore(settings.max_concurrent_steps)
    admitted = threading.BoundedSemaphore(
        settings.max_concurrent_steps + settings.max_queued_steps)

    def authorised(authorization: str = Header(default="")) -> None:
        if settings.token and not secrets.compare_digest(
                authorization.encode(), f"Bearer {settings.token}".encode()):
            raise ApiError(401, "unauthorised", "missing or wrong bearer token")

    @app.exception_handler(ApiError)
    def on_api_error(_: Request, e: ApiError):
        return _error(e.status, e.code, e.message)

    @app.exception_handler(StarletteHTTPException)
    def on_http_error(_: Request, e: StarletteHTTPException):
        return _error(e.status_code, "http_error", str(e.detail))

    @app.exception_handler(RequestValidationError)
    def on_invalid(_: Request, e: RequestValidationError):
        # Without the offending input, which can be a very long script.
        text = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        return _error(422, "invalid_request", text)

    @app.exception_handler(Exception)
    def on_crash(_: Request, e: Exception):
        # The message could quote a reference value, so it goes to the log only.
        settings.log.write(event="server_error", error=repr(e))
        return _error(500, "internal_error", "the server failed; see the operator's log")

    @app.get("/health")
    def health():
        try:
            settings.executor.check()
        except ExecutorError as e:
            raise ApiError(503, "executor_unavailable", str(e)) from e
        return {"status": "ok"}

    @app.get("/tasks", dependencies=[Depends(authorised)])
    def list_tasks():
        # No trap family: it says what the mistake would be.
        cat = settings.catalog
        ids = cat.dev | (cat.heldout if settings.allow_heldout else frozenset())
        return {"tasks": [
            {"task_id": t, "split": cat.split_of(t), "kind": cat.tasks[t].kind,
             "evaluation_only": t in cat.heldout, "question": cat.tasks[t].question}
            for t in sorted(ids)]}

    @app.post("/episodes", status_code=201, dependencies=[Depends(authorised)])
    def start(body: NewEpisode):
        if body.evaluation and not settings.allow_heldout:
            raise ApiError(403, "evaluation_disabled",
                           "this server was started without held-out evaluation")

        def make() -> Episode:
            env = ScAgentEnv(settings.executor, evaluation=body.evaluation,
                             max_steps=settings.max_steps, hints=body.hints,
                             catalog=settings.catalog, log=settings.log)
            try:
                observation, info = env.reset(body.task_id)
            except KeyError as e:
                raise ApiError(404, "unknown_task", f"no task {body.task_id!r}") from e
            except ReferenceMissing as e:
                raise ApiError(503, "reference_missing", str(e)) from e
            except HeldOutError as e:
                raise ApiError(403, "held_out_task", str(e)) from e
            return Episode(env, observation, info)

        episode = episodes.add(make)
        return {**episode.status(), "observation": episode.observation}

    @app.post("/episodes/{episode_id}/steps", dependencies=[Depends(authorised)])
    def step(episode_id: str, body: NewStep):
        episode = episodes.get(episode_id)
        if not body.code.strip():
            raise ApiError(422, "invalid_request", "body.code: must not be blank")
        if not episode.lock.acquire(blocking=False):
            raise ApiError(409, "step_in_progress", "this episode is already running a step")
        try:
            if episode.env.done:
                raise ApiError(409, "episode_over", "this episode has ended")
            if not admitted.acquire(blocking=False):
                raise ApiError(503, "busy", "too many steps are waiting; try again")
            if not slots.acquire(timeout=settings.queue_timeout_s):
                admitted.release()
                raise ApiError(503, "busy", "all execution slots are in use; try again")
            try:
                observation, value, terminated, truncated, info = episode.env.step(body.code)
            except ExecutorError as e:
                settings.log.write(event="executor_error", episode_id=episode_id, error=str(e))
                raise ApiError(503, "executor_unavailable",
                               "the code could not be run; the step was not counted") from e
            finally:
                slots.release()
                admitted.release()
            value = None if math.isnan(value) else value
            episode.observation = observation
            episode.terminated, episode.truncated = terminated, truncated
            if terminated or truncated:
                episode.reward, episode.category = value, info.get("category")
        finally:
            episode.used = time.monotonic()
            episode.lock.release()
        return {**episode.status(), "observation": observation, "reward": value, "info": info}

    @app.get("/episodes/{episode_id}", dependencies=[Depends(authorised)])
    def status(episode_id: str):
        episode = episodes.get(episode_id)
        return {**episode.status(), "observation": episode.observation}

    return app


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def from_environment() -> FastAPI:
    """The app as the image runs it. ``SCAGENT_SYNTHETIC`` serves the made-up tasks."""
    synthetic_root = os.environ.get("SCAGENT_SYNTHETIC")
    if synthetic_root:
        from . import synthetic
        catalog = synthetic.install(synthetic_root)
    else:
        catalog = Catalog.benchmark()
    log = os.environ.get("SCAGENT_LOG") or datasets.ROOT / ".runs" / "env" / "operator.jsonl"
    return create_app(Settings(
        executor=DockerExecutor(), catalog=catalog, log=OperatorLog(log),
        allow_heldout=os.environ.get("SCAGENT_ALLOW_HELDOUT") == "1",
        max_concurrent_steps=int(os.environ.get("SCAGENT_MAX_CONCURRENT_STEPS", "2")),
        token=os.environ.get("SCAGENT_API_TOKEN") or None))
