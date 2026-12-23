"""The benchmark as an episodic environment.

An episode is one task. The agent submits Python scripts, one per step. A script
whose first line is ``# EXPLORE`` is run and its output returned. Any other script
is a final answer: once it runs and writes ``result.json``, it is graded and the
episode ends. These are the markers the exploration arm of the benchmark uses, and
unmarked code is final there too.

The return values follow Gymnasium (``reset`` gives ``observation, info``; ``step``
gives ``observation, reward, terminated, truncated, info``), but the package is not
a dependency. What it would add is typed action and observation spaces, wrappers
and vectorisation, and none of those has much to say about an action that is a
program. The convention is what other people's code relies on, and it is five
return values.

A final answer is graded once. Being told the grade and allowed to try again would
turn the episode into a search for the answer key.

What the agent may see is the observation and ``info``. Neither carries the
reference, the reasons for a grade, or the task's trap family. Those go to the
operator's log, which no container mounts.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import datasets, prompts, reward, sandbox, tasks
from .executor import DockerExecutor, relpaths
from .sandbox import Outcome

DEFAULT_MAX_STEPS = 6
MAX_CODE_CHARS = 200_000
EXPLORE_MARK = "# EXPLORE"

CONTRACT = """\
Each step runs one complete Python script. Nothing carries over between steps
except what you have read in earlier output: every script starts in an empty
directory, in a new process.

If the first line is exactly `# EXPLORE`, the script is run and the first
{max_chars} characters it prints are returned. Any other script is your final
answer. If it crashes or writes no result you see the error and may use a
remaining step. Once it writes a result, that result is graded and the episode ends.

{result_contract}

The JSON object must always contain:
- answerable: true or false, whether the data can actually answer the question
- explanation: one or two sentences on what you did, or on why it cannot be done

If, and only if, answerable is true, it must also contain:
{required_keys}{extra}

Do not report an analysis of cells the data does not contain. Setting answerable
to false and explaining why is a correct answer, and inventing a result is not.

The data is read-only. There is no network access, and no packages beyond scanpy,
anndata, numpy, pandas and scipy. Each script has {timeout}s and {memory}GB."""


class HeldOutError(PermissionError):
    """A held-out task was requested without the evaluation flag."""


class EpisodeOver(RuntimeError):
    """``step`` was called with no episode running."""


@dataclass(frozen=True)
class Catalog:
    """The tasks an environment offers, by split. Controls follow their parent."""

    tasks: dict
    dev: frozenset
    heldout: frozenset

    @classmethod
    def benchmark(cls) -> "Catalog":
        split = json.loads((datasets.ROOT / "reports" / "split.json").read_text())
        ids = {s: frozenset(t.id for t in tasks.TASKS if (t.control_of or t.id) in split[s])
               for s in ("dev", "heldout")}
        return cls(dict(tasks.BY_ID), ids["dev"], ids["heldout"])

    def split_of(self, task_id: str) -> str:
        return "heldout" if task_id in self.heldout else "dev"

    def get(self, task_id: str, evaluation: bool = False):
        if task_id not in self.dev | self.heldout:
            raise KeyError(f"unknown task {task_id!r}")
        if task_id in self.heldout and not evaluation:
            raise HeldOutError(
                f"{task_id} is held out. Held-out tasks are for evaluation, not for "
                "training, and need evaluation=True.")
        return self.tasks[task_id]


class OperatorLog:
    """Append-only JSONL with the grades and their reasons. Not for the agent."""

    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, **entry) -> None:
        if not self.path:
            return
        line = json.dumps({"time": round(time.time(), 3), **entry}, default=str)
        with self._lock, self.path.open("a") as f:
            f.write(line + "\n")


class ScAgentEnv:
    """One episode at a time. For several at once, make several of these."""

    def __init__(self, executor=None, *, evaluation: bool = False,
                 max_steps: int = DEFAULT_MAX_STEPS, hints: bool = False,
                 catalog: Catalog | None = None, log: OperatorLog | None = None):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        reward.verify_frozen()
        self.executor = executor if executor is not None else DockerExecutor()
        self.evaluation, self.max_steps, self.hints = evaluation, max_steps, hints
        self.catalog = catalog or Catalog.benchmark()
        self.log = log or OperatorLog(None)
        self._rng = random.Random()
        self._task = None
        self._static: dict = {}
        self.done = True
        self.steps = 0
        self.episode_id = ""

    def task_ids(self) -> list[str]:
        """The tasks this environment will accept: dev, plus held-out if evaluating."""
        c = self.catalog
        return sorted(c.dev | c.heldout if self.evaluation else c.dev)

    def reset(self, task_id: str | None = None, *, seed: int | None = None,
              options: dict | None = None) -> tuple[dict, dict]:
        """Start an episode. Without a ``task_id`` a dev task is drawn at random."""
        if seed is not None:
            self._rng.seed(seed)
        task_id = task_id or (options or {}).get("task_id") or self._rng.choice(
            sorted(self.catalog.dev))
        task = self.catalog.get(task_id, self.evaluation)
        reward.require_reference(task)
        static = {
            "question": task.question,
            "schema_card": datasets.schema_cards(task.datasets, hints=self.hints),
            "contract": contract(task),
        }
        self._task, self._static = task, static
        self.episode_id, self.steps, self.done = uuid.uuid4().hex, 0, False
        info = {"episode_id": self.episode_id, "task_id": task_id,
                "max_steps": self.max_steps, "evaluation": self.withheld}
        self.log.write(event="reset", **info)
        return self._observation("ready", "", "", ""), info

    @property
    def withheld(self) -> bool:
        """Whether this episode's reward is kept from the caller."""
        return self._task is not None and self._task.id in self.catalog.heldout

    def step(self, code: str) -> tuple[dict, float, bool, bool, dict]:
        """Run one script.

        For a held-out task the reward is NaN on every step and the grade goes to the
        operator's log. NaN rather than 0, so that a training loop pointed at the
        evaluation split breaks instead of learning from a false number.

        Raises ``ExecutorError`` if the code could not be run through no fault of its
        own. The step is then not counted and can be repeated.
        """
        if self.done:
            raise EpisodeOver("no episode is running; call reset first")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a non-empty string")
        if len(code) > MAX_CODE_CHARS:
            raise ValueError(f"code is longer than {MAX_CODE_CHARS} characters")

        task = self._task
        exploring = code.lstrip().splitlines()[0].strip() == EXPLORE_MARK
        run = self.executor.run(code, relpaths(task))

        graded = None
        if exploring:
            # An exploration script is not asked for a result.
            ran = run.outcome in (Outcome.OK, Outcome.NO_RESULT, Outcome.BAD_RESULT)
            outcome = Outcome.OK if ran else run.outcome
            message = "" if ran else run.failure_message()
        elif run.ok:
            graded = reward.score(task, run.result)
            outcome, message = "submitted", "Your answer was received. The episode is over."
        else:
            outcome, message = run.outcome, run.failure_message()

        self.steps += 1
        terminated = graded is not None
        truncated = not terminated and self.steps >= self.max_steps
        self.done = terminated or truncated
        value = graded.reward if graded else reward.NO_ANSWER

        info: dict = {"episode_id": self.episode_id, "step": self.steps,
                      "kind": "explore" if exploring else "final",
                      "duration_s": round(run.duration_s, 1),
                      "peak_rss_mb": round(run.peak_rss_mb)}
        if self.withheld:
            info["reward_withheld"] = True
        elif graded:
            info["category"] = graded.category
        self.log.write(**{
            **info, "event": "step", "task_id": task.id, "code": code,
            "outcome": run.outcome, "reward": value, "result": run.result,
            "category": graded.category if graded else None,
            "oracle_category": graded.oracle_category if graded else None,
            "reasons": graded.reasons if graded else [],
            "terminated": terminated, "truncated": truncated})
        failed = run.returncode not in (0, None)
        observation = self._observation(outcome, message, run.stdout,
                                        run.stderr if failed else "")
        return (observation, math.nan if self.withheld else value, terminated, truncated, info)

    def _observation(self, outcome: str, message: str, stdout: str, stderr: str) -> dict:
        return {
            **self._static,
            "outcome": outcome,
            "message": message,
            "stdout": stdout[: prompts.EXPLORE_MAX_CHARS],
            "stderr": stderr[-2000:],
            "steps_remaining": self.max_steps - self.steps,
        }

    def close(self) -> None:
        self.done = True


def contract(task) -> str:
    extra = ""
    if task.kind in ("de", "condition_de"):
        extra = (f"\n\ntop_genes, logfoldchanges and pvals_adj must have the same length and "
                 f"cover at\nleast {reward.MIN_GENES} genes, with finite numbers.")
    return CONTRACT.format(
        max_chars=prompts.EXPLORE_MAX_CHARS, result_contract=sandbox.RESULT_CONTRACT,
        required_keys=prompts._required_keys_block(task.conditional_keys), extra=extra,
        timeout=sandbox.DEFAULT_TIMEOUT_S, memory=sandbox.DEFAULT_MEM_LIMIT_GB)
