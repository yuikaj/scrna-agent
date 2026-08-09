"""The loop: generate, execute, check, and feed the failure back.

The claim this project is built to test is that the checking step is what makes
the difference, so the loop is arranged to keep that claim measurable rather than
to maximise the success rate.

Every attempt is recorded, not just the one that worked. A run that succeeds on
the third try is a different result from one that succeeds immediately, and
collapsing them would hide exactly the effect being measured.

The model is never shown the ground truth. Failures are described in terms of what
was observed in its own output, a fold change of 151 or a group size of 12, never
in terms of the expected answer. Handing back the expectation would turn the loop
into a search for the key rather than a correction of the analysis, and the
success rate would then say nothing about whether the checks work.

A run stops when the checks pass, when the attempt budget is spent, or when the
model stops producing runnable code at all. It does not stop on the first
execution error: a traceback is the most useful feedback there is.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import checks, llm, prompts, sandbox


@dataclass
class Attempt:
    """One pass through generate, execute and check."""

    index: int
    prompt_kind: str  # "generate" or "retry"
    code: str
    cost_usd: float
    cached: bool
    outcome: str  # sandbox outcome, or "llm_error"
    duration_s: float
    peak_rss_mb: float
    check_statuses: dict[str, str] = field(default_factory=dict)
    failure: str = ""
    result: dict | None = None

    @property
    def passed(self) -> bool:
        return self.outcome == sandbox.Outcome.OK and not self.failure


@dataclass
class AgentRun:
    """Everything that happened while answering one task."""

    task_id: str
    dataset: str
    hints: bool
    feedback_style: str
    replicate: int
    attempts: list[Attempt]
    solved: bool

    @property
    def cost_usd(self) -> float:
        return sum(a.cost_usd for a in self.attempts)

    @property
    def n_attempts(self) -> int:
        return len(self.attempts)

    @property
    def attempts_to_solve(self) -> int | None:
        """1-based index of the successful attempt, or None if it never passed."""
        for a in self.attempts:
            if a.passed:
                return a.index + 1
        return None

    @property
    def final_result(self) -> dict | None:
        for a in reversed(self.attempts):
            if a.passed:
                return a.result
        return None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "dataset": self.dataset,
            "hints": self.hints,
            "feedback_style": self.feedback_style,
            "replicate": self.replicate,
            "solved": self.solved,
            "attempts_to_solve": self.attempts_to_solve,
            "cost_usd": round(self.cost_usd, 6),
            "attempts": [asdict(a) for a in self.attempts],
        }


def solve(
    task,
    client: llm.Client | None = None,
    *,
    max_attempts: int = 3,
    hints: bool = False,
    feedback_style: str = checks.DIAGNOSIS,
    replicate: int = 0,
    workdir_root: Path | None = None,
    verbose: bool = False,
) -> AgentRun:
    """Answer one task, retrying with feedback until the checks pass."""
    client = client or llm.Client()
    context = {**task.context(), "feedback_style": feedback_style}
    attempts: list[Attempt] = []
    code = ""
    failure = ""

    for i in range(max_attempts):
        kind = "generate" if i == 0 else "retry"
        prompt = (
            prompts.generate_prompt(task, hints=hints)
            if i == 0
            else prompts.retry_prompt(task, code, failure, hints=hints)
        )
        completion = client.complete(prompt, attempt=i, replicate=replicate)
        if not completion.ok:
            attempts.append(
                Attempt(
                    index=i, prompt_kind=kind, code="", cost_usd=completion.cost_usd,
                    cached=completion.cached, outcome="llm_error", duration_s=0.0,
                    peak_rss_mb=0.0,
                    failure=completion.error or "model returned an empty response",
                )
            )
            # No code means nothing to give feedback about; retrying the same
            # prompt would only repeat the failure.
            break

        code = llm.extract_code(completion.text)
        workdir = (
            workdir_root / f"{task.id}-r{replicate}-attempt{i}" if workdir_root else None
        )
        run = sandbox.run(code, workdir=workdir)

        if run.ok:
            report = checks.run_checks(run.result, context)
            failure = report.feedback()
            statuses = {c.name: c.status for c in report.results}
        else:
            report = None
            failure = _execution_failure(run)
            statuses = {}

        attempts.append(
            Attempt(
                index=i, prompt_kind=kind, code=code, cost_usd=completion.cost_usd,
                cached=completion.cached, outcome=run.outcome,
                duration_s=round(run.duration_s, 1),
                peak_rss_mb=round(run.peak_rss_mb),
                check_statuses=statuses, failure=failure, result=run.result,
            )
        )
        if verbose:
            state = "PASS" if attempts[-1].passed else "fail"
            print(f"    attempt {i + 1}: {run.outcome:10s} {state}"
                  + (f"  {failure.splitlines()[0][:80]}" if failure else ""))
        if attempts[-1].passed:
            break

    return AgentRun(
        task_id=task.id,
        dataset=task.dataset,
        hints=hints,
        feedback_style=feedback_style,
        replicate=replicate,
        attempts=attempts,
        solved=any(a.passed for a in attempts),
    )


def _execution_failure(run: sandbox.ExecResult) -> str:
    """Describe a failed execution to the model.

    The traceback is included verbatim and last, because that is where the useful
    line is and because paraphrasing it would drop the one detail, a variable name
    or a shape, that identifies the bug.
    """
    parts = [run.failure_message()]
    tail = (run.stderr or "").strip()
    if tail:
        parts.append("The error was:\n" + tail[-2000:])
    return "\n\n".join(parts)


def save_runs(runs: list[AgentRun], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([r.to_dict() for r in runs], indent=2) + "\n")
