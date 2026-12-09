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

from . import checks, feedback_wording, llm, oracle, prompts, sandbox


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
    #: The oracle's category for this attempt ("crash" when it did not run).
    #: Recorded for analysis only; nothing here is ever shown to the model.
    grade: str = ""
    grade_reasons: list[str] = field(default_factory=list)
    usage: dict | None = None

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
    model: str = ""
    #: Exploration rounds in the exploration arm: code, what it printed, cost.
    exploration: list[dict] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return sum(a.cost_usd for a in self.attempts) + sum(
            e.get("cost_usd", 0.0) for e in self.exploration)

    @property
    def n_calls(self) -> int:
        return len(self.attempts) + len(self.exploration)

    @property
    def first_grade(self) -> str:
        return self.attempts[0].grade if self.attempts else ""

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
            "model": self.model,
            "hints": self.hints,
            "feedback_style": self.feedback_style,
            "replicate": self.replicate,
            "solved": self.solved,
            "attempts_to_solve": self.attempts_to_solve,
            "cost_usd": round(self.cost_usd, 6),
            "attempts": [asdict(a) for a in self.attempts],
            "exploration": self.exploration,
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
    explore_rounds: int = 0,
    checks_in_loop: list | None = None,
) -> AgentRun:
    """Answer one task, retrying with feedback until the checks pass.

    ``explore_rounds`` > 0 is the exploration arm: the model may run that many
    exploration scripts before committing to its first attempt.
    ``checks_in_loop`` chooses which checks can send an attempt back (default:
    ``checks.DEFAULT_CHECKS``). Every check in ``checks.ALL_CHECKS`` is still
    computed and recorded, so the check matrix sees all of them either way.
    """
    client = client or llm.Client()
    context = {**task.context(),
               "feedback_style": feedback_wording.check_style(feedback_style)}
    in_loop = {c.__name__.removeprefix("check_") for c in (checks_in_loop or checks.DEFAULT_CHECKS)}
    attempts: list[Attempt] = []
    code = ""
    failure = ""
    exploration: list[dict] = []
    first: llm.Completion | None = None
    if explore_rounds:
        first = _explore(task, client, explore_rounds, hints, replicate, workdir_root,
                         exploration, verbose)

    for i in range(max_attempts):
        kind = "generate" if i == 0 else "retry"
        if i == 0 and first is not None:
            completion = first
            kind = "explore_final"
        else:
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
            report = checks.run_checks(run.result, {**context, "code": code},
                                       checks=checks.ALL_CHECKS)
            statuses = {c.name: c.status for c in report.results}
            loop_report = checks.CheckReport(
                [c for c in report.results if c.name in in_loop])
            failure = feedback_wording.render(loop_report, feedback_style)
            g = oracle.grade(task, run.result)
            grade, grade_reasons = g.category, g.reasons
        else:
            report = None
            failure = _execution_failure(run)
            statuses = {}
            grade, grade_reasons = "crash", []

        attempts.append(
            Attempt(
                index=i, prompt_kind=kind, code=code, cost_usd=completion.cost_usd,
                cached=completion.cached, outcome=run.outcome,
                duration_s=round(run.duration_s, 1),
                peak_rss_mb=round(run.peak_rss_mb),
                check_statuses=statuses, failure=failure, result=run.result,
                grade=grade, grade_reasons=grade_reasons, usage=completion.usage,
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
        model=client.config.model,
        exploration=exploration,
    )


_EXPLORE_MARK = "# EXPLORE"
_FINAL_MARK = "# FINAL"


def _explore(task, client, rounds, hints, replicate, workdir_root, history, verbose):
    """Run the exploration arm until the model commits to a final script.

    Returns the completion that carries the final script, to be used as the first
    attempt. Exploration calls use negative attempt indices in the cache key so
    they can never collide with the attempts of the default arm.
    """
    for r in range(rounds + 1):
        remaining = rounds - r
        prompt = prompts.explore_prompt(task, history, remaining, hints=hints)
        completion = client.complete(prompt, attempt=-(r + 1), replicate=replicate)
        code = llm.extract_code(completion.text) if completion.ok else ""
        head = code.lstrip().splitlines()[0].strip() if code.strip() else ""
        if not completion.ok or head.startswith(_FINAL_MARK) or remaining == 0:
            return completion
        if not head.startswith(_EXPLORE_MARK):
            # Neither marker: treat it as the final script, the safer reading.
            return completion
        workdir = (workdir_root / f"{task.id}-r{replicate}-explore{r}"
                   if workdir_root else None)
        run = sandbox.run(code, workdir=workdir)
        entry = {
            "code": code,
            "stdout": (run.stdout or "")[: prompts.EXPLORE_MAX_CHARS],
            "stderr": (run.stderr or "")[-1500:] if run.returncode not in (0, None) else "",
            "outcome": run.outcome,
            "cost_usd": completion.cost_usd,
            "cached": completion.cached,
            "usage": completion.usage,
        }
        history.append(entry)
        if verbose:
            print(f"    explore {r + 1}: {run.outcome:10s} {len(entry['stdout'])} chars printed")
    return completion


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
