"""Getting code out of a model, through the Claude Code CLI, with an honest cache.

The CLI is used in headless mode rather than the HTTP API because it bills against
a subscription instead of an API key, which is what makes running hundreds of
attempts affordable here. The invocation follows the one in judge-audit, and the
two flags that look like noise are the ones that matter most:

``--tools`` with no arguments
    Disables the tool schema. Left on, every call carries roughly 26k tokens of
    irrelevant tool definitions, inflating both cost and the context the model is
    conditioned on. This project wants a model that writes a script, not one that
    goes and runs it: execution is the sandbox's job, and a model that could read
    the data itself would make the generated code unfalsifiable.

``--setting-sources ""`` and a neutral working directory
    Otherwise the enclosing project's own CLAUDE.md is loaded into the model's
    context. Asking it to write scanpy code while feeding it this repo's
    instructions about how to write scanpy code would measure the instructions.

**The cache key includes an attempt index and a replicate index.** Asking the same
question twice and watching the answer move is a measurement this project needs,
and a cache keyed on the prompt alone would return the first answer forever and
report a stability that does not exist. The attempt index separates positions in
one retry chain; the replicate index separates independent repeats of the whole
chain, which is what makes run-to-run variance visible rather than absent. Five
tasks in a single pass cannot tell an effect from noise. Re-running an experiment
is free; each attempt is a genuinely separate call the first time it is made.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = ROOT / ".cache" / "llm"

#: Haiku is the default because this is a code-generation task run hundreds of
#: times, and because a model that is merely competent makes the verification
#: layer measurable. A model that never errs would leave nothing to catch.
DEFAULT_MODEL = "claude-haiku-4-5-20251001"

DEFAULT_SYSTEM = (
    "You write Python for single-cell RNA-seq analysis with scanpy. "
    "You output a complete script and nothing else: no prose, no explanation, "
    "no markdown fences."
)

#: Models wrap code in fences despite instructions not to, often enough that
#: stripping them is part of the contract rather than an error worth retrying.
_FENCE_RE = re.compile(r"^\s*```(?:python|py)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


@dataclass(frozen=True)
class LLMConfig:
    """Everything that can change a response, recorded so results stay auditable."""

    model: str = DEFAULT_MODEL
    system_prompt: str = DEFAULT_SYSTEM
    max_turns: int = 1
    timeout_s: int = 180

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True).encode()
        ).hexdigest()[:16]


@dataclass
class Completion:
    text: str
    cost_usd: float
    cached: bool
    error: str | None = None
    #: Token counts as the CLI reports them (input, output, cache reads/writes).
    usage: dict | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text.strip())


class Client:
    """A cached, subscription-billed text completion client."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        neutral_cwd: Path | str | None = None,
    ):
        self.config = config or LLMConfig()
        self.cache_dir = Path(cache_dir) / self.config.fingerprint()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Never invoke from a project directory; see module docstring.
        self.cwd = Path(neutral_cwd) if neutral_cwd else Path(tempfile.gettempdir())

    def _cache_path(self, prompt: str, attempt: int, replicate: int) -> Path:
        # Replicate 0 keeps the key it had before the replicate axis existed.
        # Folding it in unconditionally would have changed every key and thrown
        # away a cache of completed experiments that cost real money to fill,
        # for no gain: replicate 0 is exactly the run those entries recorded.
        parts = [self.config.fingerprint()]
        if replicate:
            parts.append(f"r{replicate}")
        parts += [str(attempt), prompt]
        key = hashlib.sha256("\x00".join(parts).encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    def complete(self, prompt: str, attempt: int = 0, replicate: int = 0) -> Completion:
        """One completion.

        ``attempt`` is the position in a retry chain; ``replicate`` is an
        independent repeat of the whole chain. Both are in the cache key, because
        the model is stochastic and a single pass over five tasks cannot separate
        a real effect from the run-to-run noise. Without a replicate axis the
        cache would hand back the first answer forever and the variance would be
        invisible rather than absent.
        """
        path = self._cache_path(prompt, attempt, replicate)
        if path.exists():
            data = json.loads(path.read_text())
            return Completion(
                text=data["text"], cost_usd=data["cost_usd"], cached=True,
                error=data.get("error"), usage=data.get("usage"),
            )

        text, cost, error, usage = self._invoke(prompt)
        # Only answers are cached. A timeout or a rate-limit error written here
        # would be served back forever and look like the model's behaviour.
        if error is None:
            path.write_text(
                json.dumps(
                    {"text": text, "cost_usd": cost, "error": error, "usage": usage,
                     "prompt": prompt, "attempt": attempt, "replicate": replicate,
                     "config": asdict(self.config)},
                    indent=2,
                )
            )
        return Completion(text=text, cost_usd=cost, cached=False, error=error, usage=usage)

    def _invoke(self, prompt: str) -> tuple[str, float, str | None, dict | None]:
        cmd = [
            claude_cli(), "-p", prompt,
            "--model", self.config.model,
            "--system-prompt", self.config.system_prompt,
            "--tools",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--exclude-dynamic-system-prompt-sections",
            "--max-turns", str(self.config.max_turns),
            "--output-format", "json",
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.config.timeout_s, cwd=str(self.cwd),
            )
        except subprocess.TimeoutExpired:
            return "", 0.0, "timeout", None
        except FileNotFoundError:
            return "", 0.0, "claude CLI not found on PATH", None

        if proc.returncode != 0:
            return "", 0.0, f"exit {proc.returncode}: {proc.stderr[-200:]}", None
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return proc.stdout, 0.0, "unparseable CLI output", None
        usage = payload.get("usage")
        if payload.get("is_error"):
            return "", float(payload.get("total_cost_usd", 0.0)), "CLI reported error", usage
        return (
            payload.get("result", ""),
            float(payload.get("total_cost_usd", 0.0)),
            None,
            usage,
        )


def claude_cli() -> str:
    """The CLI, found on PATH or where Homebrew puts it on Apple Silicon."""
    import shutil

    return shutil.which("claude") or "/opt/homebrew/bin/claude"


def extract_code(text: str) -> str:
    """Strip markdown fences if the model added them despite being told not to."""
    match = _FENCE_RE.match(text.strip())
    return match.group(1) if match else text.strip()
