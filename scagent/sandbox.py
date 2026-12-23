"""Running model-written analysis code without letting it wedge the machine.

The threat model is *wrong* code, not *hostile* code. Everything executed here was
produced by a prompt we wrote, from a model we chose, against data we shipped. The
realistic failure modes are an infinite loop, an accidental densification of a
21647 x 17943 sparse matrix, and a script that exits zero having written nothing.
Defending against a deliberate attacker would mean a container or a VM; defending
against those three means a subprocess with limits, and that is what this is.

Three mechanisms, because each catches a case the others miss:

wall-clock timeout
    Catches sleeps, network stalls and deadlocks, which burn no CPU and so would
    slip past a CPU-time limit forever.

``RLIMIT_CPU``
    A backstop for orphans. The child is given its own session so that a signal
    aimed at the harness cannot half-kill it mid-write, which also means a child
    outlives a harness that dies, and the wall-clock timeout dies with the
    harness. The kernel keeps enforcing a CPU limit either way, so a runaway loop
    still stops on its own. It is set to twice the wall budget, matching the
    two-thread cap below, so an honestly parallel run never trips it.

RSS watchdog
    Catches the densification. ``RLIMIT_AS`` is the obvious tool and is the wrong
    one on macOS: numpy, OpenBLAS and numba *reserve* tens of gigabytes of virtual
    address space at import while touching very little of it, so an address-space
    cap tight enough to matter kills legitimate scanpy work before it starts.
    Resident set size is what actually competes for the machine's 16 GB, so that
    is what is sampled and enforced.

The subprocess also gets a scrubbed environment and a fresh working directory it
is expected to write into. Results come back through a file rather than stdout:
stdout is for humans and for the model's own prints, and parsing numbers out of it
would make the checks in ``checks.py`` hostage to formatting.
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: The interpreter analysis code runs under. The same venv as the harness, so the
#: model gets the scanpy version the schema cards were profiled with.
PYTHON = Path(sys.executable)

#: The file generated code is required to write. See ``RESULT_CONTRACT``.
RESULT_FILENAME = "result.json"

#: Stated in the prompt and enforced here, so a run that "succeeded" without
#: producing anything is reported as a failure rather than as an empty success.
RESULT_CONTRACT = f"""\
Write your findings to {RESULT_FILENAME} in the current working directory using
json.dump. Nothing is read from stdout; {RESULT_FILENAME} is the only output that
counts."""

DEFAULT_TIMEOUT_S = 300
DEFAULT_MEM_LIMIT_GB = 6.0
#: CPU seconds granted per wall-clock second. Matches the thread cap in
#: ``_child_env`` so a fully parallel legitimate run cannot trip the orphan backstop.
_CPU_BUDGET_FACTOR = 2
#: How often the watchdog samples RSS. Densifying a large matrix climbs through a
#: gigabyte far slower than this, so half a second is ample and costs nothing.
_RSS_POLL_S = 0.5
#: stdout/stderr are captured for diagnosis and for the retry prompt. Past this
#: they are truncated from the front, because tracebacks end with the useful part.
MAX_STREAM_CHARS = 8000


class Outcome:
    """Why a run stopped. Retry logic branches on these, so they are strings."""

    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    MEMORY = "memory"
    NO_RESULT = "no_result"
    BAD_RESULT = "bad_result"


@dataclass
class ExecResult:
    """Everything observed about one execution."""

    outcome: str
    returncode: int | None
    stdout: str
    stderr: str
    duration_s: float
    peak_rss_mb: float
    workdir: Path
    result: dict | None = None
    artifacts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.outcome == Outcome.OK

    def failure_message(self) -> str:
        """A short description of the failure, for the retry prompt."""
        if self.ok:
            return ""
        if self.outcome == Outcome.TIMEOUT:
            return f"The script was killed after {self.duration_s:.0f}s (wall-clock limit)."
        if self.outcome == Outcome.MEMORY:
            return (
                f"The script was killed after using {self.peak_rss_mb:.0f} MB of "
                "memory. It most likely densified a sparse matrix."
            )
        if self.outcome == Outcome.NO_RESULT:
            return (
                f"The script exited cleanly but never wrote {RESULT_FILENAME}, "
                "so it produced no output."
            )
        if self.outcome == Outcome.BAD_RESULT:
            return f"{RESULT_FILENAME} was written but is not valid JSON."
        return f"The script exited with code {self.returncode}."


def _truncate(text: str, limit: int = MAX_STREAM_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"...[{len(text) - limit} chars truncated]...\n" + text[-limit:]


def _child_setup(cpu_seconds: int):
    """Applied inside the child between fork and exec."""

    def setup() -> None:
        # Orphan backstop only; the wall clock is the primary limit. See module
        # docstring for why this is deliberately looser than the wall budget.
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 5))
        # No core dumps; a 6 GB image on every crash would fill the disk.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        # Detach from the harness's process group so a stray signal to the
        # harness does not race the child's own cleanup.
        os.setsid()

    return setup


def _rss_mb(pid: int) -> float:
    """Resident set size of a process in MB, or 0.0 if it has already exited."""
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.SubprocessError, OSError):
        return 0.0
    raw = out.stdout.strip()
    if not raw:
        return 0.0
    try:
        return float(raw.split()[0]) / 1024.0  # ps reports KB on macOS and Linux
    except ValueError:
        return 0.0


def _child_env(workdir: Path, data_root: Path | str | None = None) -> dict[str, str]:
    """A minimal environment: enough to import scanpy, nothing project-specific."""
    return {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(workdir),  # keep matplotlib/numba caches inside the sandbox
        "TMPDIR": str(workdir),
        "MPLBACKEND": "Agg",  # no window server access from a subprocess
        "PYTHONDONTWRITEBYTECODE": "1",
        "SCAGENT_DATA_ROOT": str(data_root or ROOT / "data"),
        # Thread pools sized to the machine, not to the container-less default,
        # so four parallel runs do not oversubscribe four cores.
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMBA_NUM_THREADS": "2",
    }


def run(
    code: str,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    mem_limit_gb: float = DEFAULT_MEM_LIMIT_GB,
    workdir: Path | str | None = None,
    keep_workdir: bool = True,
    data_root: Path | str | None = None,
) -> ExecResult:
    """Execute ``code`` in an isolated working directory and collect what it wrote."""
    tmp_created = workdir is None
    workdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="scagent-"))
    workdir.mkdir(parents=True, exist_ok=True)
    script = workdir / "analysis.py"
    script.write_text(code)

    # Data lives outside the workdir and is read through an absolute path, so a
    # script that writes to a relative path cannot touch the source .h5ad files.
    proc = subprocess.Popen(
        [str(PYTHON), str(script)],
        cwd=str(workdir),
        env=_child_env(workdir, data_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_child_setup(cpu_seconds=timeout_s * _CPU_BUDGET_FACTOR),
    )

    peak_rss = 0.0
    killed_for = {"reason": None}
    stop = threading.Event()

    def watchdog() -> None:
        nonlocal peak_rss
        limit_mb = mem_limit_gb * 1024
        while not stop.wait(_RSS_POLL_S):
            rss = _rss_mb(proc.pid)
            if rss <= 0:
                continue
            peak_rss = max(peak_rss, rss)
            if rss > limit_mb:
                killed_for["reason"] = Outcome.MEMORY
                _kill(proc)
                return

    started = time.monotonic()
    watcher = threading.Thread(target=watchdog, daemon=True)
    watcher.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        killed_for["reason"] = Outcome.TIMEOUT
        _kill(proc)
        stdout, stderr = proc.communicate()
    finally:
        stop.set()
        watcher.join(timeout=2)
    duration = time.monotonic() - started

    outcome, result = _classify(proc.returncode, killed_for["reason"], workdir)
    artifacts = sorted(
        p.name for p in workdir.iterdir() if p.name not in {"analysis.py", RESULT_FILENAME}
    )

    exec_result = ExecResult(
        outcome=outcome,
        returncode=proc.returncode,
        stdout=_truncate(stdout or ""),
        stderr=_truncate(stderr or ""),
        duration_s=duration,
        peak_rss_mb=peak_rss,
        workdir=workdir,
        result=result,
        artifacts=artifacts,
    )
    if tmp_created and not keep_workdir:
        shutil.rmtree(workdir, ignore_errors=True)
    return exec_result


def _kill(proc: subprocess.Popen) -> None:
    """Kill the child's whole process group, then the child, and do not hang."""
    try:
        os.killpg(os.getpgid(proc.pid), 9)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def _classify(
    returncode: int | None, kill_reason: str | None, workdir: Path
) -> tuple[str, dict | None]:
    """Decide the outcome. A kill reason always wins over the exit code, since a
    killed process reports a signal exit that would otherwise read as a crash."""
    if kill_reason:
        return kill_reason, None
    if returncode != 0:
        return Outcome.ERROR, None
    result_path = workdir / RESULT_FILENAME
    if not result_path.exists():
        return Outcome.NO_RESULT, None
    try:
        return Outcome.OK, json.loads(result_path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return Outcome.BAD_RESULT, None
