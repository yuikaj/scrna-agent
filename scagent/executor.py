"""Where the agent's code runs.

``DockerExecutor`` is the one to use. Each call starts a fresh container that holds
the scientific Python stack and nothing from this repository, mounts only the
data files of the current task, and is destroyed afterwards.

``LocalExecutor`` is the benchmark's subprocess sandbox. It can read anything the
user can read, the reference answers included, so it has to be asked for by a name
that says so. It exists for code you wrote yourself: tests and debugging.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path, PurePosixPath

from . import datasets, sandbox
from .sandbox import ExecResult, Outcome

DEFAULT_IMAGE = "scrna-agent-runner"
#: Everything the container may send back in one step. The runner sends well under
#: this; more means the code is writing to the runner's own stdout.
MAX_REPLY_BYTES = 4_000_000
LABEL = "scagent.runner"


class ExecutorError(RuntimeError):
    """The code could not be run for a reason that is not the code's fault."""


def relpaths(task) -> list[str]:
    """The data files a task may see, relative to the data root."""
    return [datasets.load_schema(d)["relpath"] for d in task.datasets]


class LocalExecutor:
    """The subprocess sandbox. Not a security boundary."""

    def __init__(self, *, i_trust_this_code: bool = False,
                 timeout_s: int = sandbox.DEFAULT_TIMEOUT_S,
                 mem_limit_gb: float = sandbox.DEFAULT_MEM_LIMIT_GB):
        if not i_trust_this_code:
            raise ValueError(
                "LocalExecutor does not isolate the code: it can read the reference "
                "answers. Use DockerExecutor, or pass i_trust_this_code=True for code "
                "you wrote yourself.")
        self.timeout_s, self.mem_limit_gb = timeout_s, mem_limit_gb

    def run(self, code: str, files: list[str]) -> ExecResult:
        with tempfile.TemporaryDirectory(prefix="scagent-env-") as tmp:
            return sandbox.run(code, workdir=tmp, timeout_s=self.timeout_s,
                               mem_limit_gb=self.mem_limit_gb, data_root=datasets.DATA_DIR)

    def check(self) -> None:
        """Nothing to check: the interpreter is this one."""


class DockerExecutor:
    """One disposable, networkless, unprivileged container per call."""

    def __init__(self, image: str | None = None, *, data_root: Path | str | None = None,
                 timeout_s: int = sandbox.DEFAULT_TIMEOUT_S,
                 mem_limit_gb: float = sandbox.DEFAULT_MEM_LIMIT_GB,
                 cpus: float = 2, pids: int = 256, docker: str = "docker"):
        self.image = image or os.environ.get("SCAGENT_RUNNER_IMAGE") or DEFAULT_IMAGE
        # Bind mounts are resolved by the Docker daemon. When this process is itself
        # in a container, the daemon needs the path on the host, not the one here.
        self.host_data_root = data_root or os.environ.get("SCAGENT_HOST_DATA_ROOT")
        self.timeout_s, self.mem_limit_gb = timeout_s, mem_limit_gb
        self.cpus, self.pids, self.docker = cpus, pids, docker

    def check(self) -> None:
        """Raise ExecutorError if a step could not run right now."""
        try:
            out = subprocess.run([self.docker, "image", "inspect", self.image],
                                 capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ExecutorError(f"Docker is not reachable: {e}") from e
        if out.returncode != 0:
            raise ExecutorError(
                f"image {self.image!r} is not available: {out.stderr.strip()[-300:]}")

    def _mount(self, rel: str) -> str:
        parts = PurePosixPath(rel)
        if parts.is_absolute() or ".." in parts.parts:
            raise ExecutorError(f"data path {rel!r} leaves the data root")
        if self.host_data_root:
            src = str(PurePosixPath(str(self.host_data_root)) / rel)
        else:
            local = datasets.DATA_DIR / rel
            if not local.exists():
                raise ExecutorError(f"{local} is missing; see scripts/env_fetch_data.py")
            src = str(local.resolve())
        if "," in src:
            raise ExecutorError(f"Docker cannot mount a path with a comma: {src}")
        return f"type=bind,src={src},dst=/data/{rel},readonly"

    def _command(self, name: str, files: list[str]) -> list[str]:
        memory = f"{int(self.mem_limit_gb * 1024)}m"
        cmd = [
            self.docker, "run", "--interactive", "--name", name, "--label", LABEL,
            "--pull", "never",
            "--network", "none",
            "--user", "65532:65532",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--read-only",
            "--tmpfs", "/work:rw,nosuid,nodev,size=1g,mode=0700,uid=65532,gid=65532",
            # Swap equal to memory means no swap, so the limit is the limit.
            "--memory", memory, "--memory-swap", memory,
            "--cpus", str(self.cpus), "--pids-limit", str(self.pids),
            "--ulimit", "core=0",
            # The daemon would otherwise keep whatever the code prints on its disk.
            "--log-driver", "none",
            "--env", f"SCAGENT_TIMEOUT_S={self.timeout_s}",
        ]
        for rel in files:
            cmd += ["--mount", self._mount(rel)]
        return cmd + [self.image]

    def run(self, code: str, files: list[str]) -> ExecResult:
        name = f"scagent-{uuid.uuid4().hex}"
        cmd = self._command(name, files)
        started = time.monotonic()
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE)
        except OSError as e:
            raise ExecutorError(f"Docker is not reachable: {e}") from e
        try:
            reply, errors, stopped = self._talk(proc, name, code.encode("utf-8", "replace"))
            duration = time.monotonic() - started
            state = self._state(name)
        finally:
            # Removing the container kills every process left in it.
            self._quiet("rm", "--force", "--volumes", name)
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if not state or state.get("StartedAt", "").startswith("0001-"):
            raise ExecutorError("the container did not start: "
                                + errors.decode(errors="replace").strip()[-500:])
        return self._result(reply, stopped, duration, bool(state.get("OOMKilled")))

    def _talk(self, proc, name: str, code: bytes) -> tuple[bytes, bytes, str | None]:
        """Send the code, collect a bounded reply, and enforce the wall clock."""
        chunks: dict[str, bytearray] = {"out": bytearray(), "err": bytearray()}
        flooded = threading.Event()

        def feed() -> None:
            try:
                proc.stdin.write(code)
                proc.stdin.close()
            except OSError:
                pass  # the container died first; its state says why

        def drain(stream, key: str) -> None:
            while chunk := stream.read1(65536):
                if len(chunks[key]) + len(chunk) <= MAX_REPLY_BYTES:
                    chunks[key] += chunk
                elif not flooded.is_set():
                    # Keep reading and throw it away: with the pipe full, Docker's own
                    # kill waits behind the output it is meant to stop.
                    flooded.set()
                    threading.Thread(target=self._quiet, args=("kill", name),
                                     daemon=True).start()

        threads = [threading.Thread(target=feed, daemon=True),
                   threading.Thread(target=drain, args=(proc.stdout, "out"), daemon=True),
                   threading.Thread(target=drain, args=(proc.stderr, "err"), daemon=True)]
        for t in threads:
            t.start()
        stopped = None
        try:
            # The runner enforces the same limit from inside, a little earlier. This
            # one holds even if the code has tampered with the runner.
            proc.wait(timeout=self.timeout_s + 15)
        except subprocess.TimeoutExpired:
            stopped = Outcome.TIMEOUT
            self._quiet("kill", name)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        for t in threads:
            t.join(timeout=5)
        if flooded.is_set():
            stopped = Outcome.BAD_RESULT
        return bytes(chunks["out"]), bytes(chunks["err"]), stopped

    def _state(self, name: str) -> dict | None:
        try:
            out = subprocess.run([self.docker, "inspect", "--format", "{{json .State}}", name],
                                 capture_output=True, text=True, timeout=30)
            return json.loads(out.stdout) if out.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return None

    def _quiet(self, *args: str) -> None:
        try:
            subprocess.run([self.docker, *args], capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def _result(self, raw: bytes, stopped: str | None, duration: float,
                oom: bool) -> ExecResult:
        """Interpret the reply. All of it is under the agent's control."""
        reply: dict = {}
        if stopped is None:
            try:
                parsed = json.loads(raw)
                reply = parsed if isinstance(parsed, dict) else {}
            except (ValueError, RecursionError):
                reply = {}
        text = {k: reply[k] if isinstance(reply.get(k), str) else ""
                for k in ("stdout", "stderr", "result")}
        code = reply.get("returncode")
        code = code if isinstance(code, int) else None
        rss = reply.get("peak_rss_mb")
        rss = float(rss) if isinstance(rss, (int, float)) else 0.0
        result = None
        if stopped:
            outcome = stopped
        elif reply.get("timed_out") is True:
            outcome = Outcome.TIMEOUT
        elif oom and code != 0:
            outcome, rss = Outcome.MEMORY, max(rss, self.mem_limit_gb * 1024)
        elif not reply:
            outcome = Outcome.ERROR
        elif code != 0:
            outcome = Outcome.ERROR
        elif not text["result"]:
            outcome = Outcome.BAD_RESULT if reply.get("has_result") else Outcome.NO_RESULT
        else:
            try:
                result, outcome = json.loads(text["result"]), Outcome.OK
            except (ValueError, RecursionError):
                outcome = Outcome.BAD_RESULT
        limit = sandbox.MAX_STREAM_CHARS
        return ExecResult(
            outcome=outcome, returncode=code, stdout=text["stdout"][:limit],
            stderr=text["stderr"][-limit:], duration_s=duration, peak_rss_mb=rss,
            workdir=Path("/work"), result=result)
