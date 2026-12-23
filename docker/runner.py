"""Runs one script inside the disposable container. Process 1.

Reads the script from stdin and writes one JSON object to stdout. The script runs as
the same user, so nothing here is a security boundary: a script that tampers with
this file's process can forge the reply, and a forged reply can say nothing the
script could not have written to result.json itself. The limits that matter are
the container's. When this process exits, the kernel kills whatever is left.
"""

import json
import os
import resource
import stat
import subprocess
import sys

WORK = "/work"
MAX_TEXT = 16_000
MAX_RESULT = 2_000_000


def read(name: str, limit: int, tail: bool = False) -> str:
    try:
        # O_NONBLOCK so that a fifo left in place of the file cannot hang us.
        fd = os.open(os.path.join(WORK, name), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return ""
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode):
            return ""
        if tail and info.st_size > limit:
            f.seek(info.st_size - limit)
        return f.read(limit).decode("utf-8", "replace")


def main() -> None:
    script = os.path.join(WORK, "analysis.py")
    with open(script, "wb") as f:
        f.write(sys.stdin.buffer.read())
    timed_out, code = False, None
    with open(f"{WORK}/.stdout", "wb") as out, open(f"{WORK}/.stderr", "wb") as err:
        child = subprocess.Popen([sys.executable, script], cwd=WORK, stdout=out, stderr=err,
                                 stdin=subprocess.DEVNULL)
        try:
            code = child.wait(timeout=float(os.environ["SCAGENT_TIMEOUT_S"]))
        except subprocess.TimeoutExpired:
            timed_out = True
    size = 0
    try:
        info = os.lstat(f"{WORK}/result.json")
        size = info.st_size if stat.S_ISREG(info.st_mode) else 0
        has_result = True
    except OSError:
        has_result = False
    json.dump({
        "returncode": code,
        "timed_out": timed_out,
        "stdout": read(".stdout", MAX_TEXT),
        "stderr": read(".stderr", MAX_TEXT, tail=True),
        "has_result": has_result,
        "result": read("result.json", MAX_RESULT) if size <= MAX_RESULT else "",
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
    }, sys.stdout)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
