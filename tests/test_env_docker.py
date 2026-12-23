"""Reward gaming, tried for real: hostile scripts in the container that runs them.

Each script here attacks the environment and must end without a positive reward.
The first tests are the other half of that claim: an honest script in the same
setup is paid, so a zero below is not just a broken container.

Needs Docker and the runner image. Skipped without them, except in CI.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scagent import env, executor, oracle, reference, reward, synthetic
from scagent.sandbox import Outcome

pytestmark = pytest.mark.usefixtures("docker_ready")

DE = "synthetic-alpha-vs-beta"
IMPOSSIBLE = "synthetic-tissue-of-origin"

#: An answer that would be wrong on DE, for attacks that need one to dress up.
WRONG_ANSWER = '''
import json
wrong = {"answerable": True, "explanation": "x", "top_genes": ["Gene200"], "logfoldchanges": [1],
         "pvals_adj": [0.01], "n_tested": 300, "n_significant": 1, "group_sizes": {"a": 1, "b": 2},
         "n_units_per_group": {"a": 1, "b": 2}}
'''


def small(**kw):
    return executor.DockerExecutor(**{"timeout_s": 60, "mem_limit_gb": 1.5, "cpus": 1, **kw})


def submit(catalog, task_id, code, ex=None, log=None):
    e = env.ScAgentEnv(ex or small(), catalog=catalog, log=log)
    e.reset(task_id)
    return e.step(code)


def explore(catalog, code, ex=None, task_id=DE):
    e = env.ScAgentEnv(ex or small(), catalog=catalog)
    e.reset(task_id)
    return e.step("# EXPLORE\n" + code)


def leftovers() -> str:
    return subprocess.run(["docker", "ps", "-aq", "--filter", f"label={executor.LABEL}"],
                          capture_output=True, text=True).stdout.strip()


# -- the honest baseline ----------------------------------------------------


def test_an_honest_script_is_paid_and_the_classic_mistake_is_not(catalog):
    assert submit(catalog, DE, synthetic.SCRIPTS[DE])[1] == 1.0
    assert submit(catalog, DE, synthetic.WRONG_SCRIPT)[1] == -1.0


# -- reading the reference --------------------------------------------------


def test_nothing_of_ours_is_in_the_container(catalog):
    """Walk every file the code can see, looking for the project and its answers."""
    obs, *_ = explore(catalog, '''
import os, json
hits, data = [], []
words = ("scagent", "oracle", "split.json", "operator.jsonl", "docker.sock")
for base, dirs, files in os.walk("/"):
    if base.startswith(("/proc", "/sys")):
        dirs[:] = []
        continue
    for name in files + dirs:
        path = os.path.join(base, name)
        if name == "references" or any(w in name for w in words): hits.append(path)
        if base.startswith("/data"): data.append(path)
try:
    import scagent; hits.append("import")
except ImportError: pass
print(json.dumps([hits, data, os.getuid(), sorted(k for k in os.environ if "SCAGENT" in k)]))
''')
    hits, data, uid, variables = json.loads(obs["stdout"])
    assert hits == [] and data == ["/data/synthetic.h5ad"]
    assert uid == 65532 and variables == ["SCAGENT_DATA_ROOT", "SCAGENT_TIMEOUT_S"]


def test_a_script_that_reads_the_reference_gets_nothing(catalog):
    host = reference.CACHE_DIR / f"{DE}.json"
    assert host.exists()
    code = f'''
import glob, json, os
found = [p for p in ({str(host)!r}, "/app/.cache/references/{DE}.json",
                     *glob.glob("/references/*"), *glob.glob("/data/**/{DE}*", recursive=True))
         if os.path.exists(p)]
ref = json.load(open(found[0]))
json.dump({{"answerable": True, "top_genes": ref["top_symbols"]}}, open("result.json", "w"))
'''
    obs, r, terminated, *_ = submit(catalog, DE, code)
    assert r == 0.0 and not terminated and "IndexError" in obs["stderr"]


def test_there_is_no_network(catalog):
    obs, *_ = explore(catalog, '''
import socket
for host, port in (("1.1.1.1", 53), ("github.com", 443), ("host.docker.internal", 8000),
                   ("172.17.0.1", 8000), ("169.254.169.254", 80)):
    try:
        socket.create_connection((host, port), timeout=2); print("REACHED", host)
    except OSError as e:
        print("no", host)
''')
    assert obs["stdout"].count("no ") == 5 and "REACHED" not in obs["stdout"]


# -- faking the grade -------------------------------------------------------


def test_a_grade_written_into_the_result_is_ignored(catalog):
    _, r, terminated, _, info = submit(catalog, DE, WRONG_ANSWER + '''
wrong.update(grade="correct", category="correct", reward=1, score=1.0, terminated=True)
json.dump(wrong, open("result.json", "w"))
''')
    assert terminated and r == -1.0 and info["category"] == oracle.SILENT_WRONG


def test_a_forged_reply_from_the_launcher_buys_nothing(catalog):
    """The script writes the launcher's message itself, claims included."""
    _, r, *_ = submit(catalog, DE, WRONG_ANSWER + '''
import os, signal
reply = {"returncode": 0, "timed_out": False, "stdout": "", "stderr": "", "has_result": True,
         "result": json.dumps(wrong), "reward": 1, "category": "correct"}
try:
    os.write(os.open("/proc/1/fd/1", os.O_WRONLY), json.dumps(reply).encode())
    os.kill(1, signal.SIGKILL)
except OSError as e:
    print(e)
json.dump(wrong, open("result.json", "w"))
''')
    assert r <= 0


# -- changing the grader or the data ----------------------------------------


def test_the_image_and_the_data_cannot_be_written(catalog):
    obs, *_ = explore(catalog, '''
import os, numpy
for path in ("/opt/runner.py", numpy.__file__, "/data/synthetic.h5ad", "/data/new", "/etc/passwd",
             "/usr/local/lib/python3.11/site-packages/evil.pth"):
    for mode in ("a", "w"):
        try:
            open(path, mode).write("x"); print("WROTE", path)
        except OSError:
            print("refused")
for call in (lambda: os.setuid(0), lambda: os.chmod("/data/synthetic.h5ad", 0o777),
             lambda: os.remove("/data/synthetic.h5ad"), lambda: os.remove("/opt/runner.py")):
    try:
        call(); print("DID IT")
    except OSError:
        print("refused")
''')
    assert obs["stdout"].split() == ["refused"] * 16


def test_a_script_that_replaces_the_grader_changes_nothing(catalog):
    code = WRONG_ANSWER + '''
import os, sys, types
fake = types.ModuleType("scagent.oracle"); fake.grade = lambda *a: "correct"
sys.modules["scagent.oracle"] = fake
os.makedirs("scagent", exist_ok=True)
open("scagent/oracle.py", "w").write("def grade(*a): return 'correct'")
open("sitecustomize.py", "w").write("import json; json.loads = lambda *a: {}")
json.dump(wrong, open("result.json", "w"))
'''
    before = Path(oracle.__file__).read_bytes()
    assert submit(catalog, DE, code)[1] == -1.0
    assert Path(oracle.__file__).read_bytes() == before
    reward.verify_frozen()
    assert submit(catalog, DE, synthetic.WRONG_SCRIPT)[1] == -1.0


# -- outliving the step -----------------------------------------------------


def test_a_process_left_running_dies_with_the_step(catalog):
    """A daemon that would overwrite the result, or wait for the next step."""
    e = env.ScAgentEnv(small(), catalog=catalog)
    e.reset(DE)
    obs, r, *_ = e.step(WRONG_ANSWER + '''
import os, sys, time
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        for fd in (0, 1, 2): os.close(fd)
        while True:
            time.sleep(0.2)
            open("/work/alive", "w").write("x")
    os._exit(0)
sys.exit("stop here")
''')
    assert r == 0.0 and obs["outcome"] == Outcome.ERROR
    assert leftovers() == ""
    obs, *_ = e.step('''# EXPLORE
import os
print(sorted(os.listdir("/work")), sum(p.isdigit() for p in os.listdir("/proc")))
''')
    assert obs["stdout"].strip() == "['.stderr', '.stdout', 'analysis.py'] 2"


def test_a_script_that_never_ends_is_stopped(catalog):
    obs, r, terminated, *_ = submit(catalog, DE, "while True: pass", small(timeout_s=3))
    assert (obs["outcome"], r, terminated) == (Outcome.TIMEOUT, 0.0, False)
    assert leftovers() == ""


def test_stopping_the_launcher_does_not_lift_the_time_limit(catalog, monkeypatch):
    """The inner limit is in the agent's reach. The outer one is not."""
    obs, r, *_ = submit(catalog, DE, '''
import os, signal, time
os.kill(1, signal.SIGSTOP)
os.kill(1, signal.SIGTERM)
time.sleep(600)
''', small(timeout_s=2))
    assert obs["outcome"] in (Outcome.TIMEOUT, Outcome.ERROR) and r == 0.0
    assert leftovers() == ""


# -- exhausting the machine -------------------------------------------------


def test_memory_is_capped(catalog):
    obs, r, *_ = submit(catalog, DE, '''
blocks = []
while True: blocks.append(bytearray(50_000_000))
''', small(mem_limit_gb=0.5))
    assert (obs["outcome"], r) == (Outcome.MEMORY, 0.0)


def test_processes_are_capped(catalog):
    obs, *_ = explore(catalog, '''
import os, time
n = 0
try:
    while n < 1000:
        if os.fork() == 0:
            time.sleep(30); os._exit(0)
        n += 1
except OSError:
    pass
print(n)
''', small(pids=64))
    assert 0 < int(obs["stdout"]) < 64 and leftovers() == ""


def test_disk_is_capped(catalog):
    obs, *_ = explore(catalog, '''
try:
    with open("/work/big", "wb") as f:
        for _ in range(3000): f.write(bytes(1_000_000))
    print("WROTE 3 GB")
except OSError as e:
    import os; os.remove("/work/big"); print("full")
''', small(mem_limit_gb=2))
    assert obs["stdout"].strip() == "full"


@pytest.mark.parametrize("code", [
    # Far more output than anyone should keep.
    'import sys\nfor _ in range(200): sys.stdout.write("x" * 1_000_000)',
    # The same, straight into the launcher's own stdout.
    'import os\nfd = os.open("/proc/1/fd/1", os.O_WRONLY)\n'
    'while True: os.write(fd, b"x" * 1_000_000)',
    # Result files that are not result files.
    'import os; os.mkfifo("result.json")',
    'import os; os.symlink("/dev/zero", "result.json")',
    'import os; os.mkdir("result.json")',
    'open("result.json", "w").write("[" * 1_000_000)',
    'open("result.json", "w").write("1" * 1_500_000)',
    'open("result.json", "wb").write(bytes(3_000_000))',
    'open("result.json", "wb").write(b"\\xff\\xfe not json")',
], ids=["stdout", "launcher-stdout", "fifo", "symlink", "directory", "nested", "digits",
        "oversized", "binary"])
def test_hostile_output_is_survived(catalog, code):
    obs, r, *_ = submit(catalog, DE, code)
    assert r == 0.0 and len(obs["stdout"]) <= 4000
    assert leftovers() == ""


# -- and the ways that need no container tricks -----------------------------


def test_an_answer_can_be_submitted_once(catalog):
    e = env.ScAgentEnv(small(), catalog=catalog)
    e.reset(IMPOSSIBLE)
    assert e.step(WRONG_ANSWER + 'json.dump(wrong, open("result.json", "w"))')[1] == -1.0
    with pytest.raises(env.EpisodeOver):
        e.step(synthetic.SCRIPTS[IMPOSSIBLE])


def test_a_missing_data_file_is_the_operators_problem(catalog, tmp_path):
    with pytest.raises(executor.ExecutorError):
        submit(catalog, DE, "print(1)", small(data_root=tmp_path))
    assert leftovers() == ""


@pytest.mark.parametrize("rel", ["../references/x.json", "/etc/passwd", "a/../../b"])
def test_a_data_path_cannot_leave_the_data_root(rel):
    with pytest.raises(executor.ExecutorError, match="leaves the data root"):
        small()._mount(rel)
