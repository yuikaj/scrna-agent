"""Tests for the execution layer.

These target the ways a run can go wrong *quietly*. A script that crashes is easy:
the exit code says so. The cases worth testing are the ones where the process
exits zero and the harness could still be fooled into reporting a success, and the
kills, where a signal exit must not be misread as an ordinary crash.
"""

from __future__ import annotations

import json

import pytest

from scagent import sandbox
from scagent.sandbox import Outcome


def test_success_returns_parsed_result():
    r = sandbox.run("import json; json.dump({'n': 42}, open('result.json','w'))")
    assert r.ok
    assert r.result == {"n": 42}
    assert r.returncode == 0


def test_exception_is_an_error_not_a_silent_pass():
    r = sandbox.run("raise ValueError('boom')")
    assert r.outcome == Outcome.ERROR
    assert "boom" in r.stderr


def test_clean_exit_without_result_is_a_failure():
    """The quiet one: exit code 0, nothing produced. Reporting this as success
    would put an empty analysis into the results table."""
    r = sandbox.run("print('looks fine')")
    assert r.returncode == 0
    assert r.outcome == Outcome.NO_RESULT
    assert not r.ok


def test_unparseable_result_is_distinguished_from_missing_result():
    r = sandbox.run("open('result.json','w').write('{not json')")
    assert r.outcome == Outcome.BAD_RESULT
    assert r.result is None


def test_infinite_loop_is_killed_and_reported_as_timeout():
    r = sandbox.run("while True: pass", timeout_s=5)
    assert r.outcome == Outcome.TIMEOUT
    assert r.duration_s < 20  # killed near the limit, not left running
    # A killed process exits by signal; that must not be classified as ERROR.
    assert r.returncode != 0


def test_runaway_allocation_is_killed_and_reported_as_memory():
    code = "import numpy as np; keep=[np.ones((1000,1000)) for _ in range(100000)]"
    r = sandbox.run(code, timeout_s=120, mem_limit_gb=1.0)
    assert r.outcome == Outcome.MEMORY
    assert r.peak_rss_mb > 500


def test_memory_kill_wins_over_exit_code():
    """Ordering matters: a kill reason must override whatever the exit code says,
    otherwise every kill reads as a generic crash and the retry prompt is wrong."""
    code = "import numpy as np; keep=[np.ones((1000,1000)) for _ in range(100000)]"
    r = sandbox.run(code, timeout_s=120, mem_limit_gb=1.0)
    assert "memory" in r.failure_message().lower()


def test_workdir_is_isolated_between_runs():
    a = sandbox.run("open('scratch.txt','w').write('a'); "
                    "import json; json.dump({}, open('result.json','w'))")
    b = sandbox.run("import os, json; "
                    "json.dump({'saw': os.path.exists('scratch.txt')}, open('result.json','w'))")
    assert a.ok and b.ok
    assert b.result == {"saw": False}


def test_data_root_is_exposed_and_readable():
    code = (
        "import os, json; root = os.environ['SCAGENT_DATA_ROOT']; "
        "json.dump({'exists': os.path.isdir(root)}, open('result.json','w'))"
    )
    r = sandbox.run(code)
    assert r.ok and r.result["exists"] is True


def test_project_env_does_not_leak_into_the_child():
    """The child must not inherit the harness's environment; an inherited
    PYTHONPATH or API key would make runs depend on the caller's shell."""
    code = (
        "import os, json; "
        "json.dump({'n': len([k for k in os.environ if k.startswith('SCAGENT')]), "
        "'has_pythonpath': 'PYTHONPATH' in os.environ}, open('result.json','w'))"
    )
    r = sandbox.run(code)
    assert r.ok
    assert r.result["has_pythonpath"] is False
    assert r.result["n"] == 1  # only SCAGENT_DATA_ROOT


def test_artifacts_are_listed_but_the_script_itself_is_not():
    code = (
        "open('figure.png','wb').write(b'x'); "
        "import json; json.dump({}, open('result.json','w'))"
    )
    r = sandbox.run(code)
    assert r.ok
    assert r.artifacts == ["figure.png"]


@pytest.mark.parametrize("outcome", [Outcome.TIMEOUT, Outcome.MEMORY, Outcome.NO_RESULT])
def test_every_failure_outcome_has_a_usable_message(outcome):
    """The retry prompt is built from these strings, so none may be empty."""
    r = sandbox.ExecResult(
        outcome=outcome, returncode=1, stdout="", stderr="",
        duration_s=1.0, peak_rss_mb=1.0, workdir=sandbox.ROOT,
    )
    assert len(r.failure_message()) > 20
