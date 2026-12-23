"""Fixtures for the environment tests: the synthetic tasks, and where to run code."""

from __future__ import annotations

import os
import shutil
import tempfile

import pytest

from scagent import datasets, executor, reference


@pytest.fixture(scope="session")
def _synthetic_root():
    # Under the repo rather than the system's temporary directory, because Docker on
    # macOS shares the home directory with its VM and not /tmp.
    parent = datasets.ROOT / ".runs"
    parent.mkdir(exist_ok=True)
    root = tempfile.mkdtemp(prefix="test-synthetic-", dir=parent)
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def catalog(_synthetic_root):
    """The synthetic tasks, with the module-level paths put back afterwards."""
    from scagent import synthetic

    saved = (datasets.DATA_DIR, datasets.SCHEMA_DIR, reference.CACHE_DIR)
    yield synthetic.install(_synthetic_root)
    datasets.DATA_DIR, datasets.SCHEMA_DIR, reference.CACHE_DIR = saved
    datasets.DATASETS.pop(synthetic.DATASET, None)
    datasets._OBS_CACHE.pop(synthetic.DATASET, None)


@pytest.fixture(scope="session")
def docker_ready():
    """Skip without the runner image, unless CI says that skipping is a failure."""
    try:
        executor.DockerExecutor().check()
    except executor.ExecutorError as e:
        if os.environ.get("SCAGENT_REQUIRE_DOCKER") == "1":
            pytest.fail(f"the runner image is required here: {e}")
        pytest.skip(f"runner image not available: {e}")
