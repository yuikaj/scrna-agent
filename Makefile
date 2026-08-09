PYTHON := .venv/bin/python

.PHONY: help setup profile test ablation run feedback figures clean

help:
	@echo "setup     create the venv and install (pins numba/llvmlite for Intel macOS)"
	@echo "profile   cache the schema profile of every dataset (needed before any run)"
	@echo "test      run the test suite"
	@echo "ablation  which sanity checks can catch the raw-counts mistake, no model involved"
	@echo "run       run the agent over the task set"
	@echo "feedback  does naming the mechanism fix more analyses than naming the diagnosis"
	@echo "figures   render the figures from reports/*.json (light + dark)"
	@echo "clean     remove sandbox working directories"

setup:
	uv venv --python 3.11
	VIRTUAL_ENV=$(PWD)/.venv uv pip install -e ".[dev]"

profile:
	$(PYTHON) scripts/00_profile_datasets.py

test:
	$(PYTHON) -m pytest tests/ -q

ablation:
	$(PYTHON) scripts/01_pitfall_ablation.py

run:
	$(PYTHON) scripts/02_run_tasks.py

feedback:
	$(PYTHON) scripts/03_feedback_ablation.py

figures:
	$(PYTHON) scripts/make_figures.py

clean:
	rm -rf .runs
