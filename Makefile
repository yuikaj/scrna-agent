PYTHON := .venv/bin/python

.PHONY: help setup profile controls references validate test ablation run feedback figures clean

help:
	@echo "setup     create the venv and install (pins numba/llvmlite for Intel macOS)"
	@echo "setup also installs ../notproven (statistics and the call ledger)"
	@echo "profile   cache the schema profile of every dataset (needed before any run)"
	@echo "controls  build the trap-free control datasets in data/derived"
	@echo "references build the reference answers for every task"
	@echo "validate  grade the hand-written variants and measure every check, no model"
	@echo "test      run the test suite"
	@echo "ablation  which sanity checks can catch the raw-counts mistake, no model involved"
	@echo "run       run the agent over the task set"
	@echo "feedback  does naming the mechanism fix more analyses than naming the diagnosis"
	@echo "figures   render the figures from reports/*.json (light + dark)"
	@echo "clean     remove sandbox working directories"

setup:
	uv venv --python 3.11
	VIRTUAL_ENV=$(PWD)/.venv uv pip install -e ".[dev]" -e "../notproven[dev]"

profile:
	$(PYTHON) scripts/00_profile_datasets.py

controls:
	$(PYTHON) scripts/04_make_controls.py

references:
	$(PYTHON) scripts/05_build_references.py

validate:
	$(PYTHON) scripts/06_validate.py --workers 4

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
