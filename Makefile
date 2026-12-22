PYTHON ?= python3
VENV ?= .venv
PY = $(VENV)/bin/python
CLI = $(PY) -m vlm_spatial
ARGS ?=
VARIANT ?= fixed
PORT ?= 8000

.PHONY: setup setup-mlx prepare train evaluate transfer reproduce smoke test lint demo serve history audit

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -e ".[demo,dev]"

setup-mlx: setup
	$(PY) -c 'import platform,sys; sys.exit(0 if (platform.system(),platform.machine()) == ("Darwin","arm64") else "MLX requires Apple Silicon")'
	$(PY) -m pip install -e ".[mlx,demo,dev]"

prepare:
	$(CLI) prepare $(ARGS)

train:
	$(CLI) train --variant $(VARIANT) $(ARGS)

evaluate transfer reproduce smoke history:
	$(CLI) $@ $(ARGS)

demo serve:
	$(CLI) $@ --port $(PORT) $(ARGS)

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src scripts tests
	$(PY) -m ruff format --check src scripts tests
	$(PY) -m mypy src/vlm_spatial

audit:
	$(PY) scripts/audit_release.py
