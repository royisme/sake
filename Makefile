# sake — build/install entrypoint.
# State lives in ~/.sake; the workspace is the directory `sake` is launched from.
# After install-global/update, `sake` works from any directory on PATH.
#
# Thin wrapper: install-global/update/editable delegate to scripts/install-global.
# Variables: WITH_RECALL=1, DRY_RUN=1, INSTALL_ARGS="...", UV=..., PYTHON=...

PYTHON ?= python3
UV ?= uv

INSTALL_ARGS ?=
ifneq ($(WITH_RECALL),)
INSTALL_ARGS += --with-recall
endif
ifneq ($(DRY_RUN),)
INSTALL_ARGS += --dry-run
endif

.DEFAULT_GOAL := help

.PHONY: help build install-global update editable uninstall clean check test demo

help:
	@echo "sake Makefile targets:"
	@echo "  make build            Build wheel only (uv build --wheel -> dist/)"
	@echo "  make install-global   Build + install globally (scripts/install-global)"
	@echo "  make update           uv sync, then rebuild + reinstall globally"
	@echo "  make editable         Global editable install (source edits apply without reinstall)"
	@echo "  make uninstall        Remove global sake (uv tool uninstall sake)"
	@echo "  make clean            Remove dist/ and __pycache__ under src/ tests/"
	@echo "  make check            Quick sanity: ruff check + format --check (repo-wide)"
	@echo "  make test             Run the test suite in parallel"
	@echo "  make demo             Regenerate README demo GIF/PNGs (needs rsvg-convert, ffmpeg)"
	@echo "  make help             Show this help"
	@echo ""
	@echo "Options: WITH_RECALL=1  DRY_RUN=1  INSTALL_ARGS='--with-recall'"
	@echo "Example: make WITH_RECALL=1 update"

build:
	$(UV) build --wheel --out-dir dist
	@ls -1 dist/sake-*.whl

install-global:
	./scripts/install-global $(INSTALL_ARGS)
	@echo "hint: sake works from any directory: sake --version"

# uv sync refreshes the dev venv, then rebuild+reinstall so the global
# tool picks up the latest source/wheel.
update:
	$(UV) sync
	./scripts/install-global $(INSTALL_ARGS)
	@echo "hint: sake works from any directory: sake --version"

editable:
	./scripts/install-global --editable $(INSTALL_ARGS)
	@echo "hint: editable install — source edits apply without reinstalling"

uninstall:
	$(UV) tool uninstall sake || true

clean:
	rm -rf dist
	find src tests -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true

check:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

test:
	$(UV) run pytest

demo:
	$(UV) run python scripts/capture_demo.py
