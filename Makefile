.PHONY: setup test test-all test-live studio clean

PYTHON ?= python3

setup:
	uv venv .venv
	uv pip install --python .venv/bin/python \
		pytest httpx ruff mypy \
		-e packages/nanoai-core \
		-e packages/nanoai-index \
		-e packages/nanoai-coder \
		-e packages/nanoai-review \
		-e packages/nanoai-studio \
		-e packages/nanoai-bench

test:
	.venv/bin/pytest -v

test-all:
	bash scripts/test_all.sh

test-live:
	bash scripts/test_all.sh --with-ollama

studio:
	.venv/bin/nanoai studio --workspace . --port 8765
