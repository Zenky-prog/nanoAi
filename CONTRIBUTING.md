# Contributing to nanoAi

Thank you for your interest in contributing!

## Getting Started

1. Fork this repository and clone your fork.
2. Ensure Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) (or `pip`) are installed.
3. Install the project you are working on in editable mode:
   ```bash
   cd projects/01-agent-core
   uv pip install -e ".[dev]"
   ```

## Standards

- **Formatting & linting:** Run `ruff check .` and `ruff format --check .` before opening a pull request.
- **Type safety:** Keep public APIs fully typed and passing `mypy`.
- **Offline tests:** Every feature must include unit tests that run deterministically without requiring external API keys or a live LLM server (use `MockLLMClient` for agent loop tests).
- **Safe tools:** File and shell tools must enforce explicit workspace boundaries and timeouts.

## Pull Request Checklist

- [ ] Tests added/updated and passing via `pytest`
- [ ] Linting and type checks passing (`ruff`, `mypy`)
- [ ] Documentation / README updated where relevant
