# nanoAi — Open-Source Python AI Agents & Automation Series

A progressive 5-project open-source series in **Python** for building reliable, local-first AI agents and automation workflows on top of open-weights models (**Ollama**, **vLLM**, **Hugging Face**, or any OpenAI-compatible API).

## Series Roadmap

| # | Project | Status | Description |
|---|---|---|---|
| 1 | [`01-agent-core`](./projects/01-agent-core) | Ready | Minimal tool-calling ReAct agent loop, typed `@tool` registry, sandboxed built-in tools, JSONL trace logging, and CLI |
| 2 | [`02-doc-research-agent`](./projects/02-doc-research-agent) | Planned | Autonomous local-docs & web research agent with citations |
| 3 | [`03-workflow-automator`](./projects/03-workflow-automator) | Planned | Event-driven automation engine (GitHub webhooks, cron schedules, durable SQLite checkpoints, approval gates) |
| 4 | [`04-multi-agent-studio`](./projects/04-multi-agent-studio) | Planned | Multi-agent orchestrator (Planner, Researcher, Coder, Reviewer) with Model Context Protocol (MCP) support |
| 5 | [`05-agent-eval-kit`](./projects/05-agent-eval-kit) | Planned | Trace replay, tool-calling benchmarks, prompt-injection guardrails, and GitHub Actions CI reports |

## Architecture

```
nanoAi/
├── projects/
│   ├── 01-agent-core/          # Core agent loop, tools, traces & CLI
│   ├── 02-doc-research-agent/  # Reuses agent-core for cited research
│   ├── 03-workflow-automator/  # Reuses agent-core for webhooks & cron
│   ├── 04-multi-agent-studio/  # Multi-agent orchestration + MCP
│   └── 05-agent-eval-kit/      # Benchmarks, replay & guardrails
├── docker-compose.yml          # Optional local Ollama runtime
├── .env.example                # OpenAI-compatible model endpoint config
└── .github/workflows/ci.yml    # Lint, type-check, and test CI
```

## Quick Start

### 1. Start a local open-weights model (optional)

```bash
docker compose up -d ollama
docker compose exec ollama ollama pull qwen2.5:7b
```

Or point `.env` at any OpenAI-compatible server (Ollama, vLLM, llama.cpp, LiteLLM, Hugging Face Inference, etc.).

### 2. Install and try Project 1 (`agent-core`)

```bash
cp .env.example .env
cd projects/01-agent-core
uv pip install -e ".[dev]"

# Run an offline scripted demo (no LLM server required)
agent-core demo

# Run against your configured model
agent-core run "List the files in the current workspace and summarize README.md"
```

## Development & Quality Checks

```bash
ruff check .
mypy projects/01-agent-core/src
pytest
```

## Contributing

Contributions, new tool plugins, and benchmark tasks are welcome! See [CONTRIBUTING.md](./CONTRIBUTING.md) for guidelines.

## License

Licensed under the [MIT License](./LICENSE).
