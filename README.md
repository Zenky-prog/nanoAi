# nanoAi — Open-Source Programming AI Platform

**nanoAi** is a modular, local-first, open-source **Software Engineering AI** suite in Python, purpose-built for open-weights coding models (**Qwen2.5-Coder**, **DeepSeek-Coder**, **CodeLlama**, **StarCoder** via Ollama, vLLM, or Hugging Face).

## System Block Diagram

```mermaid
flowchart LR
    CLI["nanoai-coder (CLI & Autonomous Agent)"] --> CORE["nanoai-core (Runtime, Tools, Traces)"]
    CLI --> INDEX["nanoai-index (Multi-Language Index & Diagrams)"]
    REVIEW["nanoai-review (Diff & Security Reviewer)"] --> CORE
    STUDIO["nanoai-studio (MCP Server & FastAPI UI)"] --> CORE
    STUDIO --> INDEX
    STUDIO --> REVIEW
    BENCH["nanoai-bench (pass@k Evals & LoRA Export)"] --> CORE
    BENCH --> CLI
```

## Architecture

```
nanoAi/
├── packages/
│   ├── nanoai-core/     # Agent runtime, coding/patch/git/shell tools, LLM clients, JSONL traces
│   ├── nanoai-index/    # Multi-language symbol indexer, Repo Map, BM25 search & Block Diagram generator
│   ├── nanoai-coder/    # Autonomous edit-test-fix coding agent & unified `nanoai` CLI
│   ├── nanoai-review/   # Git diff parser, static+LLM code reviewer & GitHub Actions PR bot
│   ├── nanoai-studio/   # JSON-RPC 2.0 MCP server for IDEs + FastAPI SSE API & local web dashboard
│   └── nanoai-bench/    # Multi-language pass@k benchmark harness & LoRA SFT/DPO dataset exporter
├── examples/            # GitHub Action workflow templates & LoRA fine-tuning recipes
├── docker-compose.yml   # Local Ollama runtime (default: qwen2.5-coder:7b)
└── .github/workflows/   # CI (ruff, mypy --strict, pytest)
```

## Packages

| # | Package | Focus | Highlights |
|---|---|---|---|
| 1 | [`nanoai-core`](./packages/nanoai-core) | Coding agent runtime | ReAct loop, typed `@tool` registry, line-numbered reader, surgical `edit_file`, regex `search_code`, sandboxed `run_command`, git tools, JSONL traces |
| 2 | [`nanoai-index`](./packages/nanoai-index) | Codebase intelligence | Python `ast` + TS/JS, Go, Rust, C++ symbol extractors, dependency graph, compact Repo Map, BM25 code search, **automatic application block diagrams** |
| 3 | [`nanoai-coder`](./packages/nanoai-coder) | Autonomous coding CLI & SDK | Plan → Search → Patch → Test → Self-Fix loop with git checkpoint & rollback (`nanoai ask`, `edit`, `fix`, `index`, `diagram`, `review`, `bench`, `mcp`, `studio`, `demo`) |
| 4 | [`nanoai-review`](./packages/nanoai-review) | Automated code review & PR bot | Unified diff parser, heuristic security/bug scanner, LLM review orchestrator, Markdown/JSON/GitHub PR comment output |
| 5 | [`nanoai-studio`](./packages/nanoai-studio) | IDE MCP server & Local Web UI | Standard stdio JSON-RPC 2.0 MCP server (VS Code, Cursor, Antigravity) + FastAPI server & interactive local Web Studio |
| 6 | [`nanoai-bench`](./packages/nanoai-bench) | Benchmarks & LoRA fine-tuning | Deterministic bug-fix & edit-apply `pass@k` benchmark runner, Markdown leaderboard, JSONL SFT/DPO trace exporter for LoRA/QLoRA |

## Quick Start

### 1. Start a local open-weights coding model (optional)

```bash
docker compose up -d ollama
docker compose exec ollama ollama pull qwen2.5-coder:7b
```

### 2. Try nanoAi offline (no LLM server required)

```bash
# Run the offline autonomous bug-fix demo
PYTHONPATH="$(echo packages/*/src | tr ' ' ':')" python3 -m nanoai_coder demo

# Build a multi-language Repo Map of this repository
PYTHONPATH="$(echo packages/*/src | tr ' ' ':')" python3 -m nanoai_coder index .

# Generate an architecture block diagram for any application (mermaid, ascii, markdown, or json)
PYTHONPATH="$(echo packages/*/src | tr ' ' ':')" python3 -m nanoai_coder diagram . --format ascii
PYTHONPATH="$(echo packages/*/src | tr ' ' ':')" python3 -m nanoai_coder diagram /path/to/any/app --format markdown --output ARCHITECTURE.md

# Run the offline pass@k coding benchmark suite
PYTHONPATH="$(echo packages/*/src | tr ' ' ':')" python3 -m nanoai_coder bench --offline
```

### 3. Install packages in editable mode

```bash
cp .env.example .env
uv pip install -e packages/nanoai-core \
               -e packages/nanoai-index \
               -e packages/nanoai-coder \
               -e packages/nanoai-review \
               -e packages/nanoai-studio \
               -e packages/nanoai-bench
```

## Development & Quality Checks

```bash
ruff check .
ruff format --check .
mypy packages/*/src
pytest -v
```

## License

Licensed under the [MIT License](./LICENSE).
