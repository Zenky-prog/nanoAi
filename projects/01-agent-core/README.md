# 01 — `agent-core`

A minimal, strictly typed Python **tool-calling agent loop** designed to work with any open-weights model served behind an OpenAI-compatible API (**Ollama**, **vLLM**, **llama.cpp**, **Hugging Face Inference**, etc.).

## Features

- **Zero-magic ReAct loop:** Clear `LLM → ToolCall → Observation → Final Answer` execution with configurable step limits and conversation memory.
- **Typed `@tool` registry:** Automatically derives OpenAI-compatible JSON Schemas and validates tool arguments with Pydantic v2.
- **Sandboxed built-in tools:** Workspace-confined `list_files`, `read_file`, `write_file`, safe AST `calculate`, and opt-in `fetch_url`.
- **JSONL trace logging:** Every run can record structured step/tool events for debugging and later replay in `05-agent-eval-kit`.
- **Offline testable:** Includes `MockLLMClient` and an offline `agent-core demo` command that runs without an LLM server.

## Quick Start

```bash
# From projects/01-agent-core
uv pip install -e ".[dev]"

# 1. Try the offline demo (no model server needed)
agent-core demo

# 2. Inspect registered tool schemas
agent-core tools

# 3. Run against a local Ollama model (e.g. qwen2.5:7b)
AGENT_LLM_MODEL=qwen2.5:7b agent-core run "List files here and calculate (18 * 42) + 7"

# 4. Interactive chat
agent-core chat
```

## Library Usage

```python
from pathlib import Path
from agent_core import Agent, AgentConfig, OpenAICompatibleClient, ToolRegistry, tool


@tool(description="Convert Celsius to Fahrenheit.")
def celsius_to_fahrenheit(celsius: float) -> float:
    return (celsius * 9.0 / 5.0) + 32.0


registry = ToolRegistry()
registry.register(celsius_to_fahrenheit)

config = AgentConfig.from_env(workspace_dir=Path.cwd())
agent = Agent(
    llm=OpenAICompatibleClient(config.llm),
    tools=registry,
    config=config,
)
result = agent.run("What is 25 degrees Celsius in Fahrenheit?")
print(result.final_answer)
```
