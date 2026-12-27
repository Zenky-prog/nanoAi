# `nanoai-core`

Core coding-agent runtime for **nanoAi**:

- OpenAI-compatible HTTP client (`OpenAICompatibleClient`) targeting local open-weights coding models (Ollama, vLLM, Hugging Face) plus deterministic `MockLLMClient`.
- Typed `@tool` registry exporting both **OpenAI function-calling** and **MCP** schemas.
- Workspace-sandboxed software engineering tools: line-numbered `read_file`, verified surgical `edit_file` (with unified diff output), regex `search_code`, `run_command` with safety checks and timeouts, `git_status`, and `git_diff`.
- Structured JSONL trace recording (`TraceLogger` & `read_trace`) consumed by `nanoai-studio` and `nanoai-bench`.
