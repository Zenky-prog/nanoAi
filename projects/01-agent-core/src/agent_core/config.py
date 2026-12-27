from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful, helpful open-source AI assistant with access to tools. "
    "Use tools whenever you need real workspace information or exact calculations. "
    "When you have enough information, respond clearly and concisely."
)


def load_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a .env file without extra dependencies."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


class LLMConfig(BaseModel):
    """Configuration for any OpenAI-compatible chat completions server."""

    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:7b"
    api_key: str = "ollama"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> LLMConfig:
        file_env = load_dotenv_file(env_file) if env_file is not None else {}

        def _get(name: str, default: str) -> str:
            return os.environ.get(name, file_env.get(name, default))

        return cls(
            base_url=_get("AGENT_LLM_BASE_URL", "http://localhost:11434/v1"),
            model=_get("AGENT_LLM_MODEL", "qwen2.5:7b"),
            api_key=_get("AGENT_LLM_API_KEY", "ollama"),
            temperature=float(_get("AGENT_TEMPERATURE", "0.2")),
            timeout_seconds=float(_get("AGENT_TIMEOUT_SECONDS", "60.0")),
        )


class AgentConfig(BaseModel):
    """Runtime settings for an Agent instance."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_steps: int = Field(default=10, ge=1, le=50)
    workspace_dir: Path = Field(default_factory=Path.cwd)
    trace_dir: Path | None = None

    @classmethod
    def from_env(
        cls,
        workspace_dir: Path | None = None,
        env_file: Path | None = None,
        enable_trace: bool = True,
    ) -> AgentConfig:
        ws = (workspace_dir or Path.cwd()).resolve()
        resolved_env = env_file if env_file is not None else ws / ".env"
        file_env = load_dotenv_file(resolved_env)

        def _get(name: str, default: str) -> str:
            return os.environ.get(name, file_env.get(name, default))

        raw_trace_dir = _get("AGENT_TRACE_DIR", ".agent_traces")
        trace_path: Path | None = None
        if enable_trace and raw_trace_dir:
            candidate = Path(raw_trace_dir)
            trace_path = candidate if candidate.is_absolute() else ws / candidate

        return cls(
            llm=LLMConfig.from_env(env_file=resolved_env),
            max_steps=int(_get("AGENT_MAX_STEPS", "10")),
            workspace_dir=ws,
            trace_dir=trace_path,
        )
