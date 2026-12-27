from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any, Protocol

from agent_core.config import LLMConfig
from agent_core.models import LLMResponse, Message, TokenUsage, ToolCall


class LLMError(RuntimeError):
    """Raised when an LLM request fails or returns an invalid response."""


class LLMClient(Protocol):
    """Minimal protocol implemented by live and mock LLM clients."""

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    raise LLMError(f"Tool arguments must be a JSON object, got: {raw_args!r}")


class OpenAICompatibleClient:
    """Zero-dependency HTTP client for OpenAI-compatible /chat/completions APIs.

    Works with Ollama (/v1), vLLM, llama.cpp server, LiteLLM, Hugging Face Inference,
    and hosted OpenAI-compatible providers.
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        endpoint = f"{self.config.base_url.rstrip('/')}/chat/completions"
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": [m.to_openai_dict() for m in messages],
            "temperature": self.config.temperature,
        }
        if tools:
            body["tools"] = list(tools)
            body["tool_choice"] = "auto"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as resp:
                raw_payload = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMError(f"HTTP {exc.code} from {endpoint}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"Could not connect to LLM endpoint '{endpoint}': {exc.reason}") from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        payload = json.loads(raw_payload)
        choices = payload.get("choices")
        if not choices:
            raise LLMError(f"LLM response missing 'choices': {payload}")

        message = choices[0].get("message", {})
        content = message.get("content") or ""
        raw_tool_calls = message.get("tool_calls") or []
        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_tool_calls):
            fn = tc.get("function") or {}
            tool_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name", "")),
                    arguments=_parse_tool_arguments(fn.get("arguments", {})),
                )
            )

        raw_usage = payload.get("usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
            total_tokens=int(raw_usage.get("total_tokens", 0)),
        )
        return LLMResponse(
            content=str(content),
            tool_calls=tool_calls,
            usage=usage,
            model=str(payload.get("model") or self.config.model),
            latency_ms=round(latency_ms, 2),
        )


class MockLLMClient:
    """Deterministic scripted LLM client for unit tests, demos, and trace replay."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self.recorded_requests: list[list[Message]] = []

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        del tools
        self.recorded_requests.append(list(messages))
        if not self._responses:
            raise LLMError("MockLLMClient ran out of scripted responses.")
        return self._responses.pop(0)
