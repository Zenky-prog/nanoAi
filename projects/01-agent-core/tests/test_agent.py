from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from agent_core.agent import Agent
from agent_core.builtin_tools import register_builtin_tools
from agent_core.config import AgentConfig, LLMConfig
from agent_core.llm import MockLLMClient, OpenAICompatibleClient
from agent_core.models import LLMResponse, Message, TokenUsage, ToolCall
from agent_core.tools import ToolRegistry


def test_agent_multistep_loop_and_trace(tmp_path: Path) -> None:
    (tmp_path / "info.txt").write_text("Project: nanoAi", encoding="utf-8")

    registry = ToolRegistry()
    register_builtin_tools(registry, tmp_path, allow_write=False)

    mock_llm = MockLLMClient(
        responses=[
            LLMResponse(
                content="Reading info.txt first.",
                tool_calls=[
                    ToolCall(id="call_1", name="read_file", arguments={"path": "info.txt"})
                ],
                usage=TokenUsage(prompt_tokens=50, completion_tokens=15, total_tokens=65),
            ),
            LLMResponse(
                content="The project name is nanoAi.",
                usage=TokenUsage(prompt_tokens=80, completion_tokens=12, total_tokens=92),
            ),
        ]
    )

    trace_dir = tmp_path / "traces"
    config = AgentConfig(workspace_dir=tmp_path, trace_dir=trace_dir, max_steps=5)
    agent = Agent(llm=mock_llm, tools=registry, config=config)

    result = agent.run("What is inside info.txt?")
    assert result.stopped_reason == "completed"
    assert result.final_answer == "The project name is nanoAi."
    assert len(result.steps) == 2
    assert result.total_usage.total_tokens == 157
    assert result.trace_path is not None
    assert result.trace_path.is_file()

    events = [
        json.loads(line)["event"]
        for line in result.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert events == ["run_start", "llm_response", "tool_result", "llm_response", "run_end"]

    # Ensure tool result was fed back into the second LLM request
    second_turn_messages = mock_llm.recorded_requests[1]
    assert any(msg.role == "tool" and "nanoAi" in msg.content for msg in second_turn_messages)


def test_agent_stops_at_max_steps(tmp_path: Path) -> None:
    registry = ToolRegistry()
    register_builtin_tools(registry, tmp_path, allow_write=False)

    endless_calls = [
        LLMResponse(
            content="",
            tool_calls=[ToolCall(id=f"c{i}", name="calculate", arguments={"expression": "1 + 1"})],
        )
        for i in range(3)
    ]
    agent = Agent(
        llm=MockLLMClient(endless_calls),
        tools=registry,
        config=AgentConfig(workspace_dir=tmp_path, max_steps=2),
    )

    result = agent.run("Keep calculating forever")
    assert result.stopped_reason == "max_steps"
    assert len(result.steps) == 2
    assert "max_steps (2)" in result.final_answer


def test_openai_compatible_client_parses_tool_calls(monkeypatch: Any) -> None:
    fake_api_response = {
        "model": "qwen2.5:7b",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Calling calculator.",
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "calculate",
                                "arguments": '{"expression": "2 + 2"}',
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    class _FakeHTTPResponse(io.BytesIO):
        def __enter__(self) -> _FakeHTTPResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _fake_urlopen(req: Any, timeout: float) -> _FakeHTTPResponse:
        assert req.full_url == "http://localhost:11434/v1/chat/completions"
        assert timeout == 30.0
        return _FakeHTTPResponse(json.dumps(fake_api_response).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    client = OpenAICompatibleClient(
        LLMConfig(base_url="http://localhost:11434/v1", model="qwen2.5:7b", timeout_seconds=30.0)
    )
    resp = client.chat([Message(role="user", content="What is 2 + 2?")])
    assert resp.model == "qwen2.5:7b"
    assert resp.usage.total_tokens == 15
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "calculate"
    assert resp.tool_calls[0].arguments == {"expression": "2 + 2"}
