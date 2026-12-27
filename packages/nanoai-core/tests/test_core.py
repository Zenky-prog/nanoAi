from __future__ import annotations

import json
from pathlib import Path

import pytest

from nanoai_core import (
    Agent,
    AgentConfig,
    LLMResponse,
    MockLLMClient,
    TokenUsage,
    ToolCall,
    ToolRegistry,
    WorkspaceSandbox,
    read_trace,
    register_coding_tools,
)


def test_workspace_sandbox_rejects_escape(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    sandbox = WorkspaceSandbox(ws)
    with pytest.raises(PermissionError):
        sandbox.resolve("../outside.txt")

    link = ws / "sym.txt"
    link.symlink_to(outside)
    with pytest.raises(PermissionError):
        sandbox.resolve("sym.txt")


def test_coding_tools_edit_search_and_shell(tmp_path: Path) -> None:
    src = tmp_path / "calc.py"
    src.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")

    registry = ToolRegistry()
    register_coding_tools(registry, tmp_path)

    read_res = registry.execute(ToolCall(id="r1", name="read_file", arguments={"path": "calc.py"}))
    assert read_res.ok is True
    assert "   2:     return a - b" in read_res.output

    search_res = registry.execute(
        ToolCall(id="s1", name="search_code", arguments={"pattern": r"def add\(", "glob": "*.py"})
    )
    assert search_res.ok is True
    matches = json.loads(search_res.output)
    assert matches[0]["path"] == "calc.py"
    assert matches[0]["line"] == 1

    edit_res = registry.execute(
        ToolCall(
            id="e1",
            name="edit_file",
            arguments={
                "path": "calc.py",
                "old_text": "return a - b",
                "new_text": "return a + b",
            },
        )
    )
    assert edit_res.ok is True
    payload = json.loads(edit_res.output)
    assert "+    return a + b" in payload["diff"]

    cmd_res = registry.execute(
        ToolCall(
            id="c1",
            name="run_command",
            arguments={"command": 'python3 -c "import calc; assert calc.add(2, 3) == 5"'},
        )
    )
    assert cmd_res.ok is True
    assert json.loads(cmd_res.output)["exit_code"] == 0

    blocked = registry.execute(
        ToolCall(id="b1", name="run_command", arguments={"command": "rm -rf /"})
    )
    assert blocked.ok is False
    assert "Blocked" in blocked.output


def test_agent_loop_fixes_bug_and_writes_trace(tmp_path: Path) -> None:
    (tmp_path / "math_utils.py").write_text("def square(x: int) -> int:\n    return x + x\n")
    registry = ToolRegistry()
    register_coding_tools(registry, tmp_path)

    llm = MockLLMClient(
        [
            LLMResponse(
                content="Let me patch square() and test it.",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="edit_file",
                        arguments={
                            "path": "math_utils.py",
                            "old_text": "return x + x",
                            "new_text": "return x * x",
                        },
                    ),
                    ToolCall(
                        id="call_2",
                        name="run_command",
                        arguments={
                            "command": (
                                'python3 -c "import math_utils; assert math_utils.square(4) == 16"'
                            )
                        },
                    ),
                ],
                usage=TokenUsage(prompt_tokens=90, completion_tokens=40, total_tokens=130),
            ),
            LLMResponse(
                content="Fixed square() to multiply x * x and verified square(4) == 16.",
                usage=TokenUsage(prompt_tokens=140, completion_tokens=20, total_tokens=160),
            ),
        ]
    )

    agent = Agent(
        llm=llm,
        tools=registry,
        config=AgentConfig(workspace_dir=tmp_path, trace_dir=tmp_path / ".nanoai/traces"),
    )
    res = agent.run("Fix square() in math_utils.py")
    assert res.stopped_reason == "completed"
    assert res.trace_path is not None
    events = read_trace(res.trace_path)
    assert [e["event"] for e in events] == [
        "run_start",
        "llm_response",
        "tool_result",
        "tool_result",
        "llm_response",
        "run_end",
    ]
