from __future__ import annotations

import json

from agent_core.models import ToolCall
from agent_core.tools import ToolRegistry, tool


def test_tool_decorator_and_schema() -> None:
    @tool(description="Add two integers.")
    def add(a: int, b: int = 1) -> int:
        return a + b

    schema = add.to_openai_tool()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "add"
    assert schema["function"]["description"] == "Add two integers."
    params = schema["function"]["parameters"]
    assert "a" in params["properties"]
    assert "b" in params["properties"]
    assert params["required"] == ["a"]


def test_registry_executes_and_validates() -> None:
    @tool
    def greet(name: str, excited: bool = False) -> dict[str, str]:
        """Return a greeting payload."""
        suffix = "!" if excited else "."
        return {"message": f"Hello, {name}{suffix}"}

    registry = ToolRegistry()
    registry.register(greet)

    ok_result = registry.execute(
        ToolCall(id="c1", name="greet", arguments={"name": "Ada", "excited": True})
    )
    assert ok_result.ok is True
    assert json.loads(ok_result.output) == {"message": "Hello, Ada!"}

    bad_args = registry.execute(ToolCall(id="c2", name="greet", arguments={}))
    assert bad_args.ok is False
    assert "Validation error" in bad_args.output

    missing = registry.execute(ToolCall(id="c3", name="nonexistent", arguments={}))
    assert missing.ok is False
    assert "unknown tool" in missing.output


def test_registry_catches_tool_exceptions() -> None:
    @tool
    def explode() -> str:
        """Always raise an error."""
        raise RuntimeError("boom")

    registry = ToolRegistry()
    registry.register(explode)

    result = registry.execute(ToolCall(id="c1", name="explode", arguments={}))
    assert result.ok is False
    assert "boom" in result.output
