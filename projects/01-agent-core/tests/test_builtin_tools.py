from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_core.builtin_tools import WorkspaceSandbox, register_builtin_tools, safe_eval_math
from agent_core.models import ToolCall
from agent_core.tools import ToolRegistry


def test_workspace_sandbox_blocks_traversal_and_symlink_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    sandbox = WorkspaceSandbox(workspace)
    assert sandbox.resolve("notes/todo.txt") == (workspace / "notes/todo.txt").resolve()

    with pytest.raises(PermissionError):
        sandbox.resolve("../secret.txt")

    link_path = workspace / "escape_link.txt"
    link_path.symlink_to(outside)
    with pytest.raises(PermissionError):
        sandbox.resolve("escape_link.txt")


def test_safe_eval_math() -> None:
    assert safe_eval_math("(18 * 42) + sqrt(81)") == 765.0
    assert safe_eval_math("-5 + max(2, 10) / 2") == 0.0

    with pytest.raises(ValueError):
        safe_eval_math("2 ** 100000")

    with pytest.raises(ValueError):
        safe_eval_math("__import__('os').system('echo hi')")

    with pytest.raises(ValueError):
        safe_eval_math("True + 1")


def test_builtin_workspace_tools(tmp_path: Path) -> None:
    registry = ToolRegistry()
    register_builtin_tools(registry, tmp_path, allow_write=True, allow_http=True)

    write_res = registry.execute(
        ToolCall(
            id="w1",
            name="write_file",
            arguments={"path": "sub/hello.txt", "content": "Hello open-source AI!"},
        )
    )
    assert write_res.ok is True
    assert json.loads(write_res.output)["path"] == "sub/hello.txt"

    list_res = registry.execute(ToolCall(id="l1", name="list_files", arguments={"path": "."}))
    assert list_res.ok is True
    assert json.loads(list_res.output) == ["sub/"]

    read_res = registry.execute(
        ToolCall(id="r1", name="read_file", arguments={"path": "sub/hello.txt", "max_chars": 5})
    )
    assert read_res.ok is True
    assert read_res.output.startswith("Hello")
    assert "truncated" in read_res.output

    calc_res = registry.execute(
        ToolCall(id="c1", name="calculate", arguments={"expression": "6 * 7"})
    )
    assert calc_res.ok is True
    assert calc_res.output == "42"

    bad_url = registry.execute(
        ToolCall(id="u1", name="fetch_url", arguments={"url": "file:///etc/passwd"})
    )
    assert bad_url.ok is False
    assert "Only http:// and https://" in bad_url.output
