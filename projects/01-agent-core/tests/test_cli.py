from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_core.cli import main


def test_cli_tools_command(tmp_path: Path, capsys: Any) -> None:
    exit_code = main(["tools", "--workspace", str(tmp_path), "--read-only"])
    assert exit_code == 0
    schemas = json.loads(capsys.readouterr().out)
    names = {item["function"]["name"] for item in schemas}
    assert names == {"list_files", "read_file", "calculate"}


def test_cli_demo_command(tmp_path: Path, capsys: Any) -> None:
    (tmp_path / "sample.md").write_text("# Sample", encoding="utf-8")
    exit_code = main(["demo", "--workspace", str(tmp_path)])
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "765" in stdout
    assert "status=completed" in stdout
    traces = list((tmp_path / ".agent_traces").glob("*.jsonl"))
    assert len(traces) == 1
