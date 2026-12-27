from __future__ import annotations

from pathlib import Path
from typing import Any

from nanoai_coder.cli import main


def test_cli_demo_fixes_bug_offline(capsys: Any) -> None:
    code = main(["demo"])
    assert code == 0
    out = capsys.readouterr().out
    assert "ALL TESTS PASSED" in out
    assert "status=completed" in out


def test_cli_index_prints_repo_map(tmp_path: Path, capsys: Any) -> None:
    (tmp_path / "app.py").write_text("def start_server() -> None:\n    pass\n", encoding="utf-8")
    code = main(["index", str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "start_server" in out
    assert '"files_indexed": 1' in out
