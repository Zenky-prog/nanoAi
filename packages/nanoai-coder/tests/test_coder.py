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


def test_cli_diagram_outputs_mermaid_and_file(tmp_path: Path, capsys: Any) -> None:
    (tmp_path / "src" / "core").mkdir(parents=True)
    (tmp_path / "src" / "web").mkdir(parents=True)
    (tmp_path / "src" / "core" / "db.py").write_text("def connect() -> None:\n    pass\n")
    (tmp_path / "src" / "web" / "app.py").write_text(
        "from core import db\ndef run() -> None:\n    db.connect()\n"
    )

    code = main(["diagram", str(tmp_path), "--format", "ascii"])
    assert code == 0
    out = capsys.readouterr().out
    assert "web" in out and "core" in out

    out_md = tmp_path / "ARCH.md"
    code_md = main(["diagram", str(tmp_path), "--format", "markdown", "--output", str(out_md)])
    assert code_md == 0
    assert "flowchart LR" in out_md.read_text(encoding="utf-8")
