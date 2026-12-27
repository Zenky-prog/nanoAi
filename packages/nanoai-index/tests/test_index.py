from __future__ import annotations

from pathlib import Path

from nanoai_index import CodebaseIndex


def test_multilanguage_indexing_and_search(tmp_path: Path) -> None:
    (tmp_path / "service.py").write_text(
        "import json\n\n"
        "class BillingService:\n"
        "    def calculate_invoice(self, amount: int) -> int:\n"
        "        return amount\n",
        encoding="utf-8",
    )
    (tmp_path / "client.ts").write_text(
        "import { api } from './http';\n\n"
        "export interface UserProfile { id: string }\n"
        "export async function fetchUserProfile(id: string) { return api(id); }\n",
        encoding="utf-8",
    )
    (tmp_path / "worker.go").write_text(
        'package main\n\nimport "fmt"\n\n'
        "type JobRunner struct{}\n"
        'func (j *JobRunner) RunBatch() { fmt.Println("ok") }\n',
        encoding="utf-8",
    )
    (tmp_path / "engine.rs").write_text(
        "use std::collections::HashMap;\n\n"
        "pub struct TokenCache {}\n"
        "pub fn invalidate_cache() {}\n",
        encoding="utf-8",
    )
    (tmp_path / "parser.cpp").write_text(
        "#include <string>\n\n"
        "class Lexer {};\n"
        "int parse_tokens(const std::string& src) { return 0; }\n",
        encoding="utf-8",
    )

    idx = CodebaseIndex.build(tmp_path)
    stats = idx.stats()
    assert stats["files_indexed"] == 5
    assert stats["languages"] == {
        "cpp": 1,
        "go": 1,
        "python": 1,
        "rust": 1,
        "typescript": 1,
    }

    py_syms = idx.find_symbols("calculate_invoice")
    assert len(py_syms) == 1
    assert py_syms[0].parent == "BillingService"

    ts_syms = idx.find_symbols("UserProfile", language="typescript")
    assert {s.name for s in ts_syms} == {"UserProfile", "fetchUserProfile"}

    go_syms = idx.find_symbols("RunBatch", language="go")
    assert len(go_syms) == 1 and go_syms[0].kind == "method"

    rs_syms = idx.find_symbols("TokenCache", language="rust")
    assert len(rs_syms) == 1 and rs_syms[0].kind == "struct"

    cpp_syms = idx.find_symbols("parse_tokens", language="cpp")
    assert len(cpp_syms) == 1 and cpp_syms[0].kind == "function"

    hits = idx.search("invoice billing")
    assert hits and hits[0].path == "service.py"

    repo_map = idx.repo_map()
    assert "BillingService.calculate_invoice" in repo_map
    assert "fetchUserProfile" in repo_map

    deps = idx.dependency_graph()
    assert "json" in deps["service.py"]
    assert "./http" in deps["client.ts"]
