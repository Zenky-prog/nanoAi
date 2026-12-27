from __future__ import annotations

import json
from pathlib import Path

from nanoai_bench import export_traces_to_sft_jsonl, pass_at_k, run_builtin_benchmarks


def test_pass_at_k_math() -> None:
    assert pass_at_k(5, 0, 1) == 0.0
    assert pass_at_k(5, 5, 1) == 1.0
    assert round(pass_at_k(4, 2, 1), 4) == 0.5
    assert pass_at_k(4, 2, 3) == 1.0


def test_builtin_offline_benchmarks_and_lora_export(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    summary = run_builtin_benchmarks(offline=True, trace_dir=trace_dir)
    assert len(summary.tasks) == 3
    assert summary.overall_pass_at_1 == 1.0
    md = summary.to_markdown()
    assert "py-discount-sign" in md
    assert "js-dedupe-preserve-order" in md
    assert "100.00%" in md

    sft_path = tmp_path / "dataset" / "nanoai_sft.jsonl"
    exported_count = export_traces_to_sft_jsonl(trace_dir, sft_path)
    assert exported_count == 3

    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["messages"][0]["role"] == "system"
    assert any(m["role"] == "tool" for m in rows[0]["messages"])
