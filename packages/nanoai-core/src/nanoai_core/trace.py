from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class TraceLogger:
    """Appends structured JSONL events for a single coding agent run."""

    def __init__(self, trace_dir: Path, run_id: str) -> None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        self.path = trace_dir / f"{run_id}.jsonl"
        self.run_id = run_id

    def log(self, event_type: str, data: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "event": event_type,
            "data": data,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_trace(trace_path: Path) -> list[dict[str, Any]]:
    """Read all JSONL events recorded in a trace file."""
    events: list[dict[str, Any]] = []
    if not trace_path.is_file():
        return events
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            events.append(json.loads(text))
    return events
