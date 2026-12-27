from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nanoai_core import DEFAULT_CODING_SYSTEM_PROMPT, read_trace


def _trace_to_messages(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Convert raw nanoAi trace events into ChatML/OpenAI SFT message dicts."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": DEFAULT_CODING_SYSTEM_PROMPT}]
    completed = False

    for ev in events:
        ev_type = ev.get("event")
        data = ev.get("data") or {}
        if ev_type == "run_start":
            messages.append({"role": "user", "content": str(data.get("prompt", ""))})
        elif ev_type == "llm_response":
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": str(data.get("content", "")),
            }
            tool_calls = data.get("tool_calls") or []
            if tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(tc.get("arguments", {})),
                        },
                    }
                    for tc in tool_calls
                ]
            messages.append(msg)
        elif ev_type == "tool_result":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(data.get("tool_call_id", "")),
                    "name": str(data.get("name", "")),
                    "content": str(data.get("output", "")),
                }
            )
        elif ev_type == "run_end":
            completed = data.get("stopped_reason") == "completed"

    return messages, completed


def export_traces_to_sft_jsonl(
    trace_dir: Path,
    output_path: Path,
    *,
    only_completed: bool = True,
) -> int:
    """Export nanoAi JSONL traces into an SFT ChatML JSONL dataset for LoRA/QLoRA training."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exported = 0
    with output_path.open("w", encoding="utf-8") as out:
        for trace_file in sorted(trace_dir.glob("*.jsonl")):
            events = read_trace(trace_file)
            if not events:
                continue
            messages, completed = _trace_to_messages(events)
            if only_completed and not completed:
                continue
            if len(messages) < 3:
                continue
            record = {"run_id": trace_file.stem, "messages": messages}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported += 1
    return exported
