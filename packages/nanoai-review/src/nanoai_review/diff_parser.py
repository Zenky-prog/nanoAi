from __future__ import annotations

import re

from pydantic import BaseModel, Field

_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class AddedLine(BaseModel):
    """A single line added in a unified git diff."""

    line_number: int
    content: str


class DiffFile(BaseModel):
    """Parsed unified diff metadata for a single file."""

    path: str
    additions: int = 0
    deletions: int = 0
    added_lines: list[AddedLine] = Field(default_factory=list)


def parse_unified_diff(diff_text: str) -> list[DiffFile]:
    """Parse git unified diff text into structured DiffFile records."""
    files: list[DiffFile] = []
    current: DiffFile | None = None
    new_line_no = 0

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            if current is not None:
                files.append(current)
            parts = raw_line.split(" b/", 1)
            path = parts[1].strip() if len(parts) == 2 else raw_line
            current = DiffFile(path=path)
            new_line_no = 0
            continue

        if current is None:
            continue

        if raw_line.startswith("+++ b/"):
            current.path = raw_line[6:].strip()
            continue

        hunk_match = _HUNK_HEADER_RE.match(raw_line)
        if hunk_match:
            new_line_no = int(hunk_match.group(1))
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            current.additions += 1
            current.added_lines.append(AddedLine(line_number=new_line_no, content=raw_line[1:]))
            new_line_no += 1
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            current.deletions += 1
        elif raw_line.startswith(" "):
            new_line_no += 1

    if current is not None:
        files.append(current)
    return files
