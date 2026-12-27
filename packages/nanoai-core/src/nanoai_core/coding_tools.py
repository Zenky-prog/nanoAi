from __future__ import annotations

import difflib
import fnmatch
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from nanoai_core.tools import ToolRegistry

_IGNORED_DIRS = {
    ".git",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    "target",
    ".nanoai",
}

_BLOCKED_COMMAND_PATTERNS = (
    re.compile(r"\brm\s+-rf\s+/"),
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bdd\s+if="),
    re.compile(r":\(\)\s*\{"),
    re.compile(r"\bshutdown\b|\breboot\b"),
)


class WorkspaceSandbox:
    """Enforces that all repository operations remain inside workspace_dir."""

    def __init__(self, workspace_dir: Path) -> None:
        self.root = workspace_dir.resolve()

    def resolve(self, relative_path: str) -> Path:
        candidate = (self.root / relative_path).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError(
                f"Access denied: '{relative_path}' escapes workspace '{self.root}'."
            ) from exc
        return candidate


def _iter_workspace_files(root: Path, start: Path, max_files: int = 2000) -> list[Path]:
    files: list[Path] = []
    stack = [start]
    while stack and len(files) < max_files:
        current = stack.pop()
        if not current.is_dir():
            files.append(current)
            continue
        children = sorted(current.iterdir(), reverse=True)
        for child in children:
            if child.name in _IGNORED_DIRS:
                continue
            if child.is_dir():
                stack.append(child)
            elif child.is_file():
                try:
                    child.resolve().relative_to(root)
                except ValueError:
                    continue
                files.append(child)
                if len(files) >= max_files:
                    break
    return sorted(files)


def register_coding_tools(
    registry: ToolRegistry,
    workspace_dir: Path,
    *,
    allow_write: bool = True,
    allow_shell: bool = True,
    safe_shell: bool = True,
) -> ToolRegistry:
    """Register software engineering tools onto a ToolRegistry."""
    sandbox = WorkspaceSandbox(workspace_dir)

    def list_files(path: str = ".", recursive: bool = False, max_entries: int = 150) -> list[str]:
        """List files and folders inside the repository workspace."""
        target = sandbox.resolve(path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: '{path}'")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: '{path}'")
        if recursive:
            return [
                p.relative_to(sandbox.root).as_posix()
                for p in _iter_workspace_files(sandbox.root, target, max_files=max_entries)
            ]
        entries: list[str] = []
        for child in sorted(target.iterdir()):
            if child.name in _IGNORED_DIRS:
                continue
            rel = child.relative_to(sandbox.root).as_posix()
            entries.append(f"{rel}/" if child.is_dir() else rel)
            if len(entries) >= max_entries:
                break
        return entries

    def read_file(path: str, start_line: int = 1, end_line: int = 250) -> str:
        """Read 1-indexed line-numbered source code from a file in the workspace."""
        target = sandbox.resolve(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: '{path}'")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, start_line)
        end = min(total, max(start, end_line))
        numbered = [f"{idx:>4}: {lines[idx - 1]}" for idx in range(start, end + 1)]
        header = f"# {target.relative_to(sandbox.root).as_posix()} (lines {start}-{end} of {total})"
        return header + "\n" + "\n".join(numbered)

    def write_file(path: str, content: str) -> dict[str, Any]:
        """Create or overwrite a source file inside the workspace."""
        target = sandbox.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "path": target.relative_to(sandbox.root).as_posix(),
            "bytes_written": len(content.encode("utf-8")),
        }

    def edit_file(
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        """Apply a verified surgical search-and-replace edit and return a unified diff."""
        target = sandbox.resolve(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: '{path}'")
        if not old_text:
            raise ValueError("old_text must be non-empty.")

        original = target.read_text(encoding="utf-8")
        count = original.count(old_text)
        if count == 0:
            raise ValueError(f"old_text was not found in '{path}'.")
        if count > 1 and not replace_all:
            raise ValueError(
                f"old_text matched {count} times in '{path}'. "
                "Provide more surrounding context or set replace_all=True."
            )

        updated = (
            original.replace(old_text, new_text)
            if replace_all
            else original.replace(old_text, new_text, 1)
        )
        target.write_text(updated, encoding="utf-8")
        rel = target.relative_to(sandbox.root).as_posix()
        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(),
                updated.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
            )
        )
        return {
            "path": rel,
            "replacements": count if replace_all else 1,
            "diff": "\n".join(diff_lines),
        }

    def search_code(
        pattern: str,
        path: str = ".",
        glob: str = "*",
        max_matches: int = 50,
    ) -> list[dict[str, Any]]:
        """Search workspace source files with a regular expression."""
        target = sandbox.resolve(path)
        regex = re.compile(pattern)
        matches: list[dict[str, Any]] = []
        for file_path in _iter_workspace_files(sandbox.root, target):
            rel = file_path.relative_to(sandbox.root).as_posix()
            if glob != "*" and not (
                fnmatch.fnmatch(file_path.name, glob) or fnmatch.fnmatch(rel, glob)
            ):
                continue
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append({"path": rel, "line": line_no, "text": line.strip()[:200]})
                    if len(matches) >= max_matches:
                        return matches
        return matches

    def run_command(command: str, timeout_seconds: float = 30.0) -> dict[str, Any]:
        """Run a build, test, or lint command inside the workspace directory."""
        if safe_shell:
            for blocked in _BLOCKED_COMMAND_PATTERNS:
                if blocked.search(command):
                    raise PermissionError(f"Blocked potentially destructive command: {command!r}")

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        completed = subprocess.run(
            command,
            shell=True,
            cwd=sandbox.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        stdout = completed.stdout[-8000:]
        stderr = completed.stderr[-4000:]
        return {
            "exit_code": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }

    def git_status() -> str:
        """Return short git status output for the workspace repository."""
        completed = subprocess.run(
            ["git", "status", "--short"],
            cwd=sandbox.root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "git status failed")
        return completed.stdout.strip() or "(clean working tree)"

    def git_diff(staged: bool = False, base_ref: str | None = None) -> str:
        """Return git unified diff for working tree, staged changes, or against a base ref."""
        cmd = ["git", "diff"]
        if staged:
            cmd.append("--cached")
        elif base_ref:
            cmd.append(f"{base_ref}...HEAD")
        completed = subprocess.run(
            cmd,
            cwd=sandbox.root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "git diff failed")
        return completed.stdout[:16000]

    registry.register(list_files)
    registry.register(read_file)
    registry.register(search_code)
    registry.register(git_status)
    registry.register(git_diff)
    if allow_write:
        registry.register(write_file)
        registry.register(edit_file)
    if allow_shell:
        registry.register(run_command)
    return registry
