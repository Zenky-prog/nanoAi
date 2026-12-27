from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GitCheckpoint:
    """Lightweight git workspace guard supporting diff inspection and rollback."""

    repo_dir: Path
    is_git_repo: bool
    base_diff: str = ""

    @classmethod
    def capture(cls, repo_dir: Path) -> GitCheckpoint:
        root = repo_dir.resolve()
        probe = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            return cls(repo_dir=root, is_git_repo=False)

        diff = subprocess.run(
            ["git", "diff"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        return cls(repo_dir=root, is_git_repo=True, base_diff=diff)

    def current_diff(self) -> str:
        if not self.is_git_repo:
            return ""
        return subprocess.run(
            ["git", "diff"],
            cwd=self.repo_dir,
            capture_output=True,
            text=True,
            check=False,
        ).stdout

    def rollback_file(self, relative_path: str) -> bool:
        if not self.is_git_repo:
            return False
        res = subprocess.run(
            ["git", "checkout", "--", relative_path],
            cwd=self.repo_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        return res.returncode == 0
