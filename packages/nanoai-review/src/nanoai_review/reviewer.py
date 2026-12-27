from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from nanoai_core import LLMClient, LLMConfig, Message, OpenAICompatibleClient
from nanoai_review.diff_parser import DiffFile, parse_unified_diff

Severity = Literal["high", "medium", "low"]
Category = Literal["security", "bug", "maintainability", "testing"]


class ReviewFinding(BaseModel):
    """A single actionable code review finding tied to a file and line."""

    path: str
    line: int
    severity: Severity
    category: Category
    message: str
    suggestion: str = ""


class ReviewReport(BaseModel):
    """Complete code review report produced by nanoai-review."""

    files_reviewed: int
    additions: int
    deletions: int
    findings: list[ReviewFinding] = Field(default_factory=list)
    llm_summary: str = ""

    def to_markdown(self) -> str:
        lines = [
            "## nanoAi Code Review",
            "",
            f"- **Files reviewed:** {self.files_reviewed} (+{self.additions} / -{self.deletions})",
            f"- **Findings:** {len(self.findings)}",
            "",
        ]
        if not self.findings:
            lines.append("No static security or bug findings detected in the diff.")
        else:
            lines.append("### Findings")
            for f in self.findings:
                loc = f"`{f.path}:{f.line}`" if f.line > 0 else f"`{f.path}`"
                lines.append(
                    f"- **[{f.severity.upper()} / {f.category}]** {loc}: {f.message}"
                    + (f" — *Suggestion:* {f.suggestion}" if f.suggestion else "")
                )
        if self.llm_summary:
            lines.extend(["", "### Deep Review Summary", self.llm_summary])
        return "\n".join(lines)


_STATIC_RULES: list[tuple[re.Pattern[str], Severity, Category, str, str]] = [
    (
        re.compile(
            r"""(?:api[_-]?key|secret|password|token)\s*=\s*['"][A-Za-z0-9_\-]{12,}['"]""", re.I
        ),
        "high",
        "security",
        "Possible hardcoded secret or credential detected.",
        (
            "Load secrets from environment variables or a secret manager "
            "instead of committing literals."
        ),
    ),
    (
        re.compile(r"\b(?:eval|exec)\s*\("),
        "high",
        "security",
        "Dynamic code execution via eval()/exec() detected.",
        "Replace with safe parsing (e.g. json.loads or ast.literal_eval).",
    ),
    (
        re.compile(r"subprocess\.\w+\([^)]*shell\s*=\s*True"),
        "medium",
        "security",
        "subprocess invoked with shell=True.",
        "Pass an argument list with shell=False unless shell expansion is strictly required.",
    ),
    (
        re.compile(r"dangerouslySetInnerHTML"),
        "high",
        "security",
        "dangerouslySetInnerHTML introduces XSS risk if input is untrusted.",
        "Sanitize HTML or render structured JSX elements instead.",
    ),
    (
        re.compile(r"^\s*except\s*:\s*$"),
        "medium",
        "bug",
        "Bare except catches SystemExit and KeyboardInterrupt.",
        "Catch specific exception types (e.g. except ValueError:).",
    ),
    (
        re.compile(r"\b(?:TODO|FIXME|XXX)\b"),
        "low",
        "maintainability",
        "Unresolved TODO/FIXME comment introduced in diff.",
        "Track follow-up work in an issue or resolve before merging.",
    ),
]


def _is_test_file(path: str) -> bool:
    lower = path.lower()
    return "test" in lower or lower.endswith("_spec.ts") or lower.endswith(".spec.ts")


def _scan_static_findings(diff_files: list[DiffFile]) -> list[ReviewFinding]:
    findings: list[ReviewFinding] = []
    touched_code = False
    touched_tests = False

    for df in diff_files:
        if _is_test_file(df.path):
            touched_tests = True
        elif df.path.endswith((".py", ".ts", ".tsx", ".js", ".go", ".rs", ".cpp", ".c")):
            touched_code = True

        for added in df.added_lines:
            for pattern, severity, category, message, suggestion in _STATIC_RULES:
                if pattern.search(added.content):
                    findings.append(
                        ReviewFinding(
                            path=df.path,
                            line=added.line_number,
                            severity=severity,
                            category=category,
                            message=message,
                            suggestion=suggestion,
                        )
                    )

    if touched_code and not touched_tests:
        findings.append(
            ReviewFinding(
                path="(diff)",
                line=0,
                severity="low",
                category="testing",
                message="Source files changed without corresponding test updates.",
                suggestion="Add or update unit tests covering the modified behavior.",
            )
        )
    return findings


def review_diff(diff_text: str, *, llm: LLMClient | None = None) -> ReviewReport:
    """Analyze a unified git diff using static checks and optional LLM review."""
    diff_files = parse_unified_diff(diff_text)
    findings = _scan_static_findings(diff_files)
    additions = sum(f.additions for f in diff_files)
    deletions = sum(f.deletions for f in diff_files)

    llm_summary = ""
    if llm is not None and diff_text.strip():
        prompt = (
            "Review the following git diff for subtle logic bugs, edge cases, security risks, "
            "and test gaps. Be concise and list concrete file/line suggestions.\n\n"
            f"```diff\n{diff_text[:12000]}\n```"
        )
        resp = llm.chat(
            [
                Message(
                    role="system",
                    content="You are nanoAi, a senior open-source code reviewer.",
                ),
                Message(role="user", content=prompt),
            ]
        )
        llm_summary = resp.content.strip()

    return ReviewReport(
        files_reviewed=len(diff_files),
        additions=additions,
        deletions=deletions,
        findings=findings,
        llm_summary=llm_summary,
    )


def review_workspace(
    repo_dir: Path,
    *,
    staged: bool = False,
    base_ref: str | None = None,
    use_llm: bool = False,
    llm: LLMClient | None = None,
) -> ReviewReport:
    """Compute git diff in repo_dir and run review_diff()."""
    cmd = ["git", "diff"]
    if staged:
        cmd.append("--cached")
    elif base_ref:
        cmd.append(f"{base_ref}...HEAD")

    completed = subprocess.run(
        cmd,
        cwd=repo_dir.resolve(),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "git diff failed")

    active_llm = llm
    if active_llm is None and use_llm:
        active_llm = OpenAICompatibleClient(LLMConfig.from_env(repo_dir / ".env"))

    return review_diff(completed.stdout, llm=active_llm)
