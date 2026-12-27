from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

from nanoai_coder.checkpoint import GitCheckpoint
from nanoai_core import (
    Agent,
    AgentConfig,
    AgentResult,
    AgentStep,
    LLMClient,
    OpenAICompatibleClient,
    ToolRegistry,
    register_coding_tools,
)
from nanoai_index import CodebaseIndex, register_index_tools


class CodingAgent:
    """High-level autonomous software engineering agent combining core tools and codebase index."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        llm: LLMClient | None = None,
        config: AgentConfig | None = None,
        allow_write: bool = True,
        allow_shell: bool = True,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.config = config or AgentConfig.from_env(workspace_dir=self.workspace_dir)
        self.config.workspace_dir = self.workspace_dir
        self.llm: LLMClient = llm or OpenAICompatibleClient(self.config.llm)
        self.allow_write = allow_write
        self.allow_shell = allow_shell

        self.registry = ToolRegistry()
        register_coding_tools(
            self.registry,
            self.workspace_dir,
            allow_write=allow_write,
            allow_shell=allow_shell,
        )
        register_index_tools(self.registry, self.workspace_dir)
        self.agent = Agent(llm=self.llm, tools=self.registry, config=self.config)

    def _repo_context_prefix(self) -> str:
        idx = CodebaseIndex.build(self.workspace_dir)
        repo_map = idx.repo_map(max_files=40, max_symbols_per_file=8)
        return f"Current Repository Map:\n{repo_map}\n\n"

    def ask(
        self,
        question: str,
        *,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> AgentResult:
        """Answer a codebase question using read-only exploration and symbol search."""
        read_only_registry = ToolRegistry()
        register_coding_tools(
            read_only_registry,
            self.workspace_dir,
            allow_write=False,
            allow_shell=False,
        )
        register_index_tools(read_only_registry, self.workspace_dir)
        reader = Agent(llm=self.llm, tools=read_only_registry, config=self.config)
        prompt = (
            self._repo_context_prefix()
            + "Answer this question about the codebase accurately with file paths and "
            + f"line numbers:\n{question}"
        )
        return reader.run(prompt, on_step=on_step)

    def edit(
        self,
        instruction: str,
        *,
        verify_command: str | None = None,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> AgentResult:
        """Execute an autonomous code change with optional test verification."""
        _ = GitCheckpoint.capture(self.workspace_dir)
        verify_note = (
            f"\nAfter editing, run `{verify_command}` via run_command and fix any failures."
            if verify_command
            else ""
        )
        prompt = (
            self._repo_context_prefix()
            + f"Implement the following change cleanly and minimally:\n{instruction}{verify_note}"
        )
        return self.agent.run(prompt, on_step=on_step)

    def fix(
        self,
        test_command: str,
        *,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> AgentResult:
        """Run test_command; if it fails, autonomously diagnose, patch, and re-verify."""
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        initial = subprocess.run(
            test_command,
            shell=True,
            cwd=self.workspace_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if initial.returncode == 0:
            return AgentResult(
                run_id="already_passing",
                final_answer=(
                    f"Command `{test_command}` already passed (exit_code=0). No edits needed."
                ),
                stopped_reason="completed",
            )

        failure_log = (initial.stdout + "\n" + initial.stderr).strip()[-4000:]
        prompt = (
            self._repo_context_prefix()
            + f"The verification command `{test_command}` failed "
            + f"(exit code {initial.returncode}).\n"
            + f"Failure output:\n```\n{failure_log}\n```\n"
            + "Locate the root cause using search/read tools, apply a minimal fix with edit_file, "
            + f"and re-run `{test_command}` until it passes."
        )
        return self.agent.run(prompt, on_step=on_step)
