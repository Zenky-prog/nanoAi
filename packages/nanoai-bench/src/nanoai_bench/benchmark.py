from __future__ import annotations

import math
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from nanoai_coder import CodingAgent
from nanoai_core import (
    AgentConfig,
    LLMClient,
    LLMConfig,
    LLMResponse,
    MockLLMClient,
    OpenAICompatibleClient,
    TokenUsage,
    ToolCall,
)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


class BenchmarkTask(BaseModel):
    """Self-contained coding bug-fix benchmark task."""

    task_id: str
    language: str
    description: str
    files: dict[str, str]
    test_command: str
    reference_responses: list[LLMResponse] = Field(default_factory=list)


class TaskRunResult(BaseModel):
    """Benchmark outcome for one task."""

    task_id: str
    language: str
    attempts: int
    passes: int
    pass_at_1: float
    steps: int
    total_tokens: int


class BenchmarkSummary(BaseModel):
    """Aggregated pass@k benchmark summary across tasks."""

    model: str
    tasks: list[TaskRunResult] = Field(default_factory=list)
    overall_pass_at_1: float = 0.0

    def to_markdown(self) -> str:
        lines = [
            f"## nanoAi Coding Benchmark — `{self.model}`",
            "",
            "| Task | Language | Passed | pass@1 | Steps | Tokens |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for t in self.tasks:
            lines.append(
                f"| `{t.task_id}` | {t.language} | {t.passes}/{t.attempts} "
                f"| {t.pass_at_1:.2%} | {t.steps} | {t.total_tokens} |"
            )
        lines.extend(["", f"**Overall pass@1:** {self.overall_pass_at_1:.2%}"])
        return "\n".join(lines)


def builtin_tasks() -> list[BenchmarkTask]:
    """Return built-in multi-language coding tasks with offline reference solutions."""
    return [
        BenchmarkTask(
            task_id="py-discount-sign",
            language="python",
            description="Fix apply_discount so it subtracts percentage discounts.",
            files={
                "pricing.py": (
                    "def apply_discount(price: float, percent: float) -> float:\n"
                    "    return price + (price * percent / 100.0)\n"
                ),
                "test_pricing.py": (
                    "from pricing import apply_discount\n"
                    "assert apply_discount(200.0, 15.0) == 170.0\n"
                ),
            },
            test_command="python3 test_pricing.py",
            reference_responses=[
                LLMResponse(
                    content="Patching discount operator in pricing.py.",
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="edit_file",
                            arguments={
                                "path": "pricing.py",
                                "old_text": "return price + (price * percent / 100.0)",
                                "new_text": "return price - (price * percent / 100.0)",
                            },
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=110, completion_tokens=30, total_tokens=140),
                ),
                LLMResponse(
                    content="Fixed apply_discount in pricing.py.",
                    usage=TokenUsage(prompt_tokens=150, completion_tokens=12, total_tokens=162),
                ),
            ],
        ),
        BenchmarkTask(
            task_id="py-binary-search-bounds",
            language="python",
            description="Fix off-by-one loop condition in binary_search.",
            files={
                "search.py": (
                    "def binary_search(nums: list[int], target: int) -> int:\n"
                    "    lo, hi = 0, len(nums) - 1\n"
                    "    while lo < hi:\n"
                    "        mid = (lo + hi) // 2\n"
                    "        if nums[mid] == target:\n"
                    "            return mid\n"
                    "        if nums[mid] < target:\n"
                    "            lo = mid + 1\n"
                    "        else:\n"
                    "            hi = mid - 1\n"
                    "    return -1\n"
                ),
                "test_search.py": (
                    "from search import binary_search\n"
                    "assert binary_search([1, 3, 5, 7], 7) == 3\n"
                    "assert binary_search([42], 42) == 0\n"
                    "assert binary_search([1, 3, 5], 2) == -1\n"
                ),
            },
            test_command="python3 test_search.py",
            reference_responses=[
                LLMResponse(
                    content="Fixing while loop boundary lo <= hi.",
                    tool_calls=[
                        ToolCall(
                            id="t2",
                            name="edit_file",
                            arguments={
                                "path": "search.py",
                                "old_text": "while lo < hi:",
                                "new_text": "while lo <= hi:",
                            },
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=130, completion_tokens=28, total_tokens=158),
                ),
                LLMResponse(
                    content="Fixed off-by-one condition in binary_search.",
                    usage=TokenUsage(prompt_tokens=160, completion_tokens=14, total_tokens=174),
                ),
            ],
        ),
        BenchmarkTask(
            task_id="js-dedupe-preserve-order",
            language="javascript",
            description="Fix uniqueItems so it preserves insertion order and removes duplicates.",
            files={
                "dedupe.js": (
                    "function uniqueItems(items) {\n"
                    "  return items;\n"
                    "}\n"
                    "module.exports = { uniqueItems };\n"
                ),
                "test_dedupe.js": (
                    "const assert = require('assert');\n"
                    "const { uniqueItems } = require('./dedupe');\n"
                    "assert.deepStrictEqual(uniqueItems([3, 1, 3, 2, 1]), [3, 1, 2]);\n"
                ),
            },
            test_command="node test_dedupe.js",
            reference_responses=[
                LLMResponse(
                    content="Updating uniqueItems to deduplicate using Set.",
                    tool_calls=[
                        ToolCall(
                            id="t3",
                            name="edit_file",
                            arguments={
                                "path": "dedupe.js",
                                "old_text": "return items;",
                                "new_text": "return Array.from(new Set(items));",
                            },
                        )
                    ],
                    usage=TokenUsage(prompt_tokens=105, completion_tokens=26, total_tokens=131),
                ),
                LLMResponse(
                    content="Fixed uniqueItems using Array.from(new Set(items)).",
                    usage=TokenUsage(prompt_tokens=140, completion_tokens=15, total_tokens=155),
                ),
            ],
        ),
    ]


def run_benchmark_suite(
    tasks: list[BenchmarkTask],
    llm_factory: Callable[[BenchmarkTask], LLMClient],
    *,
    model_name: str,
    samples_per_task: int = 1,
    trace_dir: Path | None = None,
) -> BenchmarkSummary:
    """Execute coding benchmark tasks in isolated temp workspaces and compute pass@1."""
    results: list[TaskRunResult] = []
    for task in tasks:
        passes = 0
        total_steps = 0
        total_tokens = 0
        for _ in range(samples_per_task):
            with tempfile.TemporaryDirectory(prefix=f"nanoai_bench_{task.task_id}_") as tmp:
                ws = Path(tmp)
                for rel_path, content in task.files.items():
                    file_path = ws / rel_path
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                    file_path.write_text(content, encoding="utf-8")

                cfg = AgentConfig(workspace_dir=ws, trace_dir=trace_dir, max_steps=8)
                coder = CodingAgent(ws, llm=llm_factory(task), config=cfg)
                run_res = coder.fix(task.test_command)
                total_steps += len(run_res.steps)
                total_tokens += run_res.total_usage.total_tokens

                verify = subprocess.run(
                    task.test_command,
                    shell=True,
                    cwd=ws,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if verify.returncode == 0:
                    passes += 1

        results.append(
            TaskRunResult(
                task_id=task.task_id,
                language=task.language,
                attempts=samples_per_task,
                passes=passes,
                pass_at_1=pass_at_k(samples_per_task, passes, 1),
                steps=total_steps,
                total_tokens=total_tokens,
            )
        )

    overall = sum(r.pass_at_1 for r in results) / len(results) if results else 0.0
    return BenchmarkSummary(model=model_name, tasks=results, overall_pass_at_1=overall)


def run_builtin_benchmarks(
    *,
    offline: bool = True,
    trace_dir: Path | None = None,
) -> BenchmarkSummary:
    """Run built-in benchmarks either offline (reference mock) or against configured LLM."""
    tasks = builtin_tasks()
    if offline:
        return run_benchmark_suite(
            tasks,
            lambda task: MockLLMClient(task.reference_responses),
            model_name="nanoai-offline-reference",
            samples_per_task=1,
            trace_dir=trace_dir,
        )

    cfg = LLMConfig.from_env()
    return run_benchmark_suite(
        tasks,
        lambda _task: OpenAICompatibleClient(cfg),
        model_name=cfg.model,
        samples_per_task=1,
        trace_dir=trace_dir,
    )
