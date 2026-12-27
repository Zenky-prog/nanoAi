from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from agent_core.agent import Agent
from agent_core.builtin_tools import register_builtin_tools
from agent_core.config import AgentConfig
from agent_core.llm import LLMError, MockLLMClient, OpenAICompatibleClient
from agent_core.models import AgentStep, LLMResponse, TokenUsage, ToolCall
from agent_core.tools import ToolRegistry


def _print_step(step: AgentStep) -> None:
    print(f"[step {step.step_number}] latency={step.latency_ms:.1f}ms")
    for tc, tr in zip(step.tool_calls, step.tool_results, strict=True):
        status = "ok" if tr.ok else "err"
        preview = tr.output.replace("\n", " ")[:140]
        print(f"  -> tool {tc.name}({json.dumps(tc.arguments)}) [{status}]: {preview}")


def _build_registry(workspace: Path, *, allow_write: bool, allow_http: bool) -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(
        registry,
        workspace_dir=workspace,
        allow_write=allow_write,
        allow_http=allow_http,
    )
    return registry


def _cmd_tools(args: argparse.Namespace) -> int:
    registry = _build_registry(
        Path(args.workspace).resolve(),
        allow_write=not args.read_only,
        allow_http=args.allow_http,
    )
    print(json.dumps(registry.openai_schemas(), indent=2))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    registry = _build_registry(workspace, allow_write=False, allow_http=False)
    config = AgentConfig(
        workspace_dir=workspace,
        trace_dir=None if args.no_trace else workspace / ".agent_traces",
    )

    mock_llm = MockLLMClient(
        responses=[
            LLMResponse(
                content="Let me inspect the workspace and run the calculation.",
                tool_calls=[
                    ToolCall(id="call_1", name="list_files", arguments={"path": "."}),
                    ToolCall(
                        id="call_2",
                        name="calculate",
                        arguments={"expression": "(18 * 42) + sqrt(81)"},
                    ),
                ],
                usage=TokenUsage(prompt_tokens=120, completion_tokens=38, total_tokens=158),
                model="mock-qwen2.5",
                latency_ms=12.4,
            ),
            LLMResponse(
                content=(
                    "Offline demo complete! I listed the files in your workspace and computed "
                    "(18 * 42) + sqrt(81) = 765."
                ),
                usage=TokenUsage(prompt_tokens=195, completion_tokens=24, total_tokens=219),
                model="mock-qwen2.5",
                latency_ms=9.1,
            ),
        ]
    )

    agent = Agent(llm=mock_llm, tools=registry, config=config)
    result = agent.run(
        "List files in this workspace and calculate (18 * 42) + sqrt(81).",
        on_step=_print_step,
    )
    print(f"\nAnswer:\n{result.final_answer}")
    print(
        f"\nStats: steps={len(result.steps)} tokens={result.total_usage.total_tokens} "
        f"status={result.stopped_reason}"
    )
    if result.trace_path is not None:
        print(f"Trace: {result.trace_path}")
    return 0


def _build_live_agent(args: argparse.Namespace) -> Agent:
    workspace = Path(args.workspace).resolve()
    config = AgentConfig.from_env(
        workspace_dir=workspace,
        enable_trace=not args.no_trace,
    )
    if args.model:
        config.llm.model = args.model
    if args.base_url:
        config.llm.base_url = args.base_url
    if args.max_steps:
        config.max_steps = args.max_steps

    registry = _build_registry(
        workspace,
        allow_write=not args.read_only,
        allow_http=args.allow_http,
    )
    return Agent(llm=OpenAICompatibleClient(config.llm), tools=registry, config=config)


def _cmd_run(args: argparse.Namespace) -> int:
    agent = _build_live_agent(args)
    try:
        result = agent.run(args.prompt, on_step=_print_step)
    except LLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1

    print(f"\nAnswer:\n{result.final_answer}")
    print(
        f"\nStats: steps={len(result.steps)} tokens={result.total_usage.total_tokens} "
        f"status={result.stopped_reason}"
    )
    if result.trace_path is not None:
        print(f"Trace: {result.trace_path}")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    agent = _build_live_agent(args)
    print(
        f"agent-core interactive chat (model={agent.config.llm.model}, "
        f"workspace={agent.config.workspace_dir})"
    )
    print("Type /reset to clear memory or /exit to quit.\n")
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            return 0
        if user_input == "/reset":
            agent.reset()
            print("Conversation history cleared.\n")
            continue
        try:
            result = agent.run(user_input, on_step=_print_step)
        except LLMError as exc:
            print(f"LLM error: {exc}\n", file=sys.stderr)
            continue
        print(f"agent> {result.final_answer}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-core",
        description="Minimal open-source tool-calling AI agent CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def _add_common_flags(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--workspace", default=".", help="Workspace root for sandboxed file tools")
        sub.add_argument("--read-only", action="store_true", help="Disable write_file tool")
        sub.add_argument("--allow-http", action="store_true", help="Enable fetch_url tool")
        sub.add_argument("--no-trace", action="store_true", help="Disable JSONL trace logging")

    def _add_llm_flags(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--model", default=None, help="Override AGENT_LLM_MODEL")
        sub.add_argument("--base-url", default=None, help="Override AGENT_LLM_BASE_URL")
        sub.add_argument("--max-steps", type=int, default=None, help="Override AGENT_MAX_STEPS")

    p_demo = subparsers.add_parser("demo", help="Run an offline scripted tool-calling demo")
    _add_common_flags(p_demo)
    p_demo.set_defaults(handler=_cmd_demo)

    p_tools = subparsers.add_parser("tools", help="Print registered tool JSON schemas")
    _add_common_flags(p_tools)
    p_tools.set_defaults(handler=_cmd_tools)

    p_run = subparsers.add_parser("run", help="Run a single prompt against a configured LLM")
    p_run.add_argument("prompt", help="Task prompt for the agent")
    _add_common_flags(p_run)
    _add_llm_flags(p_run)
    p_run.set_defaults(handler=_cmd_run)

    p_chat = subparsers.add_parser("chat", help="Start an interactive multi-turn chat session")
    _add_common_flags(p_chat)
    _add_llm_flags(p_chat)
    p_chat.set_defaults(handler=_cmd_chat)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
