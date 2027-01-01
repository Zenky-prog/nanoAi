from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from nanoai_coder.coder import CodingAgent
from nanoai_core import (
    AgentConfig,
    AgentStep,
    LLMError,
    LLMResponse,
    MockLLMClient,
    TokenUsage,
    ToolCall,
)
from nanoai_index import CodebaseIndex, generate_block_diagram


def _print_step(step: AgentStep) -> None:
    print(f"[step {step.step_number}] latency={step.latency_ms:.1f}ms")
    for tc, tr in zip(step.tool_calls, step.tool_results, strict=True):
        status = "ok" if tr.ok else "err"
        preview = tr.output.replace("\n", " ")[:140]
        print(f"  -> {tc.name}({json.dumps(tc.arguments)}) [{status}]: {preview}")


def _cmd_index(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    idx = CodebaseIndex.build(root)
    if args.search:
        hits = idx.search(args.search, top_k=args.top_k)
        print(json.dumps([h.model_dump() for h in hits], indent=2))
        return 0
    if args.symbol:
        syms = idx.find_symbols(args.symbol, language=args.language)
        print(json.dumps([s.model_dump() for s in syms], indent=2))
        return 0
    print(idx.repo_map(max_files=args.max_files))
    print("\nStats:", json.dumps(idx.stats()))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    del args
    with tempfile.TemporaryDirectory(prefix="nanoai_demo_") as tmp:
        ws = Path(tmp)
        (ws / "pricing.py").write_text(
            "def apply_discount(price: float, percent: float) -> float:\n"
            '    """Return price after subtracting percent discount."""\n'
            "    return price + (price * percent / 100.0)\n",
            encoding="utf-8",
        )
        (ws / "test_pricing.py").write_text(
            "from pricing import apply_discount\n\n"
            "assert apply_discount(100.0, 20.0) == 80.0, 'Expected 20% off 100 to be 80'\n"
            "print('ALL TESTS PASSED')\n",
            encoding="utf-8",
        )

        mock_llm = MockLLMClient(
            [
                LLMResponse(
                    content="Inspecting pricing.py to find the sign bug.",
                    tool_calls=[
                        ToolCall(id="c1", name="read_file", arguments={"path": "pricing.py"})
                    ],
                    usage=TokenUsage(prompt_tokens=180, completion_tokens=25, total_tokens=205),
                    latency_ms=11.2,
                ),
                LLMResponse(
                    content=(
                        "Found bug: apply_discount adds instead of subtracts. Patching and testing."
                    ),
                    tool_calls=[
                        ToolCall(
                            id="c2",
                            name="edit_file",
                            arguments={
                                "path": "pricing.py",
                                "old_text": "return price + (price * percent / 100.0)",
                                "new_text": "return price - (price * percent / 100.0)",
                            },
                        ),
                        ToolCall(
                            id="c3",
                            name="run_command",
                            arguments={"command": "python3 test_pricing.py"},
                        ),
                    ],
                    usage=TokenUsage(prompt_tokens=240, completion_tokens=55, total_tokens=295),
                    latency_ms=15.8,
                ),
                LLMResponse(
                    content=(
                        "Fixed apply_discount in pricing.py by subtracting the discount instead "
                        "of adding it. Re-ran `python3 test_pricing.py` and all tests passed."
                    ),
                    usage=TokenUsage(prompt_tokens=310, completion_tokens=32, total_tokens=342),
                    latency_ms=9.4,
                ),
            ]
        )

        config = AgentConfig(workspace_dir=ws, trace_dir=ws / ".nanoai/traces")
        coder = CodingAgent(ws, llm=mock_llm, config=config)
        result = coder.fix("python3 test_pricing.py", on_step=_print_step)
        print(f"\nAnswer:\n{result.final_answer}")
        print(
            f"\nStats: steps={len(result.steps)} tokens={result.total_usage.total_tokens} "
            f"status={result.stopped_reason}"
        )
    return 0


def _make_live_coder(args: argparse.Namespace) -> CodingAgent:
    ws = Path(args.workspace).resolve()
    config = AgentConfig.from_env(workspace_dir=ws, enable_trace=not args.no_trace)
    if args.model:
        config.llm.model = args.model
    if args.base_url:
        config.llm.base_url = args.base_url
    return CodingAgent(ws, config=config)


def _cmd_ask(args: argparse.Namespace) -> int:
    coder = _make_live_coder(args)
    try:
        result = coder.ask(args.question, on_step=_print_step)
    except LLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1
    print(f"\nAnswer:\n{result.final_answer}")
    return 0


def _cmd_edit(args: argparse.Namespace) -> int:
    coder = _make_live_coder(args)
    try:
        result = coder.edit(
            args.instruction,
            verify_command=args.verify,
            on_step=_print_step,
        )
    except LLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1
    print(f"\nAnswer:\n{result.final_answer}")
    return 0


def _cmd_fix(args: argparse.Namespace) -> int:
    coder = _make_live_coder(args)
    try:
        result = coder.fix(args.test_cmd, on_step=_print_step)
    except LLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1
    print(f"\nAnswer:\n{result.final_answer}")
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    from nanoai_review import review_workspace

    report = review_workspace(
        Path(args.workspace).resolve(),
        staged=args.staged,
        base_ref=args.base,
        use_llm=args.with_llm,
    )
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(report.to_markdown())
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from nanoai_bench import run_builtin_benchmarks

    summary = run_builtin_benchmarks(offline=args.offline)
    if args.json:
        print(summary.model_dump_json(indent=2))
    else:
        print(summary.to_markdown())
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from nanoai_studio.mcp_server import NanoAIMCPServer

    server = NanoAIMCPServer(Path(args.workspace).resolve())
    server.serve_stdio()
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    import uvicorn

    from nanoai_studio.app import create_app

    app = create_app(Path(args.workspace).resolve())
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_diagram(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    idx = CodebaseIndex.build(root)
    diagram = generate_block_diagram(idx, max_blocks=args.max_blocks)
    if args.format == "ascii":
        output = diagram.to_ascii()
    elif args.format == "json":
        output = diagram.model_dump_json(indent=2)
    elif args.format == "markdown":
        output = diagram.to_markdown(direction=args.direction)
    else:
        output = diagram.to_mermaid(direction=args.direction)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output + "\n", encoding="utf-8")
        print(f"Wrote block diagram ({args.format}) to {out_path}")
    else:
        print(output)
    return 0


def _cmd_code(args: argparse.Namespace) -> int:
    from nanoai_studio.code_generator import CodeGenerator, CodeOrderRequest

    gen = CodeGenerator(Path(args.workspace).resolve())
    res = gen.generate(
        CodeOrderRequest(
            request=args.request,
            language=args.language,
            model="offline-engine" if args.offline else args.model,
            base_url=args.base_url,
        )
    )
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(res.code, encoding="utf-8")
        print(f"Wrote {res.language} code to {out_path}")
    else:
        print(res.code, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nanoai",
        description="nanoAi — Open-Source Programming AI CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_live_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--workspace", default=".", help="Target repository directory")
        p.add_argument("--model", default=None, help="Override NANOAI_LLM_MODEL")
        p.add_argument("--base-url", default=None, help="Override NANOAI_LLM_BASE_URL")
        p.add_argument("--no-trace", action="store_true", help="Disable JSONL trace logging")

    p_code = sub.add_parser("code", help="Input a code request and get pure code output")
    p_code.add_argument("request", help="Plain-language request for code (Arabic or English)")
    p_code.add_argument(
        "--language",
        choices=("auto", "python", "typescript", "javascript", "go", "rust", "cpp", "sql", "html"),
        default="auto",
        help="Target programming language",
    )
    p_code.add_argument("--offline", action="store_true", help="Use offline generator directly")
    p_code.add_argument("--output", default=None, help="Optional output file path")
    _add_live_flags(p_code)
    p_code.set_defaults(handler=_cmd_code)

    p_demo = sub.add_parser("demo", help="Run an offline autonomous bug-fix demo")
    p_demo.set_defaults(handler=_cmd_demo)

    p_idx = sub.add_parser("index", help="Index a repository, print Repo Map, or search symbols")
    p_idx.add_argument("path", nargs="?", default=".", help="Repository path to index")
    p_idx.add_argument("--search", default=None, help="BM25 search query")
    p_idx.add_argument("--symbol", default=None, help="Find symbols matching name")
    p_idx.add_argument("--language", default=None, help="Filter symbols by language")
    p_idx.add_argument("--top-k", type=int, default=8, help="Number of search hits")
    p_idx.add_argument("--max-files", type=int, default=60, help="Max files in Repo Map")
    p_idx.set_defaults(handler=_cmd_index)

    p_diag = sub.add_parser(
        "diagram",
        help="Generate an architecture block diagram for any application",
    )
    p_diag.add_argument("path", nargs="?", default=".", help="Application repository path")
    p_diag.add_argument(
        "--format",
        choices=("mermaid", "ascii", "markdown", "json"),
        default="mermaid",
        help="Output diagram format",
    )
    p_diag.add_argument(
        "--direction",
        choices=("LR", "TD"),
        default="LR",
        help="Mermaid flowchart direction",
    )
    p_diag.add_argument("--max-blocks", type=int, default=20, help="Maximum architecture blocks")
    p_diag.add_argument("--output", default=None, help="Optional file path to save the diagram")
    p_diag.set_defaults(handler=_cmd_diagram)

    p_ask = sub.add_parser("ask", help="Ask a read-only question about the codebase")
    p_ask.add_argument("question", help="Codebase question")
    _add_live_flags(p_ask)
    p_ask.set_defaults(handler=_cmd_ask)

    p_edit = sub.add_parser("edit", help="Apply an autonomous code change")
    p_edit.add_argument("instruction", help="Change instruction")
    p_edit.add_argument("--verify", default=None, help="Test/lint command to verify edits")
    _add_live_flags(p_edit)
    p_edit.set_defaults(handler=_cmd_edit)

    p_fix = sub.add_parser("fix", help="Run a failing test command and autonomously fix it")
    p_fix.add_argument("--test-cmd", required=True, help="Test command to run and fix")
    _add_live_flags(p_fix)
    p_fix.set_defaults(handler=_cmd_fix)

    p_rev = sub.add_parser("review", help="Analyze git diff for bugs, security risks, and quality")
    p_rev.add_argument("--workspace", default=".", help="Git repository path")
    p_rev.add_argument("--staged", action="store_true", help="Review staged git diff")
    p_rev.add_argument("--base", default=None, help="Compare against base git ref (e.g. main)")
    p_rev.add_argument("--with-llm", action="store_true", help="Augment static findings with LLM")
    p_rev.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")
    p_rev.set_defaults(handler=_cmd_review)

    p_bench = sub.add_parser("bench", help="Run pass@k coding benchmark suite")
    p_bench.add_argument("--offline", action="store_true", help="Run offline reference benchmark")
    p_bench.add_argument("--json", action="store_true", help="Output JSON summary")
    p_bench.set_defaults(handler=_cmd_bench)

    p_mcp = sub.add_parser("mcp", help="Start stdio JSON-RPC 2.0 MCP server for IDEs")
    p_mcp.add_argument("--workspace", default=".", help="Repository path to expose")
    p_mcp.set_defaults(handler=_cmd_mcp)

    p_studio = sub.add_parser("studio", help="Start FastAPI + Local Web Studio server")
    p_studio.add_argument("--workspace", default=".", help="Repository path")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_studio.add_argument("--port", type=int, default=8765, help="Bind port")
    p_studio.set_defaults(handler=_cmd_studio)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
