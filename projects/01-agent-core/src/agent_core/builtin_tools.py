from __future__ import annotations

import ast
import math
import operator
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent_core.tools import ToolRegistry

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "pow": math.pow,
}

_MAX_EXPONENT = 1000.0


def safe_eval_math(expression: str) -> float:
    """Safely evaluate a numeric arithmetic expression using Python's AST."""
    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                raise ValueError("Boolean values are not allowed in math expressions.")
            return float(node.value)
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > _MAX_EXPONENT:
                    raise ValueError(f"Exponent {right} exceeds safe limit {_MAX_EXPONENT}.")
                return float(left**right)
            op_fn = _BINARY_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
            return float(op_fn(left, right))
        if isinstance(node, ast.UnaryOp):
            unary_fn = _UNARY_OPS.get(type(node.op))
            if unary_fn is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return float(unary_fn(_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCTIONS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Unsupported function: {node.func.id}")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in math expressions.")
            args = [_eval(arg) for arg in node.args]
            return float(fn(*args))
        raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")

    return _eval(tree)


class WorkspaceSandbox:
    """Enforces that file operations stay strictly inside workspace_dir."""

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


def register_builtin_tools(
    registry: ToolRegistry,
    workspace_dir: Path,
    *,
    allow_write: bool = True,
    allow_http: bool = False,
) -> ToolRegistry:
    """Register standard sandboxed workspace and utility tools onto a ToolRegistry."""
    sandbox = WorkspaceSandbox(workspace_dir)

    def list_files(path: str = ".", max_entries: int = 100) -> list[str]:
        """List files and subdirectories inside a workspace directory."""
        target = sandbox.resolve(path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: '{path}'")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: '{path}'")
        entries: list[str] = []
        for child in sorted(target.iterdir()):
            rel = child.relative_to(sandbox.root).as_posix()
            entries.append(f"{rel}/" if child.is_dir() else rel)
            if len(entries) >= max_entries:
                break
        return entries

    def read_file(path: str, max_chars: int = 8000) -> str:
        """Read UTF-8 text from a file inside the workspace."""
        target = sandbox.resolve(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: '{path}'")
        content = target.read_text(encoding="utf-8", errors="replace")
        if len(content) > max_chars:
            return content[:max_chars] + f"\n... [truncated at {max_chars} chars]"
        return content

    def write_file(path: str, content: str) -> dict[str, Any]:
        """Write UTF-8 text to a file inside the workspace (creates parent dirs)."""
        target = sandbox.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "path": target.relative_to(sandbox.root).as_posix(),
            "bytes_written": len(content.encode("utf-8")),
        }

    def calculate(expression: str) -> str:
        """Evaluate a safe arithmetic expression (e.g. '(18 * 42) + sqrt(81)')."""
        result = safe_eval_math(expression)
        if result.is_integer():
            return str(int(result))
        return f"{result:.10g}"

    def fetch_url(url: str, max_chars: int = 4000, timeout_seconds: float = 15.0) -> str:
        """Fetch text content from an HTTP or HTTPS URL."""
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError("Only http:// and https:// URLs are allowed.")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "agent-core/0.1 (+https://github.com)"},
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw: bytes = resp.read(max_chars * 2)
            text = raw.decode("utf-8", errors="replace")
            if len(text) > max_chars:
                return text[:max_chars] + f"\n... [truncated at {max_chars} chars]"
            return text

    registry.register(list_files)
    registry.register(read_file)
    registry.register(calculate)
    if allow_write:
        registry.register(write_file)
    if allow_http:
        registry.register(fetch_url)
    return registry
