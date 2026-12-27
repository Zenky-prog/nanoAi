from __future__ import annotations

import ast
import re
from pathlib import Path

from nanoai_index.models import FileIndex, SymbolInfo

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".c": "cpp",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
}


def detect_language(path: Path) -> str | None:
    """Return canonical language identifier for supported source file extensions."""
    return EXTENSION_TO_LANGUAGE.get(path.suffix.lower())


def _parse_python(rel_path: str, source: str) -> FileIndex:
    lines = source.splitlines()
    symbols: list[SymbolInfo] = []
    imports: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return FileIndex(path=rel_path, language="python", line_count=len(lines))

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
        elif isinstance(node, ast.ClassDef):
            sig = f"class {node.name}"
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="class",
                    path=rel_path,
                    line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=sig,
                    language="python",
                )
            )
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in item.args.args]
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    symbols.append(
                        SymbolInfo(
                            name=item.name,
                            kind="method",
                            path=rel_path,
                            line=item.lineno,
                            end_line=item.end_lineno or item.lineno,
                            signature=f"{prefix} {item.name}({', '.join(args)})",
                            language="python",
                            parent=node.name,
                        )
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="function",
                    path=rel_path,
                    line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    signature=f"{prefix} {node.name}({', '.join(args)})",
                    language="python",
                )
            )

    return FileIndex(
        path=rel_path,
        language="python",
        line_count=len(lines),
        symbols=symbols,
        imports=sorted(set(imports)),
    )


_TS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("class", re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_]\w*)")),
    ("interface", re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_]\w*)")),
    ("type", re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_]\w*)\s*=")),
    (
        "function",
        re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)"),
    ),
    (
        "function",
        re.compile(
            r"^\s*(?:export\s+)?const\s+([A-Za-z_]\w*)\s*=\s*(?:async\s+)?\([^)]*\)\s*(?::[^=]+)?=>"
        ),
    ),
]
_TS_IMPORT_RE = re.compile(r"""^\s*import\s+.*?\s+from\s+['"]([^'"]+)['"]""")

_GO_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("struct", re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+struct\b")),
    ("interface", re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+interface\b")),
    ("method", re.compile(r"^\s*func\s+\([^)]+\)\s+([A-Za-z_]\w*)\s*\(")),
    ("function", re.compile(r"^\s*func\s+([A-Za-z_]\w*)\s*\(")),
]
_GO_IMPORT_RE = re.compile(r'^\s*(?:import\s+)?(?:\w+\s+)?"([^"]+)"')

_RUST_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("struct", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_]\w*)")),
    ("enum", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_]\w*)")),
    ("trait", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([A-Za-z_]\w*)")),
    ("impl", re.compile(r"^\s*impl(?:<[^>]+>)?\s+(?:[A-Za-z_]\w*\s+for\s+)?([A-Za-z_]\w*)")),
    ("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)")),
]
_RUST_IMPORT_RE = re.compile(r"^\s*use\s+([^;]+);")

_CPP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("namespace", re.compile(r"^\s*namespace\s+([A-Za-z_]\w*)")),
    ("class", re.compile(r"^\s*class\s+([A-Za-z_]\w*)")),
    ("struct", re.compile(r"^\s*struct\s+([A-Za-z_]\w*)")),
    (
        "function",
        re.compile(
            r"^(?:[A-Za-z_][\w:<>*&\s]+?)\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)\s*\([^;]*\)\s*(?:const\s*)?\{"
        ),
    ),
]
_CPP_IMPORT_RE = re.compile(r'^\s*#include\s+[<"]([^>"]+)[>"]')


def _parse_regex_language(
    rel_path: str,
    source: str,
    language: str,
    patterns: list[tuple[str, re.Pattern[str]]],
    import_re: re.Pattern[str],
) -> FileIndex:
    lines = source.splitlines()
    symbols: list[SymbolInfo] = []
    imports: list[str] = []

    for line_no, line in enumerate(lines, start=1):
        imp_match = import_re.match(line)
        if imp_match:
            imports.append(imp_match.group(1).strip())
            continue
        for kind, regex in patterns:
            match = regex.match(line)
            if match:
                name = match.group(1)
                if language == "cpp" and name in {"if", "for", "while", "switch", "catch"}:
                    break
                symbols.append(
                    SymbolInfo(
                        name=name,
                        kind=kind,
                        path=rel_path,
                        line=line_no,
                        end_line=line_no,
                        signature=line.strip()[:120],
                        language=language,
                    )
                )
                break

    return FileIndex(
        path=rel_path,
        language=language,
        line_count=len(lines),
        symbols=symbols,
        imports=sorted(set(imports)),
    )


def parse_file(rel_path: str, source: str, language: str) -> FileIndex:
    """Parse a source file into symbols and imports using its language adapter."""
    if language == "python":
        return _parse_python(rel_path, source)
    if language in ("typescript", "javascript"):
        return _parse_regex_language(rel_path, source, language, _TS_PATTERNS, _TS_IMPORT_RE)
    if language == "go":
        return _parse_regex_language(rel_path, source, language, _GO_PATTERNS, _GO_IMPORT_RE)
    if language == "rust":
        return _parse_regex_language(rel_path, source, language, _RUST_PATTERNS, _RUST_IMPORT_RE)
    if language == "cpp":
        return _parse_regex_language(rel_path, source, language, _CPP_PATTERNS, _CPP_IMPORT_RE)
    return FileIndex(path=rel_path, language=language, line_count=len(source.splitlines()))
