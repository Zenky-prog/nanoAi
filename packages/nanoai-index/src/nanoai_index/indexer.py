from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from nanoai_index.models import FileIndex, SearchHit, SymbolInfo
from nanoai_index.parsers import detect_language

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

_CAMEL_SPLIT = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_code(text: str) -> list[str]:
    """Tokenize identifiers and code text, splitting camelCase and snake_case."""
    normalized = _CAMEL_SPLIT.sub(r"\1 \2", text).replace("_", " ").lower()
    return _TOKEN_RE.findall(normalized)


class CodebaseIndex:
    """Multi-language symbol index, Repo Map generator, and BM25 search engine."""

    def __init__(
        self,
        root_dir: Path,
        files: dict[str, FileIndex],
        raw_texts: dict[str, str],
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.files = files
        self._raw_texts = raw_texts
        self._doc_tokens: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._doc_freq: Counter[str] = Counter()

        for path, text in raw_texts.items():
            tokens = tokenize_code(path + " " + text)
            counts = Counter(tokens)
            self._doc_tokens[path] = counts
            self._doc_lengths[path] = len(tokens)
            for term in counts:
                self._doc_freq[term] += 1

        self._avg_doc_len = (
            sum(self._doc_lengths.values()) / len(self._doc_lengths) if self._doc_lengths else 1.0
        )

    @classmethod
    def build(cls, root_dir: Path, max_files: int = 1500) -> CodebaseIndex:
        root = root_dir.resolve()
        files: dict[str, FileIndex] = {}
        raw_texts: dict[str, str] = {}

        stack = [root]
        while stack and len(files) < max_files:
            current = stack.pop()
            if not current.is_dir():
                continue
            for child in sorted(current.iterdir(), reverse=True):
                if child.name in _IGNORED_DIRS:
                    continue
                if child.is_dir():
                    stack.append(child)
                    continue
                if not child.is_file():
                    continue
                language = detect_language(child)
                if language is None:
                    continue
                try:
                    resolved = child.resolve()
                    resolved.relative_to(root)
                    text = resolved.read_text(encoding="utf-8", errors="replace")
                except (ValueError, OSError):
                    continue
                rel = resolved.relative_to(root).as_posix()
                files[rel] = FileIndex.model_validate(
                    parse_file_safe(rel, text, language).model_dump()
                )
                raw_texts[rel] = text
                if len(files) >= max_files:
                    break

        return cls(root_dir=root, files=dict(sorted(files.items())), raw_texts=raw_texts)

    def stats(self) -> dict[str, object]:
        by_lang: Counter[str] = Counter()
        total_symbols = 0
        for file_idx in self.files.values():
            by_lang[file_idx.language] += 1
            total_symbols += len(file_idx.symbols)
        return {
            "root": str(self.root_dir),
            "files_indexed": len(self.files),
            "symbols_indexed": total_symbols,
            "languages": dict(sorted(by_lang.items())),
        }

    def repo_map(self, max_files: int = 80, max_symbols_per_file: int = 12) -> str:
        """Render a compact LLM-friendly Repo Map of files and key symbols."""
        lines: list[str] = [f"# Repo Map ({self.root_dir.name})"]
        for idx, file_info in enumerate(self.files.values()):
            if idx >= max_files:
                lines.append(f"... ({len(self.files) - max_files} more files)")
                break
            lines.append(f"- {file_info.path} [{file_info.language}, {file_info.line_count} lines]")
            for sym in file_info.symbols[:max_symbols_per_file]:
                prefix = f"{sym.parent}." if sym.parent else ""
                lines.append(f"    L{sym.line}: {sym.kind} {prefix}{sym.name}")
            if len(file_info.symbols) > max_symbols_per_file:
                remaining = len(file_info.symbols) - max_symbols_per_file
                lines.append(f"    ... (+{remaining} more symbols)")
        return "\n".join(lines)

    def find_symbols(
        self,
        query: str,
        *,
        kind: str | None = None,
        language: str | None = None,
        limit: int = 30,
    ) -> list[SymbolInfo]:
        """Find symbols whose name contains query (case-insensitive)."""
        needle = query.lower()
        results: list[SymbolInfo] = []
        for file_info in self.files.values():
            if language and file_info.language != language.lower():
                continue
            for sym in file_info.symbols:
                if kind and sym.kind != kind.lower():
                    continue
                if needle in sym.name.lower():
                    results.append(sym)
        results.sort(key=lambda s: (s.name.lower() != needle, len(s.name), s.path, s.line))
        return results[:limit]

    def search(self, query: str, top_k: int = 10) -> list[SearchHit]:
        """Rank files using BM25 plus symbol-name match boosting."""
        query_terms = tokenize_code(query)
        if not query_terms or not self.files:
            return []

        total_docs = len(self.files)
        k1 = 1.5
        b = 0.75
        hits: list[SearchHit] = []

        for path, file_info in self.files.items():
            counts = self._doc_tokens[path]
            doc_len = self._doc_lengths[path]
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                df = self._doc_freq[term]
                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (doc_len / self._avg_doc_len))
                score += idf * ((tf * (k1 + 1.0)) / denom)

            matched_symbols: list[str] = []
            for sym in file_info.symbols:
                sym_tokens = set(tokenize_code(sym.name))
                if sym_tokens.intersection(query_terms):
                    matched_symbols.append(f"{sym.name}:L{sym.line}")
                    score += 1.5

            if score > 0.0:
                snippet = _extract_snippet(self._raw_texts[path], query_terms)
                hits.append(
                    SearchHit(
                        path=path,
                        language=file_info.language,
                        score=round(score, 4),
                        matched_symbols=matched_symbols[:6],
                        snippet=snippet,
                    )
                )

        hits.sort(key=lambda h: (-h.score, h.path))
        return hits[:top_k]

    def dependency_graph(self) -> dict[str, list[str]]:
        """Return mapping from repository file path to its extracted imports."""
        return {path: list(info.imports) for path, info in self.files.items() if info.imports}


def parse_file_safe(rel_path: str, source: str, language: str) -> FileIndex:
    from nanoai_index.parsers import parse_file

    return parse_file(rel_path, source, language)


def _extract_snippet(text: str, query_terms: list[str]) -> str:
    term_set = set(query_terms)
    for line_no, line in enumerate(text.splitlines(), start=1):
        if term_set.intersection(tokenize_code(line)):
            return f"L{line_no}: {line.strip()[:160]}"
    return ""
