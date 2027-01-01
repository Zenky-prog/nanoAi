from __future__ import annotations

from pathlib import Path
from typing import Any

from nanoai_core.tools import ToolRegistry
from nanoai_index.diagram import DiagramDirection, generate_block_diagram
from nanoai_index.indexer import CodebaseIndex


def register_index_tools(registry: ToolRegistry, workspace_dir: Path) -> ToolRegistry:
    """Register codebase intelligence tools backed by CodebaseIndex."""
    root = workspace_dir.resolve()

    def get_repo_map(max_files: int = 60, max_symbols_per_file: int = 10) -> str:
        """Build a compact multi-language Repo Map of files and symbols in the workspace."""
        idx = CodebaseIndex.build(root)
        return idx.repo_map(max_files=max_files, max_symbols_per_file=max_symbols_per_file)

    def get_block_diagram(
        format: str = "mermaid",
        direction: DiagramDirection = "LR",
        max_blocks: int = 20,
    ) -> str:
        """Generate an architecture block diagram (mermaid, ascii, or markdown) for the app."""
        idx = CodebaseIndex.build(root)
        diagram = generate_block_diagram(idx, max_blocks=max_blocks)
        if format == "ascii":
            return diagram.to_ascii()
        if format == "markdown":
            return diagram.to_markdown(direction=direction)
        return diagram.to_mermaid(direction=direction)

    def find_symbol(
        query: str,
        kind: str | None = None,
        language: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Find class, function, method, struct, trait, or interface definitions by name."""
        idx = CodebaseIndex.build(root)
        return [
            s.model_dump()
            for s in idx.find_symbols(query, kind=kind, language=language, limit=limit)
        ]

    def search_repo(query: str, top_k: int = 8) -> list[dict[str, Any]]:
        """Search the codebase using BM25 + symbol-boosted ranking."""
        idx = CodebaseIndex.build(root)
        return [h.model_dump() for h in idx.search(query, top_k=top_k)]

    def get_dependencies() -> dict[str, list[str]]:
        """Return the extracted file-to-imports dependency graph for the repository."""
        idx = CodebaseIndex.build(root)
        return idx.dependency_graph()

    registry.register(get_repo_map)
    registry.register(get_block_diagram)
    registry.register(find_symbol)
    registry.register(search_repo)
    registry.register(get_dependencies)
    return registry
