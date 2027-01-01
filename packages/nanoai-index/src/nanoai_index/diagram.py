from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from nanoai_index.indexer import CodebaseIndex
from nanoai_index.models import FileIndex

DiagramDirection = Literal["LR", "TD"]


class BlockNode(BaseModel):
    """A logical application module/component block in a block diagram."""

    id: str
    label: str
    path_prefix: str
    primary_language: str
    file_count: int
    symbol_count: int
    key_symbols: list[str] = Field(default_factory=list)


class BlockEdge(BaseModel):
    """A directed dependency relationship between two application blocks."""

    source: str
    target: str
    weight: int = 1
    imports: list[str] = Field(default_factory=list)


class BlockDiagram(BaseModel):
    """Structured architecture block diagram generated for any indexed application."""

    app_name: str
    nodes: list[BlockNode] = Field(default_factory=list)
    edges: list[BlockEdge] = Field(default_factory=list)
    languages: dict[str, int] = Field(default_factory=dict)

    def to_mermaid(self, direction: DiagramDirection = "LR") -> str:
        """Render the block diagram as a valid Mermaid flowchart."""
        lines = [f"flowchart {direction}"]
        if not self.nodes:
            lines.append(f'    empty["{self.app_name} (no supported source files found)"]')
            return "\n".join(lines)

        for node in self.nodes:
            summary = f"{node.file_count} files, {node.symbol_count} symbols"
            symbols_hint = f" | {', '.join(node.key_symbols[:3])}" if node.key_symbols else ""
            safe_label = f"{node.label} ({node.primary_language}: {summary}{symbols_hint})".replace(
                '"', "'"
            )
            lines.append(f'    {node.id}["{safe_label}"]')

        if self.edges:
            lines.append("")
            for edge in self.edges:
                if edge.weight > 1:
                    lines.append(f"    {edge.source} -->|{edge.weight} refs| {edge.target}")
                else:
                    lines.append(f"    {edge.source} --> {edge.target}")

        return "\n".join(lines)

    def to_ascii(self) -> str:
        """Render a clean terminal-friendly ASCII block diagram."""
        lines = [f"=== Block Diagram: {self.app_name} ===", ""]
        if not self.nodes:
            lines.append("(no supported source files found)")
            return "\n".join(lines)

        edges_by_source: dict[str, list[BlockEdge]] = defaultdict(list)
        label_by_id = {n.id: n.label for n in self.nodes}
        for edge in self.edges:
            edges_by_source[edge.source].append(edge)

        for node in self.nodes:
            title = f" {node.label} [{node.primary_language}] "
            meta = f" {node.file_count} files · {node.symbol_count} symbols "
            syms = f" key: {', '.join(node.key_symbols[:4])} " if node.key_symbols else ""
            width = max(len(title), len(meta), len(syms), 28)
            border = "+" + "-" * width + "+"
            lines.append(border)
            lines.append("|" + title.ljust(width) + "|")
            lines.append("|" + meta.ljust(width) + "|")
            if syms:
                lines.append("|" + syms.ljust(width) + "|")
            lines.append(border)
            outgoing = edges_by_source.get(node.id, [])
            for edge in outgoing:
                target_label = label_by_id.get(edge.target, edge.target)
                lines.append(
                    f"   └──> {target_label} ({edge.weight} ref{'s' if edge.weight != 1 else ''})"
                )
            lines.append("")

        return "\n".join(lines).rstrip()

    def to_markdown(self, direction: DiagramDirection = "LR") -> str:
        """Render a complete Markdown architecture overview with Mermaid diagram."""
        lang_summary = ", ".join(f"{k}: {v}" for k, v in sorted(self.languages.items())) or "none"
        lines = [
            f"# {self.app_name} — Application Block Diagram",
            "",
            f"- **Blocks:** {len(self.nodes)}",
            f"- **Dependencies:** {len(self.edges)}",
            f"- **Languages:** {lang_summary}",
            "",
            "```mermaid",
            self.to_mermaid(direction=direction),
            "```",
        ]
        return "\n".join(lines)


def _sanitize_node_id(name: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_") or "block"
    if base[0].isdigit():
        base = f"b_{base}"
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _block_key_for_path(rel_path: str) -> str:
    """Infer a logical architecture block name from a repository-relative file path."""
    parts = Path(rel_path).parts
    if len(parts) <= 1:
        return Path(rel_path).stem or "root"

    container_dirs = {"packages", "apps", "services", "modules", "src", "lib", "internal", "cmd"}
    if parts[0] in container_dirs and len(parts) >= 3:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def _candidate_import_tokens(block_key: str, files: list[FileIndex]) -> set[str]:
    """Build normalized package/directory identifiers that represent this block."""
    tokens: set[str] = set()
    leaf = Path(block_key).name
    for raw in (block_key, leaf):
        norm = raw.lower().replace("-", "_")
        if len(norm) >= 2:
            tokens.add(norm)
            tokens.add(raw.lower())
    for f in files:
        parts = [p.lower().replace("-", "_") for p in Path(f.path).parts[:-1]]
        if "src" in parts:
            src_idx = parts.index("src")
            if src_idx + 1 < len(parts):
                tokens.add(parts[src_idx + 1])
        if len(Path(f.path).parts) == 1:
            stem = Path(f.path).stem.lower()
            if stem not in {"__init__", "__main__", "index", "main"} and len(stem) >= 3:
                tokens.add(stem)
    return tokens


def _import_matches_block(import_name: str, target_tokens: set[str]) -> bool:
    cleaned = import_name.strip().lower()
    if not cleaned:
        return False
    is_relative = cleaned.startswith(".")
    trimmed = cleaned.lstrip("./")
    segments = [seg.replace("-", "_") for seg in re.split(r"[./:\\]+", trimmed) if seg]
    if not segments:
        return False
    if is_relative:
        return any(seg in target_tokens for seg in segments)
    return segments[0] in target_tokens


def generate_block_diagram(index: CodebaseIndex, *, max_blocks: int = 20) -> BlockDiagram:
    """Generate a high-level architecture BlockDiagram for any indexed application."""
    grouped: dict[str, list[FileIndex]] = defaultdict(list)
    languages: Counter[str] = Counter()

    for file_info in index.files.values():
        languages[file_info.language] += 1
        grouped[_block_key_for_path(file_info.path)].append(file_info)

    # Sort blocks by size (most files/symbols first), capped to max_blocks
    sorted_groups = sorted(
        grouped.items(),
        key=lambda item: (-len(item[1]), -sum(len(f.symbols) for f in item[1]), item[0]),
    )[:max_blocks]
    sorted_groups.sort(key=lambda item: item[0])

    used_ids: set[str] = set()
    nodes: list[BlockNode] = []
    block_ids: dict[str, str] = {}
    block_tokens: dict[str, set[str]] = {}

    for block_key, files in sorted_groups:
        node_id = _sanitize_node_id(Path(block_key).name, used_ids)
        block_ids[block_key] = node_id
        block_tokens[block_key] = _candidate_import_tokens(block_key, files)

        lang_counts = Counter(f.language for f in files)
        primary_lang = lang_counts.most_common(1)[0][0]
        public_files = [
            f for f in files if "tests/" not in f.path and not Path(f.path).name.startswith("test_")
        ]
        symbol_source = public_files or files
        all_symbols = [
            s.name
            for f in symbol_source
            for s in f.symbols
            if s.kind in {"class", "struct", "interface", "function"}
            and not s.name.startswith("_")
            and not s.name.startswith("test_")
        ]
        if not all_symbols:
            all_symbols = [
                s.name for f in symbol_source for s in f.symbols if not s.name.startswith("_")
            ]

        nodes.append(
            BlockNode(
                id=node_id,
                label=Path(block_key).name if "/" in block_key else block_key,
                path_prefix=block_key,
                primary_language=primary_lang,
                file_count=len(files),
                symbol_count=sum(len(f.symbols) for f in files),
                key_symbols=list(dict.fromkeys(all_symbols))[:5],
            )
        )

    edge_imports: dict[tuple[str, str], list[str]] = defaultdict(list)
    for src_key, files in sorted_groups:
        src_id = block_ids[src_key]
        for file_info in files:
            for imp in file_info.imports:
                for dst_key, dst_tokens in block_tokens.items():
                    if dst_key == src_key:
                        continue
                    if _import_matches_block(imp, dst_tokens):
                        edge_imports[(src_id, block_ids[dst_key])].append(imp)

    edges = [
        BlockEdge(
            source=src,
            target=dst,
            weight=len(imps),
            imports=sorted(set(imps))[:6],
        )
        for (src, dst), imps in sorted(edge_imports.items())
    ]

    return BlockDiagram(
        app_name=index.root_dir.name,
        nodes=nodes,
        edges=edges,
        languages=dict(sorted(languages.items())),
    )
