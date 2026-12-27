from __future__ import annotations

from pydantic import BaseModel, Field


class SymbolInfo(BaseModel):
    """A parsed code symbol (class, function, method, struct, trait, interface)."""

    name: str
    kind: str
    path: str
    line: int
    end_line: int
    signature: str
    language: str
    parent: str | None = None


class FileIndex(BaseModel):
    """Extracted symbols and imports for a single source file."""

    path: str
    language: str
    line_count: int
    symbols: list[SymbolInfo] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)


class SearchHit(BaseModel):
    """A ranked BM25 + symbol-boosted code search result."""

    path: str
    language: str
    score: float
    matched_symbols: list[str] = Field(default_factory=list)
    snippet: str = ""
