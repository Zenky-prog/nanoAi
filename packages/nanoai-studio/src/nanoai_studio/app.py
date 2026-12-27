from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from nanoai_core import read_trace
from nanoai_index import CodebaseIndex
from nanoai_review import review_workspace
from nanoai_studio.mcp_server import NanoAIMCPServer

_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


def create_app(workspace_dir: Path) -> FastAPI:
    """Create the FastAPI local studio application bound to workspace_dir."""
    root = workspace_dir.resolve()
    mcp_server = NanoAIMCPServer(root)
    app = FastAPI(title="nanoAi Studio", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return _DASHBOARD_PATH.read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "workspace": str(root)}

    @app.get("/api/index")
    def get_index(max_files: int = 80) -> dict[str, Any]:
        idx = CodebaseIndex.build(root)
        return {"stats": idx.stats(), "repo_map": idx.repo_map(max_files=max_files)}

    @app.get("/api/search")
    def search_codebase(q: str, top_k: int = 10) -> dict[str, Any]:
        idx = CodebaseIndex.build(root)
        hits = [h.model_dump() for h in idx.search(q, top_k=top_k)]
        return {"query": q, "hits": hits}

    @app.get("/api/symbols")
    def find_symbols(q: str, language: str | None = None) -> dict[str, Any]:
        idx = CodebaseIndex.build(root)
        syms = [s.model_dump() for s in idx.find_symbols(q, language=language)]
        return {"query": q, "symbols": syms}

    @app.get("/api/review")
    def review_git(staged: bool = False, base_ref: str | None = None) -> dict[str, Any]:
        try:
            report = review_workspace(root, staged=staged, base_ref=base_ref, use_llm=False)
            return {"report": report.model_dump(), "markdown": report.to_markdown()}
        except RuntimeError as exc:
            return {"report": None, "markdown": f"Review unavailable: {exc}"}

    @app.get("/api/traces")
    def list_traces() -> dict[str, Any]:
        trace_dir = root / ".nanoai" / "traces"
        if not trace_dir.is_dir():
            return {"traces": []}
        items: list[dict[str, Any]] = []
        for path in sorted(trace_dir.glob("*.jsonl"), reverse=True)[:30]:
            events = read_trace(path)
            items.append({"run_id": path.stem, "event_count": len(events), "path": str(path)})
        return {"traces": items}

    @app.post("/api/mcp")
    def mcp_rpc(payload: dict[str, Any]) -> dict[str, Any]:
        response = mcp_server.handle_request(payload)
        return response or {"jsonrpc": "2.0", "result": None}

    return app
