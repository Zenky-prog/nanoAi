from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from nanoai_core import LLMConfig, read_trace
from nanoai_index import CodebaseIndex
from nanoai_review import review_workspace
from nanoai_studio.manager import (
    HelperSpec,
    LLMFactory,
    ManagerRequest,
    MasterManager,
    probe_llm_server,
)
from nanoai_studio.mcp_server import NanoAIMCPServer

_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


def create_app(
    workspace_dir: Path,
    default_llm_config: LLMConfig | None = None,
    llm_factory: LLMFactory | None = None,
) -> FastAPI:
    """Create the FastAPI local studio application bound to workspace_dir."""
    root = workspace_dir.resolve()
    mcp_server = NanoAIMCPServer(root)
    manager = MasterManager(
        root,
        default_llm_config=default_llm_config,
        llm_factory=llm_factory,
    )
    app = FastAPI(title="nanoAi Studio", version="0.3.0")

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return _DASHBOARD_PATH.read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "workspace": str(root),
            "llm_base_url": manager.default_llm.base_url,
            "llm_model": manager.default_llm.model,
        }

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

    @app.get("/api/manager/models")
    def list_models(base_url: str | None = None) -> dict[str, Any]:
        target_url = base_url or manager.default_llm.base_url
        probe = probe_llm_server(target_url, api_key=manager.default_llm.api_key)
        return probe.model_dump()

    @app.get("/api/manager/helpers")
    def list_helpers() -> dict[str, Any]:
        return {"helpers": [h.model_dump() for h in manager.list_helpers()]}

    @app.post("/api/manager/helpers")
    def save_helper(helper: HelperSpec) -> dict[str, Any]:
        saved = manager.upsert_helper(helper)
        return {
            "helper": saved.model_dump(),
            "helpers": [h.model_dump() for h in manager.list_helpers()],
        }

    @app.post("/api/manager/run")
    def manager_run(req: ManagerRequest) -> dict[str, Any]:
        return manager.run(req)

    @app.post("/api/mcp")
    def mcp_rpc(payload: dict[str, Any]) -> dict[str, Any]:
        response = mcp_server.handle_request(payload)
        return response or {"jsonrpc": "2.0", "result": None}

    return app
