from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse

from nanoai_core import LLMConfig, read_trace
from nanoai_index import CodebaseIndex, DiagramDirection, generate_block_diagram
from nanoai_review import review_workspace
from nanoai_studio.arduino import (
    BOARD_CATALOG,
    ArduinoDesign,
    ComponentSpec,
    WireSpec,
    export_bom_markdown,
    export_wokwi_diagram,
    resolve_board,
    validate_arduino_design,
)
from nanoai_studio.code_generator import CodeGenerator, CodeOrderRequest
from nanoai_studio.manager import (
    HelperSpec,
    LLMFactory,
    ManagerRequest,
    MasterManager,
    probe_llm_server,
)
from nanoai_studio.mcp_server import NanoAIMCPServer
from nanoai_studio.method_builder import (
    ApplyMethodRequest,
    MethodBuilder,
    MethodRequest,
    OrderMethodRequest,
    RegisterToolRequest,
    TestToolRequest,
)
from nanoai_studio.storage import StudioStorage

_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


def _design_from_payload(payload: dict[str, Any]) -> ArduinoDesign:
    board = resolve_board(str(payload.get("board") or payload.get("board_id") or "Arduino Uno"))
    components = [
        ComponentSpec(
            id=str(c.get("id") or ""),
            name=str(c.get("name") or "Component"),
            qty=int(c.get("qty") or 1),
            spec=str(c.get("spec") or ""),
        )
        for c in (payload.get("components") or [])
        if isinstance(c, dict)
    ]
    wires = [
        WireSpec(
            **{
                "from": str(w.get("from") or ""),
                "to": str(w.get("to") or ""),
                "color": str(w.get("color") or "Blue"),
            }
        )
        for w in (payload.get("wires") or [])
        if isinstance(w, dict)
    ]
    design = ArduinoDesign(
        title=str(payload.get("title") or "Arduino Project"),
        board=board.name,
        board_id=board.id,
        preset=str(payload.get("preset") or "temp_alarm"),
        components=components,
        wires=wires,
        sketch=str(payload.get("sketch") or ""),
    )
    design.checks = validate_arduino_design(design)
    return design


def create_app(
    workspace_dir: Path,
    default_llm_config: LLMConfig | None = None,
    llm_factory: LLMFactory | None = None,
    db_path: Path | None = None,
) -> FastAPI:
    """Create the FastAPI local studio application bound to workspace_dir."""
    root = workspace_dir.resolve()
    mcp_server = NanoAIMCPServer(root)
    storage = StudioStorage(db_path or (root / ".nanoai" / "studio.db"))
    manager = MasterManager(
        root,
        default_llm_config=default_llm_config,
        llm_factory=llm_factory,
    )
    code_generator = CodeGenerator(
        root,
        default_llm_config=default_llm_config,
        llm_factory=llm_factory,
    )
    method_builder = MethodBuilder(
        root,
        tool_registry=mcp_server.registry,
        default_llm_config=default_llm_config,
        llm_factory=llm_factory,
    )
    for saved_helper in storage.load_helpers():
        manager.upsert_helper(saved_helper)

    app = FastAPI(title="nanoAi Studio", version="0.6.0")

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

    @app.get("/api/diagram")
    def get_diagram(direction: DiagramDirection = "LR", max_blocks: int = 20) -> dict[str, Any]:
        idx = CodebaseIndex.build(root)
        diagram = generate_block_diagram(idx, max_blocks=max_blocks)
        return {
            "diagram": diagram.model_dump(),
            "mermaid": diagram.to_mermaid(direction=direction),
            "ascii": diagram.to_ascii(),
        }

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

    @app.get("/api/arduino/boards")
    def list_arduino_boards() -> dict[str, Any]:
        return {"boards": [spec.model_dump() for spec in BOARD_CATALOG.values()]}

    @app.post("/api/arduino/validate")
    def validate_arduino(payload: dict[str, Any]) -> dict[str, Any]:
        design = _design_from_payload(payload)
        return {
            "board": design.board,
            "board_id": design.board_id,
            "has_errors": any(c.status == "error" for c in design.checks),
            "checks": [c.model_dump() for c in design.checks],
        }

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
        storage.save_helper(saved)
        return {
            "helper": saved.model_dump(),
            "helpers": [h.model_dump() for h in manager.list_helpers()],
        }

    @app.post("/api/manager/run")
    def manager_run(req: ManagerRequest) -> dict[str, Any]:
        result = manager.run(req)
        run_id = storage.save_run(req.prompt, result)
        result["run_id"] = run_id
        return result

    @app.get("/api/manager/history")
    def list_history(limit: int = 25) -> dict[str, Any]:
        return {"runs": storage.list_runs(limit=limit)}

    @app.get("/api/manager/history/{run_id}")
    def get_history_run(run_id: int) -> dict[str, Any]:
        record = storage.get_run(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
        return record

    @app.delete("/api/manager/history/{run_id}")
    def delete_history_run(run_id: int) -> dict[str, Any]:
        deleted = storage.delete_run(run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
        return {"deleted": True, "run_id": run_id}

    @app.get("/api/manager/history/{run_id}/export")
    def export_history_run(run_id: int, fmt: str = "wokwi") -> PlainTextResponse:
        record = storage.get_run(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
        arduino_raw = record.get("arduino")
        if not isinstance(arduino_raw, dict):
            raise HTTPException(
                status_code=400, detail="Saved run does not contain an Arduino design"
            )
        design = _design_from_payload(arduino_raw)

        if fmt == "wokwi":
            content = json.dumps(export_wokwi_diagram(design), indent=2)
            return PlainTextResponse(
                content,
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="diagram_{run_id}.json"'},
            )
        if fmt == "bom":
            content = export_bom_markdown(design)
            return PlainTextResponse(
                content,
                media_type="text/markdown",
                headers={"Content-Disposition": f'attachment; filename="project_{run_id}_bom.md"'},
            )
        if fmt == "ino":
            return PlainTextResponse(
                design.sketch,
                media_type="text/plain",
                headers={"Content-Disposition": f'attachment; filename="sketch_{run_id}.ino"'},
            )
        raise HTTPException(
            status_code=400, detail="Unsupported export format; use wokwi, bom, or ino"
        )

    @app.post("/api/code")
    def generate_pure_code(req: CodeOrderRequest) -> dict[str, Any]:
        try:
            return code_generator.generate(req).model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/methods/from-order")
    def generate_method_from_order(req: OrderMethodRequest) -> dict[str, Any]:
        try:
            return method_builder.from_order(req).model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/methods/generate")
    def generate_method(req: MethodRequest) -> dict[str, Any]:
        try:
            return method_builder.generate(req).model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/methods/apply")
    def apply_method(req: ApplyMethodRequest) -> dict[str, Any]:
        try:
            return method_builder.apply_to_file(req).model_dump()
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/methods/tools")
    def list_custom_tools() -> dict[str, Any]:
        return {"tools": [t.model_dump() for t in method_builder.list_custom_tools()]}

    @app.post("/api/methods/register-tool")
    def register_custom_tool(req: RegisterToolRequest) -> dict[str, Any]:
        try:
            saved = method_builder.register_custom_tool(req)
            return {
                "tool": saved.model_dump(),
                "tools": [t.model_dump() for t in method_builder.list_custom_tools()],
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/methods/test-tool")
    def test_custom_tool(req: TestToolRequest) -> dict[str, Any]:
        return method_builder.test_custom_tool(req).model_dump()

    @app.delete("/api/methods/tools/{tool_name}")
    def delete_custom_tool(tool_name: str) -> dict[str, Any]:
        deleted = method_builder.delete_custom_tool(tool_name)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Custom tool '{tool_name}' not found")
        return {
            "deleted": True,
            "name": tool_name,
            "tools": [t.model_dump() for t in method_builder.list_custom_tools()],
        }

    @app.post("/api/mcp")
    def mcp_rpc(payload: dict[str, Any]) -> dict[str, Any]:
        response = mcp_server.handle_request(payload)
        return response or {"jsonrpc": "2.0", "result": None}

    return app
