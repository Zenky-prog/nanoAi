from __future__ import annotations

import json
from pathlib import Path

from nanoai_studio import NanoAIMCPServer, create_app


def test_mcp_server_initialize_tools_and_resources(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def multiply(a: int, b: int) -> int:\n    return a * b\n")
    server = NanoAIMCPServer(tmp_path)

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "nanoai-mcp"

    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"get_repo_map", "find_symbol", "search_repo", "read_file", "review_git_diff"}.issubset(
        tool_names
    )

    call_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "find_symbol", "arguments": {"query": "multiply"}},
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    found = json.loads(call_resp["result"]["content"][0]["text"])
    assert found[0]["name"] == "multiply"

    res_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "resources/read",
            "params": {"uri": "nanoai://repo-map"},
        }
    )
    assert res_resp is not None
    assert "multiply" in res_resp["result"]["contents"][0]["text"]


def test_studio_fastapi_app_routes(tmp_path: Path) -> None:
    (tmp_path / "greeter.py").write_text("def say_hello() -> str:\n    return 'hi'\n")
    app = create_app(tmp_path)
    route_paths = {getattr(route, "path", "") for route in app.routes}
    assert {
        "/",
        "/api/health",
        "/api/index",
        "/api/search",
        "/api/symbols",
        "/api/review",
        "/api/mcp",
    }.issubset(route_paths)
