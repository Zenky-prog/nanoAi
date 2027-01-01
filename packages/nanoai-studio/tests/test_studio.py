from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from nanoai_core import LLMConfig, LLMError, LLMResponse, Message, MockLLMClient, TokenUsage
from nanoai_studio import NanoAIMCPServer, create_app


class _FailingLLMClient:
    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        del messages, tools
        raise LLMError("Connection refused: local Ollama not running")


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


def test_studio_fastapi_app_routes_and_offline_fallback(tmp_path: Path) -> None:
    (tmp_path / "greeter.py").write_text("def say_hello() -> str:\n    return 'hi'\n")
    app = create_app(tmp_path, llm_factory=lambda _cfg: _FailingLLMClient())
    route_paths = {getattr(route, "path", "") for route in app.routes}
    assert {
        "/",
        "/api/health",
        "/api/index",
        "/api/search",
        "/api/symbols",
        "/api/review",
        "/api/manager/models",
        "/api/manager/helpers",
        "/api/manager/run",
        "/api/mcp",
    }.issubset(route_paths)

    client = TestClient(app)
    helpers = client.get("/api/manager/helpers").json()["helpers"]
    assert {h["id"] for h in helpers} == {"coding", "arduino"}

    # When local LLM is unreachable, Master Manager automatically falls back offline
    fallback_resp = client.post(
        "/api/manager/run",
        json={"prompt": "Build an Arduino DHT22 alarm and search Python code"},
    )
    assert fallback_resp.status_code == 200
    body = fallback_resp.json()
    assert set(body["routed_to"]) == {"arduino", "coding"}
    assert body["engine"] == "offline_fallback"
    assert "Ollama not running" in (body["fallback_reason"] or "")
    assert body["arduino"]["preset"] == "temp_alarm"
    assert body["coding"]["stats"]["files_indexed"] == 1

    # Explicit offline mode skips LLM calls cleanly
    offline_resp = client.post(
        "/api/manager/run",
        json={"prompt": "Arduino ultrasonic servo", "model": "offline-engine"},
    )
    assert offline_resp.status_code == 200
    assert offline_resp.json()["engine"] == "offline"
    assert offline_resp.json()["arduino"]["preset"] == "distance"

    # Model probe returns structured offline status on unreachable port
    probe = client.get("/api/manager/models?base_url=http://127.0.0.1:1/v1").json()
    assert probe["online"] is False


def test_master_manager_live_llm_and_custom_helpers(tmp_path: Path) -> None:
    (tmp_path / "sensor.py").write_text("def read_temp() -> float:\n    return 24.5\n")

    arduino_json = json.dumps(
        {
            "title": "ESP32 Plant Moisture Monitor",
            "board": "ESP32",
            "preset": "custom",
            "components": [{"name": "ESP32 DevKit", "qty": 1, "spec": "3.3V Wi-Fi"}],
            "wires": [{"from": "ESP32 GPIO34", "to": "Soil Sensor AO", "color": "Blue"}],
            "checks": [{"status": "pass", "rule": "3.3V Logic", "detail": "Safe ADC input."}],
            "sketch": "void setup(){Serial.begin(115200);}\nvoid loop(){}",
        }
    )
    responses = [
        LLMResponse(
            content=f"```json\n{arduino_json}\n```",
            usage=TokenUsage(prompt_tokens=50, completion_tokens=70, total_tokens=120),
            model="qwen2.5-coder:7b",
            latency_ms=42.5,
        ),
        LLMResponse(
            content="Found `read_temp` in sensor.py returning 24.5.",
            usage=TokenUsage(prompt_tokens=40, completion_tokens=20, total_tokens=60),
            model="qwen2.5-coder:7b",
            latency_ms=31.0,
        ),
        LLMResponse(
            content="SELECT sensor_id, AVG(temp_c) FROM readings GROUP BY sensor_id;",
            usage=TokenUsage(prompt_tokens=30, completion_tokens=25, total_tokens=55),
            model="llama3.2:3b",
            latency_ms=22.0,
        ),
    ]
    mock_client = MockLLMClient(responses)

    def _factory(_cfg: LLMConfig) -> MockLLMClient:
        return mock_client

    app = create_app(tmp_path, llm_factory=_factory)
    client = TestClient(app)

    # Dual live LLM call: Arduino + Coding together
    dual = client.post(
        "/api/manager/run",
        json={"prompt": "Build an ESP32 Arduino sensor and inspect read_temp Python code"},
    ).json()
    assert dual["engine"] == "live_llm"
    assert dual["fallback_reason"] is None
    assert dual["total_tokens"] == 180
    assert dual["arduino"]["title"] == "ESP32 Plant Moisture Monitor"
    assert "read_temp" in dual["coding"]["answer"]

    # Register a new custom field helper and route to it
    save_resp = client.post(
        "/api/manager/helpers",
        json={
            "id": "sql-ai",
            "name": "SQL Data AI",
            "field": "Database & SQL",
            "model": "llama3.2:3b",
        },
    )
    assert save_resp.status_code == 200
    assert any(h["id"] == "sql-ai" for h in save_resp.json()["helpers"])

    custom_run = client.post(
        "/api/manager/run",
        json={"prompt": "Write a SQL query for average sensor temperature", "specialist": "sql-ai"},
    ).json()
    assert custom_run["engine"] == "live_llm"
    assert custom_run["routed_to"] == ["sql-ai"]
    assert "SELECT" in custom_run["custom"][0]["answer"]
