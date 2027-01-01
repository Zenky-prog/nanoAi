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

    diag_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "nanoai://block-diagram"},
        }
    )
    assert diag_resp is not None
    assert "flowchart LR" in diag_resp["result"]["contents"][0]["text"]


def test_studio_fastapi_app_routes_and_offline_fallback(tmp_path: Path) -> None:
    (tmp_path / "greeter.py").write_text("def say_hello() -> str:\n    return 'hi'\n")
    app = create_app(tmp_path, llm_factory=lambda _cfg: _FailingLLMClient())
    route_paths = {getattr(route, "path", "") for route in app.routes}
    assert {
        "/",
        "/api/health",
        "/api/index",
        "/api/diagram",
        "/api/search",
        "/api/symbols",
        "/api/review",
        "/api/arduino/boards",
        "/api/arduino/validate",
        "/api/manager/models",
        "/api/manager/helpers",
        "/api/manager/run",
        "/api/manager/history",
        "/api/manager/history/{run_id}",
        "/api/manager/history/{run_id}/export",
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
    assert body["arduino"]["has_errors"] is False
    assert body["coding"]["stats"]["files_indexed"] == 1
    assert isinstance(body["run_id"], int) and body["run_id"] >= 1

    # Explicit offline mode supports ESP32 3.3V and Nano cleanly
    esp_resp = client.post(
        "/api/manager/run",
        json={"prompt": "ESP32 ultrasonic servo gate", "model": "offline-engine"},
    )
    assert esp_resp.status_code == 200
    esp_body = esp_resp.json()
    assert esp_body["engine"] == "offline"
    assert esp_body["arduino"]["board_id"] == "esp32"
    assert esp_body["arduino"]["preset"] == "distance"
    assert esp_body["arduino"]["has_errors"] is False

    # Model probe returns structured offline status on unreachable port
    probe = client.get("/api/manager/models?base_url=http://127.0.0.1:1/v1").json()
    assert probe["online"] is False


def test_arduino_drc_engine_catches_electrical_and_pinout_errors(tmp_path: Path) -> None:
    app = create_app(tmp_path, llm_factory=lambda _cfg: _FailingLLMClient())
    client = TestClient(app)

    boards = client.get("/api/arduino/boards").json()["boards"]
    assert {b["id"] for b in boards} == {"arduino_uno", "arduino_nano", "esp32"}

    # Bad Uno: nonexistent D99, conflict on D2, Servo on non-PWM D2, LED missing resistor
    bad_uno = client.post(
        "/api/arduino/validate",
        json={
            "title": "Unsafe Uno",
            "board": "Arduino Uno",
            "components": [
                {"name": "Arduino Uno", "qty": 1, "spec": "5V"},
                {"name": "Red LED", "qty": 1, "spec": "5mm"},
                {"name": "SG90 Servo", "qty": 1, "spec": "PWM"},
            ],
            "wires": [
                {"from": "Uno D2", "to": "SG90 Servo Signal", "color": "Amber"},
                {"from": "Uno D2", "to": "Red LED Anode", "color": "Blue"},
                {"from": "Uno D99", "to": "Ghost Sensor", "color": "Green"},
            ],
            "sketch": "void setup() { Serial.begin(9600); }\nvoid loop() {}",
        },
    ).json()
    assert bad_uno["has_errors"] is True
    err_rules = {c["rule"] for c in bad_uno["checks"] if c["status"] == "error"}
    assert {
        "Valid Board Pins",
        "Pin Conflicts",
        "PWM Pin Capability",
        "LED Current Limit",
    }.issubset(err_rules)

    # Bad ESP32 circuit: driving an LED output on input-only GPIO34
    bad_esp = client.post(
        "/api/arduino/validate",
        json={
            "title": "Bad ESP32 Output",
            "board": "ESP32",
            "components": [
                {"name": "ESP32", "qty": 1, "spec": "3.3V"},
                {"name": "Red LED", "qty": 1, "spec": "5mm"},
                {"name": "220 Ohm Resistor", "qty": 1, "spec": "1/4W"},
            ],
            "wires": [
                {"from": "ESP32 GPIO34", "to": "220Ω Resistor -> LED Anode", "color": "Amber"},
            ],
            "sketch": "void setup() {}\nvoid loop() {}",
        },
    ).json()
    assert bad_esp["has_errors"] is True
    assert any(
        c["rule"] == "Input-Only Pin Guard" and c["status"] == "error" for c in bad_esp["checks"]
    )


def test_master_manager_live_llm_drc_self_fix_persistence_and_exports(tmp_path: Path) -> None:
    (tmp_path / "sensor.py").write_text("def read_temp() -> float:\n    return 24.5\n")
    db_file = tmp_path / ".nanoai" / "test_studio.db"

    # First Arduino response is missing LED resistor (triggers automatic DRC self-fix retry!)
    unsafe_arduino = json.dumps(
        {
            "title": "ESP32 Overheat LED",
            "board": "ESP32",
            "preset": "temp_alarm",
            "components": [
                {"name": "ESP32 DevKit", "qty": 1, "spec": "3.3V"},
                {"name": "Red LED", "qty": 1, "spec": "5mm"},
            ],
            "wires": [{"from": "ESP32 GPIO2", "to": "Red LED Anode", "color": "Amber"}],
            "sketch": "void setup(){pinMode(2, OUTPUT);}\nvoid loop(){}",
        }
    )
    repaired_arduino = json.dumps(
        {
            "title": "ESP32 Overheat LED (Fixed)",
            "board": "ESP32",
            "preset": "temp_alarm",
            "components": [
                {"name": "ESP32 DevKit", "qty": 1, "spec": "3.3V"},
                {"name": "220 Ohm Resistor", "qty": 1, "spec": "1/4W"},
                {"name": "Red LED", "qty": 1, "spec": "5mm"},
            ],
            "wires": [
                {"from": "ESP32 GPIO2", "to": "220Ω Resistor -> Red LED Anode", "color": "Amber"},
                {"from": "ESP32 GND", "to": "Red LED Cathode", "color": "Black"},
            ],
            "sketch": "void setup(){pinMode(2, OUTPUT);}\nvoid loop(){}",
        }
    )
    responses = [
        LLMResponse(
            content=f"```json\n{unsafe_arduino}\n```",
            usage=TokenUsage(prompt_tokens=50, completion_tokens=60, total_tokens=110),
            model="qwen2.5-coder:7b",
            latency_ms=30.0,
        ),
        LLMResponse(
            content=f"```json\n{repaired_arduino}\n```",
            usage=TokenUsage(prompt_tokens=70, completion_tokens=65, total_tokens=135),
            model="qwen2.5-coder:7b",
            latency_ms=28.0,
        ),
        LLMResponse(
            content="Found `read_temp` in sensor.py returning 24.5.",
            usage=TokenUsage(prompt_tokens=40, completion_tokens=20, total_tokens=60),
            model="qwen2.5-coder:7b",
            latency_ms=20.0,
        ),
        LLMResponse(
            content="SELECT sensor_id, AVG(temp_c) FROM readings GROUP BY sensor_id;",
            usage=TokenUsage(prompt_tokens=30, completion_tokens=25, total_tokens=55),
            model="llama3.2:3b",
            latency_ms=15.0,
        ),
    ]
    mock_client = MockLLMClient(responses)

    def _factory(_cfg: LLMConfig) -> MockLLMClient:
        return mock_client

    app = create_app(tmp_path, llm_factory=_factory, db_path=db_file)
    client = TestClient(app)

    # Dual live LLM call: triggers automatic DRC self-fix for ESP32 + Coding answer
    dual = client.post(
        "/api/manager/run",
        json={"prompt": "Build an ESP32 Arduino LED alarm and inspect read_temp Python code"},
    ).json()
    assert dual["engine"] == "live_llm"
    assert dual["fallback_reason"] is None
    assert dual["total_tokens"] == 305
    assert dual["arduino"]["title"] == "ESP32 Overheat LED (Fixed)"
    assert dual["arduino"]["drc_repaired"] is True
    assert dual["arduino"]["has_errors"] is False
    assert "read_temp" in dual["coding"]["answer"]
    run_id = dual["run_id"]

    # Verify exports (Wokwi JSON, Markdown BOM, .ino sketch)
    wokwi_resp = client.get(f"/api/manager/history/{run_id}/export?fmt=wokwi")
    assert wokwi_resp.status_code == 200
    wokwi_json = json.loads(wokwi_resp.text)
    assert wokwi_json["editor"] == "wokwi"
    assert wokwi_json["parts"][0]["type"] == "board-esp32-devkit-c-v4"

    bom_resp = client.get(f"/api/manager/history/{run_id}/export?fmt=bom")
    assert bom_resp.status_code == 200
    assert "Bill of Materials" in bom_resp.text
    assert "220 Ohm Resistor" in bom_resp.text

    ino_resp = client.get(f"/api/manager/history/{run_id}/export?fmt=ino")
    assert ino_resp.status_code == 200
    assert "pinMode(2, OUTPUT)" in ino_resp.text

    # Register a new custom field helper and run it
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
    custom_run = client.post(
        "/api/manager/run",
        json={"prompt": "Write a SQL query for average sensor temperature", "specialist": "sql-ai"},
    ).json()
    assert custom_run["routed_to"] == ["sql-ai"]
    assert "SELECT" in custom_run["custom"][0]["answer"]

    # Simulate a server restart using the same SQLite DB: helpers & history must persist!
    restarted_app = create_app(
        tmp_path, llm_factory=lambda _c: _FailingLLMClient(), db_path=db_file
    )
    restarted_client = TestClient(restarted_app)

    persisted_helpers = restarted_client.get("/api/manager/helpers").json()["helpers"]
    assert any(h["id"] == "sql-ai" for h in persisted_helpers)

    history = restarted_client.get("/api/manager/history").json()["runs"]
    assert len(history) == 2
    reopened = restarted_client.get(f"/api/manager/history/{run_id}").json()
    assert reopened["arduino"]["title"] == "ESP32 Overheat LED (Fixed)"

    del_resp = restarted_client.delete(f"/api/manager/history/{run_id}")
    assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True
    assert len(restarted_client.get("/api/manager/history").json()["runs"]) == 1
