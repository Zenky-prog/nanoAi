#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Prefer local .venv if present and not already active
if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  export PATH="$ROOT_DIR/.venv/bin:$PATH"
fi

WITH_OLLAMA=false
for arg in "$@"; do
  case "$arg" in
    --with-ollama)
      WITH_OLLAMA=true
      ;;
    -h|--help)
      cat <<'USAGE'
Usage: scripts/test_all.sh [--with-ollama]

Runs the full automated verification suite for nanoAi:
  1. Ruff lint & format checks
  2. Mypy strict type checks
  3. Pytest suite across all packages
  4. Offline CLI smoke tests (demo, index, search, symbol, review, bench)
  5. MCP JSON-RPC stdio smoke test
  6. FastAPI Studio endpoint smoke test
  7. (Optional --with-ollama) Live OpenAI-compatible LLM check
USAGE
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "=== [1/6] Ruff Lint & Format ==="
ruff check .
ruff format --check .

echo "=== [2/6] Mypy Strict Type Check ==="
mypy packages/*/src

echo "=== [3/6] Pytest Suite ==="
pytest -v

echo "=== [4/6] CLI Offline Smoke Tests ==="
nanoai demo >/dev/null
nanoai code "اعمل دالة تحسب ضريبة 14%" --offline >/dev/null
nanoai index . --search "Agent" >/dev/null
nanoai index . --symbol "CodebaseIndex" >/dev/null
nanoai diagram . --format ascii >/dev/null
nanoai review >/dev/null
nanoai bench --offline >/dev/null
echo "CLI smoke tests passed."

echo "=== [5/6] MCP JSON-RPC Smoke Test ==="
MCP_OUT="$(echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | nanoai mcp --workspace .)"
python3 - "$MCP_OUT" <<'PY'
import json
import sys

payload = json.loads(sys.argv[1])
tools = payload.get("result", {}).get("tools", [])
assert isinstance(tools, list) and len(tools) >= 5, f"Unexpected MCP tools response: {payload}"
print(f"MCP OK: {len(tools)} tools exposed.")
PY

echo "=== [6/6] FastAPI Studio Route Smoke Test ==="
python3 - <<'PY'
from pathlib import Path
import tempfile
from fastapi.testclient import TestClient
from nanoai_studio import create_app

with tempfile.TemporaryDirectory() as tmpdir:
    client = TestClient(create_app(Path("."), db_path=Path(tmpdir) / "smoke.db"))
    for url in [
        "/",
        "/api/health",
        "/api/index",
        "/api/diagram",
        "/api/search?q=Agent",
        "/api/symbols?q=Agent",
        "/api/review",
        "/api/traces",
        "/api/arduino/boards",
        "/api/manager/helpers",
        "/api/manager/history",
    ]:
        resp = client.get(url)
        assert resp.status_code == 200, f"GET {url} returned {resp.status_code}"

    mgr = client.post(
        "/api/manager/run",
        json={"prompt": "ESP32 DHT22 alarm", "model": "offline-engine"},
    )
    assert mgr.status_code == 200 and mgr.json().get("arduino"), "POST /api/manager/run failed"
    run_id = mgr.json()["run_id"]
    for fmt in ("wokwi", "bom", "ino"):
        exp = client.get(f"/api/manager/history/{run_id}/export?fmt={fmt}")
        assert exp.status_code == 200, f"Export {fmt} failed: {exp.status_code}"

    rpc = client.post("/api/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert rpc.status_code == 200 and rpc.json().get("result", {}).get("tools"), "POST /api/mcp failed"

    pure_code = client.post(
        "/api/code",
        json={"request": "اعمل دالة تحسب ضريبة 14% على السعر", "model": "offline-engine"},
    )
    assert pure_code.status_code == 200 and pure_code.json().get("syntax_ok"), "POST /api/code failed"

    gen = client.post(
        "/api/methods/generate",
        json={
            "mode": "nanoai_tool",
            "name": "celsius_to_fahrenheit",
            "description": "Convert Celsius to Fahrenheit",
            "params": [{"name": "celsius", "type": "float"}],
            "return_type": "float",
            "model": "offline-engine",
        },
    )
    assert gen.status_code == 200 and gen.json().get("validation_ok"), "POST /api/methods/generate failed"

    order_gen = client.post(
        "/api/methods/from-order",
        json={"order": "Create a function to calculate 14% VAT on a price", "model": "offline-engine"},
    )
    assert order_gen.status_code == 200 and order_gen.json().get("generated", {}).get("validation_ok"), (
        "POST /api/methods/from-order failed"
    )
print("Studio OK: all HTTP, Code Generator, Master Manager, Method Builder, Arduino DRC, History, Export & MCP endpoints returned 200.")
PY

if [[ "$WITH_OLLAMA" == "true" ]]; then
  echo "=== [Optional] Live Local LLM Check ==="
  nanoai ask "Briefly list the main packages in this repository." --no-trace
fi

echo ""
echo "ALL NANOAI CHECKS PASSED."
