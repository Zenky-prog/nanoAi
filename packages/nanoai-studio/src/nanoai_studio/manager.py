from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from nanoai_core import LLMClient, LLMConfig, LLMError, Message, OpenAICompatibleClient
from nanoai_index import CodebaseIndex
from nanoai_review import review_workspace

_ARDUINO_KEYWORDS = (
    "arduino",
    "uno",
    "nano",
    "esp32",
    "sensor",
    "dht",
    "led",
    "servo",
    "ultrasonic",
    "breadboard",
    "circuit",
    "wiring",
    "pin",
    "relay",
    "temperature",
    "alarm",
    "blink",
    ".ino",
)

_CODING_KEYWORDS = (
    "code",
    "repo",
    "search",
    "symbol",
    "review",
    "diff",
    "python",
    "bug",
    "script",
    "logger",
    "function",
    "test",
    "file",
    "agent",
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

LLMFactory = Callable[[LLMConfig], LLMClient]


class HelperSpec(BaseModel):
    """Configuration for a field-specialized Nano-AI helper."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    field: str = Field(min_length=1)
    model: str = Field(default="qwen2.5-coder:7b")
    base_url: str | None = None
    system_prompt: str = Field(default="")
    status: str = Field(default="ready")


class ManagerRequest(BaseModel):
    """Incoming request to the Master Manager."""

    prompt: str = Field(min_length=1)
    specialist: str = Field(default="auto")
    model: str | None = None
    base_url: str | None = None


class ModelProbeResult(BaseModel):
    """Connectivity status for a local OpenAI-compatible model server."""

    online: bool
    base_url: str
    models: list[str] = Field(default_factory=list)
    error: str | None = None


def probe_llm_server(
    base_url: str, api_key: str = "ollama", timeout: float = 1.5
) -> ModelProbeResult:
    """Probe an OpenAI-compatible /models endpoint (Ollama, vLLM, llama.cpp)."""
    endpoint = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_items = payload.get("data") or payload.get("models") or []
        names: list[str] = []
        for item in raw_items:
            if isinstance(item, dict):
                mid = item.get("id") or item.get("name")
                if mid:
                    names.append(str(mid))
            elif isinstance(item, str):
                names.append(item)
        return ModelProbeResult(online=True, base_url=base_url, models=names)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return ModelProbeResult(online=False, base_url=base_url, error=str(exc))


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from raw LLM text or a fenced markdown block."""
    match = _JSON_BLOCK_RE.search(text)
    candidate = match.group(1) if match else text.strip()
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        candidate = candidate[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def synthesize_arduino_offline(prompt: str) -> dict[str, Any]:
    """Deterministic offline Arduino design generator for fallback and offline mode."""
    lower = prompt.lower()
    if "ultrasonic" in lower or "distance" in lower or "servo" in lower:
        title = "Arduino Uno Distance Gate (HC-SR04 + Servo)"
        board = "Arduino Uno"
        preset = "distance"
        components = [
            {"id": "uno", "name": "Arduino Uno R3", "qty": 1, "spec": "5V · ATmega328P"},
            {
                "id": "hcsr04",
                "name": "HC-SR04 Ultrasonic",
                "qty": 1,
                "spec": "5V · TRIG D9 / ECHO D10",
            },
            {"id": "servo", "name": "SG90 Micro Servo", "qty": 1, "spec": "5V · PWM D6"},
        ]
        wires = [
            {"from": "Uno 5V", "to": "HC-SR04 VCC + Servo VCC", "color": "Red (5V)"},
            {"from": "Uno GND", "to": "HC-SR04 GND + Servo GND", "color": "Black (GND)"},
            {"from": "Uno D9", "to": "HC-SR04 TRIG", "color": "Blue (Digital)"},
            {"from": "Uno D10", "to": "HC-SR04 ECHO", "color": "Teal (Digital)"},
            {"from": "Uno D6 (PWM)", "to": "SG90 Signal", "color": "Amber (PWM)"},
        ]
        checks = [
            {
                "status": "pass",
                "rule": "Voltage Logic",
                "detail": "All modules match 5V Uno logic.",
            },
            {
                "status": "pass",
                "rule": "PWM Pin",
                "detail": "Servo signal assigned to hardware PWM pin D6.",
            },
            {
                "status": "warn",
                "rule": "Power Tip",
                "detail": "Use an external 5V supply if driving heavy servo loads.",
            },
        ]
        sketch = (
            "#include <Servo.h>\n\n"
            "const int TRIG_PIN = 9;\n"
            "const int ECHO_PIN = 10;\n"
            "const int SERVO_PIN = 6;\n"
            "Servo gateServo;\n\n"
            "void setup() {\n"
            "  Serial.begin(9600);\n"
            "  pinMode(TRIG_PIN, OUTPUT);\n"
            "  pinMode(ECHO_PIN, INPUT);\n"
            "  gateServo.attach(SERVO_PIN);\n"
            "  gateServo.write(0);\n"
            "}\n\n"
            "void loop() {\n"
            "  digitalWrite(TRIG_PIN, LOW);\n"
            "  delayMicroseconds(2);\n"
            "  digitalWrite(TRIG_PIN, HIGH);\n"
            "  delayMicroseconds(10);\n"
            "  digitalWrite(TRIG_PIN, LOW);\n"
            "  long cm = pulseIn(ECHO_PIN, HIGH) * 0.034 / 2;\n"
            '  Serial.print("Distance: ");\n'
            "  Serial.print(cm);\n"
            '  Serial.println(" cm");\n'
            "  gateServo.write(cm > 0 && cm < 20 ? 90 : 0);\n"
            "  delay(250);\n"
            "}\n"
        )
    else:
        title = "Arduino Uno Overheat Alarm (DHT22 + Red LED)"
        board = "Arduino Uno"
        preset = "temp_alarm"
        components = [
            {"id": "uno", "name": "Arduino Uno R3", "qty": 1, "spec": "5V · ATmega328P"},
            {"id": "dht22", "name": "DHT22 Temp Sensor", "qty": 1, "spec": "3.3–5V · DATA D2"},
            {
                "id": "res220",
                "name": "220 Ohm Resistor",
                "qty": 1,
                "spec": "1/4W LED current limiter",
            },
            {"id": "led", "name": "Red 5mm LED", "qty": 1, "spec": "2.0V · ~13mA via D13"},
        ]
        wires = [
            {"from": "Uno 5V", "to": "DHT22 VCC", "color": "Red (5V)"},
            {"from": "Uno GND", "to": "DHT22 GND + LED Cathode", "color": "Black (GND)"},
            {"from": "Uno D2", "to": "DHT22 DATA", "color": "Blue (Data)"},
            {"from": "Uno D13", "to": "220Ω Resistor → LED Anode", "color": "Amber (Output)"},
        ]
        checks = [
            {
                "status": "pass",
                "rule": "Voltage Match",
                "detail": "DHT22 & LED operate safely on 5V Uno rail.",
            },
            {
                "status": "pass",
                "rule": "LED Current Limit",
                "detail": "220Ω resistor limits LED current to ~13.6mA (< 20mA pin limit).",
            },
            {
                "status": "pass",
                "rule": "Pin Conflicts",
                "detail": "No overlapping assignments on D2 and D13.",
            },
        ]
        sketch = (
            "#include <DHT.h>\n\n"
            "#define DHTPIN 2\n"
            "#define DHTTYPE DHT22\n"
            "const int LED_PIN = 13;\n"
            "const float LIMIT_C = 35.0;\n\n"
            "DHT dht(DHTPIN, DHTTYPE);\n\n"
            "void setup() {\n"
            "  Serial.begin(9600);\n"
            "  pinMode(LED_PIN, OUTPUT);\n"
            "  dht.begin();\n"
            "}\n\n"
            "void loop() {\n"
            "  float tempC = dht.readTemperature();\n"
            "  if (!isnan(tempC)) {\n"
            "    bool alarm = tempC >= LIMIT_C;\n"
            "    digitalWrite(LED_PIN, alarm ? HIGH : LOW);\n"
            '    Serial.print("TEMP:");\n'
            "    Serial.print(tempC, 1);\n"
            '    Serial.println(alarm ? " ALERT" : " OK");\n'
            "  }\n"
            "  delay(1000);\n"
            "}\n"
        )
    return {
        "title": title,
        "board": board,
        "preset": preset,
        "components": components,
        "wires": wires,
        "checks": checks,
        "sketch": sketch,
    }


def _normalize_arduino_payload(
    raw: dict[str, Any], fallback: dict[str, Any]
) -> dict[str, Any] | None:
    """Validate and normalize an LLM-generated Arduino JSON design."""
    sketch = raw.get("sketch")
    if not isinstance(sketch, str) or not sketch.strip():
        return None
    title = str(raw.get("title") or fallback["title"])
    board = str(raw.get("board") or fallback["board"])
    preset = str(raw.get("preset") or fallback["preset"])
    components = raw.get("components")
    wires = raw.get("wires")
    checks = raw.get("checks")
    return {
        "title": title,
        "board": board,
        "preset": preset,
        "components": components
        if isinstance(components, list) and components
        else fallback["components"],
        "wires": wires if isinstance(wires, list) and wires else fallback["wires"],
        "checks": checks if isinstance(checks, list) and checks else fallback["checks"],
        "sketch": sketch,
    }


class MasterManager:
    """Coordinates specialized open-source Nano-AI helpers with automatic offline fallback."""

    def __init__(
        self,
        workspace_dir: Path,
        default_llm_config: LLMConfig | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.default_llm = default_llm_config or LLMConfig.from_env(
            env_file=self.workspace_dir / ".env"
        )
        self._llm_factory: LLMFactory = llm_factory or OpenAICompatibleClient
        self._helpers: dict[str, HelperSpec] = {
            "coding": HelperSpec(
                id="coding",
                name="Coding Nano-AI",
                field="Software Engineering",
                model=self.default_llm.model,
                base_url=self.default_llm.base_url,
                system_prompt=(
                    "You are the Coding Nano-AI specialist. Answer concisely using the provided "
                    "repository search hits, Repo Map, and git diff review findings."
                ),
            ),
            "arduino": HelperSpec(
                id="arduino",
                name="Arduino Nano-AI",
                field="Hardware & Circuits",
                model=self.default_llm.model,
                base_url=self.default_llm.base_url,
                system_prompt=(
                    "You are the Arduino Nano-AI hardware specialist. Respond ONLY with a valid "
                    "JSON object containing keys: title (string), board (string), preset "
                    "('temp_alarm' or 'distance' or 'custom'), components (list of {name, qty, "
                    "spec}), wires (list of {from, to, color}), checks (list of {status: "
                    "'pass'|'warn', rule, detail}), and sketch (compilable Arduino .ino string)."
                ),
            ),
        }

    def list_helpers(self) -> list[HelperSpec]:
        return list(self._helpers.values())

    def upsert_helper(self, helper: HelperSpec) -> HelperSpec:
        normalized = helper.model_copy(
            update={"base_url": helper.base_url or self.default_llm.base_url}
        )
        self._helpers[normalized.id] = normalized
        return normalized

    def _route(self, req: ManagerRequest) -> list[str]:
        if req.specialist != "auto":
            if req.specialist in self._helpers:
                return [req.specialist]
            return ["coding"]

        lower = req.prompt.lower()
        selected: list[str] = []
        if any(k in lower for k in _ARDUINO_KEYWORDS):
            selected.append("arduino")
        if any(k in lower for k in _CODING_KEYWORDS):
            selected.append("coding")
        for helper_id, helper in self._helpers.items():
            if helper_id in ("coding", "arduino"):
                continue
            tokens = [
                t
                for t in re.split(r"[\s/_-]+", helper.name.lower() + " " + helper.field.lower())
                if len(t) > 2
            ]
            if any(tok in lower for tok in tokens):
                selected.append(helper_id)
        if not selected:
            selected.append("coding")
        return selected

    def _resolve_llm_config(self, helper: HelperSpec, req: ManagerRequest) -> LLMConfig:
        return LLMConfig(
            base_url=req.base_url or helper.base_url or self.default_llm.base_url,
            model=req.model or helper.model or self.default_llm.model,
            api_key=self.default_llm.api_key,
            temperature=self.default_llm.temperature,
            timeout_seconds=min(self.default_llm.timeout_seconds, 25.0),
        )

    def _call_llm(
        self, config: LLMConfig, system_prompt: str, user_prompt: str
    ) -> tuple[str, float, int]:
        client = self._llm_factory(config)
        resp = client.chat(
            [
                Message(role="system", content=system_prompt),
                Message(role="user", content=user_prompt),
            ]
        )
        return resp.content, resp.latency_ms, resp.usage.total_tokens

    def run(self, req: ManagerRequest) -> dict[str, Any]:
        selected = self._route(req)
        force_offline = req.model == "offline-engine"

        arduino_data: dict[str, Any] | None = None
        coding_data: dict[str, Any] | None = None
        custom_answers: list[dict[str, str]] = []
        summary_parts: list[str] = []
        live_used = False
        fallback_reasons: list[str] = []
        total_latency_ms = 0.0
        total_tokens = 0
        used_model = req.model or self.default_llm.model

        if "arduino" in selected:
            helper = self._helpers["arduino"]
            offline_design = synthesize_arduino_offline(req.prompt)
            if not force_offline:
                cfg = self._resolve_llm_config(helper, req)
                used_model = cfg.model
                try:
                    raw_text, latency, tokens = self._call_llm(
                        cfg,
                        helper.system_prompt,
                        f"Design an Arduino circuit and sketch for: {req.prompt}",
                    )
                    total_latency_ms += latency
                    total_tokens += tokens
                    parsed = _extract_json_object(raw_text)
                    normalized = (
                        _normalize_arduino_payload(parsed, offline_design) if parsed else None
                    )
                    if normalized is not None:
                        arduino_data = normalized
                        live_used = True
                    else:
                        arduino_data = offline_design
                        fallback_reasons.append(
                            "Model returned non-JSON Arduino output; used offline circuit engine."
                        )
                except LLMError as exc:
                    arduino_data = offline_design
                    fallback_reasons.append(str(exc))
            else:
                arduino_data = offline_design

            summary_parts.append(
                f"Arduino Nano-AI designed **{arduino_data['title']}** "
                f"({len(arduino_data['components'])} parts, {len(arduino_data['wires'])} wires, "
                f"{len(arduino_data['checks'])} DRC checks)."
            )

        if "coding" in selected:
            helper = self._helpers["coding"]
            idx = CodebaseIndex.build(self.workspace_dir)
            hits = [h.model_dump() for h in idx.search(req.prompt, top_k=5)]
            repo_map = idx.repo_map(max_files=30)
            try:
                rev = review_workspace(self.workspace_dir, use_llm=False)
                review_md = rev.to_markdown()
            except RuntimeError as exc:
                review_md = f"Review unavailable: {exc}"

            ai_answer: str | None = None
            if not force_offline:
                cfg = self._resolve_llm_config(helper, req)
                used_model = cfg.model
                context_prompt = (
                    f"User request: {req.prompt}\n\n"
                    f"Top search hits:\n{json.dumps(hits, indent=2)}\n\n"
                    f"Git diff review:\n{review_md}\n\n"
                    "Provide a direct, concise answer or code snippet."
                )
                try:
                    text, latency, tokens = self._call_llm(
                        cfg, helper.system_prompt, context_prompt
                    )
                    total_latency_ms += latency
                    total_tokens += tokens
                    ai_answer = text.strip()
                    live_used = True
                except LLMError as exc:
                    fallback_reasons.append(str(exc))

            coding_data = {
                "stats": idx.stats(),
                "hits": hits,
                "repo_map": repo_map,
                "review_markdown": review_md,
                "answer": ai_answer,
            }
            if ai_answer:
                summary_parts.append(ai_answer)
            else:
                summary_parts.append(
                    f"Coding Nano-AI indexed {coding_data['stats']['files_indexed']} files "
                    f"and returned {len(coding_data['hits'])} relevant search matches."
                )

        for helper_id in selected:
            if helper_id in ("arduino", "coding"):
                continue
            helper = self._helpers[helper_id]
            answer_text = f"{helper.name} ({helper.field}) is registered in offline mode."
            if not force_offline:
                cfg = self._resolve_llm_config(helper, req)
                used_model = cfg.model
                sys_prompt = helper.system_prompt or (
                    f"You are {helper.name}, an independent open-source AI specialist in "
                    f"{helper.field}. Give clear, practical, concise answers."
                )
                try:
                    text, latency, tokens = self._call_llm(cfg, sys_prompt, req.prompt)
                    total_latency_ms += latency
                    total_tokens += tokens
                    answer_text = text.strip()
                    live_used = True
                except LLMError as exc:
                    fallback_reasons.append(str(exc))
            custom_answers.append(
                {"helper_id": helper.id, "name": helper.name, "answer": answer_text}
            )
            summary_parts.append(answer_text)

        if force_offline:
            engine = "offline"
        elif live_used:
            engine = "live_llm"
        else:
            engine = "offline_fallback"

        return {
            "routed_to": selected,
            "model": used_model,
            "engine": engine,
            "fallback_reason": fallback_reasons[0] if fallback_reasons else None,
            "latency_ms": round(total_latency_ms, 1),
            "total_tokens": total_tokens,
            "summary": "\n\n".join(summary_parts),
            "arduino": arduino_data,
            "coding": coding_data,
            "custom": custom_answers,
        }
