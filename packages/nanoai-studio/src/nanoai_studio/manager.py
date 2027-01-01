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
from nanoai_studio.arduino import (
    ArduinoDesign,
    ComponentSpec,
    WireSpec,
    resolve_board,
    synthesize_arduino_offline,
    validate_arduino_design,
)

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
    "gate",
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
    base_url: str,
    api_key: str = "ollama",
    timeout: float = 1.5,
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


def _parse_arduino_design(
    raw: dict[str, Any],
    fallback: ArduinoDesign,
) -> ArduinoDesign | None:
    """Convert raw LLM JSON into a validated ArduinoDesign and run real DRC checks."""
    sketch = raw.get("sketch")
    if not isinstance(sketch, str) or not sketch.strip():
        return None

    board_name = str(raw.get("board") or fallback.board)
    board = resolve_board(board_name)

    components: list[ComponentSpec] = []
    raw_components = raw.get("components")
    if isinstance(raw_components, list):
        for item in raw_components:
            if isinstance(item, dict) and item.get("name"):
                components.append(
                    ComponentSpec(
                        id=str(item.get("id") or ""),
                        name=str(item["name"]),
                        qty=int(item.get("qty") or 1),
                        spec=str(item.get("spec") or ""),
                    )
                )
    if not components:
        components = list(fallback.components)

    wires: list[WireSpec] = []
    raw_wires = raw.get("wires")
    if isinstance(raw_wires, list):
        for item in raw_wires:
            if isinstance(item, dict) and item.get("from") and item.get("to"):
                wires.append(
                    WireSpec(
                        **{
                            "from": str(item["from"]),
                            "to": str(item["to"]),
                            "color": str(item.get("color") or "Blue"),
                        }
                    )
                )
    if not wires:
        wires = list(fallback.wires)

    design = ArduinoDesign(
        title=str(raw.get("title") or fallback.title),
        board=board.name,
        board_id=board.id,
        preset=str(raw.get("preset") or fallback.preset),
        components=components,
        wires=wires,
        sketch=sketch,
    )
    design.checks = validate_arduino_design(design)
    return design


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
                    "You are the Arduino Nano-AI hardware specialist supporting Arduino Uno, "
                    "Arduino Nano, and ESP32. Respond ONLY with a valid JSON object containing "
                    "keys: title (string), board ('Arduino Uno'|'Arduino Nano'|'ESP32'), preset "
                    "('temp_alarm'|'distance'|'custom'), components (list of {name, qty, spec}), "
                    "wires (list of {from, to, color}), and sketch (compilable Arduino .ino code). "
                    "Always include a 220-330 ohm resistor for any LED and match 3.3V vs 5V logic."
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
        self,
        config: LLMConfig,
        system_prompt: str,
        user_prompt: str,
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

        arduino_design: ArduinoDesign | None = None
        drc_repaired = False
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
                    candidate = _parse_arduino_design(parsed, offline_design) if parsed else None
                    if candidate is not None:
                        live_used = True
                        # Automatic DRC self-fix retry if electrical/pinout errors were detected
                        errors = [c for c in candidate.checks if c.status == "error"]
                        if errors:
                            err_text = "\n".join(f"- {e.rule}: {e.detail}" for e in errors)
                            fix_prompt = (
                                f"Fix these electrical/pinout DRC errors in your circuit for "
                                f"'{req.prompt}' and return ONLY the corrected JSON object:\n"
                                f"{err_text}\n\n"
                                f"Previous design JSON:\n{json.dumps(candidate.to_payload())}"
                            )
                            try:
                                fix_raw, fix_lat, fix_tok = self._call_llm(
                                    cfg,
                                    helper.system_prompt,
                                    fix_prompt,
                                )
                                total_latency_ms += fix_lat
                                total_tokens += fix_tok
                                fix_parsed = _extract_json_object(fix_raw)
                                repaired = (
                                    _parse_arduino_design(fix_parsed, offline_design)
                                    if fix_parsed
                                    else None
                                )
                                if repaired is not None:
                                    candidate = repaired
                                    drc_repaired = not any(
                                        c.status == "error" for c in repaired.checks
                                    )
                            except LLMError:
                                pass
                        arduino_design = candidate
                    else:
                        arduino_design = offline_design
                        fallback_reasons.append(
                            "Model returned non-JSON Arduino output; used offline circuit engine."
                        )
                except LLMError as exc:
                    arduino_design = offline_design
                    fallback_reasons.append(str(exc))
            else:
                arduino_design = offline_design

            err_count = sum(1 for c in arduino_design.checks if c.status == "error")
            check_note = (
                f"{len(arduino_design.checks)} safety checks passed"
                if err_count == 0
                else f"{err_count} safety error(s) flagged"
            )
            summary_parts.append(
                f"Arduino Nano-AI designed **{arduino_design.title}** "
                f"({len(arduino_design.components)} parts, {len(arduino_design.wires)} wires, "
                f"{check_note})."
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
                        cfg,
                        helper.system_prompt,
                        context_prompt,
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

        arduino_payload = arduino_design.to_payload() if arduino_design is not None else None
        if arduino_payload is not None:
            arduino_payload["drc_repaired"] = drc_repaired

        return {
            "routed_to": selected,
            "model": used_model,
            "engine": engine,
            "fallback_reason": fallback_reasons[0] if fallback_reasons else None,
            "latency_ms": round(total_latency_ms, 1),
            "total_tokens": total_tokens,
            "summary": "\n\n".join(summary_parts),
            "arduino": arduino_payload,
            "coding": coding_data,
            "custom": custom_answers,
        }
