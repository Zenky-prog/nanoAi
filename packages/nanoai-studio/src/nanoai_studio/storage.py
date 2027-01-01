from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nanoai_studio.manager import HelperSpec


class StudioStorage:
    """Zero-dependency SQLite persistence for saved helpers and Master Manager runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS helpers (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    field TEXT NOT NULL,
                    model TEXT NOT NULL,
                    base_url TEXT,
                    system_prompt TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'ready'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    title TEXT NOT NULL,
                    routed_to TEXT NOT NULL,
                    model TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def load_helpers(self) -> list[HelperSpec]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, field, model, base_url, system_prompt, status FROM helpers"
            ).fetchall()
        return [
            HelperSpec(
                id=str(row["id"]),
                name=str(row["name"]),
                field=str(row["field"]),
                model=str(row["model"]),
                base_url=str(row["base_url"]) if row["base_url"] is not None else None,
                system_prompt=str(row["system_prompt"] or ""),
                status=str(row["status"] or "ready"),
            )
            for row in rows
        ]

    def save_helper(self, helper: HelperSpec) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO helpers (id, name, field, model, base_url, system_prompt, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    field = excluded.field,
                    model = excluded.model,
                    base_url = excluded.base_url,
                    system_prompt = excluded.system_prompt,
                    status = excluded.status
                """,
                (
                    helper.id,
                    helper.name,
                    helper.field,
                    helper.model,
                    helper.base_url,
                    helper.system_prompt,
                    helper.status,
                ),
            )

    def save_run(self, prompt: str, result: dict[str, Any]) -> int:
        arduino = result.get("arduino")
        if isinstance(arduino, dict) and arduino.get("title"):
            title = str(arduino["title"])
        else:
            title = prompt.strip()[:72]

        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        routed = json.dumps(result.get("routed_to") or [])
        payload_json = json.dumps(result)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO runs (created_at, prompt, title, routed_to, model, engine, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    prompt,
                    title,
                    routed,
                    str(result.get("model") or ""),
                    str(result.get("engine") or "offline"),
                    payload_json,
                ),
            )
            row_id = cursor.lastrowid
        return int(row_id) if row_id is not None else 0

    def list_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, prompt, title, routed_to, model, engine, payload_json
                FROM runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(str(row["payload_json"]))
            items.append(
                {
                    "id": int(row["id"]),
                    "created_at": str(row["created_at"]),
                    "prompt": str(row["prompt"]),
                    "title": str(row["title"]),
                    "routed_to": json.loads(str(row["routed_to"])),
                    "model": str(row["model"]),
                    "engine": str(row["engine"]),
                    "has_arduino": payload.get("arduino") is not None,
                }
            )
        return items

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, created_at, prompt, title, routed_to, model, engine, payload_json
                FROM runs
                WHERE id = ?
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        payload: dict[str, Any] = json.loads(str(row["payload_json"]))
        payload["run_id"] = int(row["id"])
        payload["created_at"] = str(row["created_at"])
        payload["prompt"] = str(row["prompt"])
        payload["title"] = str(row["title"])
        return payload

    def delete_run(self, run_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return cursor.rowcount > 0
