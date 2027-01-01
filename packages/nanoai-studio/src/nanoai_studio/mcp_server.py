from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from nanoai_core import ToolCall, ToolRegistry, register_coding_tools
from nanoai_index import CodebaseIndex, generate_block_diagram, register_index_tools
from nanoai_review import review_workspace

MCP_PROTOCOL_VERSION = "2024-11-05"


class NanoAIMCPServer:
    """Zero-dependency JSON-RPC 2.0 MCP server exposing nanoAi tools & resources to IDEs."""

    def __init__(self, workspace_dir: Path, *, allow_write: bool = False) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.registry = ToolRegistry()
        register_coding_tools(
            self.registry,
            self.workspace_dir,
            allow_write=allow_write,
            allow_shell=False,
        )
        register_index_tools(self.registry, self.workspace_dir)

        def review_git_diff(staged: bool = False, base_ref: str | None = None) -> str:
            """Run nanoAi static security and bug code review on the workspace git diff."""
            report = review_workspace(
                self.workspace_dir,
                staged=staged,
                base_ref=base_ref,
                use_llm=False,
            )
            return report.to_markdown()

        self.registry.register(review_git_diff)

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 MCP message and return a response dict (or None)."""
        req_id = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": "nanoai-mcp", "version": "0.1.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.registry.mcp_schemas()},
            }

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            result = self.registry.execute(
                ToolCall(id=str(req_id or "mcp"), name=tool_name, arguments=arguments)
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": result.output}],
                    "isError": not result.ok,
                },
            }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": "nanoai://repo-map",
                            "name": "nanoAi Repository Map",
                            "description": "Compact multi-language symbol map of the workspace.",
                            "mimeType": "text/plain",
                        },
                        {
                            "uri": "nanoai://block-diagram",
                            "name": "nanoAi Application Block Diagram",
                            "description": "Mermaid architecture block diagram of the workspace.",
                            "mimeType": "text/plain",
                        },
                    ]
                },
            }

        if method == "resources/read":
            uri = str(params.get("uri", ""))
            if uri == "nanoai://repo-map":
                repo_map = CodebaseIndex.build(self.workspace_dir).repo_map()
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "contents": [{"uri": uri, "mimeType": "text/plain", "text": repo_map}]
                    },
                }
            if uri == "nanoai://block-diagram":
                diagram_text = generate_block_diagram(
                    CodebaseIndex.build(self.workspace_dir)
                ).to_mermaid()
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "contents": [{"uri": uri, "mimeType": "text/plain", "text": diagram_text}]
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(
        self,
        stdin: TextIO = sys.stdin,
        stdout: TextIO = sys.stdout,
    ) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP messages over stdio."""
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                stdout.write(json.dumps(err) + "\n")
                stdout.flush()
                continue
            response = self.handle_request(payload)
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()
