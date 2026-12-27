from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_type_hints, overload

from pydantic import BaseModel, ValidationError, create_model

from nanoai_core.models import ToolCall, ToolExecutionResult


def _build_args_model(func: Callable[..., Any], tool_name: str) -> type[BaseModel]:
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    fields: dict[str, Any] = {}
    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation: Any = hints.get(param_name, Any)
        if param.default is inspect.Parameter.empty:
            fields[param_name] = (annotation, ...)
        else:
            fields[param_name] = (annotation, param.default)

    return create_model(f"{tool_name}_Args", **fields)


def _format_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    try:
        return json.dumps(value, ensure_ascii=False)
    except TypeError:
        return str(value)


@dataclass(frozen=True)
class ToolSpec:
    """Validated metadata and callable wrapper for a registered tool."""

    name: str
    description: str
    func: Callable[..., Any]
    args_model: type[BaseModel]

    def to_openai_tool(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    def to_mcp_tool(self) -> dict[str, Any]:
        """Export an MCP-compatible tool descriptor."""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": schema,
        }

    def invoke(self, arguments: dict[str, Any]) -> str:
        validated = self.args_model.model_validate(arguments)
        kwargs = {
            field_name: getattr(validated, field_name)
            for field_name in self.args_model.model_fields
        }
        return _format_output(self.func(**kwargs))


@overload
def tool(func: Callable[..., Any]) -> ToolSpec: ...


@overload
def tool(
    func: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Callable[[Callable[..., Any]], ToolSpec]: ...


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> ToolSpec | Callable[[Callable[..., Any]], ToolSpec]:
    """Decorator converting a typed Python function into a ToolSpec."""

    def _wrap(fn: Callable[..., Any]) -> ToolSpec:
        tool_name = name or fn.__name__
        doc = inspect.getdoc(fn) or ""
        tool_description = description or doc or f"Execute {tool_name}."
        args_model = _build_args_model(fn, tool_name)
        return ToolSpec(
            name=tool_name,
            description=tool_description,
            func=fn,
            args_model=args_model,
        )

    if func is not None:
        return _wrap(func)
    return _wrap


class ToolRegistry:
    """Named collection of ToolSpecs supporting OpenAI & MCP schema export."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        item: ToolSpec | Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> ToolSpec:
        if isinstance(item, ToolSpec):
            spec = item
        else:
            spec = tool(name=name, description=description)(item)
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self._tools.values()]

    def mcp_schemas(self) -> list[dict[str, Any]]:
        return [spec.to_mcp_tool() for spec in self._tools.values()]

    def execute(self, tool_call: ToolCall) -> ToolExecutionResult:
        spec = self._tools.get(tool_call.name)
        if spec is None:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                ok=False,
                output=f"Error: unknown tool '{tool_call.name}'.",
            )
        try:
            output = spec.invoke(tool_call.arguments)
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                ok=True,
                output=output,
            )
        except ValidationError as exc:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                ok=False,
                output=f"Validation error for '{tool_call.name}': {exc}",
            )
        except Exception as exc:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                ok=False,
                output=f"Tool '{tool_call.name}' failed: {exc}",
            )
