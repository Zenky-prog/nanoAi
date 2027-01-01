from __future__ import annotations

import ast
import difflib
import json
import math
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, Field

from nanoai_core import (
    LLMClient,
    LLMConfig,
    LLMError,
    Message,
    OpenAICompatibleClient,
    ToolCall,
    ToolRegistry,
    WorkspaceSandbox,
    tool,
)

MethodMode = Literal["project_method", "nanoai_tool"]
MethodLanguage = Literal["python", "typescript", "go", "rust", "cpp", "arduino"]
LLMFactory = Callable[[LLMConfig], LLMClient]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_BLOCKED_IMPORTS = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "ctypes",
    "importlib",
    "pathlib",
    "urllib",
    "http",
    "ftplib",
    "pickle",
    "marshal",
    "builtins",
}

_BLOCKED_CALLS = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
}

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
}

_SAFE_ALLOWED_IMPORTS: dict[str, Any] = {
    "math": math,
    "re": re,
    "json": json,
}


class ParamSpec(BaseModel):
    """Parameter definition for a generated method or tool."""

    name: str
    type: str = "str"
    default: str | None = None


class MethodRequest(BaseModel):
    """Input payload for generating a project method or a callable nanoAi @tool."""

    mode: MethodMode = "project_method"
    name: str
    description: str
    language: MethodLanguage = "python"
    params: list[ParamSpec] = Field(default_factory=list)
    return_type: str = "str"
    class_name: str | None = None
    target_file: str | None = None
    model: str | None = None
    base_url: str | None = None


class GeneratedMethod(BaseModel):
    """Output returned by MethodBuilder.generate()."""

    mode: MethodMode
    name: str
    language: MethodLanguage
    code: str
    test_code: str
    engine: Literal["live_llm", "offline_generator"]
    model: str
    latency_ms: float = 0.0
    fallback_reason: str | None = None
    validation_ok: bool = True
    validation_notes: list[str] = Field(default_factory=list)


class ApplyMethodRequest(BaseModel):
    """Request to insert generated code into a file inside the workspace."""

    target_file: str
    code: str
    class_name: str | None = None


class ApplyMethodResult(BaseModel):
    """Result of inserting generated code into a workspace file."""

    path: str
    created: bool
    diff: str


class RegisterToolRequest(BaseModel):
    """Request to validate, persist, and register a Python @tool method."""

    name: str
    description: str
    code: str


class CustomToolInfo(BaseModel):
    """Metadata describing a registered custom nanoAi @tool."""

    name: str
    description: str
    code: str
    file_path: str
    input_schema: dict[str, Any] = Field(default_factory=dict)


class TestToolRequest(BaseModel):
    """Request to invoke a registered custom @tool with sample arguments."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TestToolResult(BaseModel):
    """Result of executing a registered custom @tool."""

    name: str
    ok: bool
    output: str


def _validate_identifier(name: str, label: str = "Method name") -> str:
    cleaned = name.strip()
    if not _IDENT_RE.match(cleaned):
        raise ValueError(
            f"{label} '{name}' must be a valid identifier (letters, digits, underscore)."
        )
    return cleaned


def validate_python_syntax(code: str) -> tuple[bool, list[str]]:
    """Verify generated Python source parses cleanly with ast.parse."""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, [f"Python syntax error on line {exc.lineno}: {exc.msg}"]
    return True, ["Python AST syntax valid."]


def validate_safe_tool_ast(code: str, expected_name: str) -> tuple[bool, list[str]]:
    """Validate that a dynamically registered @tool is syntactically valid and sandbox-safe."""
    notes: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"Syntax error on line {exc.lineno}: {exc.msg}"]

    func_names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            func_names.append(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _BLOCKED_IMPORTS or root_mod not in _SAFE_ALLOWED_IMPORTS:
                    notes.append(f"Blocked import '{alias.name}' in custom tool.")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in _BLOCKED_IMPORTS or root_mod not in _SAFE_ALLOWED_IMPORTS:
                notes.append(f"Blocked import from '{node.module}' in custom tool.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALLS:
                notes.append(f"Blocked builtin call '{node.func.id}()' in custom tool.")
            elif isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                notes.append(f"Blocked dunder attribute call '.{node.func.attr}()'.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            notes.append(f"Blocked dunder attribute access '.{node.attr}'.")

    if expected_name not in func_names:
        notes.append(f"Expected function definition 'def {expected_name}(...)' not found.")

    if notes:
        return False, notes
    return True, ["AST syntax & safety sandbox checks passed (only math/re/json allowed)."]


def _format_py_params(params: list[ParamSpec], include_self: bool) -> str:
    parts: list[str] = ["self"] if include_self else []
    for p in params:
        p_name = _validate_identifier(p.name, "Parameter name")
        p_type = (p.type or "Any").strip()
        if p.default is not None and p.default.strip() != "":
            parts.append(f"{p_name}: {p_type} = {p.default.strip()}")
        else:
            parts.append(f"{p_name}: {p_type}")
    return ", ".join(parts)


def _infer_python_body(req: MethodRequest) -> tuple[str, str]:
    """Deterministic offline synthesizer for idiomatic Python methods and tests."""
    desc = req.description.lower()
    name_low = req.name.lower()
    combined = f"{name_low} {desc}"
    p_names = [p.name for p in req.params]
    first = p_names[0] if p_names else "value"
    second = p_names[1] if len(p_names) > 1 else None

    if "discount" in combined and second:
        body = (
            f"if {second} < 0 or {second} > 100:\n"
            f'    raise ValueError("Discount percentage must be between 0 and 100.")\n'
            f"return round(float({first}) * (1.0 - float({second}) / 100.0), 2)"
        )
        test_call = f"{req.name}(100.0, 20.0) == 80.0"
        return body, test_call

    if ("celsius" in combined and "fahrenheit" in combined) or "c_to_f" in combined:
        body = f"return round((float({first}) * 9.0 / 5.0) + 32.0, 2)"
        test_call = f"{req.name}(25.0) == 77.0"
        return body, test_call

    if "slug" in combined:
        body = (
            f'cleaned = re.sub(r"[^a-z0-9]+", "-", str({first}).strip().lower())\n'
            'return cleaned.strip("-")'
        )
        test_call = f'{req.name}("Hello nanoAi World!") == "hello-nanoai-world"'
        return body, test_call

    if any(k in combined for k in ("dedupe", "unique", "duplicate")):
        body = f"return list(dict.fromkeys({first}))"
        test_call = f"{req.name}([3, 1, 3, 2, 1]) == [3, 1, 2]"
        return body, test_call

    if "word" in combined and any(k in combined for k in ("count", "stat")):
        body = (
            f"words = [w for w in str({first}).split() if w]\n"
            'return {"words": len(words), "chars": len(str('
            + first
            + ')), "unique_words": len(set(w.lower() for w in words))}'
        )
        test_call = f'{req.name}("nanoAi builds tools")["words"] == 3'
        return body, test_call

    if "email" in combined and any(k in combined for k in ("valid", "check")):
        body = f'return bool(re.match(r"^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$", str({first}).strip()))'
        test_call = f'{req.name}("dev@nanoai.org") is True'
        return body, test_call

    if any(k in combined for k in ("sum", "add", "total")) and second:
        body = f"return {first} + {second}"
        test_call = f"{req.name}(2, 3) == 5"
        return body, test_call

    if "average" in combined or "mean" in combined:
        body = (
            f"items = list({first})\n"
            f'if not items:\n    raise ValueError("Cannot compute average of empty sequence.")\n'
            f"return sum(items) / len(items)"
        )
        test_call = f"{req.name}([2, 4, 6]) == 4.0"
        return body, test_call

    ret = req.return_type.strip()
    if ret in ("int", "float"):
        body = f"return {ret}(0)"
        test_call = f"isinstance({req.name}({', '.join('0' for _ in p_names)}), {ret})"
    elif ret == "bool":
        body = f"return bool({first})" if p_names else "return True"
        test_call = f"isinstance({req.name}({', '.join('True' for _ in p_names)}), bool)"
    elif ret.startswith("list"):
        body = f"return list({first})" if p_names else "return []"
        test_call = f"isinstance({req.name}({', '.join('[]' for _ in p_names)}), list)"
    elif ret.startswith("dict"):
        args_repr = ", ".join(f'"{p}": {p}' for p in p_names)
        body = f"return {{{args_repr}}}"
        test_call = f"isinstance({req.name}({', '.join(repr('x') for _ in p_names)}), dict)"
    else:
        summary_expr = (
            " + ' | ' + ".join(f"str({p})" for p in p_names) if p_names else repr(req.description)
        )
        body = f"return {summary_expr}"
        test_call = f"isinstance({req.name}({', '.join(repr('sample') for _ in p_names)}), str)"
    return body, test_call


def _generate_offline(req: MethodRequest) -> tuple[str, str]:
    name = _validate_identifier(req.name)
    lang: MethodLanguage = "python" if req.mode == "nanoai_tool" else req.language

    if lang == "python":
        include_self = bool(req.class_name) and req.mode == "project_method"
        sig = _format_py_params(req.params, include_self=include_self)
        body, test_expr = _infer_python_body(req)
        needs_re = "re." in body
        header = "import re\n\n" if needs_re else ""
        indented_body = "\n".join(f"    {line}" for line in body.splitlines())
        doc = req.description.replace('"', "'")
        fn_code = (
            f'{header}def {name}({sig}) -> {req.return_type}:\n    """{doc}"""\n{indented_body}\n'
        )
        if include_self and req.class_name:
            test_code = (
                f"def test_{name}() -> None:\n"
                f"    obj = {req.class_name}()\n"
                f"    assert obj.{test_expr}\n"
            )
        else:
            test_code = f"def test_{name}() -> None:\n    assert {test_expr}\n"
        return fn_code, test_code

    if lang == "typescript":
        ts_params = ", ".join(
            f"{p.name}: {p.type or 'string'}" + (f" = {p.default}" if p.default else "")
            for p in req.params
        )
        ret = req.return_type or "string"
        code = (
            f"/** {req.description} */\n"
            f"export function {name}({ts_params}): {ret} {{\n"
            f"  // Auto-generated by nanoAi Method Builder\n"
            f"  return ({req.params[0].name if req.params else '""'}) as unknown as {ret};\n"
            f"}}\n"
        )
        test_code = (
            f"import {{ {name} }} from './{name}';\n\n"
            f"test('{name} executes', () => {{\n"
            f"  expect({name}).toBeDefined();\n"
            f"}});\n"
        )
        return code, test_code

    if lang == "go":
        go_params = ", ".join(f"{p.name} {p.type or 'string'}" for p in req.params)
        ret = req.return_type or "string"
        recv = f"(s *{req.class_name}) " if req.class_name else ""
        code = (
            f"// {name}: {req.description}\n"
            f"func {recv}{name}({go_params}) {ret} {{\n"
            f"\tvar result {ret}\n"
            f"\treturn result\n"
            f"}}\n"
        )
        test_code = (
            f"func Test{name[:1].upper() + name[1:]}(t *testing.T) {{\n"
            f"\t// Verify {name} behavior\n"
            f"}}\n"
        )
        return code, test_code

    if lang == "rust":
        rs_params = ", ".join(f"{p.name}: {p.type or '&str'}" for p in req.params)
        ret = req.return_type or "String"
        code = (
            f"/// {req.description}\n"
            f"pub fn {name}({rs_params}) -> {ret} {{\n"
            f"    Default::default()\n"
            f"}}\n"
        )
        test_code = (
            f"#[cfg(test)]\nmod tests {{\n"
            f"    use super::*;\n"
            f"    #[test]\n"
            f"    fn test_{name}() {{\n"
            f"        let _ = {name};\n"
            f"    }}\n"
            f"}}\n"
        )
        return code, test_code

    # C++ / Arduino
    cpp_params = ", ".join(f"{p.type or 'int'} {p.name}" for p in req.params)
    ret = req.return_type or "void"
    body_ret = "" if ret == "void" else f"  return {ret}{{}};\n"
    code = f"// {req.description}\n{ret} {name}({cpp_params}) {{\n{body_ret}}}\n"
    test_code = f"// Smoke check for {name}()\nvoid test_{name}() {{\n  // Call {name}(...)\n}}\n"
    return code, test_code


def _extract_code_blocks(text: str) -> tuple[str, str]:
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", text, flags=re.S)
    if len(blocks) >= 2:
        return blocks[0].strip() + "\n", blocks[1].strip() + "\n"
    if len(blocks) == 1:
        return blocks[0].strip() + "\n", ""
    return text.strip() + "\n", ""


def _build_safe_tool_callable(code: str, name: str) -> Callable[..., Any]:
    """Compile and extract a sandbox-validated Python function for ToolRegistry."""
    ok, notes = validate_safe_tool_ast(code, name)
    if not ok:
        raise ValueError("; ".join(notes))

    def _safe_import(
        mod_name: str,
        globals_dict: Any = None,
        locals_dict: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        del globals_dict, locals_dict, fromlist, level
        if mod_name in _SAFE_ALLOWED_IMPORTS:
            return _SAFE_ALLOWED_IMPORTS[mod_name]
        raise ImportError(f"Import '{mod_name}' is not allowed in custom nanoAi tools.")

    namespace: dict[str, Any] = {
        "__builtins__": {**_SAFE_BUILTINS, "__import__": _safe_import},
        "math": math,
        "re": re,
        "json": json,
    }
    compiled = compile(code, filename=f"<nanoai_tool:{name}>", mode="exec")
    exec(compiled, namespace, namespace)  # noqa: S102
    fn = namespace.get(name)
    if not callable(fn):
        raise ValueError(f"Function '{name}' was not defined after compilation.")
    return cast(Callable[..., Any], fn)


class MethodBuilder:
    """Generates project methods and dynamically registers safe callable nanoAi @tools."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        tool_registry: ToolRegistry | None = None,
        default_llm_config: LLMConfig | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.sandbox = WorkspaceSandbox(self.workspace_dir)
        self.tool_registry = tool_registry or ToolRegistry()
        self.default_llm = default_llm_config or LLMConfig.from_env(self.workspace_dir / ".env")
        self._llm_factory: LLMFactory = llm_factory or OpenAICompatibleClient
        self.custom_tools_dir = self.workspace_dir / ".nanoai" / "custom_tools"
        self._custom_tools: dict[str, CustomToolInfo] = {}
        self._load_persisted_tools()

    def _load_persisted_tools(self) -> None:
        if not self.custom_tools_dir.is_dir():
            return
        for meta_path in sorted(self.custom_tools_dir.glob("*.json")):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                code_path = self.custom_tools_dir / f"{raw['name']}.py"
                if not code_path.is_file():
                    continue
                code = code_path.read_text(encoding="utf-8")
                fn = _build_safe_tool_callable(code, str(raw["name"]))
                spec = self.tool_registry.register(
                    tool(name=str(raw["name"]), description=str(raw.get("description", "")))(fn)
                )
                self._custom_tools[spec.name] = CustomToolInfo(
                    name=spec.name,
                    description=spec.description,
                    code=code,
                    file_path=code_path.relative_to(self.workspace_dir).as_posix(),
                    input_schema=spec.to_mcp_tool()["inputSchema"],
                )
            except Exception:
                continue

    def generate(self, req: MethodRequest) -> GeneratedMethod:
        """Generate a method or nanoAi @tool using a live LLM or offline synthesizer."""
        clean_name = _validate_identifier(req.name)
        lang: MethodLanguage = "python" if req.mode == "nanoai_tool" else req.language
        req_clean = req.model_copy(update={"name": clean_name, "language": lang})

        use_offline = req.model == "offline-engine"
        fallback_reason: str | None = None
        started = time.perf_counter()

        if not use_offline:
            cfg = LLMConfig(
                base_url=req.base_url or self.default_llm.base_url,
                model=req.model or self.default_llm.model,
                api_key=self.default_llm.api_key,
                temperature=0.15,
                timeout_seconds=min(self.default_llm.timeout_seconds, 20.0),
            )
            params_desc = (
                ", ".join(
                    f"{p.name}: {p.type}" + (f" = {p.default}" if p.default else "")
                    for p in req_clean.params
                )
                or "(none)"
            )
            tool_rules = (
                "This will be registered as a sandboxed nanoAi @tool: write a standalone typed "
                "Python function using pure Python and optionally math/re/json (no os/sys/open)."
                if req_clean.mode == "nanoai_tool"
                else (
                    f"Target language: {lang}. "
                    f"Optional class: {req_clean.class_name or 'standalone'}."
                )
            )
            prompt = (
                f"Generate a clean, production-ready method named `{clean_name}`.\n"
                f"Description: {req_clean.description}\n"
                f"Parameters: {params_desc}\n"
                f"Return type: {req_clean.return_type}\n"
                f"{tool_rules}\n"
                "Respond with EXACTLY two fenced code blocks: first the method implementation, "
                "second a concise unit test."
            )
            try:
                client = self._llm_factory(cfg)
                resp = client.chat(
                    [
                        Message(
                            role="system",
                            content=(
                                "You are nanoAi Method Builder. "
                                "Write concise, typed, idiomatic code."
                            ),
                        ),
                        Message(role="user", content=prompt),
                    ]
                )
                code, test_code = _extract_code_blocks(resp.content)
                if not test_code:
                    _, test_code = _generate_offline(req_clean)
                ok, notes = (
                    validate_safe_tool_ast(code, clean_name)
                    if req_clean.mode == "nanoai_tool"
                    else (
                        validate_python_syntax(code)
                        if lang == "python"
                        else (True, [f"Generated {lang} method."])
                    )
                )
                return GeneratedMethod(
                    mode=req_clean.mode,
                    name=clean_name,
                    language=lang,
                    code=code,
                    test_code=test_code,
                    engine="live_llm",
                    model=resp.model or cfg.model,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    validation_ok=ok,
                    validation_notes=notes,
                )
            except (LLMError, OSError, ValueError) as exc:
                fallback_reason = str(exc)

        code, test_code = _generate_offline(req_clean)
        ok, notes = (
            validate_safe_tool_ast(code, clean_name)
            if req_clean.mode == "nanoai_tool"
            else (
                validate_python_syntax(code)
                if lang == "python"
                else (True, [f"Generated {lang} method template."])
            )
        )
        return GeneratedMethod(
            mode=req_clean.mode,
            name=clean_name,
            language=lang,
            code=code,
            test_code=test_code,
            engine="offline_generator",
            model="offline-engine",
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            fallback_reason=fallback_reason,
            validation_ok=ok,
            validation_notes=notes,
        )

    def apply_to_file(self, req: ApplyMethodRequest) -> ApplyMethodResult:
        """Insert a generated method cleanly into a workspace-sandboxed file."""
        target = self.sandbox.resolve(req.target_file)
        created = not target.exists()
        original = target.read_text(encoding="utf-8") if target.is_file() else ""
        snippet = req.code.rstrip() + "\n"

        if req.class_name and target.suffix == ".py" and original.strip():
            updated = _insert_into_python_class(original, req.class_name, snippet)
        else:
            sep = "\n\n" if original.strip() else ""
            updated = original.rstrip() + sep + snippet if original.strip() else snippet

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(updated, encoding="utf-8")
        rel = target.relative_to(self.workspace_dir).as_posix()
        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(),
                updated.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
            )
        )
        return ApplyMethodResult(path=rel, created=created, diff="\n".join(diff_lines))

    def register_custom_tool(self, req: RegisterToolRequest) -> CustomToolInfo:
        """Validate, persist, and register a safe callable @tool into nanoAi."""
        clean_name = _validate_identifier(req.name, "Tool name")
        fn = _build_safe_tool_callable(req.code, clean_name)
        spec = self.tool_registry.register(
            tool(
                name=clean_name, description=req.description.strip() or f"Custom tool {clean_name}"
            )(fn)
        )

        self.custom_tools_dir.mkdir(parents=True, exist_ok=True)
        code_path = self.custom_tools_dir / f"{clean_name}.py"
        meta_path = self.custom_tools_dir / f"{clean_name}.json"
        code_path.write_text(req.code.rstrip() + "\n", encoding="utf-8")
        meta_path.write_text(
            json.dumps({"name": clean_name, "description": spec.description}, indent=2),
            encoding="utf-8",
        )

        info = CustomToolInfo(
            name=spec.name,
            description=spec.description,
            code=req.code.rstrip() + "\n",
            file_path=code_path.relative_to(self.workspace_dir).as_posix(),
            input_schema=spec.to_mcp_tool()["inputSchema"],
        )
        self._custom_tools[spec.name] = info
        return info

    def list_custom_tools(self) -> list[CustomToolInfo]:
        return list(self._custom_tools.values())

    def test_custom_tool(self, req: TestToolRequest) -> TestToolResult:
        res = self.tool_registry.execute(
            ToolCall(id="studio_test", name=req.name, arguments=req.arguments)
        )
        return TestToolResult(name=req.name, ok=res.ok, output=res.output)

    def delete_custom_tool(self, name: str) -> bool:
        removed = self._custom_tools.pop(name, None) is not None
        self.tool_registry._tools.pop(name, None)
        for ext in (".py", ".json"):
            p = self.custom_tools_dir / f"{name}{ext}"
            if p.is_file():
                p.unlink()
                removed = True
        return removed


def _insert_into_python_class(source: str, class_name: str, method_code: str) -> str:
    """Insert an indented method at the end of a target Python class definition."""
    tree = ast.parse(source)
    target_cls: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            target_cls = node
            break
    if target_cls is None or target_cls.end_lineno is None:
        return source.rstrip() + "\n\n" + method_code

    lines = source.splitlines()
    indented = [f"    {ln}" if ln.strip() else "" for ln in method_code.rstrip().splitlines()]
    insert_at = target_cls.end_lineno
    new_lines = lines[:insert_at] + [""] + indented + lines[insert_at:]
    return "\n".join(new_lines) + "\n"
