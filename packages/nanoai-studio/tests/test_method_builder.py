from __future__ import annotations

from pathlib import Path

import pytest

from nanoai_core import LLMResponse, MockLLMClient, ToolRegistry
from nanoai_studio import (
    ApplyMethodRequest,
    MethodBuilder,
    MethodRequest,
    OrderMethodRequest,
    ParamSpec,
    RegisterToolRequest,
    TestToolRequest,
    validate_safe_tool_ast,
)


def test_offline_project_method_generation_and_class_insertion(tmp_path: Path) -> None:
    target = tmp_path / "billing.py"
    target.write_text(
        "class Invoice:\n    def subtotal(self, amount: float) -> float:\n        return amount\n",
        encoding="utf-8",
    )

    builder = MethodBuilder(tmp_path)
    generated = builder.generate(
        MethodRequest(
            mode="project_method",
            name="calculate_discount",
            language="python",
            class_name="Invoice",
            target_file="billing.py",
            return_type="float",
            description="Apply percentage discount to price.",
            params=[
                ParamSpec(name="price", type="float"),
                ParamSpec(name="percent", type="float", default="10.0"),
            ],
            model="offline-engine",
        )
    )
    assert generated.engine == "offline_generator"
    assert generated.validation_ok is True
    assert "def calculate_discount(self, price: float, percent: float = 10.0)" in generated.code
    assert "test_calculate_discount" in generated.test_code

    applied = builder.apply_to_file(
        ApplyMethodRequest(
            target_file="billing.py",
            code=generated.code,
            class_name="Invoice",
        )
    )
    assert applied.created is False
    assert "+    def calculate_discount(" in applied.diff
    updated_src = target.read_text(encoding="utf-8")
    assert "    def calculate_discount(" in updated_src

    with pytest.raises(PermissionError):
        builder.apply_to_file(ApplyMethodRequest(target_file="../escape.py", code="x = 1\n"))


def test_live_llm_method_generation(tmp_path: Path) -> None:
    llm_reply = (
        "```python\n"
        "def double_value(x: int) -> int:\n"
        '    """Double an integer."""\n'
        "    return x * 2\n"
        "```\n\n"
        "```python\n"
        "def test_double_value() -> None:\n"
        "    assert double_value(4) == 8\n"
        "```\n"
    )
    builder = MethodBuilder(
        tmp_path,
        llm_factory=lambda _cfg: MockLLMClient(
            [LLMResponse(content=llm_reply, model="qwen2.5-coder")]
        ),
    )
    res = builder.generate(
        MethodRequest(
            mode="project_method",
            name="double_value",
            description="Double an integer.",
            params=[ParamSpec(name="x", type="int")],
            return_type="int",
        )
    )
    assert res.engine == "live_llm"
    assert res.model == "qwen2.5-coder"
    assert "return x * 2" in res.code
    assert "assert double_value(4) == 8" in res.test_code


def test_custom_tool_ast_safety_registration_persistence_and_execution(tmp_path: Path) -> None:
    bad_ok, bad_notes = validate_safe_tool_ast(
        "import os\ndef hack(x: str) -> str:\n    return str(os.listdir('.'))\n",
        "hack",
    )
    assert bad_ok is False
    assert any("Blocked import" in n for n in bad_notes)

    eval_ok, _ = validate_safe_tool_ast("def bad(x: str) -> str:\n    return str(eval(x))\n", "bad")
    assert eval_ok is False

    registry = ToolRegistry()
    builder = MethodBuilder(tmp_path, tool_registry=registry)

    gen = builder.generate(
        MethodRequest(
            mode="nanoai_tool",
            name="slugify_text",
            description="Convert text into a clean URL slug.",
            params=[ParamSpec(name="text", type="str")],
            return_type="str",
            model="offline-engine",
        )
    )
    assert gen.validation_ok is True

    info = builder.register_custom_tool(
        RegisterToolRequest(name="slugify_text", description=gen.name, code=gen.code)
    )
    assert info.name == "slugify_text"
    assert registry.get("slugify_text") is not None

    test_res = builder.test_custom_tool(
        TestToolRequest(name="slugify_text", arguments={"text": "Hello nanoAi World!"})
    )
    assert test_res.ok is True
    assert test_res.output == "hello-nanoai-world"

    # Reload in a fresh MethodBuilder instance to verify persistence
    reloaded = MethodBuilder(tmp_path, tool_registry=ToolRegistry())
    assert [t.name for t in reloaded.list_custom_tools()] == ["slugify_text"]
    reloaded_res = reloaded.test_custom_tool(
        TestToolRequest(name="slugify_text", arguments={"text": "Custom Tool Works"})
    )
    assert reloaded_res.ok is True
    assert reloaded_res.output == "custom-tool-works"

    assert reloaded.delete_custom_tool("slugify_text") is True
    assert reloaded.list_custom_tools() == []


def test_from_order_generates_working_functions(tmp_path: Path) -> None:
    builder = MethodBuilder(tmp_path, tool_registry=ToolRegistry())

    vat_res = builder.from_order(
        OrderMethodRequest(
            order="Create a function to calculate 14% VAT on a price",
            model="offline-engine",
        )
    )
    assert vat_res.inferred_request.name == "calculate_with_tax"
    assert vat_res.generated.validation_ok is True
    assert "14" in vat_res.generated.code

    phone_res = builder.from_order(
        OrderMethodRequest(
            order="Make a tool to validate an Egyptian phone number",
            model="offline-engine",
        )
    )
    assert phone_res.inferred_request.mode == "nanoai_tool"
    assert phone_res.inferred_request.name == "validate_phone"
    builder.register_custom_tool(
        RegisterToolRequest(
            name=phone_res.inferred_request.name,
            description=phone_res.order,
            code=phone_res.generated.code,
        )
    )
    run_ok = builder.test_custom_tool(
        TestToolRequest(name="validate_phone", arguments=phone_res.sample_arguments)
    )
    assert run_ok.ok is True
    assert run_ok.output == "true"

    ts_res = builder.from_order(
        OrderMethodRequest(
            order="Create a TypeScript function to validate email",
            model="offline-engine",
        )
    )
    assert ts_res.inferred_request.language == "typescript"
    assert "export function validate_email" in ts_res.generated.code
