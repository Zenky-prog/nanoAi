from __future__ import annotations

from pathlib import Path

from nanoai_core import LLMResponse, MockLLMClient
from nanoai_studio import CodeGenerator, CodeOrderRequest, detect_target_language


def test_arabic_and_english_code_orders_offline(tmp_path: Path) -> None:
    gen = CodeGenerator(tmp_path)

    ar_tax = gen.generate(
        CodeOrderRequest(
            request="اعمل دالة تحسب ضريبة 14% على السعر",
            model="offline-engine",
        )
    )
    assert ar_tax.language == "python"
    assert ar_tax.syntax_ok is True
    assert "def calculate_with_tax(" in ar_tax.code
    assert "14" in ar_tax.code

    ar_phone = gen.generate(
        CodeOrderRequest(
            request="تحقق من صحة رقم هاتف مصري",
            model="offline-engine",
        )
    )
    assert ar_phone.language == "python"
    assert "def validate_phone(" in ar_phone.code

    ts_email = gen.generate(
        CodeOrderRequest(
            request="TypeScript function to validate email",
            model="offline-engine",
        )
    )
    assert ts_email.language == "typescript"
    assert "export function validateEmail(" in ts_email.code

    sql_orders = gen.generate(
        CodeOrderRequest(
            request="استعلام SQL لحساب مبيعات جدول الطلبات",
            model="offline-engine",
        )
    )
    assert sql_orders.language == "sql"
    assert "CREATE TABLE IF NOT EXISTS orders" in sql_orders.code

    assert detect_target_language("كود لغة جو بسيط") == "go"
    assert detect_target_language("صفحة HTML لتسجيل الدخول") == "html"


def test_code_generator_strips_fences_from_live_llm(tmp_path: Path) -> None:
    reply = "```python\ndef square(x: int) -> int:\n    return x * x\n```"
    gen = CodeGenerator(
        tmp_path,
        llm_factory=lambda _cfg: MockLLMClient([LLMResponse(content=reply, model="qwen2.5-coder")]),
    )
    res = gen.generate(CodeOrderRequest(request="Return square of an integer"))
    assert res.engine == "live_llm"
    assert res.syntax_ok is True
    assert res.code == "def square(x: int) -> int:\n    return x * x\n"
