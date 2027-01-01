from __future__ import annotations

import ast
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from nanoai_core import LLMClient, LLMConfig, LLMError, Message, OpenAICompatibleClient

CodeLanguage = Literal[
    "auto",
    "python",
    "typescript",
    "javascript",
    "go",
    "rust",
    "cpp",
    "sql",
    "html",
]
ResolvedLanguage = Literal[
    "python",
    "typescript",
    "javascript",
    "go",
    "rust",
    "cpp",
    "sql",
    "html",
]
LLMFactory = Callable[[LLMConfig], LLMClient]

_EXT_BY_LANG: dict[ResolvedLanguage, str] = {
    "python": "py",
    "typescript": "ts",
    "javascript": "js",
    "go": "go",
    "rust": "rs",
    "cpp": "cpp",
    "sql": "sql",
    "html": "html",
}


class CodeOrderRequest(BaseModel):
    """Input: a plain-language request for code (Arabic or English)."""

    request: str
    language: CodeLanguage = "auto"
    model: str | None = None
    base_url: str | None = None


class CodeOrderResponse(BaseModel):
    """Output: pure generated source code plus minimal metadata."""

    request: str
    language: ResolvedLanguage
    filename: str
    code: str
    engine: Literal["live_llm", "offline_generator"]
    model: str
    latency_ms: float = 0.0
    syntax_ok: bool = True
    fallback_reason: str | None = None


def detect_target_language(text: str, requested: CodeLanguage = "auto") -> ResolvedLanguage:
    """Detect target programming language from Arabic or English request text."""
    if requested != "auto":
        return requested
    low = text.lower()
    if any(k in low for k in ("typescript", "تايب سكريبت", ".ts")):
        return "typescript"
    if any(k in low for k in ("javascript", "جافا سكريبت", "جافاسكريبت", "node.js", ".js")):
        return "javascript"
    if re.search(r"\b(golang|go)\b", low) or "لغة جو" in low:
        return "go"
    if re.search(r"\brust\b", low) or "رست" in low:
        return "rust"
    if "c++" in low or re.search(r"\bcpp\b", low) or "سي بلس" in low:
        return "cpp"
    if any(k in low for k in ("sql", "database", "query", "قاعدة بيانات", "جدول", "استعلام")):
        return "sql"
    if any(k in low for k in ("html", "webpage", "landing", "صفحة", "نموذج تسجيل", "واجهة")):
        return "html"
    return "python"


def _strip_code_fences(raw: str) -> str:
    """Extract only pure source code from an LLM response."""
    match = re.search(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", raw, flags=re.S)
    if match:
        return match.group(1).strip() + "\n"
    return raw.strip() + "\n"


def _check_syntax(code: str, lang: ResolvedLanguage) -> bool:
    if lang != "python":
        return bool(code.strip())
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _synthesize_offline_code(request: str, lang: ResolvedLanguage) -> tuple[str, str]:
    """Generate clean, working code directly from an Arabic or English order."""
    low = request.lower()
    ext = _EXT_BY_LANG[lang]

    # 1. SQL requests
    if lang == "sql":
        if any(k in low for k in ("order", "طلب", "invoice", "فاتورة", "sales", "مبيعات")):
            return (
                "orders_schema.sql",
                "CREATE TABLE IF NOT EXISTS orders (\n"
                "    id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
                "    customer_name TEXT NOT NULL,\n"
                "    total_amount REAL NOT NULL CHECK (total_amount >= 0),\n"
                "    status TEXT NOT NULL DEFAULT 'pending',\n"
                "    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP\n"
                ");\n\n"
                "SELECT status, COUNT(*) AS order_count, ROUND(SUM(total_amount), 2) AS revenue\n"
                "FROM orders\n"
                "GROUP BY status\n"
                "ORDER BY revenue DESC;\n",
            )
        return (
            "users_schema.sql",
            "CREATE TABLE IF NOT EXISTS users (\n"
            "    id INTEGER PRIMARY KEY AUTOINCREMENT,\n"
            "    full_name TEXT NOT NULL,\n"
            "    email TEXT NOT NULL UNIQUE,\n"
            "    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP\n"
            ");\n\n"
            "SELECT id, full_name, email, created_at\n"
            "FROM users\n"
            "ORDER BY created_at DESC\n"
            "LIMIT 20;\n",
        )

    # 2. HTML requests
    if lang == "html":
        return (
            "index.html",
            "<!doctype html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '  <meta charset="utf-8" />\n'
            '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
            "  <title>Generated Page</title>\n"
            "  <style>\n"
            "    body {\n"
            "      font-family: system-ui, sans-serif;\n"
            "      max-width: 460px; margin: 48px auto; padding: 0 16px;\n"
            "    }\n"
            "    form {\n"
            "      display: grid; gap: 12px; padding: 20px;\n"
            "      border: 1px solid #d4d4d8; border-radius: 12px;\n"
            "    }\n"
            "    input, button { padding: 10px 12px; border-radius: 8px; font-size: 1rem; }\n"
            "    input { border: 1px solid #d4d4d8; }\n"
            "    button {\n"
            "      border: none; background: #0f766e; color: #fff;\n"
            "      font-weight: 600; cursor: pointer;\n"
            "    }\n"
            "  </style>\n"
            "</head>\n"
            "<body>\n"
            '  <form id="appForm">\n'
            "    <h2>Sign In</h2>\n"
            '    <input type="email" name="email" placeholder="Email" required />\n'
            '    <input type="password" name="password" placeholder="Password" required />\n'
            '    <button type="submit">Continue</button>\n'
            "  </form>\n"
            "</body>\n"
            "</html>\n",
        )

    # 3. VAT / Tax calculation
    if any(k in low for k in ("vat", "tax", "ضريبة", "ضريبه")):
        rate_match = re.search(r"(\d+(?:\.\d+)?)\s*%", request)
        rate = rate_match.group(1) if rate_match else "14.0"
        if lang in ("typescript", "javascript"):
            ts = ": number" if lang == "typescript" else ""
            return (
                f"calculateTax.{ext}",
                f"export function calculateWithTax(amount{ts}, taxPercent{ts} = {rate}){ts} {{\n"
                "  if (taxPercent < 0) throw new Error('Tax rate cannot be negative');\n"
                "  return Math.round(amount * (1 + taxPercent / 100) * 100) / 100;\n"
                "}\n",
            )
        return (
            "calculate_tax.py",
            f"def calculate_with_tax(amount: float, tax_percent: float = {rate}) -> float:\n"
            "    if tax_percent < 0:\n"
            '        raise ValueError("Tax rate cannot be negative.")\n'
            "    return round(float(amount) * (1.0 + float(tax_percent) / 100.0), 2)\n",
        )

    # 4. Discount calculation
    if any(k in low for k in ("discount", "خصم", "تخفيض")):
        if lang in ("typescript", "javascript"):
            ts = ": number" if lang == "typescript" else ""
            return (
                f"calculateDiscount.{ext}",
                f"export function calculateDiscount(price{ts}, percent{ts} = 10){ts} {{\n"
                "  if (percent < 0 || percent > 100) throw new Error('Percent must be 0..100');\n"
                "  return Math.round(price * (1 - percent / 100) * 100) / 100;\n"
                "}\n",
            )
        return (
            "calculate_discount.py",
            "def calculate_discount(price: float, percent: float = 10.0) -> float:\n"
            "    if percent < 0 or percent > 100:\n"
            '        raise ValueError("Discount percentage must be between 0 and 100.")\n'
            "    return round(float(price) * (1.0 - float(percent) / 100.0), 2)\n",
        )

    # 5. Phone number validation (Egypt + international)
    if any(k in low for k in ("phone", "mobile", "هاتف", "موبايل", "تليفون", "جوال")):
        if lang in ("typescript", "javascript"):
            ts_in = ": string" if lang == "typescript" else ""
            ts_out = ": boolean" if lang == "typescript" else ""
            return (
                f"validatePhone.{ext}",
                f"export function validatePhone(phone{ts_in}){ts_out} {{\n"
                "  const digits = phone.trim().replace(/[\\s\\-()+]+/g, '');\n"
                "  return /^(?:20)?0?1[0125]\\d{8}$|^\\d{10,15}$/.test(digits);\n"
                "}\n",
            )
        return (
            "validate_phone.py",
            "import re\n\n"
            "def validate_phone(phone: str) -> bool:\n"
            '    digits = re.sub(r"[\\s\\-()+]+", "", phone.strip())\n'
            '    return bool(re.match(r"^(?:20)?0?1[0125]\\d{8}$|^\\d{10,15}$", digits))\n',
        )

    # 6. Email validation
    if any(k in low for k in ("email", "بريد", "ايميل", "إيميل")):
        if lang in ("typescript", "javascript"):
            ts_in = ": string" if lang == "typescript" else ""
            ts_out = ": boolean" if lang == "typescript" else ""
            return (
                f"validateEmail.{ext}",
                f"export function validateEmail(email{ts_in}){ts_out} {{\n"
                "  return /^[^\\s@]+@[^\\s@]+\\.[^\\s@]+$/.test(email.trim());\n"
                "}\n",
            )
        return (
            "validate_email.py",
            "import re\n\n"
            "def validate_email(email: str) -> bool:\n"
            '    return bool(re.match(r"^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$", email.strip()))\n',
        )

    # 7. Password strength checker
    if any(k in low for k in ("password", "كلمة مرور", "كلمة سر", "باسورد")):
        if lang in ("typescript", "javascript"):
            ts_in = ": string" if lang == "typescript" else ""
            ts_out = ": boolean" if lang == "typescript" else ""
            return (
                f"isStrongPassword.{ext}",
                f"export function isStrongPassword(password{ts_in}){ts_out} {{\n"
                "  return (\n"
                "    password.length >= 8 &&\n"
                "    /[A-Z]/.test(password) &&\n"
                "    /[a-z]/.test(password) &&\n"
                "    /\\d/.test(password)\n"
                "  );\n"
                "}\n",
            )
        return (
            "password_strength.py",
            "import re\n\n"
            "def is_strong_password(password: str) -> bool:\n"
            "    return (\n"
            "        len(password) >= 8\n"
            '        and bool(re.search(r"[A-Z]", password))\n'
            '        and bool(re.search(r"[a-z]", password))\n'
            '        and bool(re.search(r"\\d", password))\n'
            "    )\n",
        )

    # 8. FastAPI REST API endpoint
    if any(k in low for k in ("fastapi", "api", "endpoint", "rest", "سيرفر", "واجهة برمجية")):
        return (
            "api_server.py",
            "from fastapi import FastAPI\n"
            "from pydantic import BaseModel\n\n"
            'app = FastAPI(title="Generated API")\n\n'
            "class Item(BaseModel):\n"
            "    name: str\n"
            "    price: float\n\n"
            "ITEMS: list[Item] = []\n\n"
            '@app.get("/items")\n'
            "def list_items() -> list[Item]:\n"
            "    return ITEMS\n\n"
            '@app.post("/items")\n'
            "def create_item(item: Item) -> dict[str, object]:\n"
            "    ITEMS.append(item)\n"
            '    return {"count": len(ITEMS), "item": item}\n',
        )

    # 9. Todo / Task manager class
    if any(k in low for k in ("todo", "task", "مهام", "مهمة", "قائمة مهام")):
        return (
            "todo_manager.py",
            "from dataclasses import dataclass, field\n\n"
            "@dataclass\n"
            "class Task:\n"
            "    title: str\n"
            "    done: bool = False\n\n"
            "@dataclass\n"
            "class TodoList:\n"
            "    tasks: list[Task] = field(default_factory=list)\n\n"
            "    def add(self, title: str) -> Task:\n"
            "        task = Task(title=title.strip())\n"
            "        self.tasks.append(task)\n"
            "        return task\n\n"
            "    def complete(self, index: int) -> Task:\n"
            "        self.tasks[index].done = True\n"
            "        return self.tasks[index]\n\n"
            "    def pending(self) -> list[Task]:\n"
            "        return [t for t in self.tasks if not t.done]\n",
        )

    # 10. Sort / Deduplicate list
    if any(k in low for k in ("sort", "ترتيب", "فرز")):
        return (
            "sort_items.py",
            "from typing import TypeVar\n\n"
            "T = TypeVar('T', int, float, str)\n\n"
            "def sort_items(items: list[T], descending: bool = False) -> list[T]:\n"
            "    return sorted(items, reverse=descending)\n",
        )

    if any(k in low for k in ("dedupe", "unique", "duplicate", "تكرار", "مكرر")):
        return (
            "dedupe_items.py",
            "def dedupe_items(items: list[str]) -> list[str]:\n"
            "    return list(dict.fromkeys(items))\n",
        )

    # 11. Slugify / URL slug
    if any(k in low for k in ("slug", "رابط")):
        return (
            "slugify.py",
            "import re\n\n"
            "def slugify_text(text: str) -> str:\n"
            '    cleaned = re.sub(r"[^a-z0-9]+", "-", text.strip().lower())\n'
            '    return cleaned.strip("-")\n',
        )

    # 12. Factorial / Fibonacci
    if any(k in low for k in ("fibonacci", "فيبوناتشي")):
        return (
            "fibonacci.py",
            "def fibonacci(n: int) -> int:\n"
            '    if n < 0:\n        raise ValueError("n must be >= 0")\n'
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n",
        )

    if any(k in low for k in ("factorial", "مضروب")):
        return (
            "factorial.py",
            "def factorial(n: int) -> int:\n"
            '    if n < 0:\n        raise ValueError("n must be >= 0")\n'
            "    result = 1\n"
            "    for i in range(2, n + 1):\n"
            "        result *= i\n"
            "    return result\n",
        )

    # 13. Language-specific clean fallback
    if lang == "typescript":
        return (
            "solution.ts",
            "export function run(input: string): string {\n  return input.trim();\n}\n",
        )
    if lang == "javascript":
        return (
            "solution.js",
            "export function run(input) {\n  return String(input).trim();\n}\n",
        )
    if lang == "go":
        return (
            "main.go",
            "package main\n\n"
            'import (\n\t"fmt"\n\t"strings"\n)\n\n'
            "func Run(input string) string {\n"
            "\treturn strings.TrimSpace(input)\n"
            "}\n\n"
            "func main() {\n"
            '\tfmt.Println(Run("nanoAi"))\n'
            "}\n",
        )
    if lang == "rust":
        return (
            "main.rs",
            "pub fn run(input: &str) -> String {\n"
            "    input.trim().to_string()\n"
            "}\n\n"
            "fn main() {\n"
            '    println!("{}", run("nanoAi"));\n'
            "}\n",
        )
    if lang == "cpp":
        return (
            "main.cpp",
            "#include <iostream>\n"
            "#include <string>\n\n"
            "std::string run(const std::string& input) {\n"
            "    return input;\n"
            "}\n\n"
            "int main() {\n"
            '    std::cout << run("nanoAi") << std::endl;\n'
            "    return 0;\n"
            "}\n",
        )

    return (
        "solution.py",
        "def run(value: str) -> str:\n"
        f'    """{request.replace(chr(34), chr(39))}"""\n'
        "    return value.strip()\n",
    )


class CodeGenerator:
    """Direct Request -> Pure Code engine supporting Arabic and English prompts."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        default_llm_config: LLMConfig | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.default_llm = default_llm_config or LLMConfig.from_env(self.workspace_dir / ".env")
        self._llm_factory: LLMFactory = llm_factory or OpenAICompatibleClient

    def generate(self, req: CodeOrderRequest) -> CodeOrderResponse:
        order = req.request.strip()
        if not order:
            raise ValueError("Code request cannot be empty.")

        lang = detect_target_language(order, req.language)
        started = time.perf_counter()
        fallback_reason: str | None = None

        if req.model != "offline-engine":
            cfg = LLMConfig(
                base_url=req.base_url or self.default_llm.base_url,
                model=req.model or self.default_llm.model,
                api_key=self.default_llm.api_key,
                temperature=0.1,
                timeout_seconds=min(self.default_llm.timeout_seconds, 20.0),
            )
            try:
                client = self._llm_factory(cfg)
                resp = client.chat(
                    [
                        Message(
                            role="system",
                            content=(
                                "You are nanoAi, a pure code generator. Output ONLY clean, "
                                "complete, production-ready source code in a single fenced code "
                                "block with zero extra prose or explanations."
                            ),
                        ),
                        Message(
                            role="user",
                            content=f"Language: {lang}\nRequest: {order}",
                        ),
                    ]
                )
                code = _strip_code_fences(resp.content)
                filename = f"generated.{_EXT_BY_LANG[lang]}"
                return CodeOrderResponse(
                    request=order,
                    language=lang,
                    filename=filename,
                    code=code,
                    engine="live_llm",
                    model=resp.model or cfg.model,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    syntax_ok=_check_syntax(code, lang),
                )
            except (LLMError, OSError, ValueError) as exc:
                fallback_reason = str(exc)

        filename, code = _synthesize_offline_code(order, lang)
        return CodeOrderResponse(
            request=order,
            language=lang,
            filename=filename,
            code=code,
            engine="offline_generator",
            model="offline-engine",
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            syntax_ok=_check_syntax(code, lang),
            fallback_reason=fallback_reason,
        )
