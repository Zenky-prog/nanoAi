from __future__ import annotations

from nanoai_core import LLMResponse, MockLLMClient
from nanoai_review import parse_unified_diff, review_diff

SAMPLE_DIFF = """diff --git a/auth.py b/auth.py
index 1111111..2222222 100644
--- a/auth.py
+++ b/auth.py
@@ -1,3 +1,8 @@
 def login(user: str) -> bool:
+    api_key = "sk-live-1234567890abcdef"
+    try:
+        return bool(eval(user))
+    except:
+        return False
     return True
"""


def test_parse_unified_diff_and_static_findings() -> None:
    files = parse_unified_diff(SAMPLE_DIFF)
    assert len(files) == 1
    assert files[0].path == "auth.py"
    assert files[0].additions == 5

    report = review_diff(SAMPLE_DIFF)
    assert report.files_reviewed == 1
    categories = {f.category for f in report.findings}
    assert {"security", "bug", "testing"}.issubset(categories)
    md = report.to_markdown()
    assert "nanoAi Code Review" in md
    assert "auth.py:2" in md


def test_review_diff_with_mock_llm() -> None:
    mock_llm = MockLLMClient([LLMResponse(content="Remove eval() and move api_key to env.")])
    report = review_diff(SAMPLE_DIFF, llm=mock_llm)
    assert "Remove eval()" in report.llm_summary
    assert "Deep Review Summary" in report.to_markdown()
