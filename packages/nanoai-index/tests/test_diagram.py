from __future__ import annotations

from pathlib import Path

from nanoai_index import CodebaseIndex, generate_block_diagram


def test_generate_block_diagram_for_any_application(tmp_path: Path) -> None:
    (tmp_path / "src" / "auth").mkdir(parents=True)
    (tmp_path / "src" / "billing").mkdir(parents=True)
    (tmp_path / "src" / "api").mkdir(parents=True)

    (tmp_path / "src" / "auth" / "tokens.py").write_text(
        "class TokenManager:\n    def verify(self, token: str) -> bool:\n        return True\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "billing" / "invoice.py").write_text(
        "from auth.tokens import TokenManager\n\n"
        "def create_invoice(amount: int) -> int:\n"
        "    return amount\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "api" / "routes.ts").write_text(
        "import { create_invoice } from '../billing/invoice';\n"
        "export function handleCheckout() { return create_invoice(10); }\n",
        encoding="utf-8",
    )

    idx = CodebaseIndex.build(tmp_path)
    diagram = generate_block_diagram(idx)

    node_labels = {n.label for n in diagram.nodes}
    assert node_labels == {"api", "auth", "billing"}

    edge_pairs = {(e.source, e.target) for e in diagram.edges}
    assert ("billing", "auth") in edge_pairs
    assert ("api", "billing") in edge_pairs

    mermaid = diagram.to_mermaid(direction="TD")
    assert mermaid.startswith("flowchart TD")
    assert "billing --> auth" in mermaid
    assert "api --> billing" in mermaid

    ascii_art = diagram.to_ascii()
    assert "=== Block Diagram:" in ascii_art
    assert "billing" in ascii_art
    assert "└──> auth" in ascii_art

    md = diagram.to_markdown()
    assert "```mermaid" in md
    assert "**Blocks:** 3" in md
