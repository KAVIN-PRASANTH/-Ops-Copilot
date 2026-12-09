"""Unit tests for PDF/Markdown loaders and overlapping section-aware chunker."""

from pathlib import Path

from copilot.ingestion.chunker import chunk_loaded_document
from copilot.ingestion.loaders import load_document


def test_load_markdown_preserves_frontmatter_and_pages() -> None:
    md_path = Path(__file__).resolve().parents[1] / "fixtures" / "docs" / "leave-and-wfh-policy.md"
    doc = load_document(md_path)

    assert doc.source == "leave-and-wfh-policy.md"
    assert doc.metadata["doc_type"] == "policy"
    assert doc.metadata["category"] == "leave"
    assert [p.page for p in doc.pages] == [1, 2, 3, 4]
    assert "medical certificate" in doc.pages[0].text.lower()
    assert "wfh" in doc.pages[1].text.lower()
    assert "comp-off" in doc.pages[2].text.lower()
    assert "encashment" in doc.pages[3].text.lower()


def test_load_pdf_preserves_exact_page_numbers() -> None:
    pdf_path = (
        Path(__file__).resolve().parents[1] / "fixtures" / "docs" / "hr-benefits-and-onboarding.pdf"
    )
    doc = load_document(pdf_path)

    assert doc.source == "hr-benefits-and-onboarding.pdf"
    assert len(doc.pages) == 4
    assert [p.page for p in doc.pages] == [1, 2, 3, 4]
    assert "probation" in doc.pages[0].text.lower()
    assert "stipend" in doc.pages[1].text.lower()
    assert "per diem" in doc.pages[2].text.lower()
    assert "referral" in doc.pages[3].text.lower()


def test_chunker_creates_overlapping_chunks_with_provenance() -> None:
    md_path = Path(__file__).resolve().parents[1] / "fixtures" / "docs" / "leave-and-wfh-policy.md"
    doc = load_document(md_path)
    chunks = chunk_loaded_document(doc, chunk_size=260, chunk_overlap=60)

    assert len(chunks) >= 6
    for chunk in chunks:
        assert chunk.source == "leave-and-wfh-policy.md"
        assert chunk.page in (1, 2, 3, 4)
        assert chunk.citation_tag == f"[{chunk.source}:{chunk.page}]"
        assert chunk.metadata["doc_type"] == "policy"
        assert chunk.metadata["category"] == "leave"

