"""Unit tests for PDF/Markdown loaders and overlapping section-aware chunker."""

from pathlib import Path

from copilot.ingestion.chunker import chunk_loaded_document
from copilot.ingestion.loaders import load_document


def test_load_markdown_preserves_frontmatter_and_pages() -> None:
    md_path = Path(__file__).resolve().parents[1] / "fixtures" / "docs" / "incident-runbook.md"
    doc = load_document(md_path)

    assert doc.source == "incident-runbook.md"
    assert doc.metadata["doc_type"] == "runbook"
    assert doc.metadata["service"] == "payments-api"
    assert [p.page for p in doc.pages] == [1, 2]
    assert "pgpool" in doc.pages[0].text.lower()
    assert "resolved" in doc.pages[1].text.lower()


def test_load_pdf_preserves_exact_page_numbers() -> None:
    pdf_path = Path(__file__).resolve().parents[1] / "fixtures" / "docs" / "k8s-architecture-guide.pdf"
    doc = load_document(pdf_path)

    assert doc.source == "k8s-architecture-guide.pdf"
    assert len(doc.pages) == 3
    assert [p.page for p in doc.pages] == [1, 2, 3]
    assert "OOMKill" in doc.pages[0].text
    assert "Horizontal Pod Autoscaler" in doc.pages[1].text
    assert "Redis Semantic Cache" in doc.pages[2].text


def test_chunker_creates_overlapping_chunks_with_provenance() -> None:
    md_path = Path(__file__).resolve().parents[1] / "fixtures" / "docs" / "postgres-pgvector-sop.md"
    doc = load_document(md_path)
    chunks = chunk_loaded_document(doc, chunk_size=260, chunk_overlap=60)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.source == "postgres-pgvector-sop.md"
        assert chunk.page in (1, 2)
        assert chunk.citation_tag == f"[{chunk.source}:{chunk.page}]"
        assert chunk.metadata["doc_type"] == "sop"
        assert chunk.metadata["service"] == "vector-worker"

