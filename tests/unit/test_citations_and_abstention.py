"""Unit tests for strict [source:page] citation validation and abstention guardrails."""

from copilot.agent.verification import validate_and_extract_citations
from copilot.schemas.chat import ABSTENTION_TEXT
from copilot.schemas.ingestion import DocumentChunk


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="incident-runbook.md::p1::c0",
            source="incident-runbook.md",
            page=1,
            section="Pgpool Saturation",
            content="Drain idle-in-transaction sessions older than 30 seconds.",
            rerank_score=0.88,
        )
    ]


def test_valid_citations_extracted_and_hallucinated_stripped() -> None:
    answer = (
        "Drain idle sessions older than 30 seconds [incident-runbook.md:1]. "
        "Also restart everything [nonexistent.pdf:99]."
    )
    sanitized, citations, abstained = validate_and_extract_citations(
        answer=answer,
        retrieved_chunks=_sample_chunks(),
        route="rag",
        retrieval_confident=True,
        has_tool_results=False,
    )
    assert abstained is False
    assert len(citations) == 1
    assert citations[0].tag == "[incident-runbook.md:1]"
    assert "[nonexistent.pdf:99]" not in sanitized


def test_rag_without_valid_citations_or_confidence_abstains() -> None:
    sanitized, citations, abstained = validate_and_extract_citations(
        answer="Some ungrounded claim without citations.",
        retrieved_chunks=_sample_chunks(),
        route="rag",
        retrieval_confident=True,
        has_tool_results=False,
    )
    assert abstained is True
    assert sanitized == ABSTENTION_TEXT
    assert citations == []

    sanitized2, citations2, abstained2 = validate_and_extract_citations(
        answer="Claim [incident-runbook.md:1]",
        retrieved_chunks=_sample_chunks(),
        route="rag",
        retrieval_confident=False,
        has_tool_results=False,
    )
    assert abstained2 is True
    assert sanitized2 == ABSTENTION_TEXT
    assert citations2 == []


def test_flexible_citation_normalization_handles_double_dots_spaces_and_page_words() -> None:
    chunks = [
        DocumentChunk(
            chunk_id="service-guide..pdf::p1::c0",
            source="service-guide..pdf",
            page=1,
            section="Projects",
            content="Built Hybrid RAG and LangGraph Ops Copilot.",
            rerank_score=0.92,
        ),
        DocumentChunk(
            chunk_id="service-guide..pdf::p2::c1",
            source="service-guide..pdf",
            page=2,
            section="Experience",
            content="Python FastAPI backend engineering.",
            rerank_score=0.87,
        ),
    ]
    answer = (
        "Skills include Python and FastAPI [service-guide.pdf: 1], "
        "and built Hybrid RAG [service-guide..pdf, page 2] "
        "plus fake [unknown.pdf:5]."
    )
    sanitized, citations, abstained = validate_and_extract_citations(
        answer=answer,
        retrieved_chunks=chunks,
        route="rag",
        retrieval_confident=True,
        has_tool_results=False,
    )
    assert abstained is False
    assert [c.tag for c in citations] == ["[service-guide..pdf:1]", "[service-guide..pdf:2]"]
    assert "[service-guide..pdf:1]" in sanitized
    assert "[service-guide..pdf:2]" in sanitized
    assert "[unknown.pdf:5]" not in sanitized

