"""Unit tests for strict [source:page] citation validation and abstention guardrails."""

from copilot.agent.verification import validate_and_extract_citations
from copilot.schemas.chat import ABSTENTION_TEXT
from copilot.schemas.ingestion import DocumentChunk


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="leave-and-wfh-policy.md::p1::c0",
            source="leave-and-wfh-policy.md",
            page=1,
            section="Annual Leave & Sick Leave",
            content="Sick leave longer than 2 consecutive days requires a medical certificate.",
            rerank_score=0.88,
        )
    ]


def test_valid_citations_extracted_and_hallucinated_stripped() -> None:
    answer = (
        "Sick leave longer than 2 days requires a medical certificate [leave-and-wfh-policy.md:1]. "
        "Also everyone gets 100 free days [nonexistent.pdf:99]."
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
    assert citations[0].tag == "[leave-and-wfh-policy.md:1]"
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
        answer="Claim [leave-and-wfh-policy.md:1]",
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


def test_citation_normalization_strips_source_prefix_and_fixes_typo() -> None:
    chunks = _sample_chunks()
    answer = (
        "Medical certificate is required [source:leave-and-wfh-policy.md:1] "
        "within 48 hours [leave-and-wdh-policy.md:1]."
    )
    sanitized, citations, abstained = validate_and_extract_citations(
        answer=answer,
        retrieved_chunks=chunks,
        route="rag",
        retrieval_confident=True,
        has_tool_results=False,
    )
    assert abstained is False
    assert [c.tag for c in citations] == ["[leave-and-wfh-policy.md:1]"]
    assert "[source:" not in sanitized
    assert "wdh" not in sanitized
    assert "[leave-and-wfh-policy.md:1]" in sanitized

