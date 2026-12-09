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

