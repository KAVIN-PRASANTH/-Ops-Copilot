"""Post-action SQL state-verification assertions and [source:page] citation guardrails."""

from __future__ import annotations

import difflib
import re

from copilot.db.repositories import OpsRepository
from copilot.schemas.chat import ABSTENTION_TEXT, Citation
from copilot.schemas.ingestion import DocumentChunk
from copilot.schemas.mcp import MCPToolCallResult, StateVerificationResult

# Matches [source:1], [source: 1], [source:1, 2], [source, page 1], [source, p. 1]
_CITATION_BRACKET_RE = re.compile(
    r"\[([^\[\]]+?)(?:\s*:\s*|\s*,\s*(?:page|p\.?)\s*|\s+(?:page|p\.?)\s*)(\d+(?:\s*,\s*\d+)*)\]",
    re.IGNORECASE,
)


def _normalize_source_name(name: str) -> str:
    """Normalize dots, whitespace, accidental 'source:' prefix, and casing."""
    collapsed = re.sub(r"\.+", ".", name.strip().lower()).strip("`\"' ")
    return re.sub(r"^source:\s*", "", collapsed)


async def verify_mutating_tool_state(
    ops_repo: OpsRepository,
    tool_result: MCPToolCallResult,
) -> StateVerificationResult:
    """Execute independent parameterized read-back SQL assertion after a mutating MCP call."""
    expected_spec = tool_result.expected_post_state or {}
    entity_type = str(expected_spec.get("entity_type", "leave_request"))
    entity_id = expected_spec.get("entity_id", "")
    expected_fields: dict = expected_spec.get("expected", {})

    if not tool_result.success:
        return StateVerificationResult(
            passed=False,
            tool_name=tool_result.tool_name,
            entity_type=entity_type,
            entity_id=entity_id,
            expected_state=expected_fields,
            actual_state={},
            assertion_message=f"Tool execution failed before state verification: {tool_result.error}",
        )

    if entity_type == "leave_request":
        actual_row = await ops_repo.get_leave_request(int(entity_id))
    else:
        actual_row = None

    if not actual_row:
        return StateVerificationResult(
            passed=False,
            tool_name=tool_result.tool_name,
            entity_type=entity_type,
            entity_id=entity_id,
            expected_state=expected_fields,
            actual_state={},
            assertion_message=f"Post-action SQL read-back found no {entity_type} row for id={entity_id}",
        )

    mismatches: list[str] = []
    actual_subset: dict = {}
    for field, exp_val in expected_fields.items():
        act_val = actual_row.get(field)
        actual_subset[field] = act_val
        if act_val != exp_val:
            mismatches.append(f"{field}: expected={exp_val!r}, actual={act_val!r}")

    audit_entries = await ops_repo.list_audit_log(
        entity_type=entity_type,
        entity_id=str(entity_id),
        limit=1,
    )
    if not audit_entries:
        mismatches.append("missing ops_audit_log entry")

    passed = len(mismatches) == 0
    msg = (
        f"Verified {entity_type}#{entity_id} persisted state {actual_subset} + audit log"
        if passed
        else f"SQL state assertion failed for {entity_type}#{entity_id}: {'; '.join(mismatches)}"
    )
    return StateVerificationResult(
        passed=passed,
        tool_name=tool_result.tool_name,
        entity_type=entity_type,
        entity_id=entity_id,
        expected_state=expected_fields,
        actual_state=actual_subset,
        assertion_message=msg,
    )


def validate_and_extract_citations(
    *,
    answer: str,
    retrieved_chunks: list[DocumentChunk],
    route: str,
    retrieval_confident: bool,
    has_tool_results: bool,
) -> tuple[str, list[Citation], bool]:
    """Validate [source:page] inline citations against retrieved chunks and enforce abstention.

    Normalizes minor LLM formatting variations (e.g. `[file.pdf: 1]` -> `[file..pdf:1]`)
    while stripping fabricated citations pointing to non-retrieved sources or pages.
    """
    if answer.strip().lower() == ABSTENTION_TEXT:
        return ABSTENTION_TEXT, [], True

    chunk_index: dict[tuple[str, int], DocumentChunk] = {}
    norm_source_lookup: dict[str, str] = {}
    for chunk in retrieved_chunks:
        key = (chunk.source, chunk.page)
        if key not in chunk_index:
            chunk_index[key] = chunk
        norm = _normalize_source_name(chunk.source)
        norm_source_lookup.setdefault(norm, chunk.source)
        stem = norm.rsplit(".", 1)[0]
        norm_source_lookup.setdefault(stem, chunk.source)

    valid_citations: list[Citation] = []
    seen_keys: set[tuple[str, int]] = set()
    replacements: list[tuple[str, str]] = []

    for match in _CITATION_BRACKET_RE.finditer(answer):
        full_match = match.group(0)
        raw_source = match.group(1)
        pages = [int(p.strip()) for p in match.group(2).split(",") if p.strip()]

        norm_input = _normalize_source_name(raw_source)
        resolved_source = norm_source_lookup.get(norm_input)
        if resolved_source is None:
            close = difflib.get_close_matches(
                norm_input, list(norm_source_lookup.keys()), n=1, cutoff=0.82
            )
            resolved_source = norm_source_lookup[close[0]] if close else raw_source
        matched_tags: list[str] = []
        for page in pages:
            key = (resolved_source, page)
            if key in chunk_index:
                canonical_tag = f"[{resolved_source}:{page}]"
                matched_tags.append(canonical_tag)
                if key not in seen_keys:
                    chunk = chunk_index[key]
                    seen_keys.add(key)
                    valid_citations.append(
                        Citation(
                            tag=canonical_tag,
                            source=resolved_source,
                            page=page,
                            section=chunk.section,
                            rerank_score=chunk.rerank_score,
                            snippet=chunk.content[:180],
                        )
                    )
        if matched_tags:
            replacements.append((full_match, " ".join(matched_tags)))
        else:
            replacements.append((full_match, ""))

    sanitized = answer
    for original, replacement in replacements:
        sanitized = sanitized.replace(original, replacement)
    sanitized = re.sub(r" {2,}", " ", sanitized).strip()

    # For pure RAG queries, require confident retrieval AND >=1 valid [source:page] citation
    if route == "rag" and (not retrieval_confident or not valid_citations):
        return ABSTENTION_TEXT, [], True

    # For hybrid queries, abstain only if neither valid doc citations nor tool outputs exist
    if route == "hybrid" and not valid_citations and not has_tool_results:
        return ABSTENTION_TEXT, [], True

    return sanitized, valid_citations, False
