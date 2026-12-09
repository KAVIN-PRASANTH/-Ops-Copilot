"""Section-aware overlapping chunker preserving [source:page] provenance."""

from __future__ import annotations

import re

from copilot.ingestion.loaders import LoadedDocument
from copilot.schemas.ingestion import DocumentChunk

_HEADING_LINE_RE = re.compile(r"^#{1,3}\s+(.+)$")


def _split_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text cleanly along paragraph/line/word boundaries with character overlap."""
    cleaned = text.strip()
    if len(cleaned) <= chunk_size:
        return [cleaned] if cleaned else []

    chunks: list[str] = []
    start = 0
    step_floor = max(50, chunk_size - chunk_overlap)

    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer splitting on paragraph, newline, sentence, or space
            split_at = -1
            for sep in ("\n\n", "\n", ". ", " "):
                pos = cleaned.rfind(sep, start + step_floor // 2, end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at != -1 and split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def chunk_loaded_document(
    doc: LoadedDocument,
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Chunk each page while preserving exact source, page number, section, and metadata."""
    all_chunks: list[DocumentChunk] = []
    global_idx = 0

    for loaded_page in doc.pages:
        active_section = loaded_page.section
        pieces = _split_with_overlap(loaded_page.text, chunk_size, chunk_overlap)
        for piece in pieces:
            # Update section if a Markdown heading leads this chunk
            first_line = piece.splitlines()[0].strip()
            heading_match = _HEADING_LINE_RE.match(first_line)
            if heading_match:
                active_section = heading_match.group(1).strip()

            chunk_meta = {
                **doc.metadata,
                "source": doc.source,
                "page": loaded_page.page,
                "section": active_section,
            }
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.source}::p{loaded_page.page}::c{global_idx}",
                    source=doc.source,
                    page=loaded_page.page,
                    section=active_section,
                    chunk_index=global_idx,
                    content=piece,
                    metadata=chunk_meta,
                )
            )
            global_idx += 1

    return all_chunks

