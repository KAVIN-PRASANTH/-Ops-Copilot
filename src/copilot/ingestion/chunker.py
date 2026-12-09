"""Section-aware overlapping chunker using LangChain text splitters."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from copilot.ingestion.loaders import LoadedDocument
from copilot.schemas.ingestion import DocumentChunk

_HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


def chunk_loaded_document(
    doc: LoadedDocument,
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Chunk each page with MarkdownHeaderTextSplitter + RecursiveCharacterTextSplitter."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    is_markdown = doc.metadata.get("file_type") == "markdown"
    all_chunks: list[DocumentChunk] = []
    global_idx = 0

    for loaded_page in doc.pages:
        raw_text = loaded_page.text.strip()
        if not raw_text:
            continue

        section_docs = (
            header_splitter.split_text(raw_text)
            if is_markdown
            else [Document(page_content=raw_text, metadata={})]
        )
        split_docs = text_splitter.split_documents(section_docs)

        for sdoc in split_docs:
            piece = sdoc.page_content.strip()
            if not piece:
                continue

            section = (
                sdoc.metadata.get("h3")
                or sdoc.metadata.get("h2")
                or sdoc.metadata.get("h1")
                or loaded_page.section
            )
            chunk_meta = {
                **doc.metadata,
                "source": doc.source,
                "page": loaded_page.page,
                "section": section,
            }
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.source}::p{loaded_page.page}::c{global_idx}",
                    source=doc.source,
                    page=loaded_page.page,
                    section=section,
                    chunk_index=global_idx,
                    content=piece,
                    metadata=chunk_meta,
                )
            )
            global_idx += 1

    return all_chunks
