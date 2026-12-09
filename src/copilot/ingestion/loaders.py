"""Page-preserving loaders for technical PDFs and Markdown documentation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


@dataclass(slots=True)
class LoadedPage:
    """Normalized page representation before chunking."""

    page: int
    section: str
    text: str


@dataclass(slots=True)
class LoadedDocument:
    """Parsed PDF or Markdown file preserving source name, page numbers, and metadata."""

    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    pages: list[LoadedPage] = field(default_factory=list)


def _parse_simple_yaml_frontmatter(raw: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta


def _infer_section_title(text: str, default: str = "Overview") -> str:
    match = _HEADING_RE.search(text)
    if match:
        return match.group(2).strip()
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:80]
    return default


def load_markdown(path: Path, metadata_overrides: dict[str, Any] | None = None) -> LoadedDocument:
    """Parse Markdown file, honoring YAML frontmatter and `<!-- page: N -->` markers."""
    raw = path.read_text(encoding="utf-8")
    metadata: dict[str, Any] = {
        "source": path.name,
        "doc_type": "policy",
        "department": "hr",
        "category": "general",
        "version": "1.0",
        "file_type": "markdown",
    }

    fm_match = _FRONTMATTER_RE.match(raw)
    if fm_match:
        metadata.update(_parse_simple_yaml_frontmatter(fm_match.group(1)))
        raw = raw[fm_match.end() :]

    if metadata_overrides:
        metadata.update(metadata_overrides)
    metadata["source"] = path.name

    # Split by explicit page markers if present; otherwise treat entire file as page 1
    parts = _PAGE_MARKER_RE.split(raw)
    pages: list[LoadedPage] = []
    if len(parts) == 1:
        text = raw.strip()
        if text:
            pages.append(LoadedPage(page=1, section=_infer_section_title(text), text=text))
    else:
        # Format: [preamble, page_num_1, content_1, page_num_2, content_2, ...]
        preamble = parts[0].strip()
        if preamble:
            pages.append(LoadedPage(page=1, section=_infer_section_title(preamble), text=preamble))
        for i in range(1, len(parts), 2):
            page_num = int(parts[i])
            body = parts[i + 1].strip() if i + 1 < len(parts) else ""
            if body:
                pages.append(
                    LoadedPage(page=page_num, section=_infer_section_title(body), text=body)
                )

    return LoadedDocument(source=path.name, metadata=metadata, pages=pages)


def load_pdf(path: Path, metadata_overrides: dict[str, Any] | None = None) -> LoadedDocument:
    """Parse technical PDF via pypdf, preserving exact 1-indexed page numbers."""
    reader = PdfReader(str(path))
    default_cat = "benefits" if "benefit" in path.name.lower() else "general"
    metadata: dict[str, Any] = {
        "source": path.name,
        "doc_type": "handbook",
        "department": "hr",
        "category": default_cat,
        "version": "1.0",
        "file_type": "pdf",
    }
    if metadata_overrides:
        metadata.update(metadata_overrides)
    metadata["source"] = path.name

    pages: list[LoadedPage] = []
    for idx, page_obj in enumerate(reader.pages, start=1):
        extracted = (page_obj.extract_text() or "").strip()
        if not extracted:
            continue
        section = _infer_section_title(extracted, default=f"Page {idx}")
        pages.append(LoadedPage(page=idx, section=section, text=extracted))

    return LoadedDocument(source=path.name, metadata=metadata, pages=pages)


def load_document(path: Path, metadata_overrides: dict[str, Any] | None = None) -> LoadedDocument:
    """Load a `.md` or `.pdf` file into a page-preserving LoadedDocument."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return load_markdown(path, metadata_overrides=metadata_overrides)
    if suffix == ".pdf":
        return load_pdf(path, metadata_overrides=metadata_overrides)
    raise ValueError(f"Unsupported document extension '{suffix}' for {path.name}")

