"""Document ingestion pipeline: PDF/Markdown loaders, chunker, and embeddings."""

from copilot.ingestion.chunker import chunk_loaded_document
from copilot.ingestion.loaders import LoadedPage, load_document
from copilot.ingestion.pipeline import IngestionPipeline

__all__ = [
    "IngestionPipeline",
    "LoadedPage",
    "chunk_loaded_document",
    "load_document",
]

