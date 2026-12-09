"""Standalone script to initialize PostgreSQL + pgvector schema and ingest data/docs/*."""

import asyncio
import sys
from pathlib import Path

from copilot.api.dependencies import build_container
from copilot.config import get_settings


async def _main() -> None:
    settings = get_settings()
    container = build_container(settings, use_in_process_mcp=False)
    await container.startup(auto_seed_docs=False)
    try:
        docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
        result = await container.ingestion.ingest_directory(docs_dir)
        print(
            f"Seeded {result.files_processed} documents ({result.total_chunks} chunks) "
            f"in {result.duration_ms}ms using backend={settings.database_backend}"
        )
    finally:
        await container.shutdown()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.run(_main(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(_main())
