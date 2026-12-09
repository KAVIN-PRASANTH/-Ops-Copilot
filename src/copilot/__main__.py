"""CLI entry point (`python -m copilot`) ensuring Windows SelectorEventLoop for psycopg3."""

from __future__ import annotations

import asyncio
import sys

import uvicorn

from copilot.config import get_settings


def main() -> None:
    settings = get_settings()
    config = uvicorn.Config(
        "copilot.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
    )
    server = uvicorn.Server(config)
    if sys.platform == "win32":
        asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(server.serve())


if __name__ == "__main__":
    main()

