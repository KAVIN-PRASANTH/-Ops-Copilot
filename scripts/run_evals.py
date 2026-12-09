"""CLI runner for automated regression evaluations."""

import asyncio
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.runner import run_evaluation_suite  # noqa: E402


async def _main() -> int:
    report = await run_evaluation_suite()
    print(report.model_dump_json(indent=2))
    return 0 if report.overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
