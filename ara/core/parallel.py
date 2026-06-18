from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class ParallelResult:
    agent_name: str
    response: str
    success: bool
    error: str | None = None


def run_parallel(
    tasks: list[tuple[str, Callable[[], str]]],
    max_workers: int = 4,
    timeout: float | None = 300,
) -> list[ParallelResult]:
    results: list[ParallelResult] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_name = {
            executor.submit(fn): name for name, fn in tasks
        }

        for future in as_completed(future_to_name, timeout=timeout):
            name = future_to_name[future]
            try:
                response = future.result()
                results.append(ParallelResult(
                    agent_name=name, response=response, success=True
                ))
                logger.info(f"agent '{name}' completed ({len(response)} chars)")
            except Exception as e:
                logger.error(f"agent '{name}' failed: {e}")
                results.append(ParallelResult(
                    agent_name=name, response="", success=False, error=str(e)
                ))

    return results
