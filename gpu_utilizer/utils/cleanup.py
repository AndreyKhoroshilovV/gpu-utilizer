"""Cancellation handling shared by scheduler and worker lifecycles."""

import asyncio


async def finish_cleanup(finished: asyncio.Future[None]) -> None:
    """Propagate cancellation only once owned resources have been released."""
    cancelled = None
    while not finished.done():
        try:
            await asyncio.shield(finished)
        except asyncio.CancelledError as exc:
            cancelled = exc
    finished.result()
    if cancelled is not None:
        raise cancelled
