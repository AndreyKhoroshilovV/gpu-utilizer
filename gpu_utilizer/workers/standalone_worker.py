"""Run a GPU agent consuming the same Redis queue as an API-only deployment."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import threading
from collections.abc import Sequence

from ..config.settings import Settings, get_settings
from ..core.queue_manager import QueueManager
from ..core.scheduler import GPUScheduler
from ..utils.cleanup import finish_cleanup
from .worker_pool import WorkerPool


class StandaloneWorker:
    """Run a scheduler independently of the API process."""

    def __init__(
        self,
        worker_id: str | None = None,
        gpu_ids: list[int] | None = None,
        mig_uuid: str | None = None,
        *,
        settings: Settings | None = None,
        device_uuids: dict[int, str] | None = None,
        wait_for_lease: bool = False,
    ):
        base = settings or get_settings()
        settings = self.settings = Settings.model_validate(
            {
                **base.model_dump(),
                "api_only": False,
                "gpu_ids": gpu_ids if gpu_ids is not None else base.gpu_ids,
                "mig_uuid": mig_uuid if mig_uuid is not None else base.mig_uuid,
            }
        )
        runtime = settings.worker_options()
        if device_uuids is not None:
            runtime["device_uuids"] = dict(device_uuids)
        self.shutdown = asyncio.Event()
        self.queue_manager = QueueManager(**settings.queue_options())
        self.scheduler = GPUScheduler(
            queue_manager=self.queue_manager,
            gpu_ids=settings.gpu_ids,
            **settings.scheduler_options(),
            agent_id=worker_id or settings.agent_id,
            scheduling_policy=settings.scheduling_policy,
            max_workers=settings.max_workers,
            min_workers=settings.min_workers,
            auto_scaling=settings.auto_scaling,
            scale_up_threshold=settings.scale_up_threshold,
            scale_down_threshold=settings.scale_down_threshold,
            enable_preemption=settings.enable_preemption,
            zombie_timeout=settings.zombie_timeout,
            vram_reserve_mb=settings.vram_reserve_mb,
            vram_stall_timeout=settings.vram_stall_timeout,
            handler_modules=settings.handler_modules,
            runtime_config=runtime,
            allocation_stop=self.shutdown if wait_for_lease else None,
        )
        self.ready = asyncio.Event()
        self.stopped = asyncio.Event()
        self.is_running = False

    @property
    def worker_pool(self) -> WorkerPool | None:
        """Expose the local execution pool once the scheduler has started."""
        return self.scheduler.worker_pool

    async def start(self) -> None:
        """Run the agent until shutdown or ownership loss."""
        if self.is_running:
            raise RuntimeError("The agent is already running")
        self.is_running = True
        self.stopped.clear()
        waits = []
        try:
            await self.queue_manager.connect()
            await self.scheduler.start()
            if self.shutdown.is_set():
                return
            self.ready.set()
            logging.info(
                "GPU agent %s ready on %s",
                self.scheduler.agent_id,
                self.scheduler.gpu_ids,
            )
            waits = [
                asyncio.create_task(e.wait())
                for e in (self.shutdown, self.scheduler.lost_ownership)
            ]
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            if self.scheduler.lost_ownership.is_set():
                raise RuntimeError("Lost GPU lease")
        finally:
            self.ready.clear()
            # A cancelled owner must not wake stop waiters with live listeners.
            await finish_cleanup(asyncio.create_task(self._drain(waits)))

    async def _drain(self, waits: Sequence[asyncio.Task[bool]]) -> None:
        for waiter in waits:
            waiter.cancel()
        await asyncio.gather(*waits, return_exceptions=True)
        try:
            await self.scheduler.stop(grace=self.settings.shutdown_grace)
        finally:
            try:
                await self.queue_manager.disconnect()
            finally:
                self.shutdown.clear()
                self.is_running = False
                self.stopped.set()

    async def stop(self) -> None:
        """Drain local work and release queue resources."""
        if self.is_running:
            self.shutdown.set()
            await self.stopped.wait()


async def run_agent(
    agent_id: str | None = None,
    gpu_ids: list[int] | None = None,
    mig_uuid: str | None = None,
) -> None:
    """Launch a configured agent with signal handling."""
    worker = StandaloneWorker(worker_id=agent_id, gpu_ids=gpu_ids, mig_uuid=mig_uuid)
    await serve_agent(worker)


async def serve_agent(worker: StandaloneWorker) -> None:
    """Drain a configured agent on SIGINT or SIGTERM, restoring caller handlers."""
    loop = asyncio.get_running_loop()
    previous = {}
    if threading.current_thread() is threading.main_thread():

        def on_signal(_signum: int, _frame: object) -> None:
            loop.call_soon_threadsafe(worker.shutdown.set)

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, on_signal)
    try:
        await worker.start()
    finally:
        for sig, old_handler in previous.items():
            signal.signal(sig, old_handler)


def main() -> None:
    """Run the standalone worker entry point."""
    parser = argparse.ArgumentParser(description="GPU Utilizer execution agent")
    parser.add_argument("--worker-id", "--agent-id", dest="agent_id")
    parser.add_argument("--gpu-ids", nargs="+", type=int)
    parser.add_argument("--mig-uuid")
    args = parser.parse_args()
    logging.basicConfig(level=get_settings().log_level)
    asyncio.run(run_agent(args.agent_id, args.gpu_ids, args.mig_uuid))


if __name__ == "__main__":
    main()
