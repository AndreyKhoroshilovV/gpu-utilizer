"""An isolated read-only display of real Redis dispatches and CUDA forward passes."""

from __future__ import annotations

import asyncio
import secrets
import socket
import webbrowser
from collections import Counter
from contextlib import suppress
from itertools import cycle
from pathlib import Path
from typing import Any

import click
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .optimization_profile import Plan
from .queue_trial import Measurement, TrialQueue, select_device, trial_queue

_WEB = Path(__file__).parent / "web"
_PLAN = Plan(workers=1, batch_size=16, prepare_workers=2, prefetch=1)


def _app(token: str, state: dict[str, Any]) -> FastAPI:
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=_WEB / "static"))

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(
            _WEB / "templates" / "demo.html",
            headers={
                "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
            },
        )

    @app.get("/snapshot")
    async def snapshot(request: Request) -> dict:
        if not secrets.compare_digest(
            request.headers.get("authorization", "").encode(),
            f"Bearer {token}".encode(),
        ):
            raise HTTPException(401)
        return state

    return app


def _widths(items: list[int]) -> list[int]:
    """Keep groups in first-seen order, even if a later group repeats a width."""
    seen: Counter[int] = Counter()
    widths: list[int] = []
    for width in items:
        if width <= 0:
            raise ValueError("Inconsistent batch sizes in demo results")
        if seen[width] % width == 0:
            widths.append(width)
        seen[width] += 1
    if any(n % width for width, n in seen.items()):
        raise ValueError("Inconsistent batch sizes in demo results")
    return widths


def _record(state: dict[str, Any], run: Measurement) -> None:
    results = sorted(
        run.results, key=lambda r: r.started_at.timestamp() if r.started_at else 0
    )
    outputs = [r.result_data for r in results if isinstance(r.result_data, dict)]
    if not outputs or len(outputs) != len(results):
        raise ValueError("Missing classifier results")
    batches = _widths([r.batch_size for r in results])
    passes = _widths([r["microbatch"] for r in outputs])
    state["jobs"] += len(outputs)
    state["batches"] += len(batches)
    state["waves"] += 1
    state["recent"] = (state["recent"] + batches)[-24:]
    state["last"] = {
        "jobs": len(outputs),
        "batches": batches,
        "passes": passes,
        "jobs_per_s": len(outputs) / run.elapsed,
        "p95_ms": run.p95,
        "device_mib": run.peak_mib,
        "classes": [r["class"] for r in outputs],
    }


async def _feed(
    server: uvicorn.Server,
    trial: TrialQueue,
    state: dict[str, Any],
    url: str,
    browser: bool,
    waves: int | None,
) -> None:
    while not server.started:
        await asyncio.sleep(0.05)
    click.echo(f"GPU demo running at {url} (Ctrl+C to stop)")
    if browser:
        with suppress(webbrowser.Error, OSError):
            await asyncio.to_thread(webbrowser.open, url)
    async with asyncio.timeout(120):
        await trial.warm(1)
    for count in cycle((4, 8, 16, 3, 12, 24, 1, 16, 6, 32)):
        if server.should_exit:
            return
        _record(state, await trial.measure(_PLAN, count, 120, offset=state["jobs"]))
        if waves is not None and state["waves"] >= waves:
            click.echo(
                f"{state['jobs']} CUDA results, {state['batches']} queue batches on {state['device']}"
            )
            return
        await asyncio.sleep(0.75)


async def serve_gpu(
    sock: socket.socket, gpu_id: int, browser: bool, waves: int | None
) -> None:
    from .optimize import workload

    device = select_device("cuda", gpu_id)
    work = workload(None, None, "cuda")
    token = secrets.token_urlsafe(32)
    host, port = sock.getsockname()
    url = f"http://{host}:{port}/#{token}"
    async with trial_queue(work, device, 1) as trial:
        info = trial.pool.gpu_info().get(trial.gpu)
        state = {
            "device": info.name if info else device.name,
            "total_mib": device.total_mb,
            "waves": 0,
            "jobs": 0,
            "batches": 0,
            "recent": [],
            "last": None,
        }
        server = uvicorn.Server(
            uvicorn.Config(
                _app(token, state),
                lifespan="off",
                access_log=False,
                log_config=None,
            )
        )
        http = asyncio.create_task(server.serve(sockets=[sock]))
        producer = asyncio.create_task(_feed(server, trial, state, url, browser, waves))
        try:
            await asyncio.wait((http, producer), return_when=asyncio.FIRST_COMPLETED)
        finally:
            server.should_exit = True
            producer.cancel()
            try:
                with suppress(asyncio.CancelledError):
                    await producer
            finally:
                await http
