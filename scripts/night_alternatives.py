"""Windows PyTorch and real Celery solo baselines with the same model functions."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from typing import Any
from uuid import uuid4

from scripts.night_models import CFG, check, forward, load, read_input

clock = time.perf_counter


@cache
def weights(k):
    return load(k)


def calculate(events):
    import torch

    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    k = events[0]["k"]
    started = clock()
    t = []
    batch = []
    for r in events:
        a = clock()
        batch.append(read_input(k, r["variant"]))
        t.append([a, clock(), 0])
    net = weights(k)
    inputs: Any = torch.stack(batch) if k != 3 else batch
    begin, transferred, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    begin.record()
    if k != 3:
        inputs = inputs.cuda(non_blocking=True)
    transferred.record()
    f = clock()
    y = forward(k, net, inputs)
    end.record()
    g = clock()
    rows = check(k, y, [r["variant"] for r in events])
    done = clock()
    for r, p, info in zip(rows, t, events, strict=True):
        r.update(
            uid=info["user"],
            team=info["team"],
            project=info["project"],
            job=info["id"],
            task=info["task"],
            model=k,
            variant=info["variant"],
            micro=len(rows),
            threads=torch.get_num_threads(),
            pid=os.getpid(),
            reserved=torch.cuda.max_memory_reserved() // 1048576,
            allocated=torch.cuda.max_memory_allocated() // 1048576,
            prep=p,
            compute=[f, g, done],
        )
    return dict(
        rows=rows,
        started=started,
        done=done,
        transfer_seconds=begin.elapsed_time(transferred) / 1000,
        gpu_seconds=transferred.elapsed_time(end) / 1000 if end.query() else None,
        cpu_prepare_seconds=sum(p[1] - p[0] for p in t),
        cpu_finalize_seconds=done - g,
    )


def celery_app(url):
    from celery import Celery  # ty: ignore[import-not-found]  # Only needed by the Celery comparison.

    app = Celery("night", broker=url, backend=url)
    app.conf.update(
        worker_prefetch_multiplier=1,
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_ignore_result=False,
        broker_connection_retry_on_startup=False,
        result_expires=3600,
        worker_send_task_events=False,
        task_send_sent_event=False,
        worker_enable_remote_control=False,
        worker_hijack_root_logger=False,
    )
    return app


def serve(url):
    app = celery_app(url)
    app.task(name="night.infer")(calculate)
    app.worker_main(
        [
            "worker",
            "--pool=solo",
            "--concurrency=1",
            "--without-gossip",
            "--without-mingle",
            "--without-heartbeat",
            "--loglevel=ERROR",
            "-Q",
            "night",
        ]
    )


class Alternative:
    def __init__(self, t):
        self.trial = t
        self.direct = CFG["engine"] == "pytorch"
        self.process = None
        self.app = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.groups = {}
        self.pending = []
        self.remote = ThreadPoolExecutor(max_workers=1)
        self.wire_counter = 0

    async def warm(self, server):
        t = self.trial
        if not self.direct:
            self.process = multiprocessing.get_context("spawn").Process(
                target=serve, args=(server.url,)
            )
            self.process.start()
            self.app = celery_app(server.url)
        t.observed.update(
            initial_workers=1,
            auto_scaling=False,
            engine=CFG["engine"],
            pool="single thread" if self.direct else "Windows Celery solo 1",
            cold=[],
        )
        for k in range(4):
            events = [
                dict(
                    k=k,
                    user="warm",
                    variant=0,
                    team="t",
                    project="p",
                    task="warm",
                    id="warm",
                )
            ]
            start = clock()
            job = await self.submit(events)
            out = await self.fetch(job)
            assert out["rows"][0]["valid"]
            t.workers.add(out["rows"][0]["pid"])
            t.observed["cold"].append(dict(k=k, seconds=clock() - start))

    async def submit(self, events):
        loop = asyncio.get_running_loop()
        if self.direct:
            return loop.run_in_executor(self.executor, calculate, events)

        def publish():
            assert self.app is not None
            return self.app.send_task(
                "night.infer", args=(events,), queue="night", retry=False
            )

        return await loop.run_in_executor(self.executor, publish)

    async def fetch(self, job):
        if self.direct:
            return await job

        def get():
            until = clock() + 180
            while not job.ready():
                if clock() >= until:
                    raise TimeoutError("Celery result not ready")
                time.sleep(0.002)
            try:
                return job.get(timeout=2)
            finally:
                job.forget()
                # Drop the subscription while the isolated Redis is still alive.
                job.backend.remove_pending_result(job)
                job.backend = None

        return await asyncio.get_running_loop().run_in_executor(self.remote, get)

    async def flush(self, group):
        rows, event = group
        if CFG["manual"] and not event.is_set():
            try:
                await asyncio.wait_for(event.wait(), CFG["wait"][0] / 1000)
            except TimeoutError:
                pass
        k = rows[0]["k"]
        if self.groups.get(k) is group:
            self.groups.pop(k)
        t = self.trial
        batch = len(t.batches)
        info = dict(
            batch=batch,
            k=k,
            width=len(rows),
            users=len({r["user"] for r in rows}),
            projects=1,
        )
        t.batches.append(info)
        wire = []
        for r in rows:
            r.update(batch=batch, t_sent=t.elapsed())
            wire.append(
                {
                    f: r[f]
                    for f in ("k", "task", "id", "user", "team", "project", "variant")
                }
            )
        job = await self.submit(wire)
        accepted = t.elapsed()
        data = await self.fetch(job)
        started = data["started"] - t.start
        done = data["done"] - t.start
        assert started >= rows[0]["t_sent"] - 0.001 and done <= t.elapsed() + 0.001
        info.update(
            t=started,
            end=done,
            **{k: v for k, v in data.items() if k.endswith("_seconds")},
        )
        for r, res in zip(rows, data["rows"], strict=True):
            r.update(
                t_accepted=min(accepted, started) if self.direct else accepted,
                t_started=started,
                t_done=done,
                attempts=[job.id if not self.direct else str(batch)],
            )
            t.receive(r, res["job"], res, "completed")

    async def page(self, rows, tg):
        t = self.trial
        for r in rows:
            r.update(id=uuid4().hex, task=uuid4().hex)
            t.pending += 1
            t.peak = max(t.peak, t.pending)
            k = r["k"]
            if k not in self.groups:
                self.groups[k] = ([], asyncio.Event())
                tg.create_task(self.flush(self.groups[k]))
            page, gate = self.groups[k]
            page.append(r)
            if len(page) >= (CFG["micro"][k] if CFG["manual"] else 1):
                del self.groups[k]
                gate.set()

    async def close(self):
        if self.process:
            self.process.terminate()
            self.process.join(6)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(5)
        if self.app:
            self.app.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.remote.shutdown(wait=False, cancel_futures=True)
