"""Run a single independent trial. The parent owns timeouts and checks the raw files."""

from __future__ import annotations

import asyncio
import faulthandler
import json
import os
import platform
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from scripts.night_alternatives import Alternative

import pynvml as nv

import gpu_utilizer
from gpu_utilizer import GPUTask
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.workers.worker_pool import WorkerPool
from scripts.load_profile import BatchProfile, TimedQueue
from scripts.load_redis import PrivateRedis
from scripts.night_data import append, dump, raw, read, records
from scripts.night_models import CFG, MODELS, SHAPES, SIZES

now = time.perf_counter
FIELDS = (
    "gpu_seconds",
    "transfer_seconds",
    "cpu_seconds",
    "cpu_prepare_seconds",
    "cpu_staging_seconds",
    "cpu_finalize_seconds",
    "cpu_decode_seconds",
    "peak_preparing_batches",
    "peak_ready_slots",
    "cpu_controls",
    "intraop_threads",
    "interop_threads",
    "model_cache_hits",
    "model_loads",
    "model_load_ms",
    "model_evictions",
    "model_offloads",
    "model_restores",
    "model_events",
    "cuda_gap_ms",
    "cuda_span_ms",
    "process_peak_mb",
    "peak_memory_mb",
    "pinned_pool_mb",
    "ram_mb",
    "parent_sent_ns",
    "parent_received_ns",
    "child_received_ns",
    "child_finished_ns",
)


def sample(device):
    def get(fn, *a):
        try:
            return getattr(nv, fn)(device, *a)
        except (nv.NVMLError, AttributeError):
            return None

    ram = get("nvmlDeviceGetMemoryInfo")
    util = get("nvmlDeviceGetUtilizationRates")
    decoder = get("nvmlDeviceGetDecoderUtilization")
    watts = get("nvmlDeviceGetPowerUsage")
    return dict(
        mb=ram.used / 1048576 if ram else None,
        free_mb=ram.free / 1048576 if ram else None,
        util=util.gpu if util else None,
        decoder=decoder[0] if decoder else None,
        w=watts / 1000 if watts is not None else None,
        temp=get("nvmlDeviceGetTemperature", nv.NVML_TEMPERATURE_GPU),
        clock=get("nvmlDeviceGetClockInfo", nv.NVML_CLOCK_SM),
        mem_clock=get("nvmlDeviceGetClockInfo", nv.NVML_CLOCK_MEM),
        throttle=get("nvmlDeviceGetCurrentClocksEventReasons")
        if hasattr(nv, "nvmlDeviceGetCurrentClocksEventReasons")
        else get("nvmlDeviceGetCurrentClocksThrottleReasons"),
    )


class Queue(TimedQueue):
    trial: Trial

    def _submission_args(self, task, *args, **kwargs):
        a = super()._submission_args(task, *args, **kwargs)
        self.trial.by_task[task.task_id]["proposal"] = a[0]
        return a

    async def claim_tasks(self, *args, **kwargs):
        out = (
            await QueueManager.claim_tasks(self, *args, **kwargs)
            if self.profile is None
            else await super().claim_tasks(*args, **kwargs)
        )
        t = self.trial
        for jid, task, _ in out:
            r = t.by_task[task.task_id]
            r["t_claimed"] = t.elapsed()
            r.setdefault("attempts", []).append(self.attempt_id(jid))
        return out

    async def complete_tasks(self, items):
        accepted = await super().complete_tasks(items)
        for (_, res, _), ok in zip(items, accepted, strict=True):
            r = self.trial.by_task[res.task_id]
            r["t_committed"] = self.trial.elapsed()
            if not ok:
                r["stale"] = r.get("stale", 0) + 1
        return accepted


class Pool(WorkerPool):
    trial: Trial

    async def execute_reserved(self, worker_id, items, **kwargs):
        t = self.trial
        start = t.elapsed()
        model = items[0][1].model
        batch = len(t.batches)
        info = dict(
            batch=batch,
            t=start,
            k=MODELS.index(model),
            worker=worker_id,
            width=len(items),
            users=len({x.user_id for _, x, _ in items}),
            projects=len({(x.team_id, x.project_id) for _, x, _ in items}),
        )
        if info["projects"] > 1 or (CFG["scope"] == "user" and info["users"] > 1):
            t.ownership_errors += 1
        t.batches.append(info)
        for jid, task, _ in items:
            r = t.by_task[task.task_id]
            r.update(t_started=start, batch=batch, worker=worker_id)
            if jid != r.get("proposal"):
                t.ownership_errors += 1
        results = await super().execute_reserved(worker_id, items, **kwargs)
        end = t.elapsed()
        worker = self.workers.get(worker_id)
        m = worker.task_process.meta if worker else {}
        info.update({k: m[k] for k in FIELDS if k in m})
        info["end"] = end
        if worker:
            info["pid"] = worker.task_process.pid
        for _, task, _ in items:
            t.by_task[task.task_id]["t_done"] = end
        return results


def task(row):
    k = row["k"]
    opts: dict = {"memory_auto": True} if CFG["adaptive"] else {}
    return GPUTask(
        model=MODELS[k],
        handler="night." + str(k),
        tags={"precision": "fp16"},
        priority=row["priority"],
        team_id=row["team"],
        user_id=row["user"],
        project_id=row["project"],
        max_batch_size=CFG["caps"][k],
        max_batch_wait_ms=CFG["wait"][k],
        timeout=120,
        max_retries=1,
        memory_estimate=(256, 1152, 384, 256)[k],
        model_memory_mb=SIZES[k],
        batch_key="fixed",
        **opts,
    )


def verified(r, ret, data):
    if not isinstance(data, dict):
        return False
    k = r["k"]
    return bool(
        data.get("valid")
        and data.get("uid") == r["user"]
        and data.get("team") == r["team"]
        and data.get("project") == r["project"]
        and data.get("job") == ret == r["id"]
        and data.get("task") == r["task"]
        and data.get("model") == k
        and data.get("variant") == r["variant"]
        and (
            tuple(data["shape"]) == SHAPES[k]
            if k
            else (r["variant"] or data["tokens"] == 10)
        )
    )


async def finish_monitor(stop, job, seconds=2):
    stop.set()
    done, _ = await asyncio.wait({job}, timeout=seconds)
    if not done:
        job.cancel()
        done, _ = await asyncio.wait({job}, timeout=seconds)
    if not done:
        raise TimeoutError("monitor did not exit")
    if not job.cancelled():
        job.result()


class Trial:
    def __init__(self, path, plan):
        self.path = path
        self.s = plan
        self.rows = []
        self.batches = []
        self.by_task = {}
        self.observed = {}
        self.begin = now()
        self.start = self.begin
        self.done = 0
        self.pending = 0
        self.peak = 0
        self.ownership_errors = 0
        self.workers = set()
        self.other: Alternative | None = None
        self.side_redis = None
        self.pool = None
        self.q = None
        self.scheduler = None
        self.stop = asyncio.Event()
        self.monitor = None
        self.peak_buffer = 0
        self.max_connections = 0
        self.max_outstanding = 0
        self.got = asyncio.Event()
        self.startup = True
        self.crash = False

    def elapsed(self):
        return now() - self.start

    async def observe(self):
        import psutil  # ty: ignore[import-not-found]  # Installed in the benchmark environment.

        nv.nvmlInit()
        device = nv.nvmlDeviceGetHandleByIndex(0)
        proc = psutil.Process()
        tick = 0
        minute = 0
        last_count = 0
        last_done = now()
        last_dump = 0.0
        samples: list[dict] = []
        while not self.stop.is_set():
            t = now()
            gpu = sample(device)
            gpu.update(host_cpu=psutil.cpu_percent(), proc_cpu=proc.cpu_percent())
            if gpu["temp"] is not None and gpu["temp"] >= 87:
                raise RuntimeError("Temperature safety cutoff")
            workers = list(self.pool.workers.values()) if self.pool else []
            pids = (
                [w.task_process.pid for w in workers if w.task_process.pid]
                if self.pool
                else sorted(self.workers)
            )
            rss = {proc.pid: proc.memory_info().rss // 1048576}
            for p in pids:
                with suppress(psutil.Error):
                    rss[p] = psutil.Process(p).memory_info().rss // 1048576
            stamp = self.elapsed()
            qdepth = None
            stats = {}
            if self.q and tick % 3 == 0:
                try:
                    async with asyncio.timeout(1):
                        qdepth = await self.q.pending_count()
                        clients = await self.q.db.info("clients")
                        self.max_connections = max(
                            self.max_connections, clients["connected_clients"]
                        )
                except (TimeoutError, OSError):
                    stats["read_error"] = True
            if self.side_redis and tick % 3 == 0:
                async with asyncio.timeout(1):
                    self.max_connections = max(
                        self.max_connections,
                        (await self.side_redis.info("clients"))["connected_clients"],
                    )
                    qdepth = await self.side_redis.llen("night")
            if self.scheduler and hasattr(self.scheduler, "cluster") and tick % 10 == 0:
                c = self.scheduler.cluster
                f = c.forecast.state
                stats = dict(
                    distributed=c.distributed,
                    cpu=dict(self.scheduler.cpu.stats) if self.scheduler.cpu else None,
                    forecast={
                        k: f.get(k)
                        for k in (
                            "enabled",
                            "confidence",
                            "actual_wape",
                            "actual_mae",
                            "horizons",
                            "metrics",
                        )
                    },
                    warmups=dict(self.scheduler._warmup_stats),
                    decisions=dict(c._counters),
                )
            point = dict(
                t=stamp,
                boot=self.startup,
                wall=time.time(),
                pids=pids,
                workers=len(pids),
                rss=rss,
                clients=self.max_connections,
                completed=self.done,
                outstanding=self.pending,
                queued=qdepth,
                **gpu,
                **stats,
            )
            append(self.path / "samples.jsonl", point)
            if not self.startup:
                samples.append(point)
                if self.pending == 0 or self.done != last_count:
                    last_done = t
                    last_count = self.done
                if t - last_done > 60 and t - last_dump > 40:
                    with (self.path / "stacks.txt").open("a") as out:
                        faulthandler.dump_traceback(file=out, all_threads=True)
                    last_dump = t
                if t - last_done > 150:
                    raise RuntimeError("No completions for 150s with outstanding work")
                if stamp >= (minute + 1) * 60:
                    end = (minute + 1) * 60
                    bucket = [
                        r
                        for r in self.rows
                        if end - 60 <= r.get("t_received", -1) < end
                    ]
                    lag = [
                        r["t_sent"] - r["t_planned"]
                        for r in self.rows
                        if end - 60 <= r.get("t_sent", -1) < end
                    ]
                    append(
                        self.path / "minutes.jsonl",
                        dict(
                            minute=minute + 1,
                            valid=sum(r["valid"] for r in bucket),
                            received=len(bucket),
                            errors=sum(not r["valid"] for r in bucket),
                            peak_queued=max(
                                (p["queued"] or 0 for p in samples), default=0
                            ),
                            peak_mb=max((p["mb"] or 0 for p in samples), default=None),
                            peak_rss=max(sum(p["rss"].values()) for p in samples),
                            workers=sorted({p["workers"] for p in samples}),
                            max_lag=max(lag, default=None),
                            outstanding=self.pending,
                            controls=[
                                json.loads(s)
                                for s in sorted(
                                    {
                                        json.dumps(b.get("cpu_controls"))
                                        for b in self.batches
                                        # Direct and Celery batches only report start on receipt.
                                        if end - 60 <= b.get("t", -1) < end
                                    }
                                )
                            ],
                        ),
                    )
                    minute += 1
                    samples = []
            tick += 1
            try:
                await asyncio.wait_for(self.stop.wait(), max(0.01, 0.38 - (now() - t)))
            except TimeoutError:
                pass

    async def warm(self, server):
        self.q = Queue(
            redis_url=server.url,
            namespace="night:" + uuid4().hex,
            max_queue_size=8000,
            result_ttl=max(300, self.s["seconds"] + 240),
            retry_backoff=0.05,
        )
        q = self.q
        q.trial = self
        if self.s["group"] == "profile":
            q.profile = BatchProfile()
        await q.connect()
        pool = Pool(
            [0],
            max_workers=CFG["workers"],
            min_workers=1,
            auto_scaling=CFG["scale"],
            strict_telemetry=True,
            handler_modules=["scripts.night_models"],
            runtime_config={
                "profile_batches": True,
                "model_cache_mb": CFG["limits"]["model_cache_mb"],
                "worker_cpu_threads": 1,
                "model_warmup": {},
                "artifact_root": str(server.directory / "artifacts"),
            },
        )
        pool.trial = self
        self.pool = pool
        opts = (
            {}
            if CFG["old"]
            else dict(
                placement_mode=CFG["placement"],
                adaptive_cpu=CFG["adaptive_cpu"],
                cpu_budget=CFG["limits"]["cpu_budget"],
                forecast_enabled=CFG["forecast"],
                slo_policies=CFG.get("slo"),
                placement_strategy=CFG.get("strategy", "balanced"),
            )
        )
        sched = GPUScheduler(
            q,
            worker_pool=pool,
            adaptive_scheduling=CFG["adaptive"],
            auto_scaling=CFG["scale"],
            strict_telemetry=True,
            predictive_warmup=CFG["predictive"],
            persist_profiles=False,
            scheduling_policy=CFG["policy"],
            vram_reserve_mb=CFG["limits"]["reserve_mb"],
            **opts,
        )
        self.scheduler = sched
        await sched.start()
        self.observed["registration"] = {}
        self.observed["cold"] = []
        for wid, w in list(pool.workers.items()):
            self.observed["registration"][wid] = {
                k: v
                for k, v in w.task_process.options.items()
                if k.startswith("night.")
            }
            for k in range(4):
                t = now()
                request = task(
                    dict(k=k, user="warm", team="t0", project="p0", priority=1)
                )
                res = await w.execute_task(request, 0)
                data = res.result_data
                if not data or not data.get("valid"):
                    raise RuntimeError(
                        f"warmup {k} failed: {res.error_code} {str(res.error_message)[:250]}"
                    )
                self.observed["cold"].append(
                    dict(
                        k=k,
                        worker=wid,
                        seconds=now() - t,
                        peak=data["reserved"],
                        threads=data["threads"],
                    )
                )
        self.observed.update(
            initial_workers=len(pool.workers),
            auto_scaling=pool.auto_scaling,
            scheduler=sched.scheduling_policy,
            adaptive=sched.adaptive_scheduling,
            predictive=sched.predictive_warmup,
            placement=sched.cluster.mode if hasattr(sched, "cluster") else "legacy",
        )
        self.observed["redis"] = (await q.db.info("server"))["redis_version"]

    def receive(self, r, jid, data, status, error=None):
        valid = status == "completed" and verified(r, jid, data)
        r.update(t_received=self.elapsed(), returned=jid, status=status, valid=valid)
        if error:
            r["error"] = error
        if data:
            r.update(
                rmse=data.get("rmse"),
                tokens=data.get("tokens"),
                micro=data.get("micro"),
                pid=data.get("pid"),
                reserved=data.get("reserved"),
                allocated=data.get("allocated"),
                threads=data.get("threads"),
            )
            if "compute" in data:
                r.update(
                    prep=[
                        data["prep"][0] - self.start,
                        data["prep"][1] - self.start,
                        data["prep"][2],
                    ],
                    compute=[v - self.start for v in data["compute"]],
                )
        self.done += 1
        self.pending -= 1
        self.got.set()

    async def collect(self, assigned):
        assert self.q is not None
        async for group in self.q.watch_results(list(assigned)):
            for res in group:
                r = assigned[res.job_id]
                r.update(
                    attempt=res.attempt_id if hasattr(res, "attempt_id") else None,
                    dispatch=getattr(res, "dispatch_id", None),
                    reported_batch=res.batch_size,
                    cache=res.model_cache_hit,
                    queue_time=res.queue_time,
                )
                status = str(res.status)
                if status == "timeout":
                    status = "expired"
                self.receive(
                    r,
                    res.job_id,
                    res.result_data,
                    status,
                    res.error_code or ("job_error" if status != "completed" else None),
                )

    async def queue_page(self, page, tg):
        assert self.q is not None
        jobs = []
        for r in page:
            t = task(r)
            r["task"] = t.task_id
            self.by_task[t.task_id] = r
            jobs.append((t, r["variant"]))
        sent = self.elapsed()
        for r in page:
            r["t_sent"] = sent
        try:
            ids, err = await self.q.submit_batch(jobs)
        except (TimeoutError, ConnectionError, OSError) as exc:
            err = type(exc).__name__
            ids = []
            for r in page:
                if r.get("proposal") and await self.q.get_job_info(r["proposal"]):
                    ids.append(r["proposal"])
                else:
                    ids.append(None)
                    r["status"] = "ambiguous"
        accepted = self.elapsed()
        assigned = {}
        for i, r in enumerate(page):
            if i >= len(ids) or not ids[i]:
                r.setdefault("status", "rejected")
                r["error"] = err
                self.got.set()
                continue
            jid = ids[i]
            r.update(id=jid, t_accepted=accepted)
            assigned[jid] = r
        self.pending += len(assigned)
        self.peak = max(self.peak, self.pending)
        if assigned:
            tg.create_task(self.collect(assigned))

    async def produce(self, events, buf):
        for r in events:
            delay = r["t_planned"] - self.elapsed()
            if delay > 0:
                await asyncio.sleep(delay)
            self.rows.append(r)
            try:
                buf.put_nowait(r)
                self.peak_buffer = max(self.peak_buffer, buf.qsize())
            except asyncio.QueueFull:
                r.update(status="generator_missed", error="producer_full")
        await buf.put(None)

    async def drive(self, events, send):
        s = self.s
        d = s["seconds"]
        self.start = now()
        self.startup = False
        self.observed.update(startup_s=self.start - self.begin, wall=time.time())
        async with asyncio.TaskGroup() as tg:
            if s["flow"] == "sat":
                i = 0
                while self.elapsed() < d:
                    size = min(s["window"] - self.pending, 64)
                    if size > 0:
                        page = events[i : i + size]
                        if not page:
                            raise RuntimeError("saturated trace exhausted")
                        self.rows.extend(page)
                        for r in page:
                            r["t_planned"] = self.elapsed()
                        i += len(page)
                        await send(page, tg)
                    else:
                        self.got.clear()
                        with suppress(TimeoutError):
                            await asyncio.wait_for(
                                self.got.wait(), max(0.001, d - self.elapsed())
                            )
            else:
                buf = asyncio.Queue(2048)
                tg.create_task(self.produce(events, buf))
                finished = False
                while not finished:
                    r = await buf.get()
                    if r is None:
                        break
                    page = [r]
                    while not buf.empty() and len(page) < 64:
                        r = buf.get_nowait()
                        if r is None:
                            finished = True
                            break
                        page.append(r)
                    await send(page, tg)
                if self.elapsed() < d:
                    await asyncio.sleep(d - self.elapsed())
            self.observed.update(feed_s=self.elapsed(), backlog=self.pending)
        self.observed.update(
            elapsed_s=self.elapsed(),
            peak_pending=self.peak,
            peak_buffer=self.peak_buffer,
            ownership_errors=self.ownership_errors,
            connections=self.max_connections,
        )

    async def run(self, server, events):
        self.monitor = asyncio.create_task(self.observe())

        async def work():
            send = self.queue_page
            if CFG["engine"] == "queue":
                await self.warm(server)
            else:
                from scripts.night_alternatives import Alternative

                if CFG["engine"] == "celery":
                    from redis.asyncio import Redis

                    self.side_redis = Redis.from_url(server.url)
                self.other = Alternative(self)
                await self.other.warm(server)
                send = self.other.page
            self.observed.update(
                python=platform.python_version(),
                import_path=gpu_utilizer.__file__,
                version=gpu_utilizer.__version__,
            )
            dump(self.path / "ready.json", self.observed)
            async with asyncio.timeout(self.s["seconds"] + self.s.get("drain", 210)):
                await self.drive(events, send)
            if self.q:
                assert self.scheduler is not None
                q = self.q
                self.observed["redis_metrics"] = q.metrics_snapshot()
                if q.profile:
                    self.observed["profile"] = q.profile.summary()
                self.observed["lost_ownership"] = self.scheduler.lost_ownership.is_set()
                if hasattr(self.scheduler, "cluster"):
                    cl = self.scheduler.cluster
                    st = cl.stats()
                    self.observed["cluster"] = {
                        key: st[key]
                        for key in (
                            "mode",
                            "metrics",
                            "distributed",
                            "known_agents",
                            "cpu",
                            "slo",
                        )
                    }
                    self.observed["forecast"] = {
                        key: st["forecast"].get(key)
                        for key in (
                            "enabled",
                            "confidence",
                            "metrics",
                            "actual_mae",
                            "actual_wape",
                        )
                    }
                    self.observed["warmups"] = dict(self.scheduler._warmup_stats)
                self.observed["redis_eval"] = (await q.db.info("commandstats")).get(
                    "cmdstat_evalsha"
                )
                self.observed["queue_empty"] = (await q.pending_count()) == 0

        process = asyncio.create_task(work())
        try:
            done, _ = await asyncio.wait(
                {process, self.monitor}, return_when=asyncio.FIRST_COMPLETED
            )
            if self.monitor in done:
                self.monitor.result()
                raise RuntimeError("monitor exited prematurely")
            await process
        finally:
            if not process.done():
                process.cancel()
                await asyncio.wait({process}, timeout=3)
            try:
                await finish_monitor(self.stop, self.monitor)
            finally:
                raw(self.path / "jobs.jsonl.gz", self.rows)
                raw(self.path / "batches.jsonl.gz", self.batches)
                dump(self.path / "observed.json", self.observed)
                if self.scheduler:
                    await self.scheduler.stop()
                if self.q:
                    await self.q.disconnect()
                if self.other is not None:
                    await self.other.close()
                if self.side_redis:
                    await self.side_redis.aclose()


async def execute(path):
    plan = read(path / "plan.json")
    events = records(path.parent.parent / "traces" / (plan["trace"] + ".jsonl.gz"))
    with tempfile.TemporaryDirectory(dir=os.environ["NIGHT_PRIVATE"]) as tmp:
        service = PrivateRedis(Path(tmp))
        try:
            await service.start()
            run = Trial(path, plan)
            await run.run(service, events)
        finally:
            service.stop()


if __name__ == "__main__":
    with (Path(sys.argv[1]) / "stacks.txt").open("w") as log:
        faulthandler.dump_traceback_later(float(sys.argv[2]) - 10, file=log)
        asyncio.run(execute(Path(sys.argv[1])))
        faulthandler.cancel_dump_traceback_later()
