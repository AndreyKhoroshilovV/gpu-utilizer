"""Boundary checks for scheduling and SDK decisions."""

from datetime import datetime, timedelta, timezone

import pytest

from gpu_utilizer.api import wire
from gpu_utilizer.api.client import GPUUtilizer, SubmissionError
from gpu_utilizer.api.rpc_client import GrpcTransport
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.core.admission import batch_groups, choose_worker
from gpu_utilizer.core.placement import PROTOCOL, DeviceIndex, signature
from gpu_utilizer.core.prediction import ResourcePredictor, workload_key
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


def test_batch_deadline_excludes_the_exact_instant():
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)
    rows = [
        (
            str(offset),
            GPUTask(
                model="demo",
                handler="infer",
                max_batch_size=4,
                deadline=now + timedelta(microseconds=offset),
            ),
        )
        for offset in (-1, 0, 1)
    ]
    groups = batch_groups(rows, {"infer"}, {}, now.timestamp())
    assert [jid for group in groups.values() for jid in group] == ["1"]


@pytest.fixture
def offers():
    task = GPUTask(model="demo", handler="infer", memory_estimate=100)
    key = signature(workload_key(task))
    index = DeviceIndex()
    index.update(
        [
            dict(
                agent_id=name,
                device_uuid=f"gpu-{name}",
                gpu_id=0,
                protocol=PROTOCOL,
                updated_at=1000.0,
                state="idle",
                telemetry_ok=True,
                memory_free=1024,
                handlers=["infer"],
                free_slots=1,
                hourly_rate=rate,
                estimates={key: dict(samples=8, times={"1": ms})},
            )
            for name, rate, ms in (("fast", 3600, 25), ("cheap", 360, 100))
        ]
    )
    return index, task


def test_exact_eta_beats_cheaper_late_offer_on_first_and_cached_rankings(offers):
    index, task = offers
    for budget, expected in ((25, "fast"), (26, "fast"), (100, "cheap")):
        decision = index.select(task, 1, "cost", remaining_ms=budget, now=1000)
        assert decision.offers[0].agent_id == expected


def test_cost_cap_is_inclusive_for_both_offers(offers):
    index, task = offers
    # At $360/h a 100 ms run costs $0.01. At $3600/h a 25 ms run costs $0.025.
    for cap, expected in ((0.009, []), (0.01, ["cheap"]), (0.025, ["fast", "cheap"])):
        decision = index.select(task, 1, "latency", cost_limit=cap, now=1000)
        assert [o.agent_id for o in decision.offers] == expected


@pytest.mark.parametrize(("initialization", "expected"), [(50, 200), (300, 300)])
def test_lazy_first_load_overlaps_cold_model_load(
    monkeypatch, initialization, expected
):
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    pool = WorkerPool([0], max_workers=1)
    worker = GPUWorker("w", [0], pool.context_manager, handler_modules=[])
    worker.status = WorkerStatus.IDLE
    worker.task_process.handlers = ["infer"]
    pool.workers["w"] = worker
    pool.worker_assignments["w"] = [0]
    pool.idle_workers.append("w")
    pool.startup_seconds[0] = 1.5
    task = GPUTask(
        handler="infer", model="demo", memory_estimate=16, model_memory_mb=100
    )
    predictor = ResourcePredictor()
    for _ in range(4):
        predictor.observe(
            0,
            task,
            1,
            JobResult(
                job_id="job",
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                execution_time=0.25,
                model_load_time=0.2,
            ),
        )
    worker._first_load_ms = initialization
    worker.is_running = True  # Its child has exited and the next call will restart it.
    plan = choose_worker(pool, task, {}, 0, predictor=predictor)
    assert plan and plan.completion_ms == pytest.approx(1500 + expected + 50)
    # A live worker only incurs the ordinary cold load.
    monkeypatch.setattr(worker.task_process, "is_alive", lambda: True)
    plan = choose_worker(pool, task, {}, 0, predictor=predictor)
    assert plan and plan.completion_ms == pytest.approx(250)


def test_single_submission_includes_the_exact_wire_limit(monkeypatch):
    sizes = []

    class Service:
        def SubmitBatch(self, request, **kwargs):
            sizes.append(len(request.SerializeToString()))
            return pb.Accepted(job_ids=["job"])

    monkeypatch.setattr(GrpcTransport, "sync", property(lambda _: Service()))
    task = GPUTask(model="demo")
    with GPUUtilizer("grpc://queue.test:50051") as client:
        assert client.submit_batch_sync([task], ["abc"]) == ["job"]
        # Match the complete envelope, including the repeated field's prefix.
        limit = sizes[0]
        monkeypatch.setattr(wire, "MESSAGE_BYTES", limit)
        assert client.submit_batch_sync([task], ["abc"]) == ["job"]
        with pytest.raises(SubmissionError, match="message limit") as error:
            client.submit_batch_sync([task], ["abcd"])
        assert error.value.accepted == []
        assert client.submit_batch_sync([task], ["ab"]) == ["job"]
    assert sizes == [limit, limit, limit - 1]
