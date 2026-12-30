"""Numerical controls for graph invalidation, side streams and partial residency."""

import importlib
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from gpu_utilizer import GPUTask, JobStatus, handlers, local
from gpu_utilizer.memory import residency
from gpu_utilizer.memory.immutable import InferenceWeights, WeightSpec
from gpu_utilizer.memory.streaming import StreamedModel
from gpu_utilizer.workers.context_manager import CUDAContextManager
from gpu_utilizer.workers.gpu_worker import GPUWorker


@pytest.fixture
def audit(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    for module, name in (
        (handlers, "_REGISTRY"),
        (handlers, "_OPTIONS"),
        (residency, "_LOADERS"),
    ):
        monkeypatch.setattr(module, name, getattr(module, name).copy())
    for key, value in {
        "MODEL_CACHE_MB": "128",
        "MODEL_CPU_CACHE_MB": "16",
        "MODEL_SHARED_CACHE_MB": "0",
        "MODEL_STAGING_MB": "2",
        "CUDA_GRAPH_CACHE_SIZE": "4",
        "CUDA_GRAPH_CACHE_MB": "64",
        "PINNED_POOL_MB": "4",
        "ARTIFACT_ROOT": str(tmp_path),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delitem(sys.modules, "audit_cuda_handlers", raising=False)
    try:
        yield importlib.import_module("audit_cuda_handlers")
    finally:
        sys.modules.pop("audit_cuda_handlers", None)


@pytest.fixture
def cuda(audit):
    if os.getenv("GPU_UTILIZER_TEST_CUDA") != "1":
        pytest.skip("set GPU_UTILIZER_TEST_CUDA=1 for CUDA tests")
    import torch

    assert torch.cuda.is_available()
    return torch


def _eager(torch, tokens, version, precision, device):
    """Direct reference, constructed without the registered builder or state dict."""
    dtype = torch.float32 if precision == "fp32" else torch.float16
    offsets = {"v1": (1, 2, 4, 8), "v2": (-1, -2, -4, -8)}[version]
    with torch.inference_mode():
        x = torch.tensor(
            [[token + j / 2 for j in range(32)] for token in tokens],
            dtype=dtype,
            device=device,
        )
        # A direct eager affine stack, independent of graph capture and cache.
        for bias in offsets:
            x = torch.nn.functional.linear(
                x,
                torch.eye(32, dtype=dtype, device=device),
                torch.full((32,), bias, dtype=dtype, device=device),
            )
        return x.float().cpu()


def _compare(torch, expected, actual):
    assert actual.shape == expected.shape
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    maximum = (actual - expected).abs().max().item()
    # Identity products and half-integer additions below 256 are exact in
    # both FP16 and FP32, even with TF32-enabled matrix multiplication.
    assert maximum == 0, f"maximum absolute error {maximum}"
    return maximum


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_cpu_detects_wrong_version_mixed_layers_and_swapped_answers(audit, precision):
    torch = pytest.importorskip("torch")
    tokens = [2, 9]
    task = GPUTask(model="audit.layers", version="v1", tags={"precision": precision})
    ctx = handlers.TaskContext(task, "cpu", "audit")
    state = audit.weights(ctx)
    x = torch.stack([audit.prepare(ctx, token) for token in tokens])
    expected = _eager(torch, tokens, "v1", precision, "cpu")
    model = StreamedModel(
        InferenceWeights(None, 0, 0),
        WeightSpec(audit.build, lambda _: state, "cpu-control", 2, 1),
        (task.model, task.version, precision),
        ctx,
        "cpu",
        True,
    )
    actual = model(x).float()
    _compare(torch, expected, actual)
    assert model.stats["groups"] == 2
    for wrong in (actual.flip(0), _eager(torch, tokens, "v2", precision, "cpu")):
        with pytest.raises(AssertionError, match="maximum absolute error"):
            _compare(torch, expected, wrong)
    # Change just the last group in this synthetic control, leaving the
    # other three independently signed layer biases intact.
    state["3.bias"].neg_()
    with pytest.raises(AssertionError, match="maximum absolute error 16"):
        _compare(torch, expected, model(x).float())
    with pytest.raises(AssertionError):
        _compare(torch, expected, torch.full_like(actual, float("nan")))


@asynccontextmanager
async def _worker(tmp_path):
    worker = GPUWorker(
        "audit",
        [0],
        CUDAContextManager([0]),
        handler_modules=["audit_cuda_handlers"],
        runtime_config=dict(
            artifact_root=str(tmp_path),
            model_warmup={},
            worker_cpu_threads=1,
            model_cache_mb=128,
            model_cpu_cache_mb=16,
            model_staging_mb=2,
            model_shared_cache_mb=8,
            model_shared_cache_dir=str(tmp_path / "weights"),
        ),
    )
    try:
        await worker.start()
        yield worker
    finally:
        await worker.stop()


async def _run(torch, worker, handler, model, tokens, version, precision, action=""):
    tags = {"precision": precision, "action": action}
    if worker is None:
        jobs = local.submit(
            handler, tokens, dict(version=version, tags=tags), group=True
        )
        ids = [job.job_id for job in jobs]
        results = [job.result() for job in jobs]
    else:
        ids = [f"{model}-{version}-{precision}-{n}" for n in tokens]
        task = GPUTask(model=model, handler=handler, version=version, tags=tags)
        results = await worker.execute_batch(
            [(jid, task, n) for jid, n in zip(ids, tokens, strict=True)]
        )
    assert [r.job_id for r in results] == ids
    assert all(r.status == JobStatus.COMPLETED for r in results), [
        r.error_message for r in results
    ]
    assert all(r.batch_size == len(tokens) for r in results)
    rows = []
    for result in results:
        assert isinstance(result.result_data, dict)
        rows.append(result.result_data)
    assert [row["job"] for row in rows] == ids
    assert all(row["source"] == ("shared" if worker else "local") for row in rows)
    dtype = "torch.float32" if precision == "fp32" else "torch.float16"
    assert all(
        (row["device"], row["dtype"], row["version"], row["precision"])
        == ("cuda", dtype, version, precision)
        for row in rows
    )
    error = _compare(
        torch,
        _eager(torch, tokens, version, precision, "cuda:0"),
        torch.tensor([row["values"] for row in rows]),
    )
    print(
        "AUDIT_CUDA",
        json.dumps(
            {
                "path": "worker" if worker else "local",
                "mode": handler,
                "model": model,
                "source": rows[-1]["source"],
                "version": version,
                "precision": precision,
                "action": action,
                "jobs": len(rows),
                "max_abs_error": error,
                "lanes": len({row["lane"] for row in rows}),
                **{
                    key: rows[-1][key]
                    for key in (
                        "captures",
                        "replays",
                        "evictions",
                        "fallbacks",
                        "events",
                        "streaming",
                    )
                },
            }
        ),
    )
    return rows


async def _switch(torch, worker, precision):
    sequence = [
        ("v1", ""),
        ("v2", "offload"),
        ("v1", "evict"),
        ("v2", "offload"),
        ("v1", "evict"),
    ]
    for index, (version, action) in enumerate(sequence):
        for replay in range(2):
            token = index * 8 + replay * 2
            rows = await _run(
                torch,
                worker,
                "audit.graph",
                "audit.full",
                [token, token + 1],
                version,
                precision,
                action if not replay else "",
            )
            row = rows[-1]
            assert row["captures"] == index + 1 and row["replays"] == index + replay
            assert row["fallbacks"] == 0 and not row["parallel"]
            assert row["evictions"] == index // 2
    if worker is None:
        assert row["events"].count("restore") == row["events"].count("offload") == 2
    else:
        metrics = worker.metrics()
        # v1 restores twice, and the evicted v2 survives in the shared store.
        assert metrics["model_offloads"] == 2 and metrics["model_restores"] == 3
        assert metrics["model_evictions"] == 2 and metrics["process_restarts"] == 0
        assert metrics["cuda_graph_replays"] == metrics["cuda_graph_captures"] == 5


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
async def test_local_graph_switch_and_restore(cuda, precision):
    local.shutdown()
    try:
        await _switch(cuda, None, precision)
    finally:
        local.shutdown()


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
async def test_worker_graph_switch_and_restore(cuda, tmp_path, precision):
    async with _worker(tmp_path) as worker:
        await _switch(cuda, worker, precision)


@pytest.mark.gpu
@pytest.mark.integration
async def test_worker_streamed_and_resident_lanes(cuda, tmp_path):
    async with _worker(tmp_path) as worker:
        fallbacks = 0
        for model in ("audit.full", "audit.layers"):
            for step, (version, precision) in enumerate(
                [
                    ("v1", "fp32"),
                    ("v2", "fp16"),
                    ("v1", "fp16"),
                    ("v2", "fp32"),
                    ("v1", "fp32"),
                ]
            ):
                base = 10 * step
                rows = await _run(
                    cuda,
                    worker,
                    "audit.parallel",
                    model,
                    list(range(base, base + 8)),
                    version,
                    precision,
                )
                lanes = [row["lane"] for row in rows]
                assert len(set(lanes)) == 2 and lanes[:4] == lanes[4:]
                assert all(row["parallel"] for row in rows)
                fallbacks += 4
                assert rows[-1]["fallbacks"] == fallbacks
                if model == "audit.layers":
                    for row in rows:
                        stats = row["streaming"]
                        assert (
                            stats["groups"] == 2
                            and 0 < stats["peak_weight_bytes"] <= 2 * 1024**2
                        )
                        assert (
                            0
                            <= stats["overlap_ms"]
                            <= min(stats["transfer_ms"], stats["compute_ms"])
                        )
        rows = await _run(
            cuda, worker, "audit.parallel", "audit.layers", [101, 102], "v2", "fp16"
        )
        assert not rows[0]["parallel"] and rows[0]["streaming"]["groups"] == 2
        metrics = worker.metrics()
        assert metrics["cuda_stream_batches"] == 10 and metrics["pinned_pool_hits"] > 0
        assert metrics["cuda_graph_fallbacks"] == fallbacks + 1
        assert metrics["cuda_graph_captures"] == metrics["cuda_graph_replays"] == 0
        assert metrics["process_restarts"] == 0
        print(
            "AUDIT_CUDA",
            json.dumps(
                {
                    k: metrics[k]
                    for k in (
                        "cuda_stream_batches",
                        "pinned_pool_hits",
                        "pinned_pool_misses",
                        "cuda_graph_fallbacks",
                    )
                }
            ),
        )
