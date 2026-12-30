"""Audit workload parity, timing and output checks without ML dependencies."""

import os

import httpx
import pytest

from scripts import queue_comparison as compare
from scripts import queue_http, queue_serve


@pytest.mark.parametrize(
    "args",
    [
        ["--images", "257"],
        ["--images", "3", "--batch-size", "4"],
        ["--batch-size", "1"],
        ["--batch-size", "17"],
        ["--warmup", "0"],
        ["--repeats", "0"],
        ["--timeout", "0"],
        ["--gpu", "-1"],
        ["--endpoints-only"],
        ["--triton-url", "http://user:token@127.0.0.1:8000"],
        ["--ray-url", "http://example.test/serve?secret=token"],
        ["--triton-url", "file:///tmp/server"],
    ],
)
def test_invalid_workloads_are_rejected_before_startup(args):
    with pytest.raises(SystemExit) as exc:
        compare.parse(args)
    assert exc.value.code == 2


async def test_bad_checkpoint_is_rejected_before_loading_optional_packages(tmp_path):
    path = tmp_path / "resnet18.pth"
    path.write_bytes(b"unexpected checkpoint")
    args = compare.parse(["--weights", str(tmp_path)])
    with pytest.raises(ValueError, match="checkpoint"):
        await compare.benchmark(args)


def _row(idx, width, pid):
    return {"id": idx, "label": 17 + idx, "score": 0.9, "width": width, "pid": pid}


async def test_workload_order_and_tail_are_preserved_for_all_modes():
    args = compare.parse(["--images", "5", "--batch-size", "3", "--repeats", "3"])
    calls = []

    async def record(groups, dynamic):
        calls.append((groups, dynamic))
        return [[_row(i, len(group), 1000) for i in group] for group in groups]

    for engine in ("pytorch", "celery", "gpu_utilizer"):
        calls.clear()
        runs = await compare._measure(engine, record, args)
        modes = 3 if engine == "gpu_utilizer" else 2
        assert len(runs) == 4 * modes
        assert sum(p.warmup for p in runs) == modes
        for (groups, dynamic), p in zip(calls, runs, strict=True):
            assert dynamic == (p.mode == "dynamic")
            assert groups == (
                [[0, 1, 2], [3, 4]] if p.mode == "manual" else [[0], [1], [2], [3], [4]]
            )


def _passes():
    reference = compare.Pass(
        "pytorch",
        "single",
        False,
        2,
        [[_row(0, 1, os.getpid())], [_row(1, 1, os.getpid())]],
    )
    queued = compare.Pass(
        "celery",
        "manual",
        False,
        1,
        [[_row(0, 2, os.getpid() + 1), _row(1, 2, os.getpid() + 1)]],
    )
    return reference, queued


def test_median_and_widths_ignore_warmup():
    args = compare.parse(["--images", "2", "--batch-size", "2"])
    reference, queued = _passes()
    passes = [
        compare.Pass(run.engine, run.mode, warmup, sec, run.results)
        for run in (reference, queued)
        for warmup, sec in [(True, 80), (False, 0.5), (False, 0.2), (False, 0.1)]
    ]
    direct, celery = compare.summarize(passes, args)
    assert direct["tasks_per_pass"] == 2 and celery["tasks_per_pass"] == 1
    assert direct["images_by_forward_width"] == {1: 6}
    assert celery["images_by_forward_width"] == {2: 6}
    assert celery["images_per_s"] == [4, 10, 20]
    assert celery["median_images_per_s"] == 10


@pytest.mark.parametrize(
    "bad",
    [{"id": 0}, {"label": 123}, {"score": float("nan")}, {"score": 0.6}, {"width": 1}],
)
def test_validation_includes_last_image_and_warmup(bad):
    args = compare.parse(["--images", "2", "--batch-size", "2", "--repeats", "1"])
    reference, queued = _passes()
    warmup = _passes()[1]
    warmup.warmup = True
    warmup.results[0][-1].update(bad)
    with pytest.raises(ValueError, match="celery/manual"):
        compare.summarize([reference, warmup, queued], args)


def test_incomplete_or_eager_queue_results_are_rejected():
    args = compare.parse(["--images", "2", "--batch-size", "2", "--repeats", "1"])
    reference, queued = _passes()
    for row in queued.results[0]:
        row["pid"] = os.getpid()
    with pytest.raises(RuntimeError, match="expected process"):
        compare.summarize([reference, queued], args)
    queued.results[0].pop()
    with pytest.raises(ValueError, match="zip"):
        compare.summarize([reference, queued], args)


def test_http_report_counts_request_sizes_without_claiming_server_batching():
    args = compare.parse(
        [
            "--endpoints-only",
            "--ray-url",
            "http://127.0.0.1:8000/",
            "--images",
            "2",
            "--batch-size",
            "2",
            "--repeats",
            "1",
        ]
    )
    assert args.ray_url == "http://127.0.0.1:8000"
    reference, sample = _passes()
    sample.engine = "ray_serve"
    for row in sample.results[0]:
        del row["pid"]
    _, stats = compare.summarize([reference, sample], args)
    assert stats["images_by_request_width"] == {2: 2}
    assert "images_by_forward_width" not in stats


def _wire_response(payload: bytes, **changes) -> httpx.Response:
    descriptor = queue_http.tensor("OUTPUT", [2, 1000], "FP16", 4000)
    descriptor.update(changes)
    data, headers = queue_http.encode(
        {"model_name": "resnet18", "id": "27", "outputs": [descriptor]}, payload
    )
    return httpx.Response(
        200,
        headers=headers,
        content=data,
        request=httpx.Request("POST", "http://127.0.0.1/v2/models/resnet18/infer"),
    )


def test_binary_http_protocol_checks_echoed_id_and_full_output_shape():
    data = bytes(4000)
    reply = _wire_response(data)
    assert queue_http.validated_output(reply, "27", 2) == ("FP16", data)
    with pytest.raises(ValueError, match="response ID"):
        queue_http.validated_output(reply, "28", 2)
    for malformed in [
        _wire_response(data[:-1]),
        _wire_response(data, datatype="INT16"),
        _wire_response(data, shape=[1, 2000]),
        _wire_response(data, name="OTHER"),
    ]:
        with pytest.raises(ValueError, match="output tensor"):
            queue_http.validated_output(malformed, "27", 2)
    reply.headers[queue_http.HEADER] = "65537"
    with pytest.raises(ValueError, match="header length"):
        queue_http.validated_output(reply, "27", 2)


def test_export_preserves_an_existing_triton_repository(tmp_path):
    base = tmp_path / "resnet18"
    base.mkdir()
    existing = base / "config.pbtxt"
    existing.write_text("existing version", encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite"):
        queue_serve.export(tmp_path / "unused.pth", tmp_path, False)
    assert existing.read_text(encoding="utf-8") == "existing version"


def test_triton_config_must_match_weights_device_and_one_replica(tmp_path):
    config = {
        "parameters": {"weights_sha256": {"string_value": "digest"}},
        "instance_group": [{"kind": "KIND_GPU", "count": 1, "gpus": [0]}],
        "backend": "python",
    }

    def metadata(request):
        if request.url.path == "/v2":
            return httpx.Response(200, json={"name": "triton", "version": "2.51.0"})
        return httpx.Response(200, json=config)

    with httpx.Client(
        transport=httpx.MockTransport(metadata), base_url="http://127.0.0.1"
    ) as client:
        serving = queue_http.ServingClient(client, tmp_path, cpu=False)
        assert serving.describe("triton", "digest")["device"] == "KIND_GPU"
        with pytest.raises(ValueError, match="weights"):
            serving.describe("triton", "different")
        for key, value in [("count", 2), ("kind", "KIND_CPU"), ("gpus", [0, 1])]:
            instance = config["instance_group"][0]
            old = instance[key]
            instance[key] = value
            with pytest.raises(ValueError, match="replica count or device"):
                serving.describe("triton", "digest")
            instance[key] = old
