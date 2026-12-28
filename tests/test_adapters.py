"""Check lazy adapter registration and worker calls without optional ML wheels."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpu_utilizer import GPUTask, TaskContext, adapters, handlers
from gpu_utilizer.workers import runtime


@pytest.fixture(autouse=True)
def isolate_handlers(monkeypatch):
    monkeypatch.setattr(handlers, "_REGISTRY", {})
    monkeypatch.setattr(handlers, "_OPTIONS", {})
    monkeypatch.setattr(adapters.gpu, "device", lambda: "cpu")


@pytest.fixture
def frameworks(monkeypatch):
    libraries = {
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    }
    monkeypatch.setattr(adapters, "import_module", libraries.__getitem__)
    return libraries


def worker(fn):
    name = fn.gpu_task_name
    handler = handlers.get_handler(name)
    assert handler.gpu_batched
    ctx = TaskContext(GPUTask(handler=name, model=name), "job", "worker")
    return lambda batch: handler(ctx, batch)


def test_registration_never_imports_frameworks_or_loads_models(monkeypatch):
    missing = Mock(side_effect=ModuleNotFoundError(name="torch"))
    monkeypatch.setattr(adapters, "import_module", missing)
    loader = Mock()
    classify = adapters.pytorch("image", loader)
    adapters.transformers("sentiment", "sentiment")
    adapters.diffusers("draw", "draw")
    adapters.onnx("predict", Path("missing.onnx"))
    missing.assert_not_called()
    with pytest.raises(RuntimeError, match="gpu-util deps pytorch"):
        worker(classify)([[1]])
    loader.assert_not_called()


def test_pytorch_batches_values_and_reuses_weights(frameworks, monkeypatch):
    monkeypatch.setattr(adapters.gpu, "device", lambda: None)
    torch = frameworks["torch"]
    torch.inference_mode = Mock(side_effect=nullcontext)
    torch.Tensor = Mock
    torch.float32 = object()
    torch.as_tensor = Mock()
    torch.stack = Mock()
    loader = Mock()
    module = loader.return_value.to.return_value.eval.return_value
    result = module.return_value
    result.ndim = 2
    result.cpu.return_value.tolist.return_value = [[2.0], [4.0]]
    run = worker(adapters.pytorch("double", loader, model_memory_mb=40))
    assert run([[1], [2]]) == [[2], [4]]
    torch.as_tensor.assert_called_once_with(
        [[1], [2]], dtype=torch.float32, device="cuda:0"
    )
    module.assert_called_once_with(torch.as_tensor.return_value)
    tensors = [Mock(), Mock()]
    assert run(tensors) == [[2], [4]]
    torch.stack.assert_called_once_with(tensors)
    torch.stack.return_value.to.assert_called_once_with(
        device="cuda:0", dtype=torch.float32
    )
    loader.assert_called_once_with()
    loader.return_value.to.assert_called_once_with("cuda:0")
    loader.return_value.to.return_value.eval.assert_called_once_with()
    assert torch.inference_mode.call_count == 2
    opts = handlers.handler_options()["double"]
    assert opts["batch_auto"] and opts["model_memory_mb"] == 40
    with pytest.raises(ValueError, match="Expected 1"):
        run([[1]])
    result.ndim = 0
    with pytest.raises(ValueError, match="batch axis"):
        run([[1]])


def test_transformers_batches_texts_and_respects_cpu_choice(frameworks):
    pipeline = Mock(return_value=[{"label": "a"}, {"label": "b"}])
    factory = Mock(return_value=pipeline)
    frameworks["transformers"] = SimpleNamespace(pipeline=factory)
    run = worker(adapters.transformers("topic", Path("weights"), batch_size=4))
    with pytest.raises(TypeError, match="string"):
        run([12])
    assert run(["first", "second"]) == [{"label": "a"}, {"label": "b"}]
    factory.assert_called_once_with(
        task="text-classification",
        model="weights",
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
    )
    pipeline.assert_called_once_with(["first", "second"], batch_size=2)
    opts = handlers.handler_options()["topic"]
    assert not opts["concurrency_auto"] and "max_concurrency" not in opts
    assert (
        handlers.get_handler("topic")._submission.build_task({}).concurrency_limit
        is None
    )


def test_diffusers_serializes_one_png_per_prompt(frameworks, monkeypatch):
    monkeypatch.setattr(adapters.gpu, "device", lambda: "cuda:2")
    pipeline_type = Mock()
    frameworks["diffusers"] = SimpleNamespace(DiffusionPipeline=pipeline_type)
    pipeline = pipeline_type.from_pretrained.return_value.to.return_value

    def image(data):
        return SimpleNamespace(
            save=lambda output, format: output.write(format.encode() + data)
        )

    pipeline.return_value.images = [image(b"A"), image(b"B")]
    with pytest.raises(ValueError, match="positive"):
        adapters.diffusers("draw", "image", num_inference_steps=0)
    draw = adapters.diffusers(
        "draw", "image", allow_download=True, batch_size=2, num_inference_steps=3
    )
    run = worker(draw)
    with pytest.raises(TypeError, match="prompt"):
        run([{}])
    assert run(["one", "two"]) == [b"PNGA", b"PNGB"]
    pipeline_type.from_pretrained.assert_called_once_with(
        "image", local_files_only=False, trust_remote_code=False, use_safetensors=True
    )
    pipeline_type.from_pretrained.return_value.to.assert_called_once_with("cuda:2")
    pipeline.assert_called_once_with(["one", "two"], num_inference_steps=3)
    opts = handlers.handler_options()["draw"]
    assert not opts["concurrency_auto"] and "max_concurrency" not in opts
    assert (
        handlers.get_handler("draw")._submission.build_task({}).concurrency_limit
        is None
    )


def test_single_image_goes_through_worker_artifact_storage(
    frameworks, tmp_path, monkeypatch
):
    pipeline_type = Mock()
    frameworks["diffusers"] = SimpleNamespace(DiffusionPipeline=pipeline_type)
    pipeline = pipeline_type.from_pretrained.return_value.to.return_value
    image = Mock()
    image.save.side_effect = lambda output, format: output.write(format.encode())
    pipeline.return_value.images = [image]
    draw = adapters.diffusers("thumbnail", "weights")
    task = GPUTask(model="thumbnail", handler=draw.gpu_task_name)
    monkeypatch.setattr(runtime, "_torch_cuda", lambda: None)
    worker = runtime.Runtime(
        "test", [0], None, {"artifact_root": str(tmp_path), "model_warmup": {}}
    )
    with worker.cpu:
        reply, meta = worker.execute(
            ("run", draw.gpu_task_name, [("first", task.model_dump(), "sunset")])
        )
    pipeline_type.from_pretrained.assert_called_once_with(
        "weights", local_files_only=True, trust_remote_code=False, use_safetensors=True
    )
    pipeline.assert_called_once_with(["sunset"], num_inference_steps=25)
    assert reply[0] == "batch" and meta["model_loads"] == 1
    [(kind, url)] = reply[1]
    assert kind == "artifact" and worker.artifacts.get(url) == b"PNG"


class _Array(list):
    ndim = 2

    def tolist(self):
        return list(self)


@pytest.fixture
def ort(frameworks):
    api = Mock()
    api.get_available_providers.return_value = ["CPUExecutionProvider"]
    session = api.InferenceSession.return_value
    session.get_inputs.return_value = [SimpleNamespace(name="x", type="tensor(float)")]
    session.run.return_value = [_Array([[1.0], [2.0]])]
    frameworks["onnxruntime"] = api
    frameworks["numpy"] = SimpleNamespace(asarray=lambda values, dtype: (values, dtype))
    return api


def test_onnx_uses_declared_dtype_and_validates_batch(ort):
    run = worker(adapters.onnx("scores", "scores.onnx", batch_size=2))
    assert run([[1], [2]]) == [[1.0], [2.0]]
    ort.InferenceSession.assert_called_once_with(
        "scores.onnx", providers=["CPUExecutionProvider"]
    )
    session = ort.InferenceSession.return_value
    session.run.assert_called_once_with(None, {"x": ([[1], [2]], "float32")})
    with pytest.raises(ValueError, match="batch axis"):
        run([[1]])
    session.get_inputs.return_value[0].type = "sequence"
    with pytest.raises(ValueError, match="Unsupported"):
        run([[1]])


def test_onnx_maps_multiple_inputs_and_outputs_by_name(ort, monkeypatch):
    monkeypatch.setattr(adapters.gpu, "device", lambda: "cuda:1")
    ort.get_available_providers.return_value = ["CUDAExecutionProvider"]
    session = ort.InferenceSession.return_value
    session.get_providers.return_value = ["CUDAExecutionProvider"]
    session.get_inputs.return_value.append(
        SimpleNamespace(name="mask", type="tensor(int64)")
    )
    session.get_outputs.return_value = [
        SimpleNamespace(name="score"),
        SimpleNamespace(name="label"),
    ]
    session.run.return_value.append(_Array([5, 6]))
    run = worker(adapters.onnx("many", "many.onnx", batch_size="auto"))
    with pytest.raises(ValueError, match="names"):
        run([{"x": [42]}])
    assert run([{"mask": 1, "x": [4]}, {"x": [5], "mask": 0}]) == [
        {"score": [1.0], "label": 5},
        {"score": [2.0], "label": 6},
    ]
    session.run.assert_called_once_with(
        None, {"x": ([[4], [5]], "float32"), "mask": ([1, 0], "int64")}
    )
    ort.InferenceSession.assert_called_once_with(
        "many.onnx", providers=[("CUDAExecutionProvider", {"device_id": 1})]
    )


def test_onnx_detects_absent_and_failed_cuda_provider(ort, monkeypatch):
    monkeypatch.setattr(adapters.gpu, "device", lambda: "cuda:0")
    run = worker(adapters.onnx("gpu", "gpu.onnx"))
    with pytest.raises(RuntimeError, match="onnx-gpu"):
        run([[1]])
    ort.InferenceSession.assert_not_called()
    monkeypatch.setattr(adapters.gpu, "device", lambda: None)
    ort.get_available_providers.return_value = ["CUDAExecutionProvider"]
    ort.InferenceSession.return_value.get_providers.return_value = [
        "CPUExecutionProvider"
    ]
    with pytest.raises(RuntimeError, match="failed to initialize"):
        run([[1]])
