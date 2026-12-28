# Inference adapters

[Русский](adapters.ru.md) · [Quick start](../README.md)

Use an [adapter](../gpu_utilizer/adapters.py) when one job represents one tensor, text or prompt.
Each factory returns a handler with the same `.delay()`, `.adelay()`, `.map()` and `.using(client)`
methods as `@gpu`. Registration does not import ML libraries or load weights. The first job
loads the model on the executing device. Later jobs on that device can reuse it.

## Try a model without downloading weights

Install the `pytorch` profile below, then run this script. The loader creates a module on demand.
Each job supplies one row. The adapter adds the batch axis and returns the rows in submission order.

```python
from gpu_utilizer import gpu
from gpu_utilizer.adapters import pytorch


def make_relu():
    from torch import nn

    return nn.ReLU()


relu = pytorch("demo.relu", make_relu)

if __name__ == "__main__":
    try:
        assert relu.map([[-1, 2], [-3, 4]]).get() == [[0, 2], [0, 4]]
        assert relu.delay([5, -6]).get() == [5, 0]
    finally:
        gpu.shutdown()
```

Use a unique handler name per model. For remote execution, register the same handler in a module
loaded by the worker. Put the ML packages and trusted weights on the worker. The client submits
inputs and the handler name. It never uploads the loader or its Python environment.

## Check and install dependencies

Run [`gpu-util deps`](../gpu_utilizer/dependencies.py) in the environment that will execute the model.

```shell
gpu-util deps
gpu-util deps transformers --json
gpu-util deps transformers --install
```

- Without a profile, the command lists installed distribution versions across all adapters.
  Checking one profile exits with code 1 if any required package is missing. In JSON, `null` means missing.
- `--install` requires one profile. It shows the missing package names and target interpreter,
  then asks for confirmation. For automation, pass `--install --yes`. Installation uses the current
  interpreter's pip or `uv pip install --python` targeting that interpreter. Submitting jobs never installs packages.
- For CUDA, choose a compatible wheel in the [PyTorch installer](https://pytorch.org/get-started/locally/)
  and install it first. The default wheel may be CPU-only. Package metadata alone cannot verify driver
  compatibility. Run `gpu-util doctor --local --require-cuda` for the PyTorch or CuPy CUDA check.
- Use `onnx` for CPU or `onnx-gpu` for CUDA. Install one ONNX Runtime distribution per environment.
  The GPU distribution can also execute on CPU. The adapter checks the CUDA provider when loading
  a session on a CUDA device. To force local CPU execution set `CUDA_VISIBLE_DEVICES=-1` before starting Python.

## Input and output contracts

| Factory | One job | One result | Default `batch_size` |
| --- | --- | --- | --- |
| `pytorch` | Numeric sample or a local PyTorch tensor | One row of the output tensor as a Python value | `"auto"` |
| `transformers` | String for a text pipeline | JSON-compatible pipeline result | `"auto"` |
| `diffusers` | Text prompt | PNG bytes, retrieved by `.get()` | `1` |
| `onnx` | Numeric sample or a dictionary keyed by input name | Single output value or a dictionary keyed by output name | `1` |

```python
from gpu_utilizer.adapters import diffusers, onnx, transformers

sentiment = transformers("reviews.score", "models/reviews", batch_size=8)
draw = diffusers("art.draw", "models/text-to-image", num_inference_steps=20)
score = onnx("tabular.score", "models/score.onnx", batch_size=4)
```

These examples expect local model files on the executing machine. Try `sentiment.map(["Good", "Great"]).get()`,
`draw.delay("A pine forest at dusk").get()` or `score.delay([1.0, 2.0]).get()` with matching models.
Transformers defaults to `task="text-classification"`. Diffusers expects a text-to-image pipeline
with safetensors weights. Both use local files or the local Hugging Face cache by default.
Passing a Hub model ID and `allow_download=True` at registration enables downloads on the worker.
Both adapters disable remote model code. They use `concurrency=None` to run a single call at a time
on each local device while allowing a server worker to process several inputs in one call.

For PyTorch, keep sample shapes equal and match `dtype` to the model's input type (default `"float32"`).
The module runs in evaluation and inference modes and must return one tensor with a leading batch dimension.
ONNX requires a leading batch dimension on every input and output. Use `batch_size=1` for a fixed leading
dimension of one. Larger limits require the model to accept the actual batch size, including smaller batches.
Use `model_memory_mb` to declare weight size in MiB for worker cache accounting. Choose a custom `@gpu`
handler for different preprocessing, outputs or model-specific dependencies.
