# Continuous integration and physical GPU tests

[Русский](ci.ru.md)

[CI](../.github/workflows/ci.yml) runs on branch pushes, pull request creation and updates, and manual dispatch in GitHub Actions. [Release](../.github/workflows/release.yml) calls it for tags matching `v*`. The CI token has read-only access to repository contents.

| Job | Checks |
|---|---|
| quality | Ruff checks code, imports and formatting on Python 3.11. ty checks types and treats warnings as failures. See the [local commands](../README.md#development). |
| test | Ubuntu installs dependencies from `uv.lock` on Python 3.11, 3.12, 3.13 and 3.14. Tests without the `gpu` marker use a local Redis 8 service. This includes HTTP and gRPC tests. Python 3.11 also checks a 90% line coverage threshold. |
| wheel | Build a wheel from the source distribution. Verify version, tag, license, both CLI entry points and dashboard files in a clean environment. Run the local queue example, dependency report and local diagnostics without a server. The [installed package test](../scripts/release_smoke.py) creates a project, checks rejection without a key, issues a temporary key, runs gRPC and HTTP jobs against Redis 7 and checks rejection after revocation. The `distributions` artifact contains the source archive, wheel and `SHA256SUMS`. |
| image | Build `api`, `cuda12`, `pytorch` and `dev`. Check the CLI and write access to the artifact directory in each image. For `api` and `dev` also check HTTP, gRPC and rejection of unauthenticated submissions. |

CI does not publish packages or images. A CUDA image build on a CPU runner checks packaging. GPU execution has a separate test.

## Full suite with CUDA

Use an idle GPU with NVML, CUDA-enabled PyTorch, a dedicated Redis test database and `redis-server` on PATH for the load tests. Classification needs `.bench-cache/resnet18.pth`. [Prepare weights](load.md#setup) if it is missing. The test verifies SHA-256 before loading the model. Set `GPU_BENCH_WEIGHTS` to use another directory.

Run the commands from the repository root in a fresh PowerShell session. If the driver is unavailable, the CUDA check fails before pytest starts.

```powershell
uv sync --locked --extra pytorch
if ($LASTEXITCODE) { throw "uv sync failed" }
$env:GPU_UTILIZER_TEST_REDIS_URL = "redis://127.0.0.1:6379/15"
$env:GPU_UTILIZER_TEST_LOAD = "1"
$env:GPU_UTILIZER_TEST_CUDA = "1"
$env:GPU_UTILIZER_TEST_MULTI_GPU = "1"
uv run --no-sync python -c "import torch; print(torch.cuda.get_device_name(0), torch.version.cuda); assert torch.ones(1, device='cuda').item() == 1"
if ($LASTEXITCODE) { throw "CUDA check failed" }
uv run --no-sync python -m pytest -q -rs
```

On Linux, set the same variables with `export`. Containers need `docker run --gpus all`. Use `127.0.0.1` for Redis in the same container. On a Compose network, use the test Redis service address.

Use `-rs` to show skip reasons. A single RTX 3070 covered CUDA Graphs, parallel streams, transfers, the model cache and classification with cold and preloaded models. The physical two-GPU test needs another card. Linux skips the [non-Linux MPS startup check](../tests/test_mps.py), which ran on Windows.

## Code coverage

The test and coverage badges report a local run on December 28, 2026 on Windows with CPython 3.11.14, Redis 8.12.2 and an RTX 3070. Of 609 tests, 608 passed and one required a second GPU.

Coverage.py 7.18.1 recorded 9,566 of 10,180 executable Python lines in `gpu_utilizer` (**94.0%**). This includes child processes and excludes the generated `jobs_pb2.py` and `jobs_pb2_grpc.py` files.

For a full CUDA run, set the variables above and replace the final pytest command with this block. For CPU coverage, omit `--extra pytorch`, keep the test Redis connection and add `-m "not gpu"` after `pytest`. Tests of the built-in handlers use NumPy to exercise array operations on CPU. Verifying CuPy on GPU requires a separate run.

```powershell
uv sync --locked --group coverage --extra pytorch
if ($LASTEXITCODE) { throw "uv sync failed" }
$dir = Join-Path $PWD ".bench-cache/coverage-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $dir | Out-Null
$env:COVERAGE_RCFILE = Join-Path $PWD "pyproject.toml"
$env:COVERAGE_FILE = Join-Path $dir ".coverage"
uv run --no-sync python -m coverage run -m pytest -q -rs
if ($LASTEXITCODE) { throw "pytest failed" }
uv run --no-sync python -m coverage combine
if ($LASTEXITCODE) { throw "coverage combine failed" }
uv run --no-sync python -m coverage report --show-missing
if ($LASTEXITCODE) { throw "coverage check failed" }
```

## Dedicated host test

Use two idle physical NVIDIA cards at indices 0 and 1 with at least 2 GiB free on each, NVML, CUDA-enabled PyTorch with device UUID support and a dedicated Redis server. Each run uses a unique namespace and removes only its own records. Device leases are shared across agents on the same Redis server. Keep other applications off both GPUs.

This Linux example assumes unrestricted device visibility and no MIG partitions.

```bash
uv sync --locked --extra pytorch
GPU_UTILIZER_TEST_REDIS_URL=redis://127.0.0.1:6379/14 \
GPU_UTILIZER_TEST_MULTI_GPU=1 \
  .venv/bin/python -m pytest -q -rs tests/test_multi_gpu.py
```

The test first checks physical devices through NVML. pytest reports why it skipped a run if fewer than two devices qualify, `CUDA_VISIBLE_DEVICES` is set or MIG is enabled. Two processes multiply matrices on CUDA. The test verifies results and checks device UUIDs against assignments. Another job must complete on the second card after the first card finishes. Look for `1 passed`. A `skipped` result gives no evidence about two-GPU execution.
