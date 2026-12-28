# Contributing to GPU Utilizer

Use Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Start from the repository root. The default development environment runs on CPU.

```shell
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check --error-on-warning
uv run --no-sync python -m pytest -m "not gpu"
```

Run `uv run --no-sync pre-commit install` to enable the optional local hook. To work on GPU code, keep the required extra when syncing, for example `uv sync --locked --extra pytorch`. See the [installation notes](README.md#run-pytorch-inference) for CUDA wheels.

## Testing a change

- Reproduce the problem with a focused test. For a scheduling change, include a case where work must wait or a worker disappears.
- Set `GPU_UTILIZER_TEST_REDIS_URL` to a dedicated test database before running integration tests. A local example is `redis://127.0.0.1:6379/15`. Keep it separate from application data and running agents.
- Exercise both gRPC and HTTP for shared API changes. Keep protobuf field numbers stable. The contract is [jobs.proto](gpu_utilizer/api/v1/jobs.proto).
- For GPU measurements, report device, driver, runtime, models, worker count, warmup and input sizes. Record skipped tests and unavailable hardware. The [CI guide](docs/ci.md) covers physical GPU checks.
- For packaging or CLI changes, run `uv build --no-sources`. Install the wheel in a clean environment and run [the smoke test](scripts/release_smoke.py) with that environment’s Python interpreter and `-I`. Set `GPU_UTILIZER_TEST_REDIS_URL` first.

## Preparing a patch

Keep each patch focused. Document user-facing behavior in [README.md](README.md) in English and [README.ru.md](README.ru.md) in Russian. Keep the two versions of any affected guides in sync. Write source comments and docstrings in English. Include the commands and results you used to verify the patch.

Keep credentials, job payloads, private URLs, model weights, local artifacts and generated caches out of patches. Follow the [private reporting instructions](SECURITY.md#reporting-a-security-issue) for security issues.
