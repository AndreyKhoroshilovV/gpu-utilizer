"""First-run CLI and live loopback dashboard checks."""

import asyncio
import socket

import fakeredis
import httpx
import pytest
import uvicorn
from click.testing import CliRunner
from redis.exceptions import ConnectionError as RedisConnectionError

from gpu_utilizer import starter
from gpu_utilizer.config import Settings


def test_init_creates_project_without_overwriting_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(starter.init)
    assert result.exit_code == 0
    assert "python -m gpu_utilizer.cli serve" in result.output
    assert "python client.py" in result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        ".env.example",
        "client.py",
        "docker-compose.yml",
        "tasks.py",
    ]
    for path in tmp_path.glob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    env = (tmp_path / ".env.example").read_text()
    assert "HANDLER_MODULES='[\"tasks\"]'" in env
    assert "NAMESPACE=gpu_utilizer:starter:" in env
    assert runner.invoke(starter.init, ["nested/new"]).exit_code == 0
    assert (tmp_path / "nested/new/.env.example").read_text() != env
    assert "127.0.0.1:6379:6379" in (tmp_path / "docker-compose.yml").read_text()

    project = tmp_path / "nested" / "existing"
    project.mkdir(parents=True)
    compose = project / "docker-compose.yml"
    compose.write_text("custom configuration")
    result = runner.invoke(starter.init, [str(project)])
    assert result.exit_code != 0
    assert "already exists" in result.output
    assert list(project.iterdir()) == [compose]
    assert compose.read_text() == "custom configuration"


def test_demo_fails_before_submitting_to_an_existing_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        result = CliRunner().invoke(
            starter.demo, ["--port", str(sock.getsockname()[1]), "--no-browser"]
        )
    assert result.exit_code != 0
    assert "Choose another --port" in result.output


def test_unavailable_redis_gives_a_redacted_error(monkeypatch):
    def offline(*_args, **_kwargs):
        raise RedisConnectionError("redis://:secret@localhost")

    monkeypatch.setattr(starter.Redis, "from_url", offline)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    result = CliRunner().invoke(starter.demo, ["--port", str(port), "--no-browser"])
    assert result.exit_code != 0
    assert "REDIS_URL" in result.output
    assert "secret" not in result.output


@pytest.mark.parametrize("browser", [True, False])
async def test_demo_runs_batched_jobs_and_cleans_only_its_keys(
    tmp_path, monkeypatch, browser
):
    """Run the actual worker and HTTP service using an isolated Redis emulator."""
    fake = fakeredis.FakeServer()

    def connect(*_args, **_kwargs):
        return fakeredis.FakeAsyncRedis(server=fake)

    monkeypatch.setattr(starter.Redis, "from_url", connect)
    monkeypatch.setattr("gpu_utilizer.core.queue_manager.redis_async.from_url", connect)
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: ["cpu"]
    )
    monkeypatch.setenv("HANDLER_MODULES", '["must_not_import"]')
    monkeypatch.setenv("NAMESPACE", "production")
    monkeypatch.setenv("API_ONLY", "true")
    monkeypatch.setattr(
        starter, "get_settings", lambda: Settings(_env_file=None, api_key="demo-key")
    )
    opened = []
    monkeypatch.setattr(starter.webbrowser, "open", opened.append)

    async def inspect(_server):
        async with (
            asyncio.timeout(12),
            httpx.AsyncClient(
                base_url=url,
                headers={"Authorization": "Bearer demo-key"},
                trust_env=False,
            ) as client,
        ):
            assert (await client.get("/health")).status_code == 200
            while True:
                page = (await client.get("/jobs")).json()["jobs"]
                complete = [job for job in page if job["status"] == "completed"]
                if complete:
                    break
                await asyncio.sleep(0.05)
            job = complete[0]
            assert job["handler"] == "demo.square"
            result = (await client.get(f"/jobs/{job['job_id']}/result")).json()
            assert result["batch_size"] == 4
            assert result["result_data"] in {i**2 for i in range(1, 13)}

    monkeypatch.setattr(uvicorn.Server, "main_loop", inspect)
    async with connect() as db:
        await db.set("production:demo", b"preserve")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
            await starter._serve_demo(sock, str(tmp_path), browser)
        assert opened == ([url] if browser else [])
        assert await db.keys("*") == [b"production:demo"]
