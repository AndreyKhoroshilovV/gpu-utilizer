"""Local Beam agent against private TLS Redis. No Beam account or Pod."""

import asyncio
import os
import secrets
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from ipaddress import IPv4Address
from uuid import uuid4

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from redis.exceptions import ConnectionError as RedisConnectionError

from gpu_utilizer.beam.client import BeamPod
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.local_redis import _port, _stop, private_env
from gpu_utilizer.models.task import GPUTask, JobStatus


def _certificate(directory):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(minutes=10))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(IPv4Address("127.0.0.1"))]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    (directory / "cert.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (directory / "key.pem").write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )


@pytest.fixture
async def tls_queue(tmp_path, monkeypatch):
    server = shutil.which("redis-server")
    if not server:
        pytest.skip("Requires redis-server with TLS support")
    _certificate(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "cert.pem"))
    port, password = _port(), secrets.token_hex(32)
    config = (
        f"bind 127.0.0.1\nport 0\ntls-port {port}\nrequirepass {password}\n"
        "tls-cert-file cert.pem\ntls-key-file key.pem\ntls-ca-cert-file cert.pem\n"
        'tls-auth-clients no\nsave ""\nappendonly no\n'
    )
    queue = QueueManager(
        f"rediss://:{password}@127.0.0.1:{port}/0",
        namespace=f"beam-test:{uuid4().hex}",
    )
    child = subprocess.Popen(
        [server, "-"],
        cwd=tmp_path,
        env=private_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        assert child.stdin is not None
        with child.stdin:
            child.stdin.write(config.encode("ascii"))
        async with asyncio.timeout(10):
            while True:
                assert child.poll() is None, "Redis failed to start with TLS"
                try:
                    await queue.connect()
                    break
                except RedisConnectionError:
                    await asyncio.sleep(0.1)
        yield queue
    finally:
        await queue.disconnect()
        await asyncio.to_thread(_stop, child, None, "")


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
async def test_local_beam_agent_filters_queues_and_releases_gpu(tls_queue, tmp_path):
    q = tls_queue
    plan = BeamPod(
        gpu="L4", queues=("selected",), namespace=q.queue_prefix, cpu=1, duration=60
    ).plan()
    env = private_env()
    env.pop("BEAM_TOKEN", None)
    env.update(plan["env"], REDIS_URL=q.redis_url, ARTIFACT_ROOT=str(tmp_path / "data"))
    other, selected = [
        await q.submit_task(
            GPUTask(model="test", handler="echo", queue=name, memory_estimate=0),
            {"queue": name},
        )
        for name in ("other", "selected")
    ]
    clock = asyncio.get_running_loop().time
    started = clock()
    agent = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "gpu_utilizer.cli", *plan["entrypoint"][1:], env=env
    )
    try:
        async with asyncio.timeout(55):
            while (result := await q.get_result(selected)) is None:
                assert agent.returncode is None, "Agent exited before serving echo"
                await asyncio.sleep(0.1)
        assert result.status == JobStatus.COMPLETED
        assert result.result_data["job_id"] == selected
        assert result.result_data["echo"] == {"queue": "selected"}
        (lease,) = await q.db.keys("gpu_utilizer:v2:agents:gpu:GPU-*")
        local = q.queue_prefix + ":agents:gpu:" + lease.decode().rsplit(":", 1)[1]
        owner = await q.db.get(lease)
        assert owner and owner == await q.db.get(local)
        # The real CLI timer should drain and remove both leases before TTL.
        expires = 0.0
        async with asyncio.timeout(85):
            while (ttl := await q.db.pttl(lease)) != -2:
                assert ttl > 0
                expires = clock() + ttl / 1000
                await asyncio.sleep(0.25)
            assert started + 60 <= clock() < expires
            assert await agent.wait() == 0
        assert not await q.db.exists(lease, local)
        assert await q.get_result(other) is None
        assert [jid for jid, _ in await q.peek_tasks()] == [other]
    finally:
        if agent.returncode is None:
            agent.kill()
            await agent.wait()
