"""Federated lease and visibility checks using fake NVML, Redis and CPU handlers."""

import asyncio
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pytest

from gpu_utilizer.core.agent_registry import AgentRegistry
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask
from gpu_utilizer.utils.devices import validate_mig_uuid
from gpu_utilizer.workers import gpu_worker
from gpu_utilizer.workers.worker_pool import WorkerPool

PARENT = "GPU-12345678-1000-4321-1234-000000000001"
OTHER = "GPU-12345678-1000-4321-1234-000000000002"
A = "MIG-f2345678-1000-4321-1234-000000000001"
B = "MIG-f2345678-1000-4321-1234-000000000002"
C = "MIG-f2345678-1000-4321-1234-000000000003"


class Missing(Exception):
    """Exception raised by simulated NVML failures."""


class FakeNVML:
    """Represent physical and partitioned devices without requiring CUDA."""

    # These methods implement the public NVML API verbatim.
    NVMLError = Missing
    NVML_ERROR_LIBRARY_NOT_FOUND = 12
    NVML_ERROR_DRIVER_NOT_LOADED = 9
    NVML_ERROR_NOT_SUPPORTED = 3
    NVML_ERROR_FUNCTION_NOT_FOUND = 13
    NVML_TEMPERATURE_GPU = 0

    def __init__(self):
        # A and B have identical memory and independent GPU instances.
        # C is another compute instance sharing A's VRAM.
        self.instances = {A: 2, B: 3, C: 2}
        self.open = 0
        self.mode = 0
        self.free = 4096
        self.physical_lookups = []
        self.memory_lookups = []

    @staticmethod
    def nvmlExceptionClass(_code):
        """Map simulated NVML error codes to the test exception."""
        return Missing

    def nvmlInit(self):
        """Initialize the test device registry."""
        self.open += 1

    def nvmlShutdown(self):
        """Release the simulated NVML session."""
        self.open -= 1

    def nvmlDeviceGetHandleByUUID(self, value):
        """Find the simulated device or partition matching a UUID."""
        if value not in self.instances:
            raise Missing(value)
        return value

    def nvmlDeviceGetHandleByIndex(self, index):
        """Resolve a parent device by its physical index."""
        self.physical_lookups.append(index)
        return [PARENT, OTHER][index]

    def nvmlDeviceGetCount(self):
        """Report the number of simulated physical cards."""
        return 2

    def nvmlDeviceGetMigMode(self, _handle):
        """Return the configured MIG mode of a parent card."""
        return self.mode, self.mode

    def nvmlDeviceGetUUID(self, handle):
        """Read the stable UUID of a simulated handle."""
        return handle.encode()

    def nvmlDeviceIsMigDeviceHandle(self, handle):
        """Distinguish a compute partition from a whole GPU."""
        return handle in self.instances

    def nvmlDeviceGetGpuInstanceId(self, handle):
        """Identify the memory-sharing instance of a compute partition."""
        return self.instances[handle]

    def nvmlDeviceGetDeviceHandleFromMigDeviceHandle(self, handle):
        """Resolve the physical parent of a MIG partition."""
        assert handle in self.instances
        return PARENT

    def nvmlDeviceGetMemoryInfo(self, handle):
        """Return memory figures for this specific handle."""
        self.memory_lookups.append(handle)
        if self.free is None:
            raise Missing("No memory access")
        assert handle in self.instances
        return SimpleNamespace(total=5120 << 20, used=1024 << 20, free=self.free << 20)

    def nvmlDeviceGetUtilizationRates(self, handle):
        """Supply utilization or emulate an unsupported sensor."""
        assert handle in self.instances
        raise Missing("This MIG driver cannot report slice utilization")

    def nvmlDeviceGetCudaComputeCapability(self, handle):
        """Report the simulated CUDA compute capability."""
        assert handle == PARENT
        return 8, 0

    def nvmlDeviceGetTemperature(self, handle, _sensor):
        """Return a controlled temperature for the test GPU."""
        assert handle == PARENT
        return 55


@pytest.fixture(name="nvml")
def nvml_fixture(monkeypatch):
    """Install an isolated NVML implementation for device tests."""
    fake = FakeNVML()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(gpu_worker, "pynvml", fake)
    monkeypatch.setattr(gpu_worker, "PYNVML_AVAILABLE", True)
    monkeypatch.setattr("gpu_utilizer.workers.context_manager.CUDA_AVAILABLE", False)
    yield fake
    assert fake.open == 0


@pytest.fixture(name="queues")
def queues_fixture():
    """Provide independent queue namespaces on one simulated Redis server."""
    redis = fakeredis.FakeServer()
    queues = [QueueManager(namespace=ns) for ns in ("gpu_utilizer:v2", "stage")]
    for q in queues:
        q.bind_redis(fakeredis.FakeAsyncRedis(server=redis))
    return queues


def agent(q, uid, device=None):
    """Build an agent registry for a full GPU or a named partition."""
    return AgentRegistry(q, uid, [0], mig_uuid=device)


@pytest.mark.parametrize(
    "value", ["", PARENT, "MIG-123", "MIG-" + PARENT + "/1/0", A + "," + B, A + "\n"]
)
def test_mig_selector_rejects_ambiguous_values(value):
    """Reject partial or ambiguous MIG identifiers."""
    with pytest.raises(ValueError):
        validate_mig_uuid(value)
    with pytest.raises(ValueError):
        WorkerPool([0, 1], mig_uuid=A)


async def test_mig_visibility_vram_and_unavailable_sensor(nvml, monkeypatch):
    """Check partition visibility, memory accounting and sensor failures."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setenv("MODEL_WARMUP", "{}")
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    pool = WorkerPool(
        [0], max_workers=2, mig_uuid=A.upper(), handler_modules=["handlers_for_tests"]
    )
    await pool.start()
    try:
        sample = pool.gpu_info()[0]
        assert sample.device_uuid == A and sample.parent_uuid == PARENT
        assert sample.memory_total == 5120 and sample.memory_free == 4096
        assert sample.cuda_cores is None and sample.cuda_cores_source is None
        assert sample.compute_capability == "8.0" and sample.temperature == 55
        assert sample.telemetry_available and not sample.utilization_available
        assert not nvml.physical_lookups and set(nvml.memory_lookups) == {A}
        info = await pool.execute_task(
            GPUTask(model="test", handler="test.visible_devices")
        )
        assert info.result_data == A
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == before
        await pool.auto_scale(100)
        assert len(pool.workers) == 1
        worker = next(iter(pool.workers.values()))
        nvml.free = None
        worker.gpu_info = worker._get_gpu_info()
        assert not worker.gpu_info
        assert not pool.reserve(worker.worker_id, GPUTask(model="echo"))
    finally:
        await pool.stop()


async def test_unavailable_nvml_never_falls_back_to_parent_or_mock(
    nvml, queues, monkeypatch
):
    """Prevent substituted parent readings when partition telemetry is lost."""
    nvml.free = None
    pool = WorkerPool([0], mig_uuid=A)
    with pytest.raises(RuntimeError, match="VRAM"):
        await pool.start()
    assert not pool.workers
    monkeypatch.setattr(gpu_worker, "PYNVML_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="VRAM"):
        await pool.start()
    nvml.instances.clear()
    with pytest.raises(RuntimeError, match="Cannot verify"):
        await agent(queues[0], "missing", A).acquire()
    assert not nvml.physical_lookups
    assert await queues[0].db.dbsize() == 0


@pytest.mark.usefixtures("nvml")
async def test_simultaneous_instances_and_same_gi_exclusion(queues):
    """Allow independent instances and exclude shared memory siblings."""
    q, staging = queues
    a, b = agent(q, "first", A), agent(staging, "second", B)
    await asyncio.gather(a.acquire(), b.acquire())
    for reg in (agent(staging, "dup", A), agent(q, "sibling", C), agent(q, "whole")):
        with pytest.raises(RuntimeError, match="leased"):
            await reg.acquire()
    assert await a.publish({"agent_id": "first"})
    assert await b.publish({"agent_id": "second"})
    assert await a.snapshots() == [{"agent_id": "first"}]
    assert await b.snapshots() == [{"agent_id": "second"}]
    await a.release()
    whole = agent(q, "whole")
    with pytest.raises(RuntimeError, match="leased"):
        await whole.acquire()
    assert await b.publish({})
    await b.release()
    await whole.acquire()
    with pytest.raises(RuntimeError, match="leased"):
        await a.acquire()
    await whole.release()
    assert not await whole.publish({})
    assert await q.db.dbsize() == 0


async def test_whole_gpu_conflict_across_namespaces_is_all_or_nothing(queues, nvml):
    """Roll back a conflicting multi-device reservation across namespaces."""
    q, staging = queues
    whole = agent(staging, "whole")
    await whole.acquire()
    other = AgentRegistry(q, "other", [1, 0])
    with pytest.raises(RuntimeError, match="leased"):
        await other.acquire()
    partial = AgentRegistry(q, "other", [1])
    await partial.acquire()
    with pytest.raises(RuntimeError, match="leased"):
        await agent(q, "slice", A).acquire()
    assert await whole.publish({})
    await partial.release()
    await whole.release()
    nvml.mode = 1
    with pytest.raises(RuntimeError, match="MIG_UUID"):
        await whole.acquire()
    assert await q.db.dbsize() == 0


@pytest.mark.usefixtures("nvml")
async def test_ownership_loss_never_mutates_new_lease(queues):
    """Never overwrite or delete the replacement owner's lease."""
    q, _ = queues
    holder = agent(q, "holder", A)
    await holder.acquire()
    assert await holder.publish({})
    parent = f"{holder.prefix}:gpu:{PARENT}"
    await q.db.set(parent, "replacement", ex=10)
    assert not await holder.publish({})
    await holder.release()
    assert await q.db.get(parent) == b"replacement"


async def test_mig_membership_expires_and_cannot_reclaim(queues, nvml, monkeypatch):
    """Refuse to resurrect an expired MIG membership."""
    q, _ = queues
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    prior = agent(q, "agent", A)
    await prior.acquire()
    assert await prior.publish({"old": True})
    parent = f"{prior.prefix}:gpu:{PARENT}"
    keys = [*prior.locks, prior.key, parent, parent + ":members"]
    for key in keys:
        assert await q.db.ttl(key) == prior.ttl
    # fakeredis checks expireat < time, so EXPIRE 0 can leave leases visible
    # for the rest of the same Windows clock tick. Exercise the actual TTL.
    now += prior.ttl + 1
    assert not await q.db.exists(*keys)
    assert not await prior.publish({"old": True})
    new = agent(q, "agent", A)
    await new.acquire()
    assert await new.publish({"new": True})
    assert not await prior.publish({"old": True})
    await prior.release()
    assert await new.snapshots() == [{"new": True}]
    assert await new.publish({"new": True})
    nvml.instances[A] = 99
    assert not await new.publish({})
    await new.release()
    assert await q.db.dbsize() == 0
