"""A named loader may be replaced while local threads still read its weights."""

import threading

import pytest

from gpu_utilizer import gpu, handlers, local
from gpu_utilizer.local_tuning import Device


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    gpu.shutdown()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPU_UTIL_URL", raising=False)
    monkeypatch.setattr(handlers, "_REGISTRY", handlers._REGISTRY.copy())
    monkeypatch.setattr(handlers, "_OPTIONS", handlers._OPTIONS.copy())
    monkeypatch.setattr(local, "discover_devices", lambda: [Device()])
    yield
    gpu.shutdown()


@pytest.mark.parametrize(
    "version,budget,order",
    [
        ("v1", 8, "overlap"),
        ("v2", 8, "overlap"),
        ("v2", 16, "overlap"),
        ("v1", 8, "serial"),
        ("v2", 8, "serial"),
    ],
)
def test_replace_during_read(race, isolated, monkeypatch, version, budget, order):
    """Two incompatible loaders do not share an allocation or displace a reader."""
    monkeypatch.setenv("MODEL_CACHE_MB", str(budget))
    reading, finish, considered = (threading.Event() for _ in range(3))
    placements = []

    @gpu(name="swap", model="m", loader=lambda: 11, model_memory_mb=8, concurrency=2)
    def old(weights, x):
        race.mark("read", owner="old")
        reading.set()
        assert finish.wait(5)
        return weights * x

    a = old.delay(2, version="v1")
    try:
        assert reading.wait(5)
        assert local._runtime
        cache = local._runtime.models[None]
        original = cache.entries["m", "v1", ""]
        assert original.readers == 1
        if order == "serial":
            finish.set()
            assert a.get(5) == 22
        else:
            check = cache.can_share

            def observe(request):
                allowed = check(request)
                placements.append(allowed)
                race.mark("admit" if allowed else "defer", owner="new")
                considered.set()
                return allowed

            monkeypatch.setattr(cache, "can_share", observe)

        @gpu(
            name="swap",
            model="m",
            loader=lambda: 17,
            model_memory_mb=8,
            concurrency=2,
            replace=True,
        )
        def new(weights, x):
            race.mark("read", owner="new")
            return weights * x

        race.mark("replace")
        b = new.delay(3, version=version)
        if order == "overlap":
            assert considered.wait(5)
            assert placements[0] == (budget == 16)
            if budget == 16:
                assert b.get(5) == 51
            else:
                assert b.info()["status"] == "queued"
            assert cache.entries["m", "v1", ""] is original
            assert original.readers == 1
    finally:
        race.mark("release", owner="old")
        finish.set()
    assert a.get(5) == 22 and b.get(5) == 51
    assert new.delay(4, version=version).get(5) == 68
    assert original.readers == 0 and cache.used <= budget
    assert all(not e.readers for e in cache.entries.values())
