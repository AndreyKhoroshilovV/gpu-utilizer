"""Deployment validation, offline provider discovery and CLI error recovery."""

import json
import runpy
import sys
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, Mock

import click
import pytest
from click.testing import CliRunner
from redis.exceptions import RedisError

from gpu_utilizer import diagnostics as diag
from gpu_utilizer import launcher, starter
from gpu_utilizer.api.server import GPUUtilizerServer
from gpu_utilizer.launcher import _PrivateSettings as Settings
from gpu_utilizer.providers import cloud
from gpu_utilizer.providers.base import Observation, StaticProvider
from gpu_utilizer.providers.config import ResourceConfig


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"api_key": "bad token"}, "printable ASCII"),
        ({"oidc_issuer": "https://id.invalid/?x=1"}, "must not contain a query"),
        (
            {"oidc_client_id": "ui", "oidc_redirect_uri": "https://ui.invalid/foo"},
            "must end with",
        ),
        ({"oidc_client_secret": "unused"}, "Set OIDC_CLIENT_ID"),
        ({"oidc_issuer": "https://id.invalid"}, "or OIDC_AUDIENCE"),
        ({"oidc_audience": "api"}, "Set OIDC_ISSUER"),
        ({"queues": ["gpu", " "]}, "QUEUES"),
        ({"webhook_urls": ["https://user@example.invalid/path"]}, "WEBHOOK_URLS"),
        ({"grpc_cert_file": "cert.pem"}, "GRPC_KEY_FILE"),
        ({"gpu_ids": []}, "at least one GPU ID"),
        ({"gpu_ids": [1, 1]}, "distinct"),
        ({"min_workers": 3, "max_workers": 2}, "MIN_WORKERS"),
        ({"gpu_ids": [0, 1], "max_workers": 1, "min_workers": 1}, "MAX_WORKERS"),
    ],
)
def test_invalid_deployment_is_rejected_before_startup(params, message):
    with pytest.raises(ValueError, match=message):
        Settings(**params)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (dict(provider="kubernetes"), "resource_id"),
        (dict(provider="aws", resource_id="i-01"), "region"),
        (dict(provider="gcp", resource_id="vm", project="example"), "zone"),
    ],
)
def test_provider_requires_fully_qualified_target(params, message):
    with pytest.raises(ValueError, match=message):
        ResourceConfig(name="group", server_id="one", **params)


def test_physical_change_defaults_to_unsupported():
    provider = StaticProvider(ResourceConfig(name="group", server_id="one"))
    with pytest.raises(NotImplementedError, match="physical"):
        provider._change(True, "id", Observation("stopped", False, 0))


@pytest.mark.parametrize("context", [None, "dev"])
def test_statefulset_discovery_uses_selected_context_only(monkeypatch, context):
    cfg = ResourceConfig(
        name="group",
        server_id="one",
        provider="kubernetes",
        resource_id="gpu",
        namespace="test",
        context=context,
    )
    assert cfg.identity == ("kubernetes", context, "test", "gpu")
    obj = NS(
        metadata=NS(labels={"gpu-utilizer": "group"}, resource_version="v2"),
        spec=NS(replicas=1),
        status=NS(ready_replicas=1),
    )
    client, config = Mock(), Mock()
    api = client.AppsV1Api.return_value
    api.read_namespaced_stateful_set.return_value = obj
    monkeypatch.setattr(
        cloud,
        "import_module",
        {"kubernetes.client": client, "kubernetes.config": config}.__getitem__,
    )
    provider = cloud.KubernetesProvider(cfg)
    assert provider.discover([]) == Observation("ready", True, 1, "v2")
    if context:
        config.new_client_from_config.assert_called_once_with(
            context="dev", persist_config=False
        )
        config.load_incluster_config.assert_not_called()
        client.AppsV1Api.assert_called_once_with(
            config.new_client_from_config.return_value
        )
    else:
        config.load_incluster_config.assert_called_once_with(
            client_configuration=client.Configuration.return_value
        )
        config.new_client_from_config.assert_not_called()
        client.AppsV1Api.assert_called_once_with(client.ApiClient.return_value)
    api.patch_namespaced_stateful_set_scale.assert_not_called()


def test_gce_refuses_empty_instance_identity(monkeypatch):
    cfg = ResourceConfig(
        name="group",
        server_id="one",
        provider="gcp",
        resource_id="vm",
        project="example",
        zone="west",
    )
    sdk = Mock()
    client = sdk.InstancesClient.return_value
    client.get.return_value = NS(name="vm", id=0)
    monkeypatch.setattr(
        cloud, "import_module", {"google.cloud.compute_v1": sdk}.__getitem__
    )
    with pytest.raises(PermissionError, match="Unexpected"):
        cloud.GCEProvider(cfg).discover([])
    client.get.assert_called_once_with(
        request={"project": "example", "zone": "west", "instance": "vm"},
        retry=None,
        timeout=5,
    )


def test_ec2_checks_identity_storage_and_state_again_before_start(monkeypatch):
    cfg = ResourceConfig(
        name="group",
        server_id="one",
        provider="aws",
        resource_id="i-123",
        region="a",
        allow_start=True,
    )
    boto, config = Mock(), Mock()
    monkeypatch.setattr(
        cloud, "import_module", {"botocore.config": config, "boto3": boto}.__getitem__
    )
    client = boto.client.return_value
    instance = {
        "InstanceId": "other",
        "Tags": [{"Key": "gpu-utilizer", "Value": "group"}],
        "RootDeviceType": "instance-store",
        "InstanceType": "gpu",
        "State": {"Name": "stopped"},
    }
    client.describe_instances.return_value = {
        "Reservations": [{"Instances": [instance]}]
    }
    provider = cloud.EC2Provider(cfg)
    with pytest.raises(PermissionError, match="Unexpected"):
        provider.discover([])
    boto.client.assert_called_once_with(
        "ec2", region_name="a", config=config.Config.return_value
    )
    instance["InstanceId"] = cfg.resource_id
    with pytest.raises(PermissionError, match="EBS"):
        provider.discover([])
    instance["RootDeviceType"] = "ebs"
    before = provider.discover([])
    instance["State"]["Name"] = "pending"
    with pytest.raises(RuntimeError, match="changed"):
        provider.apply("start", "operation", before)
    client.start_instances.assert_not_called()


def test_nvml_mig_probe_releases_driver_even_when_inventory_empty(monkeypatch):
    nvml = Mock()
    nvml.nvmlDeviceGetCount.return_value = 0
    nvml.nvmlDeviceGetName.return_value = b"partition"
    nvml.nvmlDeviceGetMemoryInfo.return_value = NS(free=2**20, total=2**21)
    monkeypatch.setattr(diag, "import_module", lambda name: nvml)
    monkeypatch.setattr(diag, "mig_handles", lambda api, uuid: ("parent", "slice"))
    assert "MIG partition (1/2 MiB free)" in diag._nvml_probe(
        Settings.model_construct(mig_uuid="MIG-device")
    )
    nvml.nvmlDeviceGetName.assert_called_once_with("slice")
    with pytest.raises(RuntimeError, match="No visible"):
        diag._nvml_probe(Settings(api_only=True, gpu_ids=[]))
    assert nvml.nvmlShutdown.call_count == 2


def test_cuda_runtime_availability_is_checked_before_benchmark(monkeypatch):
    torch = NS(
        __version__="2",
        cuda=NS(is_available=lambda: False, device_count=lambda: 1),
        version=NS(cuda="12"),
    )
    cupy = NS(cuda=NS(runtime=NS(getDeviceCount=lambda: 0)))
    monkeypatch.setattr(
        diag, "import_module", {"torch": torch, "cupy": cupy}.__getitem__
    )
    ok, detail = diag._cuda_probe()
    assert not ok and "cannot access CUDA" in detail and "no CUDA devices" in detail
    with pytest.raises(click.ClickException, match="cannot access"):
        diag._cuda_workload(0)
    torch.cuda.is_available = lambda: True
    assert diag._cuda_probe() == (True, "PyTorch 2, CUDA 12")
    with pytest.raises(click.ClickException, match="Invalid"):
        diag._cuda_workload(1)


@pytest.mark.parametrize("anonymous", [True, False])
def test_doctor_reports_auth_without_printing_credentials(monkeypatch, anonymous):
    settings = Settings(
        allow_unauthenticated=anonymous,
        api_key=None if anonymous else "hidden-test-key",
    )
    monkeypatch.setattr(diag, "get_settings", lambda: settings)
    monkeypatch.setattr(diag, "_redis_probe", AsyncMock(return_value="OK"))
    monkeypatch.setattr(diag, "_nvml_probe", lambda _: "ok")
    monkeypatch.setattr(diag, "_cuda_probe", lambda: (False, "unavailable"))
    result = CliRunner().invoke(diag.doctor, ["--json"])
    assert result.exit_code == 0, result.output
    assert "hidden-test-key" not in result.output
    assert json.loads(result.output)["checks"]["Auth"]["status"] == (
        "warn" if anonymous else "ok"
    )


def test_cpu_cli_benchmark_prints_distribution():
    result = CliRunner().invoke(
        diag.benchmark, ["--device", "cpu", "--iterations", "2", "--warmup", "1"]
    )
    assert result.exit_code == 0
    assert all(
        text in result.output for text in ("CPU", "2 iterations", "p50", "p95", "ops/s")
    )


async def test_bad_redis_lua_probe(monkeypatch):
    db = MagicMock()
    db.__aenter__.return_value = NS(
        ping=AsyncMock(return_value=True), eval=AsyncMock(return_value=0)
    )
    monkeypatch.setattr(diag.Redis, "from_url", Mock(return_value=db))
    with pytest.raises(RuntimeError, match="Unexpected Redis"):
        await diag._redis_probe("redis://unused")
    db.__aexit__.assert_awaited_once()


async def test_private_mode_refuses_unavailable_device(monkeypatch):
    monkeypatch.setattr(launcher, "discover_devices", lambda refresh: [])
    monkeypatch.setattr(launcher, "choose_device", lambda devices, load: None)
    with pytest.raises(click.ClickException, match="No local"):
        await launcher._private_server("jobs", "jobs:main")


def test_launcher_rejects_external_module_and_worker_thread_does_not_set_signals(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        launcher,
        "import_module",
        lambda name: NS(__file__=str(tmp_path.parent / "outside.py")),
    )
    shutdown = Mock()
    monkeypatch.setattr(launcher.gpu, "shutdown", shutdown)
    with pytest.raises(click.ClickException, match="outside"):
        launcher._invoke("outside", "main")
    shutdown.assert_called_once()

    def worker():
        with launcher._terminate_server():
            return "finished"

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(worker).result(timeout=2) == "finished"


def test_launcher_module_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["launcher", "--help"])
    monkeypatch.delitem(sys.modules, "gpu_utilizer.launcher", raising=False)
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("gpu_utilizer.launcher", run_name="__main__")
    assert exc.value.code == 0 and "--server" in capsys.readouterr().out


async def test_demo_backpressure_and_error(monkeypatch):
    queue = Mock()
    queue.submit_batch = AsyncMock(side_effect=[(["job"], None), ([], "queue full")])
    seen = []

    async def watch(ids):
        seen.extend(ids)
        yield ids

    queue.watch_results = watch
    pause = AsyncMock()
    monkeypatch.setattr(starter, "asyncio", NS(sleep=pause))
    with pytest.raises(click.ClickException, match="queue full"):
        await starter._feed(queue)
    pause.assert_awaited_once_with(1)
    assert seen == ["job"]
    assert [a.args[0][0][1] for a in queue.submit_batch.await_args_list] == [1, 13]


async def test_unavailable_demo_cleans_up_without_printing_redis_url(
    monkeypatch, tmp_path, capsys
):
    endpoint = "redis://unused:secret@localhost"
    settings = Settings(redis_url=endpoint)
    monkeypatch.setattr(starter, "get_settings", lambda: settings)
    db = MagicMock()
    db.__aenter__.return_value = NS(
        ping=AsyncMock(return_value=True),
        scan=AsyncMock(side_effect=RedisError("offline")),
    )
    monkeypatch.setattr(starter.Redis, "from_url", Mock(return_value=db))
    monkeypatch.setattr(
        GPUUtilizerServer, "startup", AsyncMock(side_effect=RedisError("offline"))
    )
    sock = Mock()
    sock.getsockname.return_value = ("127.0.0.1", 1234)
    with pytest.raises(click.ClickException, match="Demo unavailable"):
        await starter._serve_demo(sock, str(tmp_path), False)
    message = capsys.readouterr().err
    assert "temporary Redis keys" in message and "secret" not in message


def test_init_reports_directory_io_failure(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("unchanged", encoding="utf-8")
    result = CliRunner().invoke(starter.init, [str(blocked / "nested")])
    assert result.exit_code == 1 and "Cannot create starter project" in result.output
    assert blocked.read_text(encoding="utf-8") == "unchanged"
