"""Provider contracts with controlled responses. No cloud endpoint is contacted."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from gpu_utilizer.providers import (
    ConsolidationConfig,
    EC2Provider,
    GCEProvider,
    KubernetesProvider,
    ResourceConfig,
    StaticProvider,
    drained_telemetry,
)


def target(kind, **overrides):
    row = dict(
        name="gpu-a",
        server_id="rack-a",
        provider=kind,
        resource_id="gpu-vm",
        dedicated=True,
        allow_start=True,
        allow_stop=True,
    )
    if kind == "aws":
        row.update(resource_id="i-0123456789abcdef0", region="us-east-1")
    if kind == "gcp":
        row.update(zone="us-east1-b", project="example")
    return ResourceConfig.model_validate({**row, **overrides})


def test_default_config_is_inert_and_cannot_repeat_a_resource():
    cfg = ConsolidationConfig()
    assert (
        cfg.dry_run and not cfg.enabled and not cfg.manage_cloud and not cfg.resources
    )
    with pytest.raises(ValueError):
        target("aws", dedicated=False)
    with pytest.raises(ValueError):
        target("static")
    with pytest.raises(ValueError, match="Duplicate"):
        ConsolidationConfig(
            resources=[target("gcp"), target("gcp", name="gpu-b", server_id="rack-b")]
        )
    with pytest.raises(ValueError):
        target("gcp", token="not-a-secret")


def test_static_supports_only_logical_release():
    static = StaticProvider(ResourceConfig(name="rack", server_id="rack"))
    assert static.discover([]).state == "discovered"
    assert static.discover([{"state": "active"}, {"state": "idle"}]).capacity == 2
    idle = static.discover([{"state": "draining"}])
    assert idle.state == "idle"
    with pytest.raises(PermissionError):
        static.apply("stop", str(uuid4()), idle)


def instance(cfg, state):
    return {
        "Reservations": [
            {
                "Instances": [
                    {
                        "InstanceId": cfg.resource_id,
                        "RootDeviceType": "ebs",
                        "State": {"Name": state},
                        "Tags": [{"Key": "gpu-utilizer", "Value": cfg.name}],
                        "InstanceType": "g4ad.xlarge",
                    }
                ]
            }
        ]
    }


def test_ec2_cannot_stop_ephemeral_disks_or_foreign_hosts():
    cfg = target("aws")
    client = Mock()
    response = instance(cfg, "running")
    client.describe_instances.return_value = response
    provider = EC2Provider(cfg, client)
    client.describe_instance_types.return_value = {
        "InstanceTypes": [{"InstanceStorageSupported": True}]
    }
    with pytest.raises(PermissionError):
        provider.apply("stop", str(uuid4()), provider.discover([]))
    client.stop_instances.assert_not_called()
    response["Reservations"][0]["Instances"][0]["Tags"].clear()
    with pytest.raises(PermissionError, match="ownership"):
        provider.discover([])
    provider.close()
    client.close.assert_called_once_with()


def test_ec2_vetoes_stop_when_owner_changes_during_instance_type_lookup():
    cfg = target("aws")
    client = Mock()
    response = instance(cfg, "running")
    client.describe_instances.return_value = response
    client.describe_instance_types.return_value = {
        "InstanceTypes": [
            {"InstanceType": "g4ad.xlarge", "InstanceStorageSupported": False}
        ]
    }
    provider = EC2Provider(cfg, client)
    observed = provider.discover([])
    response["Reservations"][0]["Instances"][0]["Tags"].clear()
    with pytest.raises(PermissionError, match="ownership"):
        provider.apply("stop", str(uuid4()), observed)
    client.stop_instances.assert_not_called()


def test_ec2_botocore_stubber_validates_parameters():
    boto3 = pytest.importorskip("boto3")
    stub = pytest.importorskip("botocore.stub")
    cfg = target("aws")
    client = boto3.client(
        "ec2",
        region_name=cfg.region,
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    provider = EC2Provider(cfg, client)
    params = {"InstanceIds": [cfg.resource_id]}
    with stub.Stubber(client) as stubs:
        stubs.add_response("describe_instances", instance(cfg, "stopped"), params)
        stubs.add_response("describe_instances", instance(cfg, "stopped"), params)
        stubs.add_response("start_instances", {}, params)
        stubs.add_response("describe_instances", instance(cfg, "running"), params)
        stubs.add_response(
            "describe_instance_types",
            {
                "InstanceTypes": [
                    {"InstanceType": "g4ad.xlarge", "InstanceStorageSupported": False}
                ]
            },
            {"InstanceTypes": ["g4ad.xlarge"]},
        )
        stubs.add_response("describe_instances", instance(cfg, "running"), params)
        stubs.add_response("stop_instances", {}, params)
        provider.apply("start", str(uuid4()), provider.discover([]))
        provider.apply("stop", str(uuid4()), provider.discover([]))
        stubs.assert_no_pending_responses()
    provider.close()


def test_gce_refuses_local_ssd_and_retains_request_id():
    cfg = target("gcp")
    client = Mock()
    vm = SimpleNamespace(
        name=cfg.resource_id,
        id=42,
        status="RUNNING",
        labels={"gpu-utilizer": cfg.name},
        disks=[SimpleNamespace(type_="SCRATCH")],
    )
    client.get.return_value = vm
    provider = GCEProvider(cfg, client)
    with pytest.raises(PermissionError, match="Local SSD"):
        provider.discover([])
    vm.disks = []
    op = str(uuid4())
    provider.apply("stop", op, provider.discover([]))
    vm.status = "TERMINATED"
    provider.apply("stop", op, provider.discover([]))
    client.stop.assert_called_once_with(
        request=dict(
            project=cfg.project, zone=cfg.zone, instance=cfg.resource_id, request_id=op
        ),
        retry=None,
        timeout=5,
    )
    provider.apply("start", str(uuid4()), provider.discover([]))
    client.start.assert_called_once()
    provider.close()
    client.transport.close.assert_called_once_with()


def test_gce_generated_request_models():
    sdk = pytest.importorskip("google.cloud.compute_v1")
    cfg = target("gcp")
    client = Mock(spec=sdk.InstancesClient)
    client.get.return_value = sdk.Instance(
        name=cfg.resource_id,
        id=1,
        status="TERMINATED",
        labels={"gpu-utilizer": cfg.name},
    )
    provider = GCEProvider(cfg, client)
    operation_id = str(uuid4())
    provider.apply("start", operation_id, provider.discover([]))
    request = sdk.StartInstanceRequest(**client.start.call_args.kwargs["request"])
    assert request.request_id == operation_id and request.instance == cfg.resource_id


def test_gce_recreated_instance_does_not_inherit_pending_stop():
    cfg = target("gcp")
    client = Mock()
    vm = SimpleNamespace(
        name=cfg.resource_id,
        id=1,
        status="RUNNING",
        labels={"gpu-utilizer": cfg.name},
        disks=[],
    )
    client.get.return_value = vm
    provider = GCEProvider(cfg, client)
    observed = provider.discover([])
    vm.id = 2
    with pytest.raises(RuntimeError, match="changed"):
        provider.apply("stop", str(uuid4()), observed)
    client.stop.assert_not_called()


def test_kubernetes_uses_scale_and_rejects_races_data_loss_and_other_replicas():
    cfg = target("kubernetes")
    client = Mock()
    meta = SimpleNamespace(labels={"gpu-utilizer": cfg.name}, resource_version="101")
    spec = SimpleNamespace(replicas=1, persistent_volume_claim_retention_policy=None)
    deployment = SimpleNamespace(
        metadata=meta, spec=spec, status=SimpleNamespace(ready_replicas=1)
    )
    client.read_namespaced_stateful_set.return_value = deployment
    scale = SimpleNamespace(
        metadata=SimpleNamespace(resource_version="100"),
        spec=SimpleNamespace(replicas=1),
    )
    client.read_namespaced_stateful_set_scale.return_value = scale
    provider = KubernetesProvider(cfg, client)
    with pytest.raises(RuntimeError, match="changed"):
        provider.apply("stop", str(uuid4()), provider.discover([]))
    scale.metadata.resource_version = "101"
    provider.apply("stop", str(uuid4()), provider.discover([]))
    assert scale.spec.replicas == 0
    client.replace_namespaced_stateful_set_scale.assert_called_once_with(
        cfg.resource_id, cfg.namespace, body=scale, _request_timeout=5
    )
    spec.replicas = 2
    with pytest.raises(PermissionError):
        provider.discover([])
    spec.replicas = 1
    spec.persistent_volume_claim_retention_policy = SimpleNamespace(
        when_scaled="Delete"
    )
    with pytest.raises(PermissionError):
        provider.discover([])
    provider.close()
    client.api_client.close.assert_called_once_with()


def test_kubernetes_generated_scale_model():
    sdk = pytest.importorskip("kubernetes.client")
    cfg = target("kubernetes")
    client = Mock(spec=sdk.AppsV1Api)
    metadata = sdk.V1ObjectMeta(
        labels={"gpu-utilizer": cfg.name}, resource_version="102"
    )
    client.read_namespaced_stateful_set.return_value = SimpleNamespace(
        metadata=metadata,
        spec=SimpleNamespace(replicas=0),
        status=SimpleNamespace(replicas=0),
    )
    scale = sdk.V1Scale(metadata=metadata, spec=sdk.V1ScaleSpec(replicas=0))
    client.read_namespaced_stateful_set_scale.return_value = scale
    provider = KubernetesProvider(cfg, client)
    provider.apply("start", str(uuid4()), provider.discover([]))
    assert scale.spec is not None and scale.spec.replicas == 1


def test_post_drain_probe_checks_identity_processes_and_mig(monkeypatch):
    nvml = Mock()
    nvml.nvmlExceptionClass.return_value = OSError
    nvml.nvmlDeviceGetUUID.return_value = b"GPU-a"
    nvml.nvmlDeviceGetMigMode.return_value = (0, 0)
    nvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
        free=4 << 30, total=8 << 30
    )
    nvml.nvmlDeviceGetTemperature.return_value = 42
    nvml.nvmlDeviceGetUtilizationRates.return_value = SimpleNamespace(gpu=0)
    nvml.nvmlDeviceGetComputeRunningProcesses.return_value = []
    nvml.nvmlDeviceGetGraphicsRunningProcesses.return_value = []
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    assert drained_telemetry(0, "MIG-a")["unmanaged_workloads"] is None
    nvml.nvmlInit.assert_not_called()
    assert drained_telemetry(0, "GPU-a")["unmanaged_workloads"] is False
    nvml.nvmlDeviceGetGraphicsRunningProcesses.return_value = [42]
    assert drained_telemetry(0, "GPU-a")["unmanaged_workloads"] is True
    nvml.nvmlDeviceGetGraphicsRunningProcesses.return_value = None
    assert drained_telemetry(0, "GPU-a")["unmanaged_workloads"] is None
    assert drained_telemetry(0, "GPU-b")["unmanaged_workloads"] is None
    nvml.nvmlDeviceGetMigMode.return_value = (1, 1)
    assert drained_telemetry(0, "GPU-a")["unmanaged_workloads"] is None
    nvml.nvmlDeviceGetMigMode.side_effect = OSError("unsupported")
    nvml.nvmlDeviceGetComputeRunningProcesses.side_effect = RuntimeError("busy")
    assert not drained_telemetry(0, "GPU-a")["telemetry_ok"]
    assert nvml.nvmlShutdown.call_count == 6
