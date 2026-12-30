"""Optional SDK integrations for existing resources. Never delete or terminate."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .base import Observation, ResourceProvider


class EC2Provider(ResourceProvider):
    """One EBS-backed instance, excluding instance-store-capable hosts."""

    capabilities = (*ResourceProvider.capabilities, "start", "stop")

    def discover(self, devices: list[dict]) -> Observation:
        cfg = self.config
        if self._client is None:
            options = import_module("botocore.config").Config(
                connect_timeout=3, read_timeout=5, retries={"total_max_attempts": 1}
            )
            self._client = import_module("boto3").client(
                "ec2", region_name=cfg.region, config=options
            )
        response = self._client.describe_instances(InstanceIds=[cfg.resource_id])
        (instance,) = [
            item for r in response["Reservations"] for item in r["Instances"]
        ]
        if instance["InstanceId"] != cfg.resource_id:
            raise PermissionError("Unexpected EC2 instance")
        self._verify({row["Key"]: row["Value"] for row in instance.get("Tags", [])})
        if instance.get("RootDeviceType") != "ebs" or instance.get("InstanceLifecycle"):
            raise PermissionError("Expected a standard EBS-backed EC2 instance")
        state = {
            "pending": "starting",
            "running": "ready",
            "stopping": "stopping",
            "stopped": "stopped",
        }.get(instance["State"]["Name"], "error")
        return Observation(
            state,
            state == "ready",
            cfg.gpu_count if state == "ready" else 0,
            instance["InstanceType"],
        )

    def _change(self, start: bool, operation_id: str, observed: Observation) -> None:
        target = [self.config.resource_id]
        if not start:
            response = self._client.describe_instance_types(
                InstanceTypes=[observed.revision]
            )
            (spec,) = response["InstanceTypes"]
            if (
                spec.get("InstanceType") != observed.revision
                or spec.get("InstanceStorageSupported") is not False
            ):
                raise PermissionError("Cannot rule out instance-store data loss")
        # Revalidate ownership and type after the SDK and Redis checks.
        if self.discover([]) != observed:
            raise RuntimeError("EC2 instance changed during reconciliation")
        operation = (
            self._client.start_instances if start else self._client.stop_instances
        )
        operation(InstanceIds=target)


class GCEProvider(ResourceProvider):
    """One zonal Compute Engine instance. Reuse request_id across retries."""

    capabilities = (*ResourceProvider.capabilities, "start", "stop")

    @property
    def _target(self) -> dict:
        cfg = self.config
        return {"project": cfg.project, "zone": cfg.zone, "instance": cfg.resource_id}

    def discover(self, devices: list[dict]) -> Observation:
        if self._client is None:
            self._client = import_module("google.cloud.compute_v1").InstancesClient()
        instance = self._client.get(request=self._target, retry=None, timeout=5)
        if instance.name != self.config.resource_id or not instance.id:
            raise PermissionError("Unexpected Compute Engine instance")
        self._verify(instance.labels)
        if any(disk.type_ == "SCRATCH" for disk in instance.disks):
            raise PermissionError("Local SSDs are outside the managed lifecycle")
        state = {
            "PROVISIONING": "provisioning",
            "STAGING": "starting",
            "RUNNING": "ready",
            "STOPPING": "stopping",
            "TERMINATED": "stopped",
        }.get(instance.status, "error")
        return Observation(
            state,
            state == "ready",
            self.config.gpu_count if state == "ready" else 0,
            str(instance.id),
        )

    def _change(self, start: bool, operation_id: str, observed: Observation) -> None:
        if self.discover([]) != observed:
            raise RuntimeError("Compute Engine instance changed during reconciliation")
        operation = self._client.start if start else self._client.stop
        operation(
            request={**self._target, "request_id": operation_id}, retry=None, timeout=5
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.transport.close()
            self._client = None


class KubernetesProvider(ResourceProvider):
    """Scale an existing single-replica StatefulSet through its scale subresource."""

    capabilities = (*ResourceProvider.capabilities, "scale")

    def _connect(self) -> Any:
        client = import_module("kubernetes.client")
        config = import_module("kubernetes.config")
        if self.config.context:
            api = config.new_client_from_config(
                context=self.config.context, persist_config=False
            )
        else:
            configuration = client.Configuration()
            config.load_incluster_config(client_configuration=configuration)
            api = client.ApiClient(configuration)
        return client.AppsV1Api(api)

    def discover(self, devices: list[dict]) -> Observation:
        cfg = self.config
        if self._client is None:
            self._client = self._connect()
        obj = self._client.read_namespaced_stateful_set(
            cfg.resource_id, cfg.namespace, _request_timeout=5
        )
        self._verify(obj.metadata.labels)
        pvc = getattr(obj.spec, "persistent_volume_claim_retention_policy", None)
        if getattr(pvc, "when_scaled", None) == "Delete" or obj.spec.replicas not in (
            0,
            1,
        ):
            raise PermissionError("Require one independent replica and retained PVCs")
        if obj.spec.replicas:
            state = "ready" if obj.status.ready_replicas == 1 else "starting"
        else:
            state = "stopped" if obj.status.replicas == 0 else "stopping"
        return Observation(
            state,
            state == "ready",
            cfg.gpu_count if state == "ready" else 0,
            obj.metadata.resource_version,
        )

    def _change(self, start: bool, operation_id: str, observed: Observation) -> None:
        args = self.config.resource_id, self.config.namespace
        scale = self._client.read_namespaced_stateful_set_scale(
            *args, _request_timeout=5
        )
        if (
            not observed.revision
            or scale.metadata.resource_version != observed.revision
        ):
            raise RuntimeError("StatefulSet changed during reconciliation")
        scale.spec.replicas = int(start)
        self._client.replace_namespaced_stateful_set_scale(
            *args, body=scale, _request_timeout=5
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.api_client.close()
            self._client = None
