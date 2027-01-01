"""Exercise agent configuration inside a real sbatch allocation."""

import os
from unittest.mock import patch
from uuid import UUID

import pytest

from gpu_utilizer.config.settings import Settings
from gpu_utilizer.local_tuning import Device
from gpu_utilizer.slurm import SlurmAllocation
from gpu_utilizer.workers.standalone_worker import StandaloneWorker


def main():
    assert os.environ["SLURM_JOB_GPUS"] == "0"
    gpu = f"GPU-{UUID(int=1)}"
    mig = f"MIG-{UUID(int=2)}"
    # Keep the scheduler's job grant, emulate sites without step metadata.
    for key in (
        "SLURM_STEP_GPUS",
        "SLURM_GPUS_ON_NODE",
        "SLURM_STEP_ID",
        "SLURM_STEPID",
    ):
        os.environ.pop(key, None)
    with patch("gpu_utilizer.slurm.allocation.discover_devices") as discover:
        discover.return_value = [Device(0, 0, uuid=gpu)]
        current = SlurmAllocation.current(expected_gpus=1)
        assert current.devices == {0: gpu}
        os.environ["OMP_NUM_THREADS"] = "16"
        cfg = current.settings(Settings(_env_file=None, adaptive_cpu=True))
        assert cfg.worker_options()["worker_cpu_threads"] == 1
        cfg = current.settings(Settings(_env_file=None, min_workers=2, max_workers=2))
        assert cfg.max_workers == 2 and cfg.worker_cpu_threads == 1

        for changes, error in [
            ({"SLURM_JOB_ID": "0"}, "positive integer"),
            ({"SLURM_PROCID": "bad rank"}, "Invalid Slurm cluster"),
            ({"CUDA_VISIBLE_DEVICES": ""}, "CUDA_VISIBLE_DEVICES"),
            ({"SLURM_STEP_GPUS": "0,"}, "Invalid Slurm GPU IDs"),
            ({"SLURM_STEP_GPUS": "0,00"}, "Duplicate Slurm GPU IDs"),
            ({"SLURM_STEP_GPUS": "0", "SLURM_GPUS_ON_NODE": "2"}, "step GPU count"),
            ({"SLURM_GPUS_ON_NODE": "2"}, "GPU count differs"),
            ({"CUDA_VISIBLE_DEVICES": mig}, "UUID selector"),
        ]:
            with (
                patch.dict(os.environ, changes),
                pytest.raises((ValueError, RuntimeError), match=error),
            ):
                SlurmAllocation.current()

        discover.return_value = []
        with pytest.raises(RuntimeError, match="Cannot resolve"):
            SlurmAllocation.current()
        discover.return_value = [Device(0, 0, uuid=mig)]
        os.environ["CUDA_VISIBLE_DEVICES"] = mig
        current = SlurmAllocation.current()
        cfg = current.settings(Settings(_env_file=None))
        worker = StandaloneWorker(settings=cfg, device_uuids=current.devices)
        assert worker.scheduler.registry.mig_uuid == mig
        with pytest.raises(ValueError, match="MIG_UUID"):
            current.settings(Settings(_env_file=None, mig_uuid=f"MIG-{UUID(int=3)}"))

        os.environ.update(SLURM_GPUS_ON_NODE="2", CUDA_VISIBLE_DEVICES="0,1")
        discover.return_value.append(Device(1, 1, uuid=gpu))
        with pytest.raises(ValueError, match="one Slurm agent per MIG"):
            SlurmAllocation.current()
        discover.return_value[0] = Device(0, 0, uuid=gpu)
        with pytest.raises(RuntimeError, match="ambiguous"):
            SlurmAllocation.current()
    print("allocation checks complete")


if __name__ == "__main__":
    main()
