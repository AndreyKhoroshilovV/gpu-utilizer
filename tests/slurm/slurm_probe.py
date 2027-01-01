"""Tiny handler for the disposable Slurm cluster. No ML framework required."""

import ctypes as ct
import os
import time
from pathlib import Path

from gpu_utilizer import gpu_task


def _device_round_trip(value: int) -> int:
    """Write and read one word through the CUDA driver in the pinned child."""

    def check(code: int) -> None:
        if code:
            raise RuntimeError(f"CUDA driver error {code}")

    cuda = ct.CDLL("libcuda.so.1")
    check(cuda.cuInit(0))
    context = ct.c_void_p()
    check(cuda.cuDevicePrimaryCtxRetain(ct.byref(context), 0))
    try:
        check(cuda.cuCtxSetCurrent(context))
        ptr, output = ct.c_uint64(), ct.c_uint()
        check(cuda.cuMemAlloc_v2(ct.byref(ptr), 4))
        try:
            check(cuda.cuMemsetD32_v2(ptr, ct.c_uint(value), 1))
            check(cuda.cuMemcpyDtoH_v2(ct.byref(output), ptr, 4))
            return output.value
        finally:
            check(cuda.cuMemFree_v2(ptr))
    finally:
        check(cuda.cuDevicePrimaryCtxRelease_v2(0))


@gpu_task("slurm.probe", memory_mb=0)
def probe(_ctx, data):
    value = data["value"]
    result = _device_round_trip(value) if data["cuda"] else value
    Path(f"started-{value}").touch()
    deadline = time.monotonic() + 20
    while Path("hold-handler").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Test did not release its handler")
        time.sleep(0.05)
    return {
        "value": result,
        "job": os.environ["SLURM_JOB_ID"],
        "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "threads": int(os.environ["OMP_NUM_THREADS"]),
        "pid": os.getpid(),
        "leaked": "LOGIN_ONLY_VALUE" in os.environ,
    }
