"""Group structurally compatible inputs without serializing their values."""

from __future__ import annotations

from hashlib import blake2b
from itertools import groupby
from typing import Any

_NUMERIC = {kind: (kind,) for kind in (bool, int, float, complex)}


def signature(value: Any) -> tuple:
    """Separate incompatible tensors, image sizes and nested numeric shapes."""
    if numeric := _NUMERIC.get(type(value)):
        return numeric
    shape = getattr(value, "shape", None)
    if shape is not None:
        return (
            type(value),
            str(shape),
            str(getattr(value, "dtype", "")),
            str(getattr(value, "device", "")),
        )
    if isinstance(value, (tuple, list)):
        # Record every shape transition without retaining one tuple per scalar.
        runs = groupby(map(signature, value))
        return (type(value), tuple((key, sum(1 for _ in run)) for key, run in runs))
    if isinstance(value, dict):
        entries = sorted(value.items(), key=lambda pair: repr(pair[0]))
        return (dict, tuple((key, signature(v)) for key, v in entries))
    if type(value).__module__.startswith("PIL."):
        return (type(value), value.size, value.mode)
    return (type(value),)


def remote_batch_key(value: Any) -> str:
    """Keep automatic keys bounded even for large nested JSON inputs."""
    encoded = repr(signature(value)).encode("utf-8")
    return "shape:" + blake2b(encoded, digest_size=16).hexdigest()
