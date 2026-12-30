"""Portable JSON object keys for inline inputs, results and checkpoints."""

import json
from typing import Any


def normalize_keys(value: Any) -> Any:
    """Keep JSON key spelling and reject collisions before any lossy encoding."""
    if isinstance(value, dict):
        normalized = {}
        for key, item in value.items():
            if not isinstance(key, str):
                if key is not None and not isinstance(key, (int, float)):
                    raise TypeError("Unsupported result object key")
                key = json.dumps(key, allow_nan=False)
            if key in normalized:
                raise ValueError("Result object keys collide after JSON conversion")
            normalized[key] = normalize_keys(item)
        return normalized
    if isinstance(value, (list, tuple)):
        return [normalize_keys(item) for item in value]
    return value
