"""Download only explicitly requested pretrained benchmark weights."""

import hashlib
import math
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.request import urlopen

_WHISPER = "https://huggingface.co/openai/whisper-tiny/resolve/main/"
FILES = {
    "resnet18.pth": (
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    ),
    "superres.pth": (
        "https://s3.amazonaws.com/pytorch/test_data/export/superres_epoch100-44c6958e.pth",
        "44c6958ea9df3886ef120bad1fc827ffb913e4e6f667b24dc7aea9b032b6df75",
    ),
    "whisper/config.json": (
        _WHISPER + "config.json",
        "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98",
    ),
    "whisper/model.safetensors": (
        _WHISPER + "model.safetensors",
        "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
    ),
}


def ensure_weights(root: Path, download: bool) -> None:
    """Check the digest of each required file and download only on explicit request."""
    for name, (url, digest) in FILES.items():
        path = root / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"{path} missing. Pass --download to fetch weights."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with urlopen(url, timeout=180) as src, temp.open("wb") as target:
                    shutil.copyfileobj(src, target)
                if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Unexpected digest for {name}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected digest for {name}")


def super_resolution_weights(path: Path) -> dict[str, Any]:
    """Read only the eight known float32 buffers from the pinned legacy checkpoint.

    PyTorch 2.16 rejects pre-ZIP checkpoints in weights-only mode. Offsets and
    sizes below match the exact file verified against all tensors from 2.6.
    No pickle deserialization is necessary.
    """
    import torch

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != FILES["superres.pth"][1]:
        raise ValueError("Unexpected super-resolution checkpoint layout")
    layout = {
        "conv1.weight": (1451, (64, 1, 5, 5)),
        "conv1.bias": (7859, (64,)),
        "conv2.weight": (92235, (64, 64, 3, 3)),
        "conv2.bias": (1187, (64,)),
        "conv3.weight": (18499, (32, 64, 3, 3)),
        "conv3.bias": (1007, (32,)),
        "conv4.weight": (8123, (9, 32, 3, 3)),
        "conv4.bias": (1143, (9,)),
    }
    return {
        key: torch.frombuffer(
            bytearray(data[offset : offset + 4 * math.prod(shape)]), dtype=torch.float32
        ).reshape(shape)
        for key, (offset, shape) in layout.items()
    }
