"""Per-device NVIDIA CUDA core counts for drivers without the NVML query.

See docs/gpu-catalog.md for sources and naming conventions.
"""

import re

CUDA_CORES = {
    # GeForce Blackwell
    "RTX 5090": 21760,
    "RTX 5090 D": 21760,
    "RTX 5090 D V2": 21760,
    "RTX 5080": 10752,
    "RTX 5070 TI": 8960,
    "RTX 5070": 6144,
    "RTX 5060 TI": 4608,
    "RTX 5060": 3840,
    "RTX 5050": 2560,
    "RTX 5090 LAPTOP": 10496,
    "RTX 5080 LAPTOP": 7680,
    "RTX 5070 TI LAPTOP": 5888,
    "RTX 5070 LAPTOP": 4608,
    "RTX 5060 LAPTOP": 3328,
    "RTX 5050 LAPTOP": 2560,
    # GeForce Ada Lovelace
    "RTX 4090": 16384,
    "RTX 4090 D": 14592,
    "RTX 4080 SUPER": 10240,
    "RTX 4080": 9728,
    "RTX 4070 TI SUPER": 8448,
    "RTX 4070 TI": 7680,
    "RTX 4070 SUPER": 7168,
    "RTX 4070": 5888,
    "RTX 4060 TI": 4352,
    "RTX 4060": 3072,
    "RTX 4090 LAPTOP": 9728,
    "RTX 4080 LAPTOP": 7424,
    "RTX 4070 LAPTOP": 4608,
    "RTX 4060 LAPTOP": 3072,
    "RTX 4050 LAPTOP": 2560,
    # GeForce Ampere
    "RTX 3090 TI": 10752,
    "RTX 3090": 10496,
    "RTX 3080 TI": 10240,
    "RTX 3080": 8704,
    "RTX 3070 TI": 6144,
    "RTX 3070": 5888,
    "RTX 3060 TI": 4864,
    "RTX 3060": 3584,
    "RTX 3050": 2560,
    "RTX 3050 OEM": 2304,
    "RTX 3080 TI LAPTOP": 7424,
    "RTX 3080 LAPTOP": 6144,
    "RTX 3070 TI LAPTOP": 5888,
    "RTX 3070 LAPTOP": 5120,
    "RTX 3060 LAPTOP": 3840,
    "RTX 3050 TI LAPTOP": 2560,
    "RTX 3050 LAPTOP": 2048,
    # GeForce Turing and Pascal
    "RTX 2080 TI": 4352,
    "RTX 2080 SUPER": 3072,
    "RTX 2080": 2944,
    "RTX 2070 SUPER": 2560,
    "RTX 2070": 2304,
    "RTX 2060 SUPER": 2176,
    "RTX 2060": 1920,
    "GTX 1080 TI": 3584,
    "GTX 1080": 2560,
    "GTX 1070 TI": 2432,
    "GTX 1070": 1920,
    "GTX 1060": 1280,
    # RTX PRO Blackwell
    "RTX PRO 6000": 24064,
    "RTX PRO 6000 D": 19968,
    "RTX PRO 5500": 21760,
    "RTX PRO 5000": 14080,
    "RTX PRO 4500": 10496,
    "RTX PRO 4000": 8960,
    "RTX PRO 2000": 4352,
    "RTX PRO 5000 LAPTOP": 10496,
    "RTX PRO 4000 LAPTOP": 7680,
    "RTX PRO 3000 LAPTOP": 5888,
    "RTX PRO 2000 LAPTOP": 3328,
    "RTX PRO 1000 LAPTOP": 2560,
    "RTX PRO 500 LAPTOP": 1792,
    # Professional Ada Lovelace and Ampere
    "RTX 6000 ADA": 18176,
    "RTX 5880 ADA": 14080,
    "RTX 5000 ADA": 12800,
    "RTX 4500 ADA": 7680,
    "RTX 4000 ADA": 6144,
    "RTX 2000 ADA": 2816,
    "RTX 5000 ADA LAPTOP": 9728,
    "RTX 4000 ADA LAPTOP": 7424,
    "RTX 3500 ADA LAPTOP": 5120,
    "RTX 3000 ADA LAPTOP": 4608,
    "RTX 2000 ADA LAPTOP": 3072,
    "RTX 1000 ADA LAPTOP": 2560,
    "RTX 500 ADA LAPTOP": 2048,
    "RTX A6000": 10752,
    "RTX A5500": 10240,
    "RTX A5000": 8192,
    "RTX A4500": 7168,
    "RTX A4000": 6144,
    "RTX A2000": 3328,
    "RTX A1000": 2304,
    "RTX A400": 768,
    # Embedded and personal systems
    "JETSON T5000": 2560,
    "JETSON T4000": 1536,
    "JETSON AGX ORIN": 2048,
    "JETSON AGX ORIN INDUSTRIAL": 2048,
    "JETSON ORIN NX": 1024,
    "JETSON ORIN NANO": 1024,
    "JETSON ORIN NANO SUPER": 1024,
    "RTX SPARK N1X (6144 CORE BLACKWELL RTX GPU)": 6144,
    "RTX SPARK N1X (5120 CORE BLACKWELL RTX GPU)": 5120,
    "GB10": 6144,
    # Data center. Per GPU, including multi-GPU boards and rack systems.
    "VR NVL72": 28672,
    "GB300": 19456,
    "B300": 18944,
    "GB200": 19456,
    "B200": 18944,
    "GH200": 16896,
    "H200": 16896,
    "H100": 16896,
    "H100 PCIE": 14592,
    "H800": 16896,
    "H800 PCIE": 14592,
    "H20": 9984,
    "L40S": 18176,
    "L40": 18176,
    "L4": 7424,
    "A100": 6912,
    "A800": 6912,
    "A40": 10752,
    "A30": 3584,
    "A10": 9216,
    "A10G": 9216,
    "A16": 1280,
    "A2": 1280,
    "V100": 5120,
    "T4": 2560,
    "P100": 3584,
}

# Some retail models share the NVML name across different chip configurations.
_MEMORY_VARIANTS = {
    ("RTX 3080", 12): 8960,
    ("RTX 3050", 6): 2304,
    ("RTX 3050 LAPTOP", 6): 2560,
    ("RTX 2060", 12): 2176,
    ("GTX 1060", 3): 1152,
    ("JETSON AGX ORIN", 32): 1792,
    ("JETSON ORIN NANO", 4): 512,
    ("JETSON ORIN NANO SUPER", 4): 512,
}

_ALIASES = {
    "VERA RUBIN NVL72": "VR NVL72",
    "RUBIN": "VR NVL72",
    "GB10 (DGX SPARK)": "GB10",
    "DGX SPARK": "GB10",
    "RTX 4050": "RTX 4050 LAPTOP",
    "RTX 3050 TI": "RTX 3050 TI LAPTOP",
}

_MEMORY_LABEL = re.compile(r"\b(\d+)\s*GB\b")
_EDITION = re.compile(
    r"\b(?:BLACKWELL|GENERATION|MAX Q|WORKSTATION|SERVER|SFF|EDITION)\b"
)
_SERVER = re.compile(
    r"(GB[23]00|B[23]00|GH200|H[128]00|A[18]00|V100|P100)"
    r"(?: (?:SXM[23456]?|HBM[23]E?|NVL(?:72)?|PCIE))*"
)


def catalog_cuda_cores(name: str, memory_total_mib: int = 0) -> int | None:
    """Match the complete model name, preserving chip and laptop qualifiers."""
    model = re.sub(
        r"[-_\s]+", " ", name.upper().replace("®", "").replace("™", "")
    ).strip()
    model = (
        model.removeprefix("NVIDIA ").removeprefix("GEFORCE ").removeprefix("TESLA ")
    )
    size = _MEMORY_LABEL.search(model)
    capacity = int(size[1]) if size else round(memory_total_mib / 1024)
    model = " ".join(_MEMORY_LABEL.sub(" ", model).split()).removesuffix(" GPU")
    if model.startswith(("RTX ", "GTX ")):
        model = re.sub(r"(?<=\d)(TI|D)\b", r" \1", model)
        model = model.replace(" MOBILE", " LAPTOP")
        if model.startswith("RTX PRO ") or " ADA" in model:
            model = " ".join(_EDITION.sub(" ", model).split())
    elif server := _SERVER.fullmatch(model):
        chip = server[1]
        model = (
            chip + " PCIE" if chip in {"H100", "H800"} and " PCIE" in model else chip
        )

    model = _ALIASES.get(model, model)
    return _MEMORY_VARIANTS.get((model, capacity), CUDA_CORES.get(model))
