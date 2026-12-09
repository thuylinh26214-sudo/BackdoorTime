"""Record input and output identity for clean forecasting experiments."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[2]


def fingerprint(path, base=ROOT):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": path.relative_to(base).as_posix(), "sha256": digest}


def capture_environment(device):
    import torch

    sources = [
        ROOT / "dataset.py",
        ROOT / "timefeatures.py",
        ROOT / "paper_a/core/provenance.py",
        ROOT / "paper_a/core/clean_baseline.py",
        *sorted((ROOT / "forecast_models").rglob("*.py")),
    ]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {
            package: version(package)
            for package in ("numpy", "torch", "pandas", "PyYAML", "einops", "tqdm")
        },
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "sources": [fingerprint(path) for path in sources],
    }


def write_manifest(output, manifest):
    pending = output / "manifest.tmp"
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(output / "manifest.json")
