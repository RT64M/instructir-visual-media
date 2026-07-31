"""Deterministic runtime, repository checkout, and result-bundle helpers."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEED = 20260731


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(prefer_mps: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")






def clone_repo(url: str, destination: Path) -> Path:
    if (destination / ".git").exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(destination)], check=True)
    return destination


def output_dir(study: str) -> Path:
    path = ROOT / "submissions" / study / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_metadata(study: str, mode: str, device: str, samples: int, *,
                   fallback_reason: str | None = None, extra: dict | None = None) -> None:
    payload = {
        "study": study,
        "execution_mode": mode,
        "device": device,
        "samples": samples,
        "seed": DEFAULT_SEED,
        "fallback_reason": fallback_reason,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python": os.sys.version.split()[0],
        "torch": torch.__version__,
    }
    payload.update(extra or {})
    (output_dir(study) / "run_metadata.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
