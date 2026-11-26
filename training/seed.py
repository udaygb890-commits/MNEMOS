"""Reproducible random-seed management and experiment metadata capture."""

from __future__ import annotations

import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import version as torch_version
from torch.backends import cudnn


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Pin randomness sources to *seed* for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _git_info() -> tuple[str, bool | None]:
    repo = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        head = commit.stdout.strip() if commit.returncode == 0 else "unknown"
        is_dirty = bool(dirty.stdout.strip()) if dirty.returncode == 0 else None
        return head, is_dirty
    except (OSError, subprocess.TimeoutExpired):
        return "unknown", None


def get_experiment_metadata(seed: int) -> dict:
    """Snapshot of the execution environment for experiment logs."""
    commit, dirty = _git_info()
    meta: dict = {
        "seed": seed,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "platform": platform.platform(),
        "git_commit": commit,
        "git_dirty": dirty,
    }
    try:
        import doom_env
        meta["contract_version"] = doom_env.CONTRACT_VERSION
    except Exception:
        pass
    try:
        import vizdoom
        meta["vizdoom"] = vizdoom.__version__
    except Exception:
        pass
    try:
        import gymnasium
        meta["gymnasium"] = gymnasium.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        meta["cuda_version"] = torch_version.cuda or "unknown"
        meta["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        meta["gpu_vram_gb"] = round(props.total_memory / 1024**3, 1)
    return meta
