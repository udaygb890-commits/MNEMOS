"""Generic model-checkpoint serialisation with SHA-256 integrity checks.

Compatible with the agent's loading path in ``submission/agent.py``:
the checkpoint dict always contains ``"model_state_dict"``, and metadata is
sanitized to built-in primitives so ``torch.load(..., weights_only=True)``
always succeeds cleanly.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
from pathlib import Path

import numpy as np
import torch


def _sanitize_metadata(obj):
    """Convert dataclasses, Paths, and NumPy scalars into weights_only-safe primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_metadata(dataclasses.asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _sanitize_metadata(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_metadata(v) for v in obj]
    raise TypeError(
        f"unsupported metadata type for weights_only checkpoint: {type(obj).__name__}"
    )


def save_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    metadata: dict | None = None,
) -> str:
    """Save *model* (and optionally *optimizer*) to *path*.

    A ``<path>.sha256`` sidecar is written for integrity verification.

    Returns:
        Hex-encoded SHA-256 of the checkpoint file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "model_state_dict": model.state_dict(),
        "timestamp": time.time(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if metadata is not None:
        payload["metadata"] = _sanitize_metadata(metadata)

    torch.save(payload, path)

    digest = _sha256(path)
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8",
    )
    return digest


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    device: str | torch.device = "cpu",
    verify: bool = True,
) -> dict:
    """Load a checkpoint saved by :func:`save_checkpoint`.

    When *verify* is ``True`` (default), the SHA-256 sidecar is checked first.
    """
    path = Path(path)
    if verify:
        verify_checkpoint(path)

    ckpt = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"checkpoint {path.name} missing 'model_state_dict'")
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


def verify_checkpoint(path: str | Path) -> None:
    """Raise :class:`ValueError` if the checkpoint doesn't match its sidecar."""
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.exists():
        raise FileNotFoundError(f"integrity sidecar missing: {sidecar}")
    tokens = sidecar.read_text(encoding="utf-8", errors="replace").split()
    if not tokens:
        raise ValueError(f"integrity sidecar is empty: {sidecar}")
    expected = tokens[0].lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(f"malformed SHA-256 digest in sidecar: {sidecar}")
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(
            f"integrity check failed for {path.name}: "
            f"expected {expected[:16]}…, got {actual[:16]}…"
        )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
