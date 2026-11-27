"""Generic model-checkpoint serialisation with SHA-256 integrity checks.

Compatible with the agent's loading path in ``submission/agent.py``:
the checkpoint dict always contains ``"model_state_dict"``, and metadata is
sanitized to built-in primitives so ``torch.load(..., weights_only=True)``
always succeeds cleanly.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch


LFS_POINTER_PREFIX = b"version https://git-lfs"


def check_not_lfs_pointer(path: str | Path) -> None:
    """Raise RuntimeError if *path* is an unpulled Git LFS pointer stub."""
    p = Path(path)
    if p.is_file() and p.stat().st_size < 256:
        if p.read_bytes().startswith(LFS_POINTER_PREFIX):
            raise RuntimeError(
                f"{p} is an unpulled Git LFS pointer; run `git lfs pull` first"
            )


def _sanitize_metadata(obj):
    """Convert dataclasses, Paths, str/scalar subclasses, and NumPy scalars into builtins."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, str):
        return str(obj)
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

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    digest = _sha256(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    sidecar_tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    try:
        sidecar_tmp.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
        os.replace(sidecar_tmp, sidecar)
    finally:
        if sidecar_tmp.exists():
            sidecar_tmp.unlink(missing_ok=True)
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
    """Raise :class:`ValueError` / :class:`RuntimeError` if corrupted or LFS stub."""
    path = Path(path)
    check_not_lfs_pointer(path)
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


def inspect_checkpoint_safe(
    path: str | Path,
    *,
    verify_sidecar: bool = True,
) -> dict:
    """Safely inspect checkpoint structure, provenance, and tensor counts with weights_only=True."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    check_not_lfs_pointer(p)
    if verify_sidecar:
        verify_checkpoint(p)

    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"expected dict checkpoint in {p.name}, got {type(ckpt).__name__}")

    state_key = "model_state_dict" if "model_state_dict" in ckpt else (
        "model" if "model" in ckpt else None
    )
    if state_key is None or not isinstance(ckpt[state_key], dict):
        raise ValueError(f"checkpoint {p.name} missing tensor state dict")

    sd = ckpt[state_key]
    param_count = sum(int(v.numel()) for v in sd.values() if isinstance(v, torch.Tensor))
    param_bytes = sum(
        int(v.numel() * v.element_size()) for v in sd.values() if isinstance(v, torch.Tensor)
    )
    return {
        "path": str(p),
        "file_bytes": p.stat().st_size,
        "sha256": _sha256(p),
        "sidecar_present": p.with_suffix(p.suffix + ".sha256").is_file(),
        "state_dict_key": state_key,
        "tensor_count": len(sd),
        "parameter_count": param_count,
        "parameter_bytes": param_bytes,
        "has_optimizer": "optimizer_state_dict" in ckpt or "optimizer" in ckpt,
        "metadata": ckpt.get("metadata"),
    }


def safe_migrate_state_dict(
    src_path: str | Path,
    target_model: torch.nn.Module,
    *,
    dst_path: str | Path | None = None,
    require_src_sidecar: bool = True,
    metadata: dict | None = None,
) -> dict:
    """Safely migrate exact-shape tensors using weights_only=True and atomic provenance output."""
    info = inspect_checkpoint_safe(src_path, verify_sidecar=require_src_sidecar)
    ckpt = torch.load(src_path, map_location="cpu", weights_only=True)
    src_sd = ckpt[info["state_dict_key"]]
    dst_sd = target_model.state_dict()

    shape_ok = {
        k: (
            isinstance(v, torch.Tensor)
            and k in dst_sd
            and tuple(v.shape) == tuple(dst_sd[k].shape)
        )
        for k, v in src_sd.items()
    }

    copied: list[str] = []
    skipped_src: list[tuple[str, list[int]]] = []
    reinitialized_dst: list[str] = []

    for k, v in src_sd.items():
        allow = shape_ok[k]
        # Never migrate an orphaned .bias if its paired .weight changed shape.
        if allow and k.endswith(".bias"):
            weight_key = k[:-5] + ".weight"
            if weight_key in dst_sd and not shape_ok.get(weight_key, False):
                allow = False
        if allow:
            dst_sd[k] = v.to(dtype=dst_sd[k].dtype).clone()
            copied.append(k)
        else:
            shape = list(v.shape) if isinstance(v, torch.Tensor) else []
            skipped_src.append((k, shape))

    copied_set = set(copied)
    for k in dst_sd:
        if k not in copied_set:
            reinitialized_dst.append(k)

    target_model.load_state_dict(dst_sd)

    provenance = {
        "migrated_from": str(Path(src_path).name),
        "source_sha256": info["sha256"],
        "source_state_dict_key": info["state_dict_key"],
        "copied_layers": copied,
        "skipped_source_layers": skipped_src,
        "reinitialized_target_layers": reinitialized_dst,
        "migrated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if metadata:
        provenance.update(metadata)

    dst_digest = None
    if dst_path is not None:
        dst_digest = save_checkpoint(target_model, dst_path, metadata=provenance)

    return {
        "copied_count": len(copied),
        "skipped_count": len(skipped_src),
        "reinitialized_count": len(reinitialized_dst),
        "provenance": provenance,
        "dst_sha256": dst_digest,
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
