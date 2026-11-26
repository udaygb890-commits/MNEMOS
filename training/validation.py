"""Input-schema validation against the doom_env observation/action contract.

Used during training and testing to catch shape, dtype, range, and NaN/Inf
mismatches early.
"""

from __future__ import annotations

import numpy as np


# Expected shapes and dtypes (docs/CONTRACT.md, doom_env.spaces)
_OBS_CHECKS: list[tuple[str, tuple[int, ...], type]] = [
    ("rgb",    (120, 160, 3), np.uint8),
    ("depth",  (120, 160),    np.uint8),
    ("vitals", (17,),         np.float32),
]

_RAY_CHECKS = [
    ("distance", (64,), np.float32),
    ("hit_type", (64,), np.int64),
]

_ENT_CHECKS = [
    ("features",    (32, 5), np.float32),
    ("entity_type", (32,),   np.int64),
    ("mask",        (32,),   np.int8),
]


def validate_observation(obs: dict) -> list[str]:
    """Return a list of human-readable error strings (empty = valid)."""
    if not isinstance(obs, dict):
        return ["observation is not a dict"]

    errors: list[str] = []
    required = {"rgb", "depth", "vitals", "rays", "visible_entities"}
    missing = required - set(obs)
    if missing:
        errors.append(f"missing top-level keys: {sorted(missing)}")
        return errors

    for key, shape, dtype in _OBS_CHECKS:
        arr = _check_array(obs[key], key, shape, dtype, errors)
        if arr is not None and dtype == np.float32 and not np.isfinite(arr).all():
            errors.append(f"{key}: contains NaN or Inf")

    if isinstance(obs["rays"], dict):
        for key, shape, dtype in _RAY_CHECKS:
            arr = _check_array(obs["rays"].get(key), f"rays.{key}", shape, dtype, errors)
            if arr is None:
                continue
            if key == "distance":
                if not np.isfinite(arr).all():
                    errors.append("rays.distance: contains NaN or Inf")
                elif np.any((arr < 0.0) | (arr > 1.0)):
                    errors.append("rays.distance: values outside [0, 1]")
            elif key == "hit_type":
                if np.any((arr < 0) | (arr >= 6)):
                    errors.append("rays.hit_type: values outside [0, 5]")
    else:
        errors.append("rays: expected dict")

    if isinstance(obs["visible_entities"], dict):
        for key, shape, dtype in _ENT_CHECKS:
            arr = _check_array(
                obs["visible_entities"].get(key),
                f"visible_entities.{key}",
                shape,
                dtype,
                errors,
            )
            if arr is None:
                continue
            if key == "features" and not np.isfinite(arr).all():
                errors.append("visible_entities.features: contains NaN or Inf")
            elif key == "entity_type" and np.any((arr < 0) | (arr >= 12)):
                errors.append("visible_entities.entity_type: values outside [0, 11]")
            elif key == "mask" and not np.all((arr == 0) | (arr == 1)):
                errors.append("visible_entities.mask: values not all in {0, 1}")
    else:
        errors.append("visible_entities: expected dict")

    return errors


def validate_action(action) -> list[str]:
    """Validate a MultiBinary(9) action."""
    errors: list[str] = []
    a = np.asarray(action)
    if a.dtype.kind not in "biuf":
        errors.append(f"non-numeric dtype {a.dtype}")
        return errors
    if a.shape != (9,):
        errors.append(f"shape {a.shape} != (9,)")
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        errors.append("contains NaN or Inf")
        return errors
    if not np.all((a == 0) | (a == 1)):
        errors.append("values not all in {0, 1}")
    return errors


def _check_array(arr, name: str, shape, dtype, errors: list[str]) -> np.ndarray | None:
    if arr is None:
        errors.append(f"{name}: missing")
        return None
    if not isinstance(arr, np.ndarray):
        errors.append(f"{name}: not ndarray (got {type(arr).__name__})")
        return None
    ok = True
    if arr.shape != shape:
        errors.append(f"{name}: shape {arr.shape} != {shape}")
        ok = False
    if arr.dtype != dtype:
        errors.append(f"{name}: dtype {arr.dtype} != {dtype}")
        ok = False
    return arr if ok else None
