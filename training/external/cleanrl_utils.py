"""CleanRL-inspired pure PyTorch/NumPy/stdlib training utilities for MNEMOS.

MIT License Attribution & Provenance Notice:
    Selectively adapts clean, single-file PPO helper patterns from CleanRL
    (https://github.com/vwxyzjn/cleanrl) pinned at commit:
        fe8d8a03c41a7ef5b523e2e354bd01c363e786bb (short: fe8d8a0)
    Specifically derived from CleanRL's MIT-licensed core PPO scripts:
        - cleanrl/ppo.py (orthogonal layer_init, approx_kl, clipfrac, explained_variance)
        - cleanrl/ppo_atari_lstm.py (recurrent orthogonal initialization pattern)
        - cleanrl/ppo_continuous_action.py & cleanrl/ppo_rnd_envpool.py (RMS normalization pattern)

    Upstream CleanRL License Notice (MIT):
        Copyright (c) 2019 CleanRL developers

        Permission is hereby granted, free of charge, to any person obtaining a copy
        of this software and associated documentation files (the "Software"), to deal
        in the Software without restriction, including without limitation the rights
        to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
        copies of the Software, and to permit persons to whom the Software is
        furnished to do so, subject to the following conditions:

        The above copyright notice and this permission notice shall be included in all
        copies or substantial portions of the Software.

        THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
        IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
        FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
        AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
        LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
        OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
        SOFTWARE.

    Note on upstream LICENSE classification:
        CleanRL's root LICENSE file concatenates additional third-party license
        notices (causing automated scanners to label the aggregate file NOASSERTION).
        None of CleanRL's Apache-2.0 or BSD-2-Clause scripts are used here. All
        rejected CleanRL runtime dependencies (tyro, wandb, tensorboard, envpool,
        gym==0.23.1, Python<3.11 caps, Atari wrappers, and unsafe torch.load calls)
        are excluded. MNEMOS's original ``training.ppo.PPOTrainer`` remains untouched.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from submission.config import AgentConfig
from training.config import TrainingConfig
from training.seed import get_experiment_metadata, set_seed

CLEANRL_COMMIT_SHA = "fe8d8a03c41a7ef5b523e2e354bd01c363e786bb"
CLEANRL_COMMIT_SHORT = "fe8d8a0"

REJECTED_CLEANRL_COMPONENTS: tuple[str, ...] = (
    "tyro",
    "wandb",
    "tensorboard",
    "envpool",
    "gym==0.23.1",
    "requires-python<3.11",
    "atari_wrappers",
    "FrameStack",
    "atari_cnn_lstm_categorical_agent",
    "huggingface_hub",
    "optuna",
    "boto3",
    "docker",
    "unsafe_torch_load_without_weights_only",
)

_REJECTED_SPEC_KEYS: frozenset[str] = frozenset(
    {
        "tyro",
        "wandb",
        "wandb_project_name",
        "wandb_entity",
        "track",
        "capture_video",
        "envpool",
        "env_id",
        "tensorboard",
        "hf_entity",
        "upload_model",
    }
)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _validate_positive_finite(name: str, value: Any) -> float:
    if not _is_real_number(value):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


def _validate_non_negative_finite(name: str, value: Any) -> float:
    if not _is_real_number(value):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return out


def _validate_finite(name: str, value: Any) -> float:
    if not _is_real_number(value):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_int(name: str, value: Any, *, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {out}")
    return out


def _to_numpy_float64(data: Any, *, name: str) -> np.ndarray:
    if isinstance(data, torch.Tensor):
        arr = data.detach().cpu().numpy()
    else:
        arr = np.asarray(data)
    if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.str_) or np.issubdtype(arr.dtype, np.object_):
        raise TypeError(f"{name} must be numeric, got dtype {arr.dtype}")
    return np.asarray(arr, dtype=np.float64)


def _to_flat_float64_tensor(data: Any, *, name: str) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        t = data.detach().to(device="cpu", dtype=torch.float64)
    else:
        arr = _to_numpy_float64(data, name=name)
        t = torch.from_numpy(arr.copy())
    return t.reshape(-1)


# --------------------------------------------------------------------------- #
# 1. CleanRL-style Orthogonal Initialization Helpers
# --------------------------------------------------------------------------- #
def orthogonal_init(
    layer: nn.Module,
    std: float = math.sqrt(2.0),
    bias_const: float = 0.0,
) -> nn.Module:
    """Apply CleanRL-style orthogonal weight init and constant bias init to *layer*.

    Supports standard weight-bearing layers (``nn.Linear``, ``nn.Conv2d``, etc.)
    as well as PyTorch recurrent modules (``nn.RNNBase``, ``nn.RNNCellBase`` such
    as ``nn.GRUCell`` or ``nn.LSTM``). Returns *layer* for inline chaining.
    """
    if not isinstance(layer, nn.Module):
        raise TypeError(f"layer must be an nn.Module, got {type(layer).__name__}")
    gain = _validate_positive_finite("std", std)
    bias_val = _validate_finite("bias_const", bias_const)

    weight = getattr(layer, "weight", None)
    if isinstance(weight, torch.Tensor):
        if weight.ndim < 2:
            raise ValueError(
                f"orthogonal_init requires >=2D weight tensor, got shape {tuple(weight.shape)}"
            )
        with torch.no_grad():
            nn.init.orthogonal_(weight, gain=gain)
            bias = getattr(layer, "bias", None)
            if isinstance(bias, torch.Tensor):
                nn.init.constant_(bias, bias_val)
            if not torch.isfinite(weight).all():
                raise FloatingPointError("non-finite weight after orthogonal_init")
            if isinstance(bias, torch.Tensor) and not torch.isfinite(bias).all():
                raise FloatingPointError("non-finite bias after orthogonal_init")
        return layer

    if isinstance(layer, (nn.RNNBase, nn.RNNCellBase)):
        count = 0
        with torch.no_grad():
            for pname, param in layer.named_parameters():
                if "bias" in pname:
                    nn.init.constant_(param, bias_val)
                    count += 1
                elif "weight" in pname:
                    nn.init.orthogonal_(param, gain=gain)
                    count += 1
                if not torch.isfinite(param).all():
                    raise FloatingPointError(f"non-finite recurrent parameter {pname!r}")
        if count == 0:
            raise TypeError(f"recurrent module {type(layer).__name__} has no weight/bias parameters")
        return layer

    raise TypeError(
        f"layer {type(layer).__name__} has neither .weight tensor nor RNN parameters"
    )


def _collect_weight_layers(module: nn.Module) -> list[nn.Module]:
    layers: list[nn.Module] = []
    for sub in module.modules():
        if isinstance(sub, (nn.RNNBase, nn.RNNCellBase)):
            continue
        w = getattr(sub, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim >= 2:
            layers.append(sub)
    return layers


def _collect_recurrent_layers(module: nn.Module) -> list[nn.Module]:
    return [sub for sub in module.modules() if isinstance(sub, (nn.RNNBase, nn.RNNCellBase))]


def _init_head_module(
    head: nn.Module,
    *,
    output_std: float,
    hidden_std: float,
    bias_const: float,
) -> int:
    layers = _collect_weight_layers(head)
    if not layers:
        raise TypeError(f"head module {type(head).__name__} contains no weight-bearing layers")
    for hidden_layer in layers[:-1]:
        orthogonal_init(hidden_layer, std=hidden_std, bias_const=bias_const)
    orthogonal_init(layers[-1], std=output_std, bias_const=bias_const)
    return len(layers)


def init_actor_critic_heads(
    policy_head: nn.Module | None = None,
    value_head: nn.Module | None = None,
    *,
    encoder: nn.Module | None = None,
    recurrent: nn.Module | None = None,
    model: nn.Module | None = None,
    hidden_std: float = math.sqrt(2.0),
    recurrent_std: float = 1.0,
    policy_std: float = 0.01,
    value_std: float = 1.0,
    bias_const: float = 0.0,
) -> dict[str, int]:
    """Initialize actor/critic heads (and optional encoder/recurrent core) orthogonally.

    Follows CleanRL's PPO scaling convention:
      - hidden encoder/backbone layers: ``std = sqrt(2)``
      - recurrent cells/layers (e.g. ``GRUCell``, ``LSTM``): ``std = 1.0``
      - final policy/actor output head: ``std = 0.01``
      - final value/critic output head: ``std = 1.0``

    Supports either explicit heads/submodules or an actor-critic container
    (such as MNEMOS's ``DoomPolicyNetwork``) via ``model=...`` or single
    positional argument.
    """
    h_std = _validate_positive_finite("hidden_std", hidden_std)
    r_std = _validate_positive_finite("recurrent_std", recurrent_std)
    p_std = _validate_positive_finite("policy_std", policy_std)
    v_std = _validate_positive_finite("value_std", value_std)
    b_val = _validate_finite("bias_const", bias_const)

    # Allow passing a full actor-critic model (e.g. DoomPolicyNetwork) positionally.
    if (
        model is None
        and value_head is None
        and policy_head is not None
        and (hasattr(policy_head, "policy_head") or hasattr(policy_head, "actor"))
        and (hasattr(policy_head, "value_head") or hasattr(policy_head, "critic"))
    ):
        model = policy_head
        policy_head = None

    if model is not None:
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be an nn.Module, got {type(model).__name__}")
        if encoder is None:
            encoder = getattr(model, "encoder", None) or getattr(model, "network", None)
        if recurrent is None:
            recurrent = (
                getattr(model, "gru", None)
                or getattr(model, "lstm", None)
                or getattr(model, "recurrent", None)
            )
        if policy_head is None:
            policy_head = (
                getattr(model, "policy_head", None)
                or getattr(model, "actor", None)
                or getattr(model, "actor_mean", None)
            )
        if value_head is None:
            value_head = getattr(model, "value_head", None) or getattr(model, "critic", None)

    if policy_head is None and value_head is None and encoder is None and recurrent is None:
        raise ValueError(
            "at least one of policy_head, value_head, encoder, recurrent, or model must be provided"
        )

    counts = {
        "encoder_layers": 0,
        "recurrent_layers": 0,
        "policy_layers": 0,
        "value_layers": 0,
    }

    if encoder is not None:
        enc_layers = _collect_weight_layers(encoder)
        if not enc_layers:
            raise TypeError(f"encoder {type(encoder).__name__} contains no weight-bearing layers")
        for layer in enc_layers:
            orthogonal_init(layer, std=h_std, bias_const=b_val)
        counts["encoder_layers"] = len(enc_layers)

    if recurrent is not None:
        rec_layers = _collect_recurrent_layers(recurrent)
        if not rec_layers:
            raise TypeError(
                f"recurrent module {type(recurrent).__name__} contains no RNN/RNNCell layers"
            )
        for layer in rec_layers:
            orthogonal_init(layer, std=r_std, bias_const=b_val)
        counts["recurrent_layers"] = len(rec_layers)

    if policy_head is not None:
        counts["policy_layers"] = _init_head_module(
            policy_head, output_std=p_std, hidden_std=h_std, bias_const=b_val
        )

    if value_head is not None:
        counts["value_layers"] = _init_head_module(
            value_head, output_std=v_std, hidden_std=h_std, bias_const=b_val
        )

    counts["total_layers"] = (
        counts["encoder_layers"]
        + counts["recurrent_layers"]
        + counts["policy_layers"]
        + counts["value_layers"]
    )
    return counts


# --------------------------------------------------------------------------- #
# 2. CleanRL Zero-Variance-Safe Explained Variance Diagnostic
# --------------------------------------------------------------------------- #
def explained_variance(
    y_pred: torch.Tensor | np.ndarray | Sequence[float],
    y_true: torch.Tensor | np.ndarray | Sequence[float],
) -> float:
    """Compute CleanRL's zero-variance-safe explained variance: ``1 - Var(y - y_hat) / Var(y)``.

    Returns ``float('nan')`` when ``Var(y_true) == 0`` or when non-finite inputs
    are present (without raising divide-by-zero warnings).
    """
    pred = _to_numpy_float64(y_pred, name="y_pred").reshape(-1)
    true = _to_numpy_float64(y_true, name="y_true").reshape(-1)

    if pred.size == 0 or true.size == 0:
        raise ValueError("y_pred and y_true must be non-empty")
    if pred.size != true.size:
        raise ValueError(f"size mismatch between y_pred ({pred.size}) and y_true ({true.size})")

    if not (np.isfinite(pred).all() and np.isfinite(true).all()):
        return float("nan")

    var_y = float(np.var(true))
    if var_y == 0.0 or not math.isfinite(var_y):
        return float("nan")

    var_diff = float(np.var(true - pred))
    if not math.isfinite(var_diff):
        return float("nan")

    ev = 1.0 - var_diff / var_y
    return float(ev) if math.isfinite(ev) else float("nan")


# --------------------------------------------------------------------------- #
# 3. RunningMeanStd & NormalizeRewardRMS (Saveable, Hardened Statistics)
# --------------------------------------------------------------------------- #
class RunningMeanStd:
    """Numerically hardened Welford/Chan running mean and variance tracker.

    Supports both NumPy arrays and PyTorch tensors, enforces finite assertions,
    provides epsilon/clipping normalization guards, and exports ``state_dict``
    dictionaries compatible with ``torch.load(..., weights_only=True)`` as well
    as pure-builtin JSON/checkpoint metadata dicts.
    """

    def __init__(self, shape: tuple[int, ...] | int = (), epsilon: float = 1e-4) -> None:
        if isinstance(shape, (int, np.integer)) and not isinstance(shape, (bool, np.bool_)):
            shape_tuple = (int(shape),)
        elif isinstance(shape, (tuple, list)):
            shape_tuple = tuple(_validate_int("shape_dim", d, minimum=1) for d in shape)
        else:
            raise TypeError(f"shape must be int or tuple of ints, got {type(shape).__name__}")

        if any(d < 1 for d in shape_tuple):
            raise ValueError(f"all shape dimensions must be >= 1, got {shape_tuple}")

        self.shape: tuple[int, ...] = shape_tuple
        self.epsilon: float = _validate_positive_finite("epsilon", epsilon)
        self.mean: np.ndarray = np.zeros(self.shape, dtype=np.float64)
        self.var: np.ndarray = np.ones(self.shape, dtype=np.float64)
        self.count: float = float(self.epsilon)

    def _prepare_batch(self, x: Any, *, name: str) -> np.ndarray:
        arr = _to_numpy_float64(x, name=name)
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"non-finite value detected in {name}")

        if self.shape == ():
            if arr.size == 0:
                raise ValueError(f"{name} must not be empty")
            return arr.reshape(-1)

        if arr.shape == self.shape:
            return arr[np.newaxis, ...]

        n_dims = len(self.shape)
        if arr.ndim >= n_dims + 1 and arr.shape[-n_dims:] == self.shape:
            if arr.size == 0:
                raise ValueError(f"{name} must not be empty")
            return arr.reshape((-1, *self.shape))

        raise ValueError(
            f"expected {name} shape {self.shape} or (*, {', '.join(map(str, self.shape))}), "
            f"got {arr.shape}"
        )

    def update(self, x: torch.Tensor | np.ndarray | Sequence[float] | float) -> None:
        """Update running mean and variance with sample or batch *x*."""
        batch = self._prepare_batch(x, name="x")
        batch_count = float(batch.shape[0])
        batch_mean = np.mean(batch, axis=0, dtype=np.float64)
        batch_var = np.var(batch, axis=0, dtype=np.float64)
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(
        self,
        batch_mean: np.ndarray | float,
        batch_var: np.ndarray | float,
        batch_count: float,
    ) -> None:
        """Merge batch moments ``(mean, var, count)`` via Chan's parallel formula."""
        b_count = _validate_positive_finite("batch_count", batch_count)
        b_mean = _to_numpy_float64(batch_mean, name="batch_mean")
        b_var = _to_numpy_float64(batch_var, name="batch_var")
        if b_mean.shape != self.shape or b_var.shape != self.shape:
            raise ValueError(
                f"moment shapes must match {self.shape}, got mean={b_mean.shape}, var={b_var.shape}"
            )
        if not (np.isfinite(b_mean).all() and np.isfinite(b_var).all()):
            raise FloatingPointError("non-finite moments passed to RunningMeanStd")
        if np.any(b_var < 0.0):
            raise ValueError("batch_var must be >= 0")

        delta = b_mean - self.mean
        tot_count = self.count + b_count
        new_mean = self.mean + delta * (b_count / tot_count)
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + np.square(delta) * (self.count * b_count / tot_count)
        new_var = np.maximum(m2 / tot_count, 0.0)

        if not (
            math.isfinite(tot_count)
            and np.isfinite(new_mean).all()
            and np.isfinite(new_var).all()
        ):
            raise FloatingPointError("non-finite statistics produced in RunningMeanStd")

        self.mean = np.asarray(new_mean, dtype=np.float64)
        self.var = np.asarray(new_var, dtype=np.float64)
        self.count = float(tot_count)

    def std(self, eps: float = 1e-8) -> np.ndarray:
        """Return ``sqrt(var + eps)`` with finite/epsilon guard."""
        eps_val = _validate_positive_finite("eps", eps)
        return np.sqrt(np.maximum(self.var, 0.0) + eps_val)

    def normalize(
        self,
        x: torch.Tensor | np.ndarray | Sequence[float] | float,
        *,
        update: bool = False,
        eps: float = 1e-8,
        clip: float | None = 10.0,
        center: bool = True,
    ) -> torch.Tensor | np.ndarray:
        """Normalize *x* using running statistics with epsilon and optional clipping."""
        eps_val = _validate_positive_finite("eps", eps)
        clip_val = _validate_positive_finite("clip", clip) if clip is not None else None

        if isinstance(x, torch.Tensor):
            if not torch.isfinite(x).all():
                raise FloatingPointError("non-finite tensor passed to RunningMeanStd.normalize")
            if self.shape != ():
                n_dims = len(self.shape)
                if x.ndim < n_dims or tuple(x.shape[-n_dims:]) != self.shape:
                    raise ValueError(
                        f"expected tensor shape ending in {self.shape}, got {tuple(x.shape)}"
                    )
            elif x.numel() == 0:
                raise ValueError("cannot normalize empty tensor")

            if update:
                self.update(x)

            out_dtype = x.dtype if x.is_floating_point() else torch.float32
            mean_t = torch.as_tensor(self.mean, device=x.device, dtype=torch.float64)
            denom_t = torch.sqrt(
                torch.clamp(torch.as_tensor(self.var, device=x.device, dtype=torch.float64), min=0.0)
                + eps_val
            )
            x_f64 = x.to(dtype=torch.float64)
            normed = (x_f64 - mean_t) / denom_t if center else x_f64 / denom_t
            if clip_val is not None:
                normed = torch.clamp(normed, -clip_val, clip_val)
            if not torch.isfinite(normed).all():
                raise FloatingPointError("non-finite normalized tensor produced")
            return normed.to(dtype=out_dtype)

        arr = _to_numpy_float64(x, name="x")
        if not np.isfinite(arr).all():
            raise FloatingPointError("non-finite array passed to RunningMeanStd.normalize")
        if self.shape != ():
            n_dims = len(self.shape)
            if arr.ndim < n_dims or arr.shape[-n_dims:] != self.shape:
                raise ValueError(
                    f"expected array shape ending in {self.shape}, got {arr.shape}"
                )
        elif arr.size == 0:
            raise ValueError("cannot normalize empty array")

        if update:
            self.update(arr)

        denom = np.sqrt(np.maximum(self.var, 0.0) + eps_val)
        normed_np = (arr - self.mean) / denom if center else arr / denom
        if clip_val is not None:
            normed_np = np.clip(normed_np, -clip_val, clip_val)
        if not np.isfinite(normed_np).all():
            raise FloatingPointError("non-finite normalized array produced")
        return np.asarray(normed_np, dtype=np.float64)

    def state_dict(self) -> dict[str, Any]:
        """Return a ``weights_only=True``-safe PyTorch state dictionary."""
        return {
            "shape": list(self.shape),
            "epsilon": float(self.epsilon),
            "mean": torch.as_tensor(self.mean, dtype=torch.float64).clone(),
            "var": torch.as_tensor(self.var, dtype=torch.float64).clone(),
            "count": float(self.count),
        }

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return a pure-builtin JSON/``save_checkpoint(..., metadata=...)`` dictionary."""
        return {
            "shape": list(self.shape),
            "epsilon": float(self.epsilon),
            "mean": float(self.mean) if self.shape == () else self.mean.tolist(),
            "var": float(self.var) if self.shape == () else self.var.tolist(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore running statistics from ``state_dict()`` or ``to_metadata_dict()``."""
        if not isinstance(state, Mapping):
            raise TypeError(f"state must be a mapping, got {type(state).__name__}")
        for key in ("shape", "epsilon", "mean", "var", "count"):
            if key not in state:
                raise ValueError(f"RunningMeanStd state missing required key {key!r}")

        loaded_shape = tuple(_validate_int("shape_dim", d, minimum=1) for d in state["shape"])
        if loaded_shape != self.shape:
            raise ValueError(
                f"shape mismatch in RunningMeanStd.load_state_dict: expected {self.shape}, got {loaded_shape}"
            )
        eps_val = _validate_positive_finite("epsilon", state["epsilon"])
        count_val = _validate_positive_finite("count", state["count"])
        mean_arr = _to_numpy_float64(state["mean"], name="mean")
        var_arr = _to_numpy_float64(state["var"], name="var")

        if mean_arr.shape != self.shape or var_arr.shape != self.shape:
            raise ValueError(
                f"stat tensor shape mismatch: expected {self.shape}, "
                f"got mean={mean_arr.shape}, var={var_arr.shape}"
            )
        if not (np.isfinite(mean_arr).all() and np.isfinite(var_arr).all()):
            raise FloatingPointError("non-finite statistics in RunningMeanStd.load_state_dict")
        if np.any(var_arr < 0.0):
            raise ValueError("variance in RunningMeanStd.load_state_dict must be >= 0")

        self.epsilon = eps_val
        self.mean = np.array(mean_arr, dtype=np.float64, copy=True)
        self.var = np.array(var_arr, dtype=np.float64, copy=True)
        self.count = count_val


class NormalizeRewardRMS:
    """CleanRL/Gymnasium-style discounted-return variance reward normalizer.

    Tracks per-environment discounted cumulative returns ``R_t = gamma * R_{t-1} + r_t``
    into a :class:`RunningMeanStd` tracker, scales rewards by
    ``1 / sqrt(var(R) + epsilon)`` with optional symmetric clipping, resets
    accumulators on terminal transitions, and preserves full ``state_dict`` /
    metadata persistence.
    """

    def __init__(
        self,
        num_envs: int = 1,
        *,
        gamma: float = 0.99,
        epsilon: float = 1e-8,
        rms_epsilon: float = 1e-4,
        clip: float | None = 10.0,
    ) -> None:
        self.num_envs: int = _validate_int("num_envs", num_envs, minimum=1)
        gamma_val = _validate_non_negative_finite("gamma", gamma)
        if gamma_val > 1.0:
            raise ValueError(f"gamma must be in [0.0, 1.0], got {gamma_val}")
        self.gamma: float = gamma_val
        self.epsilon: float = _validate_positive_finite("epsilon", epsilon)
        self.clip: float | None = (
            _validate_positive_finite("clip", clip) if clip is not None else None
        )
        self.return_rms = RunningMeanStd(shape=(), epsilon=rms_epsilon)
        self.returns = np.zeros((self.num_envs,), dtype=np.float64)

    def reset(self, env_mask: Sequence[bool] | np.ndarray | torch.Tensor | None = None) -> None:
        """Reset discounted return accumulators for all or masked environments."""
        if env_mask is None:
            self.returns.fill(0.0)
            return
        if isinstance(env_mask, torch.Tensor):
            mask = env_mask.detach().cpu().numpy().astype(bool)
        else:
            mask = np.asarray(env_mask, dtype=bool)
        if mask.shape != (self.num_envs,):
            raise ValueError(
                f"env_mask must have shape {(self.num_envs,)}, got {mask.shape}"
            )
        self.returns[mask] = 0.0

    def _step_numpy(
        self,
        r_step: np.ndarray,
        d_step: np.ndarray | None,
        *,
        update: bool,
    ) -> np.ndarray:
        if update:
            new_returns = self.returns * self.gamma + r_step
            if not np.isfinite(new_returns).all():
                raise FloatingPointError("non-finite discounted return in NormalizeRewardRMS")
            self.returns = new_returns
            self.return_rms.update(self.returns)

        denom = math.sqrt(max(float(self.return_rms.var), 0.0) + self.epsilon)
        scaled = r_step / denom
        if self.clip is not None:
            scaled = np.clip(scaled, -self.clip, self.clip)
        if not np.isfinite(scaled).all():
            raise FloatingPointError("non-finite scaled reward in NormalizeRewardRMS")

        if update and d_step is not None:
            self.returns = np.where(d_step > 0.0, 0.0, self.returns)
        return scaled

    def normalize(
        self,
        rewards: torch.Tensor | np.ndarray | Sequence[float] | float,
        dones: torch.Tensor | np.ndarray | Sequence[bool | float] | bool | None = None,
        *,
        update: bool = True,
    ) -> torch.Tensor | np.ndarray:
        """Normalize scalar, ``(num_envs,)``, or ``(T, num_envs)`` rewards."""
        is_tensor = isinstance(rewards, torch.Tensor)
        if is_tensor and not torch.isfinite(rewards).all():
            raise FloatingPointError("non-finite rewards passed to NormalizeRewardRMS")

        r_np = _to_numpy_float64(rewards, name="rewards")
        if not np.isfinite(r_np).all():
            raise FloatingPointError("non-finite rewards passed to NormalizeRewardRMS")

        if dones is not None:
            if isinstance(dones, torch.Tensor):
                d_raw = dones.detach().cpu().numpy()
            else:
                d_raw = np.asarray(dones)
            if d_raw.dtype == np.bool_:
                d_np = d_raw.astype(np.float64)
            else:
                d_np = _to_numpy_float64(d_raw, name="dones")
                if not np.isfinite(d_np).all():
                    raise FloatingPointError("non-finite dones passed to NormalizeRewardRMS")
            if d_np.shape != r_np.shape:
                raise ValueError(
                    f"dones shape {d_np.shape} does not match rewards shape {r_np.shape}"
                )
        else:
            d_np = None

        orig_shape = r_np.shape
        if r_np.ndim == 0:
            if self.num_envs != 1:
                raise ValueError(
                    f"scalar reward only valid when num_envs==1, got num_envs={self.num_envs}"
                )
            r_1d = r_np.reshape(1)
            d_1d = d_np.reshape(1) if d_np is not None else None
            out_np = self._step_numpy(r_1d, d_1d, update=update).reshape(orig_shape)
        elif r_np.ndim == 1:
            if r_np.shape != (self.num_envs,):
                raise ValueError(
                    f"expected 1D rewards of shape {(self.num_envs,)}, got {r_np.shape}"
                )
            out_np = self._step_numpy(r_np, d_np, update=update)
        elif r_np.ndim == 2:
            if r_np.shape[1] != self.num_envs:
                raise ValueError(
                    f"expected 2D rewards of shape (T, {self.num_envs}), got {r_np.shape}"
                )
            out_np = np.empty_like(r_np, dtype=np.float64)
            for t in range(r_np.shape[0]):
                d_t = d_np[t] if d_np is not None else None
                out_np[t] = self._step_numpy(r_np[t], d_t, update=update)
        else:
            raise ValueError(
                f"rewards must be scalar, (num_envs,), or (T, num_envs), got shape {orig_shape}"
            )

        if is_tensor:
            out_dtype = rewards.dtype if rewards.is_floating_point() else torch.float32
            return torch.as_tensor(out_np, device=rewards.device, dtype=out_dtype)
        return np.asarray(out_np, dtype=np.float64)

    def __call__(
        self,
        rewards: torch.Tensor | np.ndarray | Sequence[float] | float,
        dones: torch.Tensor | np.ndarray | Sequence[bool | float] | bool | None = None,
        *,
        update: bool = True,
    ) -> torch.Tensor | np.ndarray:
        return self.normalize(rewards, dones, update=update)

    def state_dict(self) -> dict[str, Any]:
        """Return a ``weights_only=True``-safe PyTorch state dictionary."""
        return {
            "num_envs": int(self.num_envs),
            "gamma": float(self.gamma),
            "epsilon": float(self.epsilon),
            "clip": float(self.clip) if self.clip is not None else None,
            "returns": torch.as_tensor(self.returns, dtype=torch.float64).clone(),
            "return_rms": self.return_rms.state_dict(),
        }

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return a pure-builtin JSON/``save_checkpoint(..., metadata=...)`` dictionary."""
        return {
            "num_envs": int(self.num_envs),
            "gamma": float(self.gamma),
            "epsilon": float(self.epsilon),
            "clip": float(self.clip) if self.clip is not None else None,
            "returns": self.returns.tolist(),
            "return_rms": self.return_rms.to_metadata_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore normalizer state from ``state_dict()`` or ``to_metadata_dict()``."""
        if not isinstance(state, Mapping):
            raise TypeError(f"state must be a mapping, got {type(state).__name__}")
        for key in ("num_envs", "gamma", "epsilon", "clip", "returns", "return_rms"):
            if key not in state:
                raise ValueError(f"NormalizeRewardRMS state missing required key {key!r}")

        loaded_envs = _validate_int("num_envs", state["num_envs"], minimum=1)
        if loaded_envs != self.num_envs:
            raise ValueError(
                f"num_envs mismatch: expected {self.num_envs}, got {loaded_envs}"
            )
        gamma_val = _validate_non_negative_finite("gamma", state["gamma"])
        if gamma_val > 1.0:
            raise ValueError(f"gamma must be in [0.0, 1.0], got {gamma_val}")
        eps_val = _validate_positive_finite("epsilon", state["epsilon"])
        clip_val = (
            _validate_positive_finite("clip", state["clip"])
            if state["clip"] is not None
            else None
        )
        ret_arr = _to_numpy_float64(state["returns"], name="returns")
        if ret_arr.shape != (self.num_envs,):
            raise ValueError(
                f"returns shape mismatch: expected {(self.num_envs,)}, got {ret_arr.shape}"
            )
        if not np.isfinite(ret_arr).all():
            raise FloatingPointError("non-finite returns in NormalizeRewardRMS.load_state_dict")

        self.return_rms.load_state_dict(state["return_rms"])
        self.gamma = gamma_val
        self.epsilon = eps_val
        self.clip = clip_val
        self.returns = np.array(ret_arr, dtype=np.float64, copy=True)


# --------------------------------------------------------------------------- #
# 4. CleanRL PPO Diagnostics (Zero Changes to MNEMOS PPOTrainer)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def compute_ppo_diagnostics(
    logprobs: torch.Tensor | np.ndarray | Sequence[float],
    old_logprobs: torch.Tensor | np.ndarray | Sequence[float],
    advantages: torch.Tensor | np.ndarray | Sequence[float],
    values: torch.Tensor | np.ndarray | Sequence[float],
    returns: torch.Tensor | np.ndarray | Sequence[float],
    clip_coef: float = 0.2,
) -> dict[str, float | bool]:
    """Compute CleanRL PPO diagnostics without altering ``training.ppo.PPOTrainer``.

    Returns a dictionary containing:
      - ``approx_kl``: Schulman unbiased KL estimator ``mean((ratio - 1) - log_ratio)``
      - ``clipfrac``: fraction of samples with ``|ratio - 1| > clip_coef``
      - ``explained_variance``: CleanRL zero-variance-safe ``1 - Var(y - y_hat) / Var(y)``
      - ``advantage_std``: population standard deviation of advantages (``unbiased=False``)
      - ``all_finite``: ``True`` iff all inputs and computed numeric diagnostics are finite
        (a finite zero-variance ``returns`` input where ``explained_variance`` is ``nan``
        by definition still reports ``all_finite=True``).
    """
    clip_val = _validate_non_negative_finite("clip_coef", clip_coef)

    lp = _to_flat_float64_tensor(logprobs, name="logprobs")
    old_lp = _to_flat_float64_tensor(old_logprobs, name="old_logprobs")
    adv = _to_flat_float64_tensor(advantages, name="advantages")
    val = _to_flat_float64_tensor(values, name="values")
    ret = _to_flat_float64_tensor(returns, name="returns")

    for name, tensor in (
        ("logprobs", lp),
        ("old_logprobs", old_lp),
        ("advantages", adv),
        ("values", val),
        ("returns", ret),
    ):
        if tensor.numel() == 0:
            raise ValueError(f"{name} must be non-empty")

    if lp.numel() != old_lp.numel():
        raise ValueError(
            f"logprobs ({lp.numel()}) and old_logprobs ({old_lp.numel()}) size mismatch"
        )
    if val.numel() != ret.numel():
        raise ValueError(f"values ({val.numel()}) and returns ({ret.numel()}) size mismatch")

    inputs_finite = bool(
        torch.isfinite(lp).all().item()
        and torch.isfinite(old_lp).all().item()
        and torch.isfinite(adv).all().item()
        and torch.isfinite(val).all().item()
        and torch.isfinite(ret).all().item()
    )

    logratio = lp - old_lp
    ratio = torch.exp(logratio)
    approx_kl = float(((ratio - 1.0) - logratio).mean().item())
    clipfrac = float(((ratio - 1.0).abs() > clip_val).to(torch.float64).mean().item())
    ev = explained_variance(val, ret)
    adv_std = float(adv.std(unbiased=False).item())

    ret_var = float(ret.var(unbiased=False).item()) if inputs_finite else float("nan")
    outputs_finite = (
        bool(torch.isfinite(ratio).all().item())
        and math.isfinite(approx_kl)
        and math.isfinite(clipfrac)
        and math.isfinite(adv_std)
        and (math.isfinite(ev) or (inputs_finite and ret_var == 0.0))
    )

    return {
        "approx_kl": approx_kl,
        "clipfrac": clipfrac,
        "explained_variance": ev,
        "advantage_std": adv_std,
        "all_finite": bool(inputs_finite and outputs_finite),
    }


# --------------------------------------------------------------------------- #
# 5. ClippedExperimentSpec & Reproducible Seed Bundle Bridge
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ClippedExperimentSpec:
    """Validated PPO clipped-objective specification bridging CleanRL & MNEMOS."""

    exp_name: str = "mnemos_ppo_clipped"
    seed: int = 42
    deterministic: bool = True
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    update_epochs: int = 4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_steps: int = 128
    batch_size: int = 64
    num_envs: int = 1
    total_steps: int = 1_000_000
    target_kl: float | None = None
    norm_adv: bool = True
    clip_vloss: bool = False
    normalize_rewards: bool = False
    reward_clip: float = 10.0
    orthogonal_init: bool = False
    source_commit: str = CLEANRL_COMMIT_SHA

    def __post_init__(self) -> None:
        if not isinstance(self.exp_name, str) or not self.exp_name.strip():
            raise ValueError("exp_name must be a non-empty string")
        if any(sep in self.exp_name for sep in ("/", "\\", "\x00")):
            raise ValueError("exp_name must not contain path separators or null bytes")
        _validate_int("seed", self.seed, minimum=0, maximum=2**32 - 1)
        for bool_name in (
            "deterministic",
            "norm_adv",
            "clip_vloss",
            "normalize_rewards",
            "orthogonal_init",
        ):
            if not isinstance(getattr(self, bool_name), bool):
                raise TypeError(f"{bool_name} must be a bool")

        _validate_positive_finite("learning_rate", self.learning_rate)
        gamma_val = _validate_non_negative_finite("gamma", self.gamma)
        if gamma_val > 1.0:
            raise ValueError(f"gamma must be in [0.0, 1.0], got {gamma_val}")
        gae_val = _validate_non_negative_finite("gae_lambda", self.gae_lambda)
        if gae_val > 1.0:
            raise ValueError(f"gae_lambda must be in [0.0, 1.0], got {gae_val}")
        clip_val = _validate_positive_finite("clip_coef", self.clip_coef)
        if clip_val > 1.0:
            raise ValueError(f"clip_coef must be in (0.0, 1.0], got {clip_val}")
        _validate_int("update_epochs", self.update_epochs, minimum=1)
        _validate_non_negative_finite("ent_coef", self.ent_coef)
        _validate_non_negative_finite("vf_coef", self.vf_coef)
        _validate_positive_finite("max_grad_norm", self.max_grad_norm)
        _validate_int("rollout_steps", self.rollout_steps, minimum=1)
        _validate_int("batch_size", self.batch_size, minimum=1)
        _validate_int("num_envs", self.num_envs, minimum=1)
        _validate_int("total_steps", self.total_steps, minimum=1)
        if self.target_kl is not None:
            _validate_positive_finite("target_kl", self.target_kl)
        _validate_positive_finite("reward_clip", self.reward_clip)
        if (
            not isinstance(self.source_commit, str)
            or len(self.source_commit) < 7
            or any(c not in "0123456789abcdefABCDEF" for c in self.source_commit)
        ):
            raise ValueError(f"source_commit must be a valid git hex SHA, got {self.source_commit!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable dictionary."""
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        """Serialize specification to sorted formatted JSON."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClippedExperimentSpec:
        """Validate and construct from a dictionary, rejecting unknown or CleanRL-coupled keys."""
        if not isinstance(data, Mapping):
            raise TypeError(f"expected mapping for ClippedExperimentSpec, got {type(data).__name__}")
        keys = set(data.keys())
        rejected = keys & _REJECTED_SPEC_KEYS
        if rejected:
            raise ValueError(
                f"rejected CleanRL-coupled configuration key(s): {sorted(rejected)}"
            )
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        unknown = keys - valid_fields
        if unknown:
            raise ValueError(f"unknown ClippedExperimentSpec field(s): {sorted(unknown)}")
        return cls(**dict(data))

    @classmethod
    def from_json(cls, text: str) -> ClippedExperimentSpec:
        """Parse and strictly validate JSON text into :class:`ClippedExperimentSpec`."""
        if not isinstance(text, str):
            raise TypeError(f"expected JSON string, got {type(text).__name__}")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid ClippedExperimentSpec JSON: {exc}") from exc
        return cls.from_dict(parsed)

    def save_json(self, path: str | Path) -> Path:
        """Atomically write validated JSON specification to *path*."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        try:
            tmp.write_text(self.to_json(), encoding="utf-8")
            os.replace(tmp, p)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> ClippedExperimentSpec:
        """Load and validate a :class:`ClippedExperimentSpec` JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def to_training_config(self, agent: AgentConfig | None = None) -> TrainingConfig:
        """Convert spec fields into MNEMOS's immutable :class:`TrainingConfig`."""
        return TrainingConfig(
            agent=agent if agent is not None else AgentConfig(),
            learning_rate=float(self.learning_rate),
            max_grad_norm=float(self.max_grad_norm),
            gamma=float(self.gamma),
            gae_lambda=float(self.gae_lambda),
            ppo_clip=float(self.clip_coef),
            ppo_epochs=int(self.update_epochs),
            entropy_coeff=float(self.ent_coef),
            value_loss_coeff=float(self.vf_coef),
            rollout_steps=int(self.rollout_steps),
            batch_size=int(self.batch_size),
            num_envs=int(self.num_envs),
            seed=int(self.seed),
            total_steps=int(self.total_steps),
        )

    @classmethod
    def from_training_config(
        cls,
        cfg: TrainingConfig,
        **overrides: Any,
    ) -> ClippedExperimentSpec:
        """Construct a :class:`ClippedExperimentSpec` from a MNEMOS :class:`TrainingConfig`."""
        if not isinstance(cfg, TrainingConfig):
            raise TypeError(f"expected TrainingConfig, got {type(cfg).__name__}")
        base: dict[str, Any] = {
            "seed": cfg.seed,
            "learning_rate": cfg.learning_rate,
            "gamma": cfg.gamma,
            "gae_lambda": cfg.gae_lambda,
            "clip_coef": cfg.ppo_clip,
            "update_epochs": cfg.ppo_epochs,
            "ent_coef": cfg.entropy_coeff,
            "vf_coef": cfg.value_loss_coeff,
            "max_grad_norm": cfg.max_grad_norm,
            "rollout_steps": cfg.rollout_steps,
            "batch_size": cfg.batch_size,
            "num_envs": cfg.num_envs,
            "total_steps": cfg.total_steps,
        }
        base.update(overrides)
        return cls.from_dict(base)

    def to_checkpoint_metadata(
        self,
        *,
        seed_bundle: SeedBundle | Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build sanitized metadata compatible with ``training.checkpoint.save_checkpoint``."""
        meta: dict[str, Any] = {
            "cleanrl_commit": self.source_commit,
            "clipped_spec": self.to_dict(),
            "training_config": dataclasses.asdict(self.to_training_config()),
        }
        if seed_bundle is not None:
            if isinstance(seed_bundle, SeedBundle):
                meta["seed_bundle"] = seed_bundle.to_checkpoint_metadata()
            elif isinstance(seed_bundle, Mapping):
                meta["seed_bundle"] = dict(seed_bundle)
            else:
                raise TypeError(
                    f"seed_bundle must be SeedBundle or Mapping, got {type(seed_bundle).__name__}"
                )
        if extra is not None:
            meta.update(dict(extra))
        return meta


@dataclass
class SeedBundle:
    """Deterministic RNG bundle compatible with ``training.seed`` and ``training.checkpoint``."""

    seed: int
    deterministic: bool
    torch_generator: torch.Generator
    numpy_rng: np.random.Generator
    py_random: random.Random
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_checkpoint_metadata(self) -> dict[str, Any]:
        """Return pure-builtin metadata safe for ``training.checkpoint.save_checkpoint``."""
        return dict(self.metadata)

    def rng_state_dict(self) -> dict[str, Any]:
        """Return ``weights_only=True``-safe CPU RNG states for deterministic resume."""
        return {
            "seed": int(self.seed),
            "deterministic": bool(self.deterministic),
            "torch_cpu_rng_state": torch.get_rng_state().clone(),
            "torch_generator_state": self.torch_generator.get_state().clone(),
        }

    def load_rng_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore PyTorch CPU and generator RNG states from ``rng_state_dict()``."""
        if not isinstance(state, Mapping):
            raise TypeError(f"state must be a mapping, got {type(state).__name__}")
        for key in ("seed", "deterministic", "torch_cpu_rng_state", "torch_generator_state"):
            if key not in state:
                raise ValueError(f"SeedBundle state missing key {key!r}")
        cpu_state = state["torch_cpu_rng_state"]
        gen_state = state["torch_generator_state"]
        if not isinstance(cpu_state, torch.Tensor) or not isinstance(gen_state, torch.Tensor):
            raise TypeError("RNG states must be torch.Tensor instances")
        torch.set_rng_state(cpu_state.to(dtype=torch.uint8, device="cpu"))
        self.torch_generator.set_state(gen_state.to(dtype=torch.uint8, device="cpu"))


def reproducible_seed_bundle(
    seed: int,
    *,
    deterministic: bool = True,
) -> SeedBundle:
    """Apply ``training.seed.set_seed`` and return an isolated deterministic RNG bundle."""
    seed_val = _validate_int("seed", seed, minimum=0, maximum=2**32 - 1)
    if not isinstance(deterministic, bool):
        raise TypeError(f"deterministic must be a bool, got {type(deterministic).__name__}")

    set_seed(seed_val, deterministic=deterministic)
    torch_gen = torch.Generator(device="cpu").manual_seed(seed_val)
    np_rng = np.random.default_rng(seed_val)
    py_rng = random.Random(seed_val)

    meta = get_experiment_metadata(seed_val)
    meta["deterministic"] = deterministic
    meta["torch_deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
    meta["cleanrl_commit"] = CLEANRL_COMMIT_SHA

    return SeedBundle(
        seed=seed_val,
        deterministic=deterministic,
        torch_generator=torch_gen,
        numpy_rng=np_rng,
        py_random=py_rng,
        metadata=meta,
    )


__all__ = [
    "CLEANRL_COMMIT_SHA",
    "CLEANRL_COMMIT_SHORT",
    "REJECTED_CLEANRL_COMPONENTS",
    "orthogonal_init",
    "init_actor_critic_heads",
    "explained_variance",
    "RunningMeanStd",
    "NormalizeRewardRMS",
    "compute_ppo_diagnostics",
    "ClippedExperimentSpec",
    "SeedBundle",
    "reproducible_seed_bundle",
]
