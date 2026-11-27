"""Isolated MiniWorld 3D visual navigation & puzzle research lab.

Strictly non-violent visual navigation integration using Farama MiniWorld
(Apache-2.0) and a standalone compact ``MiniWorldCNNGRU`` actor-critic
architecture (separate from MNEMOS's ``submission/`` ``DoomPolicyNetwork``).

Designed to run inside ``_ext_research_venv`` (Python 3.13 + pyglet 1.5.31 +
MiniWorld 2.1.0 + CUDA PyTorch) without polluting MNEMOS's production venv or
submission weights.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

# Ensure MNEMOS root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.checkpoint import (
    inspect_checkpoint_safe,
    load_checkpoint,
    save_checkpoint,
    verify_checkpoint,
)
from training.hardware_monitor import HardwareMonitor, SafetyLimits
from training.logger import ExperimentLogger
from training.profiling import gpu_memory_snapshot, measure_time, reset_gpu_stats
from training.reporting import (
    format_summary_markdown,
    load_experiment_records,
    summarize_records,
)
from training.seed import get_experiment_metadata, set_seed

# Strictly non-violent 3D room, corridor, T-maze, and maze navigation tasks.
SEEN_TRAIN_ENVS: tuple[str, ...] = (
    "MiniWorld-OneRoom-v0",
    "MiniWorld-Hallway-v0",
    "MiniWorld-TMazeLeft-v0",
)

HELD_OUT_EVAL_ENVS: tuple[str, ...] = (
    "MiniWorld-TMaze-v0",
    "MiniWorld-FourRooms-v0",
    "MiniWorld-MazeS3-v0",
)

COMPATIBILITY_PROBE_ENVS: tuple[str, ...] = (
    "MiniWorld-OneRoom-v0",
    "MiniWorld-Hallway-v0",
    "MiniWorld-TMazeLeft-v0",
    "MiniWorld-TMaze-v0",
    "MiniWorld-FourRooms-v0",
    "MiniWorld-MazeS3-v0",
)

NON_VIOLENT_MINIWORLD_ENVS: frozenset[str] = frozenset(
    COMPATIBILITY_PROBE_ENVS
    + (
        "MiniWorld-OneRoomS6-v0",
        "MiniWorld-OneRoomS6Fast-v0",
        "MiniWorld-TMazeRight-v0",
        "MiniWorld-MazeS2-v0",
        "MiniWorld-MazeS3Fast-v0",
        "MiniWorld-ThreeRooms-v0",
        "MiniWorld-WallGap-v0",
    )
)

DEFAULT_OUTPUT_DIR = _REPO_ROOT / "training" / "experiments" / "external_research" / "miniworld"


def validate_nonviolent_miniworld_env(env_id: str) -> str:
    """Enforce that only allowlisted non-violent MiniWorld environments are used."""
    if env_id not in NON_VIOLENT_MINIWORLD_ENVS:
        raise ValueError(
            f"env_id {env_id!r} is outside the non-violent MiniWorld navigation allowlist"
        )
    return env_id


def close_miniworld_env(env: Any) -> None:
    """Safely close a MiniWorld env and its hidden pyglet shadow_window."""
    try:
        env.close()
    finally:
        unwrapped = getattr(env, "unwrapped", env)
        shadow = getattr(unwrapped, "shadow_window", None)
        if shadow is not None:
            try:
                shadow.close()
            except Exception:
                pass
            try:
                unwrapped.shadow_window = None
            except Exception:
                pass


class _MiniWorldEnvFactory:
    """Top-level picklable thunk for Windows ``spawn`` AsyncVectorEnv workers."""

    def __init__(self, env_id: str) -> None:
        self.env_id = validate_nonviolent_miniworld_env(env_id)

    def __call__(self) -> Any:
        import warnings as _w

        import gymnasium as gym
        import miniworld  # noqa: F401 - registers MiniWorld-* environments in worker

        # MiniWorld-TMaze* returns self.box.pos inside info dict; suppress harmless
        # Gymnasium PassiveEnvChecker shared-object warning in worker processes.
        _w.filterwarnings("ignore", message=".*infos returned by.*")
        env = gym.make(self.env_id)

        class _CloseShadowWrapper(gym.Wrapper):
            def close(self) -> None:
                close_miniworld_env(self.env)

        return _CloseShadowWrapper(env)


@dataclass(frozen=True)
class MiniWorldConfig:
    """Architecture and preprocessing configuration for ``MiniWorldCNNGRU``."""

    obs_height: int = 60
    obs_width: int = 80
    obs_channels: int = 3
    hidden_dim: int = 128
    num_actions: int = 3
    architecture: str = "MiniWorldCNNGRU-v1"


@dataclass(frozen=True)
class MiniWorldTrainConfig:
    """Bounded PPO training configuration for MiniWorld 3D navigation."""

    seed: int = 42
    num_envs: int = 8
    rollout_steps: int = 64
    num_updates: int = 64
    seq_len: int = 16
    batch_seqs: int = 8
    ppo_epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    entropy_coeff: float = 0.02
    value_loss_coeff: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.05
    shaping_coeff: float = 0.15
    wall_stall_penalty: float = 0.005
    use_async_vec: bool = True
    eval_workers: int = 8
    eval_episodes: int = 8
    held_out_episodes: int = 8
    max_train_seconds: float = 115.0


def preprocess_rgb(
    obs: np.ndarray | torch.Tensor,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Convert ``(H, W, 3)`` or ``(B, H, W, 3)`` RGB observation(s) to NCHW float32 ``[0, 1]``.

    Also accepts already-formatted ``(B, 3, H, W)`` float tensors.
    """
    if isinstance(obs, np.ndarray):
        arr = np.ascontiguousarray(obs)
        t = torch.from_numpy(arr)
    elif isinstance(obs, torch.Tensor):
        t = obs
    else:
        raise TypeError(f"unsupported obs type: {type(obs).__name__}")

    if t.dim() == 3:
        if t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif t.shape[0] == 3:
            t = t.unsqueeze(0)
        else:
            raise ValueError(f"expected 3D image with 3 channels, got shape {tuple(t.shape)}")
    elif t.dim() == 4:
        if t.shape[-1] == 3:
            t = t.permute(0, 3, 1, 2)
        elif t.shape[1] != 3:
            raise ValueError(f"expected 4D batch with 3 channels, got shape {tuple(t.shape)}")
    else:
        raise ValueError(f"expected 3D or 4D RGB tensor, got {t.dim()}D")

    if t.dtype == torch.uint8:
        out = t.to(device=device, dtype=torch.float32) / 255.0
    else:
        out = t.to(device=device, dtype=torch.float32)
        if out.numel() > 0 and float(out.max().detach().cpu()) > 1.5:
            out = out / 255.0
    if not torch.isfinite(out).all():
        raise ValueError("non-finite RGB pixels detected")
    return out


class MiniWorldCNNGRU(nn.Module):
    """Compact CNN + GRUCell visual navigation actor-critic (separate from DoomPolicyNetwork)."""

    def __init__(self, config: MiniWorldConfig | None = None) -> None:
        super().__init__()
        self.config = config or MiniWorldConfig()
        h = self.config.hidden_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(self.config.obs_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Max-pooling preserves distant red target box cues better than average pooling.
            nn.AdaptiveMaxPool2d((4, 5)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 5, h),
            nn.LayerNorm(h),
            nn.ReLU(),
        )
        self.gru = nn.GRUCell(h, h)
        self.policy_head = nn.Linear(h, self.config.num_actions)
        self.value_head = nn.Linear(h, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(mod.weight, gain=float(np.sqrt(2.0)))
                nn.init.zeros_(mod.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def init_hidden(
        self,
        batch_size: int = 1,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros((batch_size, self.config.hidden_dim), device=device, dtype=dtype)

    def forward(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward pass.

        Args:
            obs: ``(B, 3, H, W)`` or ``(3, H, W)`` float tensor in ``[0, 1]``
                 (or NHWC uint8/float normalized via :func:`preprocess_rgb`).
            hidden: ``(B, hidden_dim)`` or ``(hidden_dim,)`` or ``None``.

        Returns:
            ``(logits, value, next_hidden)`` with shapes ``(B, num_actions)``,
            ``(B, 1)``, ``(B, hidden_dim)`` (squeezed when input was unbatched).
        """
        single = obs.ndim == 3
        dev = obs.device if isinstance(obs, torch.Tensor) else self.policy_head.weight.device
        x = preprocess_rgb(obs, device=dev)
        batch_size = x.size(0)
        encoded = self.encoder(x)

        if hidden is None:
            h = self.init_hidden(batch_size, device=encoded.device, dtype=encoded.dtype)
        elif hidden.dim() == 1:
            if batch_size != 1:
                raise ValueError(f"1D hidden cannot be used with batch_size={batch_size}")
            h = hidden.unsqueeze(0).to(device=encoded.device, dtype=encoded.dtype)
        elif hidden.shape == (batch_size, self.config.hidden_dim):
            h = hidden.to(device=encoded.device, dtype=encoded.dtype)
        else:
            raise ValueError(
                f"expected hidden shape {(batch_size, self.config.hidden_dim)}, got {tuple(hidden.shape)}"
            )

        next_h = self.gru(encoded, h)
        logits = self.policy_head(next_h)
        value = self.value_head(next_h)
        if single:
            return logits.squeeze(0), value.squeeze(0), next_h.squeeze(0)
        return logits, value, next_h

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        init_hidden: torch.Tensor,
        dones_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll GRU over ``(T, B, 3, H, W)`` sequence chunks, zeroing hidden on ``dones_seq[t-1]``."""
        if obs_seq.dim() != 5:
            raise ValueError(f"expected 5D obs_seq (T, B, C, H, W), got {tuple(obs_seq.shape)}")
        t_len, b_sz = obs_seq.shape[:2]
        flat = obs_seq.reshape(t_len * b_sz, *obs_seq.shape[2:])
        encoded = self.encoder(flat).reshape(t_len, b_sz, self.config.hidden_dim)

        h = init_hidden
        h_states: list[torch.Tensor] = []
        for t in range(t_len):
            if t > 0 and dones_seq is not None:
                mask = (1.0 - dones_seq[t - 1]).unsqueeze(-1)
                h = h * mask
            h = self.gru(encoded[t], h)
            h_states.append(h)

        h_seq = torch.stack(h_states, dim=0).reshape(t_len * b_sz, self.config.hidden_dim)
        logits = self.policy_head(h_seq).reshape(t_len, b_sz, self.config.num_actions)
        values = self.value_head(h_seq).reshape(t_len, b_sz)
        return logits, values

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())


def compute_red_beacon_potential_batch(obs_batch: np.ndarray) -> np.ndarray:
    """Compute bounded ``[0, 1]`` egocentric visual red-target salience from RGB pixels ONLY.

    Zero privileged simulator state is accessed. Used solely for potential-based
    reward shaping during training (never during evaluation).
    """
    if obs_batch.ndim == 3:
        obs_batch = obs_batch[None, ...]
    rgb = obs_batch.astype(np.float32) * (1.0 / 255.0)
    redness = rgb[..., 0] - 0.5 * (rgb[..., 1] + rgb[..., 2])
    mask = (redness > 0.22).astype(np.float32)
    width = obs_batch.shape[2]
    wx = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    center_weight = np.exp(-2.5 * (wx ** 2))[None, None, :]
    centered_mean = (mask * center_weight).mean(axis=(1, 2))
    raw_mean = mask.mean(axis=(1, 2))
    return np.clip(centered_mean * 8.0 + raw_mean * 2.0, 0.0, 1.0).astype(np.float32)


def run_compatibility_benchmark(
    *,
    env_ids: tuple[str, ...] = COMPATIBILITY_PROBE_ENVS,
    benchmark_steps: int = 20,
    seed: int = 123,
) -> dict[str, Any]:
    """Verify MiniWorld + pyglet + Python 3.13 + Windows 11 compatibility and CPU/CUDA speed."""
    import gymnasium as gym
    import miniworld
    import pyglet

    env_reports: list[dict[str, Any]] = []
    warnings_summary: list[dict[str, str]] = []
    seen_warn_keys: set[tuple[str, str]] = set()

    for idx, env_id in enumerate(env_ids):
        validate_nonviolent_miniworld_env(env_id)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t0 = time.perf_counter()
            env = gym.make(env_id)
            obs, _ = env.reset(seed=seed + idx)
            reset_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            rng = np.random.default_rng(seed + idx)
            for s in range(benchmark_steps):
                act = int(rng.integers(0, env.action_space.n))
                obs, _, term, trunc, _ = env.step(act)
                if term or trunc:
                    obs, _ = env.reset(seed=seed + idx * 100 + s)
            step_ms = (time.perf_counter() - t1) * 1000.0 / benchmark_steps

            o_a, _ = env.reset(seed=999)
            o_b, _ = env.reset(seed=999)
            det_reset = bool(np.array_equal(o_a, o_b))
            max_steps = int(getattr(env.unwrapped, "max_episode_steps", 0))
            n_actions = int(env.action_space.n)
            obs_shape = list(obs.shape)
            obs_dtype = str(obs.dtype)
            close_miniworld_env(env)

        env_warns: list[str] = []
        for w in caught:
            key = (w.category.__name__, str(w.message))
            msg_clean = f"{key[0]}: {key[1]}"
            if msg_clean not in env_warns:
                env_warns.append(msg_clean)
            if key not in seen_warn_keys:
                seen_warn_keys.add(key)
                warnings_summary.append(
                    {"env_id": env_id, "category": key[0], "message": key[1]}
                )

        env_reports.append(
            {
                "env_id": env_id,
                "obs_shape": obs_shape,
                "obs_dtype": obs_dtype,
                "action_space": f"Discrete({n_actions})",
                "num_actions": n_actions,
                "max_episode_steps": max_steps,
                "reset_ms": round(reset_ms, 2),
                "step_ms": round(step_ms, 3),
                "steps_per_sec": round(1000.0 / max(step_ms, 1e-6), 1),
                "deterministic_reset": det_reset,
                "warnings": env_warns,
            }
        )

    # Benchmark CNN+GRU CPU vs CUDA forward inference and sequence backward speed.
    device_bench: dict[str, dict[str, float]] = {}
    cfg = MiniWorldConfig()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_name in devices:
        dev = torch.device(dev_name)
        net = MiniWorldCNNGRU(cfg).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        obs_b = torch.rand((8, 3, cfg.obs_height, cfg.obs_width), device=dev)
        h_b = net.init_hidden(8, device=dev)
        # Warmup
        for _ in range(5):
            with torch.no_grad():
                _, _, _ = net(obs_b, h_b)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(25):
            with torch.no_grad():
                _, _, h_b = net(obs_b, h_b)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

        obs_seq = torch.rand((32, 16, 3, cfg.obs_height, cfg.obs_width), device=dev)
        h_seq0 = net.init_hidden(16, device=dev)
        for _ in range(2):
            opt.zero_grad()
            lg, vs = net.forward_sequence(obs_seq, h_seq0)
            (lg.pow(2).mean() + vs.pow(2).mean()).backward()
            opt.step()
        if dev_name == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(10):
            opt.zero_grad()
            lg, vs = net.forward_sequence(obs_seq, h_seq0)
            (lg.pow(2).mean() + vs.pow(2).mean()).backward()
            opt.step()
        if dev_name == "cuda":
            torch.cuda.synchronize()
        seq_fwd_bwd_ms = (time.perf_counter() - t1) * 1000.0 / 10.0

        device_bench[dev_name] = {
            "infer_batch8_ms": round(infer_ms, 3),
            "seq_32x16_fwd_bwd_ms": round(seq_fwd_bwd_ms, 3),
        }

    # Check CPU vs CUDA single-step numeric parity if CUDA is present.
    cpu_cuda_max_diff: float | None = None
    if torch.cuda.is_available():
        torch.manual_seed(0)
        m_cpu = MiniWorldCNNGRU(cfg).to("cpu").eval()
        m_gpu = MiniWorldCNNGRU(cfg).to("cuda").eval()
        m_gpu.load_state_dict(m_cpu.state_dict())
        sample_u8 = np.random.default_rng(0).integers(
            0, 256, size=(4, cfg.obs_height, cfg.obs_width, 3), dtype=np.uint8
        )
        with torch.no_grad():
            l_c, v_c, h_c = m_cpu(preprocess_rgb(sample_u8, "cpu"), None)
            l_g, v_g, h_g = m_gpu(preprocess_rgb(sample_u8, "cuda"), None)
        cpu_cuda_max_diff = float(
            max(
                (l_c - l_g.cpu()).abs().max().item(),
                (v_c - v_g.cpu()).abs().max().item(),
                (h_c - h_g.cpu()).abs().max().item(),
            )
        )

    return {
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "pyglet": pyglet.version,
            "gymnasium": gym.__version__,
            "miniworld": miniworld.__version__,
        },
        "envs": env_reports,
        "warnings": warnings_summary,
        "tensor_benchmarks": device_bench,
        "cpu_cuda_max_abs_diff": cpu_cuda_max_diff,
    }


def _eval_env_modes_sequential(
    model: MiniWorldCNNGRU,
    env_id: str,
    *,
    dev: torch.device,
    seeds: list[int],
    modes: tuple[bool, ...],
    split_label: str,
    policy_label: str,
    sample_seed_base: int,
) -> tuple[dict[bool, dict[str, Any]], list[dict[str, Any]]]:
    import gymnasium as gym
    import miniworld  # noqa: F401

    validate_nonviolent_miniworld_env(env_id)
    env = gym.make(env_id)
    by_mode: dict[bool, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    try:
        for deterministic in modes:
            returns: list[float] = []
            successes: list[float] = []
            lengths: list[int] = []
            all_finite = True
            for ep_idx, ep_seed in enumerate(seeds):
                obs, _ = env.reset(seed=ep_seed)
                hidden = model.init_hidden(1, device=dev)
                gen = None
                if not deterministic:
                    gen = torch.Generator(device="cpu").manual_seed(sample_seed_base + ep_seed + ep_idx)

                ep_ret = 0.0
                ep_len = 0
                success = False
                while True:
                    x = preprocess_rgb(obs, device=dev)
                    with torch.no_grad():
                        logits, value, hidden = model(x, hidden)
                    if not (
                        torch.isfinite(logits).all()
                        and torch.isfinite(value).all()
                        and torch.isfinite(hidden).all()
                    ):
                        all_finite = False
                    if deterministic:
                        action = int(torch.argmax(logits, dim=-1).item())
                    else:
                        probs = torch.softmax(logits, dim=-1).cpu()
                        action = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

                    obs, reward, term, trunc, _ = env.step(action)
                    ep_ret += float(reward)
                    ep_len += 1
                    if term or trunc:
                        success = bool(term and float(reward) > 0.0)
                        break

                returns.append(ep_ret)
                successes.append(1.0 if success else 0.0)
                lengths.append(ep_len)
                records.append(
                    {
                        "split": split_label,
                        "policy": policy_label,
                        "mode": "deterministic" if deterministic else "sampled",
                        "env_id": env_id,
                        "seed": ep_seed,
                        "return": round(ep_ret, 6),
                        "success": 1.0 if success else 0.0,
                        "steps": ep_len,
                    }
                )
            by_mode[deterministic] = {
                "episodes": len(seeds),
                "mean_return": round(float(np.mean(returns)), 4),
                "success_rate": round(float(np.mean(successes)), 4),
                "mean_steps": round(float(np.mean(lengths)), 2),
                "all_finite": all_finite,
            }
    finally:
        close_miniworld_env(env)
    return by_mode, records


def _eval_env_specs_batched(
    model_specs: list[tuple[str, MiniWorldCNNGRU, tuple[bool, ...]]],
    env_id: str,
    *,
    dev: torch.device,
    seeds: list[int],
    split_label: str,
    eval_workers: int,
    sample_seed_base: int,
) -> tuple[dict[tuple[str, bool], dict[str, Any]], list[dict[str, Any]]]:
    import gymnasium as gym

    n_workers = min(len(seeds), max(1, eval_workers))
    validate_nonviolent_miniworld_env(env_id)
    vec = gym.vector.AsyncVectorEnv(
        [_MiniWorldEnvFactory(env_id) for _ in range(n_workers)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    out: dict[tuple[str, bool], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    try:
        for policy_label, model, modes in model_specs:
            model.eval()
            for deterministic in modes:
                returns: list[float] = []
                successes: list[float] = []
                lengths: list[int] = []
                all_finite = True

                for start in range(0, len(seeds), n_workers):
                    batch_seeds = seeds[start : start + n_workers]
                    k = len(batch_seeds)
                    reset_seeds = batch_seeds + [batch_seeds[-1]] * (n_workers - k)
                    obs, _ = vec.reset(seed=reset_seeds)
                    hidden = model.init_hidden(n_workers, device=dev)
                    gens = [
                        None
                        if deterministic
                        else torch.Generator(device="cpu").manual_seed(
                            sample_seed_base + s + (start + idx)
                        )
                        for idx, s in enumerate(batch_seeds)
                    ]
                    done_mask = np.zeros(n_workers, dtype=bool)
                    done_mask[k:] = True
                    ep_rets = np.zeros(n_workers, dtype=np.float64)
                    ep_succ = np.zeros(n_workers, dtype=np.float64)
                    ep_lens = np.zeros(n_workers, dtype=int)

                    while not done_mask.all():
                        x = preprocess_rgb(obs, device=dev)
                        with torch.no_grad():
                            logits, value, hidden = model(x, hidden)
                        if not (
                            torch.isfinite(logits).all()
                            and torch.isfinite(value).all()
                            and torch.isfinite(hidden).all()
                        ):
                            all_finite = False
                        if deterministic:
                            acts = torch.argmax(logits, dim=-1).cpu().numpy()
                        else:
                            probs = torch.softmax(logits, dim=-1).cpu()
                            acts = np.zeros(n_workers, dtype=np.int64)
                            for i in range(k):
                                if not done_mask[i]:
                                    acts[i] = int(
                                        torch.multinomial(
                                            probs[i], num_samples=1, generator=gens[i]
                                        ).item()
                                    )

                        obs, rews, terms, truncs, _ = vec.step(acts)
                        step_done = np.logical_or(terms, truncs)
                        for i in range(k):
                            if not done_mask[i]:
                                ep_rets[i] += float(rews[i])
                                ep_lens[i] += 1
                                if step_done[i]:
                                    ep_succ[i] = 1.0 if (terms[i] and float(rews[i]) > 0.0) else 0.0
                                    done_mask[i] = True

                    for i, ep_seed in enumerate(batch_seeds):
                        returns.append(float(ep_rets[i]))
                        successes.append(float(ep_succ[i]))
                        lengths.append(int(ep_lens[i]))
                        records.append(
                            {
                                "split": split_label,
                                "policy": policy_label,
                                "mode": "deterministic" if deterministic else "sampled",
                                "env_id": env_id,
                                "seed": ep_seed,
                                "return": round(float(ep_rets[i]), 6),
                                "success": float(ep_succ[i]),
                                "steps": int(ep_lens[i]),
                            }
                        )

                out[(policy_label, deterministic)] = {
                    "episodes": len(seeds),
                    "mean_return": round(float(np.mean(returns)), 4),
                    "success_rate": round(float(np.mean(successes)), 4),
                    "mean_steps": round(float(np.mean(lengths)), 2),
                    "all_finite": all_finite,
                }
    finally:
        vec.close()
    return out, records


def _eval_env_modes_batched(
    model: MiniWorldCNNGRU,
    env_id: str,
    *,
    dev: torch.device,
    seeds: list[int],
    modes: tuple[bool, ...],
    split_label: str,
    policy_label: str,
    eval_workers: int,
    sample_seed_base: int,
) -> tuple[dict[bool, dict[str, Any]], list[dict[str, Any]]]:
    n_workers = min(len(seeds), max(1, eval_workers))
    if n_workers <= 1:
        return _eval_env_modes_sequential(
            model, env_id, dev=dev, seeds=seeds, modes=modes,
            split_label=split_label, policy_label=policy_label,
            sample_seed_base=sample_seed_base,
        )
    out, records = _eval_env_specs_batched(
        [(policy_label, model, modes)],
        env_id,
        dev=dev,
        seeds=seeds,
        split_label=split_label,
        eval_workers=eval_workers,
        sample_seed_base=sample_seed_base,
    )
    return {m: out[(policy_label, m)] for m in modes}, records


def evaluate_frozen_task_pool(
    model_specs: list[tuple[str, MiniWorldCNNGRU, tuple[bool, ...]]],
    tasks: list[tuple[str, str, list[int]]],
    *,
    device: torch.device | str,
    use_async_eval: bool = True,
    sample_seed_base: int = 50_000,
) -> tuple[dict[tuple[str, str, bool], dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Evaluate models across all *(split_label, env_id, seeds)* inside ONE shared worker pool."""
    import gymnasium as gym

    dev = torch.device(device)
    combined: dict[tuple[str, str, bool], dict[str, dict[str, Any]]] = {
        (label, split_label, m): {}
        for label, _, modes in model_specs
        for m in modes
        for split_label, _, _ in tasks
    }
    all_records: list[dict[str, Any]] = []

    if not use_async_eval or len(tasks) < 2 or min(len(t[2]) for t in tasks) < 4:
        for split_label, env_id, seeds in tasks:
            sub, recs = evaluate_frozen_multi_model_suite(
                model_specs, (env_id,), device=dev, seeds=seeds,
                split_label=split_label, use_async_eval=False, eval_workers=1,
                sample_seed_base=sample_seed_base,
            )
            for (label, m), env_map in sub.items():
                combined[(label, split_label, m)].update(env_map)
            all_records.extend(recs)
        return combined, all_records

    n_slots = len(tasks)
    max_episodes = max(len(t[2]) for t in tasks)
    for _, env_id, _ in tasks:
        validate_nonviolent_miniworld_env(env_id)

    vec = gym.vector.AsyncVectorEnv(
        [_MiniWorldEnvFactory(env_id) for _, env_id, _ in tasks],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*infos returned by.*")
            for policy_label, model, modes in model_specs:
                model.eval()
                for deterministic in modes:
                    returns_per_slot: list[list[float]] = [[] for _ in range(n_slots)]
                    succ_per_slot: list[list[float]] = [[] for _ in range(n_slots)]
                    lens_per_slot: list[list[int]] = [[] for _ in range(n_slots)]
                    finite_per_slot = [True] * n_slots

                    for ep_idx in range(max_episodes):
                        active_slots = [j for j in range(n_slots) if ep_idx < len(tasks[j][2])]
                        reset_seeds = [
                            tasks[j][2][ep_idx] if ep_idx < len(tasks[j][2]) else tasks[j][2][-1]
                            for j in range(n_slots)
                        ]
                        obs, _ = vec.reset(seed=reset_seeds)
                        hidden = model.init_hidden(n_slots, device=dev)
                        gens = [
                            None
                            if (deterministic or ep_idx >= len(tasks[j][2]))
                            else torch.Generator(device="cpu").manual_seed(
                                sample_seed_base + tasks[j][2][ep_idx] + ep_idx
                            )
                            for j in range(n_slots)
                        ]
                        done_mask = np.array([ep_idx >= len(tasks[j][2]) for j in range(n_slots)], dtype=bool)
                        ep_rets = np.zeros(n_slots, dtype=np.float64)
                        ep_succ = np.zeros(n_slots, dtype=np.float64)
                        ep_lens = np.zeros(n_slots, dtype=int)

                        while not done_mask.all():
                            x = preprocess_rgb(obs, device=dev)
                            with torch.no_grad():
                                logits, value, hidden = model(x, hidden)
                            if not (
                                torch.isfinite(logits).all()
                                and torch.isfinite(value).all()
                                and torch.isfinite(hidden).all()
                            ):
                                for j in active_slots:
                                    finite_per_slot[j] = False
                            if deterministic:
                                acts = torch.argmax(logits, dim=-1).cpu().numpy()
                            else:
                                probs = torch.softmax(logits, dim=-1).cpu()
                                acts = np.zeros(n_slots, dtype=np.int64)
                                for j in active_slots:
                                    if not done_mask[j]:
                                        acts[j] = int(
                                            torch.multinomial(probs[j], num_samples=1, generator=gens[j]).item()
                                        )

                            obs, rews, terms, truncs, _ = vec.step(acts)
                            step_done = np.logical_or(terms, truncs)
                            for j in active_slots:
                                if not done_mask[j]:
                                    ep_rets[j] += float(rews[j])
                                    ep_lens[j] += 1
                                    if step_done[j]:
                                        ep_succ[j] = 1.0 if (terms[j] and float(rews[j]) > 0.0) else 0.0
                                        done_mask[j] = True

                        for j in active_slots:
                            split_label, env_id, seeds = tasks[j]
                            ep_seed = seeds[ep_idx]
                            returns_per_slot[j].append(float(ep_rets[j]))
                            succ_per_slot[j].append(float(ep_succ[j]))
                            lens_per_slot[j].append(int(ep_lens[j]))
                            all_records.append(
                                {
                                    "split": split_label,
                                    "policy": policy_label,
                                    "mode": "deterministic" if deterministic else "sampled",
                                    "env_id": env_id,
                                    "seed": ep_seed,
                                    "return": round(float(ep_rets[j]), 6),
                                    "success": float(ep_succ[j]),
                                    "steps": int(ep_lens[j]),
                                }
                            )

                    for j, (split_label, env_id, seeds) in enumerate(tasks):
                        combined[(policy_label, split_label, deterministic)][env_id] = {
                            "episodes": len(seeds),
                            "mean_return": round(float(np.mean(returns_per_slot[j])), 4),
                            "success_rate": round(float(np.mean(succ_per_slot[j])), 4),
                            "mean_steps": round(float(np.mean(lens_per_slot[j])), 2),
                            "all_finite": finite_per_slot[j],
                        }
    finally:
        vec.close()
    return combined, all_records


def evaluate_frozen_multi_model_suite(
    model_specs: list[tuple[str, MiniWorldCNNGRU, tuple[bool, ...]]],
    env_ids: tuple[str, ...],
    *,
    device: torch.device | str,
    seeds: list[int],
    split_label: str,
    use_async_eval: bool = True,
    eval_workers: int = 8,
    sample_seed_base: int = 50_000,
) -> tuple[dict[tuple[str, bool], dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Evaluate one or more frozen models sharing a single per-env worker pool."""
    dev = torch.device(device)
    combined: dict[tuple[str, bool], dict[str, dict[str, Any]]] = {
        (label, m): {} for label, _, modes in model_specs for m in modes
    }
    all_records: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*infos returned by.*")
        for env_id in env_ids:
            if use_async_eval and len(seeds) >= 4 and eval_workers > 1:
                out, recs = _eval_env_specs_batched(
                    model_specs, env_id, dev=dev, seeds=seeds,
                    split_label=split_label, eval_workers=eval_workers,
                    sample_seed_base=sample_seed_base,
                )
                for key, val in out.items():
                    combined[key][env_id] = val
                all_records.extend(recs)
            else:
                for label, model, modes in model_specs:
                    model.eval()
                    out_seq, recs = _eval_env_modes_sequential(
                        model, env_id, dev=dev, seeds=seeds, modes=modes,
                        split_label=split_label, policy_label=label,
                        sample_seed_base=sample_seed_base,
                    )
                    for m in modes:
                        combined[(label, m)][env_id] = out_seq[m]
                    all_records.extend(recs)
    return combined, all_records


def evaluate_frozen_suite(
    model: MiniWorldCNNGRU,
    env_ids: tuple[str, ...],
    *,
    device: torch.device | str,
    seeds: list[int],
    modes: tuple[bool, ...] = (True, False),
    split_label: str,
    policy_label: str,
    use_async_eval: bool = True,
    eval_workers: int = 5,
    sample_seed_base: int = 50_000,
) -> tuple[dict[bool, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Evaluate a frozen ``MiniWorldCNNGRU`` across *env_ids* and determinism modes."""
    dev = torch.device(device)
    model.eval()
    results_by_mode: dict[bool, dict[str, dict[str, Any]]] = {m: {} for m in modes}
    all_records: list[dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*infos returned by.*")
        for env_id in env_ids:
            if use_async_eval and len(seeds) >= 4 and eval_workers > 1:
                env_by_mode, recs = _eval_env_modes_batched(
                    model, env_id, dev=dev, seeds=seeds, modes=modes,
                    split_label=split_label, policy_label=policy_label,
                    eval_workers=eval_workers, sample_seed_base=sample_seed_base,
                )
            else:
                env_by_mode, recs = _eval_env_modes_sequential(
                    model, env_id, dev=dev, seeds=seeds, modes=modes,
                    split_label=split_label, policy_label=policy_label,
                    sample_seed_base=sample_seed_base,
                )
            for m in modes:
                results_by_mode[m][env_id] = env_by_mode[m]
            all_records.extend(recs)
    return results_by_mode, all_records


def evaluate_frozen_policy(
    model: MiniWorldCNNGRU,
    env_ids: tuple[str, ...],
    *,
    device: torch.device | str,
    seeds: list[int],
    deterministic: bool,
    split_label: str,
    policy_label: str,
    use_async_eval: bool = True,
    eval_workers: int = 5,
    sample_seed_base: int = 50_000,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a frozen ``MiniWorldCNNGRU`` using ``model.eval()`` & ``torch.no_grad()``."""
    by_mode, records = evaluate_frozen_suite(
        model,
        env_ids,
        device=device,
        seeds=seeds,
        modes=(deterministic,),
        split_label=split_label,
        policy_label=policy_label,
        use_async_eval=use_async_eval,
        eval_workers=eval_workers,
        sample_seed_base=sample_seed_base,
    )
    return by_mode[deterministic], records


def _build_train_env_roster(num_envs: int) -> list[str]:
    """Construct balanced multi-env roster over ``SEEN_TRAIN_ENVS``."""
    base_cycle = (
        "MiniWorld-OneRoom-v0",
        "MiniWorld-Hallway-v0",
        "MiniWorld-TMazeLeft-v0",
        "MiniWorld-TMazeLeft-v0",
        "MiniWorld-OneRoom-v0",
        "MiniWorld-TMazeLeft-v0",
        "MiniWorld-Hallway-v0",
        "MiniWorld-TMazeLeft-v0",
    )
    return [base_cycle[i % len(base_cycle)] for i in range(num_envs)]


def _create_vector_env(env_roster: list[str], use_async: bool) -> Any:
    import gymnasium as gym

    thunks = [_MiniWorldEnvFactory(eid) for eid in env_roster]
    if use_async and len(env_roster) > 1:
        return gym.vector.AsyncVectorEnv(
            thunks,
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
    return gym.vector.SyncVectorEnv(
        thunks,
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )


def _ppo_update_from_rollout(
    model: MiniWorldCNNGRU,
    optimizer: torch.optim.Optimizer,
    cfg: MiniWorldTrainConfig,
    obs_u8: torch.Tensor,
    hiddens: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    returns: torch.Tensor,
    norm_advantages: torch.Tensor,
    dones: torch.Tensor,
    *,
    device: torch.device,
    cpu_gen: torch.Generator,
) -> dict[str, float]:
    """Execute clipped recurrent PPO updates over ``(seq_len, batch_seqs)`` chunks."""
    t_steps, b_envs = obs_u8.shape[:2]
    seq_len = cfg.seq_len
    if t_steps % seq_len != 0:
        raise ValueError(f"rollout_steps ({t_steps}) must be divisible by seq_len ({seq_len})")

    # Convert uint8 -> float32 NCHW on target device once per PPO update.
    obs_gpu = (
        obs_u8.to(device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3) / 255.0
    )
    act_gpu = actions.to(device)
    old_lp_gpu = old_log_probs.to(device)
    ret_gpu = returns.to(device)
    adv_gpu = norm_advantages.to(device)
    done_gpu = dones.to(device)
    hid_gpu = hiddens.to(device)

    chunks_per_env = t_steps // seq_len
    pairs = [(c * seq_len, e) for e in range(b_envs) for c in range(chunks_per_env)]

    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    approx_kls: list[float] = []
    grad_norms: list[float] = []
    kl_early_stops = 0
    stop_early = False

    model.train()
    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(len(pairs), generator=cpu_gen).tolist()
        for start in range(0, len(pairs), cfg.batch_seqs):
            sel = [pairs[idx] for idx in perm[start : start + cfg.batch_seqs]]
            osq = torch.stack([obs_gpu[t0 : t0 + seq_len, e] for t0, e in sel], dim=1)
            asq = torch.stack([act_gpu[t0 : t0 + seq_len, e] for t0, e in sel], dim=1)
            olp = torch.stack([old_lp_gpu[t0 : t0 + seq_len, e] for t0, e in sel], dim=1)
            rsq = torch.stack([ret_gpu[t0 : t0 + seq_len, e] for t0, e in sel], dim=1)
            avq = torch.stack([adv_gpu[t0 : t0 + seq_len, e] for t0, e in sel], dim=1)
            dsq = torch.stack([done_gpu[t0 : t0 + seq_len, e] for t0, e in sel], dim=1)
            hc = torch.stack([hid_gpu[t0, e] for t0, e in sel], dim=0)

            logits, values = model.forward_sequence(osq, hc, dsq)
            dist = Categorical(logits=logits)
            new_lp = dist.log_prob(asq)
            entropy = dist.entropy().mean()

            log_ratio = torch.clamp(new_lp - olp, -10.0, 10.0)
            ratio = torch.exp(log_ratio)
            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()

            if cfg.target_kl > 0.0 and float(approx_kl.detach().cpu()) > cfg.target_kl:
                kl_early_stops += 1
                stop_early = True
                if not policy_losses:
                    policy_losses.append(0.0)
                    value_losses.append(0.0)
                    entropies.append(float(entropy.detach().cpu()))
                    approx_kls.append(float(approx_kl.detach().cpu()))
                    grad_norms.append(0.0)
                break

            surr1 = ratio * avq
            surr2 = torch.clamp(ratio, 1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip) * avq
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * (values - rsq).pow(2).mean()
            loss = policy_loss + cfg.value_loss_coeff * value_loss - cfg.entropy_coeff * entropy

            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite MiniWorld PPO loss: {float(loss)}")

            optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite MiniWorld grad_norm: {float(grad_norm)}")
            optimizer.step()

            policy_losses.append(float(policy_loss.detach().cpu()))
            value_losses.append(float(value_loss.detach().cpu()))
            entropies.append(float(entropy.detach().cpu()))
            approx_kls.append(float(approx_kl.detach().cpu()))
            grad_norms.append(float(grad_norm.detach().cpu()))

        if stop_early:
            break

    for param in model.parameters():
        if not torch.isfinite(param).all():
            raise FloatingPointError("non-finite parameter detected after MiniWorld PPO update")

    return {
        "policy_loss": sum(policy_losses) / len(policy_losses),
        "value_loss": sum(value_losses) / len(value_losses),
        "entropy": sum(entropies) / len(entropies),
        "approx_kl": sum(approx_kls) / len(approx_kls),
        "grad_norm": sum(grad_norms) / len(grad_norms),
        "kl_early_stops": float(kl_early_stops),
    }


def run_miniworld_experiment(
    *,
    output_dir: str | Path | None = None,
    train_cfg: MiniWorldTrainConfig | None = None,
    model_cfg: MiniWorldConfig | None = None,
    device: str | None = None,
    run_compat_bench: bool = True,
    compat_probe_envs: tuple[str, ...] = COMPATIBILITY_PROBE_ENVS,
    seen_eval_envs: tuple[str, ...] = SEEN_TRAIN_ENVS,
    held_out_eval_envs: tuple[str, ...] = HELD_OUT_EVAL_ENVS,
) -> dict[str, Any]:
    """Run bounded multi-env MiniWorld CUDA experiment with frozen checkpoint evaluation."""
    t_global_start = time.perf_counter()
    cfg = train_cfg or MiniWorldTrainConfig()
    m_cfg = model_cfg or MiniWorldConfig()
    dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(dev_str)

    out_path = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_path.mkdir(parents=True, exist_ok=True)
    baseline_ckpt = out_path / "miniworld_baseline.pt"
    trained_ckpt = out_path / "miniworld_trained.pt"

    set_seed(cfg.seed, deterministic=False)
    if dev.type == "cuda":
        reset_gpu_stats()

    compat_report = (
        run_compatibility_benchmark(env_ids=compat_probe_envs, seed=cfg.seed)
        if run_compat_bench
        else None
    )

    model = MiniWorldCNNGRU(m_cfg).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    meta = get_experiment_metadata(cfg.seed)
    meta.update(
        {
            "experiment": "miniworld_nonviolent_3d_ppo",
            "model_architecture": m_cfg.architecture,
            "parameter_count": model.parameter_count(),
            "parameter_bytes": model.parameter_bytes(),
            "device": dev_str,
            "seen_train_envs": list(SEEN_TRAIN_ENVS),
            "held_out_eval_envs": list(held_out_eval_envs),
            "train_cfg": asdict(cfg),
        }
    )

    # Disjoint unseen evaluation seeds vs training seeds (training uses cfg.seed + i).
    seen_eval_seeds = [1000 + i for i in range(cfg.eval_episodes)]
    held_out_seeds = [2000 + i for i in range(cfg.held_out_episodes)]

    baseline_digest = save_checkpoint(
        model,
        baseline_ckpt,
        metadata={"stage": "baseline_init", "seed": cfg.seed, "model_cfg": asdict(m_cfg)},
    )

    eval_tasks = [
        ("seen", eid, seen_eval_seeds) for eid in seen_eval_envs
    ] + [
        ("held_out", eid, held_out_seeds) for eid in held_out_eval_envs
    ]

    all_records: list[dict[str, Any]] = []
    t_eval_base0 = time.perf_counter()
    base_res, recs = evaluate_frozen_task_pool(
        [("baseline", model, (True, False))],
        eval_tasks,
        device=dev,
        use_async_eval=cfg.use_async_vec,
    )
    all_records.extend(recs)
    baseline_seen_det = base_res[("baseline", "seen", True)]
    baseline_seen_samp = base_res[("baseline", "seen", False)]
    baseline_held_det = base_res[("baseline", "held_out", True)]
    baseline_held_samp = base_res[("baseline", "held_out", False)]
    eval_baseline_s = round(time.perf_counter() - t_eval_base0, 2)

    env_roster = _build_train_env_roster(cfg.num_envs)
    vec = _create_vector_env(env_roster, use_async=cfg.use_async_vec)
    monitor = HardwareMonitor(SafetyLimits())
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(cfg.seed)

    b_envs = cfg.num_envs
    t_steps = cfg.rollout_steps
    obs_buf = torch.empty((t_steps, b_envs, m_cfg.obs_height, m_cfg.obs_width, 3), dtype=torch.uint8)
    h_buf = torch.empty((t_steps, b_envs, m_cfg.hidden_dim), dtype=torch.float32)
    act_buf = torch.empty((t_steps, b_envs), dtype=torch.long)
    logp_buf = torch.empty((t_steps, b_envs), dtype=torch.float32)
    rew_buf = torch.empty((t_steps, b_envs), dtype=torch.float32)
    done_buf = torch.empty((t_steps, b_envs), dtype=torch.float32)
    val_buf = torch.empty((t_steps, b_envs), dtype=torch.float32)

    completed_raw_returns: dict[str, list[float]] = {eid: [] for eid in set(env_roster)}
    completed_success: dict[str, list[float]] = {eid: [] for eid in set(env_roster)}
    history: list[dict[str, Any]] = []
    hw_warnings: list[str] = []
    stop_reason = "completed"
    total_env_steps = 0

    try:
        with warnings.catch_warnings(), measure_time() as train_timer, ExperimentLogger(
            out_path, "miniworld_train"
        ) as logger:
            warnings.filterwarnings("ignore", message=".*infos returned by.*")
            logger.save_metadata(meta)
            obs, _ = vec.reset(seed=[cfg.seed + i for i in range(b_envs)])
            potentials = compute_red_beacon_potential_batch(obs)
            hidden = model.init_hidden(b_envs, device=dev)
            ep_raw_ret = np.zeros(b_envs, dtype=np.float64)

            last_hw_snap: dict[str, float] = {"gpu_temp_c": 0.0, "vram_used_mb": 0.0}
            t_train_start = time.perf_counter()
            for update_idx in range(1, cfg.num_updates + 1):
                if (time.perf_counter() - t_train_start) >= cfg.max_train_seconds:
                    stop_reason = "train_wall_budget_reached"
                    break

                model.eval()
                for t in range(t_steps):
                    obs_u8_step = torch.from_numpy(np.ascontiguousarray(obs))
                    x_step = (
                        obs_u8_step.to(device=dev, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    )
                    with torch.no_grad():
                        logits, values, next_hidden = model(x_step, hidden)
                        dist = Categorical(logits=logits)
                        actions = dist.sample()
                        log_probs = dist.log_prob(actions)

                    obs_buf[t].copy_(obs_u8_step)
                    h_buf[t].copy_(hidden.cpu())
                    act_buf[t].copy_(actions.cpu())
                    logp_buf[t].copy_(log_probs.cpu())
                    val_buf[t].copy_(values.squeeze(-1).cpu())

                    actions_np = actions.cpu().numpy()
                    nxt_obs, raw_rewards, terms, truncs, infos = vec.step(actions_np)
                    dones = np.logical_or(terms, truncs)
                    total_env_steps += b_envs

                    shaped_r = np.empty(b_envs, dtype=np.float32)
                    next_pots = compute_red_beacon_potential_batch(nxt_obs)
                    has_final = "_final_obs" in infos and "final_obs" in infos
                    # Detect nose-against-wall stalls purely from egocentric RGB diff.
                    frame_diff = np.abs(
                        nxt_obs.astype(np.int16) - obs.astype(np.int16)
                    ).mean(axis=(1, 2, 3))

                    for i in range(b_envs):
                        r_raw = float(raw_rewards[i])
                        ep_raw_ret[i] += r_raw
                        if dones[i]:
                            eid = env_roster[i]
                            completed_raw_returns[eid].append(ep_raw_ret[i])
                            completed_success[eid].append(1.0 if (terms[i] and r_raw > 0.0) else 0.0)
                            ep_raw_ret[i] = 0.0

                            if terms[i] and r_raw > 0.0:
                                p_end = 1.0
                            elif has_final and infos["_final_obs"][i]:
                                p_end = float(
                                    compute_red_beacon_potential_batch(infos["final_obs"][i])[0]
                                )
                            else:
                                p_end = float(next_pots[i])
                            shaped_r[i] = r_raw + cfg.shaping_coeff * (cfg.gamma * p_end - potentials[i])
                            potentials[i] = next_pots[i]
                            next_hidden[i].zero_()
                        else:
                            stall_pen = (
                                -cfg.wall_stall_penalty
                                if (int(actions_np[i]) == 2 and float(frame_diff[i]) < 0.5)
                                else 0.0
                            )
                            shaped_r[i] = (
                                r_raw
                                + cfg.shaping_coeff * (cfg.gamma * next_pots[i] - potentials[i])
                                + stall_pen
                            )
                            potentials[i] = next_pots[i]

                    rew_buf[t].copy_(torch.from_numpy(shaped_r))
                    done_buf[t].copy_(torch.from_numpy(dones.astype(np.float32)))
                    obs = nxt_obs
                    hidden = next_hidden

                with torch.no_grad():
                    last_x = (
                        torch.from_numpy(np.ascontiguousarray(obs))
                        .to(device=dev, dtype=torch.float32)
                        .permute(0, 3, 1, 2)
                        / 255.0
                    )
                    _, last_val, _ = model(last_x, hidden)
                    last_val_cpu = last_val.squeeze(-1).cpu()

                adv_buf = torch.zeros_like(rew_buf)
                gae = torch.zeros(b_envs, dtype=torch.float32)
                for t in reversed(range(t_steps)):
                    nv = last_val_cpu if t == t_steps - 1 else val_buf[t + 1]
                    nt = 1.0 - done_buf[t]
                    delta = rew_buf[t] + cfg.gamma * nv * nt - val_buf[t]
                    gae = delta + cfg.gamma * cfg.gae_lambda * nt * gae
                    adv_buf[t] = gae
                ret_buf = adv_buf + val_buf
                norm_adv = (adv_buf - adv_buf.mean()) / adv_buf.std(unbiased=False).clamp_min(1e-8)

                ppo_stats = _ppo_update_from_rollout(
                    model,
                    optimizer,
                    cfg,
                    obs_buf,
                    h_buf,
                    act_buf,
                    logp_buf,
                    ret_buf,
                    norm_adv,
                    done_buf,
                    device=dev,
                    cpu_gen=cpu_gen,
                )

                if update_idx == 1 or update_idx % 5 == 0 or update_idx == cfg.num_updates:
                    hw_snap = monitor.sample()
                    last_hw_snap = hw_snap
                    warn = monitor.check_safety(hw_snap)
                    if warn:
                        hw_warnings.append(f"upd={update_idx}: {warn}")
                        stop_reason = "hardware_safety_limit"
                        break
                else:
                    hw_snap = last_hw_snap

                recent_all_succ = [
                    v for eid in completed_success for v in completed_success[eid][-20:]
                ]
                recent_all_ret = [
                    v for eid in completed_raw_returns for v in completed_raw_returns[eid][-20:]
                ]
                row = {
                    "update": update_idx,
                    "env_steps": total_env_steps,
                    "train_success_recent": round(
                        sum(recent_all_succ) / len(recent_all_succ), 4
                    )
                    if recent_all_succ
                    else 0.0,
                    "train_raw_return_recent": round(
                        sum(recent_all_ret) / len(recent_all_ret), 4
                    )
                    if recent_all_ret
                    else 0.0,
                    **{k: round(v, 6) for k, v in ppo_stats.items()},
                    "gpu_temp_c": hw_snap["gpu_temp_c"],
                    "vram_used_mb": hw_snap["vram_used_mb"],
                }
                logger.log(row)
                history.append(row)
    finally:
        vec.close()

    trained_digest = save_checkpoint(
        model,
        trained_ckpt,
        optimizer=optimizer,
        metadata={
            "stage": "trained",
            "seed": cfg.seed,
            "env_steps": total_env_steps,
            "model_cfg": asdict(m_cfg),
        },
    )
    verify_checkpoint(baseline_ckpt)
    verify_checkpoint(trained_ckpt)
    ckpt_inspect = {
        "baseline": inspect_checkpoint_safe(baseline_ckpt, verify_sidecar=True),
        "trained": inspect_checkpoint_safe(trained_ckpt, verify_sidecar=True),
    }

    restored_model = MiniWorldCNNGRU(m_cfg).to(dev)
    load_checkpoint(trained_ckpt, restored_model, device=dev, verify=True)
    restored_model.eval()
    model.eval()
    with torch.no_grad():
        probe_u8 = np.random.default_rng(cfg.seed).integers(
            0, 256, size=(4, m_cfg.obs_height, m_cfg.obs_width, 3), dtype=np.uint8
        )
        probe_x = preprocess_rgb(probe_u8, device=dev)
        l_orig, v_orig, h_orig = model(probe_x, None)
        l_rest, v_rest, h_rest = restored_model(probe_x, None)
        restored_logit_max_diff = float(
            max(
                (l_orig - l_rest).abs().max().item(),
                (v_orig - v_rest).abs().max().item(),
                (h_orig - h_rest).abs().max().item(),
            )
        )

    t_eval_tr0 = time.perf_counter()
    post_res, recs = evaluate_frozen_task_pool(
        [("trained", model, (True, False)), ("restored", restored_model, (True,))],
        eval_tasks,
        device=dev,
        use_async_eval=cfg.use_async_vec,
    )
    all_records.extend(r for r in recs if r["policy"] == "trained")
    trained_seen_det = post_res[("trained", "seen", True)]
    trained_seen_samp = post_res[("trained", "seen", False)]
    trained_held_det = post_res[("trained", "held_out", True)]
    trained_held_samp = post_res[("trained", "held_out", False)]
    restored_seen_det = post_res[("restored", "seen", True)]
    restored_held_det = post_res[("restored", "held_out", True)]
    eval_trained_s = round(time.perf_counter() - t_eval_tr0, 2)
    eval_restored_s = 0.0  # Shared task worker pool with trained evaluation.

    # Save per-episode JSONL and bootstrap CI summary using training.reporting.
    episodes_jsonl = out_path / "miniworld_eval_episodes.jsonl"
    episodes_jsonl.write_text(
        "\n".join(json.dumps(r) for r in all_records) + "\n",
        encoding="utf-8",
    )
    for rec in all_records:
        rec["group_key"] = f"{rec['policy']}|{rec['split']}|{rec['mode']}|{rec['env_id']}"
    loaded_recs = load_experiment_records(episodes_jsonl)
    for rec in loaded_recs:
        rec["group_key"] = f"{rec['policy']}|{rec['split']}|{rec['mode']}|{rec['env_id']}"
    ci_summary = summarize_records(
        loaded_recs,
        group_by="group_key",
        metrics=("success", "return", "steps"),
        n_resamples=1000,
        seed=cfg.seed,
    )
    summary_md_path = out_path / "miniworld_summary.md"
    summary_md_path.write_text(format_summary_markdown(ci_summary), encoding="utf-8")

    total_wall_s = round(time.perf_counter() - t_global_start, 2)
    results = {
        "experiment": "miniworld_nonviolent_3d_ppo",
        "non_violent_only": True,
        "status": stop_reason,
        "device": dev_str,
        "seed": cfg.seed,
        "total_env_steps": total_env_steps,
        "updates_completed": len(history),
        "train_elapsed_s": round(train_timer["elapsed_s"], 2),
        "eval_baseline_s": eval_baseline_s,
        "eval_trained_s": eval_trained_s,
        "eval_restored_s": eval_restored_s,
        "total_wall_s": total_wall_s,
        "steps_per_sec_train": round(
            total_env_steps / max(train_timer["elapsed_s"], 1e-6), 1
        ),
        "model": {
            "architecture": m_cfg.architecture,
            "config": asdict(m_cfg),
            "parameter_count": model.parameter_count(),
            "parameter_bytes": model.parameter_bytes(),
        },
        "train_config": asdict(cfg),
        "train_env_roster": env_roster,
        "seen_eval_seeds": seen_eval_seeds,
        "held_out_eval_seeds": held_out_seeds,
        "compatibility": compat_report,
        "evaluations": {
            "baseline": {
                "seen_deterministic": baseline_seen_det,
                "seen_sampled": baseline_seen_samp,
                "held_out_deterministic": baseline_held_det,
                "held_out_sampled": baseline_held_samp,
            },
            "trained_frozen": {
                "seen_deterministic": trained_seen_det,
                "seen_sampled": trained_seen_samp,
                "held_out_deterministic": trained_held_det,
                "held_out_sampled": trained_held_samp,
            },
            "restored_checkpoint_frozen": {
                "seen_deterministic": restored_seen_det,
                "held_out_deterministic": restored_held_det,
            },
        },
        "bootstrap_ci_summary": ci_summary,
        "checkpoints": {
            "baseline_path": str(baseline_ckpt),
            "baseline_sha256": baseline_digest,
            "trained_path": str(trained_ckpt),
            "trained_sha256": trained_digest,
            "restored_logit_max_diff": restored_logit_max_diff,
            "inspect": ckpt_inspect,
        },
        "hardware": {
            "gpu_memory": gpu_memory_snapshot(),
            "warnings": hw_warnings,
            "monitor_sample_final": monitor.sample(),
        },
        "artifacts": {
            "results_json": str(out_path / "miniworld_results.json"),
            "episodes_jsonl": str(episodes_jsonl),
            "summary_markdown": str(summary_md_path),
            "train_csv": str(out_path / "miniworld_train.csv"),
            "train_meta_json": str(out_path / "miniworld_train_meta.json"),
        },
        "last_train_update": history[-1] if history else None,
    }

    results_path = out_path / "miniworld_results.json"
    results_tmp = results_path.with_suffix(".json.tmp")
    results_tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    os.replace(results_tmp, results_path)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run bounded non-violent MiniWorld 3D CNN+GRU PPO experiment."
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--held-out-episodes", type=int, default=8)
    parser.add_argument("--max-train-seconds", type=float, default=115.0)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args(argv)

    tcfg = MiniWorldTrainConfig(
        seed=args.seed,
        num_envs=args.num_envs,
        num_updates=args.updates,
        eval_episodes=args.eval_episodes,
        held_out_episodes=args.held_out_episodes,
        max_train_seconds=args.max_train_seconds,
    )
    res = run_miniworld_experiment(
        output_dir=args.output_dir,
        train_cfg=tcfg,
        device=args.device,
    )
    print(
        f"MiniWorld run status={res['status']} | device={res['device']} | "
        f"steps={res['total_env_steps']} | train_s={res['train_elapsed_s']}s | "
        f"total_s={res['total_wall_s']}s | rate={res['steps_per_sec_train']} steps/s"
    )
    print("Trained Seen Det:", res["evaluations"]["trained_frozen"]["seen_deterministic"])
    print("Trained Seen Samp:", res["evaluations"]["trained_frozen"]["seen_sampled"])
    print("Trained Held-Out Det:", res["evaluations"]["trained_frozen"]["held_out_deterministic"])
    print("Trained Held-Out Samp:", res["evaluations"]["trained_frozen"]["held_out_sampled"])
    print("Trained SHA256:", res["checkpoints"]["trained_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
