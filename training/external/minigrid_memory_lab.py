"""MiniGrid non-violent partial-observability memory & progression research lab.

Compares a parameter-matched GRU recurrent policy against a memoryless MLP
baseline on MiniGrid partial-observability tasks using CPU-only PPO isolated
from MNEMOS's ``training/ppo.py`` and ``submission/``:

  - Memory generalization: ``MiniGrid-MemoryS7-v0`` -> held-out ``MiniGrid-MemoryS9-v0``
  - Key-door progression: ``MiniGrid-DoorKey-6x6-v0`` -> held-out
    ``MiniGrid-DoorKey-8x8-v0`` and ``MiniGrid-Unlock-v0``

All checkpoints are saved with SHA-256 sidecars via
``training.checkpoint.save_checkpoint`` and reloaded with ``weights_only=True``
before frozen evaluation.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import minigrid
import numpy as np
import torch
import torch.nn as nn
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX, STATE_TO_IDX
from minigrid.wrappers import FlatObsWrapper
from torch.distributions import Categorical

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.checkpoint import (
    inspect_checkpoint_safe,
    load_checkpoint,
    save_checkpoint,
    verify_checkpoint,
)

NUM_OBJECTS = len(OBJECT_TO_IDX)  # 11
NUM_COLORS = len(COLOR_TO_IDX)    # 6
NUM_STATES = len(STATE_TO_IDX)    # 3
CHANNELS_PER_TILE = NUM_OBJECTS + NUM_COLORS + NUM_STATES  # 20
DEFAULT_VIEW_SIZE = 7
COMPACT_IMAGE_DIM = DEFAULT_VIEW_SIZE * DEFAULT_VIEW_SIZE * CHANNELS_PER_TILE  # 980
NUM_DIRECTIONS = 4
COMPACT_OBS_DIM = COMPACT_IMAGE_DIM + NUM_DIRECTIONS  # 984
NUM_MINIGRID_ACTIONS = 7

REQUIRED_ENV_IDS: tuple[str, ...] = (
    "MiniGrid-MemoryS7-v0",
    "MiniGrid-MemoryS9-v0",
    "MiniGrid-MemoryS11-v0",
    "MiniGrid-MemoryS13-v0",
    "MiniGrid-DoorKey-5x5-v0",
    "MiniGrid-DoorKey-6x6-v0",
    "MiniGrid-DoorKey-8x8-v0",
    "MiniGrid-Unlock-v0",
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "training" / "experiments" / "external_research" / "minigrid"
EXTERNAL_MINIGRID_REPO = REPO_ROOT.parent / "_external_repos" / "Minigrid"


def _assert_cpu_device(device: str | torch.device) -> torch.device:
    """Enforce CPU-only execution so GPU resources remain uncontended."""
    dev = torch.device(device)
    if dev.type != "cpu":
        raise ValueError(f"minigrid_memory_lab enforces CPU-only execution, got {device!r}")
    return dev


def _set_cpu_seed(seed: int) -> None:
    """Pin Python, NumPy, and CPU Torch RNGs without touching CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal weight initialization with constant bias."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_directory_hashes(directory: Path) -> dict[str, str]:
    """Return sorted relative-path -> SHA-256 digests for all files in *directory*."""
    out: dict[str, str] = {}
    if not directory.is_dir():
        return out
    for p in sorted(directory.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            out[p.relative_to(directory).as_posix()] = _sha256_file(p)
    return out


def verify_registered_minigrid_envs(
    env_ids: tuple[str, ...] = REQUIRED_ENV_IDS,
) -> dict[str, Any]:
    """Verify required MiniGrid Gymnasium IDs are registered and instantiate cleanly."""
    registry_keys = set(gym.envs.registry.keys())
    checks: dict[str, dict[str, Any]] = {}
    for eid in env_ids:
        registered = eid in registry_keys
        info: dict[str, Any] = {"registered": registered}
        if registered:
            env = gym.make(eid)
            try:
                obs, _ = env.reset(seed=0)
                u = env.unwrapped
                info["width"] = int(u.width)
                info["height"] = int(u.height)
                info["max_steps"] = int(u.max_steps)
                info["image_shape"] = list(obs["image"].shape)
                info["action_space_n"] = int(env.action_space.n)
                info["mission"] = str(obs["mission"])
            finally:
                env.close()
        checks[eid] = info

    return {
        "minigrid_version": getattr(minigrid, "__version__", "unknown"),
        "gymnasium_version": getattr(gym, "__version__", "unknown"),
        "all_required_registered": all(v["registered"] for v in checks.values()),
        "envs": checks,
    }


def inspect_external_minigrid_provenance(
    repo_dir: Path = EXTERNAL_MINIGRID_REPO,
) -> dict[str, Any]:
    """Read-only inspection of the external Minigrid checkout SHA and license files."""
    if not repo_dir.is_dir():
        return {"available": False, "path": str(repo_dir)}

    commit_sha = "unknown"
    commit_short = "unknown"
    try:
        r = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            commit_sha = r.stdout.strip()
            commit_short = commit_sha[:12]
    except (OSError, subprocess.TimeoutExpired):
        pass

    lic_path = repo_dir / "LICENSE"
    pyproject_path = repo_dir / "pyproject.toml"
    lic_preview = ""
    if lic_path.is_file():
        lic_lines = lic_path.read_text(encoding="utf-8", errors="replace").splitlines()
        lic_preview = " | ".join(line.strip() for line in lic_lines[:3] if line.strip())

    pyproject_license = "unknown"
    if pyproject_path.is_file():
        for line in pyproject_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip().startswith("license"):
                pyproject_license = line.strip()
                break

    return {
        "available": True,
        "path": str(repo_dir),
        "commit_sha": commit_sha,
        "commit_short": commit_short,
        "license_file_header": lic_preview,
        "pyproject_license_line": pyproject_license,
    }


def encode_minigrid_obs(obs: dict[str, Any], view_size: int = DEFAULT_VIEW_SIZE) -> np.ndarray:
    """Encode MiniGrid partial observation dict into a compact 984-D float32 tensor.

    Layout: ``view_size * view_size * (11 object + 6 color + 3 state)`` followed
    by a 4-D agent-direction one-hot vector.
    """
    n_cells = view_size * view_size
    img = np.asarray(obs["image"], dtype=np.int64).reshape(n_cells, 3)
    obj_idx = np.clip(img[:, 0], 0, NUM_OBJECTS - 1)
    col_idx = np.clip(img[:, 1], 0, NUM_COLORS - 1)
    st_idx = np.clip(img[:, 2], 0, NUM_STATES - 1)

    grid_oh = np.zeros((n_cells, CHANNELS_PER_TILE), dtype=np.float32)
    rows = np.arange(n_cells)
    grid_oh[rows, obj_idx] = 1.0
    grid_oh[rows, NUM_OBJECTS + col_idx] = 1.0
    grid_oh[rows, NUM_OBJECTS + NUM_COLORS + st_idx] = 1.0

    out = np.zeros(n_cells * CHANNELS_PER_TILE + NUM_DIRECTIONS, dtype=np.float32)
    out[: n_cells * CHANNELS_PER_TILE] = grid_oh.ravel()
    direction = int(obs["direction"]) % NUM_DIRECTIONS
    out[n_cells * CHANNELS_PER_TILE + direction] = 1.0
    return out


class CompactMiniGridObsWrapper(gym.ObservationWrapper):
    """Compact egocentric one-hot grid + direction tensor wrapper for MiniGrid."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        img_shape = env.observation_space["image"].shape
        if len(img_shape) != 3 or img_shape[0] != img_shape[1]:
            raise ValueError(f"Expected square (V, V, 3) image space, got {img_shape}")
        self.view_size = int(img_shape[0])
        self.obs_dim = self.view_size * self.view_size * CHANNELS_PER_TILE + NUM_DIRECTIONS
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )

    def observation(self, obs: dict[str, Any]) -> np.ndarray:
        return encode_minigrid_obs(obs, view_size=self.view_size)


def compare_obs_wrappers(env_id: str = "MiniGrid-MemoryS7-v0", seed: int = 0) -> dict[str, Any]:
    """Compare compact egocentric tensor wrapper vs MiniGrid's FlatObsWrapper."""
    raw_env = gym.make(env_id)
    compact_env = CompactMiniGridObsWrapper(gym.make(env_id))
    flat_env = FlatObsWrapper(gym.make(env_id))
    try:
        raw_obs, _ = raw_env.reset(seed=seed)
        c_obs, _ = compact_env.reset(seed=seed)
        f_obs, _ = flat_env.reset(seed=seed)
        return {
            "env_id": env_id,
            "raw_image_shape": list(raw_obs["image"].shape),
            "compact_obs_dim": int(c_obs.shape[0]),
            "compact_obs_dtype": str(c_obs.dtype),
            "compact_active_bits": int(np.count_nonzero(c_obs)),
            "flat_obs_dim": int(f_obs.shape[0]),
            "flat_obs_dtype": str(f_obs.dtype),
            "flat_active_values": int(np.count_nonzero(f_obs)),
            "compression_ratio": round(float(f_obs.shape[0]) / float(c_obs.shape[0]), 2),
        }
    finally:
        raw_env.close()
        compact_env.close()
        flat_env.close()


class MiniGridGRUPolicy(nn.Module):
    """Recurrent GRU actor-critic policy for partial-observability MiniGrid tasks."""

    model_kind: str = "gru"

    def __init__(
        self,
        obs_dim: int = COMPACT_OBS_DIM,
        enc_dim: int = 96,
        hidden_dim: int = 64,
        num_actions: int = NUM_MINIGRID_ACTIONS,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.enc_dim = enc_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

        self.encoder = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, enc_dim)),
            nn.ReLU(),
        )
        self.gru = nn.GRUCell(enc_dim, hidden_dim)
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)

        self.policy_head = _layer_init(nn.Linear(hidden_dim, num_actions), std=0.01)
        self.value_head = _layer_init(nn.Linear(hidden_dim, 1), std=1.0)

    def initial_hidden(
        self, batch_size: int = 1, device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, dtype=torch.float32, device=device)

    def forward(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        single = obs.dim() == 1
        if single:
            obs = obs.unsqueeze(0)
        bsz = obs.size(0)
        if hidden is None:
            hidden = self.initial_hidden(bsz, obs.device)
        elif hidden.dim() == 1:
            hidden = hidden.unsqueeze(0)

        encoded = self.encoder(obs)
        next_hidden = self.gru(encoded, hidden)
        logits = self.policy_head(next_hidden)
        value = self.value_head(next_hidden).squeeze(-1)
        if single:
            return logits.squeeze(0), value.squeeze(0), next_hidden.squeeze(0)
        return logits, value, next_hidden

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        init_hidden: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll ``(T, B, obs_dim)`` with exact episode-boundary hidden resets."""
        t_len, b_sz, _ = obs_seq.shape
        enc_seq = self.encoder(obs_seq.reshape(t_len * b_sz, -1)).reshape(t_len, b_sz, -1)
        h = init_hidden
        h_list: list[torch.Tensor] = []
        for t in range(t_len):
            if t > 0:
                h = h * (1.0 - done_seq[t - 1]).unsqueeze(-1)
            h = self.gru(enc_seq[t], h)
            h_list.append(h)
        h_seq = torch.stack(h_list, dim=0)
        logits = self.policy_head(h_seq)
        values = self.value_head(h_seq).squeeze(-1)
        return logits, values

    def parameter_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


class MiniGridMemorylessPolicy(nn.Module):
    """Parameter-matched feedforward MLP baseline with zero temporal memory."""

    model_kind: str = "memoryless"

    def __init__(
        self,
        obs_dim: int = COMPACT_OBS_DIM,
        enc_dim: int = 96,
        mlp_hidden: int = 193,
        out_dim: int = 64,
        num_actions: int = NUM_MINIGRID_ACTIONS,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.enc_dim = enc_dim
        self.mlp_hidden = mlp_hidden
        self.hidden_dim = out_dim
        self.num_actions = num_actions

        self.encoder = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, enc_dim)),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            _layer_init(nn.Linear(enc_dim, mlp_hidden)),
            nn.ReLU(),
            _layer_init(nn.Linear(mlp_hidden, out_dim)),
            nn.ReLU(),
        )
        self.policy_head = _layer_init(nn.Linear(out_dim, num_actions), std=0.01)
        self.value_head = _layer_init(nn.Linear(out_dim, 1), std=1.0)

    def initial_hidden(
        self, batch_size: int = 1, device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, dtype=torch.float32, device=device)

    def forward(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del hidden  # Memoryless baseline strictly ignores prior hidden state.
        single = obs.dim() == 1
        if single:
            obs = obs.unsqueeze(0)
        feats = self.mlp(self.encoder(obs))
        logits = self.policy_head(feats)
        value = self.value_head(feats).squeeze(-1)
        dummy_hidden = torch.zeros(obs.size(0), self.hidden_dim, dtype=feats.dtype, device=feats.device)
        if single:
            return logits.squeeze(0), value.squeeze(0), dummy_hidden.squeeze(0)
        return logits, value, dummy_hidden

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        init_hidden: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del init_hidden, done_seq
        t_len, b_sz, _ = obs_seq.shape
        feats = self.mlp(self.encoder(obs_seq.reshape(t_len * b_sz, -1))).reshape(t_len, b_sz, -1)
        return self.policy_head(feats), self.value_head(feats).squeeze(-1)

    def parameter_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


def build_policy(model_kind: str, *, obs_dim: int = COMPACT_OBS_DIM) -> nn.Module:
    """Construct a MiniGrid GRU or parameter-matched memoryless MLP policy."""
    kind = model_kind.strip().lower()
    if kind == "gru":
        return MiniGridGRUPolicy(obs_dim=obs_dim)
    if kind in ("memoryless", "mlp"):
        return MiniGridMemorylessPolicy(obs_dim=obs_dim)
    raise ValueError(f"Unknown model_kind {model_kind!r}; expected 'gru' or 'memoryless'")


@dataclasses.dataclass(frozen=True)
class MiniGridPPOConfig:
    """Configuration for bounded CPU-only MiniGrid PPO training."""

    task: str = "memory"
    seed: int = 42
    num_envs: int = 16
    rollout_steps: int = 32
    total_updates: int = 210
    phase1_updates: int = 160
    ppo_epochs: int = 4
    minibatch_envs: int = 8
    lr: float = 7e-4
    phase2_lr: float = 4e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    entropy_coef: float = 0.01


def _reset_memory_start_x1(env: gym.Env) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample a MemoryEnv reset where the agent spawns at x=1 (cue visible at t=0)."""
    obs: np.ndarray | None = None
    info: dict[str, Any] = {}
    for _ in range(60):
        obs, info = env.reset()
        if int(env.unwrapped.agent_pos[0]) == 1:
            return obs, info
    assert obs is not None
    return obs, info


def _memory_cue_in_view(env: gym.Env) -> bool:
    """Fast integer check for whether the start-room cue is inside the agent's FOV."""
    u = env.unwrapped
    return bool(u.in_view(1, u.height // 2 - 1) and int(u.agent_pos[0]) <= 4)


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation and value targets."""
    t_len, n_envs = rewards.shape
    advantages = np.zeros((t_len, n_envs), dtype=np.float32)
    gae = np.zeros(n_envs, dtype=np.float32)
    for t in reversed(range(t_len)):
        next_val = last_value if t == t_len - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * not_done - values[t]
        gae = delta + gamma * gae_lambda * not_done * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def train_minigrid_ppo(
    *,
    model_kind: str,
    cfg: MiniGridPPOConfig,
    checkpoint_path: str | Path,
    device: str = "cpu",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a MiniGrid GRU or Memoryless MLP policy on CPU and save SHA-256 checkpoint."""
    dev = _assert_cpu_device(device)
    _set_cpu_seed(cfg.seed)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    task = cfg.task.lower()
    if task not in ("memory", "doorkey"):
        raise ValueError(f"Unsupported task {cfg.task!r}; expected 'memory' or 'doorkey'")

    train_env_id = "MiniGrid-MemoryS7-v0" if task == "memory" else "MiniGrid-DoorKey-6x6-v0"
    envs = [CompactMiniGridObsWrapper(gym.make(train_env_id)) for _ in range(cfg.num_envs)]
    model = build_policy(model_kind, obs_dim=COMPACT_OBS_DIM).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    obs_list: list[np.ndarray] = []
    for i, env in enumerate(envs):
        if task == "memory" and cfg.phase1_updates > 0:
            env.reset(seed=cfg.seed * 100 + i)
            o, _ = _reset_memory_start_x1(env)
        else:
            o, _ = env.reset(seed=cfg.seed * 100 + i)
        obs_list.append(o)
    obs_arr = np.stack(obs_list, axis=0)

    hidden = model.initial_hidden(cfg.num_envs, dev)
    saw_cue = [_memory_cue_in_view(e) if task == "memory" else False for e in envs]
    dk_picked = [False] * cfg.num_envs
    dk_opened = [False] * cfg.num_envs
    dk_visited: list[set[tuple[int, int]]] = [set() for _ in range(cfg.num_envs)]

    ep_raw_returns: list[float] = []
    ep_raw_wins: list[int] = []
    cur_raw_returns = np.zeros(cfg.num_envs, dtype=np.float32)

    t0 = time.perf_counter()
    try:
        for upd in range(cfg.total_updates):
            if task == "memory":
                in_phase1 = upd < cfg.phase1_updates
                if in_phase1:
                    ent_coef = cfg.entropy_coef
                    cue_bon = 0.0
                else:
                    if upd == cfg.phase1_updates:
                        for pg in optimizer.param_groups:
                            pg["lr"] = cfg.phase2_lr
                    p2_denom = max(1, cfg.total_updates - cfg.phase1_updates - 1)
                    p2 = (upd - cfg.phase1_updates) / p2_denom
                    ent_coef = 0.02 * (1.0 - 0.5 * p2)
                    cue_bon = 0.12 * max(0.0, 1.0 - max(0.0, p2 - 0.5) / 0.5)
            else:
                ent_coef = cfg.entropy_coef
                cue_bon = 0.0

            obs_buf = np.zeros((cfg.rollout_steps, cfg.num_envs, COMPACT_OBS_DIM), dtype=np.float32)
            act_buf = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.int64)
            logp_buf = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
            rew_buf = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
            done_buf = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
            val_buf = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
            init_h = hidden.detach().clone()

            model.eval()
            for t in range(cfg.rollout_steps):
                obs_buf[t] = obs_arr
                with torch.no_grad():
                    logits, values, hidden = model(torch.from_numpy(obs_arr), hidden)
                    dist = Categorical(logits=logits)
                    actions = dist.sample()
                    log_probs = dist.log_prob(actions)

                act_np = actions.numpy()
                act_buf[t] = act_np
                logp_buf[t] = log_probs.numpy()
                val_buf[t] = values.numpy()

                next_obs: list[np.ndarray] = []
                for i, env in enumerate(envs):
                    o, rew, term, trunc, _ = env.step(int(act_np[i]))
                    done = bool(term or trunc)
                    cur_raw_returns[i] += float(rew)
                    shaped_rew = float(rew)

                    if not done:
                        if task == "memory":
                            if cue_bon > 0.0 and not saw_cue[i] and _memory_cue_in_view(env):
                                saw_cue[i] = True
                                shaped_rew += cue_bon
                        else:
                            u = env.unwrapped
                            if u.carrying is not None and not dk_picked[i]:
                                dk_picked[i] = True
                                shaped_rew += 0.15
                            pos = (int(u.agent_pos[0]), int(u.agent_pos[1]))
                            if pos not in dk_visited[i]:
                                dk_visited[i].add(pos)
                                if len(dk_visited[i]) <= 24:
                                    shaped_rew += 0.01
                            if not dk_opened[i]:
                                for cell in u.grid.grid:
                                    if cell is not None and cell.type == "door" and cell.is_open:
                                        dk_opened[i] = True
                                        shaped_rew += 0.25
                                        break

                    rew_buf[t, i] = shaped_rew
                    done_buf[t, i] = float(done)

                    if done:
                        ep_raw_returns.append(float(cur_raw_returns[i]))
                        ep_raw_wins.append(1 if float(rew) > 0.0 else 0)
                        cur_raw_returns[i] = 0.0
                        if task == "memory" and (upd < cfg.phase1_updates or i < cfg.num_envs // 2):
                            o, _ = _reset_memory_start_x1(env)
                        else:
                            o, _ = env.reset()
                        hidden[i].zero_()
                        saw_cue[i] = _memory_cue_in_view(env) if task == "memory" else False
                        dk_picked[i] = False
                        dk_opened[i] = False
                        dk_visited[i] = set()
                    next_obs.append(o)
                obs_arr = np.stack(next_obs, axis=0)

            with torch.no_grad():
                _, last_val, _ = model(torch.from_numpy(obs_arr), hidden)

            adv_np, ret_np = _compute_gae(
                rew_buf,
                val_buf,
                done_buf,
                last_val.numpy(),
                cfg.gamma,
                cfg.gae_lambda,
            )
            adv_norm = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

            obs_t = torch.from_numpy(obs_buf)
            act_t = torch.from_numpy(act_buf)
            old_lp_t = torch.from_numpy(logp_buf)
            adv_t = torch.from_numpy(adv_norm)
            ret_t = torch.from_numpy(ret_np)
            done_t = torch.from_numpy(done_buf)

            model.train()
            last_entropy = 0.0
            for _ in range(cfg.ppo_epochs):
                perm = torch.randperm(cfg.num_envs)
                for start in range(0, cfg.num_envs, cfg.minibatch_envs):
                    mb = perm[start : start + cfg.minibatch_envs]
                    lg_seq, vl_seq = model.forward_sequence(obs_t[:, mb], init_h[mb], done_t[:, mb])
                    dist = Categorical(logits=lg_seq)
                    ratio = torch.exp(dist.log_prob(act_t[:, mb]) - old_lp_t[:, mb])
                    am = adv_t[:, mb]
                    p_loss = -torch.min(
                        ratio * am,
                        torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * am,
                    ).mean()
                    v_loss = 0.5 * (vl_seq - ret_t[:, mb]).pow(2).mean()
                    entropy = dist.entropy().mean()
                    loss = p_loss + cfg.value_coef * v_loss - ent_coef * entropy

                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite MiniGrid PPO loss: {float(loss)}")

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()
                    last_entropy = float(entropy.detach().cpu())

        train_seconds = round(time.perf_counter() - t0, 2)
    finally:
        for env in envs:
            env.close()
        torch.set_num_threads(prev_threads)

    total_steps = cfg.total_updates * cfg.num_envs * cfg.rollout_steps
    tail_wins = ep_raw_wins[-100:] if ep_raw_wins else []
    tail_rets = ep_raw_returns[-100:] if ep_raw_returns else []

    ckpt_path = Path(checkpoint_path)
    meta: dict[str, Any] = {
        "benchmark": "minigrid_external_research",
        "task": task,
        "train_env_id": train_env_id,
        "model_kind": model.model_kind,
        "parameter_count": model.parameter_count(),
        "obs_dim": COMPACT_OBS_DIM,
        "num_actions": NUM_MINIGRID_ACTIONS,
        "train_steps": total_steps,
        "train_seconds": train_seconds,
        "config": dataclasses.asdict(cfg),
    }
    if extra_metadata:
        meta.update(extra_metadata)

    sha256 = save_checkpoint(model, ckpt_path, metadata=meta)
    verify_checkpoint(ckpt_path)

    restored = build_policy(model_kind, obs_dim=COMPACT_OBS_DIM).to(dev)
    load_checkpoint(ckpt_path, restored, device=dev, verify=True)
    restored.eval()
    ckpt_info = inspect_checkpoint_safe(ckpt_path, verify_sidecar=True)

    return {
        "model_kind": model.model_kind,
        "parameter_count": model.parameter_count(),
        "train_env_id": train_env_id,
        "total_steps": total_steps,
        "train_seconds": train_seconds,
        "episodes_completed": len(ep_raw_wins),
        "tail100_win_rate": round(sum(tail_wins) / len(tail_wins), 4) if tail_wins else 0.0,
        "tail100_mean_return": round(sum(tail_rets) / len(tail_rets), 4) if tail_rets else 0.0,
        "final_entropy": round(last_entropy, 4),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256,
        "checkpoint_info": ckpt_info,
        "restored_model": restored,
    }


@torch.no_grad()
def evaluate_frozen_policy(
    model: nn.Module,
    env_id: str,
    seeds: list[int],
    *,
    deterministic: bool,
    policy_seed: int = 0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate a frozen model on an unmodified MiniGrid env (zero weight updates)."""
    dev = _assert_cpu_device(device)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model.eval()
    env = CompactMiniGridObsWrapper(gym.make(env_id))
    gen = torch.Generator(device=dev)
    gen.manual_seed(policy_seed)

    wins: list[int] = []
    returns: list[float] = []
    steps_list: list[int] = []
    x1_wins: list[int] = []
    xgt1_wins: list[int] = []
    all_finite = True

    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            start_x = int(env.unwrapped.agent_pos[0])
            hidden = model.initial_hidden(1, dev).squeeze(0)
            ep_ret = 0.0
            ep_steps = 0
            while True:
                x = torch.from_numpy(obs).to(dev)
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
                    probs = torch.softmax(logits, dim=-1)
                    action = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

                obs, rew, term, trunc, _ = env.step(action)
                ep_ret += float(rew)
                ep_steps += 1
                if term or trunc:
                    win = 1 if float(rew) > 0.0 else 0
                    wins.append(win)
                    returns.append(ep_ret)
                    steps_list.append(ep_steps)
                    if "Memory" in env_id:
                        if start_x == 1:
                            x1_wins.append(win)
                        else:
                            xgt1_wins.append(win)
                    break
    finally:
        env.close()
        torch.set_num_threads(prev_threads)

    n_eps = len(seeds)
    out: dict[str, Any] = {
        "env_id": env_id,
        "mode": "deterministic" if deterministic else "sampled",
        "episodes": n_eps,
        "wins": sum(wins),
        "success_rate": round(sum(wins) / n_eps, 4) if n_eps else 0.0,
        "mean_return": round(sum(returns) / n_eps, 4) if n_eps else 0.0,
        "mean_steps": round(sum(steps_list) / n_eps, 2) if n_eps else 0.0,
        "all_finite": all_finite,
    }
    if "Memory" in env_id:
        out["x1_episodes"] = len(x1_wins)
        out["x1_success_rate"] = round(sum(x1_wins) / len(x1_wins), 4) if x1_wins else None
        out["xgt1_episodes"] = len(xgt1_wins)
        out["xgt1_success_rate"] = round(sum(xgt1_wins) / len(xgt1_wins), 4) if xgt1_wins else None
    return out


def probe_doom_agent_reset_lifecycle(device: str = "cpu") -> dict[str, Any]:
    """Probe MNEMOS's ``submission.agent.DoomAgent`` reset lifecycle read-only."""
    _assert_cpu_device(device)
    submission_dir = REPO_ROOT / "submission"
    hashes_before = snapshot_directory_hashes(submission_dir)

    from submission.agent import DoomAgent
    from submission.config import AgentConfig

    cfg = AgentConfig()
    agent = DoomAgent(observation_space=None, action_space=None, device="cpu")

    def _dummy_obs(ray_val: float, health: float, hit_type: int) -> dict[str, Any]:
        return {
            "vitals": [health] + [0.0] * (cfg.vitals_dim - 1),
            "rays": {
                "distance": [ray_val] * cfg.ray_count,
                "hit_type": [hit_type] * cfg.ray_count,
            },
            "visible_entities": {
                "features": [[0.0] * cfg.entity_feature_dim for _ in range(cfg.entity_slots)],
                "entity_type": [0] * cfg.entity_slots,
                "mask": [0] * cfg.entity_slots,
            },
        }

    obs_a = _dummy_obs(0.25, 100.0, 1)
    obs_b = _dummy_obs(0.75, 80.0, 2)

    agent.reset()
    hidden_after_reset = agent.hidden is None

    act_a1 = agent.act(obs_a)
    h_after_a1 = agent.hidden.detach().clone()
    act_b_with_history = agent.act(obs_b)
    h_after_b_with_history = agent.hidden.detach().clone()

    agent.reset()
    hidden_after_second_reset = agent.hidden is None
    act_b_fresh = agent.act(obs_b)
    h_after_b_fresh = agent.hidden.detach().clone()

    # Replay [obs_a, obs_b] after reset to verify bit-exact determinism.
    agent.reset()
    act_a1_replay = agent.act(obs_a)
    h_after_a1_replay = agent.hidden.detach().clone()
    act_b_replay = agent.act(obs_b)
    h_after_b_replay = agent.hidden.detach().clone()

    hashes_after = snapshot_directory_hashes(submission_dir)
    history_max_diff = float((h_after_b_with_history - h_after_b_fresh).abs().max().item())
    replay_hidden_diff = float((h_after_b_with_history - h_after_b_replay).abs().max().item())
    replay_action_exact = bool(
        np.array_equal(act_a1, act_a1_replay) and np.array_equal(act_b_with_history, act_b_replay)
    )

    return {
        "agent_class": "submission.agent.DoomAgent",
        "device": "cpu",
        "weights_file_present": (submission_dir / "weights" / "agent.pt").is_file(),
        "action_shape": list(act_a1.shape),
        "action_dtype": str(act_a1.dtype),
        "hidden_shape": list(h_after_a1.shape),
        "hidden_cleared_on_reset": bool(hidden_after_reset and hidden_after_second_reset),
        "hidden_all_finite": bool(
            torch.isfinite(h_after_a1).all()
            and torch.isfinite(h_after_b_with_history).all()
            and torch.isfinite(h_after_b_fresh).all()
        ),
        "history_vs_reset_hidden_max_diff": round(history_max_diff, 6),
        "history_isolated_by_reset": history_max_diff > 1e-6,
        "deterministic_replay_after_reset": replay_action_exact and replay_hidden_diff == 0.0,
        "replay_hidden_max_diff": replay_hidden_diff,
        "submission_file_count": len(hashes_before),
        "submission_unmodified": hashes_before == hashes_after,
    }


def _reload_and_verify_evals(
    ckpt_path: Path,
    model_kind: str,
    eval_specs: list[tuple[str, list[int]]],
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Verify SHA-256 sidecar, reload weights_only=True, and evaluate det & samp."""
    verify_checkpoint(ckpt_path)
    model = build_policy(model_kind, obs_dim=COMPACT_OBS_DIM).to(device)
    ckpt = load_checkpoint(ckpt_path, model, device=device, verify=True)
    model.eval()

    results: dict[str, Any] = {}
    for env_id, seeds in eval_specs:
        results[env_id] = {
            "deterministic": evaluate_frozen_policy(
                model, env_id, seeds, deterministic=True, policy_seed=42, device=device
            ),
            "sampled": evaluate_frozen_policy(
                model, env_id, seeds, deterministic=False, policy_seed=42, device=device
            ),
        }

    return {
        "checkpoint_path": str(ckpt_path),
        "sha256_sidecar": str(ckpt_path.with_suffix(".pt.sha256")),
        "verified_sha256": _sha256_file(ckpt_path),
        "weights_only_metadata_keys": sorted((ckpt.get("metadata") or {}).keys()),
        "evaluations": results,
    }


def run_minigrid_research_suite(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    smoke: bool = False,
    seed: int = 101,
) -> dict[str, Any]:
    """Run full MiniGrid GRU vs Memoryless MLP research suite on CPU."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_suite_start = time.perf_counter()
    provenance = inspect_external_minigrid_provenance()
    registered = verify_registered_minigrid_envs()
    wrapper_cmp = compare_obs_wrappers("MiniGrid-MemoryS7-v0", seed=0)

    gru_probe = build_policy("gru")
    mlp_probe = build_policy("memoryless")
    p_gru = gru_probe.parameter_count()
    p_mlp = mlp_probe.parameter_count()
    param_parity_pct = round(abs(p_gru - p_mlp) / p_gru * 100.0, 4)

    if smoke:
        mem_cfg = MiniGridPPOConfig(
            task="memory",
            seed=seed,
            num_envs=4,
            rollout_steps=16,
            total_updates=4,
            phase1_updates=2,
            ppo_epochs=2,
            minibatch_envs=4,
        )
        dk_cfg = MiniGridPPOConfig(
            task="doorkey",
            seed=seed,
            num_envs=4,
            rollout_steps=16,
            total_updates=4,
            phase1_updates=0,
            ppo_epochs=2,
            minibatch_envs=4,
            entropy_coef=0.02,
        )
        mem_seeds = [1000 + i for i in range(6)]
        dk_seeds = [1000 + i for i in range(6)]
    else:
        mem_cfg = MiniGridPPOConfig(
            task="memory",
            seed=seed,
            num_envs=16,
            rollout_steps=32,
            total_updates=240,
            phase1_updates=160,
            ppo_epochs=4,
            minibatch_envs=8,
            lr=7e-4,
            phase2_lr=4e-4,
            entropy_coef=0.01,
        )
        dk_cfg = MiniGridPPOConfig(
            task="doorkey",
            seed=seed,
            num_envs=16,
            rollout_steps=64,
            total_updates=64,
            phase1_updates=0,
            ppo_epochs=3,
            minibatch_envs=8,
            lr=7e-4,
            entropy_coef=0.02,
        )
        mem_seeds = [1000 + i for i in range(100)]
        dk_seeds = [1000 + i for i in range(50)]

    # 1. Memory benchmark: MiniGrid-MemoryS7-v0 -> held-out MiniGrid-MemoryS9-v0
    mem_runs: dict[str, Any] = {}
    mem_ckpts = {
        "gru": out_dir / "gru_memory.pt",
        "memoryless": out_dir / "mlp_baseline.pt",
    }
    for kind, ckpt_path in mem_ckpts.items():
        train_res = train_minigrid_ppo(
            model_kind=kind,
            cfg=mem_cfg,
            checkpoint_path=ckpt_path,
            device="cpu",
            extra_metadata={"role": "primary_memory_benchmark", "minigrid_commit": provenance.get("commit_sha")},
        )
        eval_res = _reload_and_verify_evals(
            ckpt_path,
            kind,
            [
                ("MiniGrid-MemoryS7-v0", mem_seeds),
                ("MiniGrid-MemoryS9-v0", mem_seeds),
            ],
            device="cpu",
        )
        mem_runs[kind] = {
            "train": {k: v for k, v in train_res.items() if k != "restored_model"},
            "frozen_eval": eval_res,
        }

    # 2. Key-door progression: MiniGrid-DoorKey-6x6-v0 -> held-out DoorKey-8x8 & Unlock
    dk_runs: dict[str, Any] = {}
    dk_ckpts = {
        "gru": out_dir / "gru_doorkey.pt",
        "memoryless": out_dir / "mlp_doorkey.pt",
    }
    for kind, ckpt_path in dk_ckpts.items():
        train_res = train_minigrid_ppo(
            model_kind=kind,
            cfg=dk_cfg,
            checkpoint_path=ckpt_path,
            device="cpu",
            extra_metadata={"role": "doorkey_progression_benchmark", "minigrid_commit": provenance.get("commit_sha")},
        )
        eval_res = _reload_and_verify_evals(
            ckpt_path,
            kind,
            [
                ("MiniGrid-DoorKey-6x6-v0", dk_seeds),
                ("MiniGrid-DoorKey-8x8-v0", dk_seeds),
                ("MiniGrid-Unlock-v0", dk_seeds),
            ],
            device="cpu",
        )
        dk_runs[kind] = {
            "train": {k: v for k, v in train_res.items() if k != "restored_model"},
            "frozen_eval": eval_res,
        }

    doom_probe = probe_doom_agent_reset_lifecycle(device="cpu")
    total_seconds = round(time.perf_counter() - t_suite_start, 2)

    summary: dict[str, Any] = {
        "suite": "minigrid_external_research",
        "smoke": smoke,
        "device": "cpu",
        "seed": seed,
        "total_seconds": total_seconds,
        "minigrid_provenance": provenance,
        "registered_envs": registered,
        "wrapper_comparison": wrapper_cmp,
        "parameter_parity": {
            "gru_params": p_gru,
            "memoryless_params": p_mlp,
            "diff_pct": param_parity_pct,
        },
        "memory_benchmark": mem_runs,
        "doorkey_benchmark": dk_runs,
        "doom_agent_reset_probe": doom_probe,
    }

    results_path = out_dir / "minigrid_results.json"
    results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="MNEMOS MiniGrid CPU Memory & Generalization Lab")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--smoke", action="store_true", help="Run tiny smoke iteration")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    res = run_minigrid_research_suite(args.output_dir, smoke=args.smoke, seed=args.seed)
    print(f"Completed MiniGrid research suite in {res['total_seconds']}s (device={res['device']})")
    print(
        f"Params: GRU={res['parameter_parity']['gru_params']} vs "
        f"MLP={res['parameter_parity']['memoryless_params']} "
        f"({res['parameter_parity']['diff_pct']}% diff)"
    )
    for bench_name in ("memory_benchmark", "doorkey_benchmark"):
        print(f"=== {bench_name} ===")
        for kind in ("gru", "memoryless"):
            evals = res[bench_name][kind]["frozen_eval"]["evaluations"]
            for eid, modes in evals.items():
                det = modes["deterministic"]
                smp = modes["sampled"]
                print(
                    f"  {kind:10s} | {eid:24s} | "
                    f"det={det['wins']}/{det['episodes']} ({det['success_rate']:.2%}) | "
                    f"samp={smp['wins']}/{smp['episodes']} ({smp['success_rate']:.2%})"
                )


if __name__ == "__main__":
    main()
