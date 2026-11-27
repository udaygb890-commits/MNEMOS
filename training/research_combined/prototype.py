"""Isolated non-violent MNEMOS + defect-fixed KEYSTONE prototype research.

Combines MNEMOS's 1,041-dim sanitized sensor pipeline and GRU core with
defect-corrected variants of KEYSTONE's entity pooling and slot-memory ideas:
  1. Masked -inf max pooling (fixes zero-padding clamping negative features).
  2. Fixed orthogonal slot key prototypes (fixes K-slot symmetry collapse).

All research runs strictly inside monster-free ToyPuzzleEnv with independent
SHA-256 checkpoints under training/experiments/integrated_research/.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli

from submission.config import AgentConfig
from submission.preprocessing import preprocess_observation
from training.checkpoint import load_checkpoint, save_checkpoint
from training.seed import get_experiment_metadata, set_seed
from training.toy_puzzle_env import ToyPuzzleEnv


def masked_max_pool(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute max pooling across slots (B, S, D) without zero-padding corruption.

    Slots with ``mask == 0`` are filled with ``-inf`` before ``max(dim=1)`` when
    at least one slot is valid, and rows with zero valid slots return exact zeros.
    """
    m = (mask > 0.0).unsqueeze(-1)
    any_valid = m.any(dim=1, keepdim=True)
    masked = values.masked_fill(~m, float("-inf"))
    pooled = masked.max(dim=1).values
    zeros = torch.zeros_like(pooled)
    return torch.where(any_valid.squeeze(1), pooled, zeros)


@dataclass
class OrthogonalMemoryState:
    values: torch.Tensor  # (B, K, D)
    conf: torch.Tensor    # (B, K, 1)
    age: torch.Tensor     # (B, K, 1)


class OrthogonalSlotMemory(nn.Module):
    """Differentiable K-slot memory with fixed orthogonal key prototypes.

    Unlike symmetric zero-initialized slot stores (which receive identical gradients
    and collapse all K slots into duplicate averages), fixed orthogonal normalized
    slot keys ensure distinct evidence patterns route to specialized slots from t=0.
    """

    def __init__(self, key_in_dim: int, slots: int = 8, slot_dim: int = 32) -> None:
        super().__init__()
        self.K = int(slots)
        self.D = int(slot_dim)
        self.write_proj = nn.Linear(key_in_dim, self.D)
        self.read_proj = nn.Linear(key_in_dim, self.D)
        self.gate_proj = nn.Linear(key_in_dim + self.D, 1)

        # Orthogonal unit-norm slot keys break permutation symmetry deterministically.
        q_mat, _ = torch.linalg.qr(torch.randn(max(self.D, self.K), max(self.D, self.K)))
        slot_keys = F.normalize(q_mat[: self.K, : self.D], dim=-1)
        self.register_buffer("slot_keys", slot_keys)

    def initial(self, batch: int, device=None, dtype=torch.float32) -> OrthogonalMemoryState:
        return OrthogonalMemoryState(
            torch.zeros(batch, self.K, self.D, device=device, dtype=dtype),
            torch.zeros(batch, self.K, 1, device=device, dtype=dtype),
            torch.zeros(batch, self.K, 1, device=device, dtype=dtype),
        )

    def read(self, query_src: torch.Tensor, state: OrthogonalMemoryState) -> tuple[torch.Tensor, torch.Tensor]:
        q = F.normalize(self.read_proj(query_src), dim=-1)
        combined_keys = F.normalize(self.slot_keys.unsqueeze(0) + 0.5 * state.values, dim=-1)
        logits = torch.einsum("bd,bkd->bk", q, combined_keys) * math.sqrt(max(self.D, 1))
        logits = logits + 0.5 * state.conf.squeeze(-1) - 0.005 * state.age.squeeze(-1)
        w = torch.softmax(logits, dim=-1)
        ctx = torch.einsum("bk,bkd->bd", w, state.values)
        return ctx, w

    def write(self, hidden: torch.Tensor, state: OrthogonalMemoryState) -> OrthogonalMemoryState:
        cand = torch.tanh(self.write_proj(hidden))
        cand_norm = F.normalize(cand, dim=-1)
        combined_keys = F.normalize(self.slot_keys.unsqueeze(0) + 0.5 * state.values, dim=-1)
        # Encourage matching existing content OR filling low-confidence slots along distinct orthogonal keys
        aff = torch.einsum("bd,bkd->bk", cand_norm, combined_keys)
        novelty_bias = (1.0 - state.conf.squeeze(-1)) * torch.einsum("bd,kd->bk", cand_norm, self.slot_keys)
        w = torch.softmax((aff + novelty_bias) * 8.0, dim=-1)

        ctx, _ = self.read(hidden, state)
        gate = torch.sigmoid(self.gate_proj(torch.cat([hidden, ctx], dim=-1))).unsqueeze(-1)
        delta = w.unsqueeze(-1) * gate
        values = state.values + delta * (cand.unsqueeze(1) - state.values)
        conf = torch.clamp(state.conf * 0.99 + delta * (1.0 - state.conf), 0.0, 1.0)
        age = (state.age + 1.0) * (1.0 - w.unsqueeze(-1))
        return OrthogonalMemoryState(values, conf, age)


class IsolatedCombinedPolicyNet(nn.Module):
    """Non-violent MNEMOS + OrthogonalSlotMemory research network."""

    def __init__(self, config: AgentConfig | None = None, *, slots: int = 8, slot_dim: int = 32) -> None:
        super().__init__()
        self.config = config or AgentConfig()
        H = self.config.gru_hidden
        self.encoder = nn.Sequential(
            nn.Linear(self.config.sensor_input_dim, self.config.sensor_hidden),
            nn.ReLU(),
            nn.Linear(self.config.sensor_hidden, H),
            nn.ReLU(),
        )
        self.gru = nn.GRUCell(H, H)
        self.memory = OrthogonalSlotMemory(H, slots=slots, slot_dim=slot_dim)
        self.ctx_gate = nn.Sequential(nn.Linear(H + slot_dim, slot_dim), nn.Sigmoid())
        self.policy_head = nn.Linear(H + slot_dim, self.config.num_actions)
        self.value_head = nn.Linear(H + slot_dim, 1)

    def initial_state(self, batch: int = 1, device=None) -> tuple[torch.Tensor, OrthogonalMemoryState]:
        h = torch.zeros(batch, self.config.gru_hidden, device=device, dtype=torch.float32)
        mem = self.memory.initial(batch, device=device, dtype=torch.float32)
        return h, mem

    def forward_step(
        self,
        sensor_vec: torch.Tensor,
        state: tuple[torch.Tensor, OrthogonalMemoryState] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, OrthogonalMemoryState]]:
        if sensor_vec.dim() == 1:
            sensor_vec = sensor_vec.unsqueeze(0)
        if state is None:
            state = self.initial_state(sensor_vec.size(0), device=sensor_vec.device)
        h_prev, mem_prev = state
        enc = self.encoder(sensor_vec)
        h_next = self.gru(enc, h_prev)
        ctx, _ = self.memory.read(h_next, mem_prev)
        gated_ctx = ctx * self.ctx_gate(torch.cat([h_next, ctx], dim=-1))
        joined = torch.cat([h_next, gated_ctx], dim=-1)
        logits = self.policy_head(joined)
        value = self.value_head(joined).squeeze(-1)
        mem_next = self.memory.write(h_next, mem_prev)
        return logits, value, (h_next, mem_next)


def run_isolated_noncombat_research(
    out_dir: str | Path = "training/experiments/integrated_research",
    *,
    episodes: int = 20,
    seed: int = 42,
) -> dict:
    """Run an isolated non-violent synthetic verification and save independent artifacts."""
    set_seed(seed)
    root_out = Path(out_dir)
    root_out.mkdir(parents=True, exist_ok=True)

    cfg = AgentConfig()
    model = IsolatedCombinedPolicyNet(cfg, slots=8, slot_dim=32).eval()
    ckpt_path = root_out / "prototype_init.pt"
    digest = save_checkpoint(
        model,
        ckpt_path,
        metadata={
            "experiment": "isolated_combined_noncombat_prototype",
            "seed": seed,
            "env_meta": get_experiment_metadata(seed),
            "non_violent": True,
        },
    )
    reloaded = IsolatedCombinedPolicyNet(cfg, slots=8, slot_dim=32).eval()
    load_checkpoint(ckpt_path, reloaded, device="cpu", verify=True)

    env = ToyPuzzleEnv(mode="memory_branch_puzzle", episode_steps=60)
    exits = 0
    returns: list[float] = []
    slot_diversities: list[float] = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            state = reloaded.initial_state(1)
            ep_ret = 0.0
            for _ in range(env.episode_steps):
                x = preprocess_observation(obs, cfg, "cpu")
                with torch.no_grad():
                    logits, _, state = reloaded.forward_step(x, state)
                act = Bernoulli(logits=logits[0]).sample().cpu().numpy().astype(np.int8)
                act[6] = 0  # Non-combat research mask: ATTACK off
                act[8] = 0  # NEXT_WEAPON off
                obs, rew, term, trunc, info = env.step(act)
                ep_ret += float(rew)
                if term or trunc:
                    if info.get("exit_reached"):
                        exits += 1
                    break
            returns.append(ep_ret)
            vals = state[1].values[0]
            l2_spread = float((vals - vals.mean(dim=0, keepdim=True)).norm(dim=-1).mean().detach().item())
            slot_diversities.append(l2_spread)
    finally:
        env.close()

    summary = {
        "experiment": "isolated_combined_noncombat_prototype",
        "non_violent": True,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": digest,
        "parameter_count": sum(p.numel() for p in reloaded.parameters()),
        "episodes": episodes,
        "exit_rate_untrained_smoke": exits / max(1, episodes),
        "mean_return": float(np.mean(returns)),
        "mean_slot_l2_spread": float(np.mean(slot_diversities)),
    }
    (root_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_isolated_noncombat_research(), indent=2))
