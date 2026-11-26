"""On-policy recurrent rollout buffer with GAE(lambda) and sequence chunking."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch


class RolloutBuffer:
    """Fixed-horizon rollout storage for recurrent actor-critic (PPO)."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_dim: int,
        hidden_dim: int,
        action_dim: int,
    ) -> None:
        if num_steps < 1 or num_envs < 1:
            raise ValueError("num_steps and num_envs must be >= 1")
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim

        self.obs = torch.zeros((num_steps, num_envs, obs_dim), dtype=torch.float32)
        self.hiddens = torch.zeros((num_steps, num_envs, hidden_dim), dtype=torch.float32)
        self.actions = torch.zeros((num_steps, num_envs, action_dim), dtype=torch.float32)
        self.log_probs = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        self.rewards = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        self.dones = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        self.values = torch.zeros((num_steps, num_envs), dtype=torch.float32)

        self.advantages = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        self.returns = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        self._pos = 0

    def reset(self) -> None:
        self._pos = 0

    def add(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        reward: torch.Tensor | np.ndarray | float,
        done: torch.Tensor | np.ndarray | bool,
        value: torch.Tensor,
    ) -> None:
        if self._pos >= self.num_steps:
            raise IndexError("RolloutBuffer is full; call reset() before adding")
        t = self._pos
        self.obs[t].copy_(obs.detach().cpu())
        self.hiddens[t].copy_(hidden.detach().cpu())
        self.actions[t].copy_(action.detach().cpu())
        self.log_probs[t].copy_(log_prob.detach().cpu())
        self.rewards[t].copy_(torch.as_tensor(reward, dtype=torch.float32))
        self.dones[t].copy_(torch.as_tensor(done, dtype=torch.float32))
        self.values[t].copy_(value.detach().cpu().reshape(self.num_envs))
        self._pos += 1

    def compute_gae(
        self,
        last_value: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute Generalized Advantage Estimation and value targets."""
        if self._pos != self.num_steps:
            raise RuntimeError(f"expected {self.num_steps} steps before GAE, got {self._pos}")

        last_val = last_value.detach().cpu().reshape(self.num_envs)
        gae = torch.zeros(self.num_envs, dtype=torch.float32)

        for t in reversed(range(self.num_steps)):
            next_value = last_val if t == self.num_steps - 1 else self.values[t + 1]
            # self.dones[t] indicates whether step t transitioned to a terminal state.
            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae

        self.returns = self.advantages + self.values

    def iter_sequences(
        self,
        seq_len: int,
        batch_seqs: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Yield recurrent sequence chunks ``(seq_len, B, ...)`` on *device*."""
        if seq_len < 1 or self.num_steps % seq_len != 0:
            raise ValueError(f"num_steps ({self.num_steps}) must be divisible by seq_len ({seq_len})")

        chunks_per_env = self.num_steps // seq_len
        # Build list of (start_t, env_idx) pairs and shuffle cleanly.
        pairs: list[tuple[int, int]] = [
            (c * seq_len, e)
            for e in range(self.num_envs)
            for c in range(chunks_per_env)
        ]
        perm = torch.randperm(len(pairs), generator=generator).tolist()
        shuffled = [pairs[i] for i in perm]

        # Normalize advantages over the entire rollout once.
        adv_flat = self.advantages
        adv_mean = adv_flat.mean()
        adv_std = adv_flat.std(unbiased=False).clamp_min(1e-8)
        norm_adv = (adv_flat - adv_mean) / adv_std

        for start in range(0, len(shuffled), batch_seqs):
            sel = shuffled[start : start + batch_seqs]
            b = len(sel)
            obs_b = torch.empty((seq_len, b, self.obs_dim), dtype=torch.float32)
            act_b = torch.empty((seq_len, b, self.action_dim), dtype=torch.float32)
            logp_b = torch.empty((seq_len, b), dtype=torch.float32)
            ret_b = torch.empty((seq_len, b), dtype=torch.float32)
            adv_b = torch.empty((seq_len, b), dtype=torch.float32)
            done_b = torch.empty((seq_len, b), dtype=torch.float32)
            init_h = torch.empty((b, self.hidden_dim), dtype=torch.float32)

            for i, (t0, e) in enumerate(sel):
                sl = slice(t0, t0 + seq_len)
                obs_b[:, i] = self.obs[sl, e]
                act_b[:, i] = self.actions[sl, e]
                logp_b[:, i] = self.log_probs[sl, e]
                ret_b[:, i] = self.returns[sl, e]
                adv_b[:, i] = norm_adv[sl, e]
                done_b[:, i] = self.dones[sl, e]
                init_h[i] = self.hiddens[t0, e]

            yield {
                "obs": obs_b.to(device),
                "actions": act_b.to(device),
                "old_log_probs": logp_b.to(device),
                "returns": ret_b.to(device),
                "advantages": adv_b.to(device),
                "dones": done_b.to(device),
                "init_hidden": init_h.to(device),
            }
