"""Recurrent PPO trainer for DoomPolicyNetwork with MultiBinary(9) actions."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Bernoulli

from submission.model import DoomPolicyNetwork
from training.config import TrainingConfig
from training.rollout import RolloutBuffer


class PPOTrainer:
    """Minimal, self-contained recurrent PPO implementation."""

    def __init__(
        self,
        model: DoomPolicyNetwork,
        config: TrainingConfig,
        device: torch.device | str,
    ) -> None:
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)

    @torch.no_grad()
    def act_step(
        self,
        obs_tensor: torch.Tensor,
        hidden: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one policy/value forward step for action selection."""
        self.model.eval()
        logits, value, next_hidden = self.model(obs_tensor.to(self.device), hidden.to(self.device))
        dist = Bernoulli(logits=logits)
        actions = (logits > 0.0).to(torch.float32) if deterministic else dist.sample()
        log_prob = dist.log_prob(actions).sum(dim=-1)
        return actions, log_prob, value.squeeze(-1), next_hidden

    @torch.no_grad()
    def evaluate_value(
        self,
        obs_tensor: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        self.model.eval()
        _, value, _ = self.model(obs_tensor.to(self.device), hidden.to(self.device))
        return value.squeeze(-1)

    def update(
        self,
        buffer: RolloutBuffer,
        *,
        seq_len: int = 16,
        batch_seqs: int = 4,
        generator: torch.Generator | None = None,
    ) -> dict[str, float]:
        """Run PPO clipped updates over recurrent sequence chunks."""
        self.model.train()
        cfg = self.config

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        grad_norms: list[float] = []

        for _ in range(cfg.ppo_epochs):
            for batch in buffer.iter_sequences(
                seq_len, batch_seqs, generator=generator, device=self.device,
            ):
                obs_seq = batch["obs"]              # (T, B, obs_dim)
                act_seq = batch["actions"]          # (T, B, 9)
                old_logp_seq = batch["old_log_probs"]  # (T, B)
                ret_seq = batch["returns"]          # (T, B)
                adv_seq = batch["advantages"]       # (T, B)
                done_seq = batch["dones"]           # (T, B)
                h = batch["init_hidden"]            # (B, H)

                t_len, b_sz, _ = obs_seq.shape
                encoded_seq = self.model.encoder(obs_seq.reshape(t_len * b_sz, -1)).reshape(
                    t_len, b_sz, -1,
                )

                h_list = []
                for t in range(t_len):
                    if t > 0:
                        mask = (1.0 - done_seq[t - 1]).unsqueeze(-1)
                        h = h * mask
                    h = self.model.gru(encoded_seq[t], h)
                    h_list.append(h)

                h_seq = torch.stack(h_list, dim=0)  # (T, B, H)
                h_flat = h_seq.reshape(t_len * b_sz, -1)
                logits = self.model.policy_head(h_flat).reshape(t_len, b_sz, -1)
                values = self.model.value_head(h_flat).reshape(t_len, b_sz)

                dist = Bernoulli(logits=logits)
                new_logp = dist.log_prob(act_seq).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1)

                log_ratio = new_logp - old_logp_seq
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_seq
                surr2 = torch.clamp(ratio, 1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip) * adv_seq
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * (values - ret_seq).pow(2).mean()
                entropy_mean = entropy.mean()

                loss = (
                    policy_loss
                    + cfg.value_loss_coeff * value_loss
                    - cfg.entropy_coeff * entropy_mean
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite PPO loss detected: {float(loss)}")

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"non-finite gradient norm: {float(grad_norm)}")
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()

                policy_losses.append(float(policy_loss.detach().cpu()))
                value_losses.append(float(value_loss.detach().cpu()))
                entropies.append(float(entropy_mean.detach().cpu()))
                approx_kls.append(float(approx_kl.detach().cpu()))
                grad_norms.append(float(grad_norm.detach().cpu()))

        for p in self.model.parameters():
            if not torch.isfinite(p).all():
                raise FloatingPointError("non-finite parameter detected after PPO step")

        return {
            "policy_loss": sum(policy_losses) / len(policy_losses),
            "value_loss": sum(value_losses) / len(value_losses),
            "entropy": sum(entropies) / len(entropies),
            "approx_kl": sum(approx_kls) / len(approx_kls),
            "grad_norm": sum(grad_norms) / len(grad_norms),
        }
