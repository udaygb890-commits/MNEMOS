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
        *,
        active_action_indices: tuple[int, ...] | None = None,
        target_kl: float | None = None,
        dual_clip: float | None = None,
        max_log_ratio: float | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.target_kl = target_kl
        self.dual_clip = dual_clip
        self.max_log_ratio = float(max_log_ratio) if max_log_ratio is not None else None

        mask = torch.ones(config.agent.num_actions, dtype=torch.float32, device=self.device)
        if active_action_indices is not None:
            mask.zero_()
            for idx in active_action_indices:
                mask[int(idx)] = 1.0
        self._action_mask = mask.view(1, 1, -1)
        self.last_update_diagnostics: dict[str, float] = {}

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
        max_ratio_seen = 1.0
        max_raw_log_ratio = 0.0
        kl_early_stops = 0

        mask_flat = self._action_mask.to(self.device)
        stop_early = False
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
                new_logp = (dist.log_prob(act_seq) * mask_flat).sum(dim=-1)
                entropy = (dist.entropy() * mask_flat).sum(dim=-1)

                raw_log_ratio = new_logp - old_logp_seq
                log_ratio = (
                    torch.clamp(raw_log_ratio, -self.max_log_ratio, self.max_log_ratio)
                    if self.max_log_ratio is not None
                    else raw_log_ratio
                )
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    max_ratio_seen = max(max_ratio_seen, float(ratio.max().detach().cpu()))
                    max_raw_log_ratio = max(
                        max_raw_log_ratio,
                        float(raw_log_ratio.abs().max().detach().cpu()),
                    )

                if self.target_kl is not None and float(approx_kl.detach().cpu()) > self.target_kl:
                    kl_early_stops += 1
                    stop_early = True
                    if not policy_losses:
                        policy_losses.append(0.0)
                        value_losses.append(0.0)
                        entropies.append(float(entropy.mean().detach().cpu()))
                        approx_kls.append(float(approx_kl.detach().cpu()))
                        grad_norms.append(0.0)
                    break

                surr1 = ratio * adv_seq
                surr2 = torch.clamp(ratio, 1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip) * adv_seq
                clip_obj = torch.min(surr1, surr2)
                if self.dual_clip is not None:
                    # Dual-clip PPO bounds unbounded negative-advantage ratio gradients (Ye et al.)
                    clip_obj = torch.where(
                        adv_seq < 0.0,
                        torch.maximum(clip_obj, self.dual_clip * adv_seq),
                        clip_obj,
                    )
                policy_loss = -clip_obj.mean()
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

                policy_losses.append(float(policy_loss.detach().cpu()))
                value_losses.append(float(value_loss.detach().cpu()))
                entropies.append(float(entropy_mean.detach().cpu()))
                approx_kls.append(float(approx_kl.detach().cpu()))
                grad_norms.append(float(grad_norm.detach().cpu()))

            if stop_early:
                break

        for p in self.model.parameters():
            if not torch.isfinite(p).all():
                raise FloatingPointError("non-finite parameter detected after PPO step")

        self.last_update_diagnostics = {
            "kl_early_stops": float(kl_early_stops),
            "max_ratio": float(max_ratio_seen),
            "max_raw_log_ratio": float(max_raw_log_ratio),
        }

        return {
            "policy_loss": sum(policy_losses) / len(policy_losses),
            "value_loss": sum(value_losses) / len(value_losses),
            "entropy": sum(entropies) / len(entropies),
            "approx_kl": sum(approx_kls) / len(approx_kls),
            "grad_norm": sum(grad_norms) / len(grad_norms),
        }
