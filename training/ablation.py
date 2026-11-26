"""Memoryless baseline network for GRU vs. memoryless ablation studies."""

from __future__ import annotations

import torch
import torch.nn as nn

from submission.config import AgentConfig


class DoomMemorylessPolicyNetwork(nn.Module):
    """Parameter-matched memoryless MLP actor-critic (no GRU recurrence).

    Uses the exact same ``forward(sensor_input, hidden=None)`` interface as
    ``DoomPolicyNetwork`` so ``PPOTrainer`` and ``RolloutBuffer`` run unchanged.
    """

    def __init__(self, config: AgentConfig) -> None:
        super().__init__()
        self.config = config

        self.encoder = nn.Sequential(
            nn.Linear(config.sensor_input_dim, config.sensor_hidden),
            nn.ReLU(),
            nn.Linear(config.sensor_hidden, config.gru_hidden),
            nn.ReLU(),
        )

        # Parameter-matched memoryless replacement for GRUCell(128, 128) (99,072 params):
        # Linear(128, 384) + Linear(384, 128) = 98,816 params -> 249,994 total params (~99.9% of GRU).
        self.gru = _MemorylessCore(config.gru_hidden, hidden_mult=3)

        self.policy_head = nn.Linear(config.gru_hidden, config.num_actions)
        self.value_head = nn.Linear(config.gru_hidden, 1)

    def forward(
        self,
        sensor_input: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if sensor_input.dim() not in (1, 2):
            raise ValueError(f"expected 1D or 2D sensor_input, got {sensor_input.dim()}D")
        if sensor_input.size(-1) != self.config.sensor_input_dim:
            raise ValueError(
                f"expected last dim {self.config.sensor_input_dim}, got {sensor_input.size(-1)}"
            )

        single = sensor_input.dim() == 1
        if single:
            sensor_input = sensor_input.unsqueeze(0)

        encoded = self.encoder(sensor_input)
        features = self.gru(encoded, hidden)
        logits = self.policy_head(features)
        value = self.value_head(features)
        zero_hidden = torch.zeros(
            encoded.size(0),
            self.config.gru_hidden,
            device=encoded.device,
            dtype=encoded.dtype,
        )

        if single:
            return logits.squeeze(0), value.squeeze(0), zero_hidden.squeeze(0)
        return logits, value, zero_hidden

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())


class _MemorylessCore(nn.Module):
    """Stateless MLP core matching ``GRUCell(dim, dim)`` call signature ``(encoded, hidden)``."""

    def __init__(self, dim: int, hidden_mult: int = 3) -> None:
        super().__init__()
        mid = dim * hidden_mult
        self.net = nn.Sequential(
            nn.Linear(dim, mid),
            nn.ReLU(),
            nn.Linear(mid, dim),
            nn.ReLU(),
        )

    def forward(self, encoded: torch.Tensor, hidden: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(encoded)
