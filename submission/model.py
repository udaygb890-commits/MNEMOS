"""Neural network for the DOOM agent.

Design constraints (docs/EVALUATION.md):
  - < 2 GB VRAM  (enforced by torch.cuda.set_per_process_memory_fraction)
  - < 40 ms per act() call on 1 CPU thread
  - Recurrent memory for multi-room exploration

Architecture:
  sensor_input (1041) -> MLP encoder (128) -> GRU (128) -> policy (9) + value (1)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

if __package__:
    from .config import AgentConfig
else:
    try:
        from submission.config import AgentConfig
    except ModuleNotFoundError:
        _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
        if _REPO_ROOT not in sys.path:
            sys.path.insert(0, _REPO_ROOT)
        from submission.config import AgentConfig


class DoomPolicyNetwork(nn.Module):
    """Sensor-based policy/value network with GRU memory."""

    def __init__(self, config: AgentConfig) -> None:
        super().__init__()
        self.config = config

        self.encoder = nn.Sequential(
            nn.Linear(config.sensor_input_dim, config.sensor_hidden),
            nn.ReLU(),
            nn.Linear(config.sensor_hidden, config.gru_hidden),
            nn.ReLU(),
        )

        self.gru = nn.GRUCell(config.gru_hidden, config.gru_hidden)

        # Independent logit per button (MultiBinary action space).
        self.policy_head = nn.Linear(config.gru_hidden, config.num_actions)
        self.value_head = nn.Linear(config.gru_hidden, 1)

    # --------------------------------------------------------------------- #
    def forward(
        self,
        sensor_input: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            sensor_input: ``(B, input_dim)`` or ``(input_dim,)`` for single.
            hidden:       ``(B, gru_hidden)`` or *None* (zeros).

        Returns:
            action_logits ``(B, 9)``, value ``(B, 1)``, new_hidden ``(B, H)``.
        """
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
        batch_size = encoded.size(0)

        if hidden is None:
            hidden = torch.zeros(
                batch_size,
                self.config.gru_hidden,
                device=encoded.device,
                dtype=encoded.dtype,
            )
        elif hidden.dim() == 1:
            if batch_size != 1:
                raise ValueError(
                    f"1D hidden state cannot be used with batch size {batch_size}"
                )
            hidden = hidden.unsqueeze(0)
        elif hidden.shape != (batch_size, self.config.gru_hidden):
            raise ValueError(
                f"expected hidden shape {(batch_size, self.config.gru_hidden)}, got {tuple(hidden.shape)}"
            )

        new_hidden = self.gru(encoded, hidden)
        logits = self.policy_head(new_hidden)
        value = self.value_head(new_hidden)

        if single:
            return logits.squeeze(0), value.squeeze(0), new_hidden.squeeze(0)
        return logits, value, new_hidden

    # --------------------------------------------------------------------- #
    def parameter_count(self) -> int:
        """Total number of learnable scalar parameters."""
        return sum(p.numel() for p in self.parameters())

    def parameter_bytes(self) -> int:
        """Total bytes occupied by parameters (dtype-aware)."""
        return sum(p.numel() * p.element_size() for p in self.parameters())
