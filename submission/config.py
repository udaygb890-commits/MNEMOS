"""Inference-time configuration. Frozen after training.

All constants needed by the agent at evaluation time live here.
The training config (training/config.py) embeds this.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentConfig:
    """Hyperparameters for the neural network and observation encoding.

    Must match the doom_env.spaces contract (observation and action dimensions).
    Frozen: values are fixed once training finishes.
    """

    # Observation dimensions (from doom_env.spaces)
    vitals_dim: int = 17
    ray_count: int = 64
    ray_hit_types: int = 6          # none, wall, door, locked_door, enemy, item
    entity_slots: int = 32
    entity_feature_dim: int = 5     # distance, sin_angle, cos_angle, vel_fwd, vel_right
    entity_type_count: int = 12     # pad + 11 real types

    # Network architecture
    sensor_hidden: int = 128
    gru_hidden: int = 128
    num_actions: int = 9            # MultiBinary(9)

    @property
    def sensor_input_dim(self) -> int:
        """Flat dimension of encoded sensor inputs (no pixels)."""
        return (
            self.vitals_dim                                     # 17
            + self.ray_count                                    # 64  distances
            + self.ray_count * self.ray_hit_types               # 384 one-hot hit types
            + self.entity_slots * self.entity_feature_dim       # 160
            + self.entity_slots * self.entity_type_count        # 384 one-hot entity types
            + self.entity_slots                                 # 32  mask
        )  # = 1041
