"""Training-time configuration.

Embeds :class:`AgentConfig` (the inference-time config that ships inside
``submission/``) and adds training-specific hyperparameters.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

# Ensure repo root is on sys.path only if `submission` isn't already importable
# (e.g. when running scripts directly from inside `training/`), without
# injecting `submission/` onto sys.path and shadowing `training/config.py`.
try:
    from submission.config import AgentConfig
except ModuleNotFoundError:
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from submission.config import AgentConfig


@dataclass(frozen=True)
class TrainingConfig:
    """Full configuration for a training run."""

    agent: AgentConfig = field(default_factory=AgentConfig)

    # Optimiser
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5

    # PPO
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    ppo_epochs: int = 4
    entropy_coeff: float = 0.01
    value_loss_coeff: float = 0.5

    # Rollout
    rollout_steps: int = 128
    batch_size: int = 64
    num_envs: int = 1
    episode_ticks: int = 2100

    # Experiment
    seed: int = 42
    total_steps: int = 1_000_000
    log_interval: int = 100
    save_interval: int = 10_000
    eval_interval: int = 5_000
