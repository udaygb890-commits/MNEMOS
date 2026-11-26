"""Evaluation entry point.  The scorer instantiates DoomAgent from this file.

Contract: docs/CONTRACT.md §6.

The network runs with whatever weights are found in ``submission/weights/``.
If no checkpoint is present the model uses its random initialisation — valid
actions are still produced, but behaviour is untrained.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .config import AgentConfig
    from .model import DoomPolicyNetwork
    from .preprocessing import preprocess_observation
else:
    try:
        from submission.config import AgentConfig
        from submission.model import DoomPolicyNetwork
        from submission.preprocessing import preprocess_observation
    except ModuleNotFoundError:
        _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
        if _REPO_ROOT not in sys.path:
            sys.path.insert(0, _REPO_ROOT)
        from submission.config import AgentConfig
        from submission.model import DoomPolicyNetwork
        from submission.preprocessing import preprocess_observation

SUBMISSION_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = SUBMISSION_DIR / "weights"


class DoomAgent:
    """DOOM agent evaluated by the scorer."""

    def __init__(self, observation_space, action_space, device: str) -> None:
        self.observation_space = observation_space
        self.action_space = action_space
        self.device = torch.device(device)

        self.config = AgentConfig()
        self.model = DoomPolicyNetwork(self.config).to(self.device)
        self.model.eval()

        # Load trained weights when available.
        weights_path = WEIGHTS_DIR / "agent.pt"
        if weights_path.is_file():
            if weights_path.stat().st_size < 256 and weights_path.read_bytes().startswith(
                b"version https://git-lfs"
            ):
                raise RuntimeError(
                    f"{weights_path} is a Git LFS pointer; run `git lfs pull` first"
                )
            checkpoint = torch.load(
                weights_path, map_location=self.device, weights_only=True,
            )
            if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                raise ValueError(
                    f"checkpoint {weights_path} missing 'model_state_dict'"
                )
            self.model.load_state_dict(checkpoint["model_state_dict"])

        self.hidden: torch.Tensor | None = None

    def reset(self) -> None:
        """Clear recurrent state before each map."""
        self.hidden = None

    @torch.no_grad()
    def act(self, observation: dict) -> np.ndarray:
        """Return a MultiBinary(9) action array."""
        x = preprocess_observation(observation, self.config, self.device)
        logits, _, self.hidden = self.model(x, self.hidden)
        action = (logits > 0.0).cpu().numpy().astype(np.int8)
        return action
