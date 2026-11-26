"""Observation encoding: doom_env observation dict -> flat tensor.

Converts the heterogeneous observation dictionary into a single float32 tensor
that the policy network consumes. No learnable parameters here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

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


def preprocess_observation(
    obs: dict,
    config: AgentConfig,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Encode a doom_env observation dict into a flat float32 tensor.

    Non-finite values (NaN/Inf) are sanitized before encoding so corrupted
    sensor values or padding slots cannot poison downstream neural layers.

    Returns:
        Tensor of shape ``(config.sensor_input_dim,)`` on *device*.
    """
    parts: list[torch.Tensor] = []

    # --- vitals (17,) float32 ------------------------------------------------
    vitals = torch.as_tensor(obs["vitals"], dtype=torch.float32).reshape(-1)
    vitals = torch.nan_to_num(vitals, nan=0.0, posinf=1e4, neginf=-1e4)
    parts.append(vitals)

    # --- rays ----------------------------------------------------------------
    ray_dist = torch.as_tensor(obs["rays"]["distance"], dtype=torch.float32).reshape(-1)
    ray_dist = torch.nan_to_num(ray_dist, nan=1.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    parts.append(ray_dist)

    hit_type = (
        torch.as_tensor(obs["rays"]["hit_type"], dtype=torch.long)
        .reshape(-1)
        .clamp(0, config.ray_hit_types - 1)
    )
    ray_oh = torch.zeros(config.ray_count, config.ray_hit_types, dtype=torch.float32)
    ray_oh.scatter_(1, hit_type.unsqueeze(1), 1.0)
    parts.append(ray_oh.reshape(-1))

    # --- visible entities ----------------------------------------------------
    ent_feat = torch.as_tensor(obs["visible_entities"]["features"], dtype=torch.float32)
    ent_feat = torch.nan_to_num(ent_feat, nan=0.0, posinf=1e4, neginf=-1e4)

    ent_mask = torch.as_tensor(obs["visible_entities"]["mask"], dtype=torch.float32).reshape(-1)
    ent_mask = (torch.nan_to_num(ent_mask, nan=0.0, posinf=1.0, neginf=0.0) > 0.0).to(torch.float32)

    ent_type = (
        torch.as_tensor(obs["visible_entities"]["entity_type"], dtype=torch.long)
        .reshape(-1)
        .clamp(0, config.entity_type_count - 1)
    )
    ent_oh = torch.zeros(config.entity_slots, config.entity_type_count, dtype=torch.float32)
    ent_oh.scatter_(1, ent_type.unsqueeze(1), 1.0)

    # Zero out padding slots cleanly (torch.where avoids NaN/Inf * 0 artifacts).
    mask_col = ent_mask.unsqueeze(1)
    parts.append(torch.where(mask_col > 0.0, ent_feat, 0.0).reshape(-1))
    parts.append(torch.where(mask_col > 0.0, ent_oh, 0.0).reshape(-1))
    parts.append(ent_mask)

    flat = torch.cat(parts)
    if flat.numel() != config.sensor_input_dim:
        raise ValueError(
            f"encoded sensor dim {flat.numel()} != expected {config.sensor_input_dim}"
        )
    return flat.to(device)
