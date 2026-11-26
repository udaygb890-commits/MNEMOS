"""Phase 5 verification tests: ToyPuzzleEnv mechanics, memoryless ablation, and preserved checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from submission.config import AgentConfig
from submission.model import DoomPolicyNetwork
from training.ablation import DoomMemorylessPolicyNetwork
from training.checkpoint import load_checkpoint, verify_checkpoint
from training.toy_puzzle_env import ToyPuzzleEnv
from training.validation import validate_action, validate_observation

ROOT = Path(__file__).resolve().parents[1]


def test_preserved_phase3_and_phase4_checkpoints_integrity():
    for rel in (
        "training/experiments/phase3_toy_nav/weights/agent.pt",
        "training/experiments/phase4_noncombat_doom/weights/agent.pt",
    ):
        ckpt = ROOT / rel
        if not ckpt.is_file():
            pytest.skip(f"{rel} not present")
        verify_checkpoint(ckpt)
        model = DoomPolicyNetwork(AgentConfig())
        loaded = load_checkpoint(ckpt, model, device="cpu", verify=True)
        assert "model_state_dict" in loaded
        for p in model.parameters():
            assert torch.isfinite(p).all()


@pytest.mark.parametrize(
    "preset",
    [
        "door_puzzle",
        "memory_branch_puzzle",
        "heldout_shifted_door",
        "heldout_locked_key_door",
        "heldout_long_memory_branch",
    ],
)
def test_toy_puzzle_presets_contract_and_noncombat(preset: str):
    env = ToyPuzzleEnv.from_preset(preset)
    try:
        obs, info = env.reset(seed=5)
        assert env.observation_space.contains(obs)
        assert validate_observation(obs) == []
        assert info["exit_reached"] is False

        act = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
        assert validate_action(act) == []
        for _ in range(5):
            obs, rew, term, trunc, _ = env.step(act)
            assert env.observation_space.contains(obs)
            assert validate_observation(obs) == []
            assert np.isfinite(rew)
            if term or trunc:
                break
    finally:
        env.close()


def test_toy_puzzle_rising_edge_use_semantics():
    """Holding USE=1 continuously from afar must NOT open the door; 0->1 at door opens it."""
    env = ToyPuzzleEnv.from_preset("door_puzzle")
    try:
        obs, _ = env.reset(seed=0)
        # Hold FWD + USE continuously from start (distance > 64)
        hold_fwd_use = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0], dtype=np.int8)
        for _ in range(15):
            obs, _, _, _, info = env.step(hold_fwd_use)
        assert info["door_opened"] is False
        assert info["use_edge_triggers"] == 0

        # Release USE for 1 step, then press USE once -> door opens
        fwd_only = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
        env.step(fwd_only)
        env.step(hold_fwd_use)
        for _ in range(4):
            _, _, _, _, info = env.step(fwd_only)
        assert info["use_edge_triggers"] == 1
        assert info["door_opened"] is True
    finally:
        env.close()


def test_memoryless_ablation_model_interface_and_param_parity():
    cfg = AgentConfig()
    gru_model = DoomPolicyNetwork(cfg)
    mlp_model = DoomMemorylessPolicyNetwork(cfg)

    ratio = mlp_model.parameter_count() / gru_model.parameter_count()
    assert 0.99 <= ratio <= 1.01

    x = torch.randn(3, cfg.sensor_input_dim)
    logits, val, h = mlp_model(x)
    assert logits.shape == (3, cfg.num_actions)
    assert val.shape == (3, 1)
    assert h.shape == (3, cfg.gru_hidden)
    assert torch.all(h == 0.0)
