"""Isolated tests for MiniGrid non-violent memory & progression research lab."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

minigrid = pytest.importorskip("minigrid")

from training.checkpoint import load_checkpoint, save_checkpoint, verify_checkpoint
from training.external.minigrid_memory_lab import (
    COMPACT_OBS_DIM,
    DEFAULT_OUTPUT_DIR,
    MiniGridPPOConfig,
    build_policy,
    compare_obs_wrappers,
    evaluate_frozen_policy,
    probe_doom_agent_reset_lifecycle,
    train_minigrid_ppo,
    verify_registered_minigrid_envs,
)
from training.external.minigrid_memory_lab import CompactMiniGridObsWrapper


def test_registered_minigrid_envs_and_wrapper_shapes():
    reg = verify_registered_minigrid_envs()
    assert reg["all_required_registered"] is True
    for eid in (
        "MiniGrid-MemoryS7-v0",
        "MiniGrid-MemoryS9-v0",
        "MiniGrid-DoorKey-6x6-v0",
        "MiniGrid-DoorKey-8x8-v0",
        "MiniGrid-Unlock-v0",
    ):
        assert reg["envs"][eid]["registered"] is True
        assert reg["envs"][eid]["action_space_n"] == 7

    cmp = compare_obs_wrappers("MiniGrid-MemoryS7-v0", seed=0)
    assert cmp["compact_obs_dim"] == COMPACT_OBS_DIM == 984
    assert cmp["flat_obs_dim"] == 2835
    assert cmp["compression_ratio"] > 2.5


@pytest.mark.parametrize(
    "env_id",
    [
        "MiniGrid-MemoryS7-v0",
        "MiniGrid-MemoryS9-v0",
        "MiniGrid-DoorKey-6x6-v0",
        "MiniGrid-DoorKey-8x8-v0",
        "MiniGrid-Unlock-v0",
    ],
)
def test_minigrid_env_reset_determinism(env_id: str):
    env_a = CompactMiniGridObsWrapper(gym.make(env_id))
    env_b = CompactMiniGridObsWrapper(gym.make(env_id))
    try:
        obs_a0, _ = env_a.reset(seed=123)
        obs_b0, _ = env_b.reset(seed=123)
        assert obs_a0.shape == (COMPACT_OBS_DIM,)
        assert obs_a0.dtype == np.float32
        assert np.array_equal(obs_a0, obs_b0)
        assert float(obs_a0.min()) >= 0.0 and float(obs_a0.max()) <= 1.0

        for action in (0, 2, 1, 2):
            oa, ra, ta, tra, _ = env_a.step(action)
            ob, rb, tb, trb, _ = env_b.step(action)
            assert np.array_equal(oa, ob)
            assert ra == rb and ta == tb and tra == trb

        obs_diff, _ = env_a.reset(seed=124)
        # Seed 124 should remain finite and valid even if layout differs
        assert obs_diff.shape == (COMPACT_OBS_DIM,)
        assert np.isfinite(obs_diff).all()
    finally:
        env_a.close()
        env_b.close()


def test_gru_vs_memoryless_parameter_parity_and_reset_behavior():
    torch.manual_seed(7)
    gru = build_policy("gru")
    mlp = build_policy("memoryless")

    p_gru = gru.parameter_count()
    p_mlp = mlp.parameter_count()
    assert abs(p_gru - p_mlp) / p_gru < 0.005

    x1 = torch.rand(4, COMPACT_OBS_DIM)
    x2 = torch.rand(4, COMPACT_OBS_DIM)

    # 1. Step-level: Memoryless ignores prior hidden; GRU depends on prior hidden.
    mlp_fresh_lg, mlp_fresh_v, mlp_h0 = mlp(x2, None)
    _, _, mlp_h1 = mlp(x1, None)
    mlp_hist_lg, mlp_hist_v, mlp_h2 = mlp(x2, torch.ones_like(mlp_h1))
    assert torch.allclose(mlp_fresh_lg, mlp_hist_lg)
    assert torch.allclose(mlp_fresh_v, mlp_hist_v)
    assert torch.equal(mlp_h0, torch.zeros_like(mlp_h0))
    assert torch.equal(mlp_h2, torch.zeros_like(mlp_h2))

    gru_fresh_lg, _, _ = gru(x2, None)
    _, _, gru_h1 = gru(x1, None)
    gru_hist_lg, _, gru_h2 = gru(x2, gru_h1)
    assert torch.isfinite(gru_h2).all()
    assert not torch.allclose(gru_fresh_lg, gru_hist_lg)

    # 2. Sequence-level: GRU resets hidden cleanly across done=1 boundaries; MLP ignores prefix.
    seq_a = torch.rand(5, 2, COMPACT_OBS_DIM)
    seq_b = seq_a.clone()
    seq_b[0] = torch.rand(2, COMPACT_OBS_DIM)  # alter prefix only
    done_none = torch.zeros(5, 2)
    done_reset = torch.zeros(5, 2)
    done_reset[1, :] = 1.0  # episode ends after t=1 -> t=2 starts fresh!
    h0 = torch.zeros(2, gru.hidden_dim)

    mlp_lg_a, _ = mlp.forward_sequence(seq_a, h0, done_none)
    mlp_lg_b, _ = mlp.forward_sequence(seq_b, h0, done_none)
    assert torch.allclose(mlp_lg_a[1:], mlp_lg_b[1:])

    gru_lg_a, _ = gru.forward_sequence(seq_a, h0, done_none)
    gru_lg_b, _ = gru.forward_sequence(seq_b, h0, done_none)
    assert not torch.allclose(gru_lg_a[-1], gru_lg_b[-1])

    gru_rst_a, _ = gru.forward_sequence(seq_a, h0, done_reset)
    gru_rst_b, _ = gru.forward_sequence(seq_b, h0, done_reset)
    # After done=1 at t=1, steps t=2..4 depend only on x[2:] and must match exactly.
    assert torch.allclose(gru_rst_a[2:], gru_rst_b[2:], atol=1e-6)


def test_frozen_sha256_checkpoint_reload_and_tamper_rejection(tmp_path: Path):
    cfg = MiniGridPPOConfig(
        task="memory",
        seed=11,
        num_envs=2,
        rollout_steps=8,
        total_updates=2,
        phase1_updates=1,
        ppo_epochs=1,
        minibatch_envs=2,
    )
    ckpt_path = tmp_path / "gru_smoke.pt"
    train_res = train_minigrid_ppo(
        model_kind="gru",
        cfg=cfg,
        checkpoint_path=ckpt_path,
        device="cpu",
    )
    assert ckpt_path.is_file()
    assert ckpt_path.with_suffix(".pt.sha256").is_file()
    verify_checkpoint(ckpt_path)

    reloaded = build_policy("gru")
    loaded_dict = load_checkpoint(ckpt_path, reloaded, device="cpu", verify=True)
    assert "model_state_dict" in loaded_dict
    assert loaded_dict["metadata"]["model_kind"] == "gru"

    eval_a = evaluate_frozen_policy(
        train_res["restored_model"],
        "MiniGrid-MemoryS7-v0",
        [1000, 1001, 1002],
        deterministic=True,
        device="cpu",
    )
    eval_b = evaluate_frozen_policy(
        reloaded,
        "MiniGrid-MemoryS7-v0",
        [1000, 1001, 1002],
        deterministic=True,
        device="cpu",
    )
    assert eval_a == eval_b
    assert eval_a["all_finite"] is True

    # Corrupted checkpoint bytes must fail SHA-256 integrity verification.
    bad_path = tmp_path / "corrupt.pt"
    save_checkpoint(reloaded, bad_path, metadata={"test": 1})
    raw = bytearray(bad_path.read_bytes())
    raw[-1] ^= 0xFF
    bad_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="integrity check failed"):
        verify_checkpoint(bad_path)


def test_preserved_minigrid_checkpoints_if_present():
    ckpts = sorted(DEFAULT_OUTPUT_DIR.glob("*.pt"))
    if not ckpts:
        pytest.skip("no preserved minigrid research checkpoints on disk yet")
    for ckpt in ckpts:
        verify_checkpoint(ckpt)
        model_kind = "gru" if "gru" in ckpt.stem else "memoryless"
        m = build_policy(model_kind)
        loaded = load_checkpoint(ckpt, m, device="cpu", verify=True)
        assert loaded["metadata"]["obs_dim"] == COMPACT_OBS_DIM


def test_doom_agent_reset_lifecycle_and_zero_submission_mutation():
    probe = probe_doom_agent_reset_lifecycle(device="cpu")
    assert probe["hidden_cleared_on_reset"] is True
    assert probe["hidden_all_finite"] is True
    assert probe["history_isolated_by_reset"] is True
    assert probe["deterministic_replay_after_reset"] is True
    assert probe["replay_hidden_max_diff"] == 0.0
    assert probe["submission_unmodified"] is True
