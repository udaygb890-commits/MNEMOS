"""Phase 4 automated verification against official doom_env non-combat fixtures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import doom_env.limits as L
import numpy as np
import pytest
import torch
from doom_env import action_space, make_env, observation_space

from submission.agent import DoomAgent
from submission.config import AgentConfig
from submission.preprocessing import preprocess_observation
from training.checkpoint import save_checkpoint, verify_checkpoint
from training.env_eval import (
    NON_COMBAT_FIXTURES,
    _instantiate_agent,
    check_cpu_cuda_parity_on_doom_env,
    evaluate_doom_env,
    get_noncombat_wad,
    run_noncombat_puzzle_experiment,
)
from training.validation import validate_action, validate_observation


@pytest.mark.parametrize("fixture_name", sorted(NON_COMBAT_FIXTURES))
def test_official_noncombat_observation_preprocessing_and_schemas(fixture_name: str):
    """Verify real doom_env observations & actions on all 5 non-combat fixtures."""
    cfg = AgentConfig()
    env = make_env(get_noncombat_wad(fixture_name), "MAP01", episode_ticks=200, render_buffers=True)
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert validate_observation(obs) == []

        x = preprocess_observation(obs, cfg, "cpu")
        assert x.shape == (cfg.sensor_input_dim,)
        assert x.dtype == torch.float32
        assert torch.isfinite(x).all()

        agent = DoomAgent(observation_space(), action_space(), "cpu")
        agent.reset()
        for _ in range(10):
            act = agent.act(obs)
            assert validate_action(act) == []
            obs, _, term, trunc, _ = env.step(act)
            assert env.observation_space.contains(obs)
            assert validate_observation(obs) == []
            if term or trunc:
                break
    finally:
        env.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_official_noncombat_agent_lifecycle_and_reset_determinism(device: str):
    """Verify DoomAgent init, multi-map reset(), and deterministic replay on doom_env."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    agent = DoomAgent(observation_space(), action_space(), device)

    def rollout_seq(fixture_name: str) -> list[np.ndarray]:
        env = make_env(get_noncombat_wad(fixture_name), "MAP01", episode_ticks=200, render_buffers=True)
        try:
            obs, _ = env.reset(seed=3)
            agent.reset()
            assert agent.hidden is None
            actions = []
            for _ in range(8):
                act = agent.act(obs)
                assert validate_action(act) == []
                actions.append(act)
                obs, _, term, trunc, _ = env.step(act)
                if term or trunc:
                    break
            assert agent.hidden is not None and torch.isfinite(agent.hidden).all()
            return actions
        finally:
            env.close()

    seq_a1 = rollout_seq("door_puzzle")
    _ = rollout_seq("key_door_puzzle")  # dirty hidden state on a second map
    seq_a2 = rollout_seq("door_puzzle")  # reset() must restore exact behavior on first map
    assert len(seq_a1) == len(seq_a2)
    for a1, a2 in zip(seq_a1, seq_a2):
        np.testing.assert_array_equal(a1, a2)


def test_official_noncombat_cpu_cuda_consistency():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    parity = check_cpu_cuda_parity_on_doom_env(
        ("corridor_exit", "door_puzzle", "key_door_puzzle"),
        steps_per_fixture=10,
    )
    assert parity["cuda_available"] is True
    assert parity["total_steps"] >= 20
    assert parity["max_preprocess_diff"] == pytest.approx(0.0, abs=1e-7)
    assert parity["max_logit_diff"] < 1e-4
    assert parity["max_value_diff"] < 1e-4
    assert parity["max_hidden_diff"] < 1e-4
    assert parity["action_mismatches"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_official_noncombat_latency_and_resource_budget(tmp_path, device: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    # Test with a temporary non-submission checkpoint to verify weight-loading init latency too
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    from submission.model import DoomPolicyNetwork

    cfg = AgentConfig()
    save_checkpoint(DoomPolicyNetwork(cfg), weights_dir / "agent.pt", metadata={"agent": cfg})

    res = evaluate_doom_env(
        "key_door_puzzle",
        weights_dir=weights_dir,
        device=device,
        seeds=(0,),
        episode_ticks=400,
        render_buffers=True,
        validate_schemas=True,
    )
    assert res["schema_error_count"] == 0
    assert res["all_finite"] is True
    assert res["init_ms"] < L.INIT_TIMEOUT_S * 1000
    assert res["max_reset_ms"] < L.RESET_TIMEOUT_S * 1000
    assert res["first_act_ms"] < L.FIRST_ACT_TIMEOUT_S * 1000
    assert res["max_act_ms"] < L.ACT_TIMEOUT_S * 1000
    assert res["p50_act_ms"] < L.AGENT_MS_PER_STEP
    if device == "cuda":
        assert res["gpu_memory"]["peak_allocated_mb"] < L.MAX_VRAM_MB


def test_noncombat_puzzle_learning_checkpoint_and_eval(tmp_path):
    """End-to-end non-combat doom_env puzzle training, checkpoint load, and evaluation."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    res = run_noncombat_puzzle_experiment(
        output_dir=tmp_path / "p4_run",
        seed=42,
        total_steps=6_144,
        rollout_steps=128,
        seq_len=16,
        batch_seqs=4,
        learning_rate=2e-3,
        ppo_epochs=4,
        entropy_coeff=0.01,
        device=device,
        train_episode_ticks=320,
        episode_ticks=600,
        eval_seeds=(0, 1),
        train_fixtures=("door_puzzle", "key_door_puzzle"),
        eval_fixtures=("corridor_exit", "door_puzzle", "key_door_puzzle"),
    )
    print("\n[Phase 4 Puzzle Eval]", res["elapsed_s"], "s | last:", res["last_update"])
    for fname in ("corridor_exit", "door_puzzle", "key_door_puzzle"):
        print(
            f"  {fname}: base_det={res['baseline'][fname]['exit_rate']}/{res['baseline'][fname]['mean_steps']:.1f}st "
            f"rest_det={res['restored'][fname]['exit_rate']}/{res['restored'][fname]['mean_steps']:.1f}st "
            f"keys={res['restored'][fname]['mean_keys']} | "
            f"base_smp={res['baseline_sampled'][fname]['exit_rate']:.2f} "
            f"rest_smp={res['restored_sampled'][fname]['exit_rate']:.2f} "
            f"doors={res['restored_sampled'][fname]['mean_doors_opened']:.2f}"
        )

    # 1. Verify checkpoint integrity & non-submission separation
    ckpt_path = Path(res["checkpoint_path"])
    assert ckpt_path.is_file()
    verify_checkpoint(ckpt_path)
    assert "submission" not in str(ckpt_path)

    # 2. Verify CSV + JSON logging
    with open(res["csv_path"], "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6_144 // 128
    meta = json.loads(Path(res["meta_path"]).read_text(encoding="utf-8"))
    assert meta["experiment"] == "phase4_noncombat_doom_env_puzzles"

    # 3. Verify schema compliance, finiteness, and CPU/CUDA parity on restored checkpoint
    for fname in ("corridor_exit", "door_puzzle", "key_door_puzzle"):
        assert res["restored"][fname]["all_finite"] is True
        assert res["restored"][fname]["schema_error_count"] == 0
        assert res["restored_cpu"][fname]["all_finite"] is True
        assert res["restored_cpu"][fname]["schema_error_count"] == 0
        assert res["restored_sampled"][fname]["all_finite"] is True
        assert res["restored_sampled"][fname]["schema_error_count"] == 0

    if torch.cuda.is_available():
        assert res["parity"]["action_mismatches"] == 0
        assert res["parity"]["max_logit_diff"] < 1e-4

    # 4. Verify measurable non-combat navigation & puzzle progression improvement
    # Corridor navigation speed improved sharply over baseline
    assert res["restored"]["corridor_exit"]["exit_rate"] == 1.0
    assert res["restored"]["corridor_exit"]["mean_steps"] < res["baseline"]["corridor_exit"]["mean_steps"]

    # Red keycard pickup & corridor exploration improved on key_door_puzzle
    assert res["restored"]["key_door_puzzle"]["mean_keys"] == 1.0
    assert res["restored"]["key_door_puzzle"]["mean_keys"] > res["baseline"]["key_door_puzzle"]["mean_keys"]
    assert res["restored"]["key_door_puzzle"]["mean_unique_cells"] > res["baseline"]["key_door_puzzle"]["mean_unique_cells"]

    # Restored stochastic policy (matching PPO training distribution) solves both door & key-door puzzles
    assert res["restored_sampled"]["door_puzzle"]["mean_doors_opened"] >= 0.67
    assert res["restored_sampled"]["door_puzzle"]["exit_rate"] > res["baseline_sampled"]["door_puzzle"]["exit_rate"]
    assert res["restored_sampled"]["key_door_puzzle"]["mean_keys"] == 1.0
    assert res["restored_sampled"]["key_door_puzzle"]["mean_doors_opened"] >= 0.67
    assert res["restored_sampled"]["key_door_puzzle"]["exit_rate"] > res["baseline_sampled"]["key_door_puzzle"]["exit_rate"]

    # Instantiate DoomAgent directly from restored weights dir without touching submission/weights/
    agent = _instantiate_agent(ckpt_path.parent, device)
    assert agent.hidden is None
