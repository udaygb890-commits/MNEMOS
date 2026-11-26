"""Phase 3 RL framework verification tests using the non-combat ToyNavigationEnv."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from doom_env import spaces as S
from training.rollout import RolloutBuffer
from training.toy_env import ToyNavigationEnv
from training.toy_experiment import run_toy_experiment
from training.validation import validate_action, validate_observation


def test_toy_navigation_env_contract_and_determinism():
    env = ToyNavigationEnv(episode_steps=30)
    try:
        obs1, info1 = env.reset(seed=7)
        assert env.observation_space.contains(obs1)
        assert validate_observation(obs1) == []
        assert info1["exit_reached"] is False

        # Ensure non-combat: no enemies in visible_entities or rays
        assert int(obs1["rays"]["hit_type"].max()) in (0, 1, 5)
        enemy_ids = {S.ENTITY_TYPES.index(t) for t in ("enemy_melee", "enemy_hitscan", "enemy_projectile")}
        assert set(obs1["visible_entities"]["entity_type"].tolist()).isdisjoint(enemy_ids)

        act_fwd_left = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.int8)
        assert validate_action(act_fwd_left) == []
        next1, r1, term1, trunc1, _ = env.step(act_fwd_left)
        assert env.observation_space.contains(next1)
        assert validate_observation(next1) == []
        assert np.isfinite(r1)

        # Same seed + same action -> identical observation and reward
        obs2, _ = env.reset(seed=7)
        next2, r2, term2, trunc2, _ = env.step(act_fwd_left)
        assert r1 == pytest.approx(r2)
        assert (term1, trunc1) == (term2, trunc2)
        np.testing.assert_allclose(obs1["vitals"], obs2["vitals"])
        np.testing.assert_allclose(next1["rays"]["distance"], next2["rays"]["distance"])
    finally:
        env.close()


def test_rollout_buffer_gae_respects_episode_boundaries():
    buf = RolloutBuffer(num_steps=4, num_envs=1, obs_dim=4, hidden_dim=2, action_dim=2)
    for t in range(4):
        obs = torch.ones((1, 4))
        h = torch.zeros((1, 2))
        act = torch.zeros((1, 2))
        logp = torch.zeros(1)
        rew = [1.0]
        done = [t == 1]  # Episode ends at step t=1
        val = torch.tensor([0.5])
        buf.add(obs, h, act, logp, rew, done, val)

    buf.compute_gae(last_value=torch.tensor([2.0]), gamma=0.9, gae_lambda=1.0)
    # At t=1 (terminal), advantage must ignore t=2 value: 1.0 + 0 - 0.5 = 0.5
    assert float(buf.advantages[1, 0]) == pytest.approx(0.5)
    # At t=0 (non-terminal before t=1), target is r0 + gamma*(r1) = 1.0 + 0.9*1.0 -> adv = 1.9 - 0.5 = 1.4
    assert float(buf.advantages[0, 0]) == pytest.approx(1.4)
    # At t=3 (last step, non-terminal), bootstraps last_value=2.0: 1.0 + 0.9*2.0 - 0.5 = 2.3
    assert float(buf.advantages[3, 0]) == pytest.approx(2.3)


def test_toy_rl_learning_checkpoint_logging_and_reproducibility(tmp_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    res1 = run_toy_experiment(
        output_dir=tmp_path / "run_a",
        seed=42,
        total_steps=16_384,
        num_envs=4,
        rollout_steps=64,
        seq_len=16,
        batch_seqs=8,
        learning_rate=1e-3,
        device=device,
        eval_episodes=20,
        deterministic=True,
    )

    # 1. Verify measurable learning improvement over untrained baseline
    assert res1["baseline"]["all_finite"] is True
    assert res1["trained"]["all_finite"] is True
    assert res1["trained"]["mean_return"] > res1["baseline"]["mean_return"] + 2.0
    assert res1["trained"]["success_rate"] >= 0.80
    assert res1["trained"]["success_rate"] > res1["baseline"]["success_rate"] + 0.40

    # 2. Verify checkpoint restoration matches trained evaluation (model + DoomAgent)
    assert res1["restored"]["mean_return"] == pytest.approx(res1["trained"]["mean_return"], abs=1e-5)
    assert res1["restored"]["success_rate"] == pytest.approx(res1["trained"]["success_rate"], abs=1e-6)
    assert res1["doom_agent_restored"]["mean_return"] == pytest.approx(
        res1["trained"]["mean_return"], abs=1e-5,
    )
    assert res1["doom_agent_restored"]["success_rate"] == pytest.approx(
        res1["trained"]["success_rate"], abs=1e-6,
    )

    # 3. Verify CSV logging & metadata capture
    csv_path = Path(res1["csv_path"])
    meta_path = Path(res1["meta_path"])
    assert csv_path.is_file() and meta_path.is_file()
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 16_384 // (4 * 64)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["seed"] == 42 and meta["experiment"] == "toy_navigation_ppo"

    # 4. Verify reproducibility with same seed (identical weights & eval metrics)
    res2 = run_toy_experiment(
        output_dir=tmp_path / "run_b",
        seed=42,
        total_steps=16_384,
        num_envs=4,
        rollout_steps=64,
        seq_len=16,
        batch_seqs=8,
        learning_rate=1e-3,
        device=device,
        eval_episodes=20,
        deterministic=True,
    )
    assert res2["trained"]["mean_return"] == pytest.approx(res1["trained"]["mean_return"], abs=1e-5)
    assert res2["trained"]["success_rate"] == pytest.approx(res1["trained"]["success_rate"], abs=1e-6)
    ckpt1 = torch.load(res1["checkpoint_path"], map_location="cpu", weights_only=True)
    ckpt2 = torch.load(res2["checkpoint_path"], map_location="cpu", weights_only=True)
    for key in ckpt1["model_state_dict"]:
        torch.testing.assert_close(
            ckpt1["model_state_dict"][key], ckpt2["model_state_dict"][key], atol=1e-5, rtol=1e-5,
        )
