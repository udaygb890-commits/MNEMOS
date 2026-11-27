"""Targeted software correctness checks for termination, truncation, GRU lifecycle, and reward accounting.

Uses isolated official non-combat ViZDoom fixtures only (no combat, no training runs, no mock envs).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from doom_env import action_space, make_env, observation_space
from doom_env import spaces as S
from submission.agent import DoomAgent
from submission.config import AgentConfig
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from training.behavioural_investigation import DecomposedProgressTracker
from training.checkpoint import verify_checkpoint
from training.config import TrainingConfig
from training.env_eval import NonCombatProgressTracker, get_noncombat_wad
from training.extended_runner import EpisodeAccountingTracker, _extract_noncombat_shaped_reward
from training.rollout import RolloutBuffer


def _step_action(*, forward: int = 0, use: int = 0) -> np.ndarray:
    act = np.zeros(len(S.BUTTONS), dtype=np.int8)
    act[0] = forward
    act[7] = use
    return act


def test_termination_vs_timeout_truncation_on_noncombat_fixtures():
    """Verify exact termination, timeout tick cap, post-done error, and clean reset lifecycle."""
    # 1. Corridor exit: genuine termination (term=True, trunc=False) before timeout cap
    env_corr = make_env(get_noncombat_wad("corridor_exit"), "MAP01", episode_ticks=400, render_buffers=False)
    try:
        _, info0 = env_corr.reset(seed=0)
        assert info0["tic"] == 1
        steps = 0
        while True:
            _, rew, term, trunc, info = env_corr.step(_step_action(forward=1))
            steps += 1
            if term or trunc:
                priv = env_corr.privileged_state()
                assert term is True and trunc is False
                assert rew == pytest.approx(1.0)
                assert info["exit_reached"] is True and priv["exit_reached"] is True
                assert priv["timeout"] is False and priv["dead"] is False
                assert steps < 400 // S.FRAME_SKIP
                with pytest.raises(RuntimeError):
                    env_corr.step(_step_action(forward=1))
                break
        # Clean reset restores initial tic
        _, info_re = env_corr.reset(seed=0)
        assert info_re["tic"] == 1
    finally:
        env_corr.close()

    # 2. Locked door with no key / idle: exact timeout truncation (term=False, trunc=True) at tick cap
    env_lock = make_env(get_noncombat_wad("locked_no_key"), "MAP01", episode_ticks=80, render_buffers=False)
    try:
        _, _ = env_lock.reset(seed=0)
        steps = 0
        while True:
            _, rew, term, trunc, info = env_lock.step(_step_action(forward=1, use=steps % 2))
            steps += 1
            if term or trunc:
                priv = env_lock.privileged_state()
                assert term is False and trunc is True
                assert rew == pytest.approx(0.0)
                assert info["exit_reached"] is False and priv["exit_reached"] is False
                assert priv["timeout"] is True and priv["dead"] is False
                assert steps == 80 // S.FRAME_SKIP
                assert priv["tic"] == 81
                break
    finally:
        env_lock.close()


def test_timeout_truncation_vs_rollout_cutoff_gae_bootstrapping():
    """Verify how RolloutBuffer handles done=True (timeout/exit) vs done=False (rollout cutoff)."""
    cfg = TrainingConfig()
    buf = RolloutBuffer(num_steps=4, num_envs=1, obs_dim=cfg.agent.sensor_input_dim, hidden_dim=cfg.agent.gru_hidden, action_dim=cfg.agent.num_actions)
    obs = torch.zeros(1, cfg.agent.sensor_input_dim)
    h = torch.zeros(1, cfg.agent.gru_hidden)
    act = torch.zeros(1, cfg.agent.num_actions)
    logp = torch.zeros(1)

    # Case A: timeout truncation sets done=True -> GAE zeros terminal bootstrap (does not add gamma*last_val)
    for t in range(4):
        buf.add(obs, h, act, logp, [0.5], [t == 3], torch.tensor([1.0]))
    buf.compute_gae(torch.tensor([10.0]), gamma=0.99, gae_lambda=0.95)
    assert float(buf.returns[3, 0]) == pytest.approx(0.5)

    # Case B: unfinished rollout cutoff (done=False at step 3) -> GAE bootstraps last_val cleanly
    buf.reset()
    for t in range(4):
        buf.add(obs, h, act, logp, [0.5], [False], torch.tensor([1.0]))
    buf.compute_gae(torch.tensor([10.0]), gamma=0.99, gae_lambda=0.95)
    assert float(buf.returns[3, 0]) == pytest.approx(0.5 + 0.99 * 10.0)


def test_recurrent_state_lifecycle_and_bptt_reset_equivalence():
    """Confirm DoomAgent.reset() and RolloutBuffer/PPO BPTT hidden masking match step-by-step across resets."""
    torch.manual_seed(0)
    cfg = TrainingConfig()
    model = DoomPolicyNetwork(cfg.agent).eval()

    # Run two short fixtures sequentially into a single RolloutBuffer of length 16 (2 chunks of 8)
    # Force an episode boundary inside chunk 0 (step 3) and exact chunk boundary (step 7)
    buf = RolloutBuffer(16, 1, cfg.agent.sensor_input_dim, cfg.agent.gru_hidden, cfg.agent.num_actions)
    rollout_logits: list[torch.Tensor] = []
    rollout_values: list[torch.Tensor] = []

    env = make_env(get_noncombat_wad("door_puzzle"), "MAP01", episode_ticks=200, render_buffers=False)
    try:
        obs, _ = env.reset(seed=1)
        hidden = torch.zeros((1, cfg.agent.gru_hidden), dtype=torch.float32)
        with torch.no_grad():
            for t in range(16):
                x = preprocess_observation(obs, cfg.agent, "cpu").unsqueeze(0)
                logits, val, next_h = model(x, hidden)
                rollout_logits.append(logits.squeeze(0).clone())
                rollout_values.append(val.squeeze(0).squeeze(-1).clone())
                act = torch.zeros(1, cfg.agent.num_actions)
                act[0, 0] = 1.0
                act[0, 7] = float(t % 2)
                obs, _, term, trunc, _ = env.step(act.squeeze(0).numpy().astype(np.int8))
                # Trigger boundary resets mid-chunk (t=3), on chunk edge (t=7), or real env done
                done = term or trunc or (t in (3, 7))
                buf.add(x, hidden, act, torch.zeros(1), [0.1], [done], val.squeeze(-1))
                if done:
                    obs, _ = env.reset(seed=2 + t)
                    hidden = torch.zeros((1, cfg.agent.gru_hidden), dtype=torch.float32)
                else:
                    hidden = next_h
        buf.compute_gae(torch.zeros(1), cfg.gamma, cfg.gae_lambda)
    finally:
        env.close()

    # Reconstruct exact PPOTrainer BPTT unroll over deterministic ordered chunks (generator unused with manual slice parity)
    for t0 in (0, 8):
        obs_seq = buf.obs[t0 : t0 + 8, 0:1]
        done_seq = buf.dones[t0 : t0 + 8, 0]
        h = buf.hiddens[t0, 0:1].clone()
        with torch.no_grad():
            enc = model.encoder(obs_seq.reshape(8, -1)).reshape(8, 1, -1)
            for dt in range(8):
                if dt > 0:
                    h = h * (1.0 - done_seq[dt - 1]).view(1, 1)
                h = model.gru(enc[dt], h)
                lg = model.policy_head(h).squeeze(0)
                vl = model.value_head(h).squeeze(0).squeeze(-1)
                assert torch.allclose(lg, rollout_logits[t0 + dt], atol=1e-5)
                assert torch.allclose(vl, rollout_values[t0 + dt], atol=1e-5)

    # Also verify DoomAgent lifecycle across two fixtures without weights contamination
    agent = DoomAgent(observation_space(), action_space(), "cpu")
    e1 = make_env(get_noncombat_wad("corridor_exit"), "MAP01", episode_ticks=80, render_buffers=True)
    e2 = make_env(get_noncombat_wad("empty_room"), "MAP01", episode_ticks=80, render_buffers=True)
    try:
        o1, _ = e1.reset(seed=0)
        agent.reset()
        assert agent.hidden is None
        a_first = agent.act(o1)
        h_after = agent.hidden.clone()
        o2, _ = e2.reset(seed=0)
        _ = agent.act(o2)
        agent.reset()
        assert agent.hidden is None
        o1b, _ = e1.reset(seed=0)
        a_second = agent.act(o1b)
        np.testing.assert_array_equal(a_first, a_second)
        assert torch.allclose(h_after, agent.hidden, atol=1e-6)
    finally:
        e1.close()
        e2.close()


def test_reward_accounting_and_auto_close_bounce_defect_on_door_puzzle():
    """Verify single-shot key/door accounting AND expose auto-closing door penalty leakage."""
    # 1. Locked door without key yields zero door progress / bounce rewards
    env_lock = make_env(get_noncombat_wad("locked_no_key"), "MAP01", episode_ticks=120, render_buffers=False)
    try:
        _, _ = env_lock.reset(seed=0)
        dec = DecomposedProgressTracker()
        dec.reset(env_lock.privileged_state())
        for step in range(25):
            _, _, term, trunc, info = env_lock.step(_step_action(forward=1, use=step % 2))
            dec.step(env_lock.privileged_state(), exit_reached=bool(info.get("exit_reached", False)))
            if term or trunc:
                break
        assert dec.totals.r_key == 0.0
        assert dec.totals.r_door_start == 0.0
        assert dec.totals.r_door_open == 0.0
        assert dec.totals.r_door_bounce == 0.0
    finally:
        env_lock.close()

    # 2. Door puzzle: open door ONCE cleanly, then stay idle (USE=0) past 150 Doom tics.
    # Confirms confirmed defect: NonCombatProgressTracker applies bounce penalties (-0.15)
    # while the already-opened Doom door auto-closes automatically after its 150-tic timer.
    env_door = make_env(get_noncombat_wad("door_puzzle"), "MAP01", episode_ticks=500, render_buffers=False)
    try:
        _, _ = env_door.reset(seed=0)
        dec = DecomposedProgressTracker()
        tracker = NonCombatProgressTracker()
        p0 = env_door.privileged_state()
        dec.reset(p0)
        tracker.reset(p0)
        bounces_while_idle = 0
        opened = False
        started = False

        priv_curr = p0
        for step in range(120):
            # Walk east to the door and toggle USE only until the door starts opening; then stay completely idle (USE=0)
            if not started and priv_curr["x"] < 230.0:
                act = _step_action(forward=1, use=0)
            elif not started:
                act = _step_action(forward=0, use=step % 2)
            else:
                act = _step_action(forward=0, use=0)

            _, _, term, trunc, info = env_door.step(act)
            priv = env_door.privileged_state()
            priv_curr = priv
            ex = bool(info.get("exit_reached", False))
            r_dec, d_step = dec.step(priv, exit_reached=ex)
            r_ref = tracker.step_reward(priv, exit_reached=ex)
            assert r_dec == pytest.approx(r_ref, abs=1e-6)
            if dec.totals.r_door_start > 0.0:
                started = True
            if dec.totals.r_door_open > 0.0:
                opened = True
            if opened and act[7] == 0 and d_step.r_door_bounce < 0.0:
                bounces_while_idle += 1
            if term or trunc:
                break

        print(
            f"\n[Door Idle Audit] started={started} opened={opened} "
            f"bounces_while_idle={bounces_while_idle} r_bounce={dec.totals.r_door_bounce:.2f}"
        )

        assert opened is True
        assert dec.totals.r_door_start == pytest.approx(1.5)
        assert dec.totals.r_door_open == pytest.approx(1.5)
        # Confirmed software accounting defect: auto-closure penalizes the agent despite USE=0
        assert bounces_while_idle >= 5
        assert dec.totals.r_door_bounce <= -0.75
    finally:
        env_door.close()


def test_training_reward_helper_and_checkpoint_preservation():
    """Verify _extract_noncombat_shaped_reward time bonus and verify all 41 preserved checkpoints."""
    env = make_env(get_noncombat_wad("corridor_exit"), "MAP01", episode_ticks=400, render_buffers=False)
    try:
        _, _ = env.reset(seed=0)
        t_ref = NonCombatProgressTracker()
        t_fn = NonCombatProgressTracker()
        p0 = env.privileged_state()
        t_ref.reset(p0)
        t_fn.reset(p0)
        step_idx = 0
        while True:
            _, _, term, trunc, info = env.step(_step_action(forward=1))
            step_idx += 1
            priv = env.privileged_state()
            ex = bool(info.get("exit_reached", False))
            r_eval = t_ref.step_reward(priv, exit_reached=ex)
            r_train = _extract_noncombat_shaped_reward(
                t_fn, priv, exit_reached=ex, step_idx=step_idx, episode_ticks=400,
            )
            if ex:
                max_steps = 400 / S.FRAME_SKIP
                expected_bonus = 6.0 + 1.5 * max(0.0, 1.0 - step_idx / max_steps)
                assert r_train - (r_eval - 3.0) == pytest.approx(expected_bonus, abs=1e-6)
                break
            else:
                assert r_train == pytest.approx(r_eval, abs=1e-6)
            if term or trunc:
                break
    finally:
        env.close()

    pts = sorted(Path("training/experiments").glob("**/*.pt"))
    assert len(pts) == 41
    for p in pts:
        verify_checkpoint(p)
