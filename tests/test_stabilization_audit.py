"""Stabilization audit & regression tests (non-game numerical stability, metric accounting, and checkpoint integrity)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.distributions import Bernoulli

from submission.model import DoomPolicyNetwork
from training.checkpoint import verify_checkpoint
from training.config import TrainingConfig
from training.extended_runner import EpisodeAccountingTracker, run_extended_research
from training.ppo import PPOTrainer
from training.rollout import RolloutBuffer
from training.seed import set_seed


def _build_adversarial_negative_advantage_buffer(
    model: DoomPolicyNetwork,
    cfg: TrainingConfig,
    *,
    num_steps: int = 32,
    zero_combat_buttons: bool = True,
) -> RolloutBuffer:
    """Create a deterministic synthetic buffer with strong negative advantages and masked combat buttons."""
    set_seed(123, deterministic=True)
    buf = RolloutBuffer(
        num_steps=num_steps,
        num_envs=1,
        obs_dim=cfg.agent.sensor_input_dim,
        hidden_dim=cfg.agent.gru_hidden,
        action_dim=cfg.agent.num_actions,
    )
    h = torch.zeros(1, cfg.agent.gru_hidden, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(99)
    with torch.no_grad():
        for step in range(num_steps):
            obs = torch.randn(1, cfg.agent.sensor_input_dim, generator=gen) * 0.5
            logits, val, next_h = model(obs, h)
            dist = Bernoulli(logits=logits)
            act = dist.sample()
            if zero_combat_buttons:
                # Simulate the exact unmasked zeroing bug: act[:, [6, 8]] forced to 0
                act[:, 6] = 0.0
                act[:, 8] = 0.0
            logp = dist.log_prob(act).sum(dim=-1)
            # Negative rewards early, large positive outlier at last step so normalized adv has sharp -/+ peaks
            rew = -2.0 if step % 3 == 0 else (8.0 if step == num_steps - 1 else 0.1)
            done = step == num_steps - 1
            buf.add(obs, h, act, logp, [rew], [done], val.squeeze(-1))
            h = torch.zeros_like(h) if done else next_h
        buf.compute_gae(torch.zeros(1), cfg.gamma, cfg.gae_lambda)
    return buf


def test_reproduce_kl_and_gradient_explosion_and_verify_stabilization():
    """Reproduces unstabilized PPO ratio/grad spike cleanly and verifies stabilized fix bounds it."""
    base_cfg = TrainingConfig()
    bad_cfg = replace(
        base_cfg,
        learning_rate=5e-2,  # deliberate aggressive LR to trigger within-update ratio drift fast
        ppo_epochs=6,
        entropy_coeff=0.05,
        rollout_steps=32,
    )

    # Bias inactive combat head [6, 8] high while zeroing actions -> triggers old/new logp ratio explosion
    set_seed(7, deterministic=True)
    unstab_model = DoomPolicyNetwork(bad_cfg.agent)
    with torch.no_grad():
        unstab_model.policy_head.bias[6] = 4.0
        unstab_model.policy_head.bias[8] = 4.0
    buf_bad = _build_adversarial_negative_advantage_buffer(unstab_model, bad_cfg, num_steps=32)

    unstab_trainer = PPOTrainer(
        unstab_model,
        bad_cfg,
        device="cpu",
        active_action_indices=None,
        target_kl=None,
        dual_clip=None,
        max_log_ratio=30.0,
    )
    peak_bad_kl = 0.0
    peak_bad_grad = 0.0
    for _ in range(6):
        st = unstab_trainer.update(buf_bad, seq_len=16, batch_seqs=1, generator=torch.Generator().manual_seed(1))
        peak_bad_kl = max(peak_bad_kl, st["approx_kl"])
        peak_bad_grad = max(peak_bad_grad, st["grad_norm"])

    assert peak_bad_kl > 50.0
    assert peak_bad_grad > 1e2

    # Now verify stabilized PPOTrainer (active mask + target_kl early-stop + dual_clip + log_ratio clamp)
    set_seed(7, deterministic=True)
    stab_model = DoomPolicyNetwork(bad_cfg.agent)
    with torch.no_grad():
        stab_model.policy_head.bias[6] = 4.0
        stab_model.policy_head.bias[8] = 4.0
    # Score initial old_logp over active non-combat buttons only, matching stabilized runner
    active = (0, 1, 2, 3, 4, 5, 7)
    mask = torch.zeros(bad_cfg.agent.num_actions)
    for i in active:
        mask[i] = 1.0
    buf_good = RolloutBuffer(32, 1, bad_cfg.agent.sensor_input_dim, bad_cfg.agent.gru_hidden, bad_cfg.agent.num_actions)
    h = torch.zeros(1, bad_cfg.agent.gru_hidden)
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for step in range(32):
            obs = torch.randn(1, bad_cfg.agent.sensor_input_dim, generator=gen) * 0.5
            logits, val, next_h = stab_model(obs, h)
            dist = Bernoulli(logits=logits)
            act = dist.sample()
            act[:, 6] = 0.0
            act[:, 8] = 0.0
            logp = (dist.log_prob(act) * mask.view(1, -1)).sum(dim=-1)
            rew = -2.0 if step % 3 == 0 else (8.0 if step == 31 else 0.1)
            done = step == 31
            buf_good.add(obs, h, act, logp, [rew], [done], val.squeeze(-1))
            h = torch.zeros_like(h) if done else next_h
        buf_good.compute_gae(torch.zeros(1), bad_cfg.gamma, bad_cfg.gae_lambda)

    stab_trainer = PPOTrainer(
        stab_model,
        bad_cfg,
        device="cpu",
        active_action_indices=active,
        target_kl=0.20,
        dual_clip=3.0,
        max_log_ratio=10.0,
    )
    for idx in range(6):
        st = stab_trainer.update(buf_good, seq_len=16, batch_seqs=1, generator=torch.Generator().manual_seed(1))
        if idx == 0:
            assert st["approx_kl"] <= 1.0
        assert st["grad_norm"] < 100.0
    assert peak_bad_kl > 10.0 * max(st["approx_kl"], 0.1)
    for p in stab_model.parameters():
        assert torch.isfinite(p).all()


def test_episode_accounting_prevents_silent_rollout_truncation_bias():
    """Incomplete rollout boundaries must be tracked distinctly and reflected in attempted exit rates."""
    acct = EpisodeAccountingTracker(window=20)
    # 1 fast exit followed by 9 rollout cutoffs (none reaching exit)
    acct.record_completed(12.0, exit_reached=True)
    for _ in range(9):
        acct.record_rollout_cutoff(2.0)

    s = acct.summary()
    assert s["completed_episodes"] == 1
    assert s["completed_exits"] == 1
    assert s["completed_timeouts"] == 0
    assert s["rollout_cutoffs"] == 9
    assert s["attempted_episodes"] == 10
    assert s["completed_exit_rate"] == 1.0
    assert s["attempted_exit_rate"] == pytest.approx(0.10)
    assert s["rolling_attempted_exit_rate"] == pytest.approx(0.10)

    # Also verify actual simulator timeout differs from rollout cutoff
    acct.record_completed(-1.0, exit_reached=False)
    s2 = acct.summary()
    assert s2["completed_episodes"] == 2
    assert s2["completed_timeouts"] == 1
    assert s2["rollout_cutoffs"] == 9
    assert s2["completed_exit_rate"] == pytest.approx(0.50)
    assert s2["attempted_exit_rate"] == pytest.approx(1.0 / 11.0, abs=1e-4)


def test_extended_runner_records_rollout_cutoffs_when_horizon_below_episode_cap(tmp_path: Path):
    """Short 32-step rollouts in long-tick ViZDoom maps must report non-zero rollout_cutoffs."""
    import csv

    run_dir = tmp_path / "cutoff_check"
    summary = run_extended_research(
        output_dir=run_dir,
        init_checkpoint=None,
        max_minutes=2.0,
        total_steps=64,
        rollout_steps=32,
        seq_len=16,
        batch_seqs=2,
        log_interval=32,
        save_interval=64,
        eval_interval=1024,  # skip periodic eval inside this fast unit test; test final eval on 1 fast map
        eval_seeds=(0,),
        device="cpu",
        eval_scenario_filter=("familiar_corridor_exit",),
    )
    acct = summary["episode_accounting"]
    assert acct["rollout_cutoffs"] >= 1
    rows = list(csv.DictReader((run_dir / "training_log.csv").open("r", encoding="utf-8")))
    assert len(rows) >= 1
    assert int(rows[-1]["rollout_cutoffs"]) >= 1
    if int(rows[-1]["episodes_total"]) == 0:
        assert float(rows[-1]["train_exit_attempted_20"]) == 0.0


def test_all_stabilization_and_historical_checkpoints_verified():
    exp = Path("training/experiments")
    required = [
        exp / "extended_vizdoom" / "checkpoints" / "best_dev.pt",
        exp / "extended_vizdoom" / "checkpoints" / "step_0032896.pt",
        exp / "extended_vizdoom" / "checkpoints" / "latest.pt",
        exp / "phase4_noncombat_doom" / "weights" / "agent.pt",
        exp / "phase3_toy_nav" / "weights" / "agent.pt",
    ]
    for p in required:
        if p.is_file():
            verify_checkpoint(p)
    for ckpt in sorted(exp.glob("**/*.pt")):
        verify_checkpoint(ckpt)
