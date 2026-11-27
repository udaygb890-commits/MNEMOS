"""CPU-only verification tests for CleanRL-adapted utilities in MNEMOS."""

from __future__ import annotations

import ast
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from submission.config import AgentConfig
from submission.model import DoomPolicyNetwork
from training.checkpoint import inspect_checkpoint_safe, load_checkpoint, save_checkpoint
from training.config import TrainingConfig
from training.external.cleanrl_utils import (
    CLEANRL_COMMIT_SHA,
    CLEANRL_COMMIT_SHORT,
    REJECTED_CLEANRL_COMPONENTS,
    ClippedExperimentSpec,
    NormalizeRewardRMS,
    RunningMeanStd,
    SeedBundle,
    compute_ppo_diagnostics,
    explained_variance,
    init_actor_critic_heads,
    orthogonal_init,
    reproducible_seed_bundle,
)
from training.ppo import PPOTrainer
from training.rollout import RolloutBuffer

ROOT = Path(__file__).resolve().parents[1]
UTILS_PATH = ROOT / "training" / "external" / "cleanrl_utils.py"
FORBIDDEN_IMPORTS = {
    "tyro",
    "wandb",
    "tensorboard",
    "envpool",
    "gym",
    "cv2",
    "ale_py",
    "huggingface_hub",
    "optuna",
    "boto3",
    "docker",
    "psutil",
}


def test_cleanrl_provenance_and_no_rejected_dependencies():
    assert CLEANRL_COMMIT_SHA == "fe8d8a03c41a7ef5b523e2e354bd01c363e786bb"
    assert CLEANRL_COMMIT_SHORT == "fe8d8a0"
    assert {"tyro", "wandb", "tensorboard", "envpool", "gym==0.23.1"} <= set(
        REJECTED_CLEANRL_COMPONENTS
    )

    # Post-consolidation package hygiene & isolation invariants
    init_path = ROOT / "training" / "external" / "__init__.py"
    assert init_path.is_file()
    init_src = init_path.read_text(encoding="utf-8")
    init_tree = ast.parse(init_src)
    for node in ast.walk(init_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS
    ppo_src = (ROOT / "training" / "ppo.py").read_text(encoding="utf-8")
    assert "cleanrl" not in ppo_src.lower()

    tree = ast.parse(UTILS_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(FORBIDDEN_IMPORTS)

    for sub_py in (ROOT / "submission").rglob("*.py"):
        sub_tree = ast.parse(sub_py.read_text(encoding="utf-8"))
        for node in ast.walk(sub_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "cleanrl" not in alias.name.lower()
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "cleanrl" not in node.module.lower()


def test_orthogonal_init_and_actor_critic_heads():
    torch.manual_seed(0)
    lin_wide = orthogonal_init(nn.Linear(16, 8), std=math.sqrt(2.0), bias_const=0.25)
    gram_rows = lin_wide.weight @ lin_wide.weight.T
    torch.testing.assert_close(
        gram_rows, torch.eye(8) * 2.0, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(lin_wide.bias, torch.full((8,), 0.25))

    lin_tall = orthogonal_init(nn.Linear(6, 12, bias=False), std=0.5)
    gram_cols = lin_tall.weight.T @ lin_tall.weight
    torch.testing.assert_close(
        gram_cols, torch.eye(6) * 0.25, atol=1e-5, rtol=1e-5
    )
    assert lin_tall.bias is None

    conv = orthogonal_init(nn.Conv2d(3, 4, kernel_size=3), std=1.0, bias_const=-0.1)
    torch.testing.assert_close(conv.bias, torch.full((4,), -0.1))

    gru_cell = orthogonal_init(nn.GRUCell(8, 8), std=1.0, bias_const=0.0)
    torch.testing.assert_close(
        gru_cell.weight_ih.T @ gru_cell.weight_ih, torch.eye(8), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        gru_cell.weight_hh.T @ gru_cell.weight_hh, torch.eye(8), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(gru_cell.bias_ih, torch.zeros_like(gru_cell.bias_ih))

    with pytest.raises(ValueError, match="finite and > 0"):
        orthogonal_init(nn.Linear(4, 4), std=0.0)
    with pytest.raises(ValueError, match="finite"):
        orthogonal_init(nn.Linear(4, 4), bias_const=float("nan"))
    with pytest.raises(TypeError, match="neither .weight"):
        orthogonal_init(nn.ReLU())

    # MNEMOS DoomPolicyNetwork full initialization
    net = DoomPolicyNetwork(AgentConfig())
    summary = init_actor_critic_heads(net)
    assert summary == {
        "encoder_layers": 2,
        "recurrent_layers": 1,
        "policy_layers": 1,
        "value_layers": 1,
        "total_layers": 5,
    }
    torch.testing.assert_close(
        net.policy_head.weight @ net.policy_head.weight.T,
        torch.eye(9) * (0.01**2),
        atol=1e-6,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        net.value_head.weight @ net.value_head.weight.T,
        torch.eye(1),
        atol=1e-6,
        rtol=1e-5,
    )
    torch.testing.assert_close(net.policy_head.bias, torch.zeros(9))
    torch.testing.assert_close(net.value_head.bias, torch.zeros(1))

    # Multi-layer CleanRL-style Sequential heads: hidden layers sqrt(2), final heads 0.01 / 1.0
    actor_seq = nn.Sequential(nn.Linear(16, 8), nn.Tanh(), nn.Linear(8, 4))
    critic_seq = nn.Sequential(nn.Linear(16, 8), nn.Tanh(), nn.Linear(8, 1))
    seq_counts = init_actor_critic_heads(actor_seq, critic_seq)
    assert seq_counts["policy_layers"] == 2 and seq_counts["value_layers"] == 2
    torch.testing.assert_close(
        actor_seq[0].weight @ actor_seq[0].weight.T, torch.eye(8) * 2.0, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        actor_seq[2].weight @ actor_seq[2].weight.T, torch.eye(4) * (0.01**2), atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        critic_seq[2].weight @ critic_seq[2].weight.T, torch.eye(1), atol=1e-6, rtol=1e-5
    )


def test_explained_variance_exact_and_zero_variance_safe():
    y_true = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert explained_variance(y_true, y_true) == pytest.approx(1.0)

    y_mean = np.full_like(y_true, np.mean(y_true))
    assert explained_variance(y_mean, y_true) == pytest.approx(0.0)

    y_pred = torch.tensor([1.0, 2.0, 3.0, 5.0])
    expected = 1.0 - np.var(y_true - y_pred.numpy()) / np.var(y_true)
    assert explained_variance(y_pred, y_true) == pytest.approx(float(expected))

    # Zero-variance returns must yield NaN cleanly with zero RuntimeWarnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ev_const = explained_variance(torch.tensor([1.0, 2.0, 3.0]), torch.full((3,), 5.0))
        ev_single = explained_variance([2.0], [2.0])
    assert math.isnan(ev_const) and math.isnan(ev_single)
    assert not caught

    # Non-finite input produces NaN cleanly; empty or mismatched size fails loudly
    assert math.isnan(explained_variance([1.0, float("nan")], [1.0, 2.0]))
    with pytest.raises(ValueError, match="non-empty"):
        explained_variance([], [])
    with pytest.raises(ValueError, match="size mismatch"):
        explained_variance([1.0, 2.0], [1.0, 2.0, 3.0])


def test_running_mean_std_and_normalize_reward_rms(tmp_path):
    rng = np.random.default_rng(7)
    data1 = rng.normal(loc=3.0, scale=2.0, size=(32, 4))
    data2 = rng.normal(loc=3.0, scale=2.0, size=(48, 4))
    combined = np.concatenate([data1, data2], axis=0)

    rms = RunningMeanStd(shape=(4,), epsilon=1e-6)
    rms.update(data1)
    rms.update(torch.from_numpy(data2).to(torch.float32))
    np.testing.assert_allclose(rms.mean, combined.mean(axis=0), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(rms.var, combined.var(axis=0), atol=1e-3, rtol=1e-3)

    # Constant feature + clipping guard + update=False immutability
    const_rms = RunningMeanStd(shape=(2,), epsilon=1e-4)
    const_rms.update(np.full((10, 2), 5.0))
    snap_count = const_rms.count
    extreme = torch.tensor([[1e6, -1e6]], dtype=torch.float32)
    clipped = const_rms.normalize(extreme, update=False, eps=1e-8, clip=5.0)
    assert isinstance(clipped, torch.Tensor) and clipped.dtype == torch.float32
    torch.testing.assert_close(clipped, torch.tensor([[5.0, -5.0]], dtype=torch.float32))
    assert const_rms.count == snap_count

    # Non-finite hardening on RunningMeanStd
    with pytest.raises(FloatingPointError, match="non-finite"):
        rms.update(np.array([[1.0, np.nan, 0.0, 0.0]]))
    with pytest.raises(FloatingPointError, match="non-finite"):
        rms.normalize(torch.tensor([[1.0, float("inf"), 0.0, 0.0]]))
    with pytest.raises(FloatingPointError, match="non-finite"):
        rms.update_from_moments(np.zeros(4), np.full(4, np.nan), 2.0)

    # PyTorch weights_only=True persistence for RunningMeanStd
    rms_pt = tmp_path / "rms.pt"
    torch.save(rms.state_dict(), rms_pt)
    loaded_rms_sd = torch.load(rms_pt, map_location="cpu", weights_only=True)
    rms_restored = RunningMeanStd(shape=(4,), epsilon=1e-6)
    rms_restored.load_state_dict(loaded_rms_sd)
    np.testing.assert_allclose(rms_restored.mean, rms.mean)
    np.testing.assert_allclose(rms_restored.var, rms.var)
    assert rms_restored.count == pytest.approx(rms.count)

    # NormalizeRewardRMS with per-env done resets & clipping
    rew_norm = NormalizeRewardRMS(num_envs=2, gamma=0.99, clip=2.5)
    out1 = rew_norm.normalize(np.array([1.0, 2.0]), dones=np.array([True, False]))
    assert out1.shape == (2,) and np.isfinite(out1).all()
    assert rew_norm.returns[0] == 0.0  # env 0 reset on done=True
    assert rew_norm.returns[1] == pytest.approx(2.0)

    seq_rews = torch.tensor([[0.5, 1.0], [1000.0, -1000.0], [0.2, 0.3]], dtype=torch.float32)
    seq_dones = torch.tensor([[False, False], [False, True], [False, False]])
    out_seq = rew_norm(seq_rews, seq_dones)
    assert isinstance(out_seq, torch.Tensor) and out_seq.dtype == torch.float32
    assert out_seq.shape == (3, 2)
    assert float(out_seq.abs().max()) <= 2.5 + 1e-6

    # Non-finite hardening on NormalizeRewardRMS
    with pytest.raises(FloatingPointError, match="non-finite"):
        rew_norm.normalize(np.array([np.nan, 1.0]))
    with pytest.raises(FloatingPointError, match="non-finite"):
        rew_norm.normalize(np.array([1.0, 1.0]), dones=np.array([0.0, float("inf")]))

    # State persistence via both torch.load(weights_only=True) and JSON metadata
    norm_pt = tmp_path / "rew_norm.pt"
    torch.save(rew_norm.state_dict(), norm_pt)
    rew_restored = NormalizeRewardRMS(num_envs=2, gamma=0.99, clip=2.5)
    rew_restored.load_state_dict(torch.load(norm_pt, map_location="cpu", weights_only=True))
    np.testing.assert_allclose(
        rew_restored.normalize(np.array([0.4, -0.3]), update=False),
        rew_norm.normalize(np.array([0.4, -0.3]), update=False),
    )

    meta_json = json.loads(json.dumps(rew_norm.to_metadata_dict()))
    rew_from_json = NormalizeRewardRMS(num_envs=2)
    rew_from_json.load_state_dict(meta_json)
    assert rew_from_json.return_rms.count == pytest.approx(rew_norm.return_rms.count)

    with pytest.raises(ValueError, match="num_envs mismatch"):
        NormalizeRewardRMS(num_envs=3).load_state_dict(meta_json)

    # Scalar mode (num_envs=1) and update=False immutability
    scalar_norm = NormalizeRewardRMS(num_envs=1, gamma=0.95, clip=5.0)
    _ = scalar_norm.normalize(2.0, dones=False, update=True)
    snap_rms_count = scalar_norm.return_rms.count
    snap_ret = float(scalar_norm.returns[0])
    _ = scalar_norm.normalize(4.0, dones=True, update=False)
    assert scalar_norm.return_rms.count == snap_rms_count
    assert float(scalar_norm.returns[0]) == snap_ret


def test_compute_ppo_diagnostics_and_mnemos_ppo_trainer_compat(tmp_path):
    # Exact diagnostics checks
    lp = torch.tensor([0.0, 0.0, 0.0, 0.0])
    diag_zero = compute_ppo_diagnostics(
        logprobs=lp,
        old_logprobs=lp,
        advantages=torch.tensor([1.0]),
        values=torch.tensor([1.0, 2.0, 3.0, 4.0]),
        returns=torch.tensor([1.0, 2.0, 3.0, 4.0]),
        clip_coef=0.2,
    )
    assert diag_zero["approx_kl"] == pytest.approx(0.0)
    assert diag_zero["clipfrac"] == pytest.approx(0.0)
    assert diag_zero["explained_variance"] == pytest.approx(1.0)
    assert diag_zero["advantage_std"] == pytest.approx(0.0)
    assert diag_zero["all_finite"] is True

    # Finite zero-variance returns yields NaN explained_variance while all_finite stays True
    diag_const_ret = compute_ppo_diagnostics(
        logprobs=torch.tensor([0.3, -0.3, 0.0, 0.0]),
        old_logprobs=torch.zeros(4),
        advantages=torch.tensor([-1.0, 1.0, -1.0, 1.0]),
        values=torch.tensor([0.5, 0.5, 0.5, 0.5]),
        returns=torch.ones(4),
        clip_coef=0.2,
    )
    assert diag_const_ret["clipfrac"] == pytest.approx(0.5)
    assert diag_const_ret["advantage_std"] == pytest.approx(1.0)
    assert math.isnan(diag_const_ret["explained_variance"])
    assert diag_const_ret["all_finite"] is True

    # Non-finite input and overflow handling
    diag_nan = compute_ppo_diagnostics(
        logprobs=torch.tensor([0.0, float("nan")]),
        old_logprobs=torch.zeros(2),
        advantages=torch.tensor([1.0, 2.0]),
        values=torch.tensor([1.0, 2.0]),
        returns=torch.tensor([1.0, 2.0]),
        clip_coef=0.2,
    )
    assert diag_nan["all_finite"] is False

    diag_overflow = compute_ppo_diagnostics(
        logprobs=torch.tensor([1000.0, 0.0]),
        old_logprobs=torch.zeros(2),
        advantages=torch.tensor([1.0, 2.0]),
        values=torch.tensor([1.0, 2.0]),
        returns=torch.tensor([1.0, 2.0]),
        clip_coef=0.2,
    )
    assert diag_overflow["all_finite"] is False

    # End-to-end synthetic compatibility with untouched MNEMOS PPOTrainer + checkpointing
    spec = ClippedExperimentSpec(
        exp_name="cleanrl_mnemos_bridge_smoke",
        seed=123,
        rollout_steps=8,
        batch_size=2,
        num_envs=2,
        update_epochs=2,
        clip_coef=0.2,
        normalize_rewards=True,
        orthogonal_init=True,
    )
    bundle = reproducible_seed_bundle(spec.seed, deterministic=spec.deterministic)
    cfg = spec.to_training_config()
    assert isinstance(cfg, TrainingConfig)

    model = DoomPolicyNetwork(cfg.agent)
    init_actor_critic_heads(model)
    trainer = PPOTrainer(model, cfg, device="cpu")
    rew_norm = NormalizeRewardRMS(num_envs=cfg.num_envs, gamma=cfg.gamma, clip=spec.reward_clip)

    buf = RolloutBuffer(
        num_steps=cfg.rollout_steps,
        num_envs=cfg.num_envs,
        obs_dim=cfg.agent.sensor_input_dim,
        hidden_dim=cfg.agent.gru_hidden,
        action_dim=cfg.agent.num_actions,
    )
    hidden = torch.zeros(cfg.num_envs, cfg.agent.gru_hidden, dtype=torch.float32)
    for t in range(cfg.rollout_steps):
        obs = torch.randn(cfg.num_envs, cfg.agent.sensor_input_dim, generator=bundle.torch_generator)
        actions, old_logp, values, next_hidden = trainer.act_step(obs, hidden)
        raw_rew = bundle.numpy_rng.normal(0.1, 0.5, size=(cfg.num_envs,))
        dones = np.array([t == cfg.rollout_steps - 1, False], dtype=np.float32)
        scaled_rew = rew_norm.normalize(raw_rew, dones=dones)
        buf.add(obs, hidden, actions, old_logp, scaled_rew, dones, values)
        hidden = next_hidden * torch.from_numpy((1.0 - dones)[:, None])

    last_val = trainer.evaluate_value(
        torch.zeros(cfg.num_envs, cfg.agent.sensor_input_dim), hidden
    )
    buf.compute_gae(last_val, cfg.gamma, cfg.gae_lambda)

    ppo_metrics = trainer.update(buf, seq_len=4, batch_seqs=2, generator=bundle.torch_generator)
    assert all(math.isfinite(v) for v in ppo_metrics.values())

    # Evaluate post-update policy logprobs across rollout batch and compute diagnostics
    with torch.no_grad():
        obs_flat = buf.obs.reshape(-1, cfg.agent.sensor_input_dim)
        hid_flat = buf.hiddens.reshape(-1, cfg.agent.gru_hidden)
        act_flat = buf.actions.reshape(-1, cfg.agent.num_actions)
        logits_new, vals_new, _ = model(obs_flat, hid_flat)
        new_logp = torch.distributions.Bernoulli(logits=logits_new).log_prob(act_flat).sum(dim=-1)

    diag = compute_ppo_diagnostics(
        logprobs=new_logp,
        old_logprobs=buf.log_probs,
        advantages=buf.advantages,
        values=vals_new,
        returns=buf.returns,
        clip_coef=cfg.ppo_clip,
    )
    assert diag["all_finite"] is True
    assert diag["approx_kl"] >= -1e-12
    assert 0.0 <= diag["clipfrac"] <= 1.0

    # Save and verify checkpoint via MNEMOS training.checkpoint (weights_only=True + SHA-256)
    ckpt_path = tmp_path / "bridge.pt"
    meta = spec.to_checkpoint_metadata(
        seed_bundle=bundle,
        extra={"reward_rms": rew_norm.to_metadata_dict(), "diagnostics": diag},
    )
    digest = save_checkpoint(model, ckpt_path, optimizer=trainer.optimizer, metadata=meta)
    assert len(digest) == 64
    info = inspect_checkpoint_safe(ckpt_path, verify_sidecar=True)
    assert info["metadata"]["cleanrl_commit"] == CLEANRL_COMMIT_SHA
    assert info["metadata"]["seed_bundle"]["seed"] == spec.seed

    model_reload = DoomPolicyNetwork(cfg.agent)
    loaded = load_checkpoint(ckpt_path, model_reload, device="cpu", verify=True)
    assert loaded["metadata"]["clipped_spec"]["exp_name"] == "cleanrl_mnemos_bridge_smoke"
    for p1, p2 in zip(model.parameters(), model_reload.parameters()):
        torch.testing.assert_close(p1, p2)


def test_clipped_experiment_spec_and_reproducible_seed_bundle(tmp_path):
    spec = ClippedExperimentSpec(seed=99, clip_coef=0.15, target_kl=0.02, normalize_rewards=True)
    spec_path = spec.save_json(tmp_path / "spec.json")
    restored = ClippedExperimentSpec.load_json(spec_path)
    assert restored == spec
    assert ClippedExperimentSpec.from_json(spec.to_json()) == spec

    cfg = spec.to_training_config()
    roundtrip_spec = ClippedExperimentSpec.from_training_config(
        cfg, exp_name=spec.exp_name, target_kl=spec.target_kl, normalize_rewards=True
    )
    assert roundtrip_spec == spec

    # Reject CleanRL-coupled runtime keys and invalid schema/bounds
    for bad_key in ("wandb_project_name", "tyro", "envpool", "track", "env_id"):
        with pytest.raises(ValueError, match="rejected CleanRL-coupled"):
            ClippedExperimentSpec.from_dict({bad_key: "bad"})
    with pytest.raises(ValueError, match="unknown ClippedExperimentSpec"):
        ClippedExperimentSpec.from_dict({"unexpected_field": 1})
    with pytest.raises(ValueError, match="clip_coef"):
        ClippedExperimentSpec(clip_coef=1.5)
    with pytest.raises(TypeError, match="integer"):
        ClippedExperimentSpec(seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="source_commit"):
        ClippedExperimentSpec(source_commit="not-a-sha")
    with pytest.raises(ValueError, match="invalid ClippedExperimentSpec JSON"):
        ClippedExperimentSpec.from_json("{bad json")
    with pytest.raises(TypeError, match="expected mapping"):
        ClippedExperimentSpec.from_json("[1, 2, 3]")
    with pytest.raises(ValueError, match="at least one"):
        init_actor_critic_heads()
    with pytest.raises(ValueError, match="size mismatch"):
        compute_ppo_diagnostics([0.0, 0.0], [0.0], [1.0], [1.0], [1.0], 0.2)
    with pytest.raises(ValueError, match="finite and >= 0"):
        compute_ppo_diagnostics([0.0], [0.0], [1.0], [1.0], [1.0], -0.1)

    # Deterministic seed bundle repeatability + RNG state save/restore
    b1 = reproducible_seed_bundle(4242, deterministic=True)
    assert isinstance(b1, SeedBundle)
    draw_t1 = torch.randn(4, 4, generator=b1.torch_generator)
    draw_g1 = torch.randn(4)
    draw_np1 = b1.numpy_rng.random(5)
    draw_py1 = [b1.py_random.random() for _ in range(3)]
    net1 = DoomPolicyNetwork(AgentConfig())
    init_actor_critic_heads(net1)

    b2 = reproducible_seed_bundle(4242, deterministic=True)
    draw_t2 = torch.randn(4, 4, generator=b2.torch_generator)
    draw_g2 = torch.randn(4)
    draw_np2 = b2.numpy_rng.random(5)
    draw_py2 = [b2.py_random.random() for _ in range(3)]
    net2 = DoomPolicyNetwork(AgentConfig())
    init_actor_critic_heads(net2)

    torch.testing.assert_close(draw_t1, draw_t2)
    torch.testing.assert_close(draw_g1, draw_g2)
    np.testing.assert_array_equal(draw_np1, draw_np2)
    assert draw_py1 == draw_py2
    for p1, p2 in zip(net1.parameters(), net2.parameters()):
        torch.testing.assert_close(p1, p2)

    # Save & restore RNG state cleanly with weights_only=True
    rng_path = tmp_path / "rng.pt"
    torch.save(b2.rng_state_dict(), rng_path)
    expected_next_gen = torch.randn(3, generator=b2.torch_generator)
    expected_next_global = torch.randn(3)

    _ = torch.randn(10, generator=b2.torch_generator)
    _ = torch.randn(10)
    b2.load_rng_state_dict(torch.load(rng_path, map_location="cpu", weights_only=True))
    torch.testing.assert_close(torch.randn(3, generator=b2.torch_generator), expected_next_gen)
    torch.testing.assert_close(torch.randn(3), expected_next_global)
