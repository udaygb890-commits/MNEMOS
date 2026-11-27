"""Isolated verification tests for Farama MiniWorld non-violent 3D integration.

Uses ``pytest.importorskip("miniworld")`` so MNEMOS's production ``.venv``
skips gracefully while ``_ext_research_venv`` executes every test.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

miniworld = pytest.importorskip("miniworld")

from training.checkpoint import (  # noqa: E402
    inspect_checkpoint_safe,
    load_checkpoint,
    save_checkpoint,
    verify_checkpoint,
)
from training.external.miniworld_lab import (  # noqa: E402
    COMPATIBILITY_PROBE_ENVS,
    DEFAULT_OUTPUT_DIR,
    MiniWorldCNNGRU,
    MiniWorldConfig,
    MiniWorldTrainConfig,
    close_miniworld_env,
    preprocess_rgb,
    run_miniworld_experiment,
    validate_nonviolent_miniworld_env,
)


def test_miniworld_nonviolent_env_compatibility_and_determinism():
    for env_id in COMPATIBILITY_PROBE_ENVS:
        assert validate_nonviolent_miniworld_env(env_id) == env_id
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*infos returned by.*")
            env = gym.make(env_id)
            try:
                obs_a, _ = env.reset(seed=77)
                obs_b, _ = env.reset(seed=77)
                assert obs_a.shape == (60, 80, 3)
                assert obs_a.dtype == np.uint8
                assert isinstance(env.action_space, gym.spaces.Discrete)
                assert env.action_space.n == 3
                assert np.array_equal(obs_a, obs_b)

                nxt, reward, term, trunc, _ = env.step(2)
                assert nxt.shape == (60, 80, 3)
                assert np.isfinite(reward)
                assert isinstance(term, bool) and isinstance(trunc, bool)
            finally:
                close_miniworld_env(env)

    with pytest.raises(ValueError, match="outside the non-violent"):
        validate_nonviolent_miniworld_env("VizdoomDeathmatch-v0")


def test_miniworld_cnngru_reset_determinism_and_sequence_masking():
    torch.manual_seed(11)
    cfg = MiniWorldConfig(hidden_dim=64, num_actions=3)
    model = MiniWorldCNNGRU(cfg).eval()

    rng = np.random.default_rng(11)
    img_single = rng.integers(0, 256, size=(60, 80, 3), dtype=np.uint8)
    x_single = preprocess_rgb(img_single)
    assert x_single.shape == (1, 3, 60, 80)

    with torch.no_grad():
        l1, v1, h1 = model(x_single, None)
        l2, v2, h2 = model(x_single, model.init_hidden(1))
    torch.testing.assert_close(l1, l2)
    torch.testing.assert_close(v1, v2)
    torch.testing.assert_close(h1, h2)

    # Unbatched 3D input returns squeezed shapes.
    with torch.no_grad():
        l3, v3, h3 = model(img_single, None)
    assert l3.shape == (3,)
    assert v3.shape == (1,)
    assert h3.shape == (64,)

    # Verify episode boundary hidden reset inside forward_sequence.
    t_len, b_sz = 6, 2
    seq_a = torch.rand((t_len, b_sz, 3, 60, 80))
    seq_b = seq_a.clone()
    seq_b[:3, 0] = torch.rand((3, 3, 60, 80))  # Mutate env 0 before done at t=2
    dones = torch.zeros((t_len, b_sz))
    dones[2, 0] = 1.0  # Done after step t=2 resets hidden before step t=3
    init_h = model.init_hidden(b_sz)

    with torch.no_grad():
        la, va = model.forward_sequence(seq_a, init_h, dones)
        lb, vb = model.forward_sequence(seq_b, init_h, dones)

    torch.testing.assert_close(la[3:, 0], lb[3:, 0])
    torch.testing.assert_close(va[3:, 0], vb[3:, 0])
    assert not torch.allclose(la[:3, 0], lb[:3, 0])


def test_miniworld_cnngru_cpu_cuda_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available for CPU/CUDA parity check")

    torch.manual_seed(17)
    cfg = MiniWorldConfig()
    m_cpu = MiniWorldCNNGRU(cfg).to("cpu").eval()
    m_cuda = MiniWorldCNNGRU(cfg).to("cuda").eval()
    m_cuda.load_state_dict(m_cpu.state_dict())

    obs_u8 = np.random.default_rng(17).integers(0, 256, size=(4, 60, 80, 3), dtype=np.uint8)
    with torch.no_grad():
        lc, vc, hc = m_cpu(preprocess_rgb(obs_u8, "cpu"), None)
        lg, vg, hg = m_cuda(preprocess_rgb(obs_u8, "cuda"), None)

    torch.testing.assert_close(lc, lg.cpu(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(vc, vg.cpu(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(hc, hg.cpu(), atol=1e-3, rtol=1e-3)


def test_miniworld_smoke_training_and_sha256_checkpoint_reload(tmp_path: Path):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tcfg = MiniWorldTrainConfig(
        seed=7,
        num_envs=2,
        rollout_steps=32,
        num_updates=2,
        seq_len=16,
        batch_seqs=2,
        ppo_epochs=2,
        use_async_vec=False,
        eval_episodes=2,
        held_out_episodes=2,
        max_train_seconds=60.0,
    )
    res = run_miniworld_experiment(
        output_dir=tmp_path / "mw_smoke",
        train_cfg=tcfg,
        device=dev,
        run_compat_bench=False,
        seen_eval_envs=("MiniWorld-OneRoom-v0",),
        held_out_eval_envs=("MiniWorld-TMaze-v0",),
    )

    assert res["non_violent_only"] is True
    assert res["total_env_steps"] == 2 * 32 * 2
    assert res["checkpoints"]["restored_logit_max_diff"] == pytest.approx(0.0, abs=1e-6)

    ckpt_path = Path(res["checkpoints"]["trained_path"])
    sidecar_path = ckpt_path.with_suffix(".pt.sha256")
    assert ckpt_path.is_file() and sidecar_path.is_file()
    verify_checkpoint(ckpt_path)

    # Verify weights_only=True direct reload + parity with trained eval.
    reloaded = MiniWorldCNNGRU(MiniWorldConfig()).to(dev)
    ckpt = load_checkpoint(ckpt_path, reloaded, device=dev, verify=True)
    assert "model_state_dict" in ckpt
    assert (
        res["evaluations"]["restored_checkpoint_frozen"]["seen_deterministic"][
            "MiniWorld-OneRoom-v0"
        ]["mean_return"]
        == pytest.approx(
            res["evaluations"]["trained_frozen"]["seen_deterministic"][
                "MiniWorld-OneRoom-v0"
            ]["mean_return"],
            abs=1e-5,
        )
    )

    # Verify SHA-256 tamper protection rejects corrupted checkpoints.
    tampered = tmp_path / "tampered.pt"
    save_checkpoint(reloaded, tampered, metadata={"test": True})
    verify_checkpoint(tampered)
    raw = bytearray(tampered.read_bytes())
    raw[-1] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="integrity check failed"):
        verify_checkpoint(tampered)


def test_trained_miniworld_checkpoint_integrity_if_present():
    trained_ckpt = DEFAULT_OUTPUT_DIR / "miniworld_trained.pt"
    results_file = DEFAULT_OUTPUT_DIR / "miniworld_results.json"
    if not trained_ckpt.is_file():
        pytest.skip("trained MiniWorld experiment artifact not generated yet")

    verify_checkpoint(trained_ckpt)
    info = inspect_checkpoint_safe(trained_ckpt, verify_sidecar=True)
    assert info["parameter_count"] > 100_000
    assert info["sidecar_present"] is True

    reloaded = MiniWorldCNNGRU(MiniWorldConfig())
    ckpt = load_checkpoint(trained_ckpt, reloaded, device="cpu", verify=True)
    assert ckpt["metadata"]["stage"] == "trained"

    if results_file.is_file():
        data = json.loads(results_file.read_text(encoding="utf-8"))
        assert data["checkpoints"]["trained_sha256"] == info["sha256"]
        assert data["non_violent_only"] is True
