"""Phase 2 foundation tests for training utilities, schemas, and toy-env smoke runs."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from doom_env import make_env

from submission.agent import DoomAgent
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from tests.fixtures import fixture_wad
from training.checkpoint import load_checkpoint, save_checkpoint, verify_checkpoint
from training.config import TrainingConfig
from training.logger import ExperimentLogger
from training.profiling import (
    gpu_memory_snapshot,
    measure_latency,
    measure_time,
    reset_gpu_stats,
)
from training.seed import get_experiment_metadata, set_seed
from training.validation import validate_action, validate_observation

ROOT = Path(__file__).resolve().parents[1]


def _valid_obs() -> dict:
    return {
        "rgb": np.zeros((120, 160, 3), dtype=np.uint8),
        "depth": np.zeros((120, 160), dtype=np.uint8),
        "vitals": np.zeros((17,), dtype=np.float32),
        "rays": {
            "distance": np.full((64,), 0.5, dtype=np.float32),
            "hit_type": np.zeros((64,), dtype=np.int64),
        },
        "visible_entities": {
            "features": np.zeros((32, 5), dtype=np.float32),
            "entity_type": np.zeros((32,), dtype=np.int64),
            "mask": np.zeros((32,), dtype=np.int8),
        },
    }


# ---------------------------------------------------------------------------
# 1. Config & Seed & Metadata
# ---------------------------------------------------------------------------
def test_training_config_no_shadowing_when_training_first_on_sys_path():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT / 'training')!r})\n"
        "import config\n"
        "assert hasattr(config, 'TrainingConfig')\n"
        "from submission.config import AgentConfig\n"
        "assert config.TrainingConfig().agent == AgentConfig()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=30, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr


def test_seed_reproducibility_and_metadata():
    set_seed(777, deterministic=True)
    a1 = np.random.rand(5)
    t1 = torch.randn(4, 4)
    m1 = DoomPolicyNetwork(TrainingConfig().agent)

    set_seed(777, deterministic=True)
    a2 = np.random.rand(5)
    t2 = torch.randn(4, 4)
    m2 = DoomPolicyNetwork(TrainingConfig().agent)

    np.testing.assert_array_equal(a1, a2)
    torch.testing.assert_close(t1, t2)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        torch.testing.assert_close(p1, p2)

    meta = get_experiment_metadata(777)
    for key in ("seed", "python", "torch", "numpy", "cuda_available", "platform", "contract_version"):
        assert key in meta
    assert meta["seed"] == 777


# ---------------------------------------------------------------------------
# 2. Schema Validation
# ---------------------------------------------------------------------------
def test_validate_observation_catches_errors():
    assert validate_observation(_valid_obs()) == []
    assert validate_observation("not-a-dict")

    obs_missing = _valid_obs()
    del obs_missing["vitals"]
    assert any("missing" in e for e in validate_observation(obs_missing))

    obs_nan = _valid_obs()
    obs_nan["vitals"][0] = np.nan
    assert any("NaN" in e for e in validate_observation(obs_nan))

    obs_range = _valid_obs()
    obs_range["rays"]["distance"][0] = 1.5
    obs_range["rays"]["hit_type"][0] = 9
    obs_range["visible_entities"]["entity_type"][0] = 99
    obs_range["visible_entities"]["mask"][0] = 2
    errs = validate_observation(obs_range)
    assert len(errs) == 4


def test_validate_action_edge_cases():
    assert validate_action(np.zeros(9, dtype=np.int8)) == []
    assert validate_action(np.ones(9, dtype=bool)) == []
    assert validate_action(np.zeros(8, dtype=np.int8))
    assert validate_action(["0"] * 9)
    assert validate_action(np.full(9, np.nan, dtype=np.float32))
    assert validate_action([0.5] * 9)


# ---------------------------------------------------------------------------
# 3. Checkpoint Serialization & Integrity
# ---------------------------------------------------------------------------
def test_checkpoint_roundtrip_with_dataclass_metadata_and_integrity(tmp_path):
    cfg = TrainingConfig()
    model = DoomPolicyNetwork(cfg.agent)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    # Take one fake step so optimizer state is populated
    x = torch.ones(2, cfg.agent.sensor_input_dim)
    logits, val, _ = model(x)
    loss = logits.pow(2).mean() + val.pow(2).mean()
    loss.backward()
    opt.step()

    ckpt_path = tmp_path / "model.pt"
    digest = save_checkpoint(
        model,
        ckpt_path,
        optimizer=opt,
        metadata={"config": cfg, "weights_dir": tmp_path, "step": np.int64(1)},
    )
    assert len(digest) == 64

    model_reloaded = DoomPolicyNetwork(cfg.agent)
    opt_reloaded = torch.optim.Adam(model_reloaded.parameters(), lr=cfg.learning_rate)
    ckpt = load_checkpoint(
        ckpt_path, model_reloaded, optimizer=opt_reloaded, device="cpu", verify=True,
    )
    assert ckpt["metadata"]["step"] == 1
    assert ckpt["metadata"]["config"]["learning_rate"] == cfg.learning_rate
    for p1, p2 in zip(model.parameters(), model_reloaded.parameters()):
        torch.testing.assert_close(p1, p2)

    # Corruption detection
    sidecar = ckpt_path.with_suffix(".pt.sha256")
    raw_bytes = ckpt_path.read_bytes()
    ckpt_path.write_bytes(raw_bytes[:-1] + bytes([raw_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="integrity check failed"):
        verify_checkpoint(ckpt_path)

    sidecar.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        verify_checkpoint(ckpt_path)

    sidecar.unlink()
    with pytest.raises(FileNotFoundError):
        verify_checkpoint(ckpt_path)


# ---------------------------------------------------------------------------
# 4. CSV Experiment Logger
# ---------------------------------------------------------------------------
def test_experiment_logger_non_mutating_and_schema_expansion(tmp_path):
    metrics_a = {"step": 1, "loss": 0.5}
    metrics_b = {"step": 2, "loss": 0.25, "eval_score": 1.5}

    with ExperimentLogger(tmp_path, "run1") as log:
        log.save_metadata({"seed": 42, "path": tmp_path})
        log.log(metrics_a)
        log.log(metrics_b)

    assert "wall_s" not in metrics_a
    meta = json.loads((tmp_path / "run1_meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 42

    with open(tmp_path / "run1.csv", "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert set(rows[1].keys()) == {"step", "loss", "wall_s", "eval_score"}
    assert rows[1]["eval_score"] == "1.5"


# ---------------------------------------------------------------------------
# 5. Profiling Utilities
# ---------------------------------------------------------------------------
def test_profiling_utilities():
    with measure_time() as t:
        _ = sum(range(1000))
    assert t["elapsed_s"] >= 0.0

    stats = measure_latency(lambda: 1 + 1, warmup=2, iterations=10, sync_cuda=False)
    assert stats["min_ms"] <= stats["p50_ms"] <= stats["p99_ms"] <= stats["max_ms"]
    assert stats["iterations"] == 10

    with pytest.raises(ValueError):
        measure_latency(lambda: None, iterations=0)
    with pytest.raises(ValueError):
        measure_latency(lambda: None, warmup=-1)

    reset_gpu_stats()
    snap = gpu_memory_snapshot()
    assert isinstance(snap, dict)


# ---------------------------------------------------------------------------
# 6. Synthetic Learning-Framework & Non-Combat Toy-Env Smoke Tests
# ---------------------------------------------------------------------------
def test_synthetic_learning_step_and_checkpoint_pipeline(tmp_path):
    """Minimal synthetic update -> save -> load -> CPU/CUDA forward parity."""
    set_seed(99)
    cfg = TrainingConfig()
    model = DoomPolicyNetwork(cfg.agent)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    obs = _valid_obs()
    x = preprocess_observation(obs, cfg.agent, "cpu")
    target_actions = torch.zeros(cfg.agent.num_actions, dtype=torch.float32)
    target_actions[0] = 1.0

    logits, value, hidden = model(x)
    loss = F.binary_cross_entropy_with_logits(logits, target_actions) + value.pow(2).mean()
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    opt.step()

    ckpt_path = tmp_path / "toy_step.pt"
    save_checkpoint(model, ckpt_path, optimizer=opt, metadata={"config": cfg, "step": 1})

    model_cpu = DoomPolicyNetwork(cfg.agent).eval()
    load_checkpoint(ckpt_path, model_cpu, device="cpu", verify=True)
    with torch.no_grad():
        l_cpu, v_cpu, _ = model_cpu(x)
        assert torch.isfinite(l_cpu).all() and torch.isfinite(v_cpu).all()

    if torch.cuda.is_available():
        model_gpu = DoomPolicyNetwork(cfg.agent).to("cuda").eval()
        load_checkpoint(ckpt_path, model_gpu, device="cuda", verify=True)
        with torch.no_grad():
            l_gpu, v_gpu, _ = model_gpu(x.to("cuda"))
            torch.testing.assert_close(l_cpu, l_gpu.cpu(), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(v_cpu, v_gpu.cpu(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_non_combat_toy_env_smoke_with_agent(device: str):
    """10-step rollout on an empty non-combat WAD fixture verifying schema and reset."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    wad_path = fixture_wad("#####\n#P..#\n#####")
    env = make_env(wad_path, "MAP01", episode_ticks=200)
    try:
        agent = DoomAgent(env.observation_space, env.action_space, device)
        obs1, _ = env.reset(seed=0)
        assert validate_observation(obs1) == []
        agent.reset()

        first_run = []
        for _ in range(10):
            act = agent.act(obs1)
            assert validate_action(act) == []
            first_run.append(act)
            obs1, _, term, trunc, _ = env.step(act)
            assert validate_observation(obs1) == []
            if term or trunc:
                break

        obs2, _ = env.reset(seed=0)
        agent.reset()
        for expected in first_run:
            act = agent.act(obs2)
            np.testing.assert_array_equal(act, expected)
            obs2, _, term, trunc, _ = env.step(act)
            if term or trunc:
                break
    finally:
        env.close()
