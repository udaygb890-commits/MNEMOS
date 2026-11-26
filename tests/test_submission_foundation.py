"""Phase 2 foundation tests for submission/ packaging, model, preprocessing, and DoomAgent."""

from __future__ import annotations

import ast
import importlib
import importlib.metadata as md
import re
import subprocess
import sys
from pathlib import Path

import doom_env.limits as L
import numpy as np
import pytest
import torch
from doom_env import action_space, observation_space

from submission.agent import DoomAgent
from submission.config import AgentConfig
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from training.checkpoint import save_checkpoint
from training.profiling import gpu_memory_snapshot, measure_latency, reset_gpu_stats

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = ROOT / "submission"


def _synthetic_obs(
    *,
    fill: float = 0.0,
    health: float = 100.0,
    ray_dist: float = 0.5,
    hit_type: int = 1,
    ent_mask: int = 1,
    ent_type: int = 5,
    ent_feat: float = 0.25,
) -> dict:
    return {
        "rgb": np.zeros((120, 160, 3), dtype=np.uint8),
        "depth": np.zeros((120, 160), dtype=np.uint8),
        "vitals": np.full((17,), fill, dtype=np.float32)
        if fill != 0.0
        else np.array([health] + [0.0] * 16, dtype=np.float32),
        "rays": {
            "distance": np.full((64,), ray_dist, dtype=np.float32),
            "hit_type": np.full((64,), hit_type, dtype=np.int64),
        },
        "visible_entities": {
            "features": np.full((32, 5), ent_feat, dtype=np.float32),
            "entity_type": np.full((32,), ent_type, dtype=np.int64),
            "mask": np.full((32,), ent_mask, dtype=np.int8),
        },
    }


def _norm_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# ---------------------------------------------------------------------------
# 1. Import resolution & submission packaging checks
# ---------------------------------------------------------------------------
def test_submission_imports_both_package_and_remote_modes():
    """submission/ works via package import and via doom_env.remote's file-location loader."""
    for mod_name in (
        "submission",
        "submission.config",
        "submission.preprocessing",
        "submission.model",
        "submission.agent",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None

    # Mimic doom_env/remote.py + simulate training/ on sys.path[0]
    code = (
        "import importlib.util, sys\n"
        f"sys.path[:0] = [{str(ROOT / 'training')!r}, {str(SUBMISSION_DIR)!r}, {str(ROOT)!r}]\n"
        f"spec = importlib.util.spec_from_file_location('submission_agent', {str(SUBMISSION_DIR / 'agent.py')!r})\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "assert hasattr(m, 'DoomAgent')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=60, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr


def test_submission_does_not_import_training():
    for path in SUBMISSION_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("training"), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("training"), f"{path} imports {node.module}"


def test_submission_packaging_requirements_and_imports():
    req = SUBMISSION_DIR / "requirements.txt"
    assert req.is_file()
    lines = [ln.split("#")[0].strip() for ln in req.read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln]
    assert len(lines) <= L.MAX_REQUIREMENTS
    for ln in lines:
        assert re.match(L.REQUIREMENT_PATTERN, ln), f"bad requirement line: {ln}"

    lock = ROOT / "docker" / "requirements.lock"
    allowed = {_norm_pkg(m.group(1)) for m in re.finditer(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==", lock.read_text(), re.M)}
    allowed |= {"doom-env", "vizdoom", "pip", "setuptools"}
    for ln in lines:
        m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", ln)
        if m:
            allowed.add(_norm_pkg(m.group(1)))

    local = {
        p.stem if p.suffix == ".py" else p.name
        for base in (SUBMISSION_DIR, ROOT)
        for p in base.iterdir()
        if p.suffix == ".py" or p.is_dir()
    }
    modules: set[str] = set()
    for path in SUBMISSION_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules.add(node.module.split(".")[0])

    dists = md.packages_distributions()
    for mod in sorted(modules - set(sys.stdlib_module_names) - local):
        names = dists.get(mod, [])
        assert any(_norm_pkg(d) in allowed for d in names), (
            f"submission imports {mod!r} ({names}) missing from docker lock & requirements.txt"
        )


def test_git_lfs_attributes_and_repo_size():
    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    for ext in ("*.pt", "*.pth", "*.safetensors", "*.ckpt", "*.onnx"):
        assert ext in attrs and "filter=lfs" in attrs

    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z"],
        capture_output=True, timeout=30,
    )
    assert tracked.returncode == 0
    total = sum(
        (ROOT / rel).stat().st_size
        for rel in tracked.stdout.decode("utf-8", "replace").split("\0")
        if rel and (ROOT / rel).is_file()
    )
    assert total <= L.MAX_REPO_BYTES


# ---------------------------------------------------------------------------
# 2. Preprocessing, model, numerical stability & CPU/CUDA consistency
# ---------------------------------------------------------------------------
def test_preprocessing_shape_and_nan_inf_resilience():
    cfg = AgentConfig()

    # Zero, max-range, and corrupted NaN/Inf inputs (including Inf inside masked-out slots!)
    obs_zero = _synthetic_obs(fill=0.0, ray_dist=0.0, hit_type=0, ent_mask=0, ent_type=0, ent_feat=0.0)
    obs_bad = _synthetic_obs(
        fill=float("nan"),
        ray_dist=float("inf"),
        hit_type=99,
        ent_mask=0,
        ent_type=-5,
        ent_feat=float("inf"),
    )
    obs_bad["vitals"][0] = float("-inf")
    obs_bad["rays"]["distance"][1] = float("nan")
    obs_bad["visible_entities"]["features"][0, 0] = float("nan")
    obs_bad["visible_entities"]["mask"][0] = 1

    for obs in (obs_zero, obs_bad):
        t = preprocess_observation(obs, cfg, "cpu")
        assert t.shape == (cfg.sensor_input_dim,)
        assert t.dtype == torch.float32
        assert torch.isfinite(t).all()


def test_model_shapes_bounds_and_numerical_stability():
    cfg = AgentConfig()
    model = DoomPolicyNetwork(cfg).eval()
    assert 0 < model.parameter_count() < 10_000_000
    assert model.parameter_bytes() == model.parameter_count() * 4

    with torch.no_grad():
        # Single step
        x1 = torch.zeros(cfg.sensor_input_dim, dtype=torch.float32)
        logits1, val1, h1 = model(x1)
        assert logits1.shape == (cfg.num_actions,)
        assert val1.shape == (1,)
        assert h1.shape == (cfg.gru_hidden,)
        assert torch.isfinite(logits1).all() and torch.isfinite(val1).all() and torch.isfinite(h1).all()

        # Batched + extreme finite values
        xb = torch.full((4, cfg.sensor_input_dim), 1e4, dtype=torch.float32)
        logitsb, valb, hb = model(xb)
        assert logitsb.shape == (4, cfg.num_actions)
        assert valb.shape == (4, 1)
        assert hb.shape == (4, cfg.gru_hidden)
        assert torch.isfinite(logitsb).all() and torch.isfinite(valb).all() and torch.isfinite(hb).all()

        # Invalid rank/dim rejected
        with pytest.raises(ValueError):
            model(torch.zeros(cfg.sensor_input_dim - 1))
        with pytest.raises(ValueError):
            model(torch.zeros(2, 3, cfg.sensor_input_dim))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_agent_lifecycle_and_reset_determinism(device: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    agent = DoomAgent(observation_space(), action_space(), device)
    obs_a = _synthetic_obs(health=80.0, ray_dist=0.3, hit_type=2, ent_mask=1, ent_type=3, ent_feat=0.5)
    obs_b = _synthetic_obs(health=25.0, ray_dist=0.9, hit_type=4, ent_mask=0, ent_type=0, ent_feat=0.0)

    agent.reset()
    assert agent.hidden is None
    seq1 = [agent.act(obs_a), agent.act(obs_b)]
    assert agent.hidden is not None

    for act in seq1:
        assert isinstance(act, np.ndarray)
        assert act.shape == (9,)
        assert act.dtype == np.int8
        assert np.all((act == 0) | (act == 1))

    agent.reset()
    assert agent.hidden is None
    seq2 = [agent.act(obs_a), agent.act(obs_b)]
    for a1, a2 in zip(seq1, seq2):
        np.testing.assert_array_equal(a1, a2)


def test_cpu_cuda_numerical_consistency():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.manual_seed(123)
    cfg = AgentConfig()
    m_cpu = DoomPolicyNetwork(cfg).eval()
    m_gpu = DoomPolicyNetwork(cfg).to("cuda").eval()
    m_gpu.load_state_dict(m_cpu.state_dict())

    obs = _synthetic_obs(health=90.0, ray_dist=0.42, hit_type=3, ent_mask=1, ent_type=7, ent_feat=1.2)
    x_cpu = preprocess_observation(obs, cfg, "cpu")
    x_gpu = preprocess_observation(obs, cfg, "cuda")
    torch.testing.assert_close(x_cpu, x_gpu.cpu(), atol=0.0, rtol=0.0)

    with torch.no_grad():
        h_cpu = h_gpu = None
        for _ in range(5):
            l_cpu, v_cpu, h_cpu = m_cpu(x_cpu, h_cpu)
            l_gpu, v_gpu, h_gpu = m_gpu(x_gpu, h_gpu)
            torch.testing.assert_close(l_cpu, l_gpu.cpu(), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(v_cpu, v_gpu.cpu(), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(h_cpu, h_gpu.cpu(), atol=1e-5, rtol=1e-5)


def test_agent_loads_weights_and_rejects_lfs_pointer(tmp_path, monkeypatch):
    import submission.agent as agent_mod

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    monkeypatch.setattr(agent_mod, "WEIGHTS_DIR", weights_dir)

    # 1. Valid checkpoint saved via training.checkpoint
    cfg = AgentConfig()
    src_model = DoomPolicyNetwork(cfg).eval()
    with torch.no_grad():
        for p in src_model.parameters():
            p.fill_(0.05)
    save_checkpoint(src_model, weights_dir / "agent.pt", metadata={"agent": cfg})

    loaded_agent = DoomAgent(observation_space(), action_space(), "cpu")
    for p1, p2 in zip(src_model.parameters(), loaded_agent.model.parameters()):
        torch.testing.assert_close(p1, p2)

    # 2. Unpulled LFS pointer rejected clearly
    (weights_dir / "agent.pt").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 123\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        DoomAgent(observation_space(), action_space(), "cpu")


# ---------------------------------------------------------------------------
# 3. Latency & memory sanity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inference_latency_and_memory_within_budget(device: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    if device == "cuda":
        reset_gpu_stats()

    agent = DoomAgent(observation_space(), action_space(), device)
    agent.reset()
    obs = _synthetic_obs()
    stats = measure_latency(
        agent.act, obs, warmup=5, iterations=50, sync_cuda=(device == "cuda"),
    )
    assert stats["p50_ms"] < L.AGENT_MS_PER_STEP
    assert stats["p99_ms"] < L.ACT_TIMEOUT_S * 1000

    if device == "cuda":
        snap = gpu_memory_snapshot()
        assert snap["peak_allocated_mb"] < L.MAX_VRAM_MB
