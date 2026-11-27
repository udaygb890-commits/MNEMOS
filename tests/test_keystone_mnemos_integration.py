"""Targeted integration, regression, and KEYSTONE-defect rejection tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from doom_env import action_space, observation_space
from submission.agent import DoomAgent
from submission.model import DoomPolicyNetwork
from training.checkpoint import (
    LFS_POINTER_PREFIX,
    check_not_lfs_pointer,
    inspect_checkpoint_safe,
    safe_migrate_state_dict,
    save_checkpoint,
)
from training.config import TrainingConfig
from training.config_io import config_from_json, config_to_json, diff_configs, load_config, save_config
from training.docgen import generate_config_schema_markdown, generate_verification_summary_markdown
from training.hardware_monitor import (
    HardwareMonitor,
    parse_proc_meminfo,
    parse_proc_stat_cpu_totals,
    parse_proc_status_rss_mb,
)
from training.license_audit import audit_environment
from training.ppo import PPOTrainer
from training.profiling import profile_agent_loop, summarize_latencies
from training.release_verify import check_checkpoints_under, run_release_checks
from training.reporting import bootstrap_ci, format_summary_markdown, load_experiment_records, summarize_records
from training.research_combined.prototype import (
    IsolatedCombinedPolicyNet,
    OrthogonalSlotMemory,
    masked_max_pool,
    run_isolated_noncombat_research,
)
from training.rollout import RolloutBuffer

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_obs() -> dict:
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


def test_checkpoint_lfs_guard_safe_inspect_and_migration(tmp_path):
    cfg = TrainingConfig()
    m1 = DoomPolicyNetwork(cfg.agent)
    src = tmp_path / "src.pt"
    save_checkpoint(m1, src, metadata={"step": 10})

    info = inspect_checkpoint_safe(src, verify_sidecar=True)
    assert info["parameter_count"] == m1.parameter_count()
    assert info["sidecar_present"] is True

    # Git LFS stub must be rejected before torch.load
    stub = tmp_path / "stub.pt"
    stub.write_bytes(LFS_POINTER_PREFIX + b".github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 1024\n")
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        check_not_lfs_pointer(stub)

    # Safe state-dict migration with provenance
    m2 = IsolatedCombinedPolicyNet(cfg.agent)
    dst = tmp_path / "migrated.pt"
    res = safe_migrate_state_dict(src, m2, dst_path=dst, metadata={"note": "encoder_transfer"})
    assert res["copied_count"] == 8  # encoder (4) + gru (4); skips mismatched policy/value weights & paired biases
    assert res["provenance"]["source_sha256"] == info["sha256"]
    assert inspect_checkpoint_safe(dst, verify_sidecar=True)["metadata"]["note"] == "encoder_transfer"


def test_config_io_presets_and_validation(tmp_path):
    cfg = TrainingConfig()
    text = config_to_json(cfg)
    assert config_from_json(text) == cfg

    p = save_config(cfg, tmp_path / "c.json")
    assert load_config(p) == cfg

    with pytest.raises(ValueError, match="unknown TrainingConfig"):
        config_from_json('{"unknown_param": 123}')
    with pytest.raises(ValueError, match="unknown AgentConfig"):
        config_from_json('{"agent": {"bad_field": 1}}')

    preset = load_config(ROOT / "configs" / "mnemos_toy_nav_smoke.json")
    diffs = diff_configs(cfg, preset)
    assert "rollout_steps" not in diffs or isinstance(diffs, dict)
    assert "total_steps" in diffs


def test_hardware_monitor_cross_platform_parsers():
    assert parse_proc_stat_cpu_totals("cpu  100 0 50 850 0 0 0 0 0 0") == (850, 1000)
    mem = parse_proc_meminfo("MemTotal:       8192000 kB\nMemAvailable:   6144000 kB\n")
    assert mem["ram_total_mb"] == 8000.0 and mem["ram_used_mb"] == 2000.0 and mem["ram_pct"] == 25.0
    assert parse_proc_status_rss_mb("Name:\tpython\nVmRSS:\t  51200 kB\n") == 50.0

    mon = HardwareMonitor()
    snap = mon.sample()
    assert {"cpu_pct", "ram_pct", "process_rss_mb"} <= set(snap.keys())


def test_profiling_quantiles_and_agent_budget():
    stats = summarize_latencies([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["min_ms"] == 1.0 and stats["p50_ms"] == 3.0 and stats["max_ms"] == 5.0

    agent = DoomAgent(observation_space(), action_space(), "cpu")
    rep = profile_agent_loop(agent, [_synthetic_obs() for _ in range(12)], budget_ms=40.0)
    assert rep["valid_actions"] is True
    assert rep["within_budget"] is True
    assert rep["p95_ms"] < 40.0


def test_reporting_bootstrap_ci_csv_and_jsonl(tmp_path):
    lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=300, seed=0)
    assert 1.0 <= lo <= 3.0 <= hi <= 5.0

    jsonl = tmp_path / "run.jsonl"
    jsonl.write_text('{"tag":"a","exit":1,"steps":10}\n{"tag":"a","exit":0,"steps":20}\n', encoding="utf-8")
    recs = load_experiment_records(jsonl)
    summary = summarize_records(recs, group_by="tag", metrics=("exit", "steps"), n_resamples=200)
    assert summary["a"]["exit"]["mean"] == pytest.approx(0.5)
    md = format_summary_markdown(summary)
    assert "| `exit` | 2 |" in md


def test_license_audit_and_docgen_offline():
    audit = audit_environment(ROOT)
    assert audit["offline"] is True
    assert audit["submission_requirements"]["errors"] == []
    assert audit["missing_from_docker_lock"] == []
    assert audit["copyleft_flagged"] == []

    schema_md = generate_config_schema_markdown()
    assert "gru_hidden" in schema_md
    ver_md = generate_verification_summary_markdown(ROOT)
    assert "PASSED" in ver_md


def test_release_verify_and_gitattributes_cover_pth_tar():
    attr = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.pth.tar filter=lfs" in attr and "*.tar filter=lfs" in attr
    res = run_release_checks(ROOT)
    assert res["passed"] is True, res
    ckpt_res = check_checkpoints_under(ROOT / "training" / "experiments" / "phase4_noncombat_doom" / "weights")
    assert ckpt_res["passed"] is True and ckpt_res["checked"] == 1


def test_keystone_defects_verified_and_fixed():
    # 1. KEYSTONE memory-slot symmetry collapse reproduction vs fixed orthogonal keys
    torch.manual_seed(0)
    K, D = 8, 16
    emb = torch.zeros(1, K, D)
    conf = torch.zeros(1, K, 1)
    age = torch.zeros(1, K, 1)
    cand = torch.randn(1, D)
    score_sym = torch.einsum("bd,bkd->bk", cand, emb) + torch.log(conf.squeeze(-1) + 1e-3) - age.squeeze(-1) * 0.01
    w_sym = torch.softmax(score_sym, dim=-1)
    emb_after = emb + (w_sym.unsqueeze(-1) * 0.5) * (cand.unsqueeze(1) - emb)
    assert torch.allclose(emb_after[:, 0], emb_after[:, 1]), "zero-init must trigger symmetry collapse"

    fixed_mem = OrthogonalSlotMemory(key_in_dim=32, slots=8, slot_dim=16)
    st = fixed_mem.initial(1)
    h1 = torch.randn(1, 32)
    h2 = -h1
    st = fixed_mem.write(h1, st)
    st = fixed_mem.write(h2, st)
    slot_spread = float((st.values[:, 0] - st.values[:, 1]).abs().max().detach())
    assert slot_spread > 1e-4, "orthogonal slot keys must break K-slot symmetry"

    # 2. KEYSTONE zero-padding max-pool corruption vs fixed masked_max_pool
    vals = torch.tensor([[[-0.4, -0.8], [0.0, 0.0], [0.0, 0.0]]])
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    broken_max = vals.max(dim=1).values
    assert torch.equal(broken_max, torch.tensor([[0.0, 0.0]])), "naive zero-mask max clamps negatives to 0"
    fixed_max = masked_max_pool(vals, mask)
    torch.testing.assert_close(fixed_max, torch.tensor([[-0.4, -0.8]]))

    # 3. KEYSTONE (T, N).reshape(T*N) interleaves envs vs MNEMOS RolloutBuffer preserves sequence integrity
    T, N = 8, 4
    idx = np.arange(0, 6)[None, :]
    assert ((idx % N) != (idx % N)[:, :1]).sum() == 4, "flat slice over (T,N) mixes environments"
    buf = RolloutBuffer(num_steps=6, num_envs=4, obs_dim=4, hidden_dim=4, action_dim=9)
    for t in range(6):
        env_markers = torch.tensor([[t * 10 + e] * 4 for e in range(4)], dtype=torch.float32)
        buf.add(
            env_markers,
            torch.zeros(4, 4, dtype=torch.float32),
            torch.zeros(4, 9, dtype=torch.float32),
            torch.zeros(4, dtype=torch.float32),
            np.zeros(4, dtype=np.float32),
            np.zeros(4, dtype=np.float32),
            torch.zeros(4, dtype=torch.float32),
        )
    buf.compute_gae(torch.zeros(4), 0.99, 0.95)
    batches = list(buf.iter_sequences(seq_len=6, batch_seqs=4))
    assert len(batches) == 1
    for b in range(4):
        seq = batches[0]["obs"][:, b, 0]
        # All timesteps within each sampled sequence belong to the same env_idx
        assert torch.unique(seq % 10).numel() == 1
        assert torch.equal(seq // 10, torch.arange(6, dtype=torch.float32))


def test_isolated_combined_research_and_no_submission_coupling(tmp_path):
    # Ensure submission/ still has zero imports of training or research_combined
    for py in (ROOT / "submission").rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "training" not in node.module and "keystone" not in node.module.lower()

    summary = run_isolated_noncombat_research(out_dir=tmp_path / "iso", episodes=4, seed=7)
    assert summary["non_violent"] is True
    assert summary["mean_slot_l2_spread"] > 1e-4
    assert (tmp_path / "iso" / "prototype_init.pt.sha256").is_file()
    assert json.loads((tmp_path / "iso" / "summary.json").read_text(encoding="utf-8"))["episodes"] == 4
