"""Unit and integration tests for MNEMOS Extended ViZDoom non-combat research."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from doom_env import make_env
from training.checkpoint import verify_checkpoint
from training.extended_runner import (
    MAX_ALLOWED_MINUTES,
    _mask_combat_actions,
    build_research_suite,
    run_extended_research,
)
from training.hardware_monitor import HardwareMonitor, SafetyLimits
from training.live_viewer import SPEED_PRESETS, ViewerControlState, run_live_viewer
from training.wad_builder import CUSTOM_SCENARIOS, materialize_custom_suite


def test_custom_wads_are_monster_free_and_loadable(tmp_path: Path):
    wads = materialize_custom_suite(tmp_path / "wads")
    assert set(wads.keys()) == set(CUSTOM_SCENARIOS.keys())
    for name, sc in CUSTOM_SCENARIOS.items():
        env = make_env(str(wads[name]), "MAP01", episode_ticks=120, render_buffers=False)
        try:
            obs, info = env.reset(seed=0)
            assert env.observation_space.contains(obs)
            assert info["exit_reached"] is False
            st = env.privileged_state()
            assert st["kills"] == 0 and st["damage_taken"] == 0.0
            # Verify zero enemy entities or enemy ray hits
            ent_mask = obs["visible_entities"]["mask"].astype(bool)
            assert all(int(t) not in (1, 2, 3) for t in obs["visible_entities"]["entity_type"][ent_mask])
            assert 4 not in set(int(h) for h in obs["rays"]["hit_type"])
        finally:
            env.close()


def test_memory_shutter_occludes_cue_after_trigger(tmp_path: Path):
    wads = materialize_custom_suite(tmp_path / "wads")
    fwd = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    for key, expected_sign in (("dev_memory_corridor_north", 1.0), ("dev_memory_corridor_south", -1.0)):
        env = make_env(str(wads[key]), "MAP01", episode_ticks=200, render_buffers=False)
        try:
            obs, _ = env.reset(seed=0)
            assert int(obs["visible_entities"]["mask"].sum()) == 1
            sin_rel = float(obs["visible_entities"]["features"][0, 1])
            assert sin_rel * expected_sign > 0.1
            saw_occluded = False
            for _ in range(18):
                obs, _, term, trunc, _ = env.step(fwd)
                if int(obs["visible_entities"]["mask"].sum()) == 0:
                    saw_occluded = True
                if term or trunc:
                    break
            assert saw_occluded
        finally:
            env.close()


def test_hardware_monitor_and_safety_checks():
    mon = HardwareMonitor(SafetyLimits(max_gpu_temp_c=85.0, max_ram_pct=90.0, max_vram_mb=7500.0))
    snap = mon.sample()
    assert snap["ram_total_mb"] > 1000.0
    assert snap["ram_pct"] > 0.0
    assert mon.check_safety({"gpu_temp_c": 90.0, "ram_pct": 50.0, "vram_used_mb": 100.0}) is not None
    assert mon.check_safety({"gpu_temp_c": 60.0, "ram_pct": 95.0, "vram_used_mb": 100.0}) is not None
    assert mon.check_safety({"gpu_temp_c": 60.0, "ram_pct": 50.0, "vram_used_mb": 7600.0}) is not None
    assert mon.check_safety({"gpu_temp_c": 60.0, "ram_pct": 50.0, "vram_used_mb": 100.0}) is None


def test_runner_budget_validation_combat_mask_and_resume(tmp_path: Path):
    with pytest.raises(ValueError):
        run_extended_research(output_dir=tmp_path / "bad", max_minutes=MAX_ALLOWED_MINUTES + 1.0)

    masked = _mask_combat_actions(np.ones(9, dtype=np.int8))
    assert masked[6] == 0 and masked[8] == 0
    assert masked[0] == 1 and masked[7] == 1

    # Smoke interrupt/stop and resume across two short ViZDoom segments
    run_dir = tmp_path / "resumable"
    smoke_filter = ("familiar_corridor_exit", "dev_two_door_maze", "unseen_blue_key_backtrack")
    seg1 = run_extended_research(
        output_dir=run_dir,
        init_checkpoint=None,
        max_minutes=2.0,
        total_steps=256,
        rollout_steps=128,
        save_interval=128,
        eval_interval=256,
        eval_seeds=(0,),
        device="cpu",
        eval_scenario_filter=smoke_filter,
    )
    assert seg1["global_step"] == 256
    verify_checkpoint(Path(seg1["latest_checkpoint"]))

    seg2 = run_extended_research(
        output_dir=run_dir,
        max_minutes=2.0,
        total_steps=512,
        rollout_steps=128,
        save_interval=128,
        eval_interval=256,
        eval_seeds=(0,),
        device="cpu",
        resume=True,
        eval_scenario_filter=smoke_filter,
    )
    assert seg2["global_step"] == 512
    assert seg2["episodes_total"] >= seg1["episodes_total"]
    assert seg2["status"] == "completed"


def test_live_viewer_controls_and_visible_smoke(tmp_path: Path):
    ctrl = ViewerControlState()
    assert ctrl.speed_multiplier == 1.0
    ctrl.speed_up()
    assert ctrl.speed_multiplier == 2.0
    ctrl.slow_down()
    ctrl.slow_down()
    assert ctrl.speed_multiplier == 0.5
    assert 0.0 in SPEED_PRESETS

    p4_ckpt = Path("training/experiments/phase4_noncombat_doom/weights/agent.pt")
    if not p4_ckpt.is_file():
        pytest.skip("Phase 4 checkpoint missing")

    res = run_live_viewer(
        checkpoint_path=p4_ckpt,
        scenario_name="dev_two_door_maze",
        device="cpu",
        stochastic=False,
        max_steps=4,
        auto_exit=True,
    )
    assert res["clean_exit"] is True
    assert res["total_steps"] == 4
