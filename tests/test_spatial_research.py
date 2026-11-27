"""Isolated tests for independent procedural simulator, persistent rollouts, and reward fixes."""

from __future__ import annotations

from pathlib import Path

import pytest

from doom_env import make_env
from doom_env import spaces as S
from training.spatial_research import (
    SpatialResearchTracker,
    build_procedural_training_suite,
    rotate_ascii_grid,
    run_spatial_research,
    verify_grid_solvable,
)
from training.wad_builder import CUSTOM_SCENARIOS


def test_procedural_training_suite_monster_free_solvable_and_isolated(tmp_path: Path):
    specs = build_procedural_training_suite(tmp_path / "proc_wads")
    assert len(specs) >= 24
    unfamiliar_names = {k for k, v in CUSTOM_SCENARIOS.items() if v.split == "unfamiliar"}
    assert unfamiliar_names.isdisjoint({sp.name for sp in specs})

    # Verify rotated grid & zero monsters / renderable ViZDoom boot on sampled procedural WADs
    for sp in specs[:6]:
        env = make_env(sp.wad_path, "MAP01", episode_ticks=80, render_buffers=False)
        try:
            obs, _ = env.reset(seed=0)
            assert obs["vitals"].shape == (len(S.VITALS_FIELDS),)
            etypes = obs["visible_entities"]["entity_type"][obs["visible_entities"]["mask"] > 0]
            enemy_ids = {S.ENTITY_TYPES.index(t) for t in ("enemy_hitscan", "enemy_melee", "enemy_projectile")}
            assert enemy_ids.isdisjoint(set(map(int, etypes)))
        finally:
            env.close()


def test_spatial_tracker_caps_exploration_penalizes_use_hold_and_ignores_autoclose(tmp_path: Path):
    from training.env_eval import get_noncombat_wad

    # 1. Auto-close immunity & USE hold penalty on real door_puzzle WAD
    env = make_env(get_noncombat_wad("door_puzzle"), "MAP01", episode_ticks=500, render_buffers=False)
    try:
        _, _ = env.reset(seed=0)
        tr = SpatialResearchTracker(max_explore_cells=3)
        p0 = env.privileged_state()
        tr.reset(p0)

        opened = False
        started = False
        hold_penalties = 0
        autoclose_penalties = 0
        curr = p0
        for step in range(110):
            act = [0] * len(S.BUTTONS)
            if not started and curr["x"] < 230.0:
                act[0] = 1
            elif not started:
                act[7] = step % 2
            else:
                # Explicitly test USE=1 hold on step right after open vs idle 0s thereafter
                act[7] = 1 if step in (60, 61) else 0

            _, _, term, trunc, info = env.step(act)
            priv = env.privileged_state()
            curr = priv
            r = tr.step_reward(
                priv,
                use_now=act[7],
                exit_reached=bool(info.get("exit_reached", False)),
                timeout_reached=bool(priv["timeout"]),
                step_idx=step + 1,
                episode_ticks=500,
            )
            if tr._started_doors:
                started = True
            if tr._opened_doors:
                opened = True
            if act[7] == 1 and step == 61:
                # Hold penalty applies: r <= -0.045 instead of -0.015
                assert r <= -0.04
                hold_penalties += 1
            if opened and act[7] == 0 and not term and not trunc:
                # No -0.25 bounce penalties ever leak during idle engine auto-close
                assert r >= -0.02
                autoclose_penalties += 1 if r < -0.10 else 0
            if term or trunc:
                break
        assert started and opened
        assert hold_penalties == 1
        assert autoclose_penalties == 0
        assert tr._rewarded_cells <= 3
    finally:
        env.close()


def test_short_persistent_spatial_research_smoke_zero_cutoffs(tmp_path: Path):
    res = run_spatial_research(
        output_dir=tmp_path / "sr_smoke",
        total_steps=512,
        rollout_steps=256,
        seq_len=32,
        batch_seqs=2,
        log_interval=256,
        eval_interval=512,
        save_interval=512,
        seed=42,
        eval_seeds=(0,),
        device="cpu",
        max_minutes=5.0,
    )
    assert res["status"] == "completed"
    assert res["rollout_cutoffs"] == 0
    assert "spatial_latest" in res["frozen_evaluations"]
    assert "extended_32896" in res["baseline_216ep_comparison"]
    assert verify_grid_solvable(rotate_ascii_grid("#####\n#P.E#\n#####", 1))
