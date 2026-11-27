"""Automated regression tests for MNEMOS DOOM Campaign Demonstration."""

from pathlib import Path
import pytest
import torch

from training.demo_campaign import DemoControls, SPEED_PRESETS, find_default_wad, run_campaign_demo, run_manual_demo


def test_demo_controls_speed_and_mode():
    ctrl = DemoControls()
    assert ctrl.speed_multiplier == 1.0
    assert ctrl.paused is False
    assert ctrl.stochastic is True

    ctrl.speed_up()
    assert ctrl.speed_multiplier == 1.5

    ctrl.slow_down()
    ctrl.slow_down()
    assert ctrl.speed_multiplier == 0.5

    ctrl.paused = True
    assert ctrl.paused is True


def test_find_default_wad():
    wad, map_name = find_default_wad()
    assert wad.is_file()
    assert wad.stat().st_size > 1_000_000
    assert map_name in ("E1M1", "MAP01")


def test_campaign_demo_headless_smoke(tmp_path: Path):
    ckpt = Path("training/experiments/extended_vizdoom/checkpoints/step_0032896.pt")
    if not ckpt.is_file():
        ckpt = Path("training/experiments/extended_vizdoom/checkpoints/latest.pt")
    if not ckpt.is_file():
        pytest.skip("No research checkpoint available")

    res = run_campaign_demo(
        checkpoint_path=ckpt,
        device="cpu",
        deterministic=True,
        headless=True,
        max_steps=5,
        timeout_ticks=700,
    )
    assert res["total_steps"] == 5
    assert res["map"] in ("E1M1", "MAP01")
    assert res["doors_opened"] >= 0
    assert res["p50_latency_ms"] >= 0.0


def test_manual_demo_headless_smoke():
    wad_fd2, map_fd2 = find_default_wad("freedoom2")
    assert wad_fd2.name == "freedoom2.wad"
    assert map_fd2 == "MAP01"

    res = run_manual_demo(
        wad_path=None,
        headless=True,
        sound=False,
        max_steps=10,
        timeout_ticks=700,
    )
    assert res["mode"] == "manual"
    assert res["total_tics"] == 10
    assert res["map"] in ("E1M1", "MAP01")

