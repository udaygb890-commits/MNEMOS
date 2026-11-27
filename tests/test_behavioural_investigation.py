"""Focused tests for ViZDoom behavioural investigation helpers (no synthetic benchmarks)."""

from __future__ import annotations

import zlib
from pathlib import Path

import pygame

from doom_env import make_env
from training.behavioural_investigation import (
    DecomposedProgressTracker,
    _render_frame_panel,
    write_apng_from_surfaces,
)
from training.env_eval import NonCombatProgressTracker, get_noncombat_wad


def test_decomposed_tracker_matches_official_progress_tracker():
    env = make_env(get_noncombat_wad("door_puzzle"), "MAP01", episode_ticks=80, render_buffers=False)
    try:
        _, _ = env.reset(seed=0)
        p0 = env.privileged_state()
        ref = NonCombatProgressTracker()
        dec = DecomposedProgressTracker()
        ref.reset(p0)
        dec.reset(p0)

        for _ in range(10):
            act = [1, 0, 0, 0, 0, 0, 0, 1, 0]
            _, _, term, trunc, info = env.step(act)
            priv = env.privileged_state()
            ex = bool(info.get("exit_reached", False))
            r_ref = ref.step_reward(priv, exit_reached=ex)
            r_dec, _ = dec.step(priv, exit_reached=ex)
            assert abs(r_ref - r_dec) < 1e-6
            assert abs(dec.totals.total - (dec.totals.r_step + dec.totals.r_cell + dec.totals.r_key + dec.totals.r_door_start + dec.totals.r_door_open + dec.totals.r_door_bounce + dec.totals.r_exit)) < 1e-6
            if term or trunc:
                break
    finally:
        env.close()


def test_apng_and_panel_render_valid_png_chunks(tmp_path: Path):
    import numpy as np

    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb[20:80, 40:120, 1] = 180
    s1 = _render_frame_panel(
        rgb,
        sector_polys=[],
        grid_ascii=None,
        trail_xy=[(64.0, 64.0), (96.0, 64.0)],
        angle_deg=0.0,
        door_lock=None,
        door_openings=None,
        info_lines=["step=1", "ret=0.14"],
        title="unit-test-frame",
        status_color=(29, 78, 216),
    )
    out = write_apng_from_surfaces([s1, s1], tmp_path / "anim.png", fps=4.0)
    raw = out.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"acTL" in raw
    assert b"fcTL" in raw
    assert b"IDAT" in raw
    assert b"fdAT" in raw
    assert raw.endswith(b"IEND" + zlib.crc32(b"IEND").to_bytes(4, "big"))
    pygame.quit()
