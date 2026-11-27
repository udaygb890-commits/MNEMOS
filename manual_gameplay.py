#!/usr/bin/env python3
"""MNEMOS — Manual ViZDoom Gameplay (Freedoom MAP01)

Standalone manual playthrough using the native ViZDoom window with full
keyboard + mouse control, normal engine speed (35 tics/s), HUD, textures,
and audio enabled. No frame skipping, no accelerated simulation, no MNEMOS
agent, no checkpoint loading, no modification of evaluation files.

Usage (Windows PowerShell, from the MNEMOS repo root):

    uv run --no-sync python manual_gameplay.py

Controls (ViZDoom defaults):
  W       Move forward
  A       Move left
  S       Move backward
  D       Move right
  Mouse   Look around
  SPACE   Fire / Attack
  CTRL    Use / Open door
  ESC     Quit
"""
from __future__ import annotations

import sys
import time

import pygame
import vizdoom as vd


def main() -> int:
    game = vd.DoomGame()

    # --- Original campaign map (Freedoom bundled with vizdoom) -------------
    game.set_doom_game_path(vd.__file__.replace("__init__.py", "freedoom2.wad"))
    game.set_doom_map("MAP01")

    # --- Normal engine speed, no frame skipping ----------------------------
    game.set_episode_timeout(0)  # 0 = no timeout, play the full level

    # --- ASYNC_SPECTATOR mode: user drives with keyboard + mouse -----------
    game.set_mode(vd.Mode.ASYNC_SPECTATOR)

    # --- Native visible window ---------------------------------------------
    game.set_window_visible(True)

    # --- Large screen resolution -------------------------------------------
    game.set_screen_resolution(vd.ScreenResolution.RES_640X480)
    game.set_screen_format(vd.ScreenFormat.RGB24)

    # --- Textures, HUD, audio ----------------------------------------------
    game.set_render_hud(True)
    game.set_render_crosshair(True)
    game.set_render_weapon(True)
    game.set_render_decals(True)
    game.set_render_particles(True)
    game.set_render_messages(True)
    game.set_render_corpses(True)
    game.set_sound_enabled(True)

    # --- Available buttons for manual play --------------------------------
    game.set_available_buttons([
        vd.Button.ATTACK,
        vd.Button.MOVE_FORWARD,
        vd.Button.MOVE_BACKWARD,
        vd.Button.MOVE_LEFT,
        vd.Button.MOVE_RIGHT,
        vd.Button.TURN_LEFT,
        vd.Button.TURN_RIGHT,
        vd.Button.MOVE_UP,
        vd.Button.MOVE_DOWN,
        vd.Button.SPEED,
        vd.Button.USE,
    ])

    game.set_available_game_variables([
        vd.GameVariable.HEALTH,
        vd.GameVariable.ARMOR,
        vd.GameVariable.SELECTED_WEAPON,
        vd.GameVariable.AMMO2,
        vd.GameVariable.KILLCOUNT,
        vd.GameVariable.ITEMCOUNT,
        vd.GameVariable.POSITION_X,
        vd.GameVariable.POSITION_Y,
        vd.GameVariable.ANGLE,
    ])

    game.init()

    print("=" * 60)
    print("MNEMOS Manual ViZDoom — Freedoom MAP01")
    print("=" * 60)
    print("Controls:  W/A/S/D = move   Mouse = look   SPACE = attack")
    print("           CTRL = use   ESC = quit")
    print("Native window | 35 tics/s | HUD + audio enabled | Full level")
    print("=" * 60)

    last_report = time.perf_counter()
    frame_count = 0

    try:
        while not game.is_episode_finished():
            # Advance exactly 1 game tic per iteration (no frame skipping)
            game.advance_action()
            frame_count += 1

            # Periodic console status (non-intrusive, ~once per second)
            now = time.perf_counter()
            if now - last_report >= 1.0:
                state = game.get_state()
                vars_ = state.game_variables if state else None
                health = vars_[0] if vars_ is not None else 0
                armor = vars_[1] if vars_ is not None else 0
                kills = vars_[4] if vars_ is not None else 0
                items = vars_[5] if vars_ is not None else 0
                print(
                    f"t={game.get_episode_time():5d}  "
                    f"HP={health:3d}  ARMOR={armor:3d}  "
                    f"KILLS={kills:3d}  ITEMS={items:3d}  "
                    f"frames={frame_count}",
                    flush=True,
                )
                last_report = now

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        game.close()
        print(
            f"Session ended. Total frames={frame_count}, "
            f"final tic={game.get_episode_time()}."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())