"""MNEMOS Campaign Demonstration Script.

Launches a live, visible demonstration of a frozen MNEMOS research policy navigating
an authentic DOOM campaign map (such as E1M1 — Hangar from id Software shareware DOOM).

Monsters and combat actions are disabled for pure spatial exploration.
Includes a real-time high-resolution HUD displaying:
- Elapsed time and episode ticks
- Episode progress (coordinates, unique cells, keycards, doors opened)
- Live inference latency (current ms, running mean, P50 ms)
- Interactive controls (Pause, Speed adjustment, Reset, Mode toggle, Graceful Quit)
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import vizdoom as vd

from doom_env import spaces as S
from doom_env.mapinfo import load_mapinfo
from doom_env.sensors import KeyTracker, LevelGeometry, Sensors, ego_rotate
from doom_env.wrapper import GAME_VARIABLES, SKILL, _V
from submission.config import AgentConfig
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from training.checkpoint import load_checkpoint

GV = vd.GameVariable
SPEED_PRESETS: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 0.0)  # 0.0 = uncapped


@dataclass
class DemoControls:
    """Interactive playback controls."""

    paused: bool = False
    speed_idx: int = 2  # default 1.0x (normal real-time speed)
    restart_requested: bool = False
    quit_requested: bool = False
    stochastic: bool = True

    @property
    def speed_multiplier(self) -> float:
        return SPEED_PRESETS[self.speed_idx]

    def speed_up(self) -> None:
        self.speed_idx = min(len(SPEED_PRESETS) - 1, self.speed_idx + 1)

    def slow_down(self) -> None:
        self.speed_idx = max(0, self.speed_idx - 1)


def find_default_wad(candidate_wad: str | Path | None = None) -> tuple[Path, str]:
    """Locate an authentic DOOM or compatible campaign WAD and select default map."""
    vzd_dir = Path(vd.__file__).resolve().parent
    if candidate_wad is not None:
        alias = str(candidate_wad).strip().lower()
        if alias in ("freedoom1", "freedoom1.wad"):
            p = vzd_dir / "freedoom1.wad"
        elif alias in ("freedoom2", "freedoom2.wad"):
            p = vzd_dir / "freedoom2.wad"
        else:
            p = Path(candidate_wad).resolve()
        if p.is_file():
            map_name = "E1M1" if "doom1" in p.name.lower() or "freedoom1" in p.name.lower() else "MAP01"
            return p, map_name

    # Check local training/wads/doom1.wad
    repo_wads = Path(__file__).resolve().parent / "wads"
    doom1 = repo_wads / "doom1.wad"
    if doom1.is_file() and doom1.stat().st_size > 4_000_000:
        return doom1, "E1M1"

    # Check ViZDoom package dir
    fd1 = vzd_dir / "freedoom1.wad"
    if fd1.is_file():
        return fd1, "E1M1"

    fd2 = vzd_dir / "freedoom2.wad"
    if fd2.is_file():
        return fd2, "MAP01"

    raise FileNotFoundError("Could not find any suitable campaign WAD file (doom1.wad, freedoom1.wad, or freedoom2.wad).")


def extract_observation(
    state: vd.GameState,
    geo: LevelGeometry,
    sensors: Sensors,
    keys: KeyTracker,
    *,
    first: bool,
) -> dict[str, np.ndarray]:
    """Extract standard sensor observation matching submission preprocessing format."""
    v = np.asarray(state.game_variables, np.float64)
    geo.update(state.sectors)
    heading = math.radians(v[_V[GV.ANGLE]])
    pvel = (v[_V[GV.VELOCITY_X]], v[_V[GV.VELOCITY_Y]])
    rays, entities = sensors.compute(
        v[_V[GV.POSITION_X]],
        v[_V[GV.POSITION_Y]],
        heading,
        pvel,
        state.objects,
    )
    if first:
        keys.reset(sensors.present_keys)
    else:
        keys.update(sensors.present_keys)
    fwd, right = ego_rotate(pvel[0], pvel[1], heading)

    vitals = np.zeros(len(S.VITALS_FIELDS), np.float32)
    vitals[0:8] = [
        v[_V[x]]
        for x in (
            GV.HEALTH,
            GV.ARMOR,
            GV.SELECTED_WEAPON,
            GV.SELECTED_WEAPON_AMMO,
            GV.AMMO2,
            GV.AMMO3,
            GV.AMMO5,
            GV.AMMO6,
        )
    ]
    vitals[8:14] = keys.held
    vitals[14:17] = (fwd, right, v[_V[GV.VELOCITY_Z]])

    rgb = np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH, 3), np.uint8)
    depth = np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH), np.uint8)
    return {
        "rgb": rgb,
        "depth": depth,
        "vitals": vitals,
        "rays": rays,
        "visible_entities": entities,
    }


class PygameHUDViewer:
    """Manages high-resolution Pygame display window with live HUD overlay."""

    def __init__(self, width: int = 1024, height: int = 768, title: str = "MNEMOS — DOOM Campaign Live Demonstration") -> None:
        import pygame
        pygame.init()
        pygame.font.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Consolas", 14, bold=True)
        self.title_font = pygame.font.SysFont("Consolas", 16, bold=True)

    def process_events(self, ctrl: DemoControls) -> None:
        import pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                ctrl.quit_requested = True
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    ctrl.quit_requested = True
                elif event.key in (pygame.K_SPACE, pygame.K_p):
                    ctrl.paused = not ctrl.paused
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_RIGHTBRACKET, pygame.K_UP):
                    ctrl.speed_up()
                elif event.key in (pygame.K_MINUS, pygame.K_UNDERSCORE, pygame.K_LEFTBRACKET, pygame.K_DOWN):
                    ctrl.slow_down()
                elif event.key == pygame.K_r:
                    ctrl.restart_requested = True
                elif event.key == pygame.K_m:
                    ctrl.stochastic = not ctrl.stochastic

    def render_frame(
        self,
        rgb_buffer: np.ndarray,
        hud_info: dict[str, str | int | float | bool],
    ) -> None:
        import pygame

        # Transpose ViZDoom (H, W, C) buffer to Pygame (W, H, C)
        surf = pygame.surfarray.make_surface(np.transpose(rgb_buffer, (1, 0, 2)))
        scaled = pygame.transform.smoothscale(surf, (self.width, self.height))
        self.screen.blit(scaled, (0, 0))

        # Semi-transparent overlay banners
        top_bar = pygame.Surface((self.width, 54), pygame.SRCALPHA)
        top_bar.fill((10, 14, 20, 215))
        self.screen.blit(top_bar, (0, 0))

        bottom_bar = pygame.Surface((self.width, 94), pygame.SRCALPHA)
        bottom_bar.fill((10, 14, 20, 220))
        self.screen.blit(bottom_bar, (0, self.height - 94))

        # Top Banner Content
        t_title = self.title_font.render(
            f"MNEMOS CAMPAIGN EXPLORATION  ::  {hud_info.get('map_name', 'E1M1')} (Non-Combat / No Monsters)",
            True,
            (0, 255, 180),
        )
        t_ckpt = self.font.render(
            f"Checkpoint: {hud_info.get('checkpoint', 'frozen')}  |  Device: {hud_info.get('device', 'cuda')}",
            True,
            (210, 220, 240),
        )
        self.screen.blit(t_title, (14, 8))
        self.screen.blit(t_ckpt, (14, 30))

        # Top Right Controls Help
        mode_str = "STOCHASTIC" if hud_info.get("stochastic", True) else "DETERMINISTIC"
        speed_str = f"{hud_info.get('speed', 1.0)}x" if hud_info.get("speed", 1.0) > 0 else "MAX"
        pause_str = " [PAUSED]" if hud_info.get("paused", False) else ""
        t_status = self.font.render(
            f"Speed: {speed_str} | Mode: {mode_str}{pause_str}",
            True,
            (255, 215, 0) if hud_info.get("paused") else (180, 220, 255),
        )
        self.screen.blit(t_status, (self.width - t_status.get_width() - 14, 18))

        # Bottom Banner: Telemetry Row 1 (Time & Spatial Progress)
        b_y = self.height - 88
        t_row1 = self.font.render(
            f"Time: {hud_info.get('time_str', '00:00')} (Tic {hud_info.get('tic', 0)} / Step {hud_info.get('step', 0)})  "
            f"| Pos: ({hud_info.get('x', 0):.0f}, {hud_info.get('y', 0):.0f}) Angle: {hud_info.get('angle', 0):.0f}°  "
            f"| Visited: {hud_info.get('cells', 0)} cells",
            True,
            (255, 255, 255),
        )
        self.screen.blit(t_row1, (14, b_y))

        # Bottom Banner: Telemetry Row 2 (Doors, Keys, Latency)
        keys_str = f"Blue={hud_info.get('key_blue', 0)} Red={hud_info.get('key_red', 0)} Yellow={hud_info.get('key_yellow', 0)}"
        t_row2 = self.font.render(
            f"Keys: [{keys_str}]  | Doors: {hud_info.get('doors_opened', 0)} opened (Use Edges: {hud_info.get('use_edges', 0)})  "
            f"| Latency: {hud_info.get('latency_ms', 0):.1f}ms (P50: {hud_info.get('p50_ms', 0):.1f}ms, Mean: {hud_info.get('mean_ms', 0):.1f}ms)",
            True,
            (100, 220, 255),
        )
        self.screen.blit(t_row2, (14, b_y + 24))

        # Bottom Banner: Telemetry Row 3 (Controls Legend & Actions)
        act_str = hud_info.get("actions", "")
        t_row3 = self.font.render(
            f"Controls: [SPACE] Pause | [+/-] Speed | [R] Restart | [M] Mode | [Q/ESC] Stop   | Active: {act_str}",
            True,
            (180, 180, 180),
        )
        self.screen.blit(t_row3, (14, b_y + 48))

        pygame.display.flip()

    def close(self) -> None:
        import pygame
        pygame.quit()


def run_campaign_demo(
    *,
    wad_path: str | Path | None = None,
    map_name: str | None = None,
    checkpoint_path: str | Path = "training/experiments/extended_vizdoom/checkpoints/step_0032896.pt",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    deterministic: bool = False,
    seed: int = 42,
    window_width: int = 1024,
    window_height: int = 768,
    timeout_ticks: int = 4200,  # 120 seconds of game time (35 fps * 120)
    speed_idx: int = 2,
    native_window: bool = False,
    headless: bool = False,
    max_steps: int | None = None,
) -> dict[str, int | float | bool | str]:
    """Execute live demonstration of MNEMOS navigating an authentic DOOM campaign map."""
    resolved_wad, default_map = find_default_wad(wad_path)
    active_map = map_name or default_map

    print("=" * 70, flush=True)
    print(" MNEMOS — Original DOOM Campaign Map Live Demonstration", flush=True)
    print("=" * 70, flush=True)
    print(f" WAD File   : {resolved_wad} ({resolved_wad.stat().st_size:,} bytes)", flush=True)
    print(f" Map Name   : {active_map}", flush=True)
    print(f" Checkpoint : {checkpoint_path}", flush=True)
    print(f" Device     : {device}", flush=True)
    print(f" Mode       : {'Deterministic' if deterministic else 'Stochastic'}", flush=True)
    print(f" Combat     : DISABLED (ATTACK=0, NEXT_WEAPON=0, -nomonsters)", flush=True)
    print(f" Window     : {'Native ViZDoom' if native_window else ('Headless' if headless else f'Pygame {window_width}x{window_height}')}", flush=True)
    print("=" * 70, flush=True)

    # 1. Load MapInfo and Level Geometry
    minfo = load_mapinfo(str(resolved_wad), active_map)

    # 2. Initialize ViZDoom Game Instance
    game = vd.DoomGame()
    # If using shareware doom1.wad or freedoom1/2 as IWAD:
    game.set_doom_game_path(str(resolved_wad))
    game.set_doom_scenario_path(str(resolved_wad))
    game.set_doom_map(active_map)
    game.set_doom_skill(SKILL)
    game.set_mode(vd.Mode.PLAYER)
    game.set_window_visible(native_window and not headless)
    game.set_sound_enabled(False)
    game.set_console_enabled(False)
    game.set_screen_resolution(vd.ScreenResolution.RES_640X480)
    game.set_screen_format(vd.ScreenFormat.RGB24)
    game.set_render_hud(True)
    game.set_render_crosshair(True)
    game.set_render_weapon(False)
    game.set_objects_info_enabled(True)
    game.set_sectors_info_enabled(True)
    game.add_game_args("+skill 3 -nomonsters")
    game.set_available_buttons([getattr(vd.Button, b) for b in S.BUTTONS])
    game.set_available_game_variables(GAME_VARIABLES)
    game.set_episode_timeout(timeout_ticks)
    game.init()

    # 3. Load Policy Network
    cfg = AgentConfig()
    model = DoomPolicyNetwork(cfg).to(device)
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        # Fallback to latest.pt if specific step not found
        fallback = Path("training/experiments/extended_vizdoom/checkpoints/latest.pt")
        if fallback.is_file():
            print(f"[Warning] {ckpt_path} not found; falling back to {fallback}")
            ckpt_path = fallback
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    load_checkpoint(ckpt_path, model, optimizer=None, device=device, verify=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ctrl = DemoControls(speed_idx=speed_idx, stochastic=not deterministic)
    hud_viewer = PygameHUDViewer(window_width, window_height) if (not native_window and not headless) else None

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    latencies: deque[float] = deque(maxlen=200)
    total_steps = 0
    episodes_run = 0
    exit_reached = False
    outcome = "in_progress"

    button_names = [
        "MOVE_FWD", "MOVE_BACK", "TURN_LEFT", "TURN_RIGHT",
        "STRAFE_LEFT", "STRAFE_RIGHT", "ATTACK", "USE", "NEXT_WEAPON",
    ]

    try:
        while not ctrl.quit_requested and (max_steps is None or total_steps < max_steps):
            game.set_seed(seed % (2**31))
            game.new_episode()
            episodes_run += 1
            state = game.get_state()

            geo = LevelGeometry(state.sectors, minfo)
            geo.update(state.sectors)
            sensors = Sensors(geo)
            keys = KeyTracker()

            obs = extract_observation(state, geo, sensors, keys, first=True)
            hidden: torch.Tensor | None = None
            ctrl.restart_requested = False

            ep_step = 0
            use_presses = 0
            use_rising_edges = 0
            prev_use = 0

            door_ids = np.flatnonzero(geo.door_lock >= 0)
            prev_openings = np.where(geo.door_lock >= 0, geo.ceil - geo.floor, 0.0)
            started_doors: set[int] = set()
            opened_doors: set[int] = set()
            door_bounces = 0

            v0 = np.asarray(state.game_variables, np.float64)
            visited: set[tuple[int, int]] = {(int(v0[_V[GV.POSITION_X]] // 32), int(v0[_V[GV.POSITION_Y]] // 32))}
            last_xy = (float(v0[_V[GV.POSITION_X]]), float(v0[_V[GV.POSITION_Y]]))
            last_angle = float(v0[_V[GV.ANGLE]])
            last_act_names = "None"
            step_latency_ms = 0.0

            print(f"\n[Episode {episodes_run}] Started on {active_map} at pos ({last_xy[0]:.0f}, {last_xy[1]:.0f})", flush=True)

            while not game.is_episode_finished() and not ctrl.quit_requested:
                if hud_viewer is not None:
                    hud_viewer.process_events(ctrl)

                if ctrl.quit_requested or ctrl.restart_requested:
                    break

                if ctrl.paused:
                    if hud_viewer is not None:
                        hud_viewer.render_frame(state.screen_buffer, {
                            "map_name": active_map,
                            "checkpoint": ckpt_path.name,
                            "device": device.upper(),
                            "stochastic": ctrl.stochastic,
                            "speed": ctrl.speed_multiplier,
                            "paused": True,
                            "time_str": f"{game.get_episode_time() // 35 // 60:02d}:{(game.get_episode_time() // 35) % 60:02d}",
                            "tic": game.get_episode_time(),
                            "step": ep_step,
                            "x": last_xy[0],
                            "y": last_xy[1],
                            "angle": last_angle,
                            "cells": len(visited),
                            "key_blue": int(keys.held[0] or keys.held[3]),
                            "key_red": int(keys.held[1] or keys.held[4]),
                            "key_yellow": int(keys.held[2] or keys.held[5]),
                            "doors_opened": len(opened_doors),
                            "use_edges": use_rising_edges,
                            "latency_ms": step_latency_ms,
                            "p50_ms": float(np.median(latencies)) if latencies else 0.0,
                            "mean_ms": float(np.mean(latencies)) if latencies else 0.0,
                            "actions": "PAUSED",
                        })
                    time.sleep(0.04)
                    continue

                # Model forward pass with latency timing
                t0 = time.perf_counter()
                x = preprocess_observation(obs, cfg, device)
                with torch.no_grad():
                    logits, val, hidden = model(x, hidden)
                t1 = time.perf_counter()
                step_latency_ms = (t1 - t0) * 1000.0
                latencies.append(step_latency_ms)

                # Action selection (Deterministic vs Stochastic)
                if ctrl.stochastic:
                    act = torch.bernoulli(torch.sigmoid(logits), generator=gen).cpu().numpy().astype(np.int8)
                else:
                    act = (logits > 0.0).cpu().numpy().astype(np.int8)

                # Strict non-combat constraint
                act[6] = 0  # Zero out ATTACK
                act[8] = 0  # Zero out SELECT_NEXT_WEAPON

                use_now = int(act[7])
                use_presses += use_now
                if use_now == 1 and prev_use == 0:
                    use_rising_edges += 1
                prev_use = use_now

                active_buttons = [button_names[i] for i in range(len(act)) if act[i] == 1]
                last_act_names = "+".join(active_buttons) if active_buttons else "IDLE"

                # Advance environment
                game.make_action([int(a) for a in act], S.FRAME_SKIP)
                ep_step += 1
                total_steps += 1

                # Update observation if episode not finished
                if not game.is_episode_finished():
                    state = game.get_state()
                    geo.update(state.sectors)
                    obs = extract_observation(state, geo, sensors, keys, first=False)
                    v_now = np.asarray(state.game_variables, np.float64)
                    last_xy = (float(v_now[_V[GV.POSITION_X]]), float(v_now[_V[GV.POSITION_Y]]))
                    last_angle = float(v_now[_V[GV.ANGLE]])
                    visited.add((int(last_xy[0] // 32), int(last_xy[1] // 32)))

                    if len(door_ids):
                        openings = np.where(geo.door_lock >= 0, geo.ceil - geo.floor, 0.0)
                        for sid in door_ids:
                            si = int(sid)
                            if openings[si] > prev_openings[si] + 0.5:
                                started_doors.add(si)
                            if openings[si] >= 56.0:
                                opened_doors.add(si)
                            elif openings[si] < prev_openings[si] - 1.0:
                                door_bounces += 1
                        prev_openings = openings

                # Render HUD in Pygame window
                if hud_viewer is not None and state.screen_buffer is not None:
                    p50_lat = float(np.median(latencies)) if latencies else 0.0
                    mean_lat = float(np.mean(latencies)) if latencies else 0.0
                    time_secs = game.get_episode_time() // 35
                    time_str = f"{time_secs // 60:02d}:{time_secs % 60:02d}"

                    hud_viewer.render_frame(state.screen_buffer, {
                        "map_name": active_map,
                        "checkpoint": ckpt_path.name,
                        "device": device.upper(),
                        "stochastic": ctrl.stochastic,
                        "speed": ctrl.speed_multiplier,
                        "paused": False,
                        "time_str": time_str,
                        "tic": game.get_episode_time(),
                        "step": ep_step,
                        "x": last_xy[0],
                        "y": last_xy[1],
                        "angle": last_angle,
                        "cells": len(visited),
                        "key_blue": int(keys.held[0] or keys.held[3]),
                        "key_red": int(keys.held[1] or keys.held[4]),
                        "key_yellow": int(keys.held[2] or keys.held[5]),
                        "doors_opened": len(opened_doors),
                        "use_edges": use_rising_edges,
                        "latency_ms": step_latency_ms,
                        "p50_ms": p50_lat,
                        "mean_ms": mean_lat,
                        "actions": last_act_names,
                    })

                # Terminal log every 50 steps
                if ep_step % 50 == 0:
                    p50 = float(np.median(latencies)) if latencies else 0.0
                    print(
                        f"  [Step {ep_step:4d}] Tic: {game.get_episode_time():5d} | Pos: ({last_xy[0]:.0f}, {last_xy[1]:.0f}) | "
                        f"Visited: {len(visited):3d} cells | Doors: {len(opened_doors)} | Latency P50: {p50:.2f}ms",
                        flush=True,
                    )

                if max_steps is not None and total_steps >= max_steps:
                    ctrl.quit_requested = True
                    break

                # Frame rate limiter according to speed multiplier
                if ctrl.speed_multiplier > 0.0 and not headless:
                    base_dt = S.FRAME_SKIP / 35.0
                    time.sleep(base_dt / ctrl.speed_multiplier)

            # Episode summary
            dead = game.is_player_dead()
            timeout = game.is_episode_timeout_reached()
            exit_reached = not dead and not timeout and not ctrl.quit_requested and not ctrl.restart_requested
            outcome = "exit" if exit_reached else ("timeout" if timeout else ("dead" if dead else "stopped"))

            print("\n" + "-" * 70, flush=True)
            print(f" Episode {episodes_run} Finished: outcome={outcome.upper()}", flush=True)
            print(f" Total Steps     : {ep_step}", flush=True)
            print(f" Episode Tics    : {game.get_episode_time()} / {timeout_ticks}", flush=True)
            print(f" Final Position  : ({last_xy[0]:.1f}, {last_xy[1]:.1f})", flush=True)
            print(f" Cells Visited   : {len(visited)} unique 32x32 spatial cells", flush=True)
            print(f" Doors Opened    : {len(opened_doors)} (Started: {len(started_doors)}, Bounces: {door_bounces})", flush=True)
            print(f" Use Button      : {use_presses} presses ({use_rising_edges} rising edges)", flush=True)
            if latencies:
                print(f" Inference P50   : {float(np.median(latencies)):.2f} ms", flush=True)
                print(f" Inference Mean  : {float(np.mean(latencies)):.2f} ms", flush=True)
                print(f" Inference Range : [{min(latencies):.2f} ms .. {max(latencies):.2f} ms]", flush=True)
            print("-" * 70 + "\n", flush=True)

            if ctrl.restart_requested:
                print("[Viewer] Restarting episode with clean recurrent state...", flush=True)
                continue

            # In interactive mode, single episode run finishes unless restarted
            break

    finally:
        if hud_viewer is not None:
            hud_viewer.close()
        game.close()

    return {
        "wad": str(resolved_wad),
        "map": active_map,
        "checkpoint": str(ckpt_path),
        "outcome": outcome,
        "exit_reached": exit_reached,
        "total_steps": total_steps,
        "unique_cells": len(visited),
        "doors_opened": len(opened_doors),
        "p50_latency_ms": round(float(np.median(latencies)), 2) if latencies else 0.0,
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
    }


def run_manual_demo(
    *,
    wad_path: str | Path | None = None,
    map_name: str | None = None,
    seed: int = 42,
    timeout_ticks: int = 10500,  # 300 seconds (5 minutes) of manual gameplay
    sound: bool = True,
    headless: bool = False,
    max_steps: int | None = None,
) -> dict[str, int | float | bool | str]:
    """Launch standard DOOM gameplay with enemies enabled and manual player control."""
    resolved_wad, default_map = find_default_wad(wad_path)
    active_map = map_name or default_map

    print("=" * 70, flush=True)
    print(" DOOM Campaign — Standard Manual Gameplay (Enemies Enabled)", flush=True)
    print("=" * 70, flush=True)
    print(f" WAD File   : {resolved_wad} ({resolved_wad.stat().st_size:,} bytes)", flush=True)
    print(f" Map Name   : {active_map}", flush=True)
    print(f" Control    : MANUAL PLAYER (ViZDoom Spectator Mode)", flush=True)
    print(f" Combat     : ENABLED (Enemies active, weapons & attacks enabled)", flush=True)
    print(f" Window     : {'Headless' if headless else 'Native ViZDoom 1024x768'}", flush=True)
    print(" Controls   : WASD/Arrows Move | Ctrl/Mouse1 Fire | Space/E Use | 1-7 Weapons | Esc Menu/Quit", flush=True)
    print("=" * 70, flush=True)

    game = vd.DoomGame()
    game.set_doom_game_path(str(resolved_wad))
    game.set_doom_scenario_path(str(resolved_wad))
    game.set_doom_map(active_map)
    game.set_doom_skill(SKILL)
    game.set_mode(vd.Mode.SPECTATOR)
    game.set_window_visible(not headless)
    game.set_sound_enabled(sound and not headless)
    game.set_console_enabled(False)
    game.set_screen_resolution(vd.ScreenResolution.RES_1024X768)
    game.set_screen_format(vd.ScreenFormat.RGB24)
    game.set_render_hud(True)
    game.set_render_crosshair(True)
    game.set_render_weapon(True)
    game.set_available_buttons([getattr(vd.Button, b) for b in S.BUTTONS])
    game.set_available_game_variables(GAME_VARIABLES)
    game.add_game_args("+skill 3")
    game.set_episode_timeout(timeout_ticks)
    game.init()

    total_tics = 0
    outcome = "stopped"
    exit_reached = False
    final_health = 100.0
    final_kills = 0.0

    try:
        game.set_seed(seed % (2**31))
        game.new_episode()
        print(f"\n[Manual Episode] Started on {active_map} — enemies enabled!", flush=True)

        while not game.is_episode_finished():
            if max_steps is not None and total_tics >= max_steps:
                break
            t0 = time.perf_counter()
            game.advance_action(1)
            total_tics += 1
            if not game.is_episode_finished():
                st = game.get_state()
                if st is not None and st.game_variables is not None:
                    v = np.asarray(st.game_variables, np.float64)
                    final_health = float(v[_V[GV.HEALTH]])
                    final_kills = float(v[_V[GV.KILLCOUNT]])
            if not headless:
                elapsed = time.perf_counter() - t0
                target_dt = 1.0 / 35.0
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

        dead = game.is_player_dead()
        timeout = game.is_episode_timeout_reached()
        exit_reached = not dead and not timeout and (max_steps is None or total_tics < max_steps)
        outcome = "exit" if exit_reached else ("dead" if dead else ("timeout" if timeout else "stopped"))
    except (KeyboardInterrupt, vd.ViZDoomUnexpectedExitException, vd.ViZDoomErrorException):
        outcome = "stopped"
    finally:
        try:
            game.close()
        except Exception:
            pass

    print("\n" + "-" * 70, flush=True)
    print(f" Manual Episode Finished: outcome={outcome.upper()}", flush=True)
    print(f" Total Tics     : {total_tics} ({total_tics / 35.0:.1f}s)", flush=True)
    print(f" Final Health   : {final_health:.0f}", flush=True)
    print(f" Kills          : {final_kills:.0f}", flush=True)
    print("-" * 70 + "\n", flush=True)

    return {
        "mode": "manual",
        "wad": str(resolved_wad),
        "map": active_map,
        "outcome": outcome,
        "exit_reached": exit_reached,
        "total_tics": total_tics,
        "final_health": final_health,
        "kills": final_kills,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MNEMOS Original DOOM Map Live Demonstration")
    parser.add_argument(
        "--mode",
        choices=("autonomous", "manual"),
        default="autonomous",
        help="autonomous = MNEMOS frozen policy (no monsters/combat); manual = standard player control with enemies",
    )
    parser.add_argument("--wad", default=None, help="Path to DOOM WAD, or 'freedoom1' / 'freedoom2' (default: training/wads/doom1.wad)")
    parser.add_argument("--map", default=None, help="Map name (e.g. E1M1 for Doom 1, MAP01 for Doom 2)")
    parser.add_argument(
        "--checkpoint",
        default="training/experiments/extended_vizdoom/checkpoints/step_0032896.pt",
        help="Path to frozen checkpoint (autonomous mode)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device (cuda or cpu)")
    parser.add_argument("--deterministic", action="store_true", help="Deterministic mode instead of stochastic sampling")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--width", type=int, default=1024, help="Window display width (default: 1024)")
    parser.add_argument("--height", type=int, default=768, help="Window display height (default: 768)")
    parser.add_argument("--timeout-secs", type=int, default=None, help="Episode timeout in seconds (default: 120 autonomous, 300 manual)")
    parser.add_argument("--speed-idx", type=int, default=2, help="Initial speed index (0=0.25x, 1=0.5x, 2=1.0x, 3=1.5x, 4=2.0x, 5=3.0x, 6=MAX)")
    parser.add_argument("--native-window", action="store_true", help="Use native ViZDoom window instead of Pygame HUD window")
    parser.add_argument("--no-sound", action="store_true", help="Disable sound in manual mode")
    parser.add_argument("--headless", action="store_true", help="Run without opening any window (for test verification)")
    parser.add_argument("--max-steps", type=int, default=None, help="Exit after N steps/tics (for testing)")
    args = parser.parse_args(argv)

    if args.mode == "manual":
        timeout_secs = args.timeout_secs if args.timeout_secs is not None else 300
        run_manual_demo(
            wad_path=args.wad,
            map_name=args.map,
            seed=args.seed,
            timeout_ticks=timeout_secs * 35,
            sound=not args.no_sound,
            headless=args.headless,
            max_steps=args.max_steps,
        )
        return 0

    timeout_secs = args.timeout_secs if args.timeout_secs is not None else 120
    run_campaign_demo(
        wad_path=args.wad,
        map_name=args.map,
        checkpoint_path=args.checkpoint,
        device=args.device,
        deterministic=args.deterministic,
        seed=args.seed,
        window_width=args.width,
        window_height=args.height,
        timeout_ticks=timeout_secs * 35,
        speed_idx=args.speed_idx,
        native_window=args.native_window,
        headless=args.headless,
        max_steps=args.max_steps,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
