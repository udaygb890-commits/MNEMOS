"""Live visual evaluation viewer using the actual ViZDoom engine window.

Reuses official ``doom_env`` sensor, geometry, key-tracking, and preprocessing logic
with ``set_window_visible(True)`` in a dedicated research script outside ``env/``.
Never modifies model weights.

Interactive controls (work in terminal OR while the ViZDoom window has focus on Windows):
  SPACE / P  : Pause / Resume playback
  + / ]      : Increase playback speed (0.25x .. 4.0x, Uncapped)
  - / [      : Decrease playback speed
  R          : Restart current episode (resets recurrent GRU state)
  N          : Advance to next scenario
  M          : Toggle Deterministic vs Sampled policy mode
  Q / ESC    : Exit gracefully
"""

from __future__ import annotations

import argparse
import ctypes
import math
import msvcrt
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import vizdoom as vd

from doom_env import spaces as S
from doom_env.mapinfo import load_mapinfo
from doom_env.sensors import KeyTracker, LevelGeometry, Sensors, ego_rotate
from doom_env.wrapper import GAME_VARIABLES, IWAD, SKILL, _V
from submission.config import AgentConfig
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from training.checkpoint import load_checkpoint
from training.extended_runner import build_research_suite

GV = vd.GameVariable
SPEED_PRESETS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 0.0)  # 0.0 = uncapped
RESOLUTION_MAP: dict[str, vd.ScreenResolution] = {
    "640x480": vd.ScreenResolution.RES_640X480,
    "800x600": vd.ScreenResolution.RES_800X600,
    "1024x768": vd.ScreenResolution.RES_1024X768,
    "1280x720": vd.ScreenResolution.RES_1280X720,
    "1600x900": vd.ScreenResolution.RES_1600X900,
    "1920x1080": vd.ScreenResolution.RES_1920X1080,
}


@dataclass
class ViewerControlState:
    """Mutable interactive playback state for live ViZDoom viewing."""

    paused: bool = False
    speed_idx: int = 2  # default 1.0x (~8.75 Hz = 35/4 FPS)
    restart_requested: bool = False
    next_map_requested: bool = False
    quit_requested: bool = False
    stochastic: bool = True

    @property
    def speed_multiplier(self) -> float:
        return SPEED_PRESETS[self.speed_idx]

    def speed_up(self) -> None:
        self.speed_idx = min(len(SPEED_PRESETS) - 1, self.speed_idx + 1)

    def slow_down(self) -> None:
        self.speed_idx = max(0, self.speed_idx - 1)


class _WinKeyPoller:
    """Non-blocking key edge detector using Win32 GetAsyncKeyState + msvcrt."""

    def __init__(self) -> None:
        self._user32 = getattr(ctypes, "windll", None)
        self._user32 = self._user32.user32 if self._user32 is not None else None
        self._prev: dict[int, bool] = {}

    def _edge(self, vk: int) -> bool:
        if self._user32 is None:
            return False
        down = bool(self._user32.GetAsyncKeyState(vk) & 0x8000)
        was = self._prev.get(vk, False)
        self._prev[vk] = down
        return down and not was

    def _viewer_window_focused(self) -> bool:
        if self._user32 is None:
            return False
        fg = self._user32.GetForegroundWindow()
        if not fg:
            return False
        pid = ctypes.c_ulong()
        self._user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
        if int(pid.value) == os.getpid():
            return True
        buf = ctypes.create_unicode_buffer(256)
        self._user32.GetWindowTextW(fg, buf, 256)
        return "vizdoom" in buf.value.lower()

    def poll(self, ctrl: ViewerControlState) -> list[str]:
        events: list[str] = []
        # Check console keys first
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch == " " or ch.lower() == "p":
                ctrl.paused = not ctrl.paused
                events.append("paused" if ctrl.paused else "resumed")
            elif ch in ("+", "=", "]"):
                ctrl.speed_up()
                events.append(f"speed={ctrl.speed_multiplier or 'uncapped'}")
            elif ch in ("-", "_", "["):
                ctrl.slow_down()
                events.append(f"speed={ctrl.speed_multiplier or 'uncapped'}")
            elif ch.lower() == "r":
                ctrl.restart_requested = True
                events.append("restart")
            elif ch.lower() == "n":
                ctrl.next_map_requested = True
                events.append("next_map")
            elif ch.lower() == "m":
                ctrl.stochastic = not ctrl.stochastic
                events.append("sampled" if ctrl.stochastic else "deterministic")
            elif ch.lower() == "q" or ch == "\x1b":
                ctrl.quit_requested = True
                events.append("quit")

        # Poll Win32 virtual keys ONLY when ViZDoom / our process window is focused
        # so typing in external windows cannot hijack or stop the episode.
        if not self._viewer_window_focused():
            return events
        vk_actions = (
            (0x20, "pause"),     # VK_SPACE
            (0x50, "pause"),     # P
            (0xBB, "faster"),    # OEM_PLUS
            (0xDD, "faster"),    # ]
            (0x26, "faster"),    # VK_UP
            (0xBD, "slower"),    # OEM_MINUS
            (0xDB, "slower"),    # [
            (0x28, "slower"),    # VK_DOWN
            (0x52, "restart"),   # R
            (0x4E, "next"),      # N
            (0x4D, "mode"),      # M
            (0x51, "quit"),      # Q
            (0x1B, "quit"),      # ESC
        )
        for vk, kind in vk_actions:
            if self._edge(vk):
                if kind == "pause":
                    ctrl.paused = not ctrl.paused
                    events.append("paused" if ctrl.paused else "resumed")
                elif kind == "faster":
                    ctrl.speed_up()
                    events.append(f"speed={ctrl.speed_multiplier or 'uncapped'}")
                elif kind == "slower":
                    ctrl.slow_down()
                    events.append(f"speed={ctrl.speed_multiplier or 'uncapped'}")
                elif kind == "restart":
                    ctrl.restart_requested = True
                    events.append("restart")
                elif kind == "next":
                    ctrl.next_map_requested = True
                    events.append("next_map")
                elif kind == "mode":
                    ctrl.stochastic = not ctrl.stochastic
                    events.append("sampled" if ctrl.stochastic else "deterministic")
                elif kind == "quit":
                    ctrl.quit_requested = True
                    events.append("quit")
        return events


def _resolve_wad_path(wad_path: str | Path) -> Path:
    alias = str(wad_path).strip().lower()
    vzd_dir = Path(vd.__file__).resolve().parent
    if alias in ("freedoom1", "freedoom1.wad"):
        return vzd_dir / "freedoom1.wad"
    if alias in ("freedoom2", "freedoom2.wad"):
        return vzd_dir / "freedoom2.wad"
    return Path(wad_path).resolve()


def _create_visible_game(
    wad_path: str,
    map_name: str,
    episode_ticks: int,
    *,
    resolution: vd.ScreenResolution = vd.ScreenResolution.RES_1280X720,
    sound_enabled: bool = True,
    nomonsters: bool = True,
    realtime_async: bool = True,
    ticrate: int = 35,
) -> tuple[vd.DoomGame, LevelGeometry | None, Sensors | None, object]:
    resolved = str(Path(wad_path).resolve())
    minfo = load_mapinfo(resolved, map_name)
    is_iwad = Path(resolved).name.lower() in ("freedoom2.wad", "freedoom1.wad", "doom1.wad", "doom2.wad", "doom.wad")

    def _build_and_init(enable_sound: bool) -> vd.DoomGame:
        g = vd.DoomGame()
        g.set_doom_game_path(resolved if is_iwad else IWAD)
        g.set_doom_scenario_path(resolved)
        g.set_doom_map(map_name)
        g.set_doom_skill(SKILL)
        g.set_mode(vd.Mode.ASYNC_PLAYER if realtime_async else vd.Mode.PLAYER)
        if realtime_async:
            g.set_ticrate(max(1, int(ticrate)))
        g.set_window_visible(True)
        g.set_sound_enabled(enable_sound)
        g.set_console_enabled(False)
        g.set_screen_resolution(resolution)
        g.set_screen_format(vd.ScreenFormat.RGB24)
        g.set_depth_buffer_enabled(False)
        g.set_render_hud(True)
        g.set_render_minimal_hud(False)
        g.set_render_crosshair(True)
        g.set_render_weapon(False)
        g.set_render_decals(True)
        g.set_render_particles(True)
        g.set_render_messages(True)
        g.set_objects_info_enabled(True)
        g.set_sectors_info_enabled(True)
        if nomonsters:
            g.add_game_args(f"+skill {SKILL} -nomonsters")
        g.set_available_buttons([getattr(vd.Button, b) for b in S.BUTTONS])
        g.set_available_game_variables(GAME_VARIABLES)
        g.set_episode_timeout(max(0, int(episode_ticks)))
        g.init()
        return g

    try:
        game = _build_and_init(sound_enabled)
    except Exception as exc:
        if sound_enabled:
            print(f"[Viewer Warning] Audio init failed ({exc}); retrying with sound disabled.", flush=True)
            game = _build_and_init(False)
        else:
            traceback.print_exc()
            raise
    return game, None, None, minfo


def _extract_obs(state, geo: LevelGeometry, sensors: Sensors, keys: KeyTracker, *, first: bool) -> dict:
    v = np.asarray(state.game_variables, np.float64)
    geo.update(state.sectors)
    heading = math.radians(v[_V[GV.ANGLE]])
    pvel = (v[_V[GV.VELOCITY_X]], v[_V[GV.VELOCITY_Y]])
    rays, entities = sensors.compute(v[_V[GV.POSITION_X]], v[_V[GV.POSITION_Y]], heading, pvel, state.objects)
    if first:
        keys.reset(sensors.present_keys)
    else:
        keys.update(sensors.present_keys)
    fwd, right = ego_rotate(pvel[0], pvel[1], heading)

    vitals = np.zeros(len(S.VITALS_FIELDS), np.float32)
    vitals[0:8] = [
        v[_V[x]]
        for x in (
            GV.HEALTH, GV.ARMOR, GV.SELECTED_WEAPON, GV.SELECTED_WEAPON_AMMO,
            GV.AMMO2, GV.AMMO3, GV.AMMO5, GV.AMMO6,
        )
    ]
    vitals[8:14] = keys.held
    vitals[14:17] = (fwd, right, v[_V[GV.VELOCITY_Z]])
    rgb = np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH, 3), np.uint8)
    depth = np.zeros((S.SCREEN_HEIGHT, S.SCREEN_WIDTH), np.uint8)
    return {"rgb": rgb, "depth": depth, "vitals": vitals, "rays": rays, "visible_entities": entities}


def run_live_viewer(
    *,
    checkpoint_path: str | Path = "training/experiments/extended_vizdoom/checkpoints/step_0032896.pt",
    scenario_name: str = "dev_keycard_vault",
    wad_path: str | Path | None = None,
    map_name: str = "MAP01",
    episode_ticks: int | None = None,
    resolution: str = "1280x720",
    sound_enabled: bool = True,
    realtime_async: bool = True,
    nomonsters: bool = True,
    device: str = "cuda",
    stochastic: bool = True,
    seed: int = 0,
    speed_idx: int = 2,
    max_steps: int | None = None,
    auto_exit: bool = False,
) -> dict[str, int | float | bool | str]:
    """Launch interactive live evaluation in the actual ViZDoom window."""
    if resolution.lower() not in RESOLUTION_MAP:
        raise ValueError(f"unsupported resolution {resolution!r}; expected one of {list(RESOLUTION_MAP.keys())}")
    screen_res = RESOLUTION_MAP[resolution.lower()]

    if wad_path is not None:
        resolved_wad = _resolve_wad_path(wad_path)
        if not resolved_wad.is_file():
            raise FileNotFoundError(f"WAD file not found: {resolved_wad}")
        sp_list = [
            SimpleNamespace(
                name=f"{resolved_wad.stem}:{map_name.upper()}",
                wad_path=str(resolved_wad),
                map_name=map_name.upper(),
                episode_ticks=0 if episode_ticks is None else int(episode_ticks),
                split="campaign",
                category="official_wad",
                description=f"Standard campaign {map_name.upper()} ({resolved_wad.name})",
            )
        ]
        scenario_names = [sp_list[0].name]
        idx = 0
    else:
        suite = build_research_suite()
        scenario_names = list(suite.keys())
        if scenario_name not in suite:
            raise KeyError(f"unknown scenario {scenario_name!r}; expected one of {scenario_names}")
        sp_list = [
            SimpleNamespace(
                name=suite[k].name,
                wad_path=suite[k].wad_path,
                map_name="MAP01",
                episode_ticks=suite[k].episode_ticks if episode_ticks is None else int(episode_ticks),
                split=suite[k].split,
                category=suite[k].category,
                description=suite[k].description,
            )
            for k in scenario_names
        ]
        idx = scenario_names.index(scenario_name)

    cfg = AgentConfig()
    model = DoomPolicyNetwork(cfg).to(device)
    load_checkpoint(checkpoint_path, model, optimizer=None, device=device, verify=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Warm up PyTorch/CUDA kernels before starting real-time ViZDoom playback
    with torch.no_grad():
        warmup_x = torch.zeros(cfg.sensor_input_dim, dtype=torch.float32, device=device)
        model(warmup_x, None)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    ctrl = ViewerControlState(
        speed_idx=max(0, min(len(SPEED_PRESETS) - 1, int(speed_idx))),
        stochastic=stochastic,
    )
    poller = _WinKeyPoller()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    total_steps = 0
    episodes_completed = 0
    exits_reached = 0
    last_episode_diag: dict[str, int | float | bool | str] = {}

    def _target_ticrate() -> int:
        return max(1, int(round(35 * ctrl.speed_multiplier))) if ctrl.speed_multiplier > 0.0 else 1000

    print("\n=== MNEMOS Live ViZDoom Visual Evaluator ===", flush=True)
    print(
        f"Checkpoint: {checkpoint_path} (verified, frozen eval only)\n"
        f"Device: {device} | Mode: {'ASYNC 35 TPS' if realtime_async else 'SYNC'} | "
        f"Resolution: {resolution} | Monsters: {'OFF (-nomonsters)' if nomonsters else 'ON'}\n"
        "Controls (when ViZDoom or console focused): "
        "[SPACE/P] Pause/Resume | [+/-] Speed | [R] Restart | [N] Next Map | [M] Sample/Det | [Q/ESC] Quit",
        flush=True,
    )

    while not ctrl.quit_requested:
        sp = sp_list[idx]
        g, geo, sensors, minfo = _create_visible_game(
            sp.wad_path,
            sp.map_name,
            sp.episode_ticks,
            resolution=screen_res,
            sound_enabled=sound_enabled,
            nomonsters=nomonsters,
            realtime_async=realtime_async,
            ticrate=_target_ticrate(),
        )
        keys = KeyTracker()
        print(f"\n[Viewer] Map: {sp.name} ({sp.split} / {sp.category}) - {sp.description}", flush=True)

        try:
            while not ctrl.quit_requested and not ctrl.next_map_requested:
                g.set_seed(seed % (2**31))
                g.new_episode()
                state = g.get_state()
                if state is None:
                    raise RuntimeError("ViZDoom returned no initial game state after new_episode().")
                if geo is None:
                    geo = LevelGeometry(state.sectors, minfo)
                    sensors = Sensors(geo)
                assert sensors is not None
                obs = _extract_obs(state, geo, sensors, keys, first=True)
                hidden: torch.Tensor | None = None
                ctrl.restart_requested = False
                engine_paused = False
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
                visited = {(int(v0[_V[GV.POSITION_X]] // 32), int(v0[_V[GV.POSITION_Y]] // 32))}
                last_xy = (float(v0[_V[GV.POSITION_X]]), float(v0[_V[GV.POSITION_Y]]))

                while not g.is_episode_finished():
                    prev_speed_idx = ctrl.speed_idx
                    events = poller.poll(ctrl)
                    for ev in events:
                        print(f"  [Control] {ev}", flush=True)
                    if ctrl.quit_requested or ctrl.restart_requested or ctrl.next_map_requested:
                        break

                    if realtime_async and ctrl.speed_idx != prev_speed_idx:
                        g.set_ticrate(_target_ticrate())

                    if ctrl.paused:
                        if realtime_async and not engine_paused:
                            g.send_game_command("pause")
                            engine_paused = True
                        time.sleep(0.05)
                        continue
                    elif realtime_async and engine_paused:
                        g.send_game_command("pause")
                        engine_paused = False

                    x = preprocess_observation(obs, cfg, device)
                    with torch.no_grad():
                        logits, _, hidden = model(x, hidden)
                    if ctrl.stochastic:
                        act = torch.bernoulli(torch.sigmoid(logits), generator=gen).cpu().numpy().astype(np.int8)
                    else:
                        act = (logits > 0.0).cpu().numpy().astype(np.int8)
                    # Exclude combat actions during non-combat research visualization
                    act[6] = 0
                    act[8] = 0

                    use_now = int(act[7])
                    use_presses += use_now
                    if use_now == 1 and prev_use == 0:
                        use_rising_edges += 1
                    prev_use = use_now

                    g.make_action([int(a) for a in act], S.FRAME_SKIP)
                    ep_step += 1
                    total_steps += 1

                    if not g.is_episode_finished():
                        st_now = g.get_state()
                        if st_now is None:
                            break
                        obs = _extract_obs(st_now, geo, sensors, keys, first=False)
                        v_now = np.asarray(st_now.game_variables, np.float64)
                        last_xy = (float(v_now[_V[GV.POSITION_X]]), float(v_now[_V[GV.POSITION_Y]]))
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

                    if total_steps == 1 or total_steps % 25 == 0:
                        spd_str = f"{ctrl.speed_multiplier}x" if ctrl.speed_multiplier > 0 else "max"
                        print(
                            f"  step={ep_step:3d} tic={g.get_episode_time():4d} pos=({last_xy[0]:.0f},{last_xy[1]:.0f}) "
                            f"keys={int(np.sum(keys.held))} doors={len(opened_doors)} use_edges={use_rising_edges} "
                            f"cells={len(visited)} mode={'SAMP' if ctrl.stochastic else 'DET'} speed={spd_str}",
                            flush=True,
                        )

                    if max_steps is not None and total_steps >= max_steps:
                        ctrl.quit_requested = True
                        break

                    if not realtime_async and ctrl.speed_multiplier > 0.0:
                        base_dt = S.FRAME_SKIP / 35.0
                        time.sleep(base_dt / ctrl.speed_multiplier)

                if ctrl.restart_requested:
                    print("  [Viewer] Episode restarted cleanly; GRU state reset.", flush=True)
                    continue
                if ctrl.quit_requested or ctrl.next_map_requested:
                    last_episode_diag = {
                        "scenario": sp.name,
                        "exit_reached": False,
                        "outcome": "interrupted",
                        "steps": ep_step,
                        "keys": int(np.sum(keys.held)),
                        "doors_started": len(started_doors),
                        "doors_opened": len(opened_doors),
                        "door_bounces": door_bounces,
                        "use_presses": use_presses,
                        "use_rising_edges": use_rising_edges,
                        "unique_cells": len(visited),
                        "final_x": round(last_xy[0], 1),
                        "final_y": round(last_xy[1], 1),
                    }
                    print(
                        f"  [Viewer Stopped] steps={ep_step} tic={g.get_episode_time()} "
                        f"doors={len(opened_doors)} cells={len(visited)} final=({last_xy[0]:.0f},{last_xy[1]:.0f})",
                        flush=True,
                    )
                    break

                dead = g.is_player_dead()
                timeout = g.is_episode_timeout_reached()
                exit_ok = not dead and not timeout
                outcome = "exit" if exit_ok else ("dead" if dead else "timeout")
                episodes_completed += 1
                if exit_ok:
                    exits_reached += 1
                last_episode_diag = {
                    "scenario": sp.name,
                    "exit_reached": exit_ok,
                    "outcome": outcome,
                    "steps": ep_step,
                    "keys": int(np.sum(keys.held)),
                    "doors_started": len(started_doors),
                    "doors_opened": len(opened_doors),
                    "door_bounces": door_bounces,
                    "use_presses": use_presses,
                    "use_rising_edges": use_rising_edges,
                    "unique_cells": len(visited),
                    "final_x": round(last_xy[0], 1),
                    "final_y": round(last_xy[1], 1),
                }
                print(
                    f"  [Episode End] outcome={outcome} exit_reached={exit_ok} steps={ep_step} "
                    f"keys={int(np.sum(keys.held))} doors_started={len(started_doors)} doors_opened={len(opened_doors)} "
                    f"bounces={door_bounces} use={use_presses} (edges={use_rising_edges}) "
                    f"cells={len(visited)} final=({last_xy[0]:.0f},{last_xy[1]:.0f})",
                    flush=True,
                )
                if auto_exit:
                    ctrl.quit_requested = True
                    break
        except Exception:
            traceback.print_exc()
            raise
        finally:
            try:
                g.close()
            except Exception:
                traceback.print_exc()

        if ctrl.next_map_requested:
            ctrl.next_map_requested = False
            idx = (idx + 1) % len(scenario_names)

    return {
        "total_steps": total_steps,
        "episodes_completed": episodes_completed,
        "exits_reached": exits_reached,
        "clean_exit": True,
        **{f"last_{k}": v for k, v in last_episode_diag.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MNEMOS Live ViZDoom Window Visual Evaluator")
    parser.add_argument(
        "--checkpoint",
        default="training/experiments/extended_vizdoom/checkpoints/step_0032896.pt",
    )
    parser.add_argument("--scenario", default="dev_keycard_vault")
    parser.add_argument("--wad", default=None, help="Path to official/campaign WAD (e.g. freedoom2.wad)")
    parser.add_argument("--map", default="MAP01", help="Map lump inside WAD (default: MAP01)")
    parser.add_argument("--episode-ticks", type=int, default=None, help="Tick cap (0 = unlimited; default: 0 for --wad)")
    parser.add_argument("--resolution", default="1280x720", choices=list(RESOLUTION_MAP.keys()))
    parser.add_argument("--no-sound", action="store_true", help="Disable audio")
    parser.add_argument("--no-async", action="store_true", help="Use synchronous PLAYER mode instead of real-time ASYNC_PLAYER")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed-idx", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--auto-exit", action="store_true")
    args = parser.parse_args(argv)

    try:
        run_live_viewer(
            checkpoint_path=args.checkpoint,
            scenario_name=args.scenario,
            wad_path=args.wad,
            map_name=args.map,
            episode_ticks=args.episode_ticks,
            resolution=args.resolution,
            sound_enabled=not args.no_sound,
            realtime_async=not args.no_async,
            device=args.device,
            stochastic=not args.deterministic,
            seed=args.seed,
            speed_idx=args.speed_idx,
            max_steps=args.max_steps,
            auto_exit=args.auto_exit,
        )
    except KeyboardInterrupt:
        print("\n[Viewer] Stopped by user (Ctrl+C).", flush=True)
        return 0
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
