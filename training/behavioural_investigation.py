"""Direct ViZDoom behavioural investigation on frozen checkpoints (monster-free, combat disabled).

Measures complete episode lifecycles, configured termination vs 128-step cutoff censoring,
additive shaped-reward decomposition vs actual completion, and captures actual ViZDoom
gameplay footage (APNG video + multi-frame PNG storyboards + per-step trajectory CSVs).
"""

from __future__ import annotations

import argparse
import csv
import math
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pygame
import torch
from torch.distributions import Bernoulli

from doom_env import make_env
from doom_env import spaces as S
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from training.checkpoint import load_checkpoint, verify_checkpoint
from training.config import TrainingConfig
from training.env_eval import NON_COMBAT_FIXTURES, NonCombatProgressTracker
from training.extended_runner import (
    DoomResearchEnvSpec,
    _atomic_write_json,
    _mask_combat_actions,
    build_research_suite,
)
from training.seed import get_experiment_metadata
from training.viz import (
    AMBER,
    AXIS,
    BG,
    BLUE,
    CRIMSON,
    GRID,
    PANEL_BG,
    PURPLE,
    SLATE,
    TEAL,
    TEXT,
    _draw_text,
    _init_pygame,
)
from training.wad_builder import CUSTOM_SCENARIOS

DEFAULT_CHECKPOINTS: tuple[tuple[str, str], ...] = (
    ("phase4_baseline", "training/experiments/phase4_noncombat_doom/weights/agent.pt"),
    ("extended_32896", "training/experiments/extended_vizdoom/checkpoints/step_0032896.pt"),
    ("post_stab_latest", "training/experiments/post_stabilization/checkpoints/latest.pt"),
)

DEFAULT_FOOTAGE_CASES: tuple[dict[str, Any], ...] = (
    {
        "case_id": "phase4_familiar_door_det_fail",
        "checkpoint_label": "phase4_baseline",
        "scenario": "familiar_door_puzzle",
        "stochastic": False,
        "seed": 0,
        "note": "Deterministic continuous USE=1 latch failure (edges=1, doors=0)",
    },
    {
        "case_id": "ext32k_familiar_door_samp_ok",
        "checkpoint_label": "extended_32896",
        "scenario": "familiar_door_puzzle",
        "stochastic": True,
        "seed": 0,
        "note": "Successful sampled door opening and exit",
    },
    {
        "case_id": "ext32k_double_lock_samp_ok",
        "checkpoint_label": "extended_32896",
        "scenario": "unseen_double_lock_sequence",
        "stochastic": True,
        "seed": 0,
        "note": "Successful held-out sequential 2-keycard + 2-locked-door puzzle",
    },
    {
        "case_id": "ext32k_blue_key_backtrack_samp_ok",
        "checkpoint_label": "extended_32896",
        "scenario": "unseen_blue_key_backtrack",
        "stochastic": True,
        "seed": 0,
        "note": "Successful held-out opposite-heading Blue key retrieval and backtrack",
    },
    {
        "case_id": "ext32k_keycard_vault_samp_fail",
        "checkpoint_label": "extended_32896",
        "scenario": "dev_keycard_vault",
        "stochastic": True,
        "seed": 0,
        "note": "Locked door stagnation without entering North Red-keycard alcove",
    },
    {
        "case_id": "ext32k_memory_fork_north_samp_fail",
        "checkpoint_label": "extended_32896",
        "scenario": "unseen_memory_fork_north",
        "stochastic": True,
        "seed": 0,
        "note": "Post-occlusion fork failure after opening mid-corridor door",
    },
    {
        "case_id": "post32k_memory_south_samp_hack_fail",
        "checkpoint_label": "post_stab_latest",
        "scenario": "unseen_memory_fork_south",
        "stochastic": True,
        "seed": 0,
        "note": "High shaped exploration return (~+10) despite 0 doors opened and 0 exit",
    },
    {
        "case_id": "post32k_corridor_det_fail",
        "checkpoint_label": "post_stab_latest",
        "scenario": "familiar_corridor_exit",
        "stochastic": False,
        "seed": 0,
        "note": "Deterministic regression stalling near spawn with continuous USE=1",
    },
)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _encode_rgb_scanlines(surf: pygame.Surface) -> bytes:
    w, h = surf.get_size()
    rgb_bytes = pygame.image.tobytes(surf, "RGB")
    stride = w * 3
    # Prepend PNG filter byte 0x00 to each scanline
    rows = [b"\x00" + rgb_bytes[y * stride : (y + 1) * stride] for y in range(h)]
    return zlib.compress(b"".join(rows), level=6)


def write_apng_from_surfaces(
    frames: list[pygame.Surface],
    out_path: str | Path,
    *,
    fps: float = 8.0,
) -> Path:
    """Write an APNG animation cleanly using pure stdlib PNG/zlib chunks."""
    if not frames:
        raise ValueError("frames cannot be empty")
    w, h = frames[0].get_size()
    delay_den = 1000
    delay_num = max(1, int(round(delay_den / max(fps, 0.5))))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts: list[bytes] = [
        b"\x89PNG\r\n\x1a\n",
        _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)),
        _png_chunk(b"acTL", struct.pack(">II", len(frames), 0)),
    ]

    seq = 0
    for idx, surf in enumerate(frames):
        if surf.get_size() != (w, h):
            surf = pygame.transform.scale(surf, (w, h))
        compressed = _encode_rgb_scanlines(surf)
        fctl = struct.pack(
            ">IIIIIHHBB",
            seq,
            w,
            h,
            0,
            0,
            delay_num,
            delay_den,
            0,
            0,
        )
        parts.append(_png_chunk(b"fcTL", fctl))
        seq += 1
        if idx == 0:
            parts.append(_png_chunk(b"IDAT", compressed))
        else:
            parts.append(_png_chunk(b"fdAT", struct.pack(">I", seq) + compressed))
            seq += 1

    parts.append(_png_chunk(b"IEND", b""))
    out.write_bytes(b"".join(parts))
    return out


@dataclass
class DecomposedRewardBreakdown:
    """Exact component decomposition matching NonCombatProgressTracker.step_reward."""

    r_step: float = 0.0
    r_cell: float = 0.0
    r_key: float = 0.0
    r_door_start: float = 0.0
    r_door_open: float = 0.0
    r_door_bounce: float = 0.0
    r_exit: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.r_step
            + self.r_cell
            + self.r_key
            + self.r_door_start
            + self.r_door_open
            + self.r_door_bounce
            + self.r_exit
        )


class DecomposedProgressTracker:
    """Mirrors NonCombatProgressTracker identically while breaking down every component."""

    def __init__(self) -> None:
        self._ref = NonCombatProgressTracker()
        self._visited: set[tuple[int, int]] = set()
        self._prev_keys: float = 0.0
        self._started_doors: set[int] = set()
        self._opened_doors: set[int] = set()
        self._prev_openings: np.ndarray | None = None
        self.totals = DecomposedRewardBreakdown()
        self.door_bounces: int = 0

    def reset(self, priv: dict[str, Any]) -> None:
        self._ref.reset(priv)
        self._visited = {(int(priv["x"] // 32), int(priv["y"] // 32))}
        self._prev_keys = float(np.sum(priv["keys"]))
        self._started_doors = set()
        self._opened_doors = set()
        self._prev_openings = NonCombatProgressTracker._door_openings(priv)
        self.totals = DecomposedRewardBreakdown()
        self.door_bounces = 0

    def step(self, priv: dict[str, Any], *, exit_reached: bool) -> tuple[float, DecomposedRewardBreakdown]:
        ref_r = self._ref.step_reward(priv, exit_reached=exit_reached)
        delta = DecomposedRewardBreakdown(r_step=-0.01)

        cell = (int(priv["x"] // 32), int(priv["y"] // 32))
        if cell not in self._visited:
            self._visited.add(cell)
            delta.r_cell += 0.15

        curr_keys = float(np.sum(priv["keys"]))
        if curr_keys > self._prev_keys:
            delta.r_key += 1.5 * (curr_keys - self._prev_keys)
            self._prev_keys = curr_keys

        openings = NonCombatProgressTracker._door_openings(priv)
        if openings is not None and self._prev_openings is not None:
            lock = priv["door_lock"]
            door_ids = np.flatnonzero(lock >= 0)
            for sid in door_ids:
                si = int(sid)
                if si not in self._started_doors and openings[si] > self._prev_openings[si] + 0.5:
                    self._started_doors.add(si)
                    delta.r_door_start += 1.5
                if si not in self._opened_doors and openings[si] >= 56.0:
                    self._opened_doors.add(si)
                    delta.r_door_open += 1.5
                elif openings[si] < self._prev_openings[si] - 1.0:
                    delta.r_door_bounce -= 0.15
                    self.door_bounces += 1
            self._prev_openings = openings.copy()

        if exit_reached:
            delta.r_exit += 3.0

        self.totals.r_step += delta.r_step
        self.totals.r_cell += delta.r_cell
        self.totals.r_key += delta.r_key
        self.totals.r_door_start += delta.r_door_start
        self.totals.r_door_open += delta.r_door_open
        self.totals.r_door_bounce += delta.r_door_bounce
        self.totals.r_exit += delta.r_exit

        if abs(delta.total - ref_r) > 1e-6:
            raise AssertionError(f"Tracker divergence: {delta.total} vs {ref_r}")
        return delta.total, delta


def _load_frozen_model(ckpt_path: str | Path, cfg: TrainingConfig, device: str) -> DoomPolicyNetwork:
    p = Path(ckpt_path)
    verify_checkpoint(p)
    model = DoomPolicyNetwork(cfg.agent).to(device)
    load_checkpoint(p, model, optimizer=None, device=device, verify=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _scenario_grid(name: str) -> str | None:
    if name in CUSTOM_SCENARIOS:
        return CUSTOM_SCENARIOS[name].grid
    short = name.removeprefix("familiar_")
    return NON_COMBAT_FIXTURES.get(short)


def _draw_minimap(
    surf: pygame.Surface,
    rect: pygame.Rect,
    *,
    sector_polys: list[tuple[int, np.ndarray]],
    trail_xy: list[tuple[float, float]],
    angle_deg: float,
    door_lock: np.ndarray | None,
    door_openings: np.ndarray | None,
    grid_ascii: str | None,
) -> None:
    pygame.draw.rect(surf, (244, 247, 251), rect)
    pygame.draw.rect(surf, AXIS, rect, 1)

    all_pts: list[np.ndarray] = []
    for _, lines in sector_polys:
        if len(lines):
            all_pts.append(lines[:, :2])
            all_pts.append(lines[:, 2:])
    if not all_pts:
        return
    pts = np.vstack(all_pts)
    min_x, min_y = float(pts[:, 0].min()), float(pts[:, 1].min())
    max_x, max_y = float(pts[:, 0].max()), float(pts[:, 1].max())
    span_x = max(max_x - min_x, 64.0)
    span_y = max(max_y - min_y, 64.0)
    pad = 14
    scale = min((rect.width - 2 * pad) / span_x, (rect.height - 2 * pad) / span_y)
    ox = rect.left + (rect.width - span_x * scale) * 0.5
    oy = rect.bottom - (rect.height - span_y * scale) * 0.5

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return (int(round(ox + (wx - min_x) * scale)), int(round(oy - (wy - min_y) * scale)))

    # Optional tile semantic markers if UDMF grid known
    if grid_ascii:
        rows = [ln.rstrip() for ln in grid_ascii.strip("\n").splitlines()]
        h = len(rows)
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch in ("E", "D", "R", "B", "Y", "S", "r", "b", "y", "h"):
                    cx = (c + 0.5) * 64.0
                    cy = (h - r - 0.5) * 64.0
                    px, py = to_px(cx, cy)
                    half = max(3, int(round(22 * scale)))
                    color = (
                        (22, 163, 74) if ch == "E"
                        else (217, 119, 6) if ch in ("D", "S")
                        else (220, 38, 38) if ch in ("R", "r")
                        else (37, 99, 235) if ch in ("B", "b")
                        else (202, 138, 4) if ch in ("Y", "y")
                        else (13, 148, 136)
                    )
                    if ch in ("r", "b", "y", "h"):
                        pygame.draw.circle(surf, color, (px, py), max(3, half // 2))
                    else:
                        pygame.draw.rect(surf, color, pygame.Rect(px - half, py - half, half * 2, half * 2), 2)

    # Sector outlines + active door highlights
    for sec_idx, (_, lines) in enumerate(sector_polys):
        col = (148, 163, 184)
        width = 1
        if door_lock is not None and door_openings is not None and sec_idx < len(door_lock):
            lk = int(door_lock[sec_idx])
            if lk >= 0:
                is_open = float(door_openings[sec_idx]) >= 56.0
                col = (22, 163, 74) if is_open else (220, 38, 38)
                width = 3
        for ln in lines:
            pygame.draw.line(surf, col, to_px(float(ln[0]), float(ln[1])), to_px(float(ln[2]), float(ln[3])), width)

    # Breadcrumb path
    if len(trail_xy) >= 2:
        pts_px = [to_px(x, y) for x, y in trail_xy]
        pygame.draw.lines(surf, BLUE, False, pts_px, 2)
    if trail_xy:
        sx, sy = to_px(*trail_xy[0])
        pygame.draw.circle(surf, TEAL, (sx, sy), 4)
        ax, ay = to_px(*trail_xy[-1])
        pygame.draw.circle(surf, CRIMSON, (ax, ay), 5)
        rad = math.radians(angle_deg)
        hx = int(round(ax + math.cos(rad) * 14))
        hy = int(round(ay - math.sin(rad) * 14))
        pygame.draw.line(surf, CRIMSON, (ax, ay), (hx, hy), 2)


def _render_frame_panel(
    rgb: np.ndarray,
    *,
    sector_polys: list[tuple[int, np.ndarray]],
    grid_ascii: str | None,
    trail_xy: list[tuple[float, float]],
    angle_deg: float,
    door_lock: np.ndarray | None,
    door_openings: np.ndarray | None,
    info_lines: list[str],
    title: str,
    status_color: tuple[int, int, int],
) -> pygame.Surface:
    _init_pygame()
    w, h = 680, 340
    surf = pygame.Surface((w, h))
    surf.fill(BG)

    # Header band
    pygame.draw.rect(surf, PANEL_BG, pygame.Rect(0, 0, w, 28))
    pygame.draw.line(surf, GRID, (0, 28), (w, 28), 1)
    _draw_text(surf, title, (10, 14), size=12, bold=True, color=status_color, align="midleft")

    # Left: Actual ViZDoom RGB frame upscaled 2x (320x240)
    fp_rect = pygame.Rect(10, 36, 320, 240)
    raw_surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    scaled = pygame.transform.scale(raw_surf, (fp_rect.width, fp_rect.height))
    surf.blit(scaled, fp_rect.topleft)
    pygame.draw.rect(surf, AXIS, fp_rect, 1)

    # Right: Vector floorplan + breadcrumb trail
    map_rect = pygame.Rect(344, 36, 326, 240)
    _draw_minimap(
        surf,
        map_rect,
        sector_polys=sector_polys,
        trail_xy=trail_xy,
        angle_deg=angle_deg,
        door_lock=door_lock,
        door_openings=door_openings,
        grid_ascii=grid_ascii,
    )

    # Bottom telemetry bar
    pygame.draw.rect(surf, PANEL_BG, pygame.Rect(10, 282, w - 20, 50))
    pygame.draw.rect(surf, GRID, pygame.Rect(10, 282, w - 20, 50), 1)
    for idx, line in enumerate(info_lines[:2]):
        _draw_text(surf, line, (18, 294 + idx * 20), size=11, bold=(idx == 0), color=TEXT, align="midleft")
    return surf


def _build_storyboard(panels: list[pygame.Surface], out_png: Path, header: str) -> Path:
    _init_pygame()
    cols = 2
    rows = (len(panels) + cols - 1) // cols
    pw, ph = panels[0].get_size()
    margin = 10
    head_h = 34
    cw = cols * pw + (cols + 1) * margin
    ch = head_h + rows * ph + (rows + 1) * margin
    canvas = pygame.Surface((cw, ch))
    canvas.fill(BG)
    _draw_text(canvas, header, (margin, 18), size=14, bold=True, align="midleft")
    for i, pan in enumerate(panels):
        r, c = divmod(i, cols)
        x = margin + c * (pw + margin)
        y = head_h + margin + r * (ph + margin)
        canvas.blit(pan, (x, y))
        pygame.draw.rect(canvas, AXIS, pygame.Rect(x, y, pw, ph), 1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(canvas, str(out_png))
    return out_png


def capture_footage_case(
    model: DoomPolicyNetwork,
    cfg: TrainingConfig,
    spec: DoomResearchEnvSpec,
    *,
    checkpoint_label: str,
    case_id: str,
    stochastic: bool,
    seed: int,
    policy_seed: int,
    out_dir: Path,
    device: str,
) -> dict[str, Any]:
    """Run one real ViZDoom episode with render_buffers=True and record APNG + storyboard + trace CSV."""
    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(policy_seed)
    case_dir = out_dir / "footage" / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(spec.wad_path, "MAP01", episode_ticks=spec.episode_ticks, render_buffers=True)
    grid_ascii = _scenario_grid(spec.name)
    trace_rows: list[dict[str, Any]] = []
    frames: list[pygame.Surface] = []
    frame_meta: list[dict[str, Any]] = []

    try:
        obs, _ = env.reset(seed=seed)
        polys = env.sector_polygons()
        tracker = DecomposedProgressTracker()
        priv0 = env.privileged_state()
        tracker.reset(priv0)

        lock = priv0.get("door_lock")
        door_ids = np.flatnonzero(lock >= 0) if lock is not None else np.array([], dtype=np.int64)
        prev_openings = (
            np.where(lock >= 0, priv0["sector_ceiling"] - priv0["sector_floor"], 0.0)
            if lock is not None
            else None
        )
        started_doors: set[int] = set()
        opened_doors: set[int] = set()

        hidden: torch.Tensor | None = None
        trail_xy: list[tuple[float, float]] = [(float(priv0["x"]), float(priv0["y"]))]
        prev_use = 0
        use_presses = 0
        use_edges = 0
        steps = 0
        env_ret = 0.0
        sample_stride = max(1, (spec.episode_ticks // S.FRAME_SKIP) // 48)
        event_steps: set[int] = {1}
        outcome = "unknown"

        while True:
            x = preprocess_observation(obs, cfg.agent, dev)
            with torch.no_grad():
                logits, _, hidden = model(x, hidden)
            probs = torch.sigmoid(logits)
            if stochastic:
                act_np = torch.bernoulli(probs, generator=gen).cpu().numpy().astype(np.int8)
            else:
                act_np = (logits > 0.0).cpu().numpy().astype(np.int8)
            act_np = _mask_combat_actions(act_np)

            use_now = int(act_np[7])
            is_edge = 1 if (use_now == 1 and prev_use == 0) else 0
            use_presses += use_now
            use_edges += is_edge
            prev_use = use_now

            rgb_before = obs["rgb"].copy()
            obs, raw_r, term, trunc, info = env.step(act_np)
            priv = env.privileged_state()
            exit_reached = bool(info.get("exit_reached", False))
            step_r, d_r = tracker.step(priv, exit_reached=exit_reached)
            env_ret += float(raw_r)
            steps += 1
            trail_xy.append((float(priv["x"]), float(priv["y"])))

            openings = (
                np.where(lock >= 0, priv["sector_ceiling"] - priv["sector_floor"], 0.0)
                if lock is not None
                else None
            )
            door_event = False
            if openings is not None and prev_openings is not None:
                for sid in door_ids:
                    si = int(sid)
                    if si not in started_doors and openings[si] > prev_openings[si] + 0.5:
                        started_doors.add(si)
                        door_event = True
                    if si not in opened_doors and openings[si] >= 56.0:
                        opened_doors.add(si)
                        door_event = True
                prev_openings = openings.copy()

            if d_r.r_key > 0 or door_event or term or trunc:
                event_steps.add(steps)

            h_norm = float(hidden.norm().item()) if hidden is not None else 0.0
            mode_s = "SAMP" if stochastic else "DET"
            act_bits = "".join(str(int(b)) for b in act_np)
            trace_rows.append(
                {
                    "step": steps,
                    "tic": int(priv["tic"]),
                    "x": round(float(priv["x"]), 2),
                    "y": round(float(priv["y"]), 2),
                    "angle_deg": round(float(priv["angle"]), 1),
                    "keys": int(np.sum(priv["keys"])),
                    "doors_started": len(started_doors),
                    "doors_opened": len(opened_doors),
                    "door_bounces": tracker.door_bounces,
                    "action_bits": act_bits,
                    "use_btn": use_now,
                    "use_edge": is_edge,
                    "use_prob": round(float(probs[7].item()), 4),
                    "h_norm": round(h_norm, 3),
                    "step_shaped_r": round(step_r, 4),
                    "cum_shaped_r": round(tracker.totals.total, 4),
                    "cum_r_cell": round(tracker.totals.r_cell, 4),
                    "cum_r_door": round(tracker.totals.r_door_start + tracker.totals.r_door_open, 4),
                    "cum_r_bounce": round(tracker.totals.r_door_bounce, 4),
                    "cum_r_exit": round(tracker.totals.r_exit, 4),
                    "term": int(term),
                    "trunc": int(trunc),
                }
            )

            should_capture = (
                steps == 1
                or (steps % sample_stride == 0)
                or (term or trunc)
                or d_r.r_key > 0
                or door_event
            )
            if should_capture:
                rgb_vis = rgb_before if (term or trunc) else obs["rgb"]
                if exit_reached:
                    status_lbl = "EXIT REACHED"
                    col = TEAL
                elif term or trunc:
                    status_lbl = "TIMEOUT" if trunc else "TERMINATED"
                    col = CRIMSON
                else:
                    status_lbl = f"ACTIVE [{mode_s}]"
                    col = BLUE
                panel = _render_frame_panel(
                    rgb_vis,
                    sector_polys=polys,
                    grid_ascii=grid_ascii,
                    trail_xy=trail_xy,
                    angle_deg=float(priv["angle"]),
                    door_lock=lock,
                    door_openings=openings,
                    title=f"{checkpoint_label} | {spec.name} [{mode_s} s={seed}] | {status_lbl}",
                    status_color=col,
                    info_lines=[
                        f"step={steps:3d} tic={int(priv['tic']):4d}/{spec.episode_ticks} pos=({priv['x']:.0f},{priv['y']:.0f}) keys={int(np.sum(priv['keys']))} doors={len(opened_doors)}/{len(started_doors)} bounces={tracker.door_bounces} use={use_presses}(e={use_edges})",
                        f"shaped_ret={tracker.totals.total:6.2f} [cell={tracker.totals.r_cell:.2f} door+key={tracker.totals.r_key+tracker.totals.r_door_start+tracker.totals.r_door_open:.2f} pen={tracker.totals.r_step:.2f} exit={tracker.totals.r_exit:.2f}] h_norm={h_norm:.2f}",
                    ],
                )
                frames.append(panel)
                frame_meta.append({"step": steps, "event": (steps in event_steps)})

            if term or trunc:
                outcome = "exit" if exit_reached else ("dead" if priv["dead"] else "timeout")
                break
    finally:
        env.close()

    # Save trajectory CSV
    trace_csv = case_dir / "trajectory.csv"
    if trace_rows:
        with trace_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(trace_rows[0].keys()))
            w.writeheader()
            w.writerows(trace_rows)

    # Save true APNG gameplay animation
    apng_path = write_apng_from_surfaces(frames, case_dir / "gameplay.png", fps=6.0)

    # Select up to 6 key panels cleanly for readable contact storyboard
    if len(frames) <= 6:
        sb_panels = frames
    else:
        idxs = {0, len(frames) - 1}
        for i, m in enumerate(frame_meta):
            if m["event"]:
                idxs.add(i)
        for q in np.linspace(0, len(frames) - 1, 6, dtype=int):
            if len(idxs) < 6:
                idxs.add(int(q))
        chosen = sorted(idxs)
        if len(chosen) > 6:
            # Always keep first, last, and evenly spread event frames
            mid = np.linspace(1, len(chosen) - 2, 4, dtype=int)
            chosen = [chosen[0], *[chosen[m] for m in mid], chosen[-1]]
        sb_panels = [frames[i] for i in chosen]

    storyboard_path = _build_storyboard(
        sb_panels,
        case_dir / "storyboard.png",
        header=f"{case_id}: {checkpoint_label} on {spec.name} ({'sampled' if stochastic else 'deterministic'}) -> {outcome.upper()} in {steps} steps (ret={tracker.totals.total:.2f})",
    )

    return {
        "case_id": case_id,
        "checkpoint": checkpoint_label,
        "scenario": spec.name,
        "split": spec.split,
        "inference": "sampled" if stochastic else "deterministic",
        "seed": seed,
        "outcome": outcome,
        "steps": steps,
        "configured_max_steps": spec.episode_ticks // S.FRAME_SKIP,
        "shaped_return": round(tracker.totals.total, 4),
        "r_cell": round(tracker.totals.r_cell, 4),
        "r_door_key": round(tracker.totals.r_key + tracker.totals.r_door_start + tracker.totals.r_door_open, 4),
        "r_exit": round(tracker.totals.r_exit, 4),
        "doors_opened": len(opened_doors),
        "door_bounces": tracker.door_bounces,
        "keys_collected": int(np.sum(priv["keys"])),
        "use_presses": use_presses,
        "use_rising_edges": use_edges,
        "unique_cells": len(tracker._visited),
        "frames_captured": len(frames),
        "apng_path": apng_path.as_posix(),
        "storyboard_path": storyboard_path.as_posix(),
        "trace_csv": trace_csv.as_posix(),
    }


def _evaluate_full_lifecycle(
    model: DoomPolicyNetwork,
    cfg: TrainingConfig,
    suite: dict[str, DoomResearchEnvSpec],
    *,
    checkpoint_label: str,
    device: str,
    seeds: tuple[int, ...] = (0, 1, 2),
    policy_seed: int = 42,
) -> list[dict[str, Any]]:
    """Run frozen checkpoints across all 12 ViZDoom maps recording complete step lifecycles & rewards."""
    dev = torch.device(device)
    records: list[dict[str, Any]] = []

    for spec in suite.values():
        max_steps_cfg = spec.episode_ticks // S.FRAME_SKIP
        for stochastic in (False, True):
            gen = torch.Generator(device=dev)
            gen.manual_seed(policy_seed)
            env = make_env(spec.wad_path, "MAP01", episode_ticks=spec.episode_ticks, render_buffers=False)
            try:
                for seed in seeds:
                    obs, _ = env.reset(seed=seed)
                    priv0 = env.privileged_state()
                    tracker = DecomposedProgressTracker()
                    tracker.reset(priv0)

                    lock = priv0.get("door_lock")
                    door_ids = np.flatnonzero(lock >= 0) if lock is not None else np.array([], dtype=np.int64)
                    prev_openings = (
                        np.where(lock >= 0, priv0["sector_ceiling"] - priv0["sector_floor"], 0.0)
                        if lock is not None
                        else None
                    )
                    started_doors: set[int] = set()
                    opened_doors: set[int] = set()

                    hidden: torch.Tensor | None = None
                    steps = 0
                    env_ret = 0.0
                    prev_use = 0
                    use_presses = 0
                    use_edges = 0
                    use_logits: list[float] = []
                    prev_xy = (float(priv0["x"]), float(priv0["y"]))
                    path_dist = 0.0
                    stall_steps = 0
                    snap_128: dict[str, float | int] | None = None
                    all_finite = True

                    while True:
                        x = preprocess_observation(obs, cfg.agent, dev)
                        with torch.no_grad():
                            logits, val, hidden = model(x, hidden)
                        if not (torch.isfinite(logits).all() and torch.isfinite(val).all()):
                            all_finite = False

                        use_logits.append(float(logits[7].item()))
                        if stochastic:
                            act_np = torch.bernoulli(torch.sigmoid(logits), generator=gen).cpu().numpy().astype(np.int8)
                        else:
                            act_np = (logits > 0.0).cpu().numpy().astype(np.int8)
                        act_np = _mask_combat_actions(act_np)

                        use_now = int(act_np[7])
                        use_presses += use_now
                        if use_now == 1 and prev_use == 0:
                            use_edges += 1
                        prev_use = use_now

                        obs, raw_r, term, trunc, info = env.step(act_np)
                        priv = env.privileged_state()
                        exit_reached = bool(info.get("exit_reached", False))
                        tracker.step(priv, exit_reached=exit_reached)
                        env_ret += float(raw_r)
                        steps += 1

                        nx, ny = float(priv["x"]), float(priv["y"])
                        step_d = float(math.hypot(nx - prev_xy[0], ny - prev_xy[1]))
                        path_dist += step_d
                        if step_d < 2.0:
                            stall_steps += 1
                        prev_xy = (nx, ny)

                        if openings_check := (lock is not None and prev_openings is not None):
                            _ = openings_check
                            openings = np.where(lock >= 0, priv["sector_ceiling"] - priv["sector_floor"], 0.0)
                            for sid in door_ids:
                                si = int(sid)
                                if openings[si] > prev_openings[si] + 0.5:
                                    started_doors.add(si)
                                if openings[si] >= 56.0:
                                    opened_doors.add(si)
                            prev_openings = openings.copy()

                        if steps == 128 and not (term or trunc):
                            snap_128 = {
                                "ret_128": round(tracker.totals.total, 4),
                                "cells_128": len(tracker._visited),
                                "doors_128": len(opened_doors),
                                "keys_128": int(np.sum(priv["keys"])),
                            }

                        if term or trunc:
                            timeout_reached = bool(priv["timeout"])
                            dead = bool(priv["dead"])
                            outcome = "exit" if exit_reached else ("dead" if dead else ("timeout" if timeout_reached else "terminated"))
                            lifecycle_ok = (
                                (exit_reached and term and not trunc)
                                or (timeout_reached and trunc and not term and steps == max_steps_cfg)
                            )
                            active_at_128 = snap_128 is not None
                            late_exit = bool(exit_reached and active_at_128)
                            tot = tracker.totals
                            non_exit_ret = tot.total - tot.r_exit
                            records.append(
                                {
                                    "checkpoint": checkpoint_label,
                                    "split": spec.split,
                                    "scenario": spec.name,
                                    "category": spec.category,
                                    "inference": "sampled" if stochastic else "deterministic",
                                    "seed": seed,
                                    "configured_ticks": spec.episode_ticks,
                                    "configured_max_steps": max_steps_cfg,
                                    "actual_steps": steps,
                                    "final_tic": int(priv["tic"]),
                                    "outcome": outcome,
                                    "terminated": int(term),
                                    "truncated": int(trunc),
                                    "exit_reached": int(exit_reached),
                                    "timeout_reached": int(timeout_reached),
                                    "dead": int(dead),
                                    "lifecycle_valid": int(lifecycle_ok),
                                    "active_at_128": int(active_at_128),
                                    "late_exit_after_128": int(late_exit),
                                    "ret_at_128": snap_128["ret_128"] if snap_128 else round(tot.total, 4),
                                    "cells_at_128": snap_128["cells_128"] if snap_128 else len(tracker._visited),
                                    "env_return": round(env_ret, 4),
                                    "shaped_return": round(tot.total, 4),
                                    "non_exit_shaped_return": round(non_exit_ret, 4),
                                    "r_step_penalty": round(tot.r_step, 4),
                                    "r_cell_explore": round(tot.r_cell, 4),
                                    "r_key_bonus": round(tot.r_key, 4),
                                    "r_door_start": round(tot.r_door_start, 4),
                                    "r_door_open": round(tot.r_door_open, 4),
                                    "r_door_bounce": round(tot.r_door_bounce, 4),
                                    "r_exit_bonus": round(tot.r_exit, 4),
                                    "doors_started": len(started_doors),
                                    "doors_opened": len(opened_doors),
                                    "door_bounces": tracker.door_bounces,
                                    "keys_collected": int(np.sum(priv["keys"])),
                                    "use_presses": use_presses,
                                    "use_rising_edges": use_edges,
                                    "use_mean_logit": round(float(np.mean(use_logits)), 3),
                                    "use_held_all_steps": int(use_presses == steps),
                                    "never_pressed_use": int(use_presses == 0),
                                    "unique_cells": len(tracker._visited),
                                    "path_length_units": round(path_dist, 1),
                                    "stall_ratio": round(stall_steps / max(steps, 1), 3),
                                    "final_x": round(nx, 1),
                                    "final_y": round(ny, 1),
                                    "all_finite": int(all_finite),
                                }
                            )
                            break
            finally:
                env.close()

    return records


def _plot_investigation_overview(records: list[dict[str, Any]], out_png: Path) -> Path:
    """Render a 4-panel empirical summary of lifecycle, completions, and reward integrity."""
    _init_pygame()
    w, h = 1320, 860
    surf = pygame.Surface((w, h))
    surf.fill(BG)
    _draw_text(
        surf,
        "MNEMOS Direct ViZDoom Behavioural Investigation (Frozen Checkpoints, Monster-Free, n=216 Episodes)",
        (24, 20),
        size=18,
        bold=True,
        align="midleft",
    )

    p1 = pygame.Rect(65, 65, 570, 320)
    p2 = pygame.Rect(710, 65, 570, 320)
    p3 = pygame.Rect(65, 455, 570, 330)
    p4 = pygame.Rect(710, 455, 570, 330)
    for rect in (p1, p2, p3, p4):
        pygame.draw.rect(surf, PANEL_BG, rect)
        pygame.draw.rect(surf, AXIS, rect, 1)

    ckpt_order = ["phase4_baseline", "extended_32896", "post_stab_latest"]
    ckpt_colors = {"phase4_baseline": SLATE, "extended_32896": TEAL, "post_stab_latest": CRIMSON}
    splits = ["familiar", "dev", "unfamiliar"]

    # Panel 1: Sampled Exit Rate by Checkpoint & Split
    _draw_text(surf, "1. Sampled Puzzle Completion Rate by Split (Frozen)", (p1.left + 8, p1.top + 14), size=13, bold=True, align="midleft")
    for g_idx, sp in enumerate(splits):
        gx = p1.left + 75 + g_idx * 175
        _draw_text(surf, sp, (gx + 36, p1.bottom + 14), size=12, bold=True, align="center")
        for c_idx, ck in enumerate(ckpt_order):
            sub = [r for r in records if r["checkpoint"] == ck and r["split"] == sp and r["inference"] == "sampled"]
            rate = sum(r["exit_reached"] for r in sub) / max(len(sub), 1)
            bx = gx + c_idx * 32
            bh = int(round(rate * (p1.height - 60)))
            pygame.draw.rect(surf, ckpt_colors[ck], pygame.Rect(bx, p1.bottom - bh - 12, 24, bh))
            _draw_text(surf, f"{rate:.0%}", (bx + 12, p1.bottom - bh - 22), size=10, bold=True, align="center")

    # Panel 2: Episode Lifecycle Fate & >128-Step Late Exits (All Sampled Episodes)
    _draw_text(surf, "2. Episode Lifecycle Fate vs 128-Step Rollout Horizon (Sampled)", (p2.left + 8, p2.top + 14), size=13, bold=True, align="midleft")
    for c_idx, ck in enumerate(ckpt_order):
        sub = [r for r in records if r["checkpoint"] == ck and r["inference"] == "sampled"]
        n = max(len(sub), 1)
        early = sum(1 for r in sub if r["exit_reached"] == 1 and r["active_at_128"] == 0)
        late = sum(1 for r in sub if r["late_exit_after_128"] == 1)
        timeout = sum(1 for r in sub if r["outcome"] == "timeout")
        bx = p2.left + 90 + c_idx * 165
        y_cur = p2.bottom - 16
        for cnt, col, tag in (
            (early, TEAL, "Exit<=128"),
            (late, BLUE, "Exit>128"),
            (timeout, CRIMSON, "Timeout"),
        ):
            bh = int(round((cnt / n) * (p2.height - 70)))
            pygame.draw.rect(surf, col, pygame.Rect(bx, y_cur - bh, 56, bh))
            if bh >= 16:
                _draw_text(surf, f"{cnt}", (bx + 28, y_cur - bh // 2), size=11, bold=True, color=(255, 255, 255), align="center")
            y_cur -= bh
        _draw_text(surf, ck, (bx + 28, p2.bottom + 14), size=10, bold=True, align="center")

    # Panel 3: Shaped Return Distribution (Exit vs Timeout, All 216 Episodes)
    _draw_text(surf, "3. Shaped Return vs Actual Outcome (Red=Timeout, Teal=Exit)", (p3.left + 8, p3.top + 14), size=13, bold=True, align="midleft")
    all_rets = [r["shaped_return"] for r in records]
    r_min, r_max = min(all_rets) - 0.5, max(all_rets) + 0.5
    rng = max(r_max - r_min, 1.0)
    for idx, ck in enumerate(ckpt_order):
        cx_base = p3.left + 100 + idx * 175
        _draw_text(surf, ck, (cx_base, p3.bottom + 14), size=10, bold=True, align="center")
        for r in [x for x in records if x["checkpoint"] == ck]:
            x_off = cx_base + (24 if r["exit_reached"] else -24) + ((r["seed"] - 1) * 5)
            py = int(round(p3.bottom - 18 - ((r["shaped_return"] - r_min) / rng) * (p3.height - 55)))
            col = TEAL if r["exit_reached"] else CRIMSON
            pygame.draw.circle(surf, col, (int(x_off), py), 4)

    # Panel 4: Mean Shaped Reward Decomposition (Exits vs Timeouts)
    _draw_text(surf, "4. Mean Reward Decomposition: Exits vs Timeout Failures", (p4.left + 8, p4.top + 14), size=13, bold=True, align="midleft")
    exits_all = [r for r in records if r["exit_reached"] == 1]
    fails_all = [r for r in records if r["outcome"] == "timeout"]
    comps = [
        ("r_cell_explore", "Cells(+0.15)", AMBER),
        ("r_key_bonus", "Keys(+1.5)", PURPLE),
        ("r_door_open", "DoorsOpen", BLUE),
        ("r_door_start", "DoorStart", TEAL),
        ("r_exit_bonus", "Exit(+3.0)", (22, 163, 74)),
        ("r_step_penalty", "Step+Bounce", CRIMSON),
    ]
    for g_idx, (grp_name, grp) in enumerate([("All Exits", exits_all), ("All Timeouts", fails_all)]):
        gx = p4.left + 60 + g_idx * 265
        _draw_text(surf, f"{grp_name} (n={len(grp)})", (gx + 105, p4.bottom + 14), size=11, bold=True, align="center")
        for c_idx, (key, lbl, col) in enumerate(comps):
            if key == "r_step_penalty":
                val = sum(r["r_step_penalty"] + r["r_door_bounce"] for r in grp) / max(len(grp), 1)
            else:
                val = sum(r[key] for r in grp) / max(len(grp), 1)
            bx = gx + c_idx * 36
            zero_y = p4.bottom - 70
            px_h = int(round(abs(val) / 8.0 * (p4.height - 130)))
            rect = pygame.Rect(bx, zero_y - px_h, 24, px_h) if val >= 0 else pygame.Rect(bx, zero_y, 24, px_h)
            pygame.draw.rect(surf, col, rect)
            _draw_text(surf, f"{val:.1f}", (bx + 12, (rect.top - 10) if val >= 0 else (rect.bottom + 10)), size=9, align="center")
            _draw_text(surf, lbl[:6], (bx + 12, zero_y + (12 if val >= 0 else -12)), size=8, align="center")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surf, str(out_png))
    return out_png


def run_behavioural_investigation(
    *,
    output_dir: str | Path = "training/experiments/behavioural_investigation",
    device: str = "cuda",
    seeds: tuple[int, ...] = (0, 1, 2),
    policy_seed: int = 42,
    capture_footage: bool = True,
) -> dict[str, Any]:
    """Run complete frozen ViZDoom investigation across checkpoints, lifecycles, rewards, and footage."""
    t_start = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify all existing checkpoints first without modifying anything
    all_pts = sorted(Path("training/experiments").glob("**/*.pt"))
    for p in all_pts:
        verify_checkpoint(p)

    cfg = TrainingConfig()
    suite = build_research_suite()

    all_records: list[dict[str, Any]] = []
    loaded_models: dict[str, DoomPolicyNetwork] = {}
    for label, rel_path in DEFAULT_CHECKPOINTS:
        print(f"[Investigate] Loading frozen checkpoint '{label}' ({rel_path})...", flush=True)
        model = _load_frozen_model(rel_path, cfg, device)
        loaded_models[label] = model
        recs = _evaluate_full_lifecycle(
            model,
            cfg,
            suite,
            checkpoint_label=label,
            device=device,
            seeds=seeds,
            policy_seed=policy_seed,
        )
        all_records.extend(recs)

    # Save raw episode-level CSV
    ep_csv = out_dir / "episode_records.csv"
    with ep_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)

    # Capture real ViZDoom footage traces (APNG + storyboards + per-step CSV)
    footage_summaries: list[dict[str, Any]] = []
    if capture_footage:
        for case in DEFAULT_FOOTAGE_CASES:
            lbl = str(case["checkpoint_label"])
            sp_name = str(case["scenario"])
            print(f"[Footage] Capturing {case['case_id']} ({lbl} on {sp_name})...", flush=True)
            fs = capture_footage_case(
                loaded_models[lbl],
                cfg,
                suite[sp_name],
                checkpoint_label=lbl,
                case_id=str(case["case_id"]),
                stochastic=bool(case["stochastic"]),
                seed=int(case["seed"]),
                policy_seed=policy_seed,
                out_dir=out_dir,
                device=device,
            )
            fs["note"] = case["note"]
            footage_summaries.append(fs)

    # Aggregate lifecycle + reward integrity statistics
    lifecycle_check = {
        "total_episodes": len(all_records),
        "all_valid_termination": all(r["lifecycle_valid"] == 1 for r in all_records),
        "all_finite": all(r["all_finite"] == 1 for r in all_records),
        "premature_cutoffs_in_eval": sum(1 for r in all_records if r["lifecycle_valid"] == 0),
        "active_at_128_count": sum(r["active_at_128"] for r in all_records),
        "late_exits_after_128": sum(r["late_exit_after_128"] for r in all_records),
        "total_exits": sum(r["exit_reached"] for r in all_records),
        "total_timeouts": sum(1 for r in all_records if r["outcome"] == "timeout"),
        "total_deaths": sum(r["dead"] for r in all_records),
    }

    per_checkpoint: dict[str, Any] = {}
    for label, _ in DEFAULT_CHECKPOINTS:
        sub = [r for r in all_records if r["checkpoint"] == label]
        by_split: dict[str, Any] = {}
        for sp in ("familiar", "dev", "unfamiliar"):
            for mode in ("deterministic", "sampled"):
                g = [r for r in sub if r["split"] == sp and r["inference"] == mode]
                exits = sum(r["exit_reached"] for r in g)
                by_split[f"{sp}_{mode}"] = {
                    "episodes": len(g),
                    "exits": exits,
                    "exit_rate": round(exits / max(len(g), 1), 4),
                    "late_exits_after_128": sum(r["late_exit_after_128"] for r in g),
                    "active_at_128": sum(r["active_at_128"] for r in g),
                    "mean_shaped_return": round(sum(r["shaped_return"] for r in g) / max(len(g), 1), 4),
                    "mean_non_exit_shaped_return": round(sum(r["non_exit_shaped_return"] for r in g) / max(len(g), 1), 4),
                    "mean_cell_reward": round(sum(r["r_cell_explore"] for r in g) / max(len(g), 1), 4),
                    "mean_doors_opened": round(sum(r["doors_opened"] for r in g) / max(len(g), 1), 3),
                    "mean_door_bounces": round(sum(r["door_bounces"] for r in g) / max(len(g), 1), 3),
                    "mean_use_edges": round(sum(r["use_rising_edges"] for r in g) / max(len(g), 1), 2),
                    "det_use_held_all_pct": round(sum(r["use_held_all_steps"] for r in g) / max(len(g), 1), 3),
                    "det_never_use_pct": round(sum(r["never_pressed_use"] for r in g) / max(len(g), 1), 3),
                    "mean_stall_ratio": round(sum(r["stall_ratio"] for r in g) / max(len(g), 1), 3),
                }
        sub_exits = [r for r in sub if r["exit_reached"] == 1]
        sub_fails = [r for r in sub if r["outcome"] == "timeout"]
        min_exit_ret = min((r["shaped_return"] for r in sub_exits), default=0.0)
        mean_exit_ret = sum(r["shaped_return"] for r in sub_exits) / max(len(sub_exits), 1)
        fails_above_min_exit = sum(1 for r in sub_fails if r["shaped_return"] > min_exit_ret) if sub_exits else 0
        fails_above_mean_exit = sum(1 for r in sub_fails if r["shaped_return"] > mean_exit_ret) if sub_exits else 0
        y_arr = np.array([r["exit_reached"] for r in sub], dtype=np.float64)
        ret_arr = np.array([r["shaped_return"] for r in sub], dtype=np.float64)
        cell_arr = np.array([r["r_cell_explore"] for r in sub], dtype=np.float64)
        corr_ret_exit = float(np.corrcoef(ret_arr, y_arr)[0, 1]) if np.std(y_arr) > 0 and np.std(ret_arr) > 0 else 0.0
        corr_cell_exit = float(np.corrcoef(cell_arr, y_arr)[0, 1]) if np.std(y_arr) > 0 and np.std(cell_arr) > 0 else 0.0

        per_checkpoint[label] = {
            "splits": by_split,
            "reward_integrity": {
                "exit_count": len(sub_exits),
                "timeout_count": len(sub_fails),
                "min_exit_shaped_return": round(min_exit_ret, 4),
                "mean_exit_shaped_return": round(mean_exit_ret, 4),
                "max_timeout_shaped_return": round(max((r["shaped_return"] for r in sub_fails), default=0.0), 4),
                "mean_timeout_shaped_return": round(sum(r["shaped_return"] for r in sub_fails) / max(len(sub_fails), 1), 4),
                "timeouts_exceeding_min_exit_return": fails_above_min_exit,
                "timeouts_exceeding_mean_exit_return": fails_above_mean_exit,
                "corr_shaped_return_vs_exit": round(corr_ret_exit, 4),
                "corr_cell_reward_vs_exit": round(corr_cell_exit, 4),
            },
        }

    # Global top reward-hacking examples (failed timeouts ranked by shaped_return descending)
    top_false_positives = sorted(
        [r for r in all_records if r["outcome"] == "timeout"],
        key=lambda r: r["shaped_return"],
        reverse=True,
    )[:12]
    lowest_true_positives = sorted(
        [r for r in all_records if r["exit_reached"] == 1],
        key=lambda r: r["shaped_return"],
    )[:8]

    overview_png = _plot_investigation_overview(all_records, out_dir / "investigation_overview.png")

    summary = {
        "metadata": get_experiment_metadata(policy_seed),
        "device": device,
        "seeds": list(seeds),
        "verified_checkpoint_count": len(all_pts),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "lifecycle_audit": lifecycle_check,
        "checkpoints": per_checkpoint,
        "reward_integrity_examples": {
            "highest_shaped_return_timeouts": top_false_positives,
            "lowest_shaped_return_exits": lowest_true_positives,
        },
        "footage_cases": footage_summaries,
        "overview_plot": overview_png.as_posix(),
        "episode_csv": ep_csv.as_posix(),
    }
    _atomic_write_json(out_dir / "investigation_summary.json", summary)
    print(f"[Investigate] Complete in {summary['elapsed_s']}s. Saved to {out_dir}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MNEMOS Direct ViZDoom Behavioural Investigation")
    parser.add_argument("--output-dir", default="training/experiments/behavioural_investigation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--no-footage", action="store_true")
    args = parser.parse_args(argv)

    run_behavioural_investigation(
        output_dir=args.output_dir,
        device=args.device,
        seeds=tuple(int(s) for s in args.seeds),
        policy_seed=args.policy_seed,
        capture_footage=not args.no_footage,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
