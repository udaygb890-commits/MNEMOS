"""Headless scientific visualization utilities using pygame-ce (no GUI required)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

# Colors (high-contrast publication style)
BG = (255, 255, 255)
PANEL_BG = (250, 251, 253)
GRID = (226, 232, 240)
AXIS = (51, 65, 85)
TEXT = (15, 23, 42)
MUTED = (100, 116, 139)

BLUE = (29, 78, 216)
BLUE_LIGHT = (147, 197, 253)
AMBER = (217, 119, 6)
AMBER_LIGHT = (252, 211, 77)
TEAL = (13, 148, 136)
CRIMSON = (185, 28, 28)
PURPLE = (126, 34, 206)
SLATE = (100, 116, 139)


def _init_pygame() -> None:
    if not pygame.get_init():
        pygame.init()
    if not pygame.font.get_init():
        pygame.font.init()


def _font(size: int, *, bold: bool = False) -> pygame.font.Font:
    _init_pygame()
    font = pygame.font.SysFont("dejavusans", size, bold=bold)
    if font is None:
        font = pygame.font.Font(None, size)
    return font


def _draw_text(
    surf: pygame.Surface,
    text: str,
    pos: tuple[int, int],
    *,
    size: int = 14,
    bold: bool = False,
    color: tuple[int, int, int] = TEXT,
    align: str = "topleft",
    badge_bg: tuple[int, int, int] | None = None,
    badge_border: tuple[int, int, int] | None = None,
) -> None:
    f = _font(size, bold=bold)
    rendered = f.render(text, True, color)
    rect = rendered.get_rect()
    setattr(rect, align, pos)
    if badge_bg is not None:
        pad_rect = rect.inflate(8, 4)
        pygame.draw.rect(surf, badge_bg, pad_rect, border_radius=3)
        if badge_border is not None:
            pygame.draw.rect(surf, badge_border, pad_rect, 1, border_radius=3)
    surf.blit(rendered, rect)


def _draw_dashed_line(
    surf: pygame.Surface,
    color: tuple[int, int, int],
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    width: int = 2,
    dash: int = 7,
    gap: int = 5,
) -> None:
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1
    dist = float(np.hypot(dx, dy))
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    cur = 0.0
    while cur < dist:
        nxt = min(dist, cur + dash)
        pygame.draw.line(
            surf,
            color,
            (int(round(x1 + ux * cur)), int(round(y1 + uy * cur))),
            (int(round(x1 + ux * nxt)), int(round(y1 + uy * nxt))),
            width,
        )
        cur += dash + gap


def _diverging_rgb(norm_vals: np.ndarray) -> np.ndarray:
    """Map ``[-1, 1]`` matrix ``(H, W)`` to uint8 RGB ``(H, W, 3)`` (blue-white-red)."""
    v = np.clip(norm_vals, -1.0, 1.0)
    rgb = np.empty((v.shape[0], v.shape[1], 3), dtype=np.float32)
    pos = v >= 0.0
    rgb[pos, 0] = 248.0 - 63.0 * v[pos]
    rgb[pos, 1] = 250.0 - 222.0 * v[pos]
    rgb[pos, 2] = 252.0 - 224.0 * v[pos]
    n = -v[~pos]
    rgb[~pos, 0] = 248.0 - 218.0 * n
    rgb[~pos, 1] = 250.0 - 186.0 * n
    rgb[~pos, 2] = 252.0 - 77.0 * n
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _sequential_rgb(norm_vals: np.ndarray) -> np.ndarray:
    """Map ``[0, 1]`` matrix ``(H, W)`` to uint8 RGB ``(H, W, 3)`` (cream-amber-crimson)."""
    v = np.clip(norm_vals, 0.0, 1.0)
    rgb = np.empty((v.shape[0], v.shape[1], 3), dtype=np.float32)
    low = v <= 0.5
    t1 = v[low] * 2.0
    rgb[low, 0] = 248.0 - 31.0 * t1
    rgb[low, 1] = 250.0 - 131.0 * t1
    rgb[low, 2] = 252.0 - 246.0 * t1
    t2 = (v[~low] - 0.5) * 2.0
    rgb[~low, 0] = 217.0 - 90.0 * t2
    rgb[~low, 1] = 119.0 - 90.0 * t2
    rgb[~low, 2] = 6.0 + 23.0 * t2
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _blit_heatmap(
    surf: pygame.Surface,
    matrix: np.ndarray,
    rect: pygame.Rect,
    *,
    mode: str = "diverging",
    vmax: float | None = None,
) -> float:
    """Render a 2D array ``(rows, cols)`` inside ``rect`` cleanly scaled."""
    m = np.asarray(matrix, dtype=np.float32)
    if vmax is None:
        vmax = float(max(np.max(np.abs(m)), 1e-6))
    rgb = _diverging_rgb(m / vmax) if mode == "diverging" else _sequential_rgb(m / vmax)
    hw_surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    scaled = pygame.transform.scale(hw_surface, (rect.width, rect.height))
    surf.blit(scaled, rect.topleft)
    pygame.draw.rect(surf, AXIS, rect, 1)
    return vmax


def plot_ablation_bars(
    summary: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot 5-seed GRU vs Memoryless ablation bars with mean +/- std and raw dots."""
    _init_pygame()
    w, h = 1180, 560
    surf = pygame.Surface((w, h))
    surf.fill(BG)

    _draw_text(
        surf,
        "Task 1: 5-Seed Architecture Ablation on Memory-Branch Puzzle (GRU vs Memoryless MLP)",
        (w // 2, 22),
        size=19,
        bold=True,
        align="center",
    )
    _draw_text(
        surf,
        "20,480 steps/run on CUDA | Seeds 101-105 | Error bars = sample SD (n=5) | Dots = individual runs",
        (w // 2, 46),
        size=13,
        color=MUTED,
        align="center",
    )

    pcounts = summary.get("parameter_counts", {})
    gru_p = int(pcounts.get("gru", 250250))
    mem_p = int(pcounts.get("memoryless", 249994))
    pygame.draw.rect(surf, BLUE, pygame.Rect(w // 2 - 265, 68, 16, 16))
    _draw_text(surf, f"GRU ({gru_p:,} params)", (w // 2 - 243, 76), size=13, bold=True, align="midleft")
    pygame.draw.rect(surf, AMBER, pygame.Rect(w // 2 + 10, 68, 16, 16))
    _draw_text(surf, f"Memoryless MLP ({mem_p:,} params)", (w // 2 + 32, 76), size=13, bold=True, align="midleft")

    panels = [
        (
            pygame.Rect(85, 130, 475, 355),
            "Exit Completion Rate (%)",
            "exit_rate",
            100.0,
            (0.0, 122.0),
            [0, 25, 50, 75, 100],
            "%",
        ),
        (
            pygame.Rect(645, 130, 475, 355),
            "Mean Episode Return",
            "mean_return",
            1.0,
            (-1.0, 12.2),
            [0, 2, 4, 6, 8, 10],
            "",
        ),
    ]

    presets = [("memory_branch_puzzle", "Seen Puzzle"), ("heldout_long_memory_branch", "Held-Out Long Memory")]
    offsets = (-44, 44)
    bar_w = 66

    for box, ylabel, metric, scale, (ymin, ymax), yticks, suffix in panels:
        pygame.draw.rect(surf, PANEL_BG, box)
        pygame.draw.rect(surf, AXIS, box, 1)
        _draw_text(surf, ylabel, (box.centerx, box.top - 16), size=15, bold=True, align="center")

        def y_px(val: float) -> int:
            frac = (val - ymin) / (ymax - ymin)
            return int(round(box.bottom - frac * box.height))

        for tick in yticks:
            yp = y_px(float(tick))
            pygame.draw.line(surf, GRID, (box.left + 1, yp), (box.right - 1, yp), 1)
            _draw_text(surf, f"{tick}{suffix}", (box.left - 8, yp), size=12, color=MUTED, align="midright")

        if ymin < 0.0 < ymax:
            y0 = y_px(0.0)
            pygame.draw.line(surf, SLATE, (box.left + 1, y0), (box.right - 1, y0), 1)

        group_centers = [box.left + int(box.width * 0.28), box.left + int(box.width * 0.72)]
        for g_idx, (preset_key, preset_label) in enumerate(presets):
            gx = group_centers[g_idx]
            _draw_text(surf, preset_label, (gx, box.bottom + 24), size=13, bold=True, align="center")

            for m_idx, (m_key, color, light) in enumerate(
                (("gru", BLUE, BLUE_LIGHT), ("memoryless", AMBER, AMBER_LIGHT))
            ):
                stats = summary["aggregates"][m_key][preset_key][metric]
                vals = [v * scale for v in stats["values"]]
                mean_v = float(stats["mean"]) * scale
                std_v = float(stats["std"]) * scale

                bx = gx + offsets[m_idx]
                y_mean = y_px(mean_v)
                y_base = y_px(0.0) if ymin <= 0.0 else box.bottom
                top_y = min(y_mean, y_base)
                rect_h = max(abs(y_base - y_mean), 2)
                pygame.draw.rect(surf, light, pygame.Rect(bx - bar_w // 2, top_y, bar_w, rect_h))
                pygame.draw.rect(surf, color, pygame.Rect(bx - bar_w // 2, top_y, bar_w, rect_h), 2)

                y_hi = max(box.top + 6, y_px(mean_v + std_v))
                y_lo = min(box.bottom - 4, y_px(mean_v - std_v))
                pygame.draw.line(surf, TEXT, (bx, y_hi), (bx, y_lo), 2)
                pygame.draw.line(surf, TEXT, (bx - 8, y_hi), (bx + 8, y_hi), 2)
                pygame.draw.line(surf, TEXT, (bx - 8, y_lo), (bx + 8, y_lo), 2)

                dot_ys: list[int] = []
                for s_idx, v in enumerate(vals):
                    jx = bx + (s_idx - 2) * 8
                    jy = y_px(v)
                    dot_ys.append(jy)
                    pygame.draw.circle(surf, BG, (jx, jy), 5)
                    pygame.draw.circle(surf, color, (jx, jy), 4)

                # Place numeric mean label clear of both whiskers and max dot
                highest_px = min(y_hi, min(dot_ys) - 4)
                label_y = max(box.top + 12, highest_px - 12)
                label = f"{mean_v:.1f}{suffix}" if suffix else f"{mean_v:.2f}"
                _draw_text(
                    surf,
                    label,
                    (bx, label_y),
                    size=12,
                    bold=True,
                    color=color,
                    align="center",
                    badge_bg=PANEL_BG,
                )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surf, str(out))
    return out


def plot_retention_curves(
    rows: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot delayed-symbol-recall retention across unseen delays and distractor levels."""
    _init_pygame()
    w, h = 1180, 580
    surf = pygame.Surface((w, h))
    surf.fill(BG)

    _draw_text(
        surf,
        "Task 2: Delayed-Symbol-Recall Retention Across Delays and Distractors (Held-Out Sequences)",
        (w // 2, 24),
        size=19,
        bold=True,
        align="center",
    )
    _draw_text(
        surf,
        "4-cue ordered recall (1,296 sequences; 972 train / 324 held-out; chance=0.08% seq, 16.7% slot) | Trained on delays 2-16 | 256 eps/point",
        (w // 2, 48),
        size=12,
        color=MUTED,
        align="center",
    )

    delays = sorted({int(r["delay"]) for r in rows})

    def series(model_kind: str, split: str, p_dist: float) -> list[dict[str, Any]]:
        filt = [
            r
            for r in rows
            if r["model_kind"] == model_kind
            and r["split"] == split
            and abs(float(r["distractor_prob"]) - p_dist) < 1e-6
        ]
        filt.sort(key=lambda r: int(r["delay"]))
        return filt

    left_box = pygame.Rect(85, 115, 500, 355)
    right_box = pygame.Rect(650, 115, 490, 355)

    for box, title, split_mode in (
        (left_box, "Held-Out Sequences: Exact 4-Cue Recall Accuracy (%)", "heldout"),
        (right_box, "Per-Slot Symbol Recall (%) at 50% & 100% Distractors", "slot_comp"),
    ):
        pygame.draw.rect(surf, PANEL_BG, box)
        x_train_end = box.left + int((16 - delays[0]) / max(delays[-1] - delays[0], 1) * box.width)
        pygame.draw.rect(
            surf,
            (239, 246, 255),
            pygame.Rect(box.left + 1, box.top + 1, max(x_train_end - box.left, 1), box.height - 2),
        )
        _draw_text(surf, "Train [2..16]", (box.left + 6, box.top + 12), size=11, color=BLUE, align="midleft")
        _draw_text(surf, "Extrapolation [20..64]", (x_train_end + 8, box.top + 12), size=11, color=MUTED, align="midleft")

        pygame.draw.rect(surf, AXIS, box, 1)
        _draw_text(surf, title, (box.centerx, box.top - 16), size=14, bold=True, align="center")

        for tick in (0, 25, 50, 75, 100):
            yp = int(round(box.bottom - (tick / 100.0) * box.height))
            pygame.draw.line(surf, GRID, (box.left + 1, yp), (box.right - 1, yp), 1)
            _draw_text(surf, f"{tick}%", (box.left - 8, yp), size=12, color=MUTED, align="midright")

        chance_val = (1.0 / 1296.0) if split_mode == "heldout" else (1.0 / 6.0)
        chance_lbl = "Chance 0.08%" if split_mode == "heldout" else "Chance 16.7%"
        chance_y = int(round(box.bottom - chance_val * box.height))
        _draw_dashed_line(surf, SLATE, (box.left + 1, chance_y), (box.right - 1, chance_y), width=1)
        _draw_text(surf, chance_lbl, (box.right - 6, max(box.top + 24, chance_y - 11)), size=11, color=SLATE, align="midright")

        def x_px(d: int) -> int:
            return box.left + int(round((d - delays[0]) / max(delays[-1] - delays[0], 1) * box.width))

        def y_px(acc: float) -> int:
            return int(round(box.bottom - np.clip(acc, 0.0, 1.0) * box.height))

        for d in delays:
            xp = x_px(d)
            pygame.draw.line(surf, GRID, (xp, box.top + 1), (xp, box.bottom - 1), 1)
            if d in (2, 8, 16, 24, 32, 48, 64):
                _draw_text(surf, str(d), (xp, box.bottom + 16), size=12, color=MUTED, align="center")
        _draw_text(surf, "Recall Delay (steps)", (box.centerx, box.bottom + 38), size=13, bold=True, align="center")

        if split_mode == "heldout":
            curves = [
                ("GRU | 0% distractors", "gru", "heldout", 0.0, TEAL, "seq_accuracy"),
                ("GRU | 50% distractors", "gru", "heldout", 0.5, BLUE, "seq_accuracy"),
                ("GRU | 100% distractors", "gru", "heldout", 1.0, PURPLE, "seq_accuracy"),
                ("Memoryless MLP | 0% dist.", "memoryless", "heldout", 0.0, AMBER, "seq_accuracy"),
            ]
        else:
            curves = [
                ("GRU Seen | 50% dist.", "gru", "train", 0.5, TEAL, "symbol_accuracy"),
                ("GRU Held-Out | 50% dist.", "gru", "heldout", 0.5, BLUE, "symbol_accuracy"),
                ("GRU Held-Out | 100% dist.", "gru", "heldout", 1.0, PURPLE, "symbol_accuracy"),
                ("Memoryless Held-Out | 50%", "memoryless", "heldout", 0.5, AMBER, "symbol_accuracy"),
            ]

        leg_y = box.bottom + 64
        for idx, (label, mkind, sp, pd, color, col_key) in enumerate(curves):
            pts = series(mkind, sp, pd)
            coords = [(x_px(int(r["delay"])), y_px(float(r[col_key]))) for r in pts]
            if len(coords) >= 2:
                pygame.draw.lines(surf, color, False, coords, 3)
            for r, (cx, cy) in zip(pts, coords):
                if col_key == "seq_accuracy":
                    err = float(r["seq_se"]) * 1.96
                    y_hi = max(box.top + 2, y_px(float(r[col_key]) + err))
                    y_lo = min(box.bottom - 2, y_px(float(r[col_key]) - err))
                    pygame.draw.line(surf, color, (cx, y_hi), (cx, y_lo), 1)
                pygame.draw.circle(surf, color, (cx, cy), 4)

            lx = box.left + (idx % 2) * 245
            ly = leg_y + (idx // 2) * 20
            pygame.draw.line(surf, color, (lx, ly), (lx + 20, ly), 3)
            _draw_text(surf, label, (lx + 26, ly), size=12, bold=True, color=TEXT, align="midleft")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surf, str(out))
    return out


def plot_symbol_hidden_heatmap(
    trace: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Visualize GRU hidden-unit activations on held-out cues, distractors, and query."""
    _init_pygame()
    w, h = 1220, 740
    surf = pygame.Surface((w, h))
    surf.fill(BG)

    seq_a = tuple(trace["seq_a"])
    seq_b = tuple(trace["seq_b"])
    top_units = np.asarray(trace["top_units"], dtype=np.int64)
    ha = np.asarray(trace["hidden_a"], dtype=np.float32)[:, top_units].T  # (32, T)
    diff = np.asarray(trace["diff_ab"], dtype=np.float32)[:, top_units].T  # (32, T)
    delta_norm = np.asarray(trace["delta_norm_a"], dtype=np.float32)
    diff_norm = np.asarray(trace["diff_norm"], dtype=np.float32)
    tok_labels: list[str] = trace["token_labels_a"]
    seq_len = len(tok_labels)

    _draw_text(
        surf,
        f"Task 3: GRU Hidden-State Activations on Held-Out Delayed Recall (Seq {seq_a} vs {seq_b})",
        (w // 2, 24),
        size=19,
        bold=True,
        align="center",
    )
    _draw_text(
        surf,
        f"Top 32 cue-selective units (of {trace['hidden_a'].shape[1]}) | Pred A={tuple(trace['pred_a'])} B={tuple(trace['pred_b'])} | "
        f"Step delta mean: cue={trace['mean_cue_delta']}, dist={trace['mean_distractor_delta']}, blank={trace['mean_blank_delta']}, Q={trace['query_delta']}",
        (w // 2, 48),
        size=12,
        color=MUTED,
        align="center",
    )

    hm1 = pygame.Rect(95, 90, 1020, 210)
    hm2 = pygame.Rect(95, 345, 1020, 185)
    line_box = pygame.Rect(95, 570, 1020, 115)

    _draw_text(surf, f"A. Signed Hidden Activation h_t for Held-Out Cue Sequence {seq_a} [-1, +1]", (hm1.left, hm1.top - 14), size=13, bold=True, align="midleft")
    _blit_heatmap(surf, ha, hm1, mode="diverging", vmax=1.0)
    _draw_text(surf, "Unit rank", (hm1.left - 42, hm1.centery), size=12, color=MUTED, align="center")

    _draw_text(surf, f"B. Cross-Trial Cue Separation |h_{seq_a}(t) - h_{seq_b}(t)| (Identical Distractors After Cues)", (hm2.left, hm2.top - 14), size=13, bold=True, align="midleft")
    vmax_diff = _blit_heatmap(surf, diff, hm2, mode="sequential", vmax=None)

    cb1 = pygame.Rect(hm1.right + 16, hm1.top + 20, 18, hm1.height - 40)
    grad1 = np.linspace(1.0, -1.0, 64, dtype=np.float32)[:, None]
    _blit_heatmap(surf, grad1, cb1, mode="diverging", vmax=1.0)
    _draw_text(surf, "+1.0", (cb1.right + 6, cb1.top), size=11, color=MUTED, align="midleft")
    _draw_text(surf, " 0.0", (cb1.right + 6, cb1.centery), size=11, color=MUTED, align="midleft")
    _draw_text(surf, "-1.0", (cb1.right + 6, cb1.bottom), size=11, color=MUTED, align="midleft")

    cb2 = pygame.Rect(hm2.right + 16, hm2.top + 20, 18, hm2.height - 40)
    grad2 = np.linspace(vmax_diff, 0.0, 64, dtype=np.float32)[:, None]
    _blit_heatmap(surf, grad2, cb2, mode="sequential", vmax=vmax_diff)
    _draw_text(surf, f"{vmax_diff:.2f}", (cb2.right + 6, cb2.top), size=11, color=MUTED, align="midleft")
    _draw_text(surf, "0.00", (cb2.right + 6, cb2.bottom), size=11, color=MUTED, align="midleft")

    for idx, lbl in enumerate(tok_labels):
        col_x = hm1.left + int(round((idx + 0.5) / seq_len * hm1.width))
        col_color = BLUE if lbl.startswith("C") else (CRIMSON if lbl == "Q" else (AMBER if lbl.startswith("D") else MUTED))
        _draw_text(surf, lbl, (col_x, hm1.bottom + 14), size=11, bold=lbl.startswith(("C", "Q")), color=col_color, align="center")
        _draw_text(surf, f"t{idx}", (col_x, line_box.bottom + 14), size=11, color=MUTED, align="center")

    pygame.draw.rect(surf, PANEL_BG, line_box)
    pygame.draw.rect(surf, AXIS, line_box, 1)
    _draw_text(
        surf,
        "C. Hidden Update Magnitude ||h_t - h_{t-1}||_2 (blue) & Retained Cue Separation ||h_A(t) - h_B(t)||_2 (crimson)",
        (line_box.left, line_box.top - 14),
        size=13,
        bold=True,
        align="midleft",
    )

    y_max = float(max(np.max(delta_norm), np.max(diff_norm), 1.0)) * 1.12
    for frac in (0.0, 0.5, 1.0):
        yv = frac * y_max
        yp = int(round(line_box.bottom - frac * line_box.height))
        pygame.draw.line(surf, GRID, (line_box.left + 1, yp), (line_box.right - 1, yp), 1)
        _draw_text(surf, f"{yv:.1f}", (line_box.left - 8, yp), size=11, color=MUTED, align="midright")

    pts_delta = []
    pts_diff = []
    for idx in range(seq_len):
        xp = line_box.left + int(round((idx + 0.5) / seq_len * line_box.width))
        yd = int(round(line_box.bottom - (delta_norm[idx] / y_max) * line_box.height))
        ys = int(round(line_box.bottom - (diff_norm[idx] / y_max) * line_box.height))
        pts_delta.append((xp, yd))
        pts_diff.append((xp, ys))

    pygame.draw.lines(surf, BLUE, False, pts_delta, 3)
    pygame.draw.lines(surf, CRIMSON, False, pts_diff, 3)
    for pt_d, pt_s in zip(pts_delta, pts_diff):
        pygame.draw.circle(surf, BLUE, pt_d, 4)
        pygame.draw.circle(surf, CRIMSON, pt_s, 4)

    _draw_text(surf, "Timestep t (C=Cue, D=Distractor, _=Blank, Q=Query)", (line_box.centerx, line_box.bottom + 34), size=13, bold=True, align="center")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surf, str(out))
    return out


def plot_toy_puzzle_heatmap(
    north_trace: dict[str, Any],
    south_trace: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Visualize Task-1 GRU hidden activations across North vs South memory-branch puzzles."""
    _init_pygame()
    w, h = 1200, 690
    surf = pygame.Surface((w, h))
    surf.fill(BG)

    hn = np.asarray(north_trace["hidden"], dtype=np.float32)
    hs = np.asarray(south_trace["hidden"], dtype=np.float32)
    common_t = min(len(hn), len(hs))
    sep = np.abs(hn[:common_t] - hs[:common_t]).mean(axis=0)
    top_units = np.argsort(sep)[::-1][:32].copy()

    _draw_text(
        surf,
        "Task 3: DOOM-Contract GRU Hidden Activations on Memory-Branch Puzzle (North vs South Cue)",
        (w // 2, 24),
        size=19,
        bold=True,
        align="center",
    )
    _draw_text(
        surf,
        f"North seed={north_trace['seed']} (steps={len(hn)}, exit={north_trace['exit_reached']}) vs "
        f"South seed={south_trace['seed']} (steps={len(hs)}, exit={south_trace['exit_reached']}) | Top 32 branch-divergent units",
        (w // 2, 48),
        size=13,
        color=MUTED,
        align="center",
    )

    hm_n = pygame.Rect(90, 92, 1020, 195)
    hm_s = pygame.Rect(90, 325, 1020, 195)
    sep_box = pygame.Rect(90, 558, 1020, 95)

    _draw_text(surf, "North-Cue Episode Hidden State h_t (top 32 units)", (hm_n.left, hm_n.top - 14), size=13, bold=True, align="midleft")
    _blit_heatmap(surf, hn[:, top_units].T, hm_n, mode="diverging", vmax=1.0)

    _draw_text(surf, "South-Cue Episode Hidden State h_t (same unit ordering)", (hm_s.left, hm_s.top - 14), size=13, bold=True, align="midleft")
    _blit_heatmap(surf, hs[:, top_units].T, hm_s, mode="diverging", vmax=1.0)

    for tr, rect in ((north_trace, hm_n), (south_trace, hm_s)):
        t_len = max(len(tr["hidden"]), 1)
        if tr.get("cue_end_step") is not None:
            cx = rect.left + int(round((tr["cue_end_step"] / t_len) * rect.width))
            pygame.draw.line(surf, BLUE, (cx, rect.top), (cx, rect.bottom), 2)
            _draw_text(
                surf,
                "Cue Ends",
                (cx + 8, rect.top + 16),
                size=11,
                bold=True,
                color=BLUE,
                align="midleft",
                badge_bg=BG,
                badge_border=BLUE,
            )
        if tr.get("door_open_step") is not None:
            dx = rect.left + int(round((tr["door_open_step"] / t_len) * rect.width))
            pygame.draw.line(surf, AMBER, (dx, rect.top), (dx, rect.bottom), 2)
            _draw_text(
                surf,
                "Door Open",
                (dx + 8, rect.bottom - 16),
                size=11,
                bold=True,
                color=AMBER,
                align="midleft",
                badge_bg=BG,
                badge_border=AMBER,
            )

    cb = pygame.Rect(hm_n.right + 16, hm_n.top + 20, 18, hm_n.height - 40)
    grad = np.linspace(1.0, -1.0, 64, dtype=np.float32)[:, None]
    _blit_heatmap(surf, grad, cb, mode="diverging", vmax=1.0)
    _draw_text(surf, "+1.0", (cb.right + 6, cb.top), size=11, color=MUTED, align="midleft")
    _draw_text(surf, "-1.0", (cb.right + 6, cb.bottom), size=11, color=MUTED, align="midleft")

    pygame.draw.rect(surf, PANEL_BG, sep_box)
    pygame.draw.rect(surf, AXIS, sep_box, 1)
    _draw_text(
        surf,
        "Cross-Branch Hidden Separation ||h_north(t) - h_south(t)||_2 Over Shared Horizon",
        (sep_box.left, sep_box.top - 14),
        size=13,
        bold=True,
        align="midleft",
    )

    l2_sep = np.linalg.norm(hn[:common_t] - hs[:common_t], axis=1)
    ymax = float(max(np.max(l2_sep), 1.0)) * 1.12
    for frac in (0.0, 0.5, 1.0):
        yp = int(round(sep_box.bottom - frac * sep_box.height))
        pygame.draw.line(surf, GRID, (sep_box.left + 1, yp), (sep_box.right - 1, yp), 1)
        _draw_text(surf, f"{frac * ymax:.1f}", (sep_box.left - 8, yp), size=11, color=MUTED, align="midright")

    pts = []
    for t in range(common_t):
        xp = sep_box.left + int(round((t + 0.5) / max(common_t, 1) * sep_box.width))
        yp = int(round(sep_box.bottom - (l2_sep[t] / ymax) * sep_box.height))
        pts.append((xp, yp))
        if t % 5 == 0 or t == common_t - 1:
            _draw_text(surf, str(t), (xp, sep_box.bottom + 14), size=11, color=MUTED, align="center")
    if len(pts) >= 2:
        pygame.draw.lines(surf, PURPLE, False, pts, 3)

    _draw_text(surf, "Episode Step t", (sep_box.centerx, sep_box.bottom + 32), size=12, bold=True, align="center")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surf, str(out))
    return out
