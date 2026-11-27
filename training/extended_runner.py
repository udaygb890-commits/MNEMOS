"""Extended ViZDoom experimental research runner (non-combat, resumable, hardware-monitored).

Supports:
  1. Preserved-checkpoint inventory & frozen baseline evaluation across Familiar
     and Unfamiliar monster-free ViZDoom environments (sampled + deterministic).
  2. Resumable long-horizon recurrent PPO research inside actual ViZDoom with
     <= 180 min wall-clock cap, hardware safety watchdogs, periodic checkpoints,
     crash/interrupt recovery, and periodic frozen generalization evaluations.
  3. Temporal-memory hidden-state analysis in occluded ViZDoom memory corridors.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.distributions import Bernoulli

from doom_env import make_env
from doom_env import spaces as S
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from training.ablation import DoomMemorylessPolicyNetwork
from training.checkpoint import load_checkpoint, save_checkpoint, verify_checkpoint
from training.config import TrainingConfig
from training.env_eval import NonCombatProgressTracker, get_noncombat_wad
from training.hardware_monitor import HardwareMonitor, SafetyLimits
from training.ppo import PPOTrainer
from training.profiling import reset_gpu_stats
from training.rollout import RolloutBuffer
from training.seed import get_experiment_metadata, set_seed
from training.viz import _draw_dashed_line, _draw_text, _init_pygame
from training.wad_builder import CUSTOM_SCENARIOS, materialize_custom_suite

MAX_ALLOWED_MINUTES = 180.0
COMBAT_BUTTON_INDICES = (6, 8)  # ATTACK, SELECT_NEXT_WEAPON
ACTIVE_NONCOMBAT_INDICES = (0, 1, 2, 3, 4, 5, 7)


@dataclass
class EpisodeAccountingTracker:
    """Tracks completed exits, true simulator timeouts, and incomplete rollout cutoffs."""

    window: int = 20
    completed_exits: int = 0
    completed_timeouts: int = 0
    rollout_cutoffs: int = 0

    def __post_init__(self) -> None:
        self.completed_returns: list[float] = []
        self.completed_outcomes: list[float] = []
        self.attempted_outcomes: list[float] = []

    def record_completed(self, episode_return: float, *, exit_reached: bool) -> None:
        if exit_reached:
            self.completed_exits += 1
            hit = 1.0
        else:
            self.completed_timeouts += 1
            hit = 0.0
        self.completed_returns.append(float(episode_return))
        self.completed_outcomes.append(hit)
        self.attempted_outcomes.append(hit)

    def record_rollout_cutoff(self, partial_return: float | None = None) -> None:
        """Record an active episode severed by a rollout/runner boundary without termination."""
        _ = partial_return
        self.rollout_cutoffs += 1
        self.attempted_outcomes.append(0.0)

    @property
    def completed_episodes(self) -> int:
        return self.completed_exits + self.completed_timeouts

    @property
    def attempted_episodes(self) -> int:
        return self.completed_episodes + self.rollout_cutoffs

    @property
    def completed_exit_rate(self) -> float:
        denom = self.completed_episodes
        return (self.completed_exits / denom) if denom > 0 else 0.0

    @property
    def attempted_exit_rate(self) -> float:
        denom = self.attempted_episodes
        return (self.completed_exits / denom) if denom > 0 else 0.0

    def summary(self) -> dict[str, float | int]:
        n_c = min(self.window, len(self.completed_outcomes))
        n_a = min(self.window, len(self.attempted_outcomes))
        return {
            "completed_episodes": self.completed_episodes,
            "completed_exits": self.completed_exits,
            "completed_timeouts": self.completed_timeouts,
            "rollout_cutoffs": self.rollout_cutoffs,
            "attempted_episodes": self.attempted_episodes,
            "completed_exit_rate": round(self.completed_exit_rate, 4),
            "attempted_exit_rate": round(self.attempted_exit_rate, 4),
            "rolling_return": (
                round(sum(self.completed_returns[-n_c:]) / n_c, 4) if n_c else 0.0
            ),
            "rolling_completed_exit_rate": (
                round(sum(self.completed_outcomes[-n_c:]) / n_c, 4) if n_c else 0.0
            ),
            "rolling_attempted_exit_rate": (
                round(sum(self.attempted_outcomes[-n_a:]) / n_a, 4) if n_a else 0.0
            ),
        }


@dataclass(frozen=True)
class DoomResearchEnvSpec:
    """Descriptor for one monster-free ViZDoom scenario in the suite."""

    name: str
    split: str  # "familiar" | "dev" | "unfamiliar"
    category: str
    wad_path: str
    episode_ticks: int
    description: str


def build_research_suite(
    custom_wads_dir: str | Path = "training/experiments/custom_wads",
) -> dict[str, DoomResearchEnvSpec]:
    """Assemble Familiar, Development, and Unfamiliar (held-out) ViZDoom scenarios."""
    custom_paths = materialize_custom_suite(custom_wads_dir)
    suite: dict[str, DoomResearchEnvSpec] = {
        "familiar_corridor_exit": DoomResearchEnvSpec(
            name="familiar_corridor_exit",
            split="familiar",
            category="navigation",
            wad_path=get_noncombat_wad("corridor_exit"),
            episode_ticks=500,
            description="Official non-combat corridor exit fixture (Phase 4 familiar baseline).",
        ),
        "familiar_door_puzzle": DoomResearchEnvSpec(
            name="familiar_door_puzzle",
            split="familiar",
            category="door",
            wad_path=get_noncombat_wad("door_puzzle"),
            episode_ticks=600,
            description="Official non-combat normal door puzzle fixture (Phase 4 training map).",
        ),
        "familiar_key_door_puzzle": DoomResearchEnvSpec(
            name="familiar_key_door_puzzle",
            split="familiar",
            category="keycard",
            wad_path=get_noncombat_wad("key_door_puzzle"),
            episode_ticks=800,
            description="Official non-combat Red keycard + locked door fixture (Phase 4 training map).",
        ),
    }
    for name, sc in CUSTOM_SCENARIOS.items():
        suite[name] = DoomResearchEnvSpec(
            name=name,
            split=sc.split,
            category=sc.category,
            wad_path=str(custom_paths[name]),
            episode_ticks=sc.episode_ticks,
            description=sc.description,
        )
    return suite


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _append_csv_row(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not path.exists()) or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _mask_combat_actions(act_np: np.ndarray) -> np.ndarray:
    """Disable combat/weapon-cycle actions for non-combat experiments."""
    masked = act_np.copy()
    for idx in COMBAT_BUTTON_INDICES:
        masked[idx] = 0
    return masked


def evaluate_model_on_spec(
    model: DoomPolicyNetwork | DoomMemorylessPolicyNetwork,
    cfg: TrainingConfig,
    spec: DoomResearchEnvSpec,
    *,
    device: str,
    seeds: tuple[int, ...] = (0, 1, 2),
    stochastic: bool = False,
    policy_seed: int = 0,
    disable_combat_buttons: bool = True,
    render_buffers: bool = False,
) -> dict[str, Any]:
    """Evaluate a frozen model in actual ViZDoom without modifying weights."""
    dev = torch.device(device)
    model.eval()
    gen = torch.Generator(device=dev)
    gen.manual_seed(policy_seed)

    env = make_env(
        spec.wad_path,
        "MAP01",
        episode_ticks=spec.episode_ticks,
        render_buffers=render_buffers,
    )
    episode_records: list[dict[str, Any]] = []
    all_finite = True
    latencies_ms: list[float] = []

    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            tracker = NonCombatProgressTracker()
            tracker.reset(env.privileged_state())
            priv0 = env.privileged_state()
            visited = {(int(priv0["x"] // 32), int(priv0["y"] // 32))}
            lock = priv0.get("door_lock")
            door_ids = np.flatnonzero(lock >= 0) if lock is not None else np.array([], dtype=np.int64)
            started_doors: set[int] = set()
            opened_doors: set[int] = set()
            door_bounces = 0
            prev_openings = (
                np.where(lock >= 0, priv0["sector_ceiling"] - priv0["sector_floor"], 0.0)
                if lock is not None
                else None
            )
            hidden: torch.Tensor | None = None

            shaped_ret = 0.0
            env_ret = 0.0
            steps = 0
            use_presses = 0
            use_rising_edges = 0
            prev_use = 0
            outcome = "unknown"

            while True:
                t0 = time.perf_counter()
                x = preprocess_observation(obs, cfg.agent, dev)
                with torch.no_grad():
                    logits, value, hidden = model(x, hidden)
                if not (
                    torch.isfinite(logits).all()
                    and torch.isfinite(value).all()
                    and (hidden is None or torch.isfinite(hidden).all())
                ):
                    all_finite = False

                if stochastic:
                    probs = torch.sigmoid(logits)
                    act_t = torch.bernoulli(probs, generator=gen)
                    act_np = act_t.cpu().numpy().astype(np.int8)
                else:
                    act_np = (logits > 0.0).cpu().numpy().astype(np.int8)

                if disable_combat_buttons:
                    act_np = _mask_combat_actions(act_np)

                use_now = int(act_np[7])
                use_presses += use_now
                if use_now == 1 and prev_use == 0:
                    use_rising_edges += 1
                prev_use = use_now

                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, raw_r, term, trunc, info = env.step(act_np)
                priv = env.privileged_state()
                exit_reached = bool(info.get("exit_reached", False))
                shaped_ret += tracker.step_reward(priv, exit_reached=exit_reached)
                env_ret += float(raw_r)
                steps += 1

                visited.add((int(priv["x"] // 32), int(priv["y"] // 32)))
                if len(door_ids):
                    openings = np.where(lock >= 0, priv["sector_ceiling"] - priv["sector_floor"], 0.0)
                    for sid in door_ids:
                        si = int(sid)
                        if prev_openings is not None and openings[si] > prev_openings[si] + 0.5:
                            started_doors.add(si)
                        if openings[si] >= 56.0:
                            opened_doors.add(si)
                        elif prev_openings is not None and openings[si] < prev_openings[si] - 1.0:
                            door_bounces += 1
                    prev_openings = openings.copy()

                if term or trunc:
                    if exit_reached:
                        outcome = "exit"
                    elif priv.get("dead"):
                        outcome = "dead"
                    elif trunc:
                        outcome = "timeout"
                    else:
                        outcome = "terminated"
                    keys_count = int(np.sum(priv["keys"]))
                    episode_records.append(
                        {
                            "seed": s,
                            "outcome": outcome,
                            "exit_reached": exit_reached,
                            "steps": steps,
                            "shaped_return": round(shaped_ret, 4),
                            "env_return": round(env_ret, 4),
                            "doors_started": len(started_doors),
                            "doors_opened": len(opened_doors),
                            "door_bounces": door_bounces,
                            "keys_collected": keys_count,
                            "use_presses": use_presses,
                            "use_rising_edges": use_rising_edges,
                            "unique_cells": len(visited),
                            "final_x": round(float(priv["x"]), 1),
                            "final_y": round(float(priv["y"]), 1),
                        }
                    )
                    break
    finally:
        env.close()

    n = len(episode_records)
    return {
        "scenario": spec.name,
        "split": spec.split,
        "category": spec.category,
        "inference": "sampled" if stochastic else "deterministic",
        "episodes": n,
        "exit_count": sum(1 for r in episode_records if r["exit_reached"]),
        "timeout_count": sum(1 for r in episode_records if r["outcome"] == "timeout"),
        "exit_rate": round(sum(1.0 for r in episode_records if r["exit_reached"]) / n, 4),
        "mean_shaped_return": round(sum(r["shaped_return"] for r in episode_records) / n, 4),
        "mean_steps": round(sum(r["steps"] for r in episode_records) / n, 2),
        "mean_doors_started": round(sum(r["doors_started"] for r in episode_records) / n, 2),
        "mean_doors_opened": round(sum(r["doors_opened"] for r in episode_records) / n, 2),
        "mean_door_bounces": round(sum(r["door_bounces"] for r in episode_records) / n, 2),
        "mean_keys_collected": round(sum(r["keys_collected"] for r in episode_records) / n, 2),
        "mean_use_presses": round(sum(r["use_presses"] for r in episode_records) / n, 2),
        "mean_use_rising_edges": round(sum(r["use_rising_edges"] for r in episode_records) / n, 2),
        "mean_unique_cells": round(sum(r["unique_cells"] for r in episode_records) / n, 2),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0, 3),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)) if latencies_ms else 0.0, 3),
        "all_finite": all_finite,
        "episodes_detail": episode_records,
    }


def evaluate_suite_split(
    model: DoomPolicyNetwork | DoomMemorylessPolicyNetwork,
    cfg: TrainingConfig,
    suite: dict[str, DoomResearchEnvSpec],
    *,
    splits: tuple[str, ...],
    device: str,
    seeds: tuple[int, ...] = (0, 1, 2),
    policy_seed: int = 0,
    disable_combat_buttons: bool = True,
    scenario_filter: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run frozen evaluation on selected splits in both deterministic and sampled modes."""
    specs = [
        sp
        for sp in suite.values()
        if sp.split in splits and (scenario_filter is None or sp.name in scenario_filter)
    ]
    per_scenario: list[dict[str, Any]] = []
    for sp in specs:
        for stochastic in (False, True):
            r = evaluate_model_on_spec(
                model,
                cfg,
                sp,
                device=device,
                seeds=seeds,
                stochastic=stochastic,
                policy_seed=policy_seed,
                disable_combat_buttons=disable_combat_buttons,
            )
            print(
                f"    eval {sp.name:28s} [{r['inference']:13s}] exit={r['exit_count']}/{r['episodes']} "
                f"ret={r['mean_shaped_return']:6.2f} doors={r['mean_doors_opened']:.1f} keys={r['mean_keys_collected']:.1f}",
                flush=True,
            )
            per_scenario.append(r)

    summary_by_split: dict[str, Any] = {}
    for split_name in splits:
        for mode in ("deterministic", "sampled"):
            sub = [
                r
                for r in per_scenario
                if r["split"] == split_name and r["inference"] == mode
            ]
            if not sub:
                continue
            key = f"{split_name}_{mode}"
            total_eps = sum(r["episodes"] for r in sub)
            total_exits = sum(r["exit_count"] for r in sub)
            summary_by_split[key] = {
                "split": split_name,
                "inference": mode,
                "scenarios": len(sub),
                "total_episodes": total_eps,
                "total_exits": total_exits,
                "overall_exit_rate": round(total_exits / max(total_eps, 1), 4),
                "mean_scenario_exit_rate": round(sum(r["exit_rate"] for r in sub) / len(sub), 4),
                "mean_shaped_return": round(sum(r["mean_shaped_return"] for r in sub) / len(sub), 4),
                "mean_doors_opened": round(sum(r["mean_doors_opened"] for r in sub) / len(sub), 3),
                "mean_keys_collected": round(sum(r["mean_keys_collected"] for r in sub) / len(sub), 3),
                "mean_unique_cells": round(sum(r["mean_unique_cells"] for r in sub) / len(sub), 2),
                "all_finite": all(r["all_finite"] for r in sub),
            }
    return {"aggregates": summary_by_split, "scenarios": per_scenario}


def discover_and_verify_checkpoints(base_dir: Path = Path("training/experiments")) -> list[dict[str, Any]]:
    """Verify integrity of all preserved historical checkpoints on disk."""
    inventory: list[dict[str, Any]] = []
    for ckpt in sorted(base_dir.glob("**/*.pt")):
        if "extended_vizdoom" in ckpt.parts:
            continue
        verify_checkpoint(ckpt)
        raw = torch.load(ckpt, map_location="cpu", weights_only=True)
        meta = raw.get("metadata", {}) if isinstance(raw, dict) else {}
        sd = raw.get("model_state_dict", {}) if isinstance(raw, dict) else {}
        arch = "unknown"
        if "gru.weight_ih" in sd:
            arch = "DoomPolicyNetwork(GRU)"
        elif "features.0.weight" in sd:
            arch = "DoomMemorylessPolicyNetwork(MLP)"
        elif "embedding.weight" in sd:
            arch = f"SymbolRecall({meta.get('model_kind', 'benchmark')})"
        inventory.append(
            {
                "path": ckpt.as_posix(),
                "bytes": ckpt.stat().st_size,
                "sha256": _sha256_file(ckpt),
                "architecture": arch,
                "verified": True,
            }
        )
    return inventory


def run_baseline_evaluation(
    *,
    output_dir: str | Path = "training/experiments/extended_vizdoom",
    device: str = "cuda",
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Verify preserved checkpoints and establish ViZDoom baseline metrics across suites."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = build_research_suite()
    inventory = discover_and_verify_checkpoints()
    cfg = TrainingConfig()

    candidates: list[tuple[str, str | None, str]] = [
        ("untrained_gru", None, "Randomly initialized 250,250-param GRU policy"),
        (
            "phase3_toy_nav",
            "training/experiments/phase3_toy_nav/weights/agent.pt",
            "Phase 3 toy grid navigation checkpoint",
        ),
        (
            "phase4_noncombat_doom",
            "training/experiments/phase4_noncombat_doom/weights/agent.pt",
            "Phase 4 ViZDoom puzzle checkpoint (6,144 steps on familiar door/key fixtures)",
        ),
        (
            "phase5_gru_memory",
            "training/experiments/phase5_ablation/weights/ablation_gru_memory.pt",
            "Phase 5 ToyPuzzleEnv memory-branch GRU checkpoint",
        ),
    ]

    csv_path = out_dir / "baseline_evaluation.csv"
    if csv_path.exists():
        csv_path.unlink()
    csv_fields = [
        "checkpoint_label",
        "scenario",
        "split",
        "category",
        "inference",
        "episodes",
        "exit_count",
        "exit_rate",
        "mean_shaped_return",
        "mean_doors_opened",
        "mean_keys_collected",
        "mean_unique_cells",
        "all_finite",
    ]

    model_reports: dict[str, Any] = {}
    splits_eval = ("familiar", "dev", "unfamiliar")
    for label, rel_path, desc in candidates:
        set_seed(42, deterministic=True)
        model = DoomPolicyNetwork(cfg.agent).to(device)
        ckpt_sha = None
        if rel_path is not None:
            ckpt = Path(rel_path)
            if not ckpt.is_file():
                continue
            load_checkpoint(ckpt, model, device=device, verify=True)
            ckpt_sha = _sha256_file(ckpt)

        print(f"[Baseline] Evaluating frozen '{label}' on {len(suite)} ViZDoom maps...", flush=True)
        res = evaluate_suite_split(
            model,
            cfg,
            suite,
            splits=splits_eval,
            device=device,
            seeds=seeds,
            policy_seed=42,
            disable_combat_buttons=True,
        )
        model_reports[label] = {
            "checkpoint_path": rel_path,
            "checkpoint_sha256": ckpt_sha,
            "description": desc,
            **res,
        }
        for row in res["scenarios"]:
            _append_csv_row(
                csv_path,
                csv_fields,
                {
                    "checkpoint_label": label,
                    "scenario": row["scenario"],
                    "split": row["split"],
                    "category": row["category"],
                    "inference": row["inference"],
                    "episodes": row["episodes"],
                    "exit_count": row["exit_count"],
                    "exit_rate": row["exit_rate"],
                    "mean_shaped_return": row["mean_shaped_return"],
                    "mean_doors_opened": row["mean_doors_opened"],
                    "mean_keys_collected": row["mean_keys_collected"],
                    "mean_unique_cells": row["mean_unique_cells"],
                    "all_finite": row["all_finite"],
                },
            )

    payload = {
        "metadata": get_experiment_metadata(42),
        "device": device,
        "eval_seeds": list(seeds),
        "suite_summary": {
            k: {
                "split": sp.split,
                "category": sp.category,
                "episode_ticks": sp.episode_ticks,
                "wad_path": sp.wad_path,
                "description": sp.description,
            }
            for k, sp in suite.items()
        },
        "preserved_checkpoint_inventory": inventory,
        "baselines": model_reports,
    }
    _atomic_write_json(out_dir / "baseline_evaluation.json", payload)
    print(f"[Baseline] Saved baseline_evaluation.json & baseline_evaluation.csv in {out_dir}", flush=True)
    return payload


def _extract_noncombat_shaped_reward(
    tracker: NonCombatProgressTracker,
    priv: dict[str, Any],
    *,
    exit_reached: bool,
    step_idx: int,
    episode_ticks: int,
) -> float:
    """Generic non-combat progression reward with enhanced exit incentive for multi-room search."""
    rew = tracker.step_reward(priv, exit_reached=False)
    if exit_reached:
        max_steps = max(1.0, episode_ticks / float(S.FRAME_SKIP))
        time_bonus = max(0.0, 1.0 - step_idx / max_steps)
        rew += 6.0 + 1.5 * time_bonus
    return float(rew)


def probe_vizdoom_temporal_memory(
    model: DoomPolicyNetwork,
    cfg: TrainingConfig,
    suite: dict[str, DoomResearchEnvSpec],
    *,
    device: str,
) -> dict[str, Any]:
    """Compare GRU hidden-state separation between unseen North vs South memory-fork maps."""
    dev = torch.device(device)
    model.eval()
    traces: dict[str, dict[str, Any]] = {}
    for key in ("unseen_memory_fork_north", "unseen_memory_fork_south"):
        sp = suite[key]
        env = make_env(sp.wad_path, "MAP01", episode_ticks=sp.episode_ticks, render_buffers=False)
        try:
            obs, _ = env.reset(seed=7)
            hidden: torch.Tensor | None = None
            h_list: list[np.ndarray] = []
            vis_counts: list[int] = []
            gen = torch.Generator(device=dev)
            gen.manual_seed(7)
            for _ in range(40):
                vis_counts.append(int(obs["visible_entities"]["mask"].sum()))
                x = preprocess_observation(obs, cfg.agent, dev)
                with torch.no_grad():
                    logits, _, hidden = model(x, hidden)
                assert hidden is not None
                h_list.append(hidden.squeeze(0).detach().cpu().numpy())
                act = _mask_combat_actions(
                    torch.bernoulli(torch.sigmoid(logits), generator=gen).cpu().numpy().astype(np.int8)
                )
                obs, _, term, trunc, info = env.step(act)
                if term or trunc:
                    break
            traces[key] = {
                "steps_recorded": len(h_list),
                "vis_counts": vis_counts,
                "hidden": np.stack(h_list, axis=0),
                "exit_reached": bool(info.get("exit_reached", False)),
            }
        finally:
            env.close()

    hn = traces["unseen_memory_fork_north"]["hidden"]
    hs = traces["unseen_memory_fork_south"]["hidden"]
    common = min(len(hn), len(hs))
    l2_sep = np.linalg.norm(hn[:common] - hs[:common], axis=1)
    # After step 6 in unseen_memory_fork, shutters are sealed (cue is hidden)
    post_occlusion = l2_sep[min(8, common - 1) :]
    return {
        "north_vis_first_10": traces["unseen_memory_fork_north"]["vis_counts"][:10],
        "south_vis_first_10": traces["unseen_memory_fork_south"]["vis_counts"][:10],
        "shared_horizon_steps": common,
        "initial_l2_separation": round(float(l2_sep[0]), 4) if common else 0.0,
        "peak_l2_separation": round(float(np.max(l2_sep)), 4) if common else 0.0,
        "post_occlusion_mean_l2": round(float(np.mean(post_occlusion)), 4) if len(post_occlusion) else 0.0,
        "post_occlusion_max_l2": round(float(np.max(post_occlusion)), 4) if len(post_occlusion) else 0.0,
        "l2_curve": [round(float(v), 4) for v in l2_sep],
    }


def plot_extended_curves(
    train_csv: Path,
    eval_csv: Path,
    hw_csv: Path,
    out_png: Path,
) -> Path | None:
    """Render training progression, generalization eval, and hardware telemetry PNG."""
    if not train_csv.is_file() or not eval_csv.is_file():
        return None
    train_rows = list(csv.DictReader(train_csv.open("r", encoding="utf-8")))
    eval_rows = list(csv.DictReader(eval_csv.open("r", encoding="utf-8")))
    hw_rows = list(csv.DictReader(hw_csv.open("r", encoding="utf-8"))) if hw_csv.is_file() else []
    if not train_rows or not eval_rows:
        return None

    import pygame

    _init_pygame()
    w, h = 1220, 740
    surf = pygame.Surface((w, h))
    surf.fill((255, 255, 255))

    _draw_text(
        surf,
        "Extended ViZDoom Non-Combat Research: Learning, Generalization & Hardware Telemetry",
        (w // 2, 24),
        size=19,
        bold=True,
        align="center",
    )
    _draw_text(
        surf,
        f"Total steps={train_rows[-1]['step']} | Episodes={train_rows[-1]['episodes_total']} | Elapsed={float(train_rows[-1]['elapsed_s']):.1f}s",
        (w // 2, 48),
        size=13,
        color=(100, 116, 139),
        align="center",
    )

    p1 = pygame.Rect(85, 95, 515, 260)
    p2 = pygame.Rect(655, 95, 515, 260)
    p3 = pygame.Rect(85, 425, 1085, 245)

    # Panel 1: Dev Training Return & Exit Rate
    for box, title in ((p1, "A. Development Curriculum Rolling Return & Exit Rate"), (p2, "B. Frozen Eval Exit Rate (Familiar vs Dev vs Unfamiliar)"), (p3, "C. System Hardware Telemetry (CPU %, GPU Temp C, RAM %)")):
        pygame.draw.rect(surf, (250, 251, 253), box)
        pygame.draw.rect(surf, (51, 65, 85), box, 1)
        _draw_text(surf, title, (box.centerx, box.top - 14), size=14, bold=True, align="center")

    steps_t = [int(r["step"]) for r in train_rows]
    rets_t = [float(r["train_return_20"]) for r in train_rows]
    exits_t = [float(r["train_exit_20"]) * 100.0 for r in train_rows]
    max_step = max(steps_t[-1], 1)
    max_ret = max(max(rets_t), 12.0)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yp = int(round(p1.bottom - frac * p1.height))
        pygame.draw.line(surf, (226, 232, 240), (p1.left + 1, yp), (p1.right - 1, yp), 1)
        _draw_text(surf, f"{int(frac * 100)}%", (p1.left - 6, yp), size=11, color=(29, 78, 216), align="midright")

    pts_exit = [
        (
            p1.left + int(round(s / max_step * p1.width)),
            int(round(p1.bottom - np.clip(e / 100.0, 0.0, 1.0) * p1.height)),
        )
        for s, e in zip(steps_t, exits_t)
    ]
    pts_ret = [
        (
            p1.left + int(round(s / max_step * p1.width)),
            int(round(p1.bottom - np.clip(r / max_ret, 0.0, 1.0) * p1.height)),
        )
        for s, r in zip(steps_t, rets_t)
    ]
    if len(pts_ret) >= 2:
        pygame.draw.lines(surf, (217, 119, 6), False, pts_ret, 2)
    if len(pts_exit) >= 2:
        pygame.draw.lines(surf, (29, 78, 216), False, pts_exit, 3)
    _draw_text(surf, "Rolling Exit % (blue) | Return (amber)", (p1.left + 8, p1.top + 12), size=11, bold=True, align="midleft")
    _draw_text(surf, f"Steps (0 .. {max_step:,})", (p1.centerx, p1.bottom + 20), size=12, align="center")

    # Panel 2: Frozen Generalization Curves across Eval Checkpoints
    eval_curves = [
        ("Familiar (sampled)", "familiar", "sampled", (13, 148, 136)),
        ("Dev (sampled)", "dev", "sampled", (29, 78, 216)),
        ("Unfamiliar Held-Out (sampled)", "unfamiliar", "sampled", (185, 28, 28)),
        ("Unfamiliar Held-Out (det.)", "unfamiliar", "deterministic", (217, 119, 6)),
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yp = int(round(p2.bottom - frac * p2.height))
        pygame.draw.line(surf, (226, 232, 240), (p2.left + 1, yp), (p2.right - 1, yp), 1)
        _draw_text(surf, f"{int(frac * 100)}%", (p2.left - 6, yp), size=11, color=(100, 116, 139), align="midright")

    eval_steps_all = sorted({int(r["step"]) for r in eval_rows})
    max_es = max(max(eval_steps_all), max_step, 1)
    for idx, (lbl, sp, inf, col) in enumerate(eval_curves):
        pts = [
            r for r in eval_rows if r["split"] == sp and r["inference"] == inf
        ]
        pts.sort(key=lambda r: int(r["step"]))
        coords = [
            (
                p2.left + int(round(int(r["step"]) / max_es * p2.width)),
                int(round(p2.bottom - float(r["overall_exit_rate"]) * p2.height)),
            )
            for r in pts
        ]
        if len(coords) >= 2:
            pygame.draw.lines(surf, col, False, coords, 3)
        for c in coords:
            pygame.draw.circle(surf, col, c, 4)
        lx = p2.left + (idx % 2) * 255
        ly = p2.bottom + 22 + (idx // 2) * 16
        pygame.draw.line(surf, col, (lx, ly), (lx + 18, ly), 3)
        _draw_text(surf, lbl, (lx + 24, ly), size=11, bold=True, align="midleft")

    # Panel 3: Hardware Telemetry
    if hw_rows:
        times = [float(r["elapsed_s"]) for r in hw_rows]
        max_t = max(times[-1], 1.0)
        for val in (0, 25, 50, 75, 100):
            yp = int(round(p3.bottom - (val / 100.0) * p3.height))
            pygame.draw.line(surf, (226, 232, 240), (p3.left + 1, yp), (p3.right - 1, yp), 1)
            _draw_text(surf, str(val), (p3.left - 8, yp), size=11, color=(100, 116, 139), align="midright")
        _draw_dashed_line(surf, (185, 28, 28), (p3.left + 1, int(round(p3.bottom - 0.88 * p3.height))), (p3.right - 1, int(round(p3.bottom - 0.88 * p3.height))), width=1)
        for col_name, col, label_y in (
            ("cpu_pct", (29, 78, 216), "CPU %"),
            ("gpu_temp_c", (185, 28, 28), "GPU Temp C"),
            ("ram_pct", (13, 148, 136), "RAM %"),
        ):
            coords = [
                (
                    p3.left + int(round(float(r["elapsed_s"]) / max_t * p3.width)),
                    int(round(p3.bottom - np.clip(float(r[col_name]) / 100.0, 0.0, 1.0) * p3.height)),
                )
                for r in hw_rows
            ]
            if len(coords) >= 2:
                pygame.draw.lines(surf, col, False, coords, 2)
        _draw_text(surf, "CPU % (blue) | GPU Temp C (red, dashed=88C cap) | RAM % (teal)", (p3.left + 10, p3.top + 12), size=12, bold=True, align="midleft")
        _draw_text(surf, f"Elapsed Wall Clock (0 .. {max_t:.0f}s)", (p3.centerx, p3.bottom + 20), size=12, align="center")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surf, str(out_png))
    return out_png


def run_extended_research(
    *,
    output_dir: str | Path = "training/experiments/extended_vizdoom",
    init_checkpoint: str | Path | None = "training/experiments/phase4_noncombat_doom/weights/agent.pt",
    max_minutes: float = 15.0,
    total_steps: int = 81_920,
    rollout_steps: int = 128,
    seq_len: int = 16,
    batch_seqs: int = 4,
    learning_rate: float = 1e-3,
    ppo_epochs: int = 4,
    entropy_coeff: float = 0.008,
    log_interval: int = 512,
    save_interval: int = 4096,
    eval_interval: int = 16384,
    eval_seeds: tuple[int, ...] = (0, 1, 2),
    seed: int = 42,
    device: str = "cuda",
    resume: bool = False,
    safety_limits: SafetyLimits | None = None,
    eval_scenario_filter: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run or resume extended non-combat ViZDoom research with strict safety & budget caps."""
    if not 0.0 < max_minutes <= MAX_ALLOWED_MINUTES:
        raise ValueError(f"max_minutes must be in (0, {MAX_ALLOWED_MINUTES}], got {max_minutes}")

    out_dir = Path(output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stop_sentinel = out_dir / "STOP"

    train_csv = out_dir / "training_log.csv"
    eval_csv = out_dir / "eval_history.csv"
    hw_csv = out_dir / "hardware_log.csv"
    state_json = out_dir / "runner_state.json"
    latest_ckpt = ckpt_dir / "latest.pt"
    best_dev_ckpt = ckpt_dir / "best_dev.pt"

    suite = build_research_suite()
    dev_curriculum = (
        "familiar_door_puzzle",
        "familiar_key_door_puzzle",
        "dev_two_door_maze",
        "dev_keycard_vault",
        "dev_memory_corridor_north",
        "dev_memory_corridor_south",
    )

    cfg = replace(
        TrainingConfig(),
        seed=seed,
        total_steps=total_steps,
        num_envs=1,
        rollout_steps=rollout_steps,
        learning_rate=learning_rate,
        ppo_epochs=ppo_epochs,
        entropy_coeff=entropy_coeff,
        log_interval=log_interval,
        save_interval=save_interval,
        eval_interval=eval_interval,
    )
    set_seed(seed, deterministic=True)
    if device.startswith("cuda"):
        reset_gpu_stats()

    monitor = HardwareMonitor(limits=safety_limits)
    model = DoomPolicyNetwork(cfg.agent).to(device)
    trainer = PPOTrainer(
        model,
        cfg,
        device=device,
        active_action_indices=ACTIVE_NONCOMBAT_INDICES,
        target_kl=0.20,
        dual_clip=3.0,
        max_log_ratio=10.0,
    )
    active_mask = torch.zeros(cfg.agent.num_actions, dtype=torch.float32, device=device)
    for idx in ACTIVE_NONCOMBAT_INDICES:
        active_mask[idx] = 1.0

    global_step = 0
    update_idx = 0
    episodes_total = 0
    prior_elapsed_s = 0.0
    best_dev_rate = -1.0
    resumed_from: str | None = None
    initialized_from: str | None = None

    if resume and state_json.is_file() and latest_ckpt.is_file():
        prior_state = json.loads(state_json.read_text(encoding="utf-8"))
        verify_checkpoint(latest_ckpt)
        ckpt_data = load_checkpoint(latest_ckpt, model, optimizer=trainer.optimizer, device=device, verify=True)
        meta_saved = ckpt_data.get("metadata", {})
        global_step = int(meta_saved.get("global_step", prior_state.get("global_step", 0)))
        update_idx = int(meta_saved.get("update_idx", prior_state.get("update_idx", 0)))
        episodes_total = int(meta_saved.get("episodes_total", prior_state.get("episodes_total", 0)))
        prior_elapsed_s = float(meta_saved.get("elapsed_s", prior_state.get("elapsed_s", 0.0)))
        best_dev_rate = float(prior_state.get("best_dev_rate", -1.0))
        resumed_from = latest_ckpt.as_posix()
        print(
            f"[Runner] Resumed from step={global_step}, update={update_idx}, episodes={episodes_total}, "
            f"prior_elapsed={prior_elapsed_s:.1f}s",
            flush=True,
        )
    else:
        for old_csv in (train_csv, eval_csv, hw_csv):
            if old_csv.exists():
                old_csv.unlink()
        if init_checkpoint is not None and str(init_checkpoint).lower() != "none":
            init_p = Path(init_checkpoint)
            verify_checkpoint(init_p)
            load_checkpoint(init_p, model, optimizer=None, device=device, verify=True)
            initialized_from = init_p.as_posix()
            print(f"[Runner] Warm-started frozen weights from {initialized_from} (read-only)", flush=True)

    meta_out = get_experiment_metadata(seed)
    meta_out.update(
        {
            "experiment": "extended_vizdoom_noncombat",
            "device": device,
            "max_minutes": max_minutes,
            "total_steps_target": total_steps,
            "dev_curriculum": list(dev_curriculum),
            "unfamiliar_eval_suite": [k for k, sp in suite.items() if sp.split == "unfamiliar"],
            "initialized_from": initialized_from,
            "resumed_from": resumed_from,
            "combat_actions_disabled": True,
            **monitor.metadata(),
        }
    )
    _atomic_write_json(out_dir / "experiment_meta.json", meta_out)

    train_fields = [
        "update",
        "step",
        "elapsed_s",
        "episodes_total",
        "rollout_cutoffs",
        "attempted_episodes",
        "train_return_20",
        "train_exit_20",
        "train_exit_attempted_20",
        "scenario",
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "grad_norm",
        "kl_early_stops",
    ]
    eval_fields = [
        "step",
        "elapsed_s",
        "split",
        "inference",
        "scenarios",
        "total_episodes",
        "total_exits",
        "overall_exit_rate",
        "mean_scenario_exit_rate",
        "mean_shaped_return",
        "mean_doors_opened",
        "mean_keys_collected",
        "mean_unique_cells",
        "all_finite",
    ]
    hw_fields = [
        "timestamp_s",
        "step",
        "elapsed_s",
        "cpu_pct",
        "ram_used_mb",
        "ram_total_mb",
        "ram_pct",
        "process_rss_mb",
        "gpu_util_pct",
        "gpu_temp_c",
        "vram_used_mb",
        "vram_total_mb",
        "torch_alloc_mb",
        "torch_peak_mb",
    ]

    # Signal handler sets a clean interrupt flag without corrupting state mid-update
    stop_reason: str | None = None
    interrupted = {"flag": False, "reason": ""}

    def _handle_signal(signum, _frame):
        interrupted["flag"] = True
        interrupted["reason"] = f"signal_{signum}"

    prev_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGBREAK"):
        prev_brk = signal.getsignal(signal.SIGBREAK)
        signal.signal(signal.SIGBREAK, _handle_signal)
    else:
        prev_brk = None

    buffer = RolloutBuffer(
        num_steps=rollout_steps,
        num_envs=1,
        obs_dim=cfg.agent.sensor_input_dim,
        hidden_dim=cfg.agent.gru_hidden,
        action_dim=cfg.agent.num_actions,
    )
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(seed + update_idx)

    acct = EpisodeAccountingTracker(window=20)
    consecutive_errors = 0
    error_log: list[str] = []

    session_t0 = time.perf_counter()
    deadline_s = max_minutes * 60.0
    last_log_step = global_step
    last_save_step = global_step
    last_eval_step = -eval_interval if global_step == 0 else global_step

    def _total_elapsed() -> float:
        return prior_elapsed_s + (time.perf_counter() - session_t0)

    def _save_snapshot(tag: str, status_str: str) -> str:
        sha = save_checkpoint(
            model,
            latest_ckpt,
            optimizer=trainer.optimizer,
            metadata={
                "tag": tag,
                "global_step": global_step,
                "update_idx": update_idx,
                "episodes_total": episodes_total,
                "elapsed_s": round(_total_elapsed(), 2),
                "best_dev_rate": best_dev_rate,
            },
        )
        verify_checkpoint(latest_ckpt)
        if tag.startswith("step_"):
            snap_p = ckpt_dir / f"{tag}.pt"
            save_checkpoint(
                model,
                snap_p,
                optimizer=trainer.optimizer,
                metadata={"global_step": global_step, "update_idx": update_idx},
            )
            verify_checkpoint(snap_p)
        _atomic_write_json(
            state_json,
            {
                "status": status_str,
                "global_step": global_step,
                "update_idx": update_idx,
                "episodes_total": episodes_total,
                "elapsed_s": round(_total_elapsed(), 2),
                "best_dev_rate": round(best_dev_rate, 4),
                "latest_checkpoint": latest_ckpt.as_posix(),
                "latest_sha256": sha,
                "consecutive_errors": consecutive_errors,
                "error_log": error_log[-20:],
            },
        )
        return sha

    def _run_periodic_eval() -> dict[str, Any]:
        nonlocal best_dev_rate
        print(f"[Eval @ step {global_step}] Running frozen Familiar/Dev/Unfamiliar suite...", flush=True)
        ev = evaluate_suite_split(
            model,
            cfg,
            suite,
            splits=("familiar", "dev", "unfamiliar"),
            device=device,
            seeds=eval_seeds,
            policy_seed=seed,
            disable_combat_buttons=True,
            scenario_filter=eval_scenario_filter,
        )
        el = round(_total_elapsed(), 2)
        for agg in ev["aggregates"].values():
            _append_csv_row(eval_csv, eval_fields, {"step": global_step, "elapsed_s": el, **agg})
            if not agg["all_finite"]:
                raise FloatingPointError(f"Non-finite values detected during frozen evaluation at step {global_step}")

        dev_agg = ev["aggregates"].get("dev_sampled")
        unfam_agg = ev["aggregates"].get("unfamiliar_sampled")
        fam_agg = ev["aggregates"].get("familiar_sampled")
        dev_rate = dev_agg["overall_exit_rate"] if dev_agg else 0.0
        unfam_rate = unfam_agg["overall_exit_rate"] if unfam_agg else 0.0
        fam_rate = fam_agg["overall_exit_rate"] if fam_agg else 0.0
        print(
            f"  -> exit rates (sampled): familiar={fam_rate:.2f}, dev={dev_rate:.2f}, unfamiliar={unfam_rate:.2f}",
            flush=True,
        )
        if dev_rate >= best_dev_rate:
            best_dev_rate = dev_rate
            save_checkpoint(
                model,
                best_dev_ckpt,
                optimizer=trainer.optimizer,
                metadata={"global_step": global_step, "dev_exit_rate": dev_rate, "unfamiliar_exit_rate": unfam_rate},
            )
            verify_checkpoint(best_dev_ckpt)
        _atomic_write_json(out_dir / f"eval_step_{global_step:07d}.json", ev)
        return ev

    # Save initial running state
    _save_snapshot("start", "running")

    try:
        while global_step < total_steps:
            if (time.perf_counter() - session_t0) >= deadline_s:
                stop_reason = f"wall_clock_budget_{max_minutes}m"
                break
            if stop_sentinel.exists():
                stop_sentinel.unlink(missing_ok=True)
                stop_reason = "stop_sentinel_file"
                break
            if interrupted["flag"]:
                stop_reason = interrupted["reason"]
                break

            # Run periodic frozen evaluation (also runs at step 0 if fresh)
            if global_step - last_eval_step >= eval_interval:
                _run_periodic_eval()
                last_eval_step = global_step

            # Rotate round-robin across non-combat ViZDoom development scenarios
            scen_name = dev_curriculum[update_idx % len(dev_curriculum)]
            sp = suite[scen_name]
            env = make_env(sp.wad_path, "MAP01", episode_ticks=sp.episode_ticks, render_buffers=False)
            tracker = NonCombatProgressTracker()
            try:
                obs, _ = env.reset(seed=seed + update_idx)
                tracker.reset(env.privileged_state())
                hidden = torch.zeros((1, cfg.agent.gru_hidden), dtype=torch.float32, device=device)
                ep_ret = 0.0
                ep_step_local = 0
                buffer.reset()

                for _ in range(rollout_steps):
                    x = preprocess_observation(obs, cfg.agent, device).unsqueeze(0)
                    with torch.no_grad():
                        logits, val_t, next_hidden = model(x, hidden)
                        if not (
                            torch.isfinite(logits).all()
                            and torch.isfinite(val_t).all()
                            and torch.isfinite(next_hidden).all()
                        ):
                            raise FloatingPointError("Non-finite policy outputs during rollout")
                        dist = Bernoulli(logits=logits)
                        act_t = dist.sample()
                        # Zero combat buttons and score log_prob over active non-combat buttons only
                        act_t[:, COMBAT_BUTTON_INDICES[0]] = 0.0
                        act_t[:, COMBAT_BUTTON_INDICES[1]] = 0.0
                        logp_t = (dist.log_prob(act_t) * active_mask.view(1, -1)).sum(dim=-1)

                    act_np = act_t.squeeze(0).cpu().numpy().astype(np.int8)
                    nxt, _, term, trunc, info = env.step(act_np)
                    priv = env.privileged_state()
                    exit_reached = bool(info.get("exit_reached", False))
                    ep_step_local += 1
                    rew = _extract_noncombat_shaped_reward(
                        tracker,
                        priv,
                        exit_reached=exit_reached,
                        step_idx=ep_step_local,
                        episode_ticks=sp.episode_ticks,
                    )
                    done = term or trunc
                    buffer.add(x, hidden, act_t, logp_t, [rew], [done], val_t.squeeze(-1))

                    ep_ret += rew
                    global_step += 1

                    if done:
                        episodes_total += 1
                        acct.record_completed(ep_ret, exit_reached=exit_reached)
                        ep_ret = 0.0
                        ep_step_local = 0
                        obs, _ = env.reset()
                        tracker.reset(env.privileged_state())
                        hidden = torch.zeros((1, cfg.agent.gru_hidden), dtype=torch.float32, device=device)
                    else:
                        obs = nxt
                        hidden = next_hidden

                # Explicitly account for any incomplete episode truncated by closing this rollout env
                if ep_step_local > 0:
                    acct.record_rollout_cutoff(ep_ret)

                last_x = preprocess_observation(obs, cfg.agent, device).unsqueeze(0)
                last_val = trainer.evaluate_value(last_x, hidden)
                buffer.compute_gae(last_val, cfg.gamma, cfg.gae_lambda)
                stats = trainer.update(buffer, seq_len=seq_len, batch_seqs=batch_seqs, generator=cpu_gen)
                update_idx += 1
                consecutive_errors = 0

                if global_step - last_log_step >= log_interval or global_step >= total_steps:
                    hw = monitor.sample()
                    el = round(_total_elapsed(), 2)
                    acct_sum = acct.summary()
                    row = {
                        "update": update_idx,
                        "step": global_step,
                        "elapsed_s": el,
                        "episodes_total": episodes_total,
                        "rollout_cutoffs": acct_sum["rollout_cutoffs"],
                        "attempted_episodes": acct_sum["attempted_episodes"],
                        "train_return_20": acct_sum["rolling_return"],
                        "train_exit_20": acct_sum["rolling_completed_exit_rate"],
                        "train_exit_attempted_20": acct_sum["rolling_attempted_exit_rate"],
                        "scenario": scen_name,
                        **{k: round(v, 5) for k, v in stats.items()},
                        "kl_early_stops": int(trainer.last_update_diagnostics.get("kl_early_stops", 0.0)),
                    }
                    _append_csv_row(train_csv, train_fields, row)
                    _append_csv_row(hw_csv, hw_fields, {"step": global_step, "elapsed_s": el, **hw})
                    last_log_step = global_step

                    warn = monitor.check_safety(hw)
                    if warn is not None:
                        error_log.append(warn)
                        stop_reason = f"safety_{warn}"
                        break

                if global_step - last_save_step >= save_interval:
                    _save_snapshot(f"step_{global_step:07d}", "running")
                    last_save_step = global_step

            except FloatingPointError as exc:
                error_log.append(str(exc))
                stop_reason = f"numerical_instability: {exc}"
                break
            except Exception as exc:
                consecutive_errors += 1
                msg = f"step={global_step} {type(exc).__name__}: {exc}"
                error_log.append(msg)
                print(f"[Warning] {msg}", flush=True)
                if consecutive_errors >= monitor.limits.max_consecutive_errors:
                    stop_reason = f"persistent_errors: {msg}"
                    break
            finally:
                env.close()
    finally:
        signal.signal(signal.SIGINT, prev_int)
        if prev_brk is not None and hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, prev_brk)

    final_status = "completed" if stop_reason is None and global_step >= total_steps else (stop_reason or "stopped")
    # Run final frozen evaluation unless halted by numerical/checkpoint corruption
    final_eval = None
    mem_probe = None
    if stop_reason is None or not stop_reason.startswith("numerical"):
        try:
            final_eval = _run_periodic_eval()
            mem_probe = probe_vizdoom_temporal_memory(model, cfg, suite, device=device)
        except Exception as exc:
            error_log.append(f"final_eval_error: {exc}")

    final_sha = _save_snapshot("final", final_status)
    plot_path = plot_extended_curves(
        train_csv, eval_csv, hw_csv, out_dir / "extended_learning_curves.png",
    )

    final_summary = {
        "status": final_status,
        "global_step": global_step,
        "update_idx": update_idx,
        "episodes_total": episodes_total,
        "episode_accounting": acct.summary(),
        "elapsed_s": round(_total_elapsed(), 2),
        "latest_checkpoint": latest_ckpt.as_posix(),
        "latest_sha256": final_sha,
        "best_dev_checkpoint": best_dev_ckpt.as_posix() if best_dev_ckpt.is_file() else None,
        "final_eval": final_eval,
        "temporal_memory_probe": mem_probe,
        "curve_plot": plot_path.as_posix() if plot_path else None,
        "error_log": error_log,
    }
    _atomic_write_json(out_dir / "final_summary.json", final_summary)
    print(f"[Runner] Finished with status={final_status}, steps={global_step}, episodes={episodes_total}", flush=True)
    return final_summary


def generate_consolidated_report(output_dir: str | Path = "training/experiments/extended_vizdoom") -> Path:
    """Write ``EXPERIMENT_REPORT.md`` purely from measured JSON/CSV files."""
    out_dir = Path(output_dir)
    base_json = out_dir / "baseline_evaluation.json"
    fin_json = out_dir / "final_summary.json"
    hw_csv = out_dir / "hardware_log.csv"
    eval_csv = out_dir / "eval_history.csv"
    train_csv = out_dir / "training_log.csv"

    base = json.loads(base_json.read_text(encoding="utf-8")) if base_json.is_file() else {}
    fin = json.loads(fin_json.read_text(encoding="utf-8")) if fin_json.is_file() else {}
    hw_rows = list(csv.DictReader(hw_csv.open("r", encoding="utf-8"))) if hw_csv.is_file() else []
    eval_rows = list(csv.DictReader(eval_csv.open("r", encoding="utf-8"))) if eval_csv.is_file() else []
    train_rows = list(csv.DictReader(train_csv.open("r", encoding="utf-8"))) if train_csv.is_file() else []

    lines: list[str] = [
        "# MNEMOS — Extended ViZDoom Experimental Research Report",
        "",
        "## 1. Execution Summary",
        f"- **Status:** `{fin.get('status', 'unknown')}`",
        f"- **Total Environment Steps:** `{fin.get('global_step', 0):,}`",
        f"- **Completed Episodes:** `{fin.get('episodes_total', 0):,}`",
        f"- **Elapsed Wall Time:** `{fin.get('elapsed_s', 0.0):.2f}s`",
        f"- **Model Architecture:** `DoomPolicyNetwork` (`GRU`, `250,250` parameters, unchanged)",
        "",
        "## 2. Preserved Checkpoint Inventory",
        "| Path | Architecture | Size (bytes) | Verified | SHA-256 (prefix) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in base.get("preserved_checkpoint_inventory", []):
        lines.append(
            f"| `{c['path']}` | `{c['architecture']}` | {c['bytes']:,} | {c['verified']} | `{c['sha256'][:16]}` |"
        )

    lines.extend(["", "## 3. Baseline Evaluation (Frozen Checkpoints in Real ViZDoom)", "| Model | Split | Mode | Exit Rate | Shaped Return | Doors | Keys |", "| --- | --- | --- | --- | --- | --- | --- |"])
    for m_label, m_data in base.get("baselines", {}).items():
        for agg in m_data.get("aggregates", {}).values():
            lines.append(
                f"| `{m_label}` | `{agg['split']}` | `{agg['inference']}` | "
                f"{agg['overall_exit_rate']:.4f} ({agg['total_exits']}/{agg['total_episodes']}) | "
                f"{agg['mean_shaped_return']:.3f} | {agg['mean_doors_opened']:.2f} | {agg['mean_keys_collected']:.2f} |"
            )

    if eval_rows:
        lines.extend(["", "## 4. Extended Experiment Evaluation Trajectory (Frozen Snapshots)", "| Step | Elapsed (s) | Split | Inference | Exit Rate | Return | Doors | Keys |", "| --- | --- | --- | --- | --- | --- | --- | --- |"])
        for r in eval_rows:
            lines.append(
                f"| {int(r['step']):,} | {float(r['elapsed_s']):.1f} | `{r['split']}` | `{r['inference']}` | "
                f"{float(r['overall_exit_rate']):.4f} | {float(r['mean_shaped_return']):.3f} | "
                f"{float(r['mean_doors_opened']):.2f} | {float(r['mean_keys_collected']):.2f} |"
            )

    fev = fin.get("final_eval") or {}
    if fev.get("scenarios"):
        lines.extend(["", "## 5. Final Per-Scenario ViZDoom Results (Sampled vs Deterministic & Failure Cases)", "| Scenario | Split | Category | Mode | Exits | Return | Doors | Keys | Cells |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for sc in fev["scenarios"]:
            lines.append(
                f"| `{sc['scenario']}` | `{sc['split']}` | `{sc['category']}` | `{sc['inference']}` | "
                f"{sc['exit_count']}/{sc['episodes']} ({sc['exit_rate']:.2f}) | "
                f"{sc['mean_shaped_return']:.2f} | {sc['mean_doors_opened']:.2f} | "
                f"{sc['mean_keys_collected']:.2f} | {sc['mean_unique_cells']:.1f} |"
            )

    probe = fin.get("temporal_memory_probe") or {}
    if probe:
        lines.extend(
            [
                "",
                "## 6. Temporal Memory Evidence in ViZDoom (`unseen_memory_fork_north` vs `_south`)",
                f"- North cue visibility trace (steps `0..9`): `{probe.get('north_vis_first_10')}`",
                f"- South cue visibility trace (steps `0..9`): `{probe.get('south_vis_first_10')}`",
                f"- GRU hidden L2 separation at step 0: `{probe.get('initial_l2_separation')}`",
                f"- GRU post-occlusion (steps >= 8, cue sealed by shutter) separation mean: `{probe.get('post_occlusion_mean_l2')}`, max: `{probe.get('post_occlusion_max_l2')}`",
            ]
        )

    if hw_rows:
        cpu_vals = [float(r["cpu_pct"]) for r in hw_rows]
        gpu_vals = [float(r["gpu_util_pct"]) for r in hw_rows]
        temp_vals = [float(r["gpu_temp_c"]) for r in hw_rows]
        ram_vals = [float(r["ram_used_mb"]) for r in hw_rows]
        rss_vals = [float(r["process_rss_mb"]) for r in hw_rows]
        vram_vals = [float(r["torch_peak_mb"]) for r in hw_rows]
        lines.extend(
            [
                "",
                "## 7. Hardware & Safety Measurements",
                f"- CPU utilization: mean `{sum(cpu_vals)/len(cpu_vals):.1f}%`, max `{max(cpu_vals):.1f}%`",
                f"- GPU utilization: mean `{sum(gpu_vals)/len(gpu_vals):.1f}%`, max `{max(gpu_vals):.1f}%`",
                f"- GPU temperature: mean `{sum(temp_vals)/len(temp_vals):.1f}C`, max `{max(temp_vals):.1f}C`",
                f"- System RAM used: `{min(ram_vals):.1f}–{max(ram_vals):.1f} MB` (process RSS `{max(rss_vals):.1f} MB`)",
                f"- PyTorch peak CUDA allocation: `{max(vram_vals):.1f} MB`",
                f"- Recorded errors/warnings: `{len(fin.get('error_log', []))}`",
            ]
        )

    if train_rows:
        lines.extend(
            [
                "",
                "## 8. Scope Boundaries & Honest Technical Limitations",
                "- All experiments used monster-free navigation, door, keycard, and occlusion-memory ViZDoom puzzles only.",
                "- **Official Tier 2 / Tier 3 maps have not been evaluated or mastered.** Held-out `unfamiliar` results above quantify zero-shot performance exclusively within our independent non-combat ViZDoom suite.",
                "- Deterministic thresholding `(logits > 0.0)` omits stochastic exploration and can remain sensitive to `USE` rising-edge boundary logits.",
            ]
        )

    rep_path = out_dir / "EXPERIMENT_REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep_path


def run_frozen_audit(
    *,
    audit_dir: str | Path = "training/experiments/stabilization_audit",
    device: str = "cpu",
    eval_seeds: tuple[int, ...] = (0, 1, 2),
    policy_seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Compare preserved frozen checkpoints in ViZDoom without modifying any weights or prior results."""
    out_dir = Path(audit_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = build_research_suite()
    cfg = TrainingConfig()

    # Verify EVERY .pt checkpoint across the experiments tree (phases 3-6 + extended_vizdoom)
    all_ckpts: list[dict[str, Any]] = []
    for p in sorted(Path("training/experiments").glob("**/*.pt")):
        verify_checkpoint(p)
        all_ckpts.append(
            {
                "path": p.as_posix(),
                "bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
                "verified": True,
            }
        )

    targets: list[tuple[str, str]] = [
        ("phase4_baseline", "training/experiments/phase4_noncombat_doom/weights/agent.pt"),
        ("extended_best_dev", "training/experiments/extended_vizdoom/checkpoints/best_dev.pt"),
        ("extended_step_32896", "training/experiments/extended_vizdoom/checkpoints/step_0032896.pt"),
        ("extended_latest_49152", "training/experiments/extended_vizdoom/checkpoints/latest.pt"),
    ]

    csv_path = out_dir / "frozen_audit_scenarios.csv"
    if csv_path.exists():
        csv_path.unlink()
    csv_fields = [
        "checkpoint",
        "scenario",
        "split",
        "category",
        "inference",
        "episodes",
        "exit_count",
        "timeout_count",
        "exit_rate",
        "mean_shaped_return",
        "mean_doors_started",
        "mean_doors_opened",
        "mean_door_bounces",
        "mean_keys_collected",
        "mean_use_presses",
        "mean_use_rising_edges",
        "mean_unique_cells",
        "all_finite",
    ]

    checkpoint_results: dict[str, Any] = {}
    for label, ckpt_rel in targets:
        ckpt_p = Path(ckpt_rel)
        if not ckpt_p.is_file():
            continue
        model = DoomPolicyNetwork(cfg.agent).to(device)
        load_checkpoint(ckpt_p, model, optimizer=None, device=device, verify=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        print(f"[Frozen Audit] Evaluating '{label}' ({ckpt_rel}) on {device} across 12 ViZDoom maps x {len(eval_seeds)} seeds...", flush=True)
        ev = evaluate_suite_split(
            model,
            cfg,
            suite,
            splits=("familiar", "dev", "unfamiliar"),
            device=device,
            seeds=eval_seeds,
            policy_seed=42,
            disable_combat_buttons=True,
        )
        mem = probe_vizdoom_temporal_memory(model, cfg, suite, device=device)

        checkpoint_results[label] = {
            "path": ckpt_rel,
            "sha256": _sha256_file(ckpt_p),
            **ev,
            "temporal_memory_probe": mem,
        }
        for row in ev["scenarios"]:
            _append_csv_row(
                csv_path,
                csv_fields,
                {"checkpoint": label, **{k: row[k] for k in csv_fields if k != "checkpoint"}},
            )

    # Reproducibility audit on peak checkpoint (extended_step_32896 if present else latest)
    repro_label = "extended_step_32896" if "extended_step_32896" in checkpoint_results else targets[-1][0]
    repro_ckpt = Path(checkpoint_results[repro_label]["path"])
    repro_model = DoomPolicyNetwork(cfg.agent).to(device)
    load_checkpoint(repro_ckpt, repro_model, optimizer=None, device=device, verify=True)
    repro_model.eval()

    # 1. Exact bitwise repeat on identical seed vs across different policy seeds
    repro_runs: dict[str, Any] = {}
    for ps in (policy_seeds[0], *policy_seeds):
        key = f"seed_{ps}" if f"seed_{ps}" not in repro_runs else f"seed_{ps}_repeat"
        repro_runs[key] = evaluate_suite_split(
            repro_model,
            cfg,
            suite,
            splits=("familiar", "dev", "unfamiliar"),
            device=device,
            seeds=eval_seeds,
            policy_seed=ps,
            disable_combat_buttons=True,
        )["aggregates"]

    # 2. CPU vs CUDA parity on frozen checkpoint (real ViZDoom door/key puzzle obs)
    cpu_cuda_parity: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        m_cpu = DoomPolicyNetwork(cfg.agent).to("cpu").eval()
        m_gpu = DoomPolicyNetwork(cfg.agent).to("cuda").eval()
        load_checkpoint(repro_ckpt, m_cpu, device="cpu", verify=True)
        load_checkpoint(repro_ckpt, m_gpu, device="cuda", verify=True)
        sp_check = suite["unseen_double_lock_sequence"]
        env = make_env(sp_check.wad_path, "MAP01", episode_ticks=200, render_buffers=False)
        try:
            obs, _ = env.reset(seed=0)
            h_c = h_g = None
            max_ldiff = max_hdiff = 0.0
            for _ in range(15):
                xc = preprocess_observation(obs, cfg.agent, "cpu")
                xg = preprocess_observation(obs, cfg.agent, "cuda")
                with torch.no_grad():
                    lc, _, h_c = m_cpu(xc, h_c)
                    lg, _, h_g = m_gpu(xg, h_g)
                max_ldiff = max(max_ldiff, float((lc - lg.cpu()).abs().max()))
                max_hdiff = max(max_hdiff, float((h_c - h_g.cpu()).abs().max()))
                act = _mask_combat_actions((lc > 0.0).numpy().astype(np.int8))
                obs, _, tm, tr, _ = env.step(act)
                if tm or tr:
                    break
            cpu_cuda_parity.update({"max_logit_diff": max_ldiff, "max_hidden_diff": max_hdiff})
        finally:
            env.close()

    summary = {
        "metadata": get_experiment_metadata(42),
        "eval_device": device,
        "eval_seeds": list(eval_seeds),
        "verified_checkpoint_count": len(all_ckpts),
        "verified_checkpoints": all_ckpts,
        "checkpoints": checkpoint_results,
        "reproducibility": {
            "target_checkpoint": repro_label,
            "policy_seed_runs": repro_runs,
            "cpu_cuda_parity": cpu_cuda_parity,
        },
    }
    _atomic_write_json(out_dir / "frozen_audit_summary.json", summary)
    print(f"[Frozen Audit] Completed. Verified {len(all_ckpts)} checkpoints; saved to {out_dir}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MNEMOS Extended ViZDoom Research Runner")
    parser.add_argument(
        "--mode",
        choices=("baseline", "train", "report", "full", "audit-frozen"),
        default="full",
    )
    parser.add_argument("--output-dir", default="training/experiments/extended_vizdoom")
    parser.add_argument(
        "--init-checkpoint",
        default="training/experiments/phase4_noncombat_doom/weights/agent.pt",
        help="Optional read-only checkpoint path (or 'none' for random init)",
    )
    parser.add_argument("--max-minutes", type=float, default=20.0)
    parser.add_argument("--steps", type=int, default=81_920)
    parser.add_argument("--eval-interval", type=int, default=16_384)
    parser.add_argument("--save-interval", type=int, default=4_096)
    parser.add_argument("--log-interval", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-gpu-temp", type=float, default=88.0)
    parser.add_argument("--max-ram-pct", type=float, default=92.0)
    parser.add_argument("--max-vram-mb", type=float, default=7600.0)
    args = parser.parse_args(argv)

    eval_seeds_tuple = tuple(int(s) for s in args.eval_seeds)
    limits = SafetyLimits(
        max_gpu_temp_c=args.max_gpu_temp,
        max_ram_pct=args.max_ram_pct,
        max_vram_mb=args.max_vram_mb,
    )

    if args.mode == "audit-frozen":
        run_frozen_audit(eval_seeds=eval_seeds_tuple, device=args.device)
        return 0

    if args.mode in ("baseline", "full") and not args.resume:
        run_baseline_evaluation(
            output_dir=args.output_dir,
            device=args.device,
            seeds=eval_seeds_tuple,
        )

    if args.mode in ("train", "full"):
        run_extended_research(
            output_dir=args.output_dir,
            init_checkpoint=None if args.init_checkpoint.lower() == "none" else args.init_checkpoint,
            max_minutes=args.max_minutes,
            total_steps=args.steps,
            eval_interval=args.eval_interval,
            save_interval=args.save_interval,
            log_interval=args.log_interval,
            eval_seeds=eval_seeds_tuple,
            seed=args.seed,
            device=args.device,
            resume=args.resume,
            safety_limits=limits,
        )

    if args.mode in ("report", "full"):
        generate_consolidated_report(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
