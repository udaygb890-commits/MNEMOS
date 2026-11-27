"""Phase 6 experimental runner: Memory Research and Reliability.

Executes four structured tasks outside DOOM combat/inference:
  1. Five-seed repeated ablation (GRU vs. parameter-matched Memoryless MLP)
  2. Independent delayed-symbol-recall benchmark across delays and distractors
  3. Neural memory hidden-state activation recording and headless PNG plots
  4. Checkpoint integrity checks, CSV/JSON metrics, and EXPERIMENT_SUMMARY.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from training.ablation import DoomMemorylessPolicyNetwork
from training.checkpoint import load_checkpoint, verify_checkpoint
from training.config import TrainingConfig
from training.memory_benchmark import (
    HELDOUT_SEQUENCES,
    TRAIN_SEQUENCES,
    SymbolRecallConfig,
    SymbolRecallGRU,
    evaluate_symbol_recall_grid,
    record_symbol_recall_activations,
    train_symbol_recall_model,
)
from training.phase5_experiments import evaluate_toy_puzzle, train_toy_puzzle_model
from training.seed import get_experiment_metadata, set_seed
from training.toy_puzzle_env import ToyPuzzleEnv
from training.viz import (
    plot_ablation_bars,
    plot_retention_curves,
    plot_symbol_hidden_heatmap,
    plot_toy_puzzle_heatmap,
)

ABLATION_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105)
EVAL_EPISODE_SEEDS: list[int] = [1000 + i for i in range(20)]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _stats(values: list[float]) -> dict[str, Any]:
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "values": [round(v, 4) for v in values],
    }


def verify_preserved_checkpoints(base_dir: Path = Path("training/experiments")) -> list[dict[str, Any]]:
    """Verify integrity of preserved Phase 3-5 checkpoints on disk."""
    ckpts = sorted(base_dir.glob("phase[345]*/**/*.pt"))
    records: list[dict[str, Any]] = []
    for path in ckpts:
        verify_checkpoint(path)
        records.append(
            {
                "path": path.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
                "verified": True,
            }
        )
    return records


def record_toy_puzzle_branch_traces(
    model: DoomPolicyNetwork,
    cfg: TrainingConfig,
    *,
    device: str = "cuda",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record a North-branch and South-branch trajectory on memory_branch_puzzle."""
    dev = torch.device(device)
    model.eval()
    env = ToyPuzzleEnv.from_preset("memory_branch_puzzle")

    chosen: dict[str, dict[str, Any]] = {}
    fallback: dict[str, dict[str, Any]] = {}

    try:
        for seed in range(1000, 1080):
            if "north" in chosen and "south" in chosen:
                break
            obs, _ = env.reset(seed=seed)
            branch_key = "north" if env._branch_sign < 0.0 else "south"
            if branch_key in chosen:
                continue

            hidden: torch.Tensor | None = None
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed)
            hidden_trace: list[np.ndarray] = []
            use_probs: list[float] = []
            cue_end_step: int | None = None
            door_open_step: int | None = None

            step_idx = 0
            while True:
                x = preprocess_observation(obs, cfg.agent, dev)
                with torch.no_grad():
                    logits, _, hidden = model(x, hidden)
                assert hidden is not None
                hidden_trace.append(hidden.squeeze(0).detach().cpu().numpy())
                probs = torch.sigmoid(logits)
                use_probs.append(float(probs[7].detach().cpu()))

                cue_visible_now = (
                    env._steps < env.cue_max_steps and env._px < env.cue_max_x
                )
                if not cue_visible_now and cue_end_step is None:
                    cue_end_step = step_idx
                if env._door_passable() and door_open_step is None:
                    door_open_step = step_idx

                act = torch.bernoulli(probs, generator=gen).cpu().numpy().astype(np.int8)
                obs, _, term, trunc, info = env.step(act)
                step_idx += 1
                if term or trunc:
                    trace_obj = {
                        "seed": seed,
                        "branch": branch_key,
                        "branch_sign": float(env._branch_sign),
                        "steps": step_idx,
                        "exit_reached": bool(info.get("exit_reached")),
                        "door_opened": bool(info.get("door_opened")),
                        "cue_end_step": cue_end_step,
                        "door_open_step": door_open_step,
                        "hidden": np.stack(hidden_trace, axis=0),
                        "use_probs": use_probs,
                    }
                    if branch_key not in fallback:
                        fallback[branch_key] = trace_obj
                    if trace_obj["exit_reached"]:
                        chosen[branch_key] = trace_obj
                    break
    finally:
        env.close()

    north_trace = chosen.get("north", fallback["north"])
    south_trace = chosen.get("south", fallback["south"])
    return north_trace, south_trace


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_task1_repeated_ablation(
    out_dir: Path,
    *,
    seeds: tuple[int, ...] = ABLATION_SEEDS,
    total_steps: int = 20_480,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run 5 independent seeds for both GRU and parameter-matched Memoryless MLP."""
    ablation_dir = out_dir / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    cfg = TrainingConfig()

    presets = ("memory_branch_puzzle", "heldout_long_memory_branch")
    individual_runs: list[dict[str, Any]] = []
    untrained_runs: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    trained_checkpoints: dict[str, list[dict[str, Any]]] = {"gru": [], "memoryless": []}

    for seed in seeds:
        set_seed(seed, deterministic=True)
        u_gru = DoomPolicyNetwork(cfg.agent).to(device)
        u_mem = DoomMemorylessPolicyNetwork(cfg.agent).to(device)
        for uk, umodel in (("gru", u_gru), ("memoryless", u_mem)):
            u_eval = {
                p: evaluate_toy_puzzle(
                    umodel, cfg, p, device, EVAL_EPISODE_SEEDS, stochastic=True, policy_seed=seed
                )
                for p in presets
            }
            untrained_runs.append({"model_kind": uk, "seed": seed, "eval": u_eval})

        for model_kind in ("gru", "memoryless"):
            run_name = f"{model_kind}_seed{seed}"
            print(f"[Task 1] Training {run_name} ({total_steps} steps on {device})...", flush=True)
            train_res = train_toy_puzzle_model(
                model_kind=model_kind,
                train_preset="memory_branch_puzzle",
                output_dir=ablation_dir,
                run_name=run_name,
                seed=seed,
                total_steps=total_steps,
                learning_rate=1.5e-3,
                entropy_coeff=0.005,
                device=device,
            )

            eval_res: dict[str, dict[str, Any]] = {}
            for preset in presets:
                samp = evaluate_toy_puzzle(
                    train_res["restored_model"],
                    cfg,
                    preset,
                    device,
                    EVAL_EPISODE_SEEDS,
                    stochastic=True,
                    policy_seed=seed,
                )
                det = evaluate_toy_puzzle(
                    train_res["restored_model"],
                    cfg,
                    preset,
                    device,
                    EVAL_EPISODE_SEEDS,
                    stochastic=False,
                )
                eval_res[preset] = {"sampled": samp, "deterministic": det}

                for inf_mode, metrics in (("sampled", samp), ("deterministic", det)):
                    csv_rows.append(
                        {
                            "model_kind": model_kind,
                            "seed": seed,
                            "parameter_count": train_res["parameter_count"],
                            "preset": preset,
                            "inference": inf_mode,
                            "episodes": metrics["episodes"],
                            "exit_rate": metrics["exit_rate"],
                            "door_open_rate": metrics["door_open_rate"],
                            "mean_return": metrics["mean_return"],
                            "mean_steps": metrics["mean_steps"],
                            "mean_use_edges": metrics["mean_use_edges"],
                            "all_finite": metrics["all_finite"],
                            "elapsed_s": train_res["elapsed_s"],
                            "checkpoint_sha256": train_res["checkpoint_sha256"],
                        }
                    )

            run_record = {
                "run_name": run_name,
                "model_kind": model_kind,
                "seed": seed,
                "parameter_count": train_res["parameter_count"],
                "elapsed_s": train_res["elapsed_s"],
                "checkpoint_path": Path(train_res["checkpoint_path"]).as_posix(),
                "checkpoint_bytes": train_res["checkpoint_bytes"],
                "checkpoint_sha256": train_res["checkpoint_sha256"],
                "last_update": train_res["last_update"],
                "gpu_memory": train_res["gpu_memory"],
                "eval": eval_res,
            }
            individual_runs.append(run_record)
            trained_checkpoints[model_kind].append(run_record)
            print(
                f"  -> done in {train_res['elapsed_s']}s | "
                f"seen exit={eval_res['memory_branch_puzzle']['sampled']['exit_rate']:.2f}, "
                f"ret={eval_res['memory_branch_puzzle']['sampled']['mean_return']:.2f} | "
                f"heldout exit={eval_res['heldout_long_memory_branch']['sampled']['exit_rate']:.2f}",
                flush=True,
            )

    _write_csv(
        out_dir / "phase6_ablation.csv",
        fieldnames=[
            "model_kind",
            "seed",
            "parameter_count",
            "preset",
            "inference",
            "episodes",
            "exit_rate",
            "door_open_rate",
            "mean_return",
            "mean_steps",
            "mean_use_edges",
            "all_finite",
            "elapsed_s",
            "checkpoint_sha256",
        ],
        rows=csv_rows,
    )

    aggregates: dict[str, Any] = {}
    parameter_counts: dict[str, int] = {}
    for model_kind in ("gru", "memoryless"):
        runs = trained_checkpoints[model_kind]
        parameter_counts[model_kind] = runs[0]["parameter_count"]
        aggregates[model_kind] = {
            "elapsed_s": _stats([float(r["elapsed_s"]) for r in runs]),
        }
        for preset in presets:
            aggregates[model_kind][preset] = {
                metric: _stats([float(r["eval"][preset]["sampled"][metric]) for r in runs])
                for metric in ("exit_rate", "mean_return", "door_open_rate", "mean_steps", "mean_use_edges")
            }
            aggregates[model_kind][preset]["deterministic_exit_rate"] = _stats(
                [float(r["eval"][preset]["deterministic"]["exit_rate"]) for r in runs]
            )
            aggregates[model_kind][preset]["deterministic_mean_return"] = _stats(
                [float(r["eval"][preset]["deterministic"]["mean_return"]) for r in runs]
            )

    untrained_agg: dict[str, Any] = {}
    for model_kind in ("gru", "memoryless"):
        uruns = [u for u in untrained_runs if u["model_kind"] == model_kind]
        untrained_agg[model_kind] = {
            preset: {
                metric: _stats([float(u["eval"][preset][metric]) for u in uruns])
                for metric in ("exit_rate", "mean_return", "door_open_rate")
            }
            for preset in presets
        }

    return {
        "seeds": list(seeds),
        "total_steps_per_run": total_steps,
        "eval_episodes_per_preset": len(EVAL_EPISODE_SEEDS),
        "hyperparameters": {
            "train_preset": "memory_branch_puzzle",
            "num_envs": 4,
            "rollout_steps": 64,
            "seq_len": 16,
            "batch_seqs": 8,
            "learning_rate": 1.5e-3,
            "ppo_epochs": 4,
            "entropy_coeff": 0.005,
        },
        "parameter_counts": parameter_counts,
        "aggregates": aggregates,
        "untrained_aggregates": untrained_agg,
        "individual_runs": individual_runs,
    }


def run_task2_symbol_recall(
    out_dir: Path,
    *,
    device: str = "cuda",
) -> tuple[dict[str, Any], list[dict[str, Any]], SymbolRecallGRU, SymbolRecallConfig]:
    """Train & evaluate delayed-symbol-recall models across delays and distractors."""
    sr_dir = out_dir / "symbol_recall"
    sr_dir.mkdir(parents=True, exist_ok=True)
    cfg = SymbolRecallConfig()

    print("[Task 2] Training SymbolRecallGRU & SymbolRecallMemorylessMLP...", flush=True)
    gru_res = train_symbol_recall_model(
        model_kind="gru",
        output_dir=sr_dir,
        run_name="symbol_recall_gru",
        cfg=cfg,
        device=device,
    )
    mem_res = train_symbol_recall_model(
        model_kind="memoryless",
        output_dir=sr_dir,
        run_name="symbol_recall_memoryless",
        cfg=cfg,
        device=device,
    )

    gru_rows = evaluate_symbol_recall_grid(
        gru_res["restored_model"],
        model_kind="gru",
        delays=cfg.eval_delays,
        distractor_probs=cfg.eval_distractor_probs,
        episodes_per_cell=cfg.eval_episodes,
        device=device,
    )
    mem_rows = evaluate_symbol_recall_grid(
        mem_res["restored_model"],
        model_kind="memoryless",
        delays=cfg.eval_delays,
        distractor_probs=cfg.eval_distractor_probs,
        episodes_per_cell=cfg.eval_episodes,
        device=device,
    )
    all_rows = gru_rows + mem_rows

    _write_csv(
        out_dir / "phase6_symbol_retention.csv",
        fieldnames=[
            "model_kind",
            "split",
            "distractor_prob",
            "delay",
            "episodes",
            "seq_accuracy",
            "seq_se",
            "symbol_accuracy",
            "slot1_accuracy",
            "slot2_accuracy",
            "slot3_accuracy",
            "slot4_accuracy",
            "mean_nll",
        ],
        rows=all_rows,
    )

    summary = {
        "config": asdict(cfg),
        "train_sequence_count": len(TRAIN_SEQUENCES),
        "heldout_sequence_count": len(HELDOUT_SEQUENCES),
        "sample_heldout_sequences": [list(s) for s in HELDOUT_SEQUENCES[:12]],
        "models": {
            kind: {k: v for k, v in res.items() if k != "restored_model"}
            for kind, res in (("gru", gru_res), ("memoryless", mem_res))
        },
        "retention_rows": all_rows,
    }
    return summary, all_rows, gru_res["restored_model"], cfg


def _build_experiment_summary_md(summary: dict[str, Any]) -> str:
    meta = summary["metadata"]
    t1 = summary["task1_ablation"]
    agg = t1["aggregates"]
    t2 = summary["task2_symbol_recall"]
    t3 = summary["task3_visualizations"]
    ckpts = summary["checkpoint_verification"]

    torch_ver = meta.get("torch") or meta.get("torch_version", "unknown")
    py_ver = meta.get("python") or meta.get("python_version", "unknown")
    gpu_name = meta.get("gpu_name", "CPU")

    lines: list[str] = [
        "# MNEMOS — Phase 6 Experimental Summary (Memory Research and Reliability)",
        "",
        "## Experimental Environment",
        f"- Device: `{meta.get('device', 'cuda')}` (`{gpu_name}`)",
        f"- PyTorch: `{torch_ver}` | Python: `{py_ver}` | Git: `{meta.get('git_commit', 'unknown')}`",
        "",
        "## Task 1 — Five-Seed Architecture Ablation (`memory_branch_puzzle`)",
        f"- Seeds: `{t1['seeds']}` | Steps per run: `{t1['total_steps_per_run']}` | Eval episodes/preset: `{t1['eval_episodes_per_preset']}`",
        f"- Parameter parity: `GRU = {t1['parameter_counts']['gru']:,}` vs `Memoryless MLP = {t1['parameter_counts']['memoryless']:,}`",
        "",
        "| Architecture | Preset | Inference | Exit Rate (mean +/- SD) | Return (mean +/- SD) | Door Open Rate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for kind in ("gru", "memoryless"):
        for preset in ("memory_branch_puzzle", "heldout_long_memory_branch"):
            s_exit = agg[kind][preset]["exit_rate"]
            s_ret = agg[kind][preset]["mean_return"]
            s_door = agg[kind][preset]["door_open_rate"]
            d_exit = agg[kind][preset]["deterministic_exit_rate"]
            d_ret = agg[kind][preset]["deterministic_mean_return"]
            lines.append(
                f"| `{kind}` | `{preset}` | sampled | "
                f"{s_exit['mean']:.4f} +/- {s_exit['std']:.4f} | "
                f"{s_ret['mean']:.4f} +/- {s_ret['std']:.4f} | "
                f"{s_door['mean']:.4f} +/- {s_door['std']:.4f} |"
            )
            lines.append(
                f"| `{kind}` | `{preset}` | deterministic | "
                f"{d_exit['mean']:.4f} +/- {d_exit['std']:.4f} | "
                f"{d_ret['mean']:.4f} +/- {d_ret['std']:.4f} | - |"
            )

    lines.extend(
        [
            "",
            "## Task 1 Individual Seed Results (Sampled Evaluation)",
            "| Model | Seed | Seen Exit | Seen Return | Held-Out Exit | Held-Out Return | Train Wall (s) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in t1["individual_runs"]:
        ev_s = r["eval"]["memory_branch_puzzle"]["sampled"]
        ev_h = r["eval"]["heldout_long_memory_branch"]["sampled"]
        lines.append(
            f"| `{r['model_kind']}` | {r['seed']} | {ev_s['exit_rate']:.2f} | {ev_s['mean_return']:.2f} | "
            f"{ev_h['exit_rate']:.2f} | {ev_h['mean_return']:.2f} | {r['elapsed_s']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Task 2 — Delayed-Symbol-Recall Benchmark (Held-Out 4-Cue Sequences)",
            f"- Train sequences: `{t2['train_sequence_count']}` | Reserved held-out sequences: `{t2['heldout_sequence_count']}` (total `1,296`)",
            f"- Parameter counts: `GRU = {t2['models']['gru']['parameter_count']:,}` vs `Memoryless MLP = {t2['models']['memoryless']['parameter_count']:,}`",
            "",
            "| Delay | GRU 0% Dist. (Held-Out Seq / Slot) | GRU 50% Dist. (Held-Out Seq / Slot) | GRU 100% Dist. (Held-Out Seq / Slot) | GRU 50% Dist. (Seen Seq) | Memoryless 0% Dist. (Held-Out Seq / Slot) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    rows = t2["retention_rows"]

    def _lookup(mkind: str, split: str, pd: float, d: int) -> dict[str, Any]:
        for r in rows:
            if (
                r["model_kind"] == mkind
                and r["split"] == split
                and abs(float(r["distractor_prob"]) - pd) < 1e-6
                and int(r["delay"]) == d
            ):
                return r
        raise KeyError((mkind, split, pd, d))

    for d in t2["config"]["eval_delays"]:
        g0 = _lookup("gru", "heldout", 0.0, d)
        g5 = _lookup("gru", "heldout", 0.5, d)
        g1 = _lookup("gru", "heldout", 1.0, d)
        g5_tr = _lookup("gru", "train", 0.5, d)
        m0 = _lookup("memoryless", "heldout", 0.0, d)
        lines.append(
            f"| {d} | {g0['seq_accuracy']:.4f} / {g0['symbol_accuracy']:.4f} | "
            f"{g5['seq_accuracy']:.4f} / {g5['symbol_accuracy']:.4f} | "
            f"{g1['seq_accuracy']:.4f} / {g1['symbol_accuracy']:.4f} | "
            f"{g5_tr['seq_accuracy']:.4f} | "
            f"{m0['seq_accuracy']:.4f} / {m0['symbol_accuracy']:.4f} |"
        )

    sr_stats = t3["symbol_activation_summary"]
    tp_stats = t3["toy_puzzle_activation_summary"]
    lines.extend(
        [
            "",
            "## Task 3 — Neural Memory Activation Analysis",
            f"- Symbol-recall probe (`seq {sr_stats['seq_a']}` vs `{sr_stats['seq_b']}`, delay={sr_stats['delay']}): "
            f"mean step delta cue=`{sr_stats['mean_cue_delta']}`, distractor=`{sr_stats['mean_distractor_delta']}`, "
            f"blank=`{sr_stats['mean_blank_delta']}`, query=`{sr_stats['query_delta']}`; predictions correct: `{sr_stats['correct_a']}` / `{sr_stats['correct_b']}`.",
            f"- DOOM-contract puzzle probe (`North seed={tp_stats['north_seed']}` vs `South seed={tp_stats['south_seed']}`): "
            f"shared-horizon L2 separation mean=`{tp_stats['mean_l2_separation']}`, max=`{tp_stats['max_l2_separation']}`.",
            "",
            "## Task 4 — Checkpoint Verification",
            f"- Preserved Phase 3-5 checkpoints verified: `{len(ckpts['preserved_phase3_to_5'])}`",
            f"- New Phase 6 checkpoints verified: `{len(ckpts['phase6_new'])}`",
        ]
    )
    return "\n".join(lines) + "\n"


def run_phase6_experiments(
    *,
    output_dir: str | Path = "training/experiments/phase6_research",
    device: str = "cuda",
    reuse_task1_summary: str | Path | None = None,
) -> dict[str, Any]:
    """Run Phase 6 tasks, verify all checkpoints, and write CSV/JSON/PNG/MD artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    preserved_ckpts = verify_preserved_checkpoints(Path("training/experiments"))

    if reuse_task1_summary is not None:
        prior = json.loads(Path(reuse_task1_summary).read_text(encoding="utf-8"))
        task1 = prior["task1_ablation"]
        for run in task1["individual_runs"]:
            verify_checkpoint(Path(run["checkpoint_path"]))
        print(f"[Task 1] Reused & verified {len(task1['individual_runs'])} trained checkpoints.", flush=True)
    else:
        task1 = run_task1_repeated_ablation(out_dir, device=device)

    task2, retention_rows, symbol_gru, _ = run_task2_symbol_recall(out_dir, device=device)

    print("[Task 3] Recording activations and rendering PNG visualizations...", flush=True)
    symbol_trace = record_symbol_recall_activations(symbol_gru, device=device)

    best_gru_run = max(
        [r for r in task1["individual_runs"] if r["model_kind"] == "gru"],
        key=lambda r: (
            r["eval"]["memory_branch_puzzle"]["sampled"]["exit_rate"],
            r["eval"]["memory_branch_puzzle"]["sampled"]["mean_return"],
        ),
    )
    train_cfg = TrainingConfig()
    best_gru = DoomPolicyNetwork(train_cfg.agent).to(device)
    load_checkpoint(best_gru_run["checkpoint_path"], best_gru, device=device, verify=True)
    north_trace, south_trace = record_toy_puzzle_branch_traces(best_gru, train_cfg, device=device)

    ablation_plot = plot_ablation_bars(task1, plots_dir / "ablation_comparison.png")
    retention_plot = plot_retention_curves(retention_rows, plots_dir / "memory_retention_curve.png")
    symbol_plot = plot_symbol_hidden_heatmap(symbol_trace, plots_dir / "symbol_gru_heatmap.png")
    puzzle_plot = plot_toy_puzzle_heatmap(north_trace, south_trace, plots_dir / "toy_puzzle_gru_heatmap.png")

    common_t = min(len(north_trace["hidden"]), len(south_trace["hidden"]))
    l2_sep = np.linalg.norm(
        north_trace["hidden"][:common_t] - south_trace["hidden"][:common_t],
        axis=1,
    )

    task3 = {
        "plots": {
            "ablation_comparison": ablation_plot.as_posix(),
            "memory_retention_curve": retention_plot.as_posix(),
            "symbol_gru_heatmap": symbol_plot.as_posix(),
            "toy_puzzle_gru_heatmap": puzzle_plot.as_posix(),
        },
        "symbol_activation_summary": {
            "seq_a": symbol_trace["seq_a"],
            "seq_b": symbol_trace["seq_b"],
            "pred_a": symbol_trace["pred_a"],
            "pred_b": symbol_trace["pred_b"],
            "correct_a": symbol_trace["correct_a"],
            "correct_b": symbol_trace["correct_b"],
            "delay": symbol_trace["delay"],
            "mean_cue_delta": symbol_trace["mean_cue_delta"],
            "mean_distractor_delta": symbol_trace["mean_distractor_delta"],
            "mean_blank_delta": symbol_trace["mean_blank_delta"],
            "query_delta": symbol_trace["query_delta"],
            "final_l2_seq_separation": round(float(symbol_trace["diff_norm"][-1]), 4),
        },
        "toy_puzzle_activation_summary": {
            "source_checkpoint": best_gru_run["checkpoint_path"],
            "north_seed": north_trace["seed"],
            "north_steps": north_trace["steps"],
            "north_exit_reached": north_trace["exit_reached"],
            "north_cue_end_step": north_trace["cue_end_step"],
            "north_door_open_step": north_trace["door_open_step"],
            "south_seed": south_trace["seed"],
            "south_steps": south_trace["steps"],
            "south_exit_reached": south_trace["exit_reached"],
            "south_cue_end_step": south_trace["cue_end_step"],
            "south_door_open_step": south_trace["door_open_step"],
            "mean_l2_separation": round(float(np.mean(l2_sep)), 4),
            "max_l2_separation": round(float(np.max(l2_sep)), 4),
        },
    }

    phase6_ckpts: list[dict[str, Any]] = []
    for ckpt_path in sorted(out_dir.glob("**/*.pt")):
        verify_checkpoint(ckpt_path)
        phase6_ckpts.append(
            {
                "path": ckpt_path.as_posix(),
                "bytes": ckpt_path.stat().st_size,
                "sha256": _sha256_file(ckpt_path),
                "verified": True,
            }
        )

    meta = get_experiment_metadata(ABLATION_SEEDS[0])
    meta["device"] = device
    summary: dict[str, Any] = {
        "metadata": meta,
        "task1_ablation": task1,
        "task2_symbol_recall": task2,
        "task3_visualizations": task3,
        "checkpoint_verification": {
            "preserved_phase3_to_5": preserved_ckpts,
            "phase6_new": phase6_ckpts,
        },
    }

    summary_json_path = out_dir / "phase6_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_md_path = out_dir / "EXPERIMENT_SUMMARY.md"
    summary_md_path.write_text(_build_experiment_summary_md(summary), encoding="utf-8")
    print(f"[Task 4] Saved Phase 6 summary & artifacts to {out_dir.as_posix()}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MNEMOS Phase 6 memory research suite")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="training/experiments/phase6_research")
    parser.add_argument("--reuse-task1", default=None)
    args = parser.parse_args()
    run_phase6_experiments(
        output_dir=args.output_dir,
        device=args.device,
        reuse_task1_summary=args.reuse_task1,
    )


if __name__ == "__main__":
    main()
