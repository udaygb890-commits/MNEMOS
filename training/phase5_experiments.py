"""Phase 5 experimental verification runner:
  1. Sampled vs. deterministic inference analysis on independent toy puzzles
  2. GRU vs. memoryless network ablation on memory-dependent toy puzzles
  3. Held-out non-combat puzzle generalization evaluation
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from training.ablation import DoomMemorylessPolicyNetwork
from training.checkpoint import load_checkpoint, save_checkpoint, verify_checkpoint
from training.config import TrainingConfig
from training.logger import ExperimentLogger
from training.ppo import PPOTrainer
from training.profiling import gpu_memory_snapshot, measure_time, reset_gpu_stats
from training.rollout import RolloutBuffer
from training.seed import get_experiment_metadata, set_seed
from training.toy_puzzle_env import ToyPuzzleEnv


def evaluate_toy_puzzle(
    model: torch.nn.Module,
    config: TrainingConfig,
    preset: str,
    device: str,
    seeds: list[int],
    *,
    stochastic: bool,
    policy_seed: int = 0,
) -> dict[str, float | bool]:
    """Evaluate a recurrent or memoryless model on a ToyPuzzleEnv preset."""
    dev = torch.device(device)
    model.eval()
    env = ToyPuzzleEnv.from_preset(preset)
    gen = torch.Generator(device=dev)
    gen.manual_seed(policy_seed)

    returns: list[float] = []
    exits: list[float] = []
    doors_opened: list[float] = []
    keys_held: list[float] = []
    steps_list: list[int] = []
    use_edges: list[int] = []
    use_logits_at_door: list[float] = []
    all_finite = True

    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            hidden: torch.Tensor | None = None
            ep_ret = 0.0
            ep_steps = 0
            while True:
                x = preprocess_observation(obs, config.agent, dev)
                with torch.no_grad():
                    logits, value, hidden = model(x, hidden)
                if not (torch.isfinite(logits).all() and torch.isfinite(value).all() and torch.isfinite(hidden).all()):
                    all_finite = False

                # Track USE logit when facing door within interaction range
                r_dist = obs["rays"]["distance"]
                r_type = obs["rays"]["hit_type"]
                if int(r_type[0]) in (2, 3) and float(r_dist[0]) * 1024.0 <= 64.0:
                    use_logits_at_door.append(float(logits[7].detach().cpu()))

                if stochastic:
                    probs = torch.sigmoid(logits)
                    act_t = torch.bernoulli(probs, generator=gen)
                    act = act_t.cpu().numpy().astype(np.int8)
                else:
                    act = (logits > 0.0).cpu().numpy().astype(np.int8)

                obs, rew, term, trunc, info = env.step(act)
                ep_ret += float(rew)
                ep_steps += 1
                if term or trunc:
                    returns.append(ep_ret)
                    exits.append(1.0 if info.get("exit_reached") else 0.0)
                    doors_opened.append(1.0 if info.get("door_opened") else 0.0)
                    keys_held.append(1.0 if info.get("has_key") else 0.0)
                    steps_list.append(ep_steps)
                    use_edges.append(int(info.get("use_edge_triggers", 0)))
                    break
    finally:
        env.close()

    return {
        "preset": preset,
        "stochastic": stochastic,
        "episodes": len(seeds),
        "mean_return": round(sum(returns) / len(returns), 4),
        "exit_rate": round(sum(exits) / len(exits), 4),
        "door_open_rate": round(sum(doors_opened) / len(doors_opened), 4),
        "key_rate": round(sum(keys_held) / len(keys_held), 4),
        "mean_steps": round(sum(steps_list) / len(steps_list), 2),
        "mean_use_edges": round(sum(use_edges) / len(use_edges), 2),
        "mean_use_logit_at_door": (
            round(sum(use_logits_at_door) / len(use_logits_at_door), 4)
            if use_logits_at_door
            else None
        ),
        "all_finite": all_finite,
    }


def train_toy_puzzle_model(
    *,
    model_kind: str,
    train_preset: str,
    output_dir: Path,
    run_name: str,
    seed: int = 42,
    total_steps: int = 16_384,
    num_envs: int = 4,
    rollout_steps: int = 64,
    seq_len: int = 16,
    batch_seqs: int = 8,
    learning_rate: float = 1e-3,
    ppo_epochs: int = 4,
    entropy_coeff: float = 0.01,
    device: str = "cuda",
) -> dict:
    """Train either ``'gru'`` or ``'memoryless'`` policy on a ToyPuzzleEnv preset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = weights_dir / f"{run_name}.pt"

    set_seed(seed, deterministic=True)
    if device.startswith("cuda"):
        reset_gpu_stats()

    cfg = replace(
        TrainingConfig(),
        seed=seed,
        total_steps=total_steps,
        num_envs=num_envs,
        rollout_steps=rollout_steps,
        learning_rate=learning_rate,
        ppo_epochs=ppo_epochs,
        entropy_coeff=entropy_coeff,
    )

    if model_kind == "gru":
        model: torch.nn.Module = DoomPolicyNetwork(cfg.agent).to(device)
    elif model_kind == "memoryless":
        model = DoomMemorylessPolicyNetwork(cfg.agent).to(device)
    else:
        raise ValueError(f"unknown model_kind {model_kind!r}")

    trainer = PPOTrainer(model, cfg, device=device)  # type: ignore[arg-type]
    buffer = RolloutBuffer(
        num_steps=rollout_steps,
        num_envs=num_envs,
        obs_dim=cfg.agent.sensor_input_dim,
        hidden_dim=cfg.agent.gru_hidden,
        action_dim=cfg.agent.num_actions,
    )

    meta = get_experiment_metadata(seed)
    meta.update({
        "experiment": run_name,
        "model_kind": model_kind,
        "parameter_count": model.parameter_count(),  # type: ignore[operator]
        "train_preset": train_preset,
        "entropy_coeff": entropy_coeff,
        "total_steps": total_steps,
        "device": device,
    })

    envs = [ToyPuzzleEnv.from_preset(train_preset) for _ in range(num_envs)]
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(seed)

    completed_returns: list[float] = []
    completed_exits: list[float] = []
    history: list[dict] = []

    try:
        with measure_time() as timer, ExperimentLogger(output_dir, run_name) as logger:
            logger.save_metadata(meta)
            obs_list = [e.reset(seed=seed + i)[0] for i, e in enumerate(envs)]
            hidden = torch.zeros((num_envs, cfg.agent.gru_hidden), dtype=torch.float32, device=device)
            ep_rets = [0.0] * num_envs
            global_step = 0
            steps_per_update = num_envs * rollout_steps
            num_updates = max(1, total_steps // steps_per_update)

            for update_idx in range(1, num_updates + 1):
                buffer.reset()
                for _ in range(rollout_steps):
                    x = torch.stack(
                        [preprocess_observation(o, cfg.agent, "cpu") for o in obs_list], dim=0,
                    ).to(device)
                    act_t, logp_t, val_t, next_hidden = trainer.act_step(x, hidden, deterministic=False)
                    act_np = act_t.cpu().numpy().astype(np.int8)

                    rewards = []
                    dones = []
                    next_obs_list = []
                    for i, e in enumerate(envs):
                        nxt, rew, term, trunc, info = e.step(act_np[i])
                        done = term or trunc
                        rewards.append(rew)
                        dones.append(done)
                        ep_rets[i] += float(rew)
                        global_step += 1
                        if done:
                            completed_returns.append(ep_rets[i])
                            completed_exits.append(1.0 if info.get("exit_reached") else 0.0)
                            ep_rets[i] = 0.0
                            nxt, _ = e.reset()
                            next_hidden[i].zero_()
                        next_obs_list.append(nxt)

                    buffer.add(x, hidden, act_t, logp_t, rewards, dones, val_t)
                    obs_list = next_obs_list
                    hidden = next_hidden

                last_x = torch.stack(
                    [preprocess_observation(o, cfg.agent, "cpu") for o in obs_list], dim=0,
                ).to(device)
                last_val = trainer.evaluate_value(last_x, hidden)
                buffer.compute_gae(last_val, cfg.gamma, cfg.gae_lambda)

                stats = trainer.update(
                    buffer, seq_len=seq_len, batch_seqs=batch_seqs, generator=cpu_gen,
                )

                recent_n = min(20, len(completed_returns))
                row = {
                    "update": update_idx,
                    "step": global_step,
                    "train_return_20": round(sum(completed_returns[-recent_n:]) / recent_n, 4) if recent_n else 0.0,
                    "train_exit_20": round(sum(completed_exits[-recent_n:]) / recent_n, 4) if recent_n else 0.0,
                    **{k: round(v, 6) for k, v in stats.items()},
                }
                logger.log(row)
                history.append(row)
    finally:
        for e in envs:
            e.close()

    digest = save_checkpoint(
        model,
        ckpt_path,
        optimizer=trainer.optimizer,
        metadata={"config": cfg, "model_kind": model_kind, "train_preset": train_preset},
    )
    verify_checkpoint(ckpt_path)

    # Restore into fresh instance to verify serialization integrity
    fresh = DoomPolicyNetwork(cfg.agent).to(device) if model_kind == "gru" else DoomMemorylessPolicyNetwork(cfg.agent).to(device)
    load_checkpoint(ckpt_path, fresh, device=device, verify=True)

    return {
        "run_name": run_name,
        "model_kind": model_kind,
        "parameter_count": model.parameter_count(),  # type: ignore[operator]
        "train_preset": train_preset,
        "entropy_coeff": entropy_coeff,
        "steps": global_step,
        "elapsed_s": round(timer["elapsed_s"], 3),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "checkpoint_sha256": digest,
        "last_update": history[-1],
        "gpu_memory": gpu_memory_snapshot() if device.startswith("cuda") else {},
        "config": cfg,
        "restored_model": fresh,
    }


def run_phase5_experiments(
    *,
    output_dir: str | Path = "training/experiments/phase5_ablation",
    device: str | None = None,
    seed: int = 42,
    eval_episodes: int = 20,
) -> dict:
    """Execute Phase 5 sampled-vs-deterministic, GRU-vs-memoryless, and held-out evaluations."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    eval_seeds = [20_000 + i for i in range(eval_episodes)]
    cfg = TrainingConfig()

    # 1. Sampled vs. deterministic inference investigation on door_puzzle
    door_std = train_toy_puzzle_model(
        model_kind="gru",
        train_preset="door_puzzle",
        output_dir=out_path,
        run_name="gru_door_ent01",
        seed=seed,
        total_steps=16_384,
        entropy_coeff=0.01,
        device=device,
    )
    door_low_ent = train_toy_puzzle_model(
        model_kind="gru",
        train_preset="door_puzzle",
        output_dir=out_path,
        run_name="gru_door_ent0005",
        seed=seed,
        total_steps=20_480,
        entropy_coeff=0.0005,
        device=device,
    )

    door_eval_presets = ("door_puzzle", "heldout_shifted_door", "heldout_locked_key_door")
    inference_comparison = {}
    for label, run in (("ent_0.01", door_std), ("ent_0.0005", door_low_ent)):
        inference_comparison[label] = {
            preset: {
                "sampled": evaluate_toy_puzzle(
                    run["restored_model"], cfg, preset, device, eval_seeds, stochastic=True, policy_seed=seed,
                ),
                "deterministic": evaluate_toy_puzzle(
                    run["restored_model"], cfg, preset, device, eval_seeds, stochastic=False,
                ),
            }
            for preset in door_eval_presets
        }

    # 2. GRU vs. memoryless ablation on memory_branch_puzzle + held-out long memory
    set_seed(seed, deterministic=True)
    untrained_gru = DoomPolicyNetwork(cfg.agent).to(device)
    untrained_mem = DoomMemorylessPolicyNetwork(cfg.agent).to(device)

    ablation_gru = train_toy_puzzle_model(
        model_kind="gru",
        train_preset="memory_branch_puzzle",
        output_dir=out_path,
        run_name="ablation_gru_memory",
        seed=seed,
        total_steps=20_480,
        learning_rate=1.5e-3,
        entropy_coeff=0.005,
        device=device,
    )
    ablation_mem = train_toy_puzzle_model(
        model_kind="memoryless",
        train_preset="memory_branch_puzzle",
        output_dir=out_path,
        run_name="ablation_memoryless_mlp",
        seed=seed,
        total_steps=20_480,
        learning_rate=1.5e-3,
        entropy_coeff=0.005,
        device=device,
    )

    mem_eval_presets = ("memory_branch_puzzle", "heldout_long_memory_branch")
    ablation_results = {
        "untrained_gru": {
            p: evaluate_toy_puzzle(untrained_gru, cfg, p, device, eval_seeds, stochastic=True, policy_seed=seed)
            for p in mem_eval_presets
        },
        "untrained_memoryless": {
            p: evaluate_toy_puzzle(untrained_mem, cfg, p, device, eval_seeds, stochastic=True, policy_seed=seed)
            for p in mem_eval_presets
        },
        "trained_gru": {
            p: {
                "sampled": evaluate_toy_puzzle(
                    ablation_gru["restored_model"], cfg, p, device, eval_seeds, stochastic=True, policy_seed=seed,
                ),
                "deterministic": evaluate_toy_puzzle(
                    ablation_gru["restored_model"], cfg, p, device, eval_seeds, stochastic=False,
                ),
            }
            for p in mem_eval_presets
        },
        "trained_memoryless": {
            p: {
                "sampled": evaluate_toy_puzzle(
                    ablation_mem["restored_model"], cfg, p, device, eval_seeds, stochastic=True, policy_seed=seed,
                ),
                "deterministic": evaluate_toy_puzzle(
                    ablation_mem["restored_model"], cfg, p, device, eval_seeds, stochastic=False,
                ),
            }
            for p in mem_eval_presets
        },
    }

    def _strip_model(run: dict) -> dict:
        return {k: v for k, v in run.items() if k not in ("restored_model", "config")}

    summary = {
        "device": device,
        "seed": seed,
        "eval_episodes": eval_episodes,
        "door_runs": {
            "ent_0.01": _strip_model(door_std),
            "ent_0.0005": _strip_model(door_low_ent),
        },
        "inference_comparison": inference_comparison,
        "ablation_runs": {
            "gru": _strip_model(ablation_gru),
            "memoryless": _strip_model(ablation_mem),
        },
        "ablation_results": ablation_results,
    }
    (out_path / "phase5_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Phase 5 experimental verification")
    ap.add_argument("--output-dir", default="training/experiments/phase5_ablation")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-episodes", type=int, default=20)
    args = ap.parse_args(argv)

    summary = run_phase5_experiments(
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        eval_episodes=args.eval_episodes,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
