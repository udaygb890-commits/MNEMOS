"""Reproducible non-combat toy navigation RL experiment & verification runner.

Demonstrates end-to-end learning improvement over an untrained baseline using
the Phase 2 foundation modules:
  - ``TrainingConfig`` & ``AgentConfig``
  - ``set_seed`` & ``get_experiment_metadata``
  - ``validate_observation`` & ``validate_action``
  - ``ExperimentLogger`` (CSV + metadata JSON)
  - ``save_checkpoint`` & ``load_checkpoint`` (with SHA-256 verification)
  - ``DoomAgent`` evaluation of the restored checkpoint
"""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from doom_env import action_space, observation_space
from submission import agent as agent_mod
from submission.agent import DoomAgent
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from training.checkpoint import load_checkpoint, save_checkpoint
from training.config import TrainingConfig
from training.logger import ExperimentLogger
from training.ppo import PPOTrainer
from training.profiling import gpu_memory_snapshot, measure_time, reset_gpu_stats
from training.rollout import RolloutBuffer
from training.seed import get_experiment_metadata, set_seed
from training.toy_env import ToyNavigationEnv
from training.validation import validate_action, validate_observation


def evaluate_policy(
    model: DoomPolicyNetwork,
    config: TrainingConfig,
    device: torch.device | str,
    seeds: list[int],
    *,
    episode_steps: int = 60,
    validate_schemas: bool = False,
) -> dict[str, float | bool]:
    """Deterministically evaluate *model* over *seeds* on ToyNavigationEnv."""
    dev = torch.device(device)
    model.eval()
    env = ToyNavigationEnv(episode_steps=episode_steps)

    returns: list[float] = []
    successes: list[float] = []
    lengths: list[int] = []
    all_finite = True

    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            if validate_schemas and validate_observation(obs):
                raise AssertionError(f"invalid obs on reset: {validate_observation(obs)}")
            hidden: torch.Tensor | None = None
            ep_ret = 0.0
            ep_len = 0
            reached = False

            while True:
                x = preprocess_observation(obs, config.agent, dev)
                with torch.no_grad():
                    logits, value, hidden = model(x, hidden)
                if not (torch.isfinite(logits).all() and torch.isfinite(value).all() and torch.isfinite(hidden).all()):
                    all_finite = False
                action = (logits > 0.0).cpu().numpy().astype(np.int8)
                if validate_schemas and validate_action(action):
                    raise AssertionError(f"invalid action: {validate_action(action)}")

                obs, reward, term, trunc, info = env.step(action)
                ep_ret += float(reward)
                ep_len += 1
                if term or trunc:
                    reached = bool(info.get("exit_reached", False))
                    break

            returns.append(ep_ret)
            successes.append(1.0 if reached else 0.0)
            lengths.append(ep_len)
    finally:
        env.close()

    return {
        "mean_return": sum(returns) / len(returns),
        "success_rate": sum(successes) / len(successes),
        "mean_steps": sum(lengths) / len(lengths),
        "all_finite": all_finite,
    }


def evaluate_doom_agent(
    weights_dir: Path,
    device: str,
    seeds: list[int],
    *,
    episode_steps: int = 60,
) -> dict[str, float]:
    """Evaluate the actual submission ``DoomAgent`` loaded from *weights_dir*."""
    orig_dir = agent_mod.WEIGHTS_DIR
    agent_mod.WEIGHTS_DIR = weights_dir
    try:
        doom_agent = DoomAgent(observation_space(), action_space(), device)
    finally:
        agent_mod.WEIGHTS_DIR = orig_dir

    env = ToyNavigationEnv(episode_steps=episode_steps)
    returns: list[float] = []
    successes: list[float] = []
    lengths: list[int] = []
    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            doom_agent.reset()
            ep_ret = 0.0
            ep_len = 0
            reached = False
            while True:
                action = doom_agent.act(obs)
                errs = validate_action(action)
                if errs:
                    raise AssertionError(f"DoomAgent invalid action: {errs}")
                obs, reward, term, trunc, info = env.step(action)
                ep_ret += float(reward)
                ep_len += 1
                if term or trunc:
                    reached = bool(info.get("exit_reached", False))
                    break
            returns.append(ep_ret)
            successes.append(1.0 if reached else 0.0)
            lengths.append(ep_len)
    finally:
        env.close()

    return {
        "mean_return": sum(returns) / len(returns),
        "success_rate": sum(successes) / len(successes),
        "mean_steps": sum(lengths) / len(lengths),
    }


def run_toy_experiment(
    *,
    output_dir: str | Path | None = None,
    seed: int = 42,
    total_steps: int = 16_384,
    num_envs: int = 4,
    rollout_steps: int = 64,
    seq_len: int = 16,
    batch_seqs: int = 8,
    learning_rate: float = 1e-3,
    ppo_epochs: int = 4,
    entropy_coeff: float = 0.02,
    device: str | None = None,
    eval_episodes: int = 20,
    episode_steps: int = 60,
    deterministic: bool = True,
) -> dict:
    """Run a reproducible PPO toy navigation experiment and return full metrics."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    out_path = Path(output_dir) if output_dir is not None else Path(tempfile.mkdtemp(prefix="mnemos_toy_"))
    out_path.mkdir(parents=True, exist_ok=True)
    weights_dir = out_path / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = weights_dir / "agent.pt"

    set_seed(seed, deterministic=deterministic)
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
    meta = get_experiment_metadata(seed)
    meta["experiment"] = "toy_navigation_ppo"
    meta["device"] = device
    meta["total_steps"] = total_steps
    meta["num_envs"] = num_envs

    eval_seeds = [10_000 + i for i in range(eval_episodes)]
    model = DoomPolicyNetwork(cfg.agent).to(device)
    trainer = PPOTrainer(model, cfg, device=device)
    buffer = RolloutBuffer(
        num_steps=rollout_steps,
        num_envs=num_envs,
        obs_dim=cfg.agent.sensor_input_dim,
        hidden_dim=cfg.agent.gru_hidden,
        action_dim=cfg.agent.num_actions,
    )

    baseline_eval = evaluate_policy(
        model, cfg, device, eval_seeds, episode_steps=episode_steps, validate_schemas=True,
    )

    envs = [ToyNavigationEnv(episode_steps=episode_steps) for _ in range(num_envs)]
    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(seed)

    completed_ep_returns: list[float] = []
    completed_ep_success: list[float] = []
    history: list[dict] = []

    try:
        with measure_time() as timer, ExperimentLogger(out_path, "toy_nav") as logger:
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
                            completed_ep_returns.append(ep_rets[i])
                            completed_ep_success.append(1.0 if info.get("exit_reached") else 0.0)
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

                recent_n = min(20, len(completed_ep_returns))
                mean_train_ret = (
                    sum(completed_ep_returns[-recent_n:]) / recent_n if recent_n else 0.0
                )
                mean_train_succ = (
                    sum(completed_ep_success[-recent_n:]) / recent_n if recent_n else 0.0
                )
                row = {
                    "update": update_idx,
                    "step": global_step,
                    "train_return_20": round(mean_train_ret, 4),
                    "train_success_20": round(mean_train_succ, 4),
                    **{k: round(v, 6) for k, v in stats.items()},
                }
                logger.log(row)
                history.append(row)
    finally:
        for e in envs:
            e.close()

    trained_eval = evaluate_policy(
        model, cfg, device, eval_seeds, episode_steps=episode_steps, validate_schemas=True,
    )

    digest = save_checkpoint(
        model,
        ckpt_path,
        optimizer=trainer.optimizer,
        metadata={
            "config": cfg,
            "baseline_return": baseline_eval["mean_return"],
            "trained_return": trained_eval["mean_return"],
            "trained_success_rate": trained_eval["success_rate"],
        },
    )

    restored_model = DoomPolicyNetwork(cfg.agent).to(device)
    load_checkpoint(ckpt_path, restored_model, device=device, verify=True)
    restored_eval = evaluate_policy(
        restored_model, cfg, device, eval_seeds, episode_steps=episode_steps, validate_schemas=False,
    )
    agent_eval = evaluate_doom_agent(
        weights_dir, device, eval_seeds, episode_steps=episode_steps,
    )

    return {
        "device": device,
        "seed": seed,
        "steps": global_step,
        "elapsed_s": round(timer["elapsed_s"], 3),
        "baseline": baseline_eval,
        "trained": trained_eval,
        "restored": restored_eval,
        "doom_agent_restored": agent_eval,
        "checkpoint_sha256": digest,
        "checkpoint_path": str(ckpt_path),
        "csv_path": str(out_path / "toy_nav.csv"),
        "meta_path": str(out_path / "toy_nav_meta.json"),
        "last_update": history[-1],
        "gpu_memory": gpu_memory_snapshot(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run non-combat toy navigation PPO smoke test")
    ap.add_argument("--steps", type=int, default=16_384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args(argv)

    res = run_toy_experiment(
        output_dir=args.output_dir,
        seed=args.seed,
        total_steps=args.steps,
        device=args.device,
    )
    print(f"Device: {res['device']} | Steps: {res['steps']} | Elapsed: {res['elapsed_s']}s")
    print(f"Baseline: {res['baseline']}")
    print(f"Trained:  {res['trained']}")
    print(f"Restored: {res['restored']}")
    print(f"Agent:    {res['doom_agent_restored']}")
    print(f"Last log: {res['last_update']}")
    print(f"GPU mem:  {res['gpu_memory']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
