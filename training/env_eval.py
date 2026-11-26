"""Phase 4: Official doom_env compatibility & isolated non-combat puzzle evaluation.

Validates preprocessing, agent lifecycle, reset behavior, checkpoint restoration,
numerical stability, CPU/CUDA parity, latency/VRAM budgets, and non-combat puzzle
solving against official ``doom_env`` environments.

All non-combat checkpoints and logs are written to caller-specified or temporary
directories so ``submission/weights/`` remains strictly untouched.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from doom_env import action_space, make_env, observation_space
from doom_env import limits as L
from submission import agent as agent_mod
from submission.agent import DoomAgent
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from tests.fixtures import fixture_wad
from training.checkpoint import load_checkpoint, save_checkpoint
from training.config import TrainingConfig
from training.logger import ExperimentLogger
from training.ppo import PPOTrainer
from training.profiling import gpu_memory_snapshot, measure_time, reset_gpu_stats
from training.rollout import RolloutBuffer
from training.seed import get_experiment_metadata, set_seed
from training.validation import validate_action, validate_observation

NON_COMBAT_FIXTURES: dict[str, str] = {
    "empty_room": "#####\n#P..#\n#####",
    "corridor_exit": "#######\n#P...E#\n#######",
    "door_puzzle": "##########\n#P..D...E#\n##########",
    "locked_no_key": "#######\n#P..B.E#\n#######",
    "key_door_puzzle": "############\n#P.r..R...E#\n############",
}


def get_noncombat_wad(name: str) -> str:
    """Return path to an official monster-free fixture WAD."""
    if name not in NON_COMBAT_FIXTURES:
        raise KeyError(f"unknown non-combat fixture {name!r}; expected one of {sorted(NON_COMBAT_FIXTURES)}")
    return fixture_wad(NON_COMBAT_FIXTURES[name])


def _instantiate_agent(weights_dir: Path | None, device: str) -> DoomAgent:
    """Instantiate DoomAgent using *weights_dir* (or random init if None/empty)."""
    orig_dir = agent_mod.WEIGHTS_DIR
    agent_mod.WEIGHTS_DIR = weights_dir if weights_dir is not None else Path("__nonexistent_weights__")
    try:
        return DoomAgent(observation_space(), action_space(), device)
    finally:
        agent_mod.WEIGHTS_DIR = orig_dir


class NonCombatProgressTracker:
    """Pure spatial exploration & puzzle progression shaping (zero combat logic)."""

    def __init__(self) -> None:
        self._visited: set[tuple[int, int]] = set()
        self._prev_keys: float = 0.0
        self._started_doors: set[int] = set()
        self._opened_doors: set[int] = set()
        self._prev_openings: np.ndarray | None = None

    def reset(self, priv: dict) -> None:
        self._visited = {(int(priv["x"] // 32), int(priv["y"] // 32))}
        self._prev_keys = float(np.sum(priv["keys"]))
        self._started_doors = set()
        self._opened_doors = set()
        self._prev_openings = self._door_openings(priv)

    @staticmethod
    def _door_openings(priv: dict) -> np.ndarray | None:
        floor = priv.get("sector_floor")
        ceil = priv.get("sector_ceiling")
        lock = priv.get("door_lock")
        if floor is None or ceil is None or lock is None:
            return None
        return np.where(lock >= 0, ceil - floor, 0.0)

    def step_reward(self, priv: dict, *, exit_reached: bool) -> float:
        reward = -0.01  # small step cost to encourage timely puzzle completion

        cell = (int(priv["x"] // 32), int(priv["y"] // 32))
        if cell not in self._visited:
            self._visited.add(cell)
            reward += 0.15

        curr_keys = float(np.sum(priv["keys"]))
        if curr_keys > self._prev_keys:
            reward += 1.5 * (curr_keys - self._prev_keys)
            self._prev_keys = curr_keys

        openings = self._door_openings(priv)
        if openings is not None and self._prev_openings is not None:
            lock = priv["door_lock"]
            door_ids = np.flatnonzero(lock >= 0)
            for sid in door_ids:
                sid_int = int(sid)
                if sid_int not in self._started_doors and openings[sid_int] > self._prev_openings[sid_int] + 0.5:
                    self._started_doors.add(sid_int)
                    reward += 1.5
                if sid_int not in self._opened_doors and openings[sid_int] >= 56.0:
                    self._opened_doors.add(sid_int)
                    reward += 1.5
                elif openings[sid_int] < self._prev_openings[sid_int] - 1.0:
                    # Penalize closing/bouncing a door already opening
                    reward -= 0.15
            self._prev_openings = openings.copy()

        if exit_reached:
            reward += 3.0
        return float(reward)


def evaluate_doom_env(
    fixture_name: str,
    *,
    weights_dir: Path | None = None,
    device: str = "cpu",
    seeds: tuple[int, ...] = (0, 1, 2),
    episode_ticks: int = 800,
    render_buffers: bool = True,
    validate_schemas: bool = True,
    stochastic: bool = False,
    policy_seed: int = 0,
) -> dict:
    """Evaluate DoomAgent on an official non-combat doom_env fixture."""
    wad = get_noncombat_wad(fixture_name)
    if device.startswith("cuda"):
        reset_gpu_stats()

    t_init0 = time.perf_counter()
    agent = _instantiate_agent(weights_dir, device)
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    gen = torch.Generator(device=device)
    gen.manual_seed(policy_seed)

    env = make_env(wad, "MAP01", episode_ticks=episode_ticks, render_buffers=render_buffers)
    act_latencies_ms: list[float] = []
    reset_latencies_ms: list[float] = []
    exits = 0
    total_keys = 0
    total_doors_opened = 0
    total_cells = 0
    returns: list[float] = []
    step_counts: list[int] = []
    schema_errors: list[str] = []
    all_finite = True

    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            if validate_schemas:
                if not env.observation_space.contains(obs):
                    schema_errors.append(f"seed {seed}: observation_space.contains failed on reset")
                schema_errors.extend(validate_observation(obs))

            t_rst0 = time.perf_counter()
            agent.reset()
            reset_latencies_ms.append((time.perf_counter() - t_rst0) * 1000.0)

            priv0 = env.privileged_state()
            visited = {(int(priv0["x"] // 32), int(priv0["y"] // 32))}
            lock = priv0.get("door_lock")
            door_ids = np.flatnonzero(lock >= 0) if lock is not None else np.array([], dtype=np.int64)
            opened_doors: set[int] = set()

            ep_ret = 0.0
            steps = 0
            while True:
                t_act0 = time.perf_counter()
                if not stochastic:
                    action = agent.act(obs)
                else:
                    x = preprocess_observation(obs, agent.config, agent.device)
                    with torch.no_grad():
                        logits, _, agent.hidden = agent.model(x, agent.hidden)
                    probs = torch.sigmoid(logits)
                    action = torch.bernoulli(probs, generator=gen).cpu().numpy().astype(np.int8)
                if device.startswith("cuda") and torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                act_latencies_ms.append((time.perf_counter() - t_act0) * 1000.0)

                if agent.hidden is not None and not torch.isfinite(agent.hidden).all():
                    all_finite = False

                if validate_schemas:
                    errs = validate_action(action)
                    if errs:
                        schema_errors.extend(errs)

                obs, rew, term, trunc, info = env.step(action)
                ep_ret += float(rew)
                steps += 1

                if validate_schemas and not (term or trunc):
                    if not env.observation_space.contains(obs):
                        schema_errors.append(f"seed {seed} step {steps}: observation_space.contains failed")
                    schema_errors.extend(validate_observation(obs))

                priv = env.privileged_state()
                visited.add((int(priv["x"] // 32), int(priv["y"] // 32)))
                if len(door_ids):
                    openings = priv["sector_ceiling"] - priv["sector_floor"]
                    for sid in door_ids:
                        if openings[int(sid)] >= 56.0:
                            opened_doors.add(int(sid))

                if term or trunc:
                    if info.get("exit_reached"):
                        exits += 1
                    total_keys += int(np.sum(priv["keys"]))
                    total_doors_opened += len(opened_doors)
                    total_cells += len(visited)
                    returns.append(ep_ret)
                    step_counts.append(steps)
                    break
    finally:
        env.close()

    sorted_lat = sorted(act_latencies_ms)
    n_lat = len(sorted_lat)
    p50_ms = sorted_lat[n_lat // 2] if n_lat else 0.0
    p99_ms = sorted_lat[min(n_lat - 1, int(n_lat * 0.99))] if n_lat else 0.0
    max_ms = sorted_lat[-1] if n_lat else 0.0
    first_ms = act_latencies_ms[0] if act_latencies_ms else 0.0

    return {
        "fixture": fixture_name,
        "device": device,
        "episodes": len(seeds),
        "exit_rate": exits / len(seeds),
        "mean_return": sum(returns) / len(returns),
        "mean_steps": sum(step_counts) / len(step_counts),
        "mean_keys": total_keys / len(seeds),
        "mean_doors_opened": total_doors_opened / len(seeds),
        "mean_unique_cells": total_cells / len(seeds),
        "init_ms": round(init_ms, 2),
        "max_reset_ms": round(max(reset_latencies_ms) if reset_latencies_ms else 0.0, 2),
        "first_act_ms": round(first_ms, 2),
        "p50_act_ms": round(p50_ms, 3),
        "p99_act_ms": round(p99_ms, 3),
        "max_act_ms": round(max_ms, 2),
        "all_finite": all_finite,
        "schema_error_count": len(schema_errors),
        "gpu_memory": gpu_memory_snapshot() if device.startswith("cuda") else {},
    }


def check_cpu_cuda_parity_on_doom_env(
    fixture_names: tuple[str, ...] = ("door_puzzle", "key_door_puzzle"),
    *,
    weights_dir: Path | None = None,
    steps_per_fixture: int = 10,
) -> dict:
    """Compare CPU vs CUDA preprocessing, hidden states, logits, and actions on real doom_env obs."""
    if not torch.cuda.is_available():
        return {"cuda_available": False}

    agent_cpu = _instantiate_agent(weights_dir, "cpu")
    agent_gpu = _instantiate_agent(weights_dir, "cuda")
    if weights_dir is None:
        agent_gpu.model.load_state_dict(agent_cpu.model.state_dict())
    agent_cpu.reset()
    agent_gpu.reset()

    max_pre_diff = 0.0
    max_logit_diff = 0.0
    max_val_diff = 0.0
    max_hidden_diff = 0.0
    action_mismatches = 0
    total_steps = 0

    for name in fixture_names:
        env = make_env(get_noncombat_wad(name), episode_ticks=400, render_buffers=True)
        try:
            obs, _ = env.reset(seed=0)
            agent_cpu.reset()
            agent_gpu.reset()
            for _ in range(steps_per_fixture):
                x_cpu = preprocess_observation(obs, agent_cpu.config, "cpu")
                x_gpu = preprocess_observation(obs, agent_gpu.config, "cuda")
                max_pre_diff = max(max_pre_diff, float((x_cpu - x_gpu.cpu()).abs().max()))

                with torch.no_grad():
                    l_cpu, v_cpu, agent_cpu.hidden = agent_cpu.model(x_cpu, agent_cpu.hidden)
                    l_gpu, v_gpu, agent_gpu.hidden = agent_gpu.model(x_gpu, agent_gpu.hidden)

                max_logit_diff = max(max_logit_diff, float((l_cpu - l_gpu.cpu()).abs().max()))
                max_val_diff = max(max_val_diff, float((v_cpu - v_gpu.cpu()).abs().max()))
                max_hidden_diff = max(
                    max_hidden_diff, float((agent_cpu.hidden - agent_gpu.hidden.cpu()).abs().max()),
                )

                act_cpu = (l_cpu > 0.0).cpu().numpy().astype(np.int8)
                act_gpu = (l_gpu > 0.0).cpu().numpy().astype(np.int8)
                if not np.array_equal(act_cpu, act_gpu):
                    action_mismatches += 1
                total_steps += 1

                obs, _, term, trunc, _ = env.step(act_cpu)
                if term or trunc:
                    break
        finally:
            env.close()

    return {
        "cuda_available": True,
        "total_steps": total_steps,
        "max_preprocess_diff": max_pre_diff,
        "max_logit_diff": max_logit_diff,
        "max_value_diff": max_val_diff,
        "max_hidden_diff": max_hidden_diff,
        "action_mismatches": action_mismatches,
    }


def run_noncombat_puzzle_experiment(
    *,
    output_dir: str | Path | None = None,
    seed: int = 42,
    total_steps: int = 6_144,
    rollout_steps: int = 128,
    seq_len: int = 16,
    batch_seqs: int = 4,
    learning_rate: float = 2e-3,
    ppo_epochs: int = 4,
    entropy_coeff: float = 0.01,
    device: str | None = None,
    train_episode_ticks: int = 320,
    episode_ticks: int = 600,
    eval_seeds: tuple[int, ...] = (0, 1, 2),
    train_fixtures: tuple[str, ...] = ("door_puzzle", "key_door_puzzle"),
    eval_fixtures: tuple[str, ...] = ("corridor_exit", "door_puzzle", "key_door_puzzle"),
) -> dict:
    """Train on official non-combat doom_env puzzle fixtures and evaluate restored DoomAgent.

    Uses one active ``doom_env`` instance at a time to avoid multi-instance
    ViZDoom IPC contention inside a single process on Windows.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    out_path = Path(output_dir) if output_dir is not None else Path(tempfile.mkdtemp(prefix="mnemos_p4_"))
    out_path.mkdir(parents=True, exist_ok=True)
    weights_dir = out_path / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = weights_dir / "agent.pt"

    set_seed(seed, deterministic=True)
    if device.startswith("cuda"):
        reset_gpu_stats()

    cfg = replace(
        TrainingConfig(),
        seed=seed,
        total_steps=total_steps,
        num_envs=1,
        rollout_steps=rollout_steps,
        learning_rate=learning_rate,
        ppo_epochs=ppo_epochs,
        entropy_coeff=entropy_coeff,
        episode_ticks=episode_ticks,
    )
    meta = get_experiment_metadata(seed)
    meta["experiment"] = "phase4_noncombat_doom_env_puzzles"
    meta["train_fixtures"] = list(train_fixtures)
    meta["device"] = device

    baseline_eval = {
        name: evaluate_doom_env(
            name, weights_dir=None, device=device, seeds=eval_seeds, episode_ticks=episode_ticks, render_buffers=True,
        )
        for name in eval_fixtures
    }
    baseline_sampled = {
        name: evaluate_doom_env(
            name,
            weights_dir=None,
            device=device,
            seeds=eval_seeds,
            episode_ticks=episode_ticks,
            render_buffers=True,
            stochastic=True,
            policy_seed=seed,
        )
        for name in eval_fixtures
    }

    model = DoomPolicyNetwork(cfg.agent).to(device)
    trainer = PPOTrainer(model, cfg, device=device)
    buffer = RolloutBuffer(
        num_steps=rollout_steps,
        num_envs=1,
        obs_dim=cfg.agent.sensor_input_dim,
        hidden_dim=cfg.agent.gru_hidden,
        action_dim=cfg.agent.num_actions,
    )

    cpu_gen = torch.Generator(device="cpu")
    cpu_gen.manual_seed(seed)

    completed_returns: list[float] = []
    completed_exits: list[float] = []
    history: list[dict] = []

    num_updates = max(1, total_steps // rollout_steps)
    updates_per_stage = max(1, num_updates // len(train_fixtures))
    global_step = 0
    update_idx = 0

    with measure_time() as timer, ExperimentLogger(out_path, "phase4_puzzle") as logger:
        logger.save_metadata(meta)

        for stage_idx, fixture_name in enumerate(train_fixtures):
            stage_updates = (
                num_updates - update_idx
                if stage_idx == len(train_fixtures) - 1
                else updates_per_stage
            )
            env = make_env(
                get_noncombat_wad(fixture_name),
                "MAP01",
                episode_ticks=train_episode_ticks,
                render_buffers=False,
            )
            tracker = NonCombatProgressTracker()
            try:
                obs, _ = env.reset(seed=seed + stage_idx)
                tracker.reset(env.privileged_state())
                hidden = torch.zeros((1, cfg.agent.gru_hidden), dtype=torch.float32, device=device)
                ep_ret = 0.0

                for _ in range(stage_updates):
                    update_idx += 1
                    buffer.reset()
                    for _ in range(rollout_steps):
                        x = preprocess_observation(obs, cfg.agent, device).unsqueeze(0)
                        act_t, logp_t, val_t, next_hidden = trainer.act_step(
                            x, hidden, deterministic=False,
                        )
                        act_np = act_t.squeeze(0).cpu().numpy().astype(np.int8)

                        nxt, _, term, trunc, info = env.step(act_np)
                        priv = env.privileged_state()
                        exit_reached = bool(info.get("exit_reached", False))
                        rew = tracker.step_reward(priv, exit_reached=exit_reached)
                        done = term or trunc
                        buffer.add(x, hidden, act_t, logp_t, [rew], [done], val_t)

                        ep_ret += rew
                        global_step += 1

                        if done:
                            completed_returns.append(ep_ret)
                            completed_exits.append(1.0 if exit_reached else 0.0)
                            ep_ret = 0.0
                            obs, _ = env.reset()
                            tracker.reset(env.privileged_state())
                            hidden = torch.zeros((1, cfg.agent.gru_hidden), dtype=torch.float32, device=device)
                        else:
                            obs = nxt
                            hidden = next_hidden

                    last_x = preprocess_observation(obs, cfg.agent, device).unsqueeze(0)
                    last_val = trainer.evaluate_value(last_x, hidden)
                    buffer.compute_gae(last_val, cfg.gamma, cfg.gae_lambda)

                    stats = trainer.update(
                        buffer, seq_len=seq_len, batch_seqs=batch_seqs, generator=cpu_gen,
                    )

                    recent_n = min(20, len(completed_returns))
                    row = {
                        "update": update_idx,
                        "step": global_step,
                        "fixture": fixture_name,
                        "train_return_20": round(sum(completed_returns[-recent_n:]) / recent_n, 4) if recent_n else 0.0,
                        "train_exit_20": round(sum(completed_exits[-recent_n:]) / recent_n, 4) if recent_n else 0.0,
                        **{k: round(v, 6) for k, v in stats.items()},
                    }
                    logger.log(row)
                    history.append(row)
            finally:
                env.close()

    digest = save_checkpoint(
        model,
        ckpt_path,
        optimizer=trainer.optimizer,
        metadata={"config": cfg, "train_fixtures": list(train_fixtures)},
    )

    # Verify load_checkpoint + DoomAgent on both device and cpu
    restored_model = DoomPolicyNetwork(cfg.agent).to(device)
    load_checkpoint(ckpt_path, restored_model, device=device, verify=True)

    restored_eval = {
        name: evaluate_doom_env(
            name, weights_dir=weights_dir, device=device, seeds=eval_seeds, episode_ticks=episode_ticks, render_buffers=True,
        )
        for name in eval_fixtures
    }
    restored_sampled = {
        name: evaluate_doom_env(
            name,
            weights_dir=weights_dir,
            device=device,
            seeds=eval_seeds,
            episode_ticks=episode_ticks,
            render_buffers=True,
            stochastic=True,
            policy_seed=seed,
        )
        for name in eval_fixtures
    }
    cpu_eval = {
        name: evaluate_doom_env(
            name, weights_dir=weights_dir, device="cpu", seeds=eval_seeds, episode_ticks=episode_ticks, render_buffers=True,
        )
        for name in eval_fixtures
    }
    parity = check_cpu_cuda_parity_on_doom_env(
        ("door_puzzle", "key_door_puzzle"), weights_dir=weights_dir, steps_per_fixture=10,
    )

    return {
        "device": device,
        "seed": seed,
        "steps": global_step,
        "elapsed_s": round(timer["elapsed_s"], 3),
        "baseline": baseline_eval,
        "baseline_sampled": baseline_sampled,
        "restored": restored_eval,
        "restored_sampled": restored_sampled,
        "restored_cpu": cpu_eval,
        "parity": parity,
        "checkpoint_sha256": digest,
        "checkpoint_path": str(ckpt_path),
        "csv_path": str(out_path / "phase4_puzzle.csv"),
        "meta_path": str(out_path / "phase4_puzzle_meta.json"),
        "last_update": history[-1],
        "limits": {
            "max_vram_mb": L.MAX_VRAM_MB,
            "agent_ms_per_step": L.AGENT_MS_PER_STEP,
            "first_act_timeout_s": L.FIRST_ACT_TIMEOUT_S,
            "act_timeout_s": L.ACT_TIMEOUT_S,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Phase 4 official doom_env non-combat verification")
    ap.add_argument("--steps", type=int, default=6_144)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args(argv)

    res = run_noncombat_puzzle_experiment(
        output_dir=args.output_dir,
        seed=args.seed,
        total_steps=args.steps,
        device=args.device,
    )
    print(f"Device: {res['device']} | Steps: {res['steps']} | Elapsed: {res['elapsed_s']}s")
    for name in res["baseline"]:
        print(f"Baseline-det [{name}]: {res['baseline'][name]}")
        print(f"Baseline-smp [{name}]: {res['baseline_sampled'][name]}")
        print(f"Restored-det [{name}]: {res['restored'][name]}")
        print(f"Restored-smp [{name}]: {res['restored_sampled'][name]}")
    print(f"Parity: {res['parity']}")
    print(f"Last update: {res['last_update']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
