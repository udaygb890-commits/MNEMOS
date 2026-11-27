"""Independent Spatial-Intelligence & Generalization Simulator Research (ViZDoom, monster-free).

Addresses all software/reward/horizon defects confirmed during auditing:
  1. Procedural non-violent 3D UDMF puzzle simulator (`proc_wads/`) isolated from
     competition maps (`maps/`), held-out `unfamiliar` scenarios, and `submission/`.
  2. Persistent cross-rollout episodes (`rollout_steps = 256`, `seq_len = 32`) with zero
     artificial `env.close()` cutoffs and genuine GAE bootstrapping across rollouts.
  3. Exit-dominant, anti-bounce-fixed, exploration-capped training reward hierarchy plus
     consecutive-USE-hold penalty to break deterministic USE-latch failure.
  4. Stabilized masked PPO (`target_kl=0.15`, `dual_clip=3.0`, `max_log_ratio=8.0`,
     calibrated `entropy_coeff=0.015`, `lr=3e-4`) and actual task-completion model selection.
  5. Reuses the verified 216-episode `behavioural_investigation` summary as baseline without
     repeating baseline sweeps.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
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
from training.behavioural_investigation import _evaluate_full_lifecycle, _load_frozen_model
from training.checkpoint import load_checkpoint, save_checkpoint, verify_checkpoint
from training.config import TrainingConfig
from training.env_eval import NonCombatProgressTracker
from training.extended_runner import (
    ACTIVE_NONCOMBAT_INDICES,
    COMBAT_BUTTON_INDICES,
    DoomResearchEnvSpec,
    EpisodeAccountingTracker,
    _append_csv_row,
    _atomic_write_json,
    _mask_combat_actions,
    _sha256_file,
    build_research_suite,
    probe_vizdoom_temporal_memory,
)
from training.hardware_monitor import HardwareMonitor, SafetyLimits
from training.ppo import PPOTrainer
from training.profiling import reset_gpu_stats
from training.rollout import RolloutBuffer
from training.seed import get_experiment_metadata, set_seed
from training.wad_builder import CustomDoomScenario, write_custom_wad


# Base templates strictly distinct in geometry from held-out `unfamiliar` (`unseen_*`) scenarios.
_PROC_TEMPLATES: tuple[tuple[str, str, int, int, str], ...] = (
    (
        "corridor_turn_door",
        "door",
        600,
        0,
        "#########\n"
        "#P...D..#\n"
        "######.##\n"
        "######E##\n"
        "#########",
    ),
    (
        "zigzag_two_doors",
        "multi_room",
        900,
        0,
        "###########\n"
        "#P..D....##\n"
        "###.###.###\n"
        "###.....D.#\n"
        "########.E#\n"
        "###########",
    ),
    (
        "south_key_alcove",
        "keycard",
        950,
        0,
        "###########\n"
        "#P...R...E#\n"
        "##..#######\n"
        "##r.#######\n"
        "###########",
    ),
    (
        "west_spawn_blue_turn",
        "keycard",
        1050,
        180,
        "###########\n"
        "#E..B..P..#\n"
        "#####.#####\n"
        "#####..b###\n"
        "###########",
    ),
    (
        "two_lock_corner",
        "keycard",
        1200,
        0,
        "###########\n"
        "#P.r..R...#\n"
        "#######.###\n"
        "#####b..###\n"
        "#####.B.E##\n"
        "###########",
    ),
    (
        "memory_branch_short_n",
        "memory",
        900,
        0,
        "###############\n"
        "#...TS.h###.E##\n"
        "#...TS#####.###\n"
        "#P..T..D......#\n"
        "#...TS#####.###\n"
        "#...TS..###...#\n"
        "###############",
    ),
    (
        "memory_branch_short_s",
        "memory",
        900,
        0,
        "###############\n"
        "#...TS..###...#\n"
        "#...TS#####.###\n"
        "#P..T..D......#\n"
        "#...TS#####.###\n"
        "#...TS.h###.E##\n"
        "###############",
    ),
)


def rotate_ascii_grid(grid: str, ccw_quarter_turns: int) -> str:
    """Rotate an ASCII UDMF grid counter-clockwise by k * 90 degrees."""
    k = ccw_quarter_turns % 4
    rows = [ln.rstrip() for ln in grid.strip("\n").splitlines()]
    w = max(len(r) for r in rows)
    arr = np.array([list(r.ljust(w, "#")) for r in rows])
    rot = np.rot90(arr, k=k)
    return "\n".join("".join(row) for row in rot)


def verify_grid_solvable(grid: str) -> bool:
    """BFS with key bitmask verification that P can legally reach E through matching locks."""
    rows = [ln.rstrip() for ln in grid.strip("\n").splitlines()]
    h = len(rows)
    w = max(len(r) for r in rows)
    rows = [r.ljust(w, "#") for r in rows]

    start: tuple[int, int] | None = None
    for r in range(h):
        for c in range(w):
            if rows[r][c] == "P":
                start = (r, c)
    if start is None:
        return False

    key_bit = {"r": 1, "b": 2, "y": 4}
    lock_need = {"R": 1, "B": 2, "Y": 4}
    blocked = {"#", "S"}

    seen: set[tuple[int, int, int]] = {(start[0], start[1], 0)}
    q: deque[tuple[int, int, int]] = deque([(start[0], start[1], 0)])
    while q:
        r, c, mask = q.popleft()
        ch = rows[r][c]
        if ch == "E":
            return True
        if ch in key_bit:
            mask |= key_bit[ch]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            nch = rows[nr][nc]
            if nch in blocked:
                continue
            if nch in lock_need and not (mask & lock_need[nch]):
                continue
            nxt_mask = mask | key_bit.get(nch, 0)
            st = (nr, nc, nxt_mask)
            if st not in seen:
                seen.add(st)
                q.append(st)
    return False


def build_procedural_training_suite(
    proc_wads_dir: str | Path = "training/experiments/proc_wads",
) -> list[DoomResearchEnvSpec]:
    """Generate isolated non-combat 3D procedural + dev training scenarios (zero unfamiliar leakage)."""
    out_dir = Path(proc_wads_dir)
    specs: list[DoomResearchEnvSpec] = []

    for base_name, cat, ticks, base_ang, base_grid in _PROC_TEMPLATES:
        # Use rotated views across 0/90/180/270 + slight spawn yaw perturbation for keycard/door templates
        rotations = (0, 1, 2, 3) if cat != "memory" else (0, 2)
        for k in rotations:
            rot_grid = rotate_ascii_grid(base_grid, k)
            if not verify_grid_solvable(rot_grid):
                raise RuntimeError(f"procedural grid {base_name}_r{k} is unsolvable")
            angle = (base_ang + 90 * k) % 360
            sc_name = f"proc_{base_name}_r{k}"
            sc = CustomDoomScenario(
                name=sc_name,
                split="proc_train",
                category=cat,
                episode_ticks=ticks,
                player_angle=angle,
                description=f"Procedural training map {base_name} rotated {90 * k} deg (non-combat).",
                grid=rot_grid,
            )
            wad_p = write_custom_wad(sc, out_dir)
            specs.append(
                DoomResearchEnvSpec(
                    name=sc_name,
                    split="proc_train",
                    category=cat,
                    wad_path=wad_p.as_posix(),
                    episode_ticks=ticks,
                    description=sc.description,
                )
            )

    # Reinforce core known dev/familiar interactive puzzles (never unfamiliar)
    base_suite = build_research_suite()
    for keep in (
        "familiar_door_puzzle",
        "familiar_key_door_puzzle",
        "dev_two_door_maze",
        "dev_keycard_vault",
        "dev_memory_corridor_north",
        "dev_memory_corridor_south",
    ):
        specs.append(base_suite[keep])
    return specs


class SpatialResearchTracker:
    """Exit-dominant, anti-bounce-fixed, exploration-capped training reward tracker.

    Directly fixes all reward defects identified during the behavioural investigation:
      - Exit reward (+12.0 + <=2.5 time bonus) dominates exploration (+2.70 cap).
      - Auto-closing doors after full opening never incur bounce penalties.
      - Consecutive USE holding (`use_now == 1 and prev_use == 1`) incurs -0.03 penalty
        to teach clean Doom rising-edge button pulsing even under deterministic inference.
      - True simulator timeouts incur -2.50 terminal penalty.
    """

    def __init__(self, *, max_explore_cells: int = 45) -> None:
        self.max_explore_cells = int(max_explore_cells)
        self._visited: set[tuple[int, int]] = set()
        self._rewarded_cells: int = 0
        self._prev_keys: float = 0.0
        self._started_doors: set[int] = set()
        self._opened_doors: set[int] = set()
        self._prev_openings: np.ndarray | None = None
        self._prev_use: int = 0

    def reset(self, priv: dict[str, Any]) -> None:
        self._visited = {(int(priv["x"] // 32), int(priv["y"] // 32))}
        self._rewarded_cells = 0
        self._prev_keys = float(np.sum(priv["keys"]))
        self._started_doors = set()
        self._opened_doors = set()
        self._prev_openings = NonCombatProgressTracker._door_openings(priv)
        self._prev_use = 0

    def step_reward(
        self,
        priv: dict[str, Any],
        *,
        use_now: int,
        exit_reached: bool,
        timeout_reached: bool,
        step_idx: int,
        episode_ticks: int,
    ) -> float:
        reward = -0.015  # clear urgency pressure

        # Penalize holding USE continuously across steps (only 0->1 rising edges actuate Doom doors)
        if int(use_now) == 1 and self._prev_use == 1:
            reward -= 0.03
        self._prev_use = int(use_now)

        # Capped unique-cell exploration bonus so empty wandering can never outweigh exit
        cell = (int(priv["x"] // 32), int(priv["y"] // 32))
        if cell not in self._visited:
            self._visited.add(cell)
            if self._rewarded_cells < self.max_explore_cells:
                self._rewarded_cells += 1
                reward += 0.06

        # Keycard progression
        curr_keys = float(np.sum(priv["keys"]))
        if curr_keys > self._prev_keys:
            reward += 2.5 * (curr_keys - self._prev_keys)
            self._prev_keys = curr_keys

        # Door & locked-door progression WITHOUT false auto-close bounce penalties
        openings = NonCombatProgressTracker._door_openings(priv)
        if openings is not None and self._prev_openings is not None:
            lock = priv["door_lock"]
            door_ids = np.flatnonzero(lock >= 0)
            for sid in door_ids:
                si = int(sid)
                is_locked = int(lock[si]) > 0
                if si not in self._started_doors and openings[si] > self._prev_openings[si] + 0.5:
                    self._started_doors.add(si)
                    reward += 1.2 if is_locked else 1.0
                if si not in self._opened_doors and openings[si] >= 56.0:
                    self._opened_doors.add(si)
                    reward += 2.5 if is_locked else 2.0
                elif (
                    si in self._started_doors
                    and si not in self._opened_doors
                    and openings[si] < self._prev_openings[si] - 1.0
                ):
                    # Penalize ONLY genuine mid-rise re-closing before full opening
                    reward -= 0.25
            self._prev_openings = openings.copy()

        if exit_reached:
            max_steps = max(1.0, episode_ticks / float(S.FRAME_SKIP))
            time_bonus = max(0.0, 1.0 - step_idx / max_steps)
            reward += 12.0 + 2.5 * time_bonus
        elif timeout_reached:
            reward -= 2.5

        return float(reward)


def run_spatial_research(
    *,
    output_dir: str | Path = "training/experiments/spatial_research",
    init_checkpoint: str | Path = "training/experiments/phase4_noncombat_doom/weights/agent.pt",
    baseline_summary_path: str | Path = "training/experiments/behavioural_investigation/investigation_summary.json",
    total_steps: int = 49_152,
    rollout_steps: int = 256,
    seq_len: int = 32,
    batch_seqs: int = 4,
    learning_rate: float = 4e-4,
    ppo_epochs: int = 4,
    entropy_coeff: float = 0.015,
    log_interval: int = 512,
    eval_interval: int = 24_576,
    save_interval: int = 8_192,
    seed: int = 42,
    eval_seeds: tuple[int, ...] = (0, 1, 2),
    device: str = "cuda",
    max_minutes: float = 32.0,
) -> dict[str, Any]:
    """Train spatial-generalization agent in headless procedural + dev 3D puzzles, then freeze-eval."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = Path("training/experiments/proc_wads")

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

    train_specs = build_procedural_training_suite(proc_dir)
    eval_suite = build_research_suite()

    init_p = Path(init_checkpoint)
    verify_checkpoint(init_p)
    model = DoomPolicyNetwork(cfg.agent).to(device)
    load_checkpoint(init_p, model, optimizer=None, device=device, verify=True)

    trainer = PPOTrainer(
        model,
        cfg,
        device=device,
        active_action_indices=ACTIVE_NONCOMBAT_INDICES,
        target_kl=0.15,
        dual_clip=3.0,
        max_log_ratio=8.0,
    )
    active_mask = torch.zeros(cfg.agent.num_actions, dtype=torch.float32, device=device)
    for idx in ACTIVE_NONCOMBAT_INDICES:
        active_mask[idx] = 1.0

    monitor = HardwareMonitor(limits=SafetyLimits())
    buffer = RolloutBuffer(
        num_steps=rollout_steps,
        num_envs=1,
        obs_dim=cfg.agent.sensor_input_dim,
        hidden_dim=cfg.agent.gru_hidden,
        action_dim=cfg.agent.num_actions,
    )
    cpu_gen = torch.Generator(device="cpu").manual_seed(seed)

    meta = get_experiment_metadata(seed)
    meta.update(
        {
            "experiment": "independent_spatial_generalization_research",
            "device": device,
            "total_steps": total_steps,
            "rollout_steps": rollout_steps,
            "seq_len": seq_len,
            "batch_seqs": batch_seqs,
            "learning_rate": learning_rate,
            "entropy_coeff": entropy_coeff,
            "target_kl": 0.15,
            "dual_clip": 3.0,
            "init_checkpoint": init_p.as_posix(),
            "train_scenarios_count": len(train_specs),
            "unfamiliar_excluded_from_training": True,
            "combat_disabled": True,
            "headless": True,
        }
    )
    _atomic_write_json(out_dir / "experiment_meta.json", meta)

    train_csv = out_dir / "training_log.csv"
    eval_csv = out_dir / "mid_eval_log.csv"
    hw_csv = out_dir / "hardware_log.csv"
    for p in (train_csv, eval_csv, hw_csv):
        if p.exists():
            p.unlink()

    train_fields = [
        "update",
        "step",
        "elapsed_s",
        "episodes_total",
        "completed_exits",
        "completed_timeouts",
        "rollout_cutoffs",
        "attempted_exit_rate_20",
        "completed_exit_rate_20",
        "train_return_20",
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "grad_norm",
        "kl_early_stops",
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
    eval_fields = [
        "step",
        "elapsed_s",
        "det_fam_dev_exit_rate",
        "samp_fam_dev_exit_rate",
        "combined_completion_score",
        "mean_doors_opened",
        "mean_bounces",
    ]

    best_score = -1.0
    best_ckpt = ckpt_dir / "best_completion.pt"
    latest_ckpt = ckpt_dir / "latest.pt"
    acct = EpisodeAccountingTracker(window=20)

    def _select_eval_fam_dev(step_now: int) -> None:
        nonlocal best_score
        was_training = model.training
        model.eval()
        fam_dev = [sp for sp in eval_suite.values() if sp.split in ("familiar", "dev")]
        recs: list[dict[str, Any]] = []
        dev_obj = torch.device(device)
        with torch.no_grad():
            for sp in fam_dev:
                for sto in (False, True):
                    g_eval = torch.Generator(device=dev_obj).manual_seed(seed)
                    e = make_env(sp.wad_path, "MAP01", episode_ticks=sp.episode_ticks, render_buffers=False)
                    try:
                        for es in (0, 1):
                            o, _ = e.reset(seed=es)
                            h = None
                            tr_eval = NonCombatProgressTracker()
                            tr_eval.reset(e.privileged_state())
                            lk = e.privileged_state().get("door_lock")
                            dids = np.flatnonzero(lk >= 0) if lk is not None else np.array([], dtype=np.int64)
                            opened_s: set[int] = set()
                            bounces = 0
                            prev_o = np.where(lk >= 0, e.privileged_state()["sector_ceiling"] - e.privileged_state()["sector_floor"], 0.0) if lk is not None else None
                            while True:
                                xt = preprocess_observation(o, cfg.agent, dev_obj)
                                lg, _, h = model(xt, h)
                                anp = (
                                    torch.bernoulli(torch.sigmoid(lg), generator=g_eval).cpu().numpy().astype(np.int8)
                                    if sto
                                    else (lg > 0.0).cpu().numpy().astype(np.int8)
                                )
                                anp = _mask_combat_actions(anp)
                                o, _, tm, trc, inf = e.step(anp)
                                pr = e.privileged_state()
                                if lk is not None and prev_o is not None:
                                    op = np.where(lk >= 0, pr["sector_ceiling"] - pr["sector_floor"], 0.0)
                                    for sid in dids:
                                        si = int(sid)
                                        if op[si] >= 56.0:
                                            opened_s.add(si)
                                        elif op[si] < prev_o[si] - 1.0 and si not in opened_s:
                                            bounces += 1
                                    prev_o = op.copy()
                                if tm or trc:
                                    recs.append({"sto": sto, "exit": int(bool(inf.get("exit_reached", False))), "doors": len(opened_s), "bounces": bounces})
                                    break
                    finally:
                        e.close()
        det_r = sum(r["exit"] for r in recs if not r["sto"]) / max(sum(1 for r in recs if not r["sto"]), 1)
        smp_r = sum(r["exit"] for r in recs if r["sto"]) / max(sum(1 for r in recs if r["sto"]), 1)
        # Model selection strictly via actual puzzle completion (both deterministic + sampled)
        score = 0.6 * smp_r + 0.4 * det_r
        _append_csv_row(
            eval_csv,
            eval_fields,
            {
                "step": step_now,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "det_fam_dev_exit_rate": round(det_r, 4),
                "samp_fam_dev_exit_rate": round(smp_r, 4),
                "combined_completion_score": round(score, 4),
                "mean_doors_opened": round(sum(r["doors"] for r in recs) / len(recs), 3),
                "mean_bounces": round(sum(r["bounces"] for r in recs) / len(recs), 3),
            },
        )
        print(f"[Mid-Eval @ step {step_now}] det_fam_dev={det_r:.4f} samp_fam_dev={smp_r:.4f} score={score:.4f}", flush=True)
        if score >= best_score:
            best_score = score
            save_checkpoint(model, best_ckpt, optimizer=None, metadata={"step": step_now, "score": score, "det": det_r, "samp": smp_r})
            verify_checkpoint(best_ckpt)
        if was_training:
            model.train()

    # Persistent episode state across rollouts -> zero artificial rollout cutoffs!
    sched_rng = np.random.default_rng(seed)
    ep_counter = 0

    def _open_next_episode() -> tuple[Any, DoomResearchEnvSpec, dict[str, Any], SpatialResearchTracker, torch.Tensor, float, int]:
        nonlocal ep_counter
        sp_next = train_specs[int(sched_rng.integers(0, len(train_specs)))]
        env_next = make_env(sp_next.wad_path, "MAP01", episode_ticks=sp_next.episode_ticks, render_buffers=False)
        obs_next, _ = env_next.reset(seed=seed + ep_counter)
        ep_counter += 1
        tr_next = SpatialResearchTracker()
        tr_next.reset(env_next.privileged_state())
        h_next = torch.zeros((1, cfg.agent.gru_hidden), dtype=torch.float32, device=device)
        return env_next, sp_next, obs_next, tr_next, h_next, 0.0, 0

    global_step = 0
    update_idx = 0
    last_eval = 0
    last_save = 0
    stop_reason: str | None = None

    env, sp, obs, tracker, hidden, ep_ret, ep_step = _open_next_episode()
    try:
        while global_step < total_steps:
            if (time.perf_counter() - t0) / 60.0 >= max_minutes:
                stop_reason = f"max_minutes_{max_minutes}"
                break

            buffer.reset()
            for _ in range(rollout_steps):
                x = preprocess_observation(obs, cfg.agent, device).unsqueeze(0)
                with torch.no_grad():
                    logits, val_t, next_hidden = model(x, hidden)
                    dist = Bernoulli(logits=logits)
                    act_t = dist.sample()
                    act_t[:, COMBAT_BUTTON_INDICES[0]] = 0.0
                    act_t[:, COMBAT_BUTTON_INDICES[1]] = 0.0
                    logp_t = (dist.log_prob(act_t) * active_mask.view(1, -1)).sum(dim=-1)

                act_np = act_t.squeeze(0).cpu().numpy().astype(np.int8)
                nxt, _, term, trunc, info = env.step(act_np)
                priv = env.privileged_state()
                exit_reached = bool(info.get("exit_reached", False))
                timeout_reached = bool(priv["timeout"] and not exit_reached)
                ep_step += 1
                rew = tracker.step_reward(
                    priv,
                    use_now=int(act_np[7]),
                    exit_reached=exit_reached,
                    timeout_reached=timeout_reached,
                    step_idx=ep_step,
                    episode_ticks=sp.episode_ticks,
                )
                done = term or trunc
                buffer.add(x, hidden, act_t, logp_t, [rew], [done], val_t.squeeze(-1))
                ep_ret += rew
                global_step += 1

                if done:
                    acct.record_completed(ep_ret, exit_reached=exit_reached)
                    env.close()
                    env, sp, obs, tracker, hidden, ep_ret, ep_step = _open_next_episode()
                else:
                    obs = nxt
                    hidden = next_hidden

            last_x = preprocess_observation(obs, cfg.agent, device).unsqueeze(0)
            last_val = trainer.evaluate_value(last_x, hidden)
            buffer.compute_gae(last_val, cfg.gamma, cfg.gae_lambda)
            stats = trainer.update(buffer, seq_len=seq_len, batch_seqs=batch_seqs, generator=cpu_gen)
            update_idx += 1

            el = round(time.perf_counter() - t0, 2)
            acct_sum = acct.summary()
            if global_step % log_interval == 0 or global_step >= total_steps:
                hw = monitor.sample()
                _append_csv_row(
                    train_csv,
                    train_fields,
                    {
                        "update": update_idx,
                        "step": global_step,
                        "elapsed_s": el,
                        "episodes_total": acct_sum["completed_episodes"],
                        "completed_exits": acct_sum["completed_exits"],
                        "completed_timeouts": acct_sum["completed_timeouts"],
                        "rollout_cutoffs": acct_sum["rollout_cutoffs"],
                        "attempted_exit_rate_20": acct_sum["rolling_attempted_exit_rate"],
                        "completed_exit_rate_20": acct_sum["rolling_completed_exit_rate"],
                        "train_return_20": acct_sum["rolling_return"],
                        **{k: round(v, 5) for k, v in stats.items()},
                        "kl_early_stops": int(trainer.last_update_diagnostics.get("kl_early_stops", 0.0)),
                    },
                )
                _append_csv_row(hw_csv, hw_fields, {"step": global_step, "elapsed_s": el, **hw})
                warn = monitor.check_safety(hw)
                if warn is not None:
                    stop_reason = f"safety_{warn}"
                    break

            if global_step - last_save >= save_interval:
                snap = ckpt_dir / f"step_{global_step:07d}.pt"
                save_checkpoint(model, snap, optimizer=trainer.optimizer, metadata={"global_step": global_step})
                verify_checkpoint(snap)
                last_save = global_step

            if global_step - last_eval >= eval_interval and global_step < total_steps:
                _select_eval_fam_dev(global_step)
                last_eval = global_step
    finally:
        env.close()

    # Final completion checkpoint selection + save latest.pt
    _select_eval_fam_dev(global_step)
    latest_sha = save_checkpoint(model, latest_ckpt, optimizer=trainer.optimizer, metadata={"global_step": global_step, "episodes": acct.completed_episodes})
    verify_checkpoint(latest_ckpt)

    # Frozen ViZDoom evaluation reusing the exact 72-episode protocol from behavioural_investigation
    frozen_targets: list[tuple[str, Path]] = [("spatial_latest", latest_ckpt)]
    if _sha256_file(best_ckpt) != latest_sha:
        frozen_targets.append(("spatial_best", best_ckpt))

    frozen_evals: dict[str, Any] = {}
    all_frozen_records: list[dict[str, Any]] = []
    for label, ckpt_path in frozen_targets:
        m_eval = _load_frozen_model(ckpt_path, cfg, device)
        recs = _evaluate_full_lifecycle(
            m_eval,
            cfg,
            eval_suite,
            checkpoint_label=label,
            device=device,
            seeds=eval_seeds,
            policy_seed=seed,
        )
        all_frozen_records.extend(recs)
        mem = probe_vizdoom_temporal_memory(m_eval, cfg, eval_suite, device=device)

        splits_summary: dict[str, Any] = {}
        for split_n in ("familiar", "dev", "unfamiliar"):
            for mode in ("deterministic", "sampled"):
                g = [r for r in recs if r["split"] == split_n and r["inference"] == mode]
                ex = sum(r["exit_reached"] for r in g)
                splits_summary[f"{split_n}_{mode}"] = {
                    "episodes": len(g),
                    "exits": ex,
                    "exit_rate": round(ex / max(len(g), 1), 4),
                    "mean_shaped_return": round(sum(r["shaped_return"] for r in g) / max(len(g), 1), 4),
                    "mean_doors_opened": round(sum(r["doors_opened"] for r in g) / max(len(g), 1), 3),
                    "mean_keys_collected": round(sum(r["keys_collected"] for r in g) / max(len(g), 1), 3),
                    "mean_door_bounces": round(sum(r["door_bounces"] for r in g) / max(len(g), 1), 3),
                    "mean_use_edges": round(sum(r["use_rising_edges"] for r in g) / max(len(g), 1), 2),
                    "det_use_held_all_pct": round(sum(r["use_held_all_steps"] for r in g) / max(len(g), 1), 3),
                    "mean_unique_cells": round(sum(r["unique_cells"] for r in g) / max(len(g), 1), 2),
                }

        ex_rows = [r for r in recs if r["exit_reached"] == 1]
        fail_rows = [r for r in recs if r["outcome"] == "timeout"]
        min_ex = min((r["shaped_return"] for r in ex_rows), default=0.0)
        mean_ex = sum(r["shaped_return"] for r in ex_rows) / max(len(ex_rows), 1)
        y_arr = np.array([r["exit_reached"] for r in recs], dtype=np.float64)
        ret_arr = np.array([r["shaped_return"] for r in recs], dtype=np.float64)
        corr = float(np.corrcoef(ret_arr, y_arr)[0, 1]) if np.std(y_arr) > 0 and np.std(ret_arr) > 0 else 0.0

        # Per-scenario detail cleanly formatted
        scen_rows: list[dict[str, Any]] = []
        for sp_n in eval_suite:
            for mode in ("deterministic", "sampled"):
                sg = [r for r in recs if r["scenario"] == sp_n and r["inference"] == mode]
                scen_rows.append(
                    {
                        "scenario": sp_n,
                        "split": sg[0]["split"],
                        "inference": mode,
                        "episodes": len(sg),
                        "exits": sum(r["exit_reached"] for r in sg),
                        "exit_rate": round(sum(r["exit_reached"] for r in sg) / len(sg), 4),
                        "mean_doors": round(sum(r["doors_opened"] for r in sg) / len(sg), 2),
                        "mean_keys": round(sum(r["keys_collected"] for r in sg) / len(sg), 2),
                        "mean_use_edges": round(sum(r["use_rising_edges"] for r in sg) / len(sg), 1),
                        "mean_shaped_return": round(sum(r["shaped_return"] for r in sg) / len(sg), 2),
                    }
                )

        frozen_evals[label] = {
            "checkpoint": ckpt_path.as_posix(),
            "sha256": _sha256_file(ckpt_path),
            "splits": splits_summary,
            "scenarios": scen_rows,
            "reward_integrity": {
                "exit_count": len(ex_rows),
                "timeout_count": len(fail_rows),
                "min_exit_shaped_return": round(min_ex, 4),
                "mean_exit_shaped_return": round(mean_ex, 4),
                "max_timeout_shaped_return": round(max((r["shaped_return"] for r in fail_rows), default=0.0), 4),
                "timeouts_exceeding_mean_exit_return": sum(1 for r in fail_rows if r["shaped_return"] > mean_ex) if ex_rows else 0,
                "corr_shaped_return_vs_exit": round(corr, 4),
            },
            "temporal_memory_probe": mem,
        }

    # Save raw evaluated episodes
    ep_csv = out_dir / "frozen_episodes.csv"
    with ep_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_frozen_records[0].keys()))
        w.writeheader()
        w.writerows(all_frozen_records)

    # Load existing 216-episode baseline directly without re-running it
    base_data = json.loads(Path(baseline_summary_path).read_text(encoding="utf-8"))
    baseline_comparison = {
        k: {
            "splits": v["splits"],
            "reward_integrity": v["reward_integrity"],
        }
        for k, v in base_data["checkpoints"].items()
    }

    summary = {
        "metadata": meta,
        "status": stop_reason or "completed",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "global_step": global_step,
        "episodes_total": acct.completed_episodes,
        "episode_accounting": acct.summary(),
        "rollout_cutoffs": acct.rollout_cutoffs,
        "best_completion_checkpoint": best_ckpt.as_posix(),
        "latest_checkpoint": latest_ckpt.as_posix(),
        "frozen_evaluations": frozen_evals,
        "baseline_216ep_comparison": baseline_comparison,
    }
    _atomic_write_json(out_dir / "spatial_research_summary.json", summary)
    print(f"[SpatialResearch] Complete in {summary['elapsed_s']}s -> {out_dir}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MNEMOS Independent Spatial Simulator Research")
    parser.add_argument("--output-dir", default="training/experiments/spatial_research")
    parser.add_argument("--steps", type=int, default=49_152)
    parser.add_argument("--max-minutes", type=float, default=32.0)
    parser.add_argument("--eval-interval", type=int, default=24_576)
    parser.add_argument("--save-interval", type=int, default=8_192)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    run_spatial_research(
        output_dir=args.output_dir,
        total_steps=args.steps,
        max_minutes=args.max_minutes,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        device=args.device,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
