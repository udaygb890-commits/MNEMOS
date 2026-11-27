# MNEMOS — Independent Procedural Spatial Research Report

> **Scope Notice:** Non-combat procedural 3D ViZDoom puzzle evaluation only (`render_buffers=False`, combat disabled). These numbers do not represent official DevForge Track 1 competition scores.

## 1. Execution & Episode Accounting (`48,640` Steps, `0` Rollout Cutoffs)
- **Status / Wall Time:** Terminated cleanly at bounded `32`-minute experiment budget (`status = max_minutes_32.0`, `elapsed_s = 2782.25s` total including mid/final frozen sweeps; `1925.83s` training).
- **Episode Accounting:**
  - `completed_episodes = 233` (`completed_exits = 46`, `completed_timeouts = 187`)
  - **`rollout_cutoffs = 0`** (eliminated all artificial cutoff truncation across persistent episodes)
  - `attempted_exit_rate = completed_exit_rate = 0.1974` (`rolling_return = 1.1321`, `rolling_exit = 0.20`)
- **Numerical Stability (`95` intervals):**
  - `approx_kl`: `0.00048 – 0.01699` (mean `0.00460`), `kl_early_stops = 0`
  - `grad_norm`: `1.02 – 28.21` (mean `5.28`)
  - Policy `entropy` at final update: `3.7148` (cured post-stabilization entropy collapse)
- **Hardware Telemetry:** CPU mean `16.8%` (`max 29.8%`), GPU util mean `23.7%` (`max 48.0%`), GPU temp mean `62.1C` (`max 66.0C`), process RSS max `1416.4 MB`, PyTorch peak CUDA allocation `22.8 MB`.

## 2. Frozen `12`-Map × `3`-Seed (`72`-Episode) Evaluation (`spatial_48640`)
| Split | Inference | Exits / Ep | Exit Rate | Mean Shaped Return | Doors Opened | Keys Collected | Use Edges | Det USE Held All | Unique Cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `familiar` | `deterministic` | `3/9` | `0.3333` | `1.2933` | `0.000` | `0.333` | `0.0` | `0.0%` | `7.67` |
| `familiar` | `sampled` | **`7/9`** | **`0.7778`** | `5.6400` | `0.556` | `0.333` | `11.44` | `0.0%` | `14.56` |
| `dev` | `deterministic` | `0/12` | `0.0000` | `0.3750` | `0.000` | `0.250` | `0.0` | `0.0%` | `16.00` |
| `dev` | `sampled` | `3/12` | `0.2500` | `4.4750` | `0.667` | `0.167` | `25.67` | `0.0%` | `32.75` |
| `unfamiliar` | `deterministic` | `0/15` | `0.0000` | `0.0100` | `0.000` | `0.200` | `0.0` | `0.0%` | `18.40` |
| `unfamiliar` | `sampled` | `3/15` | `0.2000` | `5.8433` | `0.933` | `0.600` | `34.07` | `0.0%` | `41.07` |

## 3. Reward Integrity & Temporal Memory Evidence
- **Reward Integrity Recovery (`72` episodes):** `exit_count = 16`, `timeout_count = 56`, `min_exit_shaped_return = 3.78`, `mean_exit_shaped_return = 7.35`, `max_timeout_shaped_return = 7.75`, **`timeouts_exceeding_mean_exit_return = 1`** (down from `21/69` in `post_stab_latest`), and **`corr(shaped_return, exit_reached) = 0.6242`** (recovered from `0.0640`).
- **Temporal Memory Probe (`unseen_memory_fork_north` vs `_south`):** `initial_l2 = 0.2124`, `peak_l2 = 4.1045`, **`post_occlusion_mean_l2 = 1.3970`** (`~5×` stronger than `extended_32896`'s `0.2769`).
- **Remaining Gap:** While eliminating `USE=1` lock-in (`det_use_held_all_pct: 100% -> 0%`), deterministic `USE` converged to `USE=0` (`use_edges=0.0`), leaving deterministic door opening at `0%`, and sampled unseen exits (`20%`) trailed the earlier `extended_32896` peak (`53.33%`).
