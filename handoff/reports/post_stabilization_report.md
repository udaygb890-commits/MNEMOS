# MNEMOS — Post-Stabilization Verification Report

## 1. Checkpoint Preservation & Integrity
- **Preserved checkpoints (`31` historical + `10` new = `41` total):** All stored checkpoints passed internal SHA-256 integrity verification without modifying prior logs or reports (weight binaries are excluded from this handoff archive).
- **Evaluated snapshots:** `post_stab best_dev` (step `0`, weight-identical to `phase4_baseline`) and `post_stab latest` (step `32,768`).

---

## 2. Bounded Post-Stabilization Training Run (`32,768` Steps on CUDA)
- **Scope:** Isolated non-combat `6`-map research run warm-started from `phase4_baseline`, with combat buttons `[6, 8]` masked out of policy log-probabilities and entropy alongside Dual-Clip `adv < 0` bounding, log-ratio clamping, and per-minibatch KL early stopping.
- **Duration (`<= 30 min` budget):**
  - Training (`32,768` steps, `256` updates + step-`0` & step-`32,768` 2-seed evals): **`22m 53s`** (`1,367.03s`).
  - Independent `3`-seed frozen evaluation on `post_stab_latest`: completed cleanly within total `~29.9m` combined window (`<= 30m`).
- **Numerical stability (`training/experiments/post_stabilization/training_log.csv`):**
  - `approx_kl` (min / mean / max across `64` logged intervals): `0.00118 / 0.00757 / 0.02412` (`all_finite = True`)
  - `grad_norm` (min / mean / max): `1.270 / 4.314 / 28.520`
  - `kl_early_stops`: `0`
  - `entropy`: `3.290` -> `1.065` (dropped to `0.900` by step `17,920`)
- **Episode accounting & rollout cutoffs:**
  - `completed_episodes = 74` (`completed_exits = 74`, `completed_timeouts = 0`)
  - `rollout_cutoffs = 256` (`100%` of `256` `128`-step rollouts truncated an incomplete episode)
  - `attempted_episodes = 330`
  - `completed_exit_rate = 1.0000` vs honest **`attempted_exit_rate = 0.2242`** (`rolling_attempted_exit_rate = 0.0000` once `episodes_total` stalled at `74` after step `28,160`).
- **Hardware utilization (`training/experiments/post_stabilization/hardware_log.csv`):**
  - CPU: mean `21.0%`, max `26.6%`
  - GPU: mean `22.6%`, max `48.0%`, temp mean `65.0C`, max `67.0C`
  - System RAM: `16,267.6–16,692.4 MB` (`process_rss` max `1,418.4 MB`), PyTorch peak CUDA allocation: `22.8 MB`, recorded errors: `0`

---

## 3. Frozen Checkpoint Evaluation Without Updates (`post_stab_latest` @ `32,768` vs Baseline)
Evaluated cleanly in `.eval()` with `requires_grad_(False)` across all `12` monster-free ViZDoom maps × `3` seeds `(0, 1, 2)` (`72` episodes per checkpoint).

### Familiar vs Independent Puzzle Splits (`3` Seeds / `72` Episodes Each)
| Checkpoint | Familiar (Det) | Familiar (Samp) | Independent `dev` (Det) | Independent `dev` (Samp) | Independent `unfamiliar` (Det) | Independent `unfamiliar` (Samp) |
| --- | --- | --- | --- | --- | --- | --- |
| `phase4_baseline` / `post_stab best_dev` (`step 0`) | `3/9` (`0.3333`) | `9/9` (`1.0000`) | `0/12` (`0.0000`) | `3/12` (`0.2500`) | `0/15` (`0.0000`) | `5/15` (`0.3333`) |
| `extended_step_32896` (pre-stab peak) | `3/9` (`0.3333`) | `9/9` (`1.0000`) | `0/12` (`0.0000`) | `5/12` (`0.4167`) | `0/15` (`0.0000`) | `8/15` (`0.5333`) |
| `extended_latest_49152` (pre-stab final) | `3/9` (`0.3333`) | `8/9` (`0.8889`) | `0/12` (`0.0000`) | `1/12` (`0.0833`) | `0/15` (`0.0000`) | `3/15` (`0.2000`) |
| **`post_stab_latest` (`step 32,768`)** | **`0/9` (`0.0000`)** | **`3/9` (`0.3333`)** | **`0/12` (`0.0000`)** | **`0/12` (`0.0000`)** | **`0/15` (`0.0000`)** | **`0/15` (`0.0000`)** |

Per-split behavioral metrics for `post_stab_latest` (`3` seeds):
- **Familiar (`3` maps):** sampled exits `3/9` (`3/3` on `familiar_corridor_exit`, `0/3` on `familiar_door_puzzle` & `familiar_key_door_puzzle`), `doors = 0.333`, `cells = 15.22`, deterministic `0/9` (even `familiar_corridor_exit` stalled at `use=125.0`, `edges=1.0`, `ret=0.70`).
- **Independent `dev` (`4` maps):** sampled exits `0/12`, `doors = 0.250`, **`cells = 48.41`**, `ret = 5.0500` (higher exploration cells and higher shaped return than baseline `4.1558`, `29.84` cells despite `0/12` exits!).
- **Independent `unfamiliar` (`5` maps):** sampled exits `0/15`, `doors = 0.134`, **`cells = 49.73`**, `ret = 5.6100` (all `5` deterministic scenarios latched `USE = 1` continuously, `edges = 1.0`).
- **Temporal memory probe (`unseen_memory_fork_north` vs `_south`):** `initial_l2 = 0.2447`, `peak_l2 = 4.428`, `post_occlusion_mean_l2 = 0.8108`, `post_occlusion_max_l2 = 3.944`.
- **CPU vs CUDA parity (`post_stab_latest`):** `max_logit_diff = 9.5367e-07`, `max_hidden_diff = 5.9232e-07`.

### Comparison Against Pre-Stabilization Baseline & Key Diagnostic
- **Numerical stability improved dramatically:** Over matched `~32.8k` horizons (`<= 32,896` vs `32,768`), mean `approx_kl` dropped `13.3×` (`0.10083` -> `0.00757`), peak `approx_kl` dropped `165×` (`3.97933` -> `0.02412`), mean `grad_norm` dropped `5.5×` (`23.734` -> `4.314`), and peak `grad_norm` dropped `5.4×` (`152.748` -> `28.520`), completely eliminating the `569,494` KL / `11.82M` gradient blow-up seen in the `49k` baseline.
- **Episode accounting eliminated silent cutoff masking:** `rollout_cutoffs = 256` exposed `256` incomplete episodes out of `330` total attempts (`attempted_exit_rate = 0.2242`), revealing the `0.0000` rolling completion rate hidden behind `train_exit_20 = 1.0`.
- **Why puzzle exit rate regressed under stabilized PPO (`0/27` independent sampled exits at `32,768`):**
  1. **Active-head entropy drop (`4.687 -> 3.290` at start, decaying to `1.065`):** Removing the `2` masked combat heads from `entropy` reduced total entropy bonus magnitude relative to fixed regularization weight, accelerating action-distribution collapse and loss of stochastic `USE` rising-edge toggling (`doors_opened` dropped from `0.932` to `0.134`).
  2. **128-step rollout-cutoff reward hacking:** Because `128`-step rollouts truncated episodes (`150–250` step caps) before timeouts accrued negative terminal reward, the policy maximized risk-free cell-exploration shaping (`mean_unique_cells` rose to `48.41` dev / `49.73` unfamiliar; shaped returns on memory corridors reached `9.20–10.10` with `0.00` doors and `0` exits) while completing fewer episodes (`74` vs `200`).

---

## 4. Repository Integrity, Git LFS & Submission Compliance
- **Boundary diff:** `0` official or submission files changed.
- **Submission weights:** Empty (`0` experimental weights transferred).
- **Git LFS & repo size:** LFS configured for trained weight extensions; tracked repo size `17.7 MB of 1.0 GB`.
- **Official validator (`validate.py --device cuda`):** **`PASSED with 2 warning(s)`** (exit `0`, `requirements.txt` empty, `DoomAgent` contract ok, init `2.9s`, `p50 = 3.2 ms`, `p99 = 5.2 ms`, GPU memory `+177 MB`; warnings are Windows-expected CPU-pinning and `/proc` RAM warnings).
