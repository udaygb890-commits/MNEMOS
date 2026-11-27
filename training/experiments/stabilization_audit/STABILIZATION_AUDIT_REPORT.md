# MNEMOS — Experiment Stabilization and Reliability Audit Report

## 1. Task 1 — Checkpoint Preservation & SHA-256 Verification
All `31` `.pt` checkpoints across [training/experiments](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments) (Phase 3, Phase 4, Phase 5, Phase 6, and the extended ViZDoom run) were verified via `verify_checkpoint` against their `.sha256` sidecars with zero overwrites to prior training logs, reports, or model weights (`verified_checkpoint_count = 31` in [frozen_audit_summary.json](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/stabilization_audit/frozen_audit_summary.json)).

Key audited checkpoints:
- `best_dev.pt`: [best_dev.pt](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/extended_vizdoom/checkpoints/best_dev.pt) (`3,018,057` bytes, SHA-256 `61d2a5f56bf312a00a0411a65692df4061dd1420c20330fbcb845571a7a67af9`, `verified = True`)
- `step_0032896.pt`: [step_0032896.pt](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/extended_vizdoom/checkpoints/step_0032896.pt) (`3,018,209` bytes, SHA-256 `d5b2bc992ac7e25e5210ab989701c83cc21918901ff80d064585b2f494dae0f3`, `verified = True`)
- `latest.pt`: [latest.pt](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/extended_vizdoom/checkpoints/latest.pt) (`3,016,093` bytes, SHA-256 `3ef633e0b06bea4f3c206c3cfe9244738c12c572820ce7583b97de5c9bbf859d`, `verified = True`)
- `phase4_baseline`: [agent.pt](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/phase4_noncombat_doom/weights/agent.pt) (`3,016,487` bytes, SHA-256 `3c209d63b1fc1a01a95f8c89a483a07bffca5116f1bbe23b1abc00774eebd369`, `verified = True`)
- Remaining `10` periodic `step_*.pt` checkpoints, `phase3_toy_nav`, `phase5_ablation` (`4` files), and `phase6_research` (`12` files): all `27` verified cleanly via SHA-256 sidecars.

---

## 2. Task 2 — Numerical Stability Audit & Regression Evidence

### Historical Anomalies Confirmed in [training_log.csv](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/extended_vizdoom/training_log.csv)
- **Step `40,064`:** `approx_kl = 80.7409`, `grad_norm = 13.91391`
- **Step `42,624`:** `approx_kl = 569,494.38169`, `grad_norm = 619.10048`, `policy_loss = 0.16163`
- **Step `43,136`:** `approx_kl = 7,614.73432`, `policy_loss = 8,413.57675`, `grad_norm = 11,819,363.1603`
- **Step `48,256`:** `approx_kl = 20,112.7302`, `policy_loss = 1,309.11422`, `grad_norm = 4,010,902.03069`
- **Associated policy collapse in [eval_history.csv](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/extended_vizdoom/eval_history.csv):** `unfamiliar` sampled exit rate dropped from `0.6000` (step `32,896`) to `0.2000` (step `49,152`), and `dev` sampled dropped from `0.5000` (step `16,512`) / `0.3750` (step `32,896`) to `0.1250` (step `49,152`).

### Root Causes Diagnosed
1. **Unmasked forced-zero combat action heads:** The runner zeroed buttons `[6, 8]` after policy sampling while `PPOTrainer.update` in [ppo.py](file:///c:/Users/Admin/DevForge/MNEMOS/training/ppo.py) summed `dist.log_prob(act_seq)` and `dist.entropy()` across all `9` heads, injecting systematic negative-action log-probability drift and spurious entropy gradient pressure into disabled combat logits.
2. **Unbounded negative-advantage `ratio` explosion in clipped PPO:** For `adv < 0` and `ratio > 1 + ppo_clip`, `torch.min(ratio * adv, clamp(ratio) * adv)` selects the *unclipped* `ratio * adv` term. Combined with `exp(new_logp - old_logp)` across multiple epochs, rare sequences produced massive `ratio` values, inflating `policy_loss`, `approx_kl`, and pre-clip `grad_norm` into `1e6–1e7`.
3. **No KL early stopping across epochs:** With `rollout_steps = 128` (`num_envs = 1`, `ppo_epochs = 4`), late-stage updates repeatedly over-stepped stale rollouts without halting on high `approx_kl`.

### Remediation & Non-Game Reproduction ([ppo.py](file:///c:/Users/Admin/DevForge/MNEMOS/training/ppo.py), [test_stabilization_audit.py](file:///c:/Users/Admin/DevForge/MNEMOS/tests/test_stabilization_audit.py))
- Added opt-in stability controls to `PPOTrainer` (defaulting to `None` so existing Phase 3–6 tests stay bit-identical, and enabled explicitly in [extended_runner.py](file:///c:/Users/Admin/DevForge/MNEMOS/training/extended_runner.py)): `active_action_indices=(0, 1, 2, 3, 4, 5, 7)`, `target_kl=0.20`, `dual_clip=3.0` (Dual-Clip PPO bound for `adv < 0`), `max_log_ratio=10.0`, and `last_update_diagnostics`.
- **Isolated synthetic reproduction (`lr=5e-2, ppo_epochs=6`, adversarial `adv < 0` + combat bias):**
  - Unstabilized `PPOTrainer`: `peak_kl = 71.2188`, `peak_grad = 443.4749`, `max_raw_log_ratio = 64.6742`
  - Stabilized `PPOTrainer`: `peak_kl = 1.9974`, `peak_grad = 1.4668`, `early_stops = 1.0`, `max_raw_log_ratio = 4.6366`

---

## 3. Task 3 — Metric Integrity & Rollout Truncation Audit
- **Root cause:** Rotating `make_env()` per `128`-step rollout in [extended_runner.py](file:///c:/Users/Admin/DevForge/MNEMOS/training/extended_runner.py) destroyed in-progress ViZDoom episodes (`episode_ticks = 600–1,000`, i.e., `150–250` steps) without recording any incomplete attempt. In [training_log.csv](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/extended_vizdoom/training_log.csv), steps `20,608` through `23,680` (`7` consecutive intervals, `3,072` steps) stayed frozen at `episodes_total = 136`, `train_exit_20 = 1.0`, `train_return_20 = 12.8345`. Over `49,152` steps (`384` rollouts), only `297` episodes completed.
- **Fix:** Added `EpisodeAccountingTracker` in [extended_runner.py](file:///c:/Users/Admin/DevForge/MNEMOS/training/extended_runner.py) distinguishing `completed_exits`, `completed_timeouts`, and `rollout_cutoffs`, alongside `completed_exit_rate` vs `attempted_exit_rate`. Verified in [test_stabilization_audit.py](file:///c:/Users/Admin/DevForge/MNEMOS/tests/test_stabilization_audit.py) both unit-level (`1` exit + `9` cutoffs -> `completed_exit_rate=1.0`, `attempted_exit_rate=0.10`) and end-to-end on ViZDoom (`32`-step horizon records `rollout_cutoffs >= 1`).

---

## 4. Task 4 — Frozen ViZDoom Evaluation (No Weight Updates)
Evaluated across all `12` monster-free ViZDoom scenarios × `3` environment seeds `(0, 1, 2)` (`36` deterministic + `36` sampled episodes per checkpoint = `288` baseline episodes + cross-seed reproducibility sweeps) on CUDA; recorded in [frozen_audit_summary.json](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/stabilization_audit/frozen_audit_summary.json) and [frozen_audit_scenarios.csv](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/stabilization_audit/frozen_audit_scenarios.csv).

### Aggregate Completion Rates (Exit Rate & Exits / Episodes)
| Checkpoint | `familiar` (Det) | `familiar` (Samp) | `dev` (Det) | `dev` (Samp) | `unfamiliar` (Det) | `unfamiliar` (Samp) | Total (Samp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `phase4_baseline` | `0.3333` (`3/9`) | `1.0000` (`9/9`) | `0.0000` (`0/12`) | `0.2500` (`3/12`) | `0.0000` (`0/15`) | `0.3333` (`5/15`) | `17/36` (`47.22%`) |
| `extended_best_dev` | `0.3333` (`3/9`) | `1.0000` (`9/9`) | `0.0000` (`0/12`) | `0.3333` (`4/12`) | `0.0000` (`0/15`) | `0.4667` (`7/15`) | `20/36` (`55.56%`) |
| `extended_step_32896` | `0.3333` (`3/9`) | `1.0000` (`9/9`) | `0.0000` (`0/12`) | **`0.4167` (`5/12`)** | `0.0000` (`0/15`) | **`0.5333` (`8/15`)** | **`22/36` (`61.11%`)** |
| `extended_latest_49152` | `0.3333` (`3/9`) | `0.8889` (`8/9`) | `0.0000` (`0/12`) | `0.0833` (`1/12`) | `0.0000` (`0/15`) | `0.2000` (`3/15`) | `12/36` (`33.33%`) |

### Root Cause of `0%` Deterministic Door Puzzle Completion & Door-Bounce Diagnostics
Aggregated across all `36` episodes per checkpoint in [frozen_audit_scenarios.csv](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/stabilization_audit/frozen_audit_scenarios.csv):
- **Deterministic `USE` rising-edge failure:** In Doom (`+use`), doors activate only on a button rising edge near the linedef. Every deterministic failure had `avg_doors = 0.0` for one of two opposite logit-threshold lock-ins:
  - `phase4_baseline`: `avg_use = 226.08`, `avg_edges = 1.0` (held `USE = 1` continuously from step 0 across every episode, never creating a new rising edge near doors)
  - `extended_best_dev`: `avg_use = 0.0`, `avg_edges = 0.0` (logit stayed `< 0`; never pressed `USE`)
  - `extended_step_32896`: `avg_use = 226.17`, `avg_edges = 1.0` (held `USE = 1` continuously from step 0)
  - `extended_latest_49152`: `avg_use = 0.0`, `avg_edges = 0.0` (never pressed `USE`)
- **Sampled door-bouncing regression:** Stochastic sampling generated `avg_edges = 26.11–41.58` rising edges per episode, enabling door opening (`avg_doors = 0.889` at `best_dev`, `0.833` at `step_32896`) at the cost of repeated doorway bounces (`avg_bounces`: `4.75` baseline -> `5.084` `best_dev` -> `5.583` `step_32896` -> **`8.166`** `latest_49152`, peaking at `27.0` mean bounces on `unseen_multi_room_detour`).
- **Temporal memory (`unseen_memory_fork_north` vs `_south` paired probe):**
  - `phase4_baseline`: `init = 0.2070`, `peak = 5.0179`, `post_occlusion_mean_l2 = 1.8201`
  - `extended_best_dev`: `init = 0.1507`, `peak = 2.2970`, `post_occlusion_mean_l2 = 0.4699`
  - `extended_step_32896`: `init = 0.1846`, `peak = 0.6168`, `post_occlusion_mean_l2 = 0.2769`
  - `extended_latest_49152`: `init = 0.2887`, `peak = 3.9057`, `post_occlusion_mean_l2 = 1.0717`
  - Memory fork exit rates remained asymmetric/weak (`extended_step_32896` solved `2/3` `unseen_memory_fork_south` and `0/3` `unseen_memory_fork_north` on seed `42`), showing occluded-cue retention exists in GRU hidden activations (`> 0.27` post-occlusion L2 separation) without reliable north-branch behavioral control.
- **Cross-seed reproducibility & CPU/CUDA parity (`extended_step_32896`):**
  - Identical policy seed (`seed_42` vs `seed_42_repeat`): exact match across all splits (`familiar_sampled 9/9`, `dev_sampled 5/12`, `unfamiliar_sampled 8/15`).
  - Different sampling seeds (`42 / 43 / 44`): `familiar_sampled` `1.0000 / 0.8889 / 0.8889`, `dev_sampled` `0.4167 / 0.3333 / 0.1667`, `unfamiliar_sampled` `0.5333 / 0.4667 / 0.4000` (proving stochastic exploration dependency).
  - CPU vs CUDA `DoomPolicyNetwork` numerical parity: `max_logit_diff = 1.9073e-06`, `max_hidden_diff = 8.1956e-07`.

---

## 5. Task 5 — Live Visual Inspection ([live_viewer.py](file:///c:/Users/Admin/DevForge/MNEMOS/training/live_viewer.py))
Observed five frozen trajectories live on CUDA (`seed = 0`, `--speed-idx 5`, `--auto-exit`):
1. **`step_0032896.pt` on `familiar_door_puzzle` (`--deterministic`):** Reached `pos=(240,80)` by step `25` (`cells=6`) and stalled against the closed door for steps `25..150` while holding `use=150 (edges=1)` continuously (`doors_started=0`, timeout at step `150`).
2. **`latest.pt` on `familiar_door_puzzle` (`--deterministic`):** Reached `pos=(240,81)` by step `50` (`cells=6`) and stalled identically until step `150` timeout with `use=0 (edges=0)` (`doors_started=0`).
3. **`step_0032896.pt` on `dev_keycard_vault` (sampled):** Oscillated in the entry corridor `x=368, y=80..112` (`cells=11`) for all `250` steps despite `use=135 (edges=62)`, collecting `keys=0`, `doors_started=0` (failed to route into the North keycard alcove).
4. **`latest.pt` on `unseen_multi_room_detour` (sampled):** Stalled near Door 1 (`pos=(240,368)`) from steps `50..175`, passed through around step `200`, and jammed at Door 2 (`pos=(688,328..368)`) with `use=108 (edges=66)`, recording `doors_opened=1` and **`bounces=26`** before step `275` timeout (`cells=26`).
5. **`step_0032896.pt` on `unseen_memory_fork_north` (sampled):** Cleared the shutter corridor (`pos=(368,155) -> (733,217)` opening the mid-door `doors_opened=1` by step `75` -> `pos=(1136,240)` by step `100`), accumulated `bounces=8`, then backtracked/stalled at `pos=(912,80..82)` (`steps=225..275`, `cells=48`, `use=138 (edges=63)`) until timeout at step `275`.

---

## 6. Automated Verification & Repository Boundaries
- **Official / submission file diff check (`git diff --name-only -- env maps docs docker Dockerfile pyproject.toml uv.lock validate.py submission tests/test_env.py tests/test_remote.py tests/test_validate.py`):** Empty (zero modifications).
- **Combined automated test suite after final code edit:**
  `uv run --no-sync pytest tests/ -v -k "not test_hostile_replies_become_protocol_failures and not test_cpu_and_ram_limits_are_emulated"` -> **`99 passed, 8 deselected in 478.51s (0:07:58)`** (`8` deselected items are the 7 Windows-incompatible hostile-IPC subcases in `test_hostile_replies_become_protocol_failures` and `test_cpu_and_ram_limits_are_emulated`, verified via `--collect-only`).
- **Remaining Limitations:** Stabilization fixes are implemented and regression-tested in code (`training/ppo.py`, `training/extended_runner.py`), but per task constraints no new extended ViZDoom training run was launched. Existing `latest.pt` and `step_0032896.pt` remain unsuited for deterministic deployment (`8.33%` deterministic exit overall) and untested/untrained on official combat / Tier 2 / Tier 3 evaluation maps.
