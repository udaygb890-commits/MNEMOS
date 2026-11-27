# MNEMOS — Direct ViZDoom Behavioural Investigation Report

## 1. Investigation Scope & Frozen Simulator Protocol
Executed directly in the actual ViZDoom engine (`doom_env.make_env`, `MAP01`, monster-free, combat buttons `[6, 8]` masked off, `.eval()` + `requires_grad_(False)` frozen weights) via [behavioural_investigation.py](file:///c:/Users/Admin/DevForge/MNEMOS/training/behavioural_investigation.py). All `41` preserved checkpoints passed `verify_checkpoint` before evaluation, zero official/submission files were modified, and `submission/weights/` remains isolated.

Evaluated checkpoints (`12` scenarios × `3` seeds `(0, 1, 2)` × deterministic & sampled = **`216` full ViZDoom episodes**; `72` episodes per checkpoint in `1535.16s` on CUDA):
- `phase4_baseline`: [agent.pt](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/phase4_noncombat_doom/weights/agent.pt)
- `extended_32896`: [step_0032896.pt](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/extended_vizdoom/checkpoints/step_0032896.pt)
- `post_stab_latest`: [latest.pt](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/post_stabilization/checkpoints/latest.pt)

Raw data & visuals: [episode_records.csv](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/episode_records.csv), [investigation_summary.json](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/investigation_summary.json), [investigation_overview.png](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/investigation_overview.png).

---

## 2. Simulator Comparison Across Frozen Checkpoints (`216` Episodes)

| Checkpoint | Familiar (Det) | Familiar (Samp) | `dev` (Det) | `dev` (Samp) | `unfamiliar` (Det) | `unfamiliar` (Samp) | Total Exits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `phase4_baseline` | `3/9` (`0.3333`) | `9/9` (`1.0000`) | `0/12` (`0.0000`) | `3/12` (`0.2500`) | `0/15` (`0.0000`) | `5/15` (`0.3333`) | `20/72` |
| `extended_32896` | `3/9` (`0.3333`) | `9/9` (`1.0000`) | `0/12` (`0.0000`) | `5/12` (`0.4167`) | `0/15` (`0.0000`) | `8/15` (`0.5333`) | `25/72` |
| `post_stab_latest` | `0/9` (`0.0000`) | `3/9` (`0.3333`) | `0/12` (`0.0000`) | `0/12` (`0.0000`) | `0/15` (`0.0000`) | `0/15` (`0.0000`) | `3/72` |

- **Environmental interaction comparison:**
  - `phase4_baseline` & `extended_32896` deterministic modes had `det_use_held_all_pct = 1.0` (`USE = 1` every step, `mean_use_edges = 1.0`), yielding `0/72` non-corridor exits (`familiar_corridor_exit` accounted for all `3/9` deterministic exits) and `mean_stall_ratio = 0.673–0.963`.
  - `post_stab_latest` also held `USE = 1` across `100%` of deterministic episodes (`det_use_held_all_pct = 1.0`), **and** lost `familiar_corridor_exit` deterministic exits (`0/9`) while exhibiting very low wall-stall (`mean_stall_ratio = 0.066–0.131`) because it continuously looped in open floor tiles.

---

## 3. Episode Lifecycle Audit (`term`, `trunc`, vs `128`-Step Cutoff Horizon)
- **Evaluation lifecycle verification (`lifecycle_audit`):**
  - `total_episodes = 216`, `all_valid_termination = True`, `premature_cutoffs_in_eval = 0`, `all_finite = True`.
  - `total_exits = 48` (all `terminated=1, truncated=0`), `total_timeouts = 168` (all `truncated=1, terminated=0`, `actual_steps == configured_max_steps`), `total_deaths = 0`. Every evaluation episode ran strictly to its configured termination or exact timeout tick cap (`500..1,400` tics = `125..350` steps).
- **Artificial `128`-step rollout cutoff impact measured on full ViZDoom trajectories:**
  - **`173 / 216` (`80.1%`)** evaluation episodes were still running past step `128` (`active_at_128_count = 173`).
  - **`8 / 48` (`16.7%`) genuine puzzle exits completed AFTER step `128`** (`late_exits_after_128 = 8`, i.e., `6/8` unfamiliar exits on `extended_32896` and `2/5` unfamiliar exits on `phase4_baseline`):
    - `phase4_baseline`: `unseen_multi_room_detour` (`s=2`: `230/275` steps), `unseen_blue_key_backtrack` (`s=0`: `149/275`).
    - `extended_32896`: `unseen_blue_key_backtrack` (`s=0,1,2`: `167, 142, 145 / 275`), `unseen_double_lock_sequence` (`s=2`: `169/350`), `unseen_memory_fork_south` (`s=0,1`: `135, 186 / 275`).
  - **Lifecycle conclusion:** A `128`-step rollout horizon severs `100%` of multi-room/backtrack/fork solutions requiring `135–230` steps AND truncates unfinished episodes before timeout penalties can accrue.

---

## 4. Direct Visual Footage & Behavioural Observations (`render_buffers=True`)
Captured real ViZDoom `obs["rgb"]` APNG gameplay videos (`gameplay.png`), 6-panel storyboards (`storyboard.png`), and per-step CSV telemetry (`trajectory.csv`) under [training/experiments/behavioural_investigation/footage](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/footage):

1. **Continuous `USE=1` deterministic latch ([phase4_familiar_door_det_fail](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/footage/phase4_familiar_door_det_fail/storyboard.png)):** `phase4_baseline` on `familiar_door_puzzle` (Det, `s=0`) walked to `(240, 112)` flush against the closed `BIGDOOR2` track and stalled for steps `30..150` holding `use=150 (e=1)`, `doors=0`, `cells=5`, `ret=-0.90`.
2. **Sampled door solving ([ext32k_familiar_door_samp_ok](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/footage/ext32k_familiar_door_samp_ok/storyboard.png)):** `extended_32896` on `familiar_door_puzzle` (Samp, `s=0`) triggered rising edges near the door, bounced `3` times, opened Door 1 at step `31`, and exited in `45` steps (`ret=7.35`).
3. **Held-out keycard + two-lock solving ([ext32k_double_lock_samp_ok](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/footage/ext32k_double_lock_samp_ok/storyboard.png)):** `extended_32896` on `unseen_double_lock_sequence` (Samp, `s=0`) collected Yellow key -> opened Yellow lock (`step 16`) -> collected Blue key (`step 38`) -> opened Blue lock (`step 103`, `bounces=0`) -> exited at step `113` (`ret=15.22`).
4. **Post-128-step keycard backtrack solve ([ext32k_blue_key_backtrack_samp_ok](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/footage/ext32k_blue_key_backtrack_samp_ok/storyboard.png)):** `extended_32896` on `unseen_blue_key_backtrack` (Samp, `s=0`) turned into the South vault (`step 28` key pickup, on-screen `BLUE KEY NEEDED FOR THIS DOOR.` prompt), backtracked North (`step 148`), unlocked the Blue door (`step 154`), and exited at step `167` (`ret=10.93`).
5. **Keycard-vault navigation failure ([ext32k_keycard_vault_samp_fail](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/footage/ext32k_keycard_vault_samp_fail/storyboard.png)):** `extended_32896` on `dev_keycard_vault` (Samp, `s=0`) ran straight East to `(368, 93)` directly against the locked red `DOORRED` with `RED KEY NEEDED FOR THIS DOOR.` flashing from step `50..250`, hammering `use=108 (e=50)` with `keys=0`, `ret=-1.00` without ever entering the North keycard alcove.
6. **Temporal-memory fork failure ([ext32k_memory_fork_north_samp_fail](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/footage/ext32k_memory_fork_north_samp_fail/storyboard.png)):** `extended_32896` on `unseen_memory_fork_north` (Samp, `s=0`) passed the shutter corridor and opened the central door despite `19` bounces (`step 110`), then **turned into the South dead-end fork (`(912, 93)`) instead of the North exit** until timeout at step `275` (`ret=3.85`).
7. **Exploration reward hacking ([post32k_memory_south_samp_hack_fail](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/footage/post32k_memory_south_samp_hack_fail/storyboard.png)):** `post_stab_latest` on `unseen_memory_fork_south` (Samp, `s=0`) never left the spawn atrium; it drove continuous circular loops across steps `55..275` covering `88` cells (`r_cell = +13.05`) to reach **`ret = 10.30` with `doors=0, keys=0, bounces=0, outcome=timeout`**.
8. **Deterministic corridor regression ([post32k_corridor_det_fail](file:///c:/Users/Admin/DevForge/MNEMOS/training/experiments/behavioural_investigation/footage/post32k_corridor_det_fail/storyboard.png)):** `post_stab_latest` on `familiar_corridor_exit` (Det, `s=0`) oscillated Westward (`(80, 80)`) facing the west wall holding `use=125 (e=1)` until step `125` timeout (`ret=0.70`).

---

## 5. Evaluation Integrity: Shaped Rewards vs Actual Completion
Comparing `NonCombatProgressTracker` decomposition (`DecomposedProgressTracker`, verified exact match `< 1e-6` in ViZDoom) against actual `exit_reached`:

- **Across all `216` episodes:**
  - **All Exits (`n=48`):** `mean shaped_return = 7.969` (`r_cell = 3.047`, `r_door = 2.531`, `r_key = 0.688`, `r_exit = 3.000`, `r_step = -0.724`, `r_bounce = -0.572`).
  - **All Timeouts (`n=168`):** `mean shaped_return = 1.402`, where **`r_cell = 3.448` (exceeding exits!)** vs `r_door = 0.473`, `r_exit = 0.000`, `r_step = -2.452`.
- **Per-checkpoint rank inversion (`high reward != puzzle completion`):**
  - `phase4_baseline`: `corr(shaped, exit) = 0.7673`, `corr(r_cell, exit) = -0.0020`; **`5` timeouts exceeded `min_exit_return = 3.87`** (max timeout `5.85`).
  - `extended_32896`: `corr(shaped, exit) = 0.8408`, `corr(r_cell, exit) = 0.3136`; `0` timeouts exceeded `min_exit_return = 4.06` (max timeout `3.85`).
  - **`post_stab_latest`:** **`corr(shaped, exit) = 0.0640`**, `corr(r_cell, exit) = -0.1394`; `min_exit_return = 4.07`, `mean_exit_return = 4.1667`, while `max_timeout_return = 10.45` (`unseen_memory_fork_north`, `sampled s=2`, `doors=0, keys=0`). **`21 / 69` failed timeout episodes exceeded the mean exit return (`4.1667`)** purely by farming `+0.15/cell` exploration bonuses (`12.30–13.20` cell reward in `dev_memory_corridor_*` and `unseen_memory_fork_*`) without opening a single door or exiting.

**Conclusion:** High shaped return under the current `NonCombatProgressTracker` (`+0.15` per `32×32` cell vs `+3.0` exit, capped at `128`-step training rollouts) **does not reliably correspond to puzzle completion**: in large multi-room maps (`40–88` cells), circular atrium patrolling produces shaped returns (`10.00–10.45`) up to `2.5×` higher than genuine corridor completion (`3.87–4.17`).
