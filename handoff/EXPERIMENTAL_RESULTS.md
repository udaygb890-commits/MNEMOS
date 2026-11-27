# Consolidated Experimental Findings (`EXPERIMENTAL_RESULTS.md`)

> **Important Scope Notice:** Every experimental number in this package comes from **independent, non-combat benchmarks** (synthetic gridworld/symbol environments and custom monster-free UDMF ViZDoom maps with combat buttons disabled). **None of these numbers represent official DevForge Track 1 competition scores**, and zero Tier 1 / Tier 4 combat or official unseen evaluation maps have been trained or scored.

---

## 1. Phase 3–6 Foundation & Memory Ablation Findings

### Phase 3–4 Short Verification Runs (Non-Combat Foundations)
- **Phase 3 (Synthetic `16,384`-step Toy Navigation, CUDA):** Trained in `35.6s`, increasing navigation success from `0%` (`-1.25` return baseline) to `90%` training rolling success / `100%` eval completion (`+5.19` return), with exact checkpoint restoration verified.
- **Phase 4 (`6,144`-step Official Wrapper Door/Key Fixture Smoke):** Verified schema compliance, CPU/CUDA logit parity (`< 1e-4`), and short-horizon stochastic door/keycard completion on `door_puzzle` & `key_door_puzzle` (`1.00` sampled exits; `0.00` deterministic doors).

### Phase 6 Multi-Seed Architecture Ablation (`20,480` steps/seed, `n=5` seeds `[101..105]`, CUDA)
Comparing parameter-matched `GRU` (`250,250` params) vs. `Memoryless MLP` (`249,994` params) in an isolated non-combat branching puzzle (`memory_branch_puzzle` & `heldout_long_memory_branch`, `20` eval episodes/preset, plots in `diagrams/phase6_*.png`):

| Architecture | Seen Sampled Exit (Mean +/- SD) | Seen Det. Exit | Held-Out Sampled Exit | Held-Out Det. Exit | Door Open Rate (Seen / Held-Out) |
| --- | --- | --- | --- | --- | --- |
| **GRU (`250,250`)** | **`0.5600 +/- 0.2485`** | `0.4200 +/- 0.4396` | **`0.5100 +/- 0.3543`** | `0.3200 +/- 0.3818` | `0.9900 / 0.9400` |
| **Memoryless (`249,994`)** | `0.2800 +/- 0.3616` | `0.0600 +/- 0.0822` | `0.1600 +/- 0.1981` | `0.0100 +/- 0.0224` | `0.9500 / 0.8600` |

### Phase 6 Delayed-Symbol-Recall Benchmark (`972` train / `324` held-out 4-cue sequences)
Evaluated across delays `2..64` steps with `0%`, `50%`, and `100%` irrelevant distractors (`GRU = 20,888` vs `Memoryless = 20,760` params):
- **GRU held-out sequence accuracy:** **`1.0000` (`100%`)** across ALL tested delays (`2, 4, 8, 12, 16, 20, 24, 32, 48, 64`) under `0%`, `50%`, and `100%` distractors.
- **Memoryless held-out sequence accuracy:** **`0.0000 – 0.0078`** (`~0.11–0.15` slot accuracy, random-chance level).
- **GRU neural activation probe:** Under occlusion in delayed recall (`delay=16`), GRU step deltas jumped cleanly on cues (`4.86`) and queries (`5.10`) while suppressing distractors (`0.68`) and blanks (`0.28`). Under DOOM-contract North/South probing, GRU hidden states maintained mean `L2` separation `6.02` (max `10.09`).

---

## 2. ViZDoom Independent Monster-Free Research (`12` Maps × `3` Seeds = `72` Ep / Checkpoint)
Evaluated cleanly with **frozen weights** (no updates) across:
- **Familiar (`3` maps):** `familiar_corridor_exit`, `familiar_door_puzzle`, `familiar_key_door_puzzle` (`9` episodes/mode).
- **Development (`4` maps):** `dev_two_door_maze`, `dev_keycard_vault`, `dev_memory_corridor_north`, `dev_memory_corridor_south` (`12` episodes/mode).
- **Held-Out Unfamiliar (`5` maps, never trained on):** `unseen_multi_room_detour`, `unseen_blue_key_backtrack`, `unseen_double_lock_sequence`, `unseen_memory_fork_north`, `unseen_memory_fork_south` (`15` episodes/mode).

### Summary Table Across Audited ViZDoom Checkpoints (`reports/frozen_eval_comparison.csv`)
| Checkpoint | Description | Familiar Det | Familiar Samp | Dev Det | Dev Samp | Unfamiliar Det | Unfamiliar Samp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `phase4_baseline` | Phase 4 short warm-start | `3/9` (`33.3%`) | `9/9` (`100%`) | `0/12` (`0%`) | `3/12` (`25.0%`) | `0/15` (`0%`) | `5/15` (`33.3%`) |
| `extended_best_dev` | Best dev snapshot in extended run | `3/9` (`33.3%`) | `9/9` (`100%`) | `0/12` (`0%`) | `4/12` (`33.3%`) | `0/15` (`0%`) | `7/15` (`46.7%`) |
| `extended_step_32896` | **Peak pre-explosion checkpoint** | `3/9` (`33.3%`) | `9/9` (`100%`) | `0/12` (`0%`) | **`5/12` (`41.7%`)** | `0/15` (`0%`) | **`8/15` (`53.33%`)** |
| `extended_latest_49152` | Post-KL-spike final (`49k`) | `3/9` (`33.3%`) | `8/9` (`88.9%`) | `0/12` (`0%`) | `1/12` (`8.3%`) | `0/15` (`0%`) | `3/15` (`20.0%`) |
| `post_stab_latest_32768` | Post-stab (`128`-step cutoffs) | **`0/9` (`0%`)** | `3/9` (`33.3%`) | `0/12` (`0%`) | **`0/12` (`0%`)** | `0/15` (`0%`) | **`0/15` (`0%`)** |
| `spatial_48640` | Procedural persistent (`0` cutoffs) | `3/9` (`33.3%`) | `7/9` (`77.8%`) | `0/12` (`0%`) | `3/12` (`25.0%`) | `0/15` (`0%`) | `3/15` (`20.0%`) |

---

## 3. Numerical Stability, Reproducibility & Parity Measurements
- **Pre-stabilization `extended_vizdoom` (`49,152` steps):** `approx_kl` spiked to **`569,494.38`** (`step 42,624`) and **`20,112.73`** (`step 48,256`); pre-clip `grad_norm` hit **`11,819,363.16`** (`step 43,136`), triggering the drop from `53.33%` (`step 32,896`) to `20.0%` (`step 49,152`) unfamiliar sampled completion.
- **Post-stabilization `post_stabilization` (`32,768` steps) & `spatial_research` (`48,640` steps):** Masking inactive combat heads `[6, 8]` + Dual-Clip negative-advantage bounding + log-ratio clamping + KL early stopping kept `approx_kl` within **`0.00118 – 0.02412`** (`post_stabilization`) and **`0.00048 – 0.01699`** (`spatial_research`), with `grad_norm <= 28.52`, `all_finite = True`, and `kl_early_stops = 0`.
- **Reproducibility & Hardware Parity (`extended_step_32896`):**
  - Identical `policy_seed=42` repeated bitwise identically (`9/9, 5/12, 8/15`).
  - Varying sampling seeds (`42 / 43 / 44`) shifted unfamiliar sampled completion (`0.5333 / 0.4667 / 0.4000`) and dev (`0.4167 / 0.3333 / 0.1667`), proving high reliance on stochastic action sampling.
  - CPU vs. CUDA tensor parity on real ViZDoom puzzle observations: `max_logit_diff = 1.91e-6` (`extended_32896`) and `9.54e-7` (`post_stab_latest`), `max_hidden_diff <= 8.20e-7`.

---

## 4. Behavioural Regression, Reward Integrity & Independent Spatial Follow-Up
- **Deterministic door completion = `0%`:** Across early checkpoints (`phase4` & `32,896` & `post_stab_latest`), `100%` of deterministic episodes locked `USE = 1` continuously (`edges = 1`), whereas `best_dev`, `latest_49k`, and `spatial_48640` held `USE = 0` (`edges = 0`). Neither extreme produced rising-edge toggling near doors deterministically.
- **Door bouncing (`extended_latest_49152`):** Late-stage policy instability doubled sampled doorway bounces (`4.75 -> 8.17` mean/episode, peaking at `27.0` bounces on `unseen_multi_room_detour`).
- **Exploration reward hacking & recovery:** In `post_stab_latest`, `21 / 69` failed timeout episodes exceeded the mean exit shaped return (`4.17`), reaching **`10.45` shaped return with `0` doors and `0` exits**, dropping `corr(shaped_return, exit_reached)` to **`0.0640`**. Running `spatial_research` with **`0` rollout cutoffs (`233` completed episodes, `46` exits)**, healthy entropy (`3.71`), and bounded exploration reduced excess-return timeouts to **`1 / 56`** and restored `corr = 0.6242` (mean exit `7.35` vs max timeout `7.75`).
- **Temporal memory in ViZDoom:** Post-occlusion GRU `L2` separation (`unseen_memory_fork_north` vs `_south`) measured `1.820` (`phase4`), `0.277` (`extended_32896`), `1.072` (`extended_49k`), `0.811` (`post_stab_latest`), and improved cleanly to **mean `1.397` / peak `4.1045`** on `spatial_48640`. However, gameplay storyboards confirmed even strong memory probes can misroute at end forks unless spatial policy control is explicitly mastered.

---

## 5. Confirmed Findings vs. Hypotheses

| Claim | Classification | Evidence Basis |
| --- | --- | --- |
| **GRU outperforms memoryless MLP on occlusion tasks** | **Confirmed finding** | Multi-seed ablation (`5` seeds) + delayed symbol recall (`100%` vs `<=0.8%` across delays `2..64`) |
| **Combat-head mismatch + unclipped `adv < 0` ratios cause PPO KL/grad blow-up** | **Confirmed finding** | Reproduced non-game regression (`approx_kl 71.2 -> 2.0`, `grad 443 -> 1.47`) & eliminated `49k` spikes |
| **`128`-step rollouts sever legitimate solves (`8/48` late exits) & inflate exit metrics** | **Confirmed finding** | Direct step logs + `216`-episode evaluation lifecycle counterfactual (`173/216` active at `t=128`) |
| **Uncapped `+0.15/cell` shaping causes room-circling reward hacking** | **Confirmed finding** | Trajectory storyboards (`88` spawn cells circled) + `21/69` timeout returns exceeding mean exit return |
| **Auto-closing DOOM doors trigger false bounce penalties when idle** | **Confirmed finding** | Isolated `door_puzzle` test (`16` idle bounces, `-2.40` penalty after clean open with `USE=0`) |
| **Persistent episodes + entropy recovery cure reward hacking (`corr 0.064 -> 0.624`) & recover doors/keys** | **Confirmed finding** | Completed `spatial_48640` run (`0` cutoffs, `233` eps, `det_use_held=0%`, unfamiliar `doors=0.933, keys=0.600`) |
| **Extended procedural horizons alone induce deterministic `+use` pulsing within 30 min** | **Refuted / insufficient** | `spatial_48640` stopped holding `USE=1` but converged to `USE=0` deterministically (`0/72` det doors) |
| **Explicit temporal rising-edge incentives + longer training resolve deterministic doors** | **Hypothesis** | Observed stochastic doors (`0.556–0.933`) without deterministic trigger under standard Bernoulli logits |
| **Architecture transfers cleanly to combat / Tier 1 & Tier 4** | **Untested hypothesis** | Zero combat experiments performed; shooting, dodging, & weapon management remain completely unvalidated |
