# External Research Integration Report (`MNEMOS` × `CleanRL` × `MiniWorld` × `MiniGrid`)

Consolidates all externally sourced research, engineering utilities, license audits, sandboxed 3D/grid benchmarks, and preserved SHA-256 checkpoints integrated cleanly into **`MNEMOS`** without touching competition inference (`submission/`), official contract files (`env/`, `maps/`, `validate.py`), or MNEMOS's core trainer (`training/ppo.py`).

---

## 1. Pinned Repository Provenance & Isolation Architecture

| Repository | Role | Pinned 40-Char Git Commit | License Status | Runtime Target |
| --- | --- | --- | --- | --- |
| **`MNEMOS`** | Primary host repository | `87f2b7fa33ffadd52b080da2d426b7e2f851654e` (`87f2b7f`) | Local template (`doom-env` `UNKNOWN` preserved honestly) | `MNEMOS/.venv` (`Python 3.13.18`, `torch 2.11.0+cu128`, `vizdoom 1.3.3`) |
| **`KEYSTONE-DOOM`** | Audited peer reference (unmodified) | `f6465bad5dc9d6991a926b82dcb1b3724866415f` (`f6465ba`) | No root `LICENSE` (`docs/research-and-license-audit.md`) | Consolidated engineering patterns only |
| **`CleanRL`** | Selective MIT PPO helper patterns | `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb` (`fe8d8a0`) | **MIT** (primary `LICENSE` lines 1–21 + `pyproject.toml`; `NOASSERTION` due to concatenated third-party blocks) | `MNEMOS/.venv` & `_ext_research_venv` (`training/external/cleanrl_utils.py`) |
| **`MiniWorld`** | Non-violent 3D visual navigation sandbox | `c660156dd73994e55ad81a4e2925582399446aba` (`c660156`) | **Apache-2.0** (`license` 179 lines; `README.md` line 36 has stale MIT bullet) | Isolated `_ext_research_venv` (`miniworld 2.1.0`, `pyglet 1.5.31`) |
| **`MiniGrid`** | Non-violent partial-observability memory & progression sandbox | `9b3916d7f6e32a6e6255a25894783ed5e18c43c7` (`9b3916d`) | **Apache-2.0** (`LICENSE` 40-line patch excerpt with `@@ -154,49 +194,23 @@`) / **MIT** (`pyproject.toml` & `3.2.0` metadata) | Isolated `_ext_research_venv` CPU-only (`minigrid 3.2.0`) |

### Package & Boundary Guarantees
- **`training/external/__init__.py`:** Imports `cleanrl_utils` and `provenance` cleanly inside **both** `MNEMOS/.venv` (which has `0` `minigrid`/`miniworld`/`pyglet` packages installed) and `_ext_research_venv`, exposing `available_optional_labs()` and lazy PEP 562 `__getattr__` access for `miniworld_lab` and `minigrid_memory_lab`.
- **`training/external/provenance.py`:** Defines immutable `ExternalSourceRecord` and `SOURCE_PROVENANCE`, verifies local checkouts (`verify_local_checkouts`), and bridges `training.reporting`, `training.checkpoint.inspect_checkpoint_safe`, and `cleanrl_utils` (`cross_check_cleanrl_diagnostics_on_results`, `summarize_external_benchmarks`).
- **`training/license_audit.py`:** Preserves `audit_environment()` (`23` runtime distributions in `MNEMOS/.venv`, `0` strong-copyleft flags) and adds `audit_external_attributions()` reading `SOURCE_PROVENANCE`.
- **Untouched Boundaries:** `submission/`, `env/`, `maps/`, `validate.py`, `pyproject.toml`, `uv.lock`, `KEYSTONE-DOOM/`, and `_external_repos/*` have **zero modifications**. `training/ppo.py` retains MNEMOS's earlier stabilization audit changes (`+67/-8` vs `87f2b7f`) with **zero** external-research edits or CleanRL/MiniWorld/MiniGrid imports.

---

## 2. CleanRL Engineering Consolidation (`training/external/cleanrl_utils.py`)

Only **MIT-licensed**, pure PyTorch/NumPy/stdlib helper patterns from `cleanrl/ppo.py`, `cleanrl/ppo_atari_lstm.py`, `cleanrl/ppo_continuous_action.py`, and `cleanrl/ppo_rnd_envpool.py` were adapted:

| Adapted Symbol | Engineering Purpose | MNEMOS Hardening Applied |
| --- | --- | --- |
| `orthogonal_init`, `init_actor_critic_heads` | CleanRL PPO weight initialization (`sqrt(2)` hidden, `1.0` recurrent `GRUCell`/`LSTM`, `0.01` policy head, `1.0` value head) | Supports `DoomPolicyNetwork` directly; enforces finite weights/biases and positive `std`. |
| `explained_variance` | `1 - Var(y_true - y_pred) / Var(y_true)` diagnostic | Returns `NaN` cleanly on zero-variance targets or non-finite inputs without NumPy divide warnings. |
| `RunningMeanStd`, `NormalizeRewardRMS` | Chan/Welford running moments & discounted-return reward scaling | Enforces finite inputs, per-env terminal resets, `weights_only=True` `state_dict()`, and JSON-safe `to_metadata_dict()`. |
| `compute_ppo_diagnostics` | Schulman unbiased `approx_kl`, `clipfrac`, `explained_variance`, `advantage_std` | Read-only `@torch.no_grad()` verifier usable alongside `PPOTrainer` without altering `training/ppo.py`. |
| `ClippedExperimentSpec`, `SeedBundle`, `reproducible_seed_bundle` | Strict PPO hyperparameter schema + deterministic RNG state capture | Explicitly rejects CleanRL-coupled keys (`tyro`, `wandb`, `envpool`, `track`, `env_id`, etc.) and converts cleanly to `TrainingConfig`. |

### Cross-Check on External Experiment Artifacts (`cross_check_cleanrl_diagnostics_on_results`)
Running `training.external.provenance.cross_check_cleanrl_diagnostics_on_results(".")` bridges `cleanrl_utils`, `training.reporting`, and `training.checkpoint`:
- **CleanRL Audit Alignment:** Matches pinned SHA `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb` and documents `14` rejected CleanRL dependency categories (`REJECTED_CLEANRL_COMPONENTS`).
- **MiniWorld Training Trajectory (`miniworld_train.csv`, `64` updates):**
  - `RunningMeanStd` over `approx_kl`: mean `0.004175`, std `0.002930`, 95% bootstrap CI `[0.003491, 0.004787]`, `max(approx_kl) = 0.011915 <= target_kl (0.05)` (`0.0` KL early stops).
  - `value_loss`: `0.02265` (update 1) → `0.003559` (update 64), range `[0.000092, 0.023534]`.
  - `max(grad_norm) = 0.947592`; `entropy`: `1.097364` (update 1) → `0.399696` (update 64).
  - `explained_variance(train_success_recent, train_raw_return_recent) = 0.9972`.
- **MiniWorld Episode Bootstrap Parity (`miniworld_eval_episodes.jsonl`, `192` rows / `24` groups):** Recomputing `training.reporting.summarize_records(..., n_resamples=1000, seed=42)` matches `miniworld_results.json["bootstrap_ci_summary"]` identically (`bootstrap_ci_exact_parity = True`).
- **Schema Compatibility (`ClippedExperimentSpec`):** Both MiniWorld (`MiniWorldTrainConfig`) and MiniGrid (`MiniGridPPOConfig` memory & doorkey) map cleanly onto `ClippedExperimentSpec` with `0` rejected keys.

---

## 3. MiniWorld Non-Violent 3D Visual Navigation (`training/external/miniworld_lab.py`)

Executed in isolated `_ext_research_venv` (`Windows-11-10.0.26200-SP0`, `Python 3.13.18`, `torch 2.11.0+cu128`, `NVIDIA GeForce RTX 3070 Laptop GPU`, `pyglet 1.5.31`, `gymnasium 1.4.0`, `miniworld 2.1.0`) across strictly non-violent navigation envs (`NON_VIOLENT_MINIWORLD_ENVS`).

### Architecture & Engineering Fixes
- **Standalone Policy (`MiniWorldCNNGRU-v1`):** `3`-layer `Conv2d` (`3→16→32→32`) + `AdaptiveMaxPool2d((4, 5))` + `Linear(640→128)` + `LayerNorm` + `GRUCell(128, 128)` + `policy_head(3)` + `value_head(1)` = **`196,996` parameters (`787,984` bytes)**, strictly isolated from `submission/model.py` (`DoomPolicyNetwork`).
- **Windows `pyglet` / `AsyncVectorEnv` Lifecycle Fix:** `_MiniWorldEnvFactory` + `close_miniworld_env` explicitly closes hidden `unwrapped.shadow_window` OpenGL contexts, and `evaluate_frozen_task_pool` shares a single worker pool across splits/policies to avoid Windows spawn overhead.
- **Zero Privileged State Access:** `compute_red_beacon_potential_batch` computes bounded `[0, 1]` red-salience shaping strictly from egocentric `60×80×3` RGB pixels during training only (ignoring `MiniWorld-TMaze*`'s privileged `info["goal_pos"]`).

### Compatibility & Tensor Benchmarks
- **Environment Probe (`6` envs, `60×80×3` `uint8`, `Discrete(3)`, `deterministic_reset = True`):**
  - `MiniWorld-OneRoom-v0` (`max=180`): `727.05 ms` reset, `1.707 ms/step` (`585.9` steps/s)
  - `MiniWorld-Hallway-v0` (`max=250`): `205.85 ms` reset, `1.852 ms/step` (`539.8` steps/s)
  - `MiniWorld-TMazeLeft-v0` (`max=280`): `249.13 ms` reset, `1.735 ms/step` (`576.3` steps/s)
  - `MiniWorld-TMaze-v0` (`max=280`): `287.74 ms` reset, `2.058 ms/step` (`485.9` steps/s)
  - `MiniWorld-FourRooms-v0` (`max=250`): `263.28 ms` reset, `2.203 ms/step` (`454.0` steps/s)
  - `MiniWorld-MazeS3-v0` (`max=216`): `745.14 ms` reset, `2.561 ms/step` (`390.4` steps/s)
- **CPU vs. CUDA Speed & Numeric Parity:**
  - Inference (`batch=8`): `2.335 ms` (CPU) vs. `1.629 ms` (CUDA)
  - Sequence forward+backward (`32×16`): `147.423 ms` (CPU) vs. `47.592 ms` (CUDA, **`3.10×` speedup**)
  - `cpu_cuda_max_abs_diff`: `0.0001386`

### Bounded Training & Frozen Evaluation (`32,768` Env Steps, `64` Updates, `seed=42`)
- **Execution Profile:** `device = "cuda"`, `8` parallel `AsyncVectorEnv` workers, `86.54 s` train (`378.7` steps/s), `56.69 s` baseline eval, `75.99 s` trained+restored eval, `237.21 s` total wall time, `0` hardware warnings (peak PyTorch VRAM `200.0 MB` allocated / `370.0 MB` reserved, final GPU temp `74.0°C`).
- **Frozen Evaluation (`8` episodes per env; seen seeds `1000–1007`, held-out seeds `2000–2007`):**

| Split | Environment | Baseline Det Success (Ret) | Trained Det Success (Ret, 95% CI) | Trained Samp Success (Ret) | Trained Det Mean Steps |
| --- | --- | --- | --- | --- | --- |
| **Seen** | `MiniWorld-OneRoom-v0` | `0.125` (`0.1249`) | **`1.000`** (`0.9581`, `[0.9437, 0.9736]`) | **`1.000`** (`0.9451`) | `37.75` |
| **Seen** | `MiniWorld-Hallway-v0` | `0.000` (`0.0000`) | **`0.875`** (`0.8526`, `[0.6056, 0.9820]`) | **`1.000`** (`0.9551`) | `59.25` |
| **Seen** | `MiniWorld-TMazeLeft-v0` | `0.000` (`0.0000`) | **`0.250`** (`0.2397`, `[0.0000, 0.4804]`) | **`0.250`** (`0.2390`) | `224.38` |
| **Held-Out** | `MiniWorld-TMaze-v0` | `0.000` (`0.0000`) | `0.000` (`0.0000`, `[0.0000, 0.0000]`) | `0.000` (`0.0000`) | `280.00` |
| **Held-Out** | `MiniWorld-FourRooms-v0` | `0.000` (`0.0000`) | **`0.250`** (`0.2427`, `[0.0000, 0.4890]`) | **`0.250`** (`0.2405`) | `196.62` |
| **Held-Out** | `MiniWorld-MazeS3-v0` | `0.000` (`0.0000`) *(samp `0.375`)* | **`0.625`** (`0.6126`, `[0.2466, 0.8660]`) | **`0.625`** (`0.6109`) | `94.38` |

- **Checkpoint Reload Parity:** `restored_logit_max_diff = 0.0`; `restored_checkpoint_frozen` matched `trained_frozen` identically across all `6` deterministic environments.

---

## 4. MiniGrid Memory & Key-Door Progression (`training/external/minigrid_memory_lab.py`)

Executed **strictly on CPU** inside `_ext_research_venv` (`minigrid 3.2.0`, `gymnasium 1.4.0`, `seed=101`, `329.17 s` total suite runtime).

### Wrapper Compression & Parameter-Matched Architectures
- **Compact Egocentric Encoding (`CompactMiniGridObsWrapper`):** Encodes `7×7×3` grid tiles (`11` objects + `6` colors + `3` states = `20` channels/tile) + `4`-D direction into a **`984`-D `float32`** vector (`148` active bits) vs. MiniGrid's **`2,835`-D `uint8` `FlatObsWrapper`** — a **`2.88×` compression**.
- **Controlled Parameter Parity:** `MiniGridGRUPolicy` (**`126,184`** params) vs. memoryless `MiniGridMemorylessPolicy` (**`126,217`** params) — **`0.0262%`** difference.

### Memory Benchmark (`MiniGrid-MemoryS7-v0` `122,880` Steps → Held-Out `MiniGrid-MemoryS9-v0`, `100` Episodes/Env)

| Model (`Train Time`) | Env | Det Success (95% CI) | Det Return | `x1` Spawn Det Success | Samp Success (95% CI) | Samp Return |
| --- | --- | --- | --- | --- | --- | --- |
| **`MiniGridGRUPolicy`** (`95.84 s`) | `MemoryS7-v0` (seen) | **`58/100 (0.5800)`** `[0.4800, 0.6700]` | `0.5702` | **`100.0%`** (`19/19`) | **`58/100 (0.5800)`** `[0.4800, 0.6700]` | `0.5697` |
| `MiniGridMemorylessPolicy` (`74.66 s`) | `MemoryS7-v0` (seen) | `48/100 (0.4800)` `[0.3800, 0.5702]` | `0.4724` | `47.37%` (`19` eps) | `54/100 (0.5400)` `[0.4400, 0.6300]` | `0.5305` |
| **`MiniGridGRUPolicy`** | `MemoryS9-v0` (held-out) | `48/100 (0.4800)` `[0.3800, 0.5702]` | `0.4745` | `46.15%` (`13` eps) | `51/100 (0.5100)` `[0.4100, 0.6002]` | `0.5040` |
| `MiniGridMemorylessPolicy` | `MemoryS9-v0` (held-out) | `48/100 (0.4800)` `[0.3800, 0.5702]` | `0.4745` | `46.15%` (`13` eps) | `53/100 (0.5300)` `[0.4300, 0.6200]` | `0.5233` |

- **Observed Insight:** On `MiniGrid-MemoryS7-v0` where the agent spawns at `x=1` facing the cue at `t=0`, `GRU` retains the cue across the corridor with **`100%` (`19/19`)** deterministic accuracy vs. **`47.37%`** chance-level performance for the memoryless MLP. Zero-shot length transfer to longer `MemoryS9-v0` corridors (`x1=46.15%`) did not yet emerge within `122,880` steps.

### Key-Door Progression Benchmark (`MiniGrid-DoorKey-6x6-v0` `65,536` Steps → `8x8` & `Unlock-v0`, `50` Episodes/Env)

| Model (`Train Time`, `Final Entropy`) | Env | Sampled Success (95% CI) | Sampled Return (`Steps`) | Det Success | Det Return (`Steps`) |
| --- | --- | --- | --- | --- | --- |
| **`MiniGridGRUPolicy`** (`35.92 s`, `H=1.4046`) | `DoorKey-6x6-v0` (seen) | `49/50 (0.9800)` `[0.9200, 1.0000]` | `0.7475` (`100.20`) | `0/50 (0.0000)` | `0.0000` (`360.00`) |
| `MiniGridMemorylessPolicy` (`20.02 s`, `H=0.5443`) | `DoorKey-6x6-v0` (seen) | **`50/50 (1.0000)`** `[1.0000, 1.0000]` | `0.9402` (`23.92`) | **`34/50 (0.6800)`** | `0.6519` (`126.46`) |
| **`MiniGridGRUPolicy`** | `DoorKey-8x8-v0` (held-out) | **`37/50 (0.7400)`** `[0.6200, 0.8600]` | `0.4695` (`358.72`) | `0/50 (0.0000)` | `0.0000` (`640.00`) |
| `MiniGridMemorylessPolicy` | `DoorKey-8x8-v0` (held-out) | `26/50 (0.5200)` `[0.3800, 0.6600]` | `0.4654` (`346.02`) | `5/50 (0.1000)` | `0.0972` (`578.02`) |
| **`MiniGridGRUPolicy`** | `Unlock-v0` (held-out) | **`23/50 (0.4600)`** `[0.3200, 0.6200]` | `0.2987` (`207.14`) | `0/50 (0.0000)` | `0.0000` (`288.00`) |
| `MiniGridMemorylessPolicy` | `Unlock-v0` (held-out) | `8/50 (0.1600)` `[0.0600, 0.2800]` | `0.1341` (`250.22`) | `0/50 (0.0000)` | `0.0000` (`288.00`) |

- **Observed Deterministic vs. Sampled Contrast:** Under stochastic policy sampling, `GRU` generalized substantially better than the parameter-matched `MLP` to held-out `DoorKey-8x8-v0` (`74% vs. 52%`) and `Unlock-v0` (`46% vs. 16%`), whereas under deterministic `argmax` evaluation, `GRU` (`final_entropy = 1.4046`) stalled (`0/50`) across all three tasks.

### Read-Only `DoomAgent` Reset Probe (`minigrid_results.json`)
Probing `submission.agent.DoomAgent` on CPU (`weights_file_present = False`, `7` files in `submission/`): `hidden_cleared_on_reset = True`, `history_vs_reset_hidden_max_diff = 0.176795` (`history_isolated_by_reset = True`), `deterministic_replay_after_reset = True` (`replay_hidden_max_diff = 0.0`), `submission_unmodified = True`.

---

## 5. Preserved External Checkpoints & Integrity Inventory

All `6` new external-research checkpoints (plus all `47` pre-existing MNEMOS checkpoints, **`53 / 53` total** under `training/experiments/`) pass `inspect_checkpoint_safe(..., verify_sidecar=True)` with `weights_only=True` and matching `.sha256` sidecars:

| Checkpoint Path (`training/experiments/external_research/`) | Params | File Bytes | Optimizer Saved | SHA-256 Digest |
| --- | ---: | ---: | --- | --- |
| `miniworld/miniworld_baseline.pt` | `196,996` | `795,325` | `False` | `8676d03d627a00e345b8c8fa31c8a6595e6693d8c72531f4aae042cbbbac755d` |
| `miniworld/miniworld_trained.pt` | `196,996` | `2,387,009` | `True` | `abfc730509363217fe2cc2f8cb15005121bcd66fc9884cf4e2b12ebf3c6ad0ca` |
| `minigrid/gru_memory.pt` | `126,184` | `509,797` | `False` | `6f01deb1b785d2330878153364400881c7019c8fb7c377ddd87401672390e116` |
| `minigrid/mlp_baseline.pt` | `126,217` | `510,021` | `False` | `322d639e2c341a7e02e8b46efe0609e2f374e987a497140346d5c6a2281334e9` |
| `minigrid/gru_doorkey.pt` | `126,184` | `509,813` | `False` | `0f12045c743404310960e24f4c737688fa9391e3362f4a18a48372dea2301678` |
| `minigrid/mlp_doorkey.pt` | `126,217` | `510,005` | `False` | `86dd0dec19890068114220d92e6d7f60ac79e790ecf55df975a04fefc2f41b88` |

---

## 6. Rejected, Defective & Excluded Components Registry

| Source | Rejected / Excluded Item | Specific Technical or Governance Reason |
| --- | --- | --- |
| **CleanRL** | `tyro`, `wandb`, `tensorboard`, `envpool`, `gym==0.23.1`, `gymnasium==0.29.1`, `torch==2.4.1`, `requires-python<3.11`, `atari_wrappers`/`cv2`/`ale-py`, Atari CNN-LSTM agent, `reproduce/resume/submit_exp/docker/tuner/huggingface/plot`, unsafe `torch.load` (`ppo_eval.py`), Apache-2.0/BSD-2-Clause scripts | Dependency/Python `3.13` conflicts, online telemetry prohibited, legacy `distutils`, unsafe `weights_only=False`, non-ViZDoom Atari domain, non-MIT multi-notice scripts excluded. |
| **MiniWorld** | `MiniWorld-CollectHealth-v0`, object manipulation/unrelated envs (`PickupObjects`, `PutNext`, `RoomObjects`, `Sidewalk`, `Sign`, `YMaze*`, `Maze-v0`), privileged `info["goal_pos"]`, `pyglet<2.0` inside `MNEMOS/.venv`, weight transfer to `submission/` | Health-depletion death loop, privileged state leakage, `pyglet` OpenGL dependency incompatible with MNEMOS production container lockfile. |
| **MiniGrid** | `minigrid.wrappers.FlatObsWrapper` (`2,835-D`), `LavaGap`/`Crossing`/`DynamicObstacles`/`ObstructedMaze`/`BabyAI`, `minigrid` dependency in `MNEMOS/.venv`, weight transfer to `submission/` | `2.88×` observation bloat vs. `CompactMiniGridObsWrapper`, hazard/language scope outside non-violent spatial memory, container lockfile isolation. |
| **KEYSTONE-DOOM** | `EventMemory` (`symmetry collapse`), `KeyStoneNet` (`zero-padding negative max-pool`), KEYSTONE `ppo.py` (`(T,N)` env interleaving), `weights_only=False`, `17`-macro `actions.py`, `agent.py`, `cnn_adapter.py`, `champion_frozen.pt`, `find_return_11.pth.tar`, combat/oracle training scripts | Confirmed architectural/correctness defects and Section 5 competition-controller/weight exclusion rules. |
| **MNEMOS (legacy)** | `NonCombatProgressTracker` auto-close door bounce penalty bug | Documented in `tests/test_software_correctness_audit.py`; preserved untouched to avoid rewriting legacy trackers. |

---

## 7. Final Post-Edit Verification Results (Verified by Agent 5)

Executed sequentially **after the final code edit** (`tests/test_external_cleanrl.py` updated for post-consolidation `training/external/__init__.py`) on branch `integration/external-research`, archived in `training/experiments/external_research/verification_summary.json`:

1. **`MNEMOS/.venv` Core & Consolidated Suites (`uv run --no-sync pytest tests/test_keystone_mnemos_integration.py tests/test_training_foundation.py tests/test_submission_foundation.py tests/test_stabilization_audit.py tests/test_external_cleanrl.py tests/test_external_integration_consolidated.py -v`):**
   - **Result:** **`46 passed in 28.16s`** (`0` failed, `0` skipped; covers both `[cpu]` and `[cuda]` cases).
   - With CUDA explicitly masked (`$env:CUDA_VISIBLE_DEVICES="-1"`): **`42 passed, 4 skipped in 27.96s`**.
   - Optional external suites in `MNEMOS/.venv` (`test_external_miniworld.py`, `test_external_minigrid.py`): **`2 skipped in 2.07s`** cleanly at collection (`minigrid`/`miniworld` absent from production lockfile).
2. **Isolated Research Env (`_ext_research_venv` `pytest tests/test_external_miniworld.py tests/test_external_minigrid.py tests/test_external_cleanrl.py tests/test_external_integration_consolidated.py -v`):**
   - **Result:** **`26 passed in 34.43s`** (`0` failed, `0` skipped: `5` MiniWorld + `10` MiniGrid + `6` CleanRL + `5` Consolidated).
3. **Checkpoint Integrity, Dependencies & Offline Audits:**
   - `check_checkpoints_under("training/experiments")`: **`53 / 53` passed** (`weights_only=True` + `.sha256` sidecars: `47` MNEMOS + `6` external research).
   - `uv lock --check`: exit `0`; `audit_environment(".")`: `23` distributions, `0` copyleft flags, `0` missing `docker/requirements.lock` runtime imports; `audit_external_attributions(".")`: `5 / 5` repos pinned (`40`-char hex commits verified against local checkouts).
   - `run_release_checks(".")`: **`passed = True`** (`151` tracked/staged files, `25,369,003` bytes = `24.2 MB <= 1 GiB`, `0` untracked weight blobs, `0` LFS pointers, `0` ignored `submission/` files); `git check-attr filter` maps `*.pt`, `*.pth`, `*.pth.tar`, `*.tar` to `filter: lfs`.
4. **Official Validator (`uv run --no-sync python validate.py --device cuda`):**
   - **Result:** **`PASSED with 2 warning(s)`** (`contract 1.0.0-draft`, tracked size `24.2 MB of 1.0 GB`, `requirements.txt: no extra packages`, `DoomAgent` OK, `2.3s` init, `first 121 ms`, **`p50 3.0 ms`**, **`p99 5.7 ms`**, `1.7s` of `21.0s` budget, `~177 MB` peak GPU; `2` Windows-expected CPU-pinning & `/proc` RAM warnings).
   - Note: `MiniWorld-TMazeLeft-v0` compatibility check logged 1 non-fatal Gymnasium `PassiveEnvChecker` `UserWarning` about shared `info["goal_pos"]` dicts (`hardware.warnings == []`).
