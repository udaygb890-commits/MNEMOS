# Third-Party Licenses & Dependency Audit (`THIRD_PARTY_LICENSES.md`)

Verified **offline** on branch `integration/keystone-mnemos` via `training/license_audit.py` (`importlib.metadata`, `docker/requirements.lock`, `submission/requirements.txt`, `submission/*.py` AST scan) plus documented upstream reference audits consolidated from `KEYSTONE-DOOM/docs/research-and-license-audit.md` and `transfer/licenses/EDBEECHING_LICENSE.txt`.

> Zero network requests were required for package/compliance verification. Unknown or missing licenses are labeled honestly rather than assumed permissive.

---

## 1. Active Runtime & Dev Packages (`uv` `.venv` — `23` Distributions)

Generated directly from `training/docgen.py::generate_runtime_license_markdown(".")`:

| Distribution | Version | License Metadata | In `docker/requirements.lock` | Risk Classification |
| --- | --- | --- | --- | --- |
| `cloudpickle` | `3.1.3` | BSD-3-Clause | yes | `permissive_or_weak_copyleft` |
| `colorama` | `0.4.6` | BSD License | no (dev/extra) | `permissive_or_weak_copyleft` |
| `doom-env` | `1.0.0.dev0` | UNKNOWN | yes | `unverified` *(local official template editable package; no LICENSE file in starter template)* |
| `Farama-Notifications` | `0.0.6` | MIT License | yes | `permissive_or_weak_copyleft` |
| `filelock` | `4.2.4` | MIT | yes | `permissive_or_weak_copyleft` |
| `fsspec` | `2026.9.0` | BSD-3-Clause | yes | `permissive_or_weak_copyleft` |
| `gymnasium` | `1.4.0` | MIT License | yes | `permissive_or_weak_copyleft` |
| `iniconfig` | `2.3.1` | MIT | no (dev/extra) | `permissive_or_weak_copyleft` |
| `Jinja2` | `3.1.6` | BSD License | yes | `permissive_or_weak_copyleft` |
| `MarkupSafe` | `3.0.3` | BSD-3-Clause | yes | `permissive_or_weak_copyleft` |
| `mpmath` | `1.3.0` | BSD | yes | `permissive_or_weak_copyleft` |
| `networkx` | `3.7` | BSD-3-Clause | yes | `permissive_or_weak_copyleft` |
| `numpy` | `2.5.5` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | yes | `permissive_or_weak_copyleft` |
| `packaging` | `26.4` | Apache-2.0 OR BSD-2-Clause | yes | `permissive_or_weak_copyleft` |
| `pluggy` | `1.7.0` | MIT | no (dev/extra) | `permissive_or_weak_copyleft` |
| `pygame-ce` | `2.5.8` | LGPL v2.1 | yes | `permissive_or_weak_copyleft` *(used only in research visualization under `training/`, never imported by `submission/`)* |
| `Pygments` | `2.21.0` | BSD-2-Clause | yes | `permissive_or_weak_copyleft` |
| `pytest` | `9.2.0` | MIT | no (dev/extra) | `permissive_or_weak_copyleft` |
| `setuptools` | `78.1.0` | MIT License | yes | `permissive_or_weak_copyleft` |
| `sympy` | `1.14.0` | BSD | yes | `permissive_or_weak_copyleft` |
| `torch` | `2.11.0+cu128` | BSD-3-Clause | yes | `permissive_or_weak_copyleft` |
| `typing_extensions` | `4.16.0` | PSF-2.0 | yes | `permissive_or_weak_copyleft` |
| `vizdoom` | `1.3.3` | MIT License | yes | `permissive_or_weak_copyleft` *(bundled FreeDoom2 IWAD assets follow Freedoom BSD-3-Clause terms)* |

- **`submission/` Runtime External Imports:** `['numpy', 'torch']` (both satisfied by official base image `docker/requirements.lock`).
- **`submission/requirements.txt`:** `0` extra packages (`errors = []`).
- **Strong-copyleft (`GPL`/`AGPL`) packages installed:** `[]` (`0`).

---

## 2. Upstream External References Audited in `KEYSTONE-DOOM`

Retained here strictly as compliance & attribution documentation — **no third-party source files or checkpoints from these projects were integrated into `MNEMOS`**:

| Upstream Reference | Verified License Status (from `KEYSTONE-DOOM` Audit) | Integration Decision in `MNEMOS` | Compliance Note |
| --- | --- | --- | --- |
| `Reinforce-SST/devforge-doom-template` (official starter) | **No LICENSE / NOTICE found** (`UNKNOWN` in `doom-env` metadata) | Competition foundation (unmodified `env/`, `validate.py`, `docs/`) | Cite starter URL; do not mislabel as MIT without organizer grant. |
| `edbeeching/3d_control_deep_rl` | **MIT License** (`Copyright (c) 2019 Ed Beeching`) | **Rejected for integration** | KEYSTONE `transfer/cnn_adapter.py` & `find_return_11.pth.tar` excluded per Section 5 policy & LFS/legacy stack issues. |
| `callumhay/vizdoom_ppo_rnd` | **MIT License** (`Copyright (c) 2022 Callum Hay`) | **Literature reference only (Rejected for code)** | Privileged inputs (`POSITION_*`, HUD keycard pixels) & outdated ViZDoom/Gym pins. |
| `vwxyzjn/cleanrl` | **MIT** in `LICENSE`, GitHub API `NOASSERTION` (appended multi-library notices) | **Rejected for code** | Custom MNEMOS `PPOTrainer` cleaner & tailored to recurrent `Dict` obs + masking. |
| `google-research/episodic-curiosity` | **Apache-2.0** root + MIT subdirs + **`GPL v2` inside `third_party/dmlab`** | **Concept reference only (Rejected for code)** | GPL-2.0 `dmlab` contamination risk + TF1 stack incompatible with DevForge container. |
| `ViZDoomBot/stable-baselines-agent` | **None found** | **Rejected** | No license grant; legacy TF1/SB2. |
| `Neural Map` (arXiv:1702.08360) | arXiv `nonexclusive-distrib/1.0` (paper preprint only) | **Paper citation only** | No verified official software license; metric position write-addressing unavailable at evaluation. |

---

## 3. External Research Integration Sprint (`CleanRL`, `MiniWorld`, `MiniGrid`)

Verified **offline** against the local upstream checkouts under `_external_repos/` and recorded programmatically in `training/external/provenance.py` (`SOURCE_PROVENANCE`) and `training/license_audit.py::audit_external_attributions()`. Host repositories: **`MNEMOS`** pinned at `87f2b7fa33ffadd52b080da2d426b7e2f851654e` (`87f2b7f`) and **`KEYSTONE-DOOM`** pinned at `f6465bad5dc9d6991a926b82dcb1b3724866415f` (`f6465ba`, unmodified).

### 3.1 Consolidated Provenance, License & Disposition Summary

| Upstream Project | Pinned Commit (40-char SHA) | License File vs. Metadata Verification | Integration Target & Scope | Attribution Notice |
| --- | --- | --- | --- | --- |
| **`CleanRL`** (`vwxyzjn/cleanrl`) | `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb` (`fe8d8a0`) | **`LICENSE` primary MIT** (lines 1–21) + **`pyproject.toml` `"MIT"`**; **automated scanners report `NOASSERTION`** due to appended third-party blocks (lines 24–316). Only **MIT-licensed** PPO scripts were adapted. | `training/external/cleanrl_utils.py` (pure PyTorch/NumPy/stdlib; available in both `MNEMOS/.venv` & `_ext_research_venv`; `training/ppo.py` & `submission/` untouched) | `Copyright (c) 2019 CleanRL developers` (MIT License) |
| **`MiniWorld`** (`Farama-Foundation/Miniworld`) | `c660156dd73994e55ad81a4e2925582399446aba` (`c660156`) | **Clean Apache-2.0** in root lowercase `license` (179 lines) and `setup.py` (`license="Apache"`, installed `miniworld==2.1.0` metadata `Apache`); **`README.md` line 36 still says `"MIT license"`** and `setup.py` `license_files=("LICENSE",)` has case mismatch. | `training/external/miniworld_lab.py` (isolated in `_ext_research_venv` with `pyglet==1.5.31`; excluded from `MNEMOS/.venv`, `docker/requirements.lock`, and `submission/`) | `Copyright (c) 2019 Maxime Chevalier-Boisvert; Copyright (c) 2022 Farama Foundation` (Apache-2.0) |
| **`MiniGrid`** (`Farama-Foundation/Minigrid`) | `9b3916d7f6e32a6e6255a25894783ed5e18c43c7` (`9b3916d`) | **Verified discrepancy:** root `LICENSE` (40 lines) is an **Apache-2.0 excerpt/patch artifact** (contains `@@ -154,49 +194,23 @@` on line 18, truncated between Section 1 & Sections 8–9, no copyright owner lines), whereas `pyproject.toml` and installed `minigrid==3.2.0` declare **`MIT License`**. | `training/external/minigrid_memory_lab.py` (isolated in `_ext_research_venv` CPU-only; excluded from `MNEMOS/.venv`, `docker/requirements.lock`, and `submission/`) | `Farama-Foundation/Minigrid` (v3.2.0 metadata: MIT License; upstream `LICENSE` file at `9b3916d7` contains Apache-2.0 excerpt) |

### 3.2 `CleanRL` Multi-Notice Audit (`fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`)

- **Primary MIT Notice (`_external_repos/cleanrl/LICENSE`, lines 1–21):**
  > `Copyright (c) 2019 CleanRL developers` — Standard MIT License grant (reproduced verbatim inside `training/external/cleanrl_utils.py`).
- **Why automated scanners flag `NOASSERTION` (`_external_repos/cleanrl/LICENSE`, lines 24–316):**
  - Lines 26–45 (`ppo_procgen.py`, `ppg_procgen.py`): `AIcrowd/neurips2020-procgen-starter-kit` — Apache-2.0 template with unfilled `Copyright [yyyy] [name of copyright owner]` (**Not used**).
  - Lines 48–71 (`ddpg_continuous_action.py`, `td3_continuous_action.py`): `sfujim/TD3` — MIT (`Copyright (c) 2020 Scott Fujimoto`) (**Not used**).
  - Lines 74–217 (`sac_continuous_action.py`): `haarnoja/sac` BSD-2-Clause (`Copyright (c) 2017, 2018 The Regents of the University of California`) + MIT notices from `openai/spinningup`, `DLR-RM/stable-baselines3`, `denisyarats/pytorch_sac`, `pranz24/pytorch-soft-actor-critic` (**Not used**).
  - Lines 221–268 (`CONTRIBUTING.md`): `entity-neural-network/incubator` MIT + `Stable-Baselines-Team/stable-baselines3-contrib` MIT (**Not used**).
  - Lines 272–293 (`ppo_continuous_action_isaacgym.py`): `NVIDIA CORPORATION & AFFILIATES` SPDX `MIT` (**Not used**).
  - Lines 297–316 (`qdagger_dqn_atari_*`): `google-research/reincarnating_rl` — Apache-2.0 template with unfilled copyright line (**Not used**).
- **Integrated MIT-Only Components (`training/external/cleanrl_utils.py`):**
  - Adapted solely from MIT-licensed `cleanrl/ppo.py`, `cleanrl/ppo_atari_lstm.py`, `cleanrl/ppo_continuous_action.py`, and `cleanrl/ppo_rnd_envpool.py`: `orthogonal_init`, `init_actor_critic_heads`, `explained_variance`, `RunningMeanStd`, `NormalizeRewardRMS`, `compute_ppo_diagnostics`, `ClippedExperimentSpec`, and `SeedBundle` / `reproducible_seed_bundle`.
- **Rejected CleanRL Dependencies & Components:**
  - `tyro`, `wandb`, `tensorboard`, `envpool>=0.6.4,<0.7`, `gym==0.23.1`, `gymnasium==0.29.1`, `torch==2.4.1`, `requires-python >=3.8,<3.11`, `atari_wrappers` / `FrameStack` / `cv2` / `ale-py`, Atari 84×84 `Conv2d+LSTM+Categorical` agent, cloud/optuna/huggingface/plotting CLI utilities (`reproduce.py`, `resume.py`, `submit_exp.py`, `docker_build.py`, `docker_queue.py`, `tuner.py`, `huggingface.py`, `plot.py`), unsafe `torch.load` without `weights_only=True` (`cleanrl_utils/evals/ppo_eval.py`), and all Apache-2.0 / BSD-2-Clause scripts.

### 3.3 `MiniWorld` (`c660156dd73994e55ad81a4e2925582399446aba`)

- **License Verification:** `_external_repos/Miniworld/license` contains the full 179-line **Apache License, Version 2.0** (`Copyright (c) 2019 Maxime Chevalier-Boisvert`, `Copyright (c) 2022 Farama Foundation`). Note the minor upstream documentation/packaging artifacts: `README.md` line 36 still states `- Provided under a permissive MIT license` and `setup.py` declares `license="Apache"` with `license_files=("LICENSE",)` (uppercase vs. lowercase `license` on disk).
- **Integrated Components (`_ext_research_venv` isolated sandbox):** `training/external/miniworld_lab.py` (`MiniWorldCNNGRU`, `NON_VIOLENT_MINIWORLD_ENVS`, `close_miniworld_env` + Windows `AsyncVectorEnv` `shadow_window` cleanup, RGB-only `compute_red_beacon_potential_batch`), SHA-256 `weights_only=True` checkpoints (`miniworld_baseline.pt`, `miniworld_trained.pt`).
- **Rejected / Excluded Items:** `MiniWorld-CollectHealth-v0` (health-decay death loop & 8-action inventory), manipulation/unrelated envs (`PickupObjects`, `PutNext`, `RoomObjects`, `Sidewalk`, `Sign`, `YMaze*`, `Maze-v0`), privileged `info["goal_pos"]` reference in `MiniWorld-TMaze*`, `pyglet<2.0` (`1.5.31`) inside `MNEMOS/.venv` or `docker/requirements.lock`, and any weight transfer into `submission/`.

### 3.4 `MiniGrid` (`9b3916d7f6e32a6e6255a25894783ed5e18c43c7`)

- **License Verification & Discrepancy Note:** `_external_repos/Minigrid/LICENSE` is a **40-line Apache-2.0 excerpt/patch artifact** containing a literal unified-diff hunk header (`@@ -154,49 +194,23 @@` at line 18, truncated between Section 1 and Sections 8–9 with no copyright owner lines), whereas `_external_repos/Minigrid/pyproject.toml` declares `license = { text = "MIT License" }` and `"License :: OSI Approved :: MIT License"` (and installed `minigrid==3.2.0` in `_ext_research_venv` reports `MIT License`). Both Apache-2.0 and MIT are permissive; the discrepancy is documented verbatim rather than hidden.
- **Integrated Components (`_ext_research_venv` isolated CPU sandbox):** `training/external/minigrid_memory_lab.py` (`CompactMiniGridObsWrapper` / `encode_minigrid_obs` 984-D tensor, `MiniGridGRUPolicy` vs `MiniGridMemorylessPolicy`, CPU PPO runner, read-only `probe_doom_agent_reset_lifecycle`), 4 SHA-256 `weights_only=True` checkpoints (`gru_memory.pt`, `mlp_baseline.pt`, `gru_doorkey.pt`, `mlp_doorkey.pt`).
- **Rejected / Excluded Items:** `minigrid.wrappers.FlatObsWrapper` (`2,835-D` vector), `minigrid>=3.2.0` runtime coupling in `MNEMOS/.venv` / `submission/`, hazardous/adversarial/BabyAI environments (`LavaGap`, `Crossing`, `DynamicObstacles`, `ObstructedMaze`, `BabyAI`), and any weight transfer into `submission/`.

- **Offline Attribution Audit (`audit_external_attributions(".")`):** `source_count = 5`, `copyleft_flagged = []` (`0` strong-copyleft external sources), all commit pins verified against `cleanrl_audit.json`, `minigrid_results.json`, and `THIRD_PARTY_LICENSES.md`.
