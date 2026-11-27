# Project Overview (`PROJECT_OVERVIEW.md`)

## 1. Objectives
**MNEMOS** is a custom recurrent Reinforcement Learning research project built for **DevForge Track 1 ("Can It Play DOOM?")**, targeting agents capable of navigating unseen 3D ViZDoom environments zero-shot under strict compute, memory, and policy-learning rules (decisions purely from trained neural parameters—no `A*`, rule trees, or aimbots).

Due to strict progressive scoping and stabilization audits, **all MNEMOS experiments to date have focused exclusively on foundational infrastructure, recurrent memory validation, numerical stabilization, and isolated monster-free 3D puzzle environments** (navigation, normal doors, keycards, locked doors, and shutter-occluded temporal memory forks).

---

## 2. Technology Stack
| Component | Verified Version / Tool | Role |
| --- | --- | --- |
| **Language Runtime** | Python `3.13.18` | Core implementation & tooling |
| **Package Manager** | `uv 0.13.10` | Reproducible locked environments (`uv run --no-sync`) |
| **Deep Learning** | PyTorch `2.11.0+cu128` (`CUDA 12.8`) | Custom actor-critic neural network & recurrent PPO |
| **Simulator Engine** | ViZDoom `1.3.3` (`freedoom2.wad`) | 3D Doom engine (`env/doom_env`, contract `1.0.0-draft`) |
| **RL Wrapper / Array Math** | Gymnasium `1.4.0`, NumPy `2.5.5` | Observation/action contract & geometry extraction |
| **Visualization** | `pygame-ce 2.5.8` (headless SDL `dummy`) | Storyboard PNGs, APNG gameplay capture, & metrics plots |
| **Version Control / Weights** | Git + Git LFS `3.7.1` | LFS pointer rules in `.gitattributes` for `*.pt` weights |

---

## 3. Development History & Experimental Timeline
1. **Phases 1–2 (Contract & Foundation):** Audited official `doom_env` contract, verified ego-centric observation preprocessing (`1,041` features), implemented SHA-256 checkpoint verification, `DoomPolicyNetwork` (`250,250` parameters), custom `RolloutBuffer`, and `PPOTrainer`.
2. **Phase 3 (Synthetic Navigation Verification):** Trained custom recurrent PPO on an isolated toy gridworld (`16,384` steps, `35.6s`), raising navigation completion from `0%` to `90%–100%` and validating checkpoint restoration.
3. **Phase 4 (Official Wrapper & Non-Combat Compatibility):** Validated preprocessing, `agent.reset()` determinism, CPU/CUDA parity, latency/VRAM budgets, and short non-combat `doom_env` fixture learning (`6,144` steps).
4. **Phase 5–6 (Memory Research & Ablation Reliability):** Conducted controlled 5-seed parameter-matched `GRU` (`250,250` params) vs. `Memoryless MLP` (`249,994` params) toy-puzzle ablations, delayed-symbol-recall benchmarks (delays `2..64`, up to `100%` distractors), and GRU hidden-state activation/heatmap analyses.
5. **Extended ViZDoom Non-Combat Research (`49,152` steps):** Built custom monster-free ZDoom UDMF WAD generator (`training/wad_builder.py`) across `familiar`, `dev`, and held-out `unfamiliar` (`unseen_*`) scenarios. Peak sampled unfamiliar exit rate reached `60.0%` (`2`-seed) / `53.33%` (`3`-seed) at step `32,896` before severe KL/gradient spikes (`569,494` KL, `11.82M` grad norm) collapsed performance to `20.0%` by step `49,152`.
6. **Stabilization Audit & Post-Stabilization Run (`32,768` steps):** Diagnosed and fixed combat-head log-prob mismatch, negative-advantage PPO ratio blow-up, and silent rollout-truncation metric bias (`EpisodeAccountingTracker`). Post-stabilization re-training eliminated KL/gradient explosions (`kl <= 0.024`, `grad <= 28.5`) while exposing two new failure mechanisms: entropy collapse after head masking and exploration-cell reward hacking (`256/256` `128`-step rollouts truncated incomplete episodes).
7. **Direct ViZDoom Behavioural Investigation (`216` Episodes + Visual Footage):** Recorded complete lifecycle traces, APNG videos, and 6-frame storyboards across frozen checkpoints (`phase4_baseline`, `extended_32896`, `post_stab_latest`), isolating exact deterministic `+use` edge latches, keycard vault stalls, memory-fork misrouting, shaped-reward rank inversions, and an auto-closing door bounce penalty bug.
8. **Software Correctness & Independent Procedural Spatial Research (`48,640` Steps, `0` Cutoffs):** Verified `16/16` targeted non-combat lifecycle/BPTT/reward checks cleanly, then ran an isolated procedural 3D puzzle curriculum on persistent ViZDoom episodes (`233` completed episodes, `0` rollout cutoffs), recovering shaped-reward integrity (`corr 0.6242`), post-occlusion GRU memory separation (`mean 1.397`), and unfamiliar sampled exits (`20.0%`) while exposing remaining deterministic `+use` release inertia (`0%` deterministic doors).

---

## 4. Implementation Status Summary
| Completed Components | Incomplete / Unstarted Components |
| --- | --- |
| Observation preprocessor (`1,041` dim, NaN/Inf hardened) | Combat aiming, enemy tracking, projectile evasion (Tier 1) |
| Compact `250,250`-param GRU Actor-Critic architecture | Combined combat + puzzle multi-room generalization (Tier 4) |
| Custom recurrent PPO with Dual-Clip, KL stop & action masking | Trained weights committed via Git LFS in `submission/weights/` |
| SHA-256 checkpoint integrity verification & LFS stub guard | Full `validate.py --docker` verification on Linux container image |
| Non-combat UDMF procedural WAD compiler & APNG visual tracer | Reliable deterministic `+use` door pulsing on trained ViZDoom weights |
| Hardware monitor & episode cutoff accounting tracker | |

---

## 5. High-Level Architecture Diagram Reference
See `diagrams/architecture_diagram.png` for the full dataflow between the `doom_env` dictionary observation, fixed preprocessing, MLP+GRU policy/value network, and the strict firewall separating `training/` research infrastructure from the evaluation-time `submission/` boundary.
