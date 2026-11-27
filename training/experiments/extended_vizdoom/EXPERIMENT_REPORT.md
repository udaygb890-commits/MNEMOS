# MNEMOS — Extended ViZDoom Experimental Research Report

## 1. Execution Summary
- **Status:** `completed`
- **Total Environment Steps:** `49,152`
- **Completed Episodes:** `297`
- **Elapsed Wall Time:** `2443.15s`
- **Model Architecture:** `DoomPolicyNetwork` (`GRU`, `250,250` parameters, unchanged)

## 2. Preserved Checkpoint Inventory
| Path | Architecture | Size (bytes) | Verified | SHA-256 (prefix) |
| --- | --- | --- | --- | --- |
| `training/experiments/phase3_toy_nav/weights/agent.pt` | `DoomPolicyNetwork(GRU)` | 3,016,487 | True | `c99f443df6b7d70b` |
| `training/experiments/phase4_noncombat_doom/weights/agent.pt` | `DoomPolicyNetwork(GRU)` | 3,016,487 | True | `3c209d63b1fc1a01` |
| `training/experiments/phase5_ablation/weights/ablation_gru_memory.pt` | `DoomPolicyNetwork(GRU)` | 3,019,163 | True | `eccfdf7093190759` |
| `training/experiments/phase5_ablation/weights/ablation_memoryless_mlp.pt` | `unknown` | 3,016,563 | True | `77f034fed3da8866` |
| `training/experiments/phase5_ablation/weights/gru_door_ent0005.pt` | `DoomPolicyNetwork(GRU)` | 3,019,001 | True | `57eb991503892c19` |
| `training/experiments/phase5_ablation/weights/gru_door_ent01.pt` | `DoomPolicyNetwork(GRU)` | 3,018,893 | True | `ab5a421f4258c0e7` |
| `training/experiments/phase6_research/ablation/weights/gru_seed101.pt` | `DoomPolicyNetwork(GRU)` | 3,018,731 | True | `8ad6277e163de736` |
| `training/experiments/phase6_research/ablation/weights/gru_seed102.pt` | `DoomPolicyNetwork(GRU)` | 3,018,731 | True | `5bb588180378b154` |
| `training/experiments/phase6_research/ablation/weights/gru_seed103.pt` | `DoomPolicyNetwork(GRU)` | 3,018,731 | True | `eb4f5b2ca0e113a9` |
| `training/experiments/phase6_research/ablation/weights/gru_seed104.pt` | `DoomPolicyNetwork(GRU)` | 3,018,731 | True | `0b7947b6e4776d23` |
| `training/experiments/phase6_research/ablation/weights/gru_seed105.pt` | `DoomPolicyNetwork(GRU)` | 3,018,731 | True | `950001f92f57efac` |
| `training/experiments/phase6_research/ablation/weights/memoryless_seed101.pt` | `unknown` | 3,016,229 | True | `7072038f3ef57391` |
| `training/experiments/phase6_research/ablation/weights/memoryless_seed102.pt` | `unknown` | 3,016,229 | True | `0394f4dd981b9705` |
| `training/experiments/phase6_research/ablation/weights/memoryless_seed103.pt` | `unknown` | 3,016,229 | True | `95668286727744d4` |
| `training/experiments/phase6_research/ablation/weights/memoryless_seed104.pt` | `unknown` | 3,016,229 | True | `85e2b2dc437a1eb9` |
| `training/experiments/phase6_research/ablation/weights/memoryless_seed105.pt` | `unknown` | 3,016,229 | True | `12fd12cfa7ca9711` |
| `training/experiments/phase6_research/symbol_recall/weights/symbol_recall_gru.pt` | `DoomPolicyNetwork(GRU)` | 267,211 | True | `6fc531245734fbdb` |
| `training/experiments/phase6_research/symbol_recall/weights/symbol_recall_memoryless.pt` | `SymbolRecall(memoryless)` | 268,625 | True | `de952d6b0a2c4ef9` |

## 3. Baseline Evaluation (Frozen Checkpoints in Real ViZDoom)
| Model | Split | Mode | Exit Rate | Shaped Return | Doors | Keys |
| --- | --- | --- | --- | --- | --- | --- |
| `untrained_gru` | `familiar` | `deterministic` | 0.0000 (0/6) | 0.617 | 0.00 | 0.33 |
| `untrained_gru` | `familiar` | `sampled` | 0.0000 (0/6) | 0.767 | 0.17 | 0.33 |
| `untrained_gru` | `dev` | `deterministic` | 0.0000 (0/8) | 1.462 | 0.00 | 0.25 |
| `untrained_gru` | `dev` | `sampled` | 0.0000 (0/8) | 1.050 | 0.12 | 0.00 |
| `untrained_gru` | `unfamiliar` | `deterministic` | 0.0000 (0/10) | 0.550 | 0.00 | 0.20 |
| `untrained_gru` | `unfamiliar` | `sampled` | 0.0000 (0/10) | 0.700 | 0.00 | 0.20 |
| `phase3_toy_nav` | `familiar` | `deterministic` | 0.3333 (2/6) | 2.300 | 0.00 | 0.33 |
| `phase3_toy_nav` | `familiar` | `sampled` | 0.3333 (2/6) | 2.108 | 0.00 | 0.33 |
| `phase3_toy_nav` | `dev` | `deterministic` | 0.0000 (0/8) | 5.062 | 0.00 | 0.00 |
| `phase3_toy_nav` | `dev` | `sampled` | 0.0000 (0/8) | 5.213 | 0.00 | 0.25 |
| `phase3_toy_nav` | `unfamiliar` | `deterministic` | 0.0000 (0/10) | 3.940 | 0.00 | 0.40 |
| `phase3_toy_nav` | `unfamiliar` | `sampled` | 0.0000 (0/10) | 4.330 | 0.00 | 0.40 |
| `phase4_noncombat_doom` | `familiar` | `deterministic` | 0.3333 (2/6) | 1.240 | 0.00 | 0.33 |
| `phase4_noncombat_doom` | `familiar` | `sampled` | 1.0000 (6/6) | 7.027 | 0.67 | 0.33 |
| `phase4_noncombat_doom` | `dev` | `deterministic` | 0.0000 (0/8) | -0.750 | 0.00 | 0.00 |
| `phase4_noncombat_doom` | `dev` | `sampled` | 0.2500 (2/8) | 4.444 | 0.75 | 0.12 |
| `phase4_noncombat_doom` | `unfamiliar` | `deterministic` | 0.0000 (0/10) | -0.290 | 0.00 | 0.40 |
| `phase4_noncombat_doom` | `unfamiliar` | `sampled` | 0.3000 (3/10) | 6.038 | 0.80 | 0.60 |
| `phase5_gru_memory` | `familiar` | `deterministic` | 0.0000 (0/6) | -0.283 | 0.00 | 0.33 |
| `phase5_gru_memory` | `familiar` | `sampled` | 0.6667 (4/6) | 4.142 | 0.67 | 0.33 |
| `phase5_gru_memory` | `dev` | `deterministic` | 0.0000 (0/8) | -1.312 | 0.00 | 0.00 |
| `phase5_gru_memory` | `dev` | `sampled` | 0.0000 (0/8) | 2.888 | 0.50 | 0.25 |
| `phase5_gru_memory` | `unfamiliar` | `deterministic` | 0.0000 (0/10) | -1.670 | 0.00 | 0.20 |
| `phase5_gru_memory` | `unfamiliar` | `sampled` | 0.1000 (1/10) | 7.795 | 0.90 | 0.60 |

## 4. Extended Experiment Evaluation Trajectory (Frozen Snapshots)
| Step | Elapsed (s) | Split | Inference | Exit Rate | Return | Doors | Keys |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 185.8 | `familiar` | `deterministic` | 0.3333 | 1.240 | 0.00 | 0.33 |
| 0 | 185.8 | `familiar` | `sampled` | 1.0000 | 7.027 | 0.67 | 0.33 |
| 0 | 185.8 | `dev` | `deterministic` | 0.0000 | -0.750 | 0.00 | 0.00 |
| 0 | 185.8 | `dev` | `sampled` | 0.2500 | 4.444 | 0.75 | 0.12 |
| 0 | 185.8 | `unfamiliar` | `deterministic` | 0.0000 | -0.290 | 0.00 | 0.40 |
| 0 | 185.8 | `unfamiliar` | `sampled` | 0.3000 | 6.038 | 0.80 | 0.60 |
| 128 | 386.1 | `familiar` | `deterministic` | 0.3333 | 1.243 | 0.00 | 0.33 |
| 128 | 386.1 | `familiar` | `sampled` | 0.8333 | 5.540 | 0.67 | 0.33 |
| 128 | 386.1 | `dev` | `deterministic` | 0.0000 | -0.750 | 0.00 | 0.00 |
| 128 | 386.1 | `dev` | `sampled` | 0.1250 | 2.962 | 0.50 | 0.00 |
| 128 | 386.1 | `unfamiliar` | `deterministic` | 0.0000 | -1.070 | 0.00 | 0.20 |
| 128 | 386.1 | `unfamiliar` | `sampled` | 0.2000 | 6.247 | 0.60 | 0.60 |
| 16,512 | 1004.1 | `familiar` | `deterministic` | 0.3333 | 1.243 | 0.00 | 0.33 |
| 16,512 | 1004.1 | `familiar` | `sampled` | 1.0000 | 6.633 | 0.67 | 0.33 |
| 16,512 | 1004.1 | `dev` | `deterministic` | 0.0000 | -0.750 | 0.00 | 0.00 |
| 16,512 | 1004.1 | `dev` | `sampled` | 0.5000 | 4.589 | 0.75 | 0.00 |
| 16,512 | 1004.1 | `unfamiliar` | `deterministic` | 0.0000 | -1.070 | 0.00 | 0.20 |
| 16,512 | 1004.1 | `unfamiliar` | `sampled` | 0.4000 | 7.025 | 1.10 | 0.60 |
| 32,896 | 1634.8 | `familiar` | `deterministic` | 0.3333 | 1.387 | 0.00 | 0.33 |
| 32,896 | 1634.8 | `familiar` | `sampled` | 1.0000 | 6.932 | 0.67 | 0.33 |
| 32,896 | 1634.8 | `dev` | `deterministic` | 0.0000 | -1.050 | 0.00 | 0.00 |
| 32,896 | 1634.8 | `dev` | `sampled` | 0.3750 | 3.160 | 0.75 | 0.00 |
| 32,896 | 1634.8 | `unfamiliar` | `deterministic` | 0.0000 | -1.550 | 0.00 | 0.20 |
| 32,896 | 1634.8 | `unfamiliar` | `sampled` | 0.6000 | 8.034 | 1.00 | 0.60 |
| 49,152 | 2438.2 | `familiar` | `deterministic` | 0.3333 | 1.343 | 0.00 | 0.33 |
| 49,152 | 2438.2 | `familiar` | `sampled` | 0.8333 | 6.298 | 0.67 | 0.33 |
| 49,152 | 2438.2 | `dev` | `deterministic` | 0.0000 | -0.637 | 0.00 | 0.00 |
| 49,152 | 2438.2 | `dev` | `sampled` | 0.1250 | 2.985 | 0.25 | 0.00 |
| 49,152 | 2438.2 | `unfamiliar` | `deterministic` | 0.0000 | -0.410 | 0.00 | 0.40 |
| 49,152 | 2438.2 | `unfamiliar` | `sampled` | 0.2000 | 4.976 | 0.80 | 0.60 |

## 5. Final Per-Scenario ViZDoom Results (Sampled vs Deterministic & Failure Cases)
| Scenario | Split | Category | Mode | Exits | Return | Doors | Keys | Cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `familiar_corridor_exit` | `familiar` | `navigation` | `deterministic` | 2/2 (1.00) | 3.93 | 0.00 | 0.00 | 8.0 |
| `familiar_corridor_exit` | `familiar` | `navigation` | `sampled` | 2/2 (1.00) | 4.07 | 0.00 | 0.00 | 9.0 |
| `familiar_door_puzzle` | `familiar` | `door` | `deterministic` | 0/2 (0.00) | -0.75 | 0.00 | 0.00 | 6.0 |
| `familiar_door_puzzle` | `familiar` | `door` | `sampled` | 2/2 (1.00) | 6.70 | 1.00 | 0.00 | 16.0 |
| `familiar_key_door_puzzle` | `familiar` | `keycard` | `deterministic` | 0/2 (0.00) | 0.85 | 0.00 | 1.00 | 10.0 |
| `familiar_key_door_puzzle` | `familiar` | `keycard` | `sampled` | 1/2 (0.50) | 8.13 | 1.00 | 1.00 | 23.0 |
| `dev_two_door_maze` | `dev` | `multi_room` | `deterministic` | 0/2 (0.00) | -1.25 | 0.00 | 0.00 | 6.0 |
| `dev_two_door_maze` | `dev` | `multi_room` | `sampled` | 1/2 (0.50) | 2.29 | 1.00 | 0.00 | 22.0 |
| `dev_keycard_vault` | `dev` | `keycard` | `deterministic` | 0/2 (0.00) | -1.30 | 0.00 | 0.00 | 9.0 |
| `dev_keycard_vault` | `dev` | `keycard` | `sampled` | 0/2 (0.00) | 1.10 | 0.00 | 0.00 | 25.0 |
| `dev_memory_corridor_north` | `dev` | `memory` | `deterministic` | 0/2 (0.00) | 0.00 | 0.00 | 0.00 | 16.0 |
| `dev_memory_corridor_north` | `dev` | `memory` | `sampled` | 0/2 (0.00) | 4.28 | 0.00 | 0.00 | 44.5 |
| `dev_memory_corridor_south` | `dev` | `memory` | `deterministic` | 0/2 (0.00) | 0.00 | 0.00 | 0.00 | 16.0 |
| `dev_memory_corridor_south` | `dev` | `memory` | `sampled` | 0/2 (0.00) | 4.28 | 0.00 | 0.00 | 41.5 |
| `unseen_multi_room_detour` | `unfamiliar` | `multi_room` | `deterministic` | 0/2 (0.00) | -2.75 | 0.00 | 0.00 | 1.0 |
| `unseen_multi_room_detour` | `unfamiliar` | `multi_room` | `sampled` | 0/2 (0.00) | -1.40 | 1.00 | 0.00 | 27.0 |
| `unseen_blue_key_backtrack` | `unfamiliar` | `keycard` | `deterministic` | 0/2 (0.00) | 1.15 | 0.00 | 1.00 | 17.0 |
| `unseen_blue_key_backtrack` | `unfamiliar` | `keycard` | `sampled` | 0/2 (0.00) | 2.27 | 0.00 | 1.00 | 24.5 |
| `unseen_double_lock_sequence` | `unfamiliar` | `keycard` | `deterministic` | 0/2 (0.00) | -0.65 | 0.00 | 1.00 | 10.0 |
| `unseen_double_lock_sequence` | `unfamiliar` | `keycard` | `sampled` | 2/2 (1.00) | 15.86 | 2.00 | 2.00 | 30.5 |
| `unseen_memory_fork_north` | `unfamiliar` | `memory` | `deterministic` | 0/2 (0.00) | 0.10 | 0.00 | 0.00 | 20.0 |
| `unseen_memory_fork_north` | `unfamiliar` | `memory` | `sampled` | 0/2 (0.00) | 4.00 | 0.50 | 0.00 | 50.0 |
| `unseen_memory_fork_south` | `unfamiliar` | `memory` | `deterministic` | 0/2 (0.00) | 0.10 | 0.00 | 0.00 | 20.0 |
| `unseen_memory_fork_south` | `unfamiliar` | `memory` | `sampled` | 0/2 (0.00) | 4.15 | 0.50 | 0.00 | 56.5 |

## 6. Temporal Memory Evidence in ViZDoom (`unseen_memory_fork_north` vs `_south`)
- North cue visibility trace (steps `0..9`): `[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]`
- South cue visibility trace (steps `0..9`): `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]`
- GRU hidden L2 separation at step 0: `0.2887`
- GRU post-occlusion (steps >= 8, cue sealed by shutter) separation mean: `1.0717`, max: `3.9057`

## 7. Hardware & Safety Measurements
- CPU utilization: mean `20.4%`, max `32.2%`
- GPU utilization: mean `24.3%`, max `54.0%`
- GPU temperature: mean `63.9C`, max `65.0C`
- System RAM used: `14979.0–15299.0 MB` (process RSS `1402.8 MB`)
- PyTorch peak CUDA allocation: `23.4 MB`
- Recorded errors/warnings: `0`

## 8. Scope Boundaries & Honest Technical Limitations
- All experiments used monster-free navigation, door, keycard, and occlusion-memory ViZDoom puzzles only.
- **Official Tier 2 / Tier 3 maps have not been evaluated or mastered.** Held-out `unfamiliar` results above quantify zero-shot performance exclusively within our independent non-combat ViZDoom suite.
- Deterministic thresholding `(logits > 0.0)` omits stochastic exploration and can remain sensitive to `USE` rising-edge boundary logits.
