# MNEMOS — Phase 6 Experimental Summary (Memory Research and Reliability)

## Experimental Environment
- Device: `cuda` (`NVIDIA GeForce RTX 3070 Laptop GPU`)
- PyTorch: `2.11.0+cu128` | Python: `3.13.18` | Git: `87f2b7f`

## Task 1 — Five-Seed Architecture Ablation (`memory_branch_puzzle`)
- Seeds: `[101, 102, 103, 104, 105]` | Steps per run: `20480` | Eval episodes/preset: `20`
- Parameter parity: `GRU = 250,250` vs `Memoryless MLP = 249,994`

| Architecture | Preset | Inference | Exit Rate (mean +/- SD) | Return (mean +/- SD) | Door Open Rate |
| --- | --- | --- | --- | --- | --- |
| `gru` | `memory_branch_puzzle` | sampled | 0.5600 +/- 0.2485 | 7.7936 +/- 1.0824 | 0.9900 +/- 0.0224 |
| `gru` | `memory_branch_puzzle` | deterministic | 0.4200 +/- 0.4396 | 5.4547 +/- 3.7851 | - |
| `gru` | `heldout_long_memory_branch` | sampled | 0.5100 +/- 0.3543 | 8.4696 +/- 1.8041 | 0.9400 +/- 0.0894 |
| `gru` | `heldout_long_memory_branch` | deterministic | 0.3200 +/- 0.3818 | 5.6481 +/- 3.1563 | - |
| `memoryless` | `memory_branch_puzzle` | sampled | 0.2800 +/- 0.3616 | 5.8354 +/- 1.9255 | 0.9500 +/- 0.1118 |
| `memoryless` | `memory_branch_puzzle` | deterministic | 0.0600 +/- 0.0822 | 3.6566 +/- 1.7825 | - |
| `memoryless` | `heldout_long_memory_branch` | sampled | 0.1600 +/- 0.1981 | 5.9110 +/- 1.2929 | 0.8600 +/- 0.1294 |
| `memoryless` | `heldout_long_memory_branch` | deterministic | 0.0100 +/- 0.0224 | 4.3064 +/- 1.5399 | - |

## Task 1 Individual Seed Results (Sampled Evaluation)
| Model | Seed | Seen Exit | Seen Return | Held-Out Exit | Held-Out Return | Train Wall (s) |
| --- | --- | --- | --- | --- | --- | --- |
| `gru` | 101 | 0.30 | 6.35 | 0.10 | 5.68 | 49.38 |
| `memoryless` | 101 | 0.65 | 7.91 | 0.15 | 6.10 | 47.91 |
| `gru` | 102 | 0.85 | 8.82 | 0.95 | 10.18 | 46.76 |
| `memoryless` | 102 | 0.05 | 4.83 | 0.10 | 6.10 | 46.50 |
| `gru` | 103 | 0.40 | 7.43 | 0.40 | 8.26 | 47.35 |
| `memoryless` | 103 | 0.00 | 3.85 | 0.05 | 4.85 | 47.70 |
| `gru` | 104 | 0.45 | 7.45 | 0.30 | 8.26 | 51.33 |
| `memoryless` | 104 | 0.70 | 7.90 | 0.50 | 7.87 | 51.04 |
| `gru` | 105 | 0.80 | 8.93 | 0.80 | 9.96 | 50.01 |
| `memoryless` | 105 | 0.00 | 4.69 | 0.00 | 4.63 | 50.14 |

## Task 2 — Delayed-Symbol-Recall Benchmark (Held-Out 4-Cue Sequences)
- Train sequences: `972` | Reserved held-out sequences: `324` (total `1,296`)
- Parameter counts: `GRU = 20,888` vs `Memoryless MLP = 20,760`

| Delay | GRU 0% Dist. (Held-Out Seq / Slot) | GRU 50% Dist. (Held-Out Seq / Slot) | GRU 100% Dist. (Held-Out Seq / Slot) | GRU 50% Dist. (Seen Seq) | Memoryless 0% Dist. (Held-Out Seq / Slot) |
| --- | --- | --- | --- | --- | --- |
| 2 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0000 / 0.1357 |
| 4 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0039 / 0.1523 |
| 8 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0078 / 0.1504 |
| 12 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0000 / 0.1123 |
| 16 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0000 / 0.1211 |
| 20 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0000 / 0.1387 |
| 24 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0000 / 0.1289 |
| 32 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0039 / 0.1387 |
| 48 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0039 / 0.1436 |
| 64 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 | 0.0000 / 0.1289 |

## Task 3 — Neural Memory Activation Analysis
- Symbol-recall probe (`seq [0, 0, 0, 2]` vs `[1, 1, 1, 4]`, delay=16): mean step delta cue=`4.8633`, distractor=`0.683`, blank=`0.2831`, query=`5.0994`; predictions correct: `True` / `True`.
- DOOM-contract puzzle probe (`North seed=1000` vs `South seed=1002`): shared-horizon L2 separation mean=`6.0213`, max=`10.0894`.

## Task 4 — Checkpoint Verification
- Preserved Phase 3-5 checkpoints verified: `6`
- New Phase 6 checkpoints verified: `12`
