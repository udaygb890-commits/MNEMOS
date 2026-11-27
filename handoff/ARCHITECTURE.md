# Architecture Documentation (`ARCHITECTURE.md`)

*(Conceptual architectural overview only; executable competition-agent implementations and weight files are excluded by transfer policy.)*

---

## 1. Visual Overview
Refer to included visual diagrams:
- `diagrams/architecture_diagram.png` — End-to-end sensor-to-action network & strict `training/` vs. `submission/` isolation.
- `diagrams/ppo_bptt_lifecycle.png` — Episode termination, `128`-step rollout truncation diagnostics, BPTT hidden masking, and `+use` edge mechanics.

```mermaid
flowchart LR
    ENV["doom_env Observation Dict"] --> PREP["Fixed Preprocessing (1,041 float32, 0 params)"]
    PREP --> ENC["MLP Encoder: Linear(1041->128)+ReLU -> Linear(128->128)+ReLU (149,888 params)"]
    ENC --> GRU["GRUCell(128 -> 128) Memory (99,072 params)"]
    H0["Episode State h_(t-1) (Zeroed on reset / done)"] --> GRU
    GRU --> PI["Policy Head: Linear(128 -> 9) Bernoulli logits (1,161 params)"]
    GRU --> V["Value Head (Training Critic): Linear(128 -> 1) V(s) (129 params)"]
    PI --> ACT["MultiBinary(9) Action Vector"]
```

---

## 2. Observation-Processing Interface (`1,041` Features, Zero Parameters)
Rather than ingesting `120x160` RGB pixels with heavy convolutional backbones (costly on a 1-CPU / 2-GB VRAM budget), MNEMOS consumes the ego-centric structured sensor channels directly from `doom_env`:
1. **`vitals` (`17` float32):** Player health, armor, weapon slot, 4 ammo counters, 6 keycard/skullcard binary possession flags, and ego-frame velocities (`vel_forward`, `vel_right`, `vel_up`).
2. **`rays` (`64 + 64 * 6 = 448` float32):** `64` horizontal 360-degree raycasts (range `1024` units). Normalized distances are clamped to `[0, 1]` and concatenated with 6-class one-hot hit types (`none`, `wall`, `door`, `locked_door`, `enemy`, `item`).
3. **`visible_entities` (`32 * 5 + 32 * 12 + 32 = 576` floats; total `17 + 448 + 576 = 1,041`):** Up to `32` FOV/line-of-sight entity slots sorted nearest-first with `[distance/1024, sin(rel_ang), cos(rel_ang), rel_vf, rel_vr]` (`160`), one-hot `ENTITY_TYPES` (`12` classes × `32` = `384`), and binary presence masks (`32`).
4. **Numerical sanitization:** Every numeric tensor applies `nan_to_num` sanitization, and padding entity slots (`mask == 0`) are strictly zeroed using `torch.where` (eliminating `0 * inf -> NaN` hazards). CPU and CUDA preprocessing produce bit-identical tensors (`max diff = 0.0`).

---

## 3. Neural Model & Parameter Budget (`250,250` Scalar Parameters)
| Layer / Submodule | Dimensions | Learnable Parameters | Notes |
| --- | --- | --- | --- |
| **Encoder Layer 1** | `Linear(1041, 128) + ReLU` | `133,376` | Compresses structured vitals/rays/entities |
| **Encoder Layer 2** | `Linear(128, 128) + ReLU` | `16,512` | Non-linear spatial representation |
| **Recurrent Core** | `GRUCell(128, 128)` | `99,072` | Maintains temporal history across occlusions/rooms |
| **Policy Head (Actor)** | `Linear(128, 9)` | `1,161` | Independent Bernoulli logits for `MultiBinary(9)` |
| **Value Head (Critic)** | `Linear(128, 1)` | `129` | Scalar state-value estimate for PPO GAE only |
| **Total** | Float32 (`~1.001 MB`) | **`250,250`** | Inference fits in `< 1 ms` CPU & `< 25 MB` VRAM |

---

## 4. Actor-Critic & Custom Recurrent PPO Architecture
- **Action parametrization:** `9` independent Bernoulli distributions over ViZDoom buttons (`MOVE_FORWARD`, `MOVE_BACKWARD`, `MOVE_LEFT`, `MOVE_RIGHT`, `TURN_LEFT`, `TURN_RIGHT`, `ATTACK`, `USE`, `SELECT_NEXT_WEAPON`). During non-combat research, combat heads `[6, 8]` are zeroed at rollout and **masked out of `log_prob` and `entropy`** inside `PPOTrainer` so disabled heads cannot drift.
- **Recurrent Rollout Storage:** The buffer records `(obs_t, h_before_t, act_t, logp_t, rew_t, done_t, value_t)`. Note specifically storing `h_before_t` (the hidden state *before* step `t` runs) lets random shuffling of `seq_len` chunks during BPTT start cleanly without running from `t = 0`.
- **BPTT Boundary Masking:** Inside each `seq_len` chunk, for every `t > 0`, `h = h * (1.0 - done_seq[t - 1])` zeroes hidden memory at every `term` or `trunc` transition inside the chunk, matching rollout execution step-for-step within `<= 1e-5`.
- **GAE & Advantage Normalization:** Computes `GAE(gamma, lambda)` backward over full rollouts respecting `1 - dones[t]`, then normalizes advantages globally across the buffer before chunk shuffling.
- **Stabilization Extensions (Opt-In):** Supports Dual-Clip PPO (`max(clip_obj, c * adv)` when `adv < 0`), per-minibatch `target_kl` early stopping (including skipping stale minibatches), and symmetric `log_ratio` clamping prior to exponentiation.

---

## 5. Checkpoint Management & Integrity
- Every checkpoint stores `model_state_dict`, optional `optimizer_state_dict`, and structured `metadata` (`step`, `architecture`, config snapshot).
- Saves write atomically (`*.tmp -> replace`) alongside a `<ckpt>.sha256` sidecar file verified on reload (`verify_checkpoint`).
- Evaluation-side loading explicitly validates against unpulled Git LFS pointer files (`< 256` bytes starting with `version https://git-lfs`) and uses `torch.load(..., weights_only=True)`.

---

## 6. Training vs. Inference Separation & Module Responsibilities
```mermaid
flowchart TB
    subgraph TR["training/ (Research, Non-Exported)"]
        T1["ppo.py / rollout.py: Custom Recurrent PPO & GAE"]
        T2["wad_builder.py: Monster-Free UDMF WAD Generator"]
        T3["extended_runner.py / spatial_research.py: Research Runners"]
        T4["behavioural_investigation.py / live_viewer.py: Visual Traces"]
        T5["hardware_monitor.py / checkpoint.py: Safety & SHA-256"]
    end
    subgraph SUB["submission/ (Competition Contract Only)"]
        S1["agent.py: DoomAgent (__init__, reset, act)"]
        S2["model.py / preprocessing.py / config.py"]
    end
    subgraph OFF["env/ & validate.py (Read-Only Official Contract)"]
        E1["doom_env Wrapper, Sensors & Limits"]
        E2["validate.py Scorer Mirror"]
    end
    TR -. "No reverse import allowed" .- SUB
    E1 --> TR
    E1 --> SUB
    E2 --> SUB
```
- **Hard architectural firewall:** Automated tests verify that `submission/` **never imports `training/`**, keeps inference completely standalone, and receives weights **only** via deliberate, verified manual promotion (never automatic transfer).
- **Module separation inside `training/`:** Abstract gridworld/symbol benchmarks (`toy_env.py`, `toy_puzzle_env.py`, `memory_benchmark.py`) remain strictly independent of ViZDoom UDMF puzzle tools (`wad_builder.py`, `extended_runner.py`, `behavioural_investigation.py`).
