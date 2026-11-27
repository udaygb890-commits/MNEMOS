# Engineering Decisions & Rationale (`ENGINEERING_DECISIONS.md`)

This document records *why* key architectural, algorithmic, and operational choices were made during MNEMOS development and what trade-offs emerged in practice.

---

## 1. Compact Sensor Inputs (`1,041` dims) vs. Raw Pixel CNNs
- **Decision:** Encode `doom_env`'s ego-centric `vitals` (`17`), `64`-ray distance+type (`448`), and masked `visible_entities` (`576`) into a flat `1,041`-dim vector while setting `render_buffers=False` during headless RL rollouts.
- **Rationale:** Evaluation enforces **1 CPU thread** (`OMP_NUM_THREADS=1`), **2 GB VRAM**, and a **`40 ms/step` compute budget**. Skipping pixel rendering accelerates simulator stepping dramatically during RL and cuts `DoomPolicyNetwork` inference to **`0.17 ms` median on 1 CPU thread** (1,000-step benchmark).
- **Trade-off / Caution:** Raycasts only detect *movement-blocking* geometry (`walls`, `doors`, `locked_doors`, `enemies`, `items`). Floor switches, cosmetic exit signs, or ceiling shutters open above player height (`56` units) are NOT distinguishable purely from movement raycast types unless marked by items/entities or elevation cues. Visual RGB/depth buffers remain available in the observation dict if spatial textures are needed later.

---

## 2. `GRUCell(128)` Memory vs. Memoryless MLP / Frame Stacking
- **Decision:** Use a single recurrent `GRUCell(128, 128)` after the 2-layer ReLU encoder, reset explicitly via `agent.reset()` between episodes and masked on `done` boundaries in BPTT.
- **Rationale:** Hidden evaluation Tier 2–4 maps require remembering keycard/switch/branch cues after doors close or sightlines are occluded. Fixed frame stacking cannot bridge delays longer than its window and breaks on variable-duration exploration loops.
- **Evidence:** Phase 6 multi-seed ablation verified GRU achieved **`2x–3x` higher completion (`0.56 +/- 0.25` vs `0.28 +/- 0.36` seen; `0.51` vs `0.16` held-out)** and **`100%` sequence recall up to delay `64` with `100%` distractors** (vs `<= 0.8%` for a parameter-matched MLP).
- **Remaining Gap:** Memory representation alone does not guarantee behavioral execution in ViZDoom—a policy can show strong post-occlusion GRU L2 separation (`0.28–3.91`) yet still turn into the wrong fork (`extended_32896` solved `2/3` south fork vs `0/3` north fork).

---

## 3. Independent Bernoulli `MultiBinary(9)` Action Heads
- **Decision:** Predict `9` independent Bernoulli logits directly matching `doom_env`'s `MultiBinary(9)` space rather than pruning into macro discrete combos.
- **Rationale:** Preserves simultaneous movement + turning + strafing + `USE`/firing needed in ViZDoom without artificial action pruning rules.
- **Severe Consequence Discovered:** For deterministic thresholding `(logits > 0.0)` at evaluation, independent Bernoulli logits on button index `7` (`USE`) have **no incentive to turn off after pressing once**, unless consecutive holds are explicitly penalized or recurrent stepping separates `step t` from `step t+1`. Every audited checkpoint (`phase4_baseline`, `extended_32896`, `post_stab_latest`) locked deterministic `USE` at either `100% ON` (`edges = 1`) or `100% OFF` (`edges = 0`), producing **`0%` deterministic door completion**.

---

## 4. Custom Recurrent PPO vs. Off-the-Shelf Frameworks
- **Decision:** Build a clean, ~200-line custom `PPOTrainer` and `RolloutBuffer` instead of wrapping `Stable-Baselines3` or third-party RL frameworks.
- **Rationale:** Competition rules forbid unmodified off-the-shelf SB3 policies and reward custom-engineered pipelines. Full control over `RolloutBuffer` and sequence-chunk masking also enabled fast diagnosis and addition of Dual-Clip PPO, inactive-head masking, and strict `target_kl` halting when late-stage KL spikes emerged.

---

## 5. Strict Non-Combat Isolation & Read-Only Artifact Preservation
- **Decision:** Keep all experimental WADs (`custom_wads/`, `proc_wads/`) separate from official `maps/`, store checkpoints solely inside `training/experiments/<run>/`, attach `.sha256` sidecars to every `.pt` file, and leave `submission/weights/` untouched unless deliberately promoted.
- **Rationale:** Eliminates accidental data leakage against evaluation fixtures (`maps/`), prevents overwriting historical peak checkpoints (like `step_0032896.pt`) during follow-up runs, and prevents accidentally shipping unready experimental weights.

---

## 6. Separation of Shaped Research Rewards from True Task Completion Metrics
- **Decision:** Introduce explicit decomposition tracking (`DecomposedProgressTracker`) and episode-cutoff accounting (`EpisodeAccountingTracker`), selecting models by **actual exit completion** rather than shaped return.
- **Rationale:** Shaped cell exploration rewards (`+0.15/cell`) caused severe Goodhart's-law exploitation once episodes stopped completing—yielding `+10.45` shaped return for circling spawn rooms with `0` doors opened (`corr = 0.064`). Measuring raw completion + `attempted_exit_rate` eliminates false optimism during training.
