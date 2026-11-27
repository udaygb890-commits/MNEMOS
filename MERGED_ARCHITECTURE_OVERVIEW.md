# Merged Architecture Overview (`MNEMOS × KEYSTONE`)

Describes both neural architectures conceptually, explains why they remain isolated rather than cross-merged into competition weights, documents software module responsibilities on `integration/keystone-mnemos`, and records the isolated non-violent prototype workspace (`training/research_combined/`).

---

## 1. Conceptual Neural Architecture Comparison

| Architectural Dimension | MNEMOS (`submission/model.py`, Preserved Core) | KEYSTONE Base (`keystone/model.py`, Audited Reference) | KEYSTONE Deployed (`f6465ba`, Audited & Rejected) | Isolated Research Hybrid (`training/research_combined/prototype.py`) |
| --- | --- | --- | --- | --- |
| **Observation Interface** | `1,041` float32 structured sensor vector (`vitals 17` + `rays 448` + `entities 576`), strict `nan_to_num` + `torch.where` zeroing | `1,249` float32 vector (`rays 448` + `vitals 17` + downsampled `depth 192` + `entities 576` + `evidence 16`), optional `use_depth` | Same `1,249` structured vector **plus raw `rgb` `(120,160,3)`** resized to `64x112` | `1,041` float32 MNEMOS sanitized sensor vector (zero pixels) |
| **Entity Encoding / Pooling** | Flat pre-sorted masked concatenation (pad slots zeroed cleanly before linear layer) | Shared MLP (`ent_in -> Tanh -> ent_out`), `mask`-multiplied **then `e.max(1)` (BUG: zero-clamps negatives)** | Same `KeyStoneNet.encode` **+ additive MIT Ed Beeching `3`-conv stem residual** | Fixed `masked_max_pool` (`-inf` fill on `mask == 0` when valid entities exist) |
| **Encoder & Recurrent Core** | `Linear(1041->128)+ReLU -> Linear(128->128)+ReLU -> GRUCell(128,128)` | Typed MLPs (`ray`, `vitals`, `ent`, opt. `depth`) -> `encoder MLP (Tanh)` -> `GRUCell(128,128)` | Same + `PretrainedConvEncoder` (`find_return_11.pth.tar`) | `Linear(1041->128)+ReLU -> Linear(128->128)+ReLU -> GRUCell(128,128)` |
| **Explicit Slot / Event Memory** | None beyond `GRUCell(128)` hidden state | `16` slots × `32` emb (**BUG: symmetric zero-init collapses all `16` slots identically**) | Same unfixed `EventMemory` | `OrthogonalSlotMemory`: `8` slots × `32` dim with **QR orthogonal key prototypes** breaking tie symmetry (`mean_slot_l2_spread = 0.2254`) |
| **Policy / Value Heads** | `Linear(128->9)` independent Bernoulli + `Linear(128->1)` critic (`250,250` params) | Risk gate `Sigmoid` -> `7` softmax goal embeddings -> `actor` (`9` Bernoulli or `17` macro) + critic (`~314k` params) | `17`-macro Categorical (`argmax` + `legalize_action`) + `champion_frozen.pt` (`weights_only=False`) | Gated residual context `[h, gated_ctx]` -> `9` Bernoulli + critic (`264,139` params, `[6,8]` combat masked off) |
| **Training Algorithm** | Custom `RolloutBuffer` `(num_steps, num_envs)` chunking + `PPOTrainer` (masking inactive combat heads, Dual-Clip `adv<0`, KL halt) | `PPOTrainer` (**BUG: `.reshape(T*N)` interleaves parallel envs across sequence steps**) + privileged exit/bearing shaping | BC/DAgger + PPO transfer | Isolated non-violent `ToyPuzzleEnv` research only (no competition controller) |

---

## 2. Unified Workspace Module Boundaries

```mermaid
flowchart TB
    subgraph OFF["Official Contract (Read-Only, Unmodified)"]
        ENV["env/doom_env/ & maps/two_rooms.wad"]
        VAL["validate.py & docker/requirements.lock"]
    end

    subgraph SUB["submission/ (MNEMOS Competition Interface — Preserved Untouched)"]
        AG["agent.py / model.py / preprocessing.py / config.py"]
        WT["weights/.gitkeep (0 research/KEYSTONE weights)"]
    end

    subgraph INFRA["Unified Selective Engineering Infrastructure (training/)"]
        CFG["config.py + config_io.py (Validated JSON Presets)"]
        CHK["checkpoint.py (Atomic Save, SHA-256, LFS Guard, weights_only=True Safe Migration)"]
        MON["hardware_monitor.py (Win32 + Linux /proc + nvidia-smi) & profiling.py (1-CPU Quantiles)"]
        REP["logger.py + reporting.py (Bootstrap 95% CIs across CSV/JSONL)"]
        AUD["license_audit.py (Offline Metadata) + release_verify.py + docgen.py"]
    end

    subgraph ISO["Isolated Research Sandboxes (Non-Violent Only)"]
        MNRES["extended_runner.py / spatial_research.py (MNEMOS Monster-Free ViZDoom)"]
        COMBRES["research_combined/prototype.py (OrthogonalSlotMemory + masked_max_pool in ToyPuzzleEnv)"]
    end

    ENV --> SUB
    ENV --> INFRA
    SUB -. "No reverse imports from training/" .- INFRA
    SUB -. "Zero imports" .- ISO
    INFRA --> MNRES
    INFRA --> COMBRES
```

---

## 3. Integrated Software Module Responsibilities

| Module | Origin / Status | Core Responsibility |
| --- | --- | --- |
| `submission/*` | **MNEMOS (Preserved)** | Clean offline competition inference API (`DoomAgent`), `1,041`-dim preprocessing, `GRUCell(128)` actor-critic, LFS-safe loading (`weights_only=True`). |
| `training/checkpoint.py` | **MNEMOS + KEYSTONE Upgrade** | Atomic `.tmp` saves, `<ckpt>.sha256` verification, LFS pointer detection, `TorchVersion`-safe primitive metadata, `inspect_checkpoint_safe`, `safe_migrate_state_dict`. |
| `training/config.py` + `training/config_io.py` | **MNEMOS + KEYSTONE Consolidation** | Immutable dataclasses + strict JSON round-trip serialization, unknown-key validation, and config diffing for `configs/*.json`. |
| `training/hardware_monitor.py` | **MNEMOS + Linux Fallback** | Cross-platform CPU%, system RAM, RSS (`ctypes` Win32 + `/proc` Linux), and `nvidia-smi` thermal/VRAM safety monitoring. |
| `training/profiling.py` | **MNEMOS + KEYSTONE Quantiles** | Kernel-sync `measure_latency`, VRAM snapshots, `summarize_latencies` (`p50/p95/p99`), and `profile_agent_loop` budget/stagnation check. |
| `training/reporting.py` | **KEYSTONE Concept + MNEMOS Metrics** | CSV/JSONL loader, percentile bootstrap CIs (`bootstrap_ci`), metric group aggregation, and Markdown reporting. |
| `training/license_audit.py` | **New (Formalizing KEYSTONE Audit)** | Offline `importlib.metadata` + `docker/requirements.lock` + `submission/requirements.txt` + `submission/*.py` AST compliance check. |
| `training/release_verify.py` | **New (Unifying Checks)** | Automated submission isolation, forbidden-token guard, repo size `<= 1 GiB`, Git LFS `.pth.tar` coverage, LFS pointer check, and `weights_only=True` audit. |
| `training/docgen.py` | **New** | Deterministic Markdown generator for config schemas, live license tables, and release verification snapshots. |
| `training/research_combined/prototype.py` | **Isolated Non-Violent Research** | Prototypes fixed `OrthogonalSlotMemory` + `masked_max_pool` on synthetic `ToyPuzzleEnv` with independent SHA-256 weights in `training/experiments/integrated_research/`. |
