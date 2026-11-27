# Official Competition Requirements & Compliance Status (`OFFICIAL_REQUIREMENTS.md`)

Combines the frozen repository contract (`CONTRACT_VERSION = 1.0.0-draft`, `docs/EVALUATION.md`, `docs/SUBMISSION.md`, `docs/RULES.md`, `env/doom_env/limits.py`) and the **latest organizer announcement**.

---

## 1. Summary of Official Requirements
1. **Evaluation Map Structure (Organizer Announcement + `EVALUATION.md`):**
   - **Six unseen maps across four tiers:**
     - **Tier 1 — Combat & Survival:** Aiming, dodging projectiles, managing health & ammo.
     - **Tier 2 — Multi-Room Exploration:** Partial observability, spatial memory, avoiding dead-end traps, doors.
     - **Tier 3 — Long-Horizon Progression:** Finding keycards, remembering locked doors, backtracking to exit.
     - **Tier 4 — Full Gauntlet:** Combined combat ambushes, scarce resources, exploration, and multiple locks.
   - Scores are continuous partial progress (`Exit reached` largest + health/time bonus -> `Progression` keys/doors -> `Exploration` unique areas -> `Combat & survival` kills/damage/death), weighted higher in harder tiers.
2. **Compute & Container Quotas (`EVALUATION.md` & `limits.py`):**
   - **VRAM:** `2 GB` per agent (`torch.cuda.set_per_process_memory_fraction` / `XLA_PYTHON_CLIENT_MEM_FRACTION`).
   - **RAM:** `8 GB` per agent (including `/tmp` and `/dev/shm`; exceeding kills the agent).
   - **CPU:** `1` CPU thread (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).
   - **Runtime Isolation:** No network access, repository mounted read-only (`/tmp` `2 GB` writable), no access to `DoomGame` or `privileged_state()`.
   - **Timeouts:** `60s` init, `10s` reset, `10s` first `act()`, `5s` per subsequent `act()`, `40 ms * steps` total agent compute per map.
3. **Submission & Dependency Packaging (`SUBMISSION.md`):**
   - Public GitHub repository created during the hackathon from the official template, submitted via URL by deadline (scorer evaluates last commit on default branch).
   - **`<= 1 GB`** total evaluated commit size including LFS objects.
   - **Git LFS required** for trained weights (`.pt`, `.pth`, `.safetensors`, `.ckpt`, etc.) stored under `submission/`.
   - **Self-contained dependencies:** Base image already packs Python `3.13`, `vizdoom`, `gymnasium`, `torch`, `jax`, `flax`, `numpy`, `scipy`, `opencv-python-headless`, `doom_env`; any extras go in `submission/requirements.txt` (`<= 50` pinned lines, no `-e`/URLs/paths).
   - **Mandatory validation:** `validate.py` (`--docker` strongly recommended).
4. **Original RL Preference & Rule Compliance (`RULES.md`):**
   - Real **trained neural parameters** required; no hand-written rule decision trees, `A*`/Dijkstra/BFS pathfinding, `atan2` aimbots, or unmodified off-the-shelf `Stable-Baselines3`.
   - Judges manually inspect top teams' code (`training/` must remain in repo) and evaluation replays; custom architectures & memory mechanisms are explicitly favored.

---

## 2. Verified Compliance vs. Pending Compliance (MNEMOS Status at Handoff)

| Requirement | Status | Evidence / Remaining Gap |
| --- | --- | --- |
| **`DoomAgent` API (`__init__`, `reset`, `act`)** | **Verified** | Passes `validate.py`, `test_submission_foundation.py`, & `test_remote.py` |
| **Self-contained dependencies (`requirements.txt`)** | **Verified** | `submission/requirements.txt` has 0 extra packages; `submission/` never imports `training/` |
| **Compute / Memory / Latency under quotas (Windows local)** | **Verified locally** | `validate.py --device cuda`: init `2.9s`, `p50=3.2ms`, `p99=5.2ms`, `+177 MB` GPU; 1-thread CPU fwd `0.17ms` |
| **Git LFS rules & repo size `<= 1 GB`** | **Verified locally** | `.gitattributes` configures LFS for `*.pt`; tracked repo size `17.7 MB of 1.0 GB` |
| **Original RL implementation preference** | **Verified in `training/`** | Custom ~200-line recurrent PPO, custom preprocessing & GRU actor-critic |
| **Real trained competition weights in `submission/`** | **PENDING** | `submission/weights/` currently contains **only `.gitkeep`** (`0` bytes) |
| **Combat / Tier 1 / Tier 4 capability** | **PENDING** | Zero combat training or combined-gauntlet evaluation executed |
| **Deterministic Tier 2 / Tier 3 puzzle mastery** | **PENDING** | Non-combat frozen eval remains `0%` deterministic on doors (`53.3%` peak sampled) |
| **Mandatory Docker / Linux `--docker` validation** | **PENDING** | Docker unavailable on Windows host; `validate.py` emitted Linux CPU-pinning & `/proc` RAM warnings |
| **Public GitHub repository & final push** | **PENDING** | Local audit/handoff intentionally uncommitted/unpushed per operational guardrails |
