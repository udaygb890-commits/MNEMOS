# MNEMOS × KEYSTONE — Selective Project Integration Report

**Primary Repository:** `MNEMOS` (branch `integration/keystone-mnemos` created cleanly from preserved `main` commit `87f2b7f`)  
**Secondary Reference Repository:** `KEYSTONE-DOOM` (`f6465ba`, preserved unmodified in peer folder `KEYSTONE-DOOM/` with `GIT_LFS_SKIP_SMUDGE=1`)  
**Official Contract Version:** `1.0.0-draft` (`validate.py --device cuda` **PASSED with 2 Windows-expected warnings**)

---

## 1. Integration Boundaries & Governance

1. **No unrestricted Git merge:** Repositories were audited side-by-side at file and module level before modifying a single line in `MNEMOS`.
2. **Branch isolation:** All selective integrations and new utilities live strictly on branch `integration/keystone-mnemos`. Original `MNEMOS` `main` (`87f2b7f`) and peer `KEYSTONE-DOOM` (`f6465ba`) remain completely preserved.
3. **Zero competition-agent or official-template mutation:**
   - Official files (`env/`, `maps/`, `docs/CONTRACT.md`, `docs/EVALUATION.md`, `docs/RULES.md`, `docs/SUBMISSION.md`, `docker/`, `Dockerfile`, `pyproject.toml`, `uv.lock`, `validate.py`, baseline test suites) have **zero diff**.
   - `MNEMOS` `submission/` (`agent.py`, `model.py`, `preprocessing.py`, `config.py`, `requirements.txt`, `weights/.gitkeep`) remains **completely unmodified** (`0` KEYSTONE policies, macro controllers, or weights transferred into `submission/`).
   - All `46` historical MNEMOS checkpoints under `training/experiments/` plus `1` new isolated non-violent prototype checkpoint (`47/47` total) pass SHA-256 verification under `weights_only=True`.

---

## 2. Executive Summary of Decisions (`Integrated` / `Retained` / `Rejected` / `Deferred`)

| Component / Area | Decision | Source | Target Location in `MNEMOS` | Engineering Rationale |
| --- | --- | --- | --- | --- |
| **Dependency management (`uv`, `uv.lock`, `requirements.txt`)** | **Retained MNEMOS** (identical base files) | `MNEMOS` | `pyproject.toml`, `uv.lock`, `submission/requirements.txt` | Byte-identical `pyproject.toml`/`uv.lock` across both repos; MNEMOS preserves CUDA `.venv` via `uv run --no-sync`. |
| **Git LFS coverage (`.pth.tar` fix)** | **Integrated & Fixed** | `KEYSTONE` lesson -> `MNEMOS` | `.gitattributes` | Added `*.pth.tar`, `*.pt.tar`, `*.tar` LFS rules closing KEYSTONE's un-filtered `find_return_11.pth.tar` (`1.59 MB`) Git blob gap. |
| **Checkpoint integrity, LFS guard & safe layer migration** | **Retained MNEMOS + Integrated Fixed Migration** | `MNEMOS` + fixed `KEYSTONE/training/migrate.py` | `training/checkpoint.py` (`_sanitize_metadata`, atomic save, `check_not_lfs_pointer`, `inspect_checkpoint_safe`, `safe_migrate_state_dict`) | Kept MNEMOS `weights_only=True` + SHA-256 sidecars; rejected KEYSTONE `weights_only=False`; added atomic `.tmp` writes, `TorchVersion` str-subclass sanitization, and weight-paired `.bias` migration safety. |
| **Experiment configuration serialization & presets** | **Consolidated** | `KEYSTONE/keystone/config.py` JSON I/O -> `MNEMOS` | `training/config_io.py`, `configs/mnemos_toy_nav_smoke.json`, `configs/mnemos_noncombat_research_reference.json` | Kept MNEMOS frozen typed `TrainingConfig`/`AgentConfig`; added strict unknown-key-rejecting JSON round-tripping and non-combat research presets only. |
| **Hardware monitoring** | **Retained MNEMOS + Linux `/proc` fallback** | `MNEMOS` | `training/hardware_monitor.py` | KEYSTONE lacked runtime telemetry; added stdlib Linux `/proc/stat`, `/proc/meminfo`, `/proc/self/status` fallback alongside Win32 + `nvidia-smi`. |
| **Inference latency & action-stagnation profiling** | **Consolidated** | `MNEMOS` + `KEYSTONE/training/evaluate.py` | `training/profiling.py` (`summarize_latencies`, `profile_agent_loop`) | Preserved `measure_latency` / `gpu_memory_snapshot`; added 1-CPU quantile (`p50/p95/p99`) + `stuck_rate` budget verifier without reading privileged state. |
| **Reproducibility infrastructure** | **Retained MNEMOS** | `MNEMOS` | `training/seed.py` | Deterministic PyTorch/NumPy/CUDA seeding + Git/contract/GPU metadata capture already stronger in MNEMOS. |
| **Logging & bootstrap CI reporting** | **Consolidated** | `MNEMOS` + `KEYSTONE/training/report.py` | `training/logger.py` + `training/reporting.py` | Kept `ExperimentLogger`, `EpisodeAccountingTracker`, and `DecomposedProgressTracker`; integrated CSV/JSONL bootstrap 95% CI summarization (`bootstrap_ci`). |
| **Offline open-source license & dependency auditor** | **Formalized & Automated** | `KEYSTONE` audits + new offline code | `training/license_audit.py`, `THIRD_PARTY_LICENSES.md` | Converted KEYSTONE's manual audit framework into offline stdlib `importlib.metadata` + `requirements.lock` + `submission/requirements.txt` verifier. |
| **Deterministic documentation generator** | **Integrated (New)** | `integration/keystone-mnemos` | `training/docgen.py` | Emits verified config schemas, offline package license tables, and release summaries directly from live code. |
| **Release artifact verification** | **Consolidated** | `MNEMOS` + `KEYSTONE` checks | `training/release_verify.py` | Unifies submission AST/token isolation, `requirements.txt` regex, repo size `<= 1 GiB`, LFS filter coverage, LFS stub check, and `weights_only=True` verification. |
| **Testing & KEYSTONE defect guards** | **Consolidated** | Both | `tests/test_keystone_mnemos_integration.py` | `9` new tests covering integrated utilities + explicit reproductions/fixes for KEYSTONE memory collapse, padding pooling, and `(T,N)` layout scrambling. |
| **Isolated combined non-violent prototype** | **Isolated Research Only** | Conceptual hybrid | `training/research_combined/prototype.py`, `training/experiments/integrated_research/` | Fixes KEYSTONE symmetry collapse (`OrthogonalSlotMemory`) & masked max pooling inside monster-free `ToyPuzzleEnv` only; `0` tie to `submission/`. |
| **KEYSTONE `EventMemory`, `KeyStoneNet` max-pool, `(T,N)` PPO, `TransferKeyStoneNet`, combat macros & `agent.py`** | **REJECTED** | `KEYSTONE-DOOM` | — (documented, not imported) | Confirmed defects (`K`-slot symmetry collapse, zero-padding max clamp, env-interleaved BPTT, `weights_only=False`, doc-vs-deployed mismatch, combat/macro scope). |
| **KEYSTONE curriculum WADs, `mapgen.py`, `exit_finder.py`, `demos.py`, `bc.py`, `dagger.py`** | **DEFERRED** | `KEYSTONE-DOOM` | — | Training-only oracle teachers, privileged coordinate extractors, and combat WADs excluded per non-combat / non-policy integration boundaries. |

---

## 3. Confirmed KEYSTONE Defects Handled Safely

All seven independent-assessment findings were verified directly in `KEYSTONE-DOOM` source before integration and explicitly prevented from entering MNEMOS:

1. **Memory-slot symmetry collapse** (`KEYSTONE/keystone/memory.py:69-111`) — All `K=16` slots initialize to zero symmetrically, producing identical softmax write weights `1/16` forever. Rejected raw `EventMemory`; implemented `OrthogonalSlotMemory` with deterministic QR orthogonal keys solely inside `training/research_combined/prototype.py`.
2. **Recurrent sequence-layout corruption** (`KEYSTONE/training/ppo.py:249-300`) — C-contiguous `.reshape(T * N, -1)` over `(T, N)` buffers interleaves parallel environments along stride-1 sequence slices. Rejected `KEYSTONE/training/ppo.py`; retained MNEMOS's `RolloutBuffer` & stabilized `PPOTrainer`.
3. **Padding-related pooling errors** (`KEYSTONE/keystone/model.py:93-97`) — Multiplying `Tanh` entity outputs by zero mask before `.max(1)` clamps negative valid entity features up to `0.0`. Fixed via `-inf` masked `masked_max_pool()` in isolated research prototype.
4. **Documentation vs. deployed-model discrepancies** (`KEYSTONE/docs/architecture.md` vs. `KEYSTONE/submission/agent.py` `f6465ba`) — Docs describe structured-only Bernoulli `KeyStoneNet` (`~1.3 MB` `keystone.pt`); deployed agent actually ran `TransferKeyStoneNet` with Ed Beeching `rgb` conv weights (`find_return_11.pth.tar`), `champion_frozen.pt`, and `17`-macro argmax. Rejected both `agent.py` and `cnn_adapter.py`; retained MNEMOS's verified `submission/` cleanly.
5. **Incomplete checkpoint provenance** (`KEYSTONE/training/train.py:91-101`, `submission/weights/config.json`) — Overwrites weights non-atomically without SHA-256 digests, git/runtime metadata, or matching `config.json`. Upgraded MNEMOS `training/checkpoint.py` with atomic `.tmp -> replace` writes and provenance-preserving `safe_migrate_state_dict`.
6. **Git LFS coverage gaps** (`KEYSTONE/.gitattributes`) — Tracked `*.pth` but not `*.pth.tar`, leaving `transfer/weights/find_return_11.pth.tar` (`1.59 MB`) uncompressed in Git. Added `*.pth.tar`, `*.pt.tar`, `*.tar` LFS filters to MNEMOS `.gitattributes` and automated enforcement in `training/release_verify.py`.
7. **Unsafe checkpoint deserialization** (`KEYSTONE/submission/agent.py:30` & 7 `training/*.py` calls) — Passed `weights_only=False` without checksum or LFS-pointer verification. Explicitly forbidden by `training/release_verify.py` (`FORBIDDEN_SUBMISSION_TOKENS`) and replaced by strict `weights_only=True` everywhere (with PyTorch 2.11 `TorchVersion` string-subclass sanitization added in `_sanitize_metadata`).
