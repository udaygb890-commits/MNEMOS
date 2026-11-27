# MNEMOS — Yugaantar 2026 DevForge Track 1 Project Brief (2 Pages)

**Team:** MNEMOS × KEYSTONE-DOOM (shared hackathon team)
**Track:** Track 1 — "Can It Play DOOM?" (zero-shot unseen-map Doom agent)
**Contract:** `1.0.0-draft` | **Repo:** `C:\Users\Admin\DevForge\MNEMOS` | **Peer:** `https://github.com/kushalr5600-commits/KEYSTONE-DOOM` (@ `f6465ba`)

---

## 1. Executive Summary

MNEMOS is a custom recurrent RL research project built entirely from scratch for DevForge Track 1. The agent consumes the official ViZDoom ego-centric observation dict (1,041-dim structured sensor vector: vitals, 64 rays, masked entities) through a compact **250,250-parameter GRU actor-critic** (`MLP(1041→128) → GRUCell(128) → Bernoulli(9) + value(1)`), trained with a custom recurrent PPO implementation. All experiments are **strictly non-combat** (monster-free, combat buttons disabled); zero combat or combined-gauntlet training has been performed. `submission/weights/` contains only `.gitkeep` — no competition weights have been shipped.

KEYSTONE-DOOM (peer repo, @ `f6465ba`, **0 files modified**) was selectively audited for engineering patterns. Compatible general-purpose components (config JSON I/O, hardware monitoring fallback, latency quantiles, bootstrap CI, license audit, release verification, `*.pth.tar` LFS coverage) were integrated. Defective KEYSTONE components (EventMemory symmetry collapse, zero-padding max-pool clamp, `(T,N)` PPO layout scrambling, `weights_only=False`, 17-macro combat controller, doc-vs-deployed agent mismatch) were **rejected and documented**, never imported.

---

## 2. Workstream Results

### Workstream 1 — KEYSTONE Integration (Complete)

| Category | Decision | Source Commit | Location |
|----------|----------|---------------|----------|
| Config JSON serialization + presets | Integrated | `f6465ba` → `training/config_io.py` | `configs/mnemos_toy_nav_smoke.json`, `configs/mnemos_noncombat_research_reference.json` |
| Hardware monitor + Linux `/proc` fallback | Integrated | MNEMOS + KEYSTONE lesson | `training/hardware_monitor.py` |
| 1-CPU latency quantiles + stuck-rate | Integrated | `f6465ba` → `training/profiling.py` | `training/profiling.py` |
| Bootstrap CI reporting | Integrated | `f6465ba` → `training/reporting.py` | `training/reporting.py` |
| Offline license audit | Formalized | `f6465ba` audit pattern | `training/license_audit.py`, `THIRD_PARTY_LICENSES.md` |
| Release verification | New | Unified checks | `training/release_verify.py` |
| Deterministic docgen | New | Integration branch | `training/docgen.py` |
| `*.pth.tar` / `.tar` Git LFS | Fixed | KEYSTONE defect #6 | `.gitattributes` |
| EventMemory | **Rejected** | Symmetry collapse | Documented only |
| KeyStoneNet | **Rejected** | Zero-padding max-pool clamp | Documented only |
| KEYSTONE ppo.py | **Rejected** | `(T,N)` layout scrambling | Documented only |
| Combat agent/macros/weights | **Rejected** | Section 5 exclusion | Not imported |

### Workstream 2 — Independent Learning Research (Complete)

**External research consolidated** (isolated from `submission/`, zero competition weight transfer):

| Source | Commit | License | Status | Key Result |
|--------|--------|---------|--------|------------|
| CleanRL | `fe8d8a0` | MIT (selective) | Adapted patterns only | `orthogonal_init`, `RunningMeanStd`, PPO diagnostics |
| MiniWorld | `c660156` | Apache-2.0 | Isolated sandbox | GRU 100% delay recall vs MLP ≤0.8% |
| MiniGrid | `9b3916d` | Apache-2.0 / MIT | Isolated sandbox | GRU 58% vs MLP 48% on MemoryS7; 74% vs 52% DoorKey-8x8 sampled |

**ViZDoom non-combat research** (frozen checkpoints, monster-free UDMF maps):
- Peak sampled unfamiliar exit rate: **53.33%** (`8/15`, `extended_step_32896`)
- GRU outperforms memoryless MLP: **0.56 vs 0.28** seen, **0.51 vs 0.16** held-out
- **0% deterministic door completion** across all checkpoints (known limitation)
- All **53 checkpoints** SHA-256 verified with `.sha256` sidecars

### Workstream 3 — Actual Simulator Verification (Complete)

**Official validator:** `uv run --no-sync python validate.py --device cuda` → **PASSED** (3 warnings, all Windows-expected)

| Check | Result | Limit |
|-------|--------|-------|
| Repository size | 221.4 MB | ≤ 1.0 GB ✓ |
| `DoomAgent` interface | `__init__`, `reset`, `act` OK | — |
| Init time | 2.0s | ≤ 60s ✓ |
| Episode (two_rooms.wad) | 525 steps, tick cap | 21.0s budget ✓ |
| Step latency p50 | 3.2 ms | ≤ 40 ms ✓ |
| Step latency p99 | 5.7 ms | ≤ 40 ms ✓ |
| Peak GPU memory | +177 MB | ≤ 2,048 MB ✓ |
| 35/35 tests | All passed | — |

**Live demo command:** `uv run --no-sync python validate.py --device cuda`

### Workstream 4 — Release Engineering (Complete)

| Check | Result |
|-------|--------|
| Git LFS configuration | ✅ `*.pt`, `*.pth`, `*.pth.tar`, `.tar` tracked; `training.zip` (84 MB) now LFS-tracked |
| Checkpoint integrity | ✅ 53/53 verified (`weights_only=True` + `.sha256` sidecars) |
| Repository size | ✅ 232 MB ≤ 1 GiB |
| Self-contained dependencies | ✅ `submission/requirements.txt` empty (0 extra packages) |
| Offline compatibility | ⚠️ Docker/Linux unverified (Windows host) |
| Official template integrity | ✅ `env/`, `maps/`, `docs/`, `validate.py`, `pyproject.toml`, `uv.lock` all unmodified |
| Submission blockers | ⚠️ Zero competition weights; no Docker validation locally |

### Workstream 5 — Combat Module Compatibility Review (Complete)

KEYSTONE's combat module (`transfer/cnn_adapter.py`, `TransferKeyStoneNet`, `champion_frozen.pt` + `find_return_11.pth.tar`) is **software-interface incompatible** with MNEMOS:

- **Observation:** requires `rgb` (120×160×3); MNEMOS uses structured sensors only (no RGB encoding)
- **Action:** 17-macro categorical; MNEMOS uses 9 independent Bernoulli
- **Checkpoint:** `weights_only=False`, no SHA-256 sidecars, 132-byte LFS pointer for `champion_frozen.pt`
- **License:** KEYSTONE-DOOM has no root LICENSE; Ed Beeching conv stem is MIT (attribution preserved)
- **Both repositories preserved unmodified** — zero combat code imported into MNEMOS

Full findings: `WORKSTREAM5_COMBAT_COMPATIBILITY.md`

**Pending:** `validate.py --docker` (Docker not installed on Windows host; Linux `/proc` RAM and 1-CPU cgroup enforcement unverified locally).

---

## 3. Known Limitations (Honest)

1. **Zero combat / Tier 1 / Tier 4 validation** — all research is non-combat, monster-free
2. **No competition weights** — `submission/weights/` contains only `.gitkeep`
3. **0% deterministic door completion** across all audited non-combat ViZDoom checkpoints
4. **Docker/Linux `--docker` validation pending** — Windows host, no Docker installed
5. **Auto-closing door bounce penalty defect** in `NonCombatProgressTracker` (documented, not fixed to preserve legacy behavior)
6. **Exploration reward hacking risk** under short rollout horizons without persistent resets (documented in `FAILURES_AND_LEARNINGS.md`)

---

## 4. Reproduction Commands

| Task | Command |
|------|---------|
| Run official validator | `uv run --no-sync python validate.py --device cuda` |
| Run full test suite | `uv run --no-sync pytest tests/test_keystone_mnemos_integration.py tests/test_training_foundation.py tests/test_submission_foundation.py tests/test_stabilization_audit.py` |
| Verify all checkpoints | `uv run --no-sync python -c "from pathlib import Path; from training.release_verify import check_checkpoints_under; print(check_checkpoints_under(Path('training/experiments')))"` |
| Run release verification | `uv run --no-sync python -c "from pathlib import Path; from training.release_verify import run_release_checks; print(run_release_checks(Path('.')))"` |
| Run license audit | `uv run --no-sync python -c "from pathlib import Path; from training.license_audit import audit_environment; print(audit_environment(Path('.')))"` |
| Isolated research smoke test | `uv run --no-sync python -m training.research_combined.prototype` |

---

## 5. Current Submission Blockers

1. **No trained competition weights** — `submission/weights/` is empty (`.gitkeep` only). Combat/Tier 1/Tier 4 training has not been performed.
2. **`validate.py --docker` unverified** — Docker not available on Windows development host.
3. **Deterministic door completion is 0%** — independent Bernoulli heads do not produce `USE` rising-edge pulses deterministically without structural edge handling.
4. **No Tier 1/Tier 4 evaluation maps** — only `maps/two_rooms.wad` test map available.

---

## 6. File Ownership Summary

| Workstream | Owner | Files Touched |
|-----------|-------|---------------|
| WS1 KEYSTONE Integration | MNEMOS main | `training/config_io.py`, `training/hardware_monitor.py`, `training/profiling.py`, `training/reporting.py`, `training/license_audit.py`, `training/release_verify.py`, `training/docgen.py`, `.gitattributes`, `README.md`, `INTEGRATION_REPORT.md`, `COMPONENT_COMPARISON.md` |
| WS2 Independent Research | MNEMOS main | `training/external/`, `training/research_combined/`, `EXTERNAL_RESEARCH_REPORT.md`, `handoff/` |
| WS3 Simulator Verification | MNEMOS main | `validate.py` (run only, unmodified), `INTEGRATION_TEST_RESULTS.md` |
| WS4 Release Engineering | MNEMOS main | `.gitattributes` (added `training.zip`), `PROJECT_BRIEF.md` (new) |
| WS5 Combat Compatibility | MNEMOS main | `WORKSTREAM5_COMBAT_COMPATIBILITY.md` (new) |

**Preserved unmodified:** `submission/` (0 files changed), `env/`, `maps/`, `docs/CONTRACT.md`, `docs/EVALUATION.md`, `docs/RULES.md`, `docs/SUBMISSION.md`, `docker/`, `Dockerfile`, `pyproject.toml`, `uv.lock`, `validate.py`, KEYSTONE-DOOM (@ `f6465ba`, 0 files changed).