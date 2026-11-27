# Integration Verification & Test Results (`INTEGRATION_TEST_RESULTS.md`)

All checks below ran on branch `integration/keystone-mnemos` (`uv run --no-sync` on Windows 11, Python `3.13.18`, PyTorch `2.11.0+cu128`, CUDA `12.8`, RTX 3070 Laptop GPU `8.0 GB`) **after the final code edit**.

---

## 1. Targeted Automated Test Suite (`35 / 35` Passed)

Command executed:
```powershell
uv run --no-sync pytest tests/test_keystone_mnemos_integration.py tests/test_training_foundation.py tests/test_submission_foundation.py tests/test_stabilization_audit.py -v
```
Result: **`35 passed in 30.36s`** (`0` failures, `0` skipped, `0` warnings).

| Test Module | Scope Verified | Cases Passed | Result |
| --- | --- | --- | --- |
| `tests/test_keystone_mnemos_integration.py` | LFS guard, safe inspect & weight-paired migration, config JSON validation & presets, Linux `/proc` & Win32 hardware monitoring, 1-CPU latency quantiles (`< 40 ms`), bootstrap CI reporting, offline license/docgen audit, `.gitattributes` `.pth.tar` LFS & `release_verify`, explicit reproductions/fixes of KEYSTONE memory collapse + negative max-pool clamp + `(T,N)` layout scrambling, and isolated non-violent `ToyPuzzleEnv` coupling checks | `9 / 9` | **PASSED** |
| `tests/test_training_foundation.py` | `TrainingConfig` shadow guard, deterministic seeding & metadata, schema validation, SHA-256 checkpoint round-trip & tamper detection, CSV `ExperimentLogger`, profiling utils, synthetic CPU/CUDA step, `DoomAgent` non-combat fixture rollout (`cpu` & `cuda`) | `10 / 10` | **PASSED** |
| `tests/test_submission_foundation.py` | Dual import modes, zero `training` import in `submission/`, `requirements.txt` & lockfile overlap, Git LFS attributes & repo size, preprocessing `NaN`/`Inf` resilience, model bounds, `DoomAgent` reset determinism (`cpu` & `cuda`), CPU/CUDA parity, LFS pointer rejection, latency/memory budget | `12 / 12` | **PASSED** |
| `tests/test_stabilization_audit.py` | Synthetic KL/gradient explosion reproduction & stabilization, `EpisodeAccountingTracker` cutoff accounting, `extended_runner` ViZDoom cutoff accounting, SHA-256 checkpoint preservation | `4 / 4` | **PASSED** |

> **Scope Note on Excluded Historical File Runs:** Per user instruction to avoid unnecessarily repeating full historical suites, extended multi-hour ViZDoom training/evaluation suites were not re-run. Note that untouched historical `tests/test_software_correctness_audit.py::test_training_reward_helper_and_checkpoint_preservation` retains an earlier point-in-time assertion `assert len(pts) == 41`, whereas `training/experiments/` now legitimately preserves `47` SHA-256-verified `.pt` files (`41` pre-spatial + `5` spatial research + `1` isolated prototype).

---

## 2. Independent Checkpoint Integrity (`47 / 47` Verified)

Running `training.release_verify.check_checkpoints_under("training/experiments")` (strictly `weights_only=True`, LFS stub check, `.sha256` sidecar match):
- **`passed = true`**, **`checked = 47`**, **`failed = []`**
  - `41` stabilization + historical Phase 3–6 / extended / post-stabilization checkpoints: all verified intact
  - `5` independent `spatial_research` checkpoints (`step_*`, `best_completion`, `latest`): all verified intact
  - `1` new isolated prototype smoke checkpoint (`training/experiments/integrated_research/prototype_init.pt`, SHA-256 `e4ae42d5b02edbf925043cd264a4edf75f6165a81b8c7150af1c24cf1cc6155f`): verified intact

---

## 3. Isolated Non-Violent Combined Prototype Smoke Check

Executed cleanly via `uv run --no-sync python -m training.research_combined.prototype` inside synthetic `ToyPuzzleEnv(mode="memory_branch_puzzle")` (monster-free, `ATTACK` & `NEXT_WEAPON` masked off, independent of `submission/`):
- **Architecture:** `IsolatedCombinedPolicyNet` (`264,139` parameters, `OrthogonalSlotMemory(K=8, D=32)` + `GRUCell(128)`)
- **Evaluated episodes (untrained random-init verification smoke):** `20` episodes (`exit_rate_untrained_smoke = 0.0`, `mean_return = 1.4278`)
- **Memory specialization metric:** **`mean_slot_l2_spread = 0.2254`** across slots (`> 0.0`, confirming orthogonal key break vs. KEYSTONE's `0.0` symmetry collapse)

---

## 4. Official Template Validator, Offline Checks & Git LFS Audit

1. **Official validator (`uv run --no-sync python validate.py --device cuda`):**
   - **Result:** **`PASSED with 2 warning(s)`** (exit code `0`, `contract 1.0.0-draft`)
   - **Repository size (tracked):** `17.7 MB of 1.0 GB`
   - **Dependencies:** `requirements.txt: no extra packages`
   - **`DoomAgent` interface:** `__init__, reset, act` OK
   - **Timing (`two_rooms.wad:MAP01`, `525` steps on `cuda`):** `3.3s` init (`limit 60s`), `120 ms` first `act()`, **`p50 = 3.1 ms`**, **`p99 = 5.1 ms`**, `1.8s` of `21.0s` compute budget
   - **Peak GPU memory:** `~177 MB` above idle (whole GPU, limit `2,048 MB`)
   - **Warnings (`2`, expected on Windows host):** `1`-CPU affinity pinning and Linux `/proc` RAM measurement unavailable natively on Windows; Docker execution (`validate.py --docker`) remains unverified on this Docker-less Windows host.

2. **Offline Release & License Verification (`run_release_checks(".")` / `audit_environment(".")`):**
   - `submission_boundaries`: `passed = true`, external imports `['numpy', 'torch']` (both present in `docker/requirements.lock`), `0` `training` imports, `0` forbidden tokens
   - `git_lfs_and_size`: `passed = true`, `96` tracked files (`18,567,169 bytes <= 1 GiB`), `untracked_weight_blobs = []`, `lfs_pointers = []`, `ignored_submission_files = []`
   - `git check-attr filter -- model.pt model.pth model.pth.tar model.tar`: **all 4 return `filter: lfs`**
   - `copyleft_flagged`: `[]` (zero GPL dependencies in runtime environment)

3. **Preservation Check (`git diff`):**
   - Official files (`env/`, `maps/`, `docs/CONTRACT.md`, `EVALUATION.md`, `RULES.md`, `SUBMISSION.md`, `docker/`, `Dockerfile`, `pyproject.toml`, `uv.lock`, `validate.py`), `submission/`, and `tests/test_{env,remote,validate}.py`: **empty diff (unmodified)**.
   - Secondary repository (`KEYSTONE-DOOM`): **clean working tree (`git status --short` empty)**.
