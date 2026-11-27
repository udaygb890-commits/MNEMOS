# Software Correctness Audit (`SOFTWARE_CORRECTNESS.md`)

*(Verified solely via isolated non-combat official fixtures and unit tests; `16/16` targeted regression checks passing cleanly with zero modifications to `env/`, `maps/`, `validate.py`, or `submission/`.)*

---

## 1. Episode Termination vs. Truncation
| Condition | Official `doom_env` Behavior | Observed Verification |
| --- | --- | --- |
| **Exit Reached** | `terminated = True`, `truncated = False`, `info["exit_reached"] = True`, raw env reward `+1.0` | Verified on `corridor_exit` (`steps < tick_cap/4`) |
| **Player Death** | `terminated = True`, `truncated = False`, raw env reward `-1.0` | Code contract verified; `0` deaths occurred across non-combat evaluations |
| **Tick Cap Reached (`episode_ticks`)** | `terminated = False`, `truncated = True`, `priv["timeout"] = True`, raw env reward `0.0` | Verified on `locked_no_key` (`episode_ticks=80` -> exact `20` steps, `tic=81`) |
| **Post-Done Step Call** | Raises `RuntimeError("episode finished; call reset()")` | Confirmed in unit check; `env.reset()` cleanly restores `tic=1` |
| **Timeout GAE Bootstrapping** | `done = term or trunc` sets `next_non_terminal = 0.0` in `RolloutBuffer` (zeros terminal bootstrap on timeout) vs `1.0` on partial rollout cutoff (bootstraps `gamma * last_val`) | Verified mathematically in unit test; intentional cutoff vs timeout distinction documented |

**Note on Terminal Observation:** When `term or trunc` occurs in `doom_env`, the ViZDoom engine terminates episode state so `obs` repeats `_last_obs` while `_last_vars` refreshes final tics/variables (`x, y, health, kills`). Any reward tracker should rely on `privileged_state()` / `info["exit_reached"]` on that step.

---

## 2. Recurrent-State Lifecycle
- **`DoomAgent` Reset Determinism:** `reset()` clears `hidden` to `None`. Tested cleanly across interleaved fixtures (`corridor_exit -> empty_room -> corridor_exit`) on both CPU and CUDA: outputs bit-identical actions and hidden states (`atol <= 1e-6`).
- **BPTT Chunk Equivalence:** Verified `RolloutBuffer` (`hiddens` storing pre-step `h`) paired with `PPOTrainer` unrolling (`h = h * (1.0 - done_seq[t - 1])`) matches live forward rollout logits and values within **`<= 1e-5`** across both mid-chunk (`t=3`) and chunk-edge (`t=7`) episode resets.
- **CPU / CUDA Consistency:** Verified on real ViZDoom puzzle steps (`max_logit_diff <= 1.91e-6`, `max_hidden_diff <= 8.20e-7`; preprocessing `diff == 0.0`).

---

## 3. Reward & Progression Accounting
- **Locked Doors Without Keycard:** Verified on `locked_no_key` pressing `USE` produces `0.0` key bonus, `0.0` door-start, `0.0` door-open, and `0.0` bounce penalty.
- **Single-Shot Key & Door Credit:** Key pickup, door start (`+1.5`), and door open (`>= 56.0` ceiling gap, `+1.5`) fire cleanly at most once per entity/sector ID.
- **Confirmed Software Defect — Auto-Closing Door Bounce Leakage:** On `door_puzzle`, opening a normal door cleanly once and standing **100% idle (`USE=0`)** past Doom's automatic `150`-tic door-close timer produced **`16` penalty ticks (`-2.40`)** because `NonCombatProgressTracker` evaluated `elif openings[sid] < prev_openings[sid] - 1.0` without checking whether `sid` had already completed opening (`sid not in _opened_doors`). Training runners should exclude auto-closing ticks on already-opened sectors from bounce penalties.

---

## 4. PPO Numerical Stability Guards
Isolated non-game negative-advantage synthetic regression (adversarial high step-size stress test with biased disabled combat heads `[6, 8]` and `adv < 0`):
- **Without stability guards (unmasked heads, standard clip, no KL halt):** `peak approx_kl = 71.2188`, `peak grad_norm = 443.4749`, `max_raw_log_ratio = 64.6742`.
- **With stability guards (inactive combat masking, Dual-Clip `adv < 0` bound, log-ratio clamping, and KL early stopping):** `peak approx_kl = 1.9974`, `peak grad_norm = 1.4668`, `early_stops = 1.0`, `max_raw_log_ratio = 4.6366` (~`35.7x` lower KL, ~`302x` lower gradient norm).

---

## 5. Security & Boundary Regression Verification
- Verified `submission/` never imports `training/`.
- Verified unpulled Git LFS stub pointers (`< 256` bytes starting with `version https://git-lfs`) raise explicit `RuntimeError` rather than failing obscurely inside PyTorch deserialization.
- Targeted regression suites verified after final code/test edits:
  - Full compatible repo suite (at stabilization audit conclusion, excluding `8` Windows-incompatible IPC/cgroup items): **`99 passed, 8 deselected`**.
  - Targeted correctness, investigation, stabilization & ViZDoom check suite: **`16 passed in 137.15s`**.
