# Known Limitations (`KNOWN_LIMITATIONS.md`)

1. **Zero Combat & Combined-Gauntlet Validation (Critical Gap):**
   All MNEMOS experiments were explicitly restricted to monster-free non-combat environments with combat buttons (`ATTACK`, `SELECT_NEXT_WEAPON`) disabled. Performance on Tier 1 (`Combat & Survival`), Tier 4 (`Full Gauntlet`), target acquisition, projectile dodging, and ammo/health management is **completely untested (`0%` demonstrated)**.

2. **Zero Final Competition Weights Shipped:**
   `submission/weights/` currently contains only `.gitkeep` (`0` bytes). All trained experimental checkpoints remain isolated under non-combat research directories and were excluded from this handoff.

3. **Zero-Percent Deterministic Door Completion Across All Checkpoints:**
   Under deterministic inference `(logits > 0.0)` matching `DoomAgent.act()`, every ViZDoom checkpoint evaluated (`phase4_baseline`, `extended_step_32896`, `post_stab_latest`, and `spatial_48640`) achieved **`0%` on door/keycard scenarios** (`3/9` only on straight `familiar_corridor_exit` where `USE` is unnecessary). Earlier snapshots held `USE=1` continuously (`edges=1`); `spatial_48640` eliminated the continuous-hold lock-in (`det_use_held_all_pct=0%`) but swung to `USE=0` deterministically (`edges=0`), confirming standard independent Bernoulli heads do not naturally produce `0 -> 1 -> 0` deterministic rising-edge pulses without explicit structural/auxiliary edge handling.

4. **Susceptibility to Shaping Exploitation Under Short Horizons:**
   When training rollout length (`128` steps) was shorter than map tick caps (`150–350` steps) and `NonCombatProgressTracker` granted uncapped `+0.15/cell` bonuses, PPO converged to spawn-room circling (`+10.45` return at `0%` puzzle exit rate). Any future training must keep episodes persistent (`0` rollout cutoffs) and cap exploration strictly below door/key/exit rewards.

5. **Auto-Closing Door Bounce Penalty Defect in `NonCombatProgressTracker`:**
   After a normal DOOM door opens cleanly, the engine automatically closes it `150` tics later. Existing tracking logic penalizes `-0.15/tick` during that engine auto-close even when the player takes zero actions (`-2.40` leaked penalty measured cleanly on `door_puzzle`).

6. **Docker & Linux Cgroup Constraints Unverified Locally:**
   Development occurred on Windows 11 without Docker installed. Consequently, `validate.py --docker`, strict 1-CPU container pinning, and `/proc` Linux `8 GB` RAM limits remain verified only approximately via Windows `validate.py` (`2` warnings emitted) and `torch.set_num_threads(1)` timings.

7. **Keycard Spatial Backtracking Fragility:**
   Visual gameplay tracing revealed that even the peak sampled checkpoint (`extended_32896`, `53.33%` unfamiliar exit) failed `0/3` on `dev_keycard_vault` because it ran straight past the perpendicular North keycard alcove into the locked Red door and remained pinned while `RED KEY NEEDED FOR THIS DOOR.` flashed continuously.
