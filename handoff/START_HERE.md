# MNEMOS — Project Knowledge Handoff (`START_HERE.md`)

**Target audience:** Independent team / AI engineering assistant participating in **Yugaantar 2026 · DevForge Track 1 ("Can It Play DOOM?")**.  
**Transfer scope:** General software architecture, verified engineering lessons, aggregate non-combat experimental results, failure diagnostics, hardware telemetry, and official competition checklists. **Zero** model weights, **zero** executable competition agent code, **zero** combat implementations, and **zero** hidden evaluation materials are included.

---

## Quick Reading Path
1. **System & Project Status:** [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) — mission, technology stack, Phase 1–6 & ViZDoom timeline, completed vs. missing components.
2. **Conceptual Architecture:** [ARCHITECTURE.md](ARCHITECTURE.md) & [ENGINEERING_DECISIONS.md](ENGINEERING_DECISIONS.md) — `1,041`-dim sensor pipeline, `250,250`-param GRU actor-critic, custom recurrent PPO, checkpointing, and `submission/` vs. `training/` isolation (see `diagrams/architecture_diagram.png`).
3. **Empirical Evidence & Failures:** [EXPERIMENTAL_RESULTS.md](EXPERIMENTAL_RESULTS.md) & [FAILURES_AND_LEARNINGS.md](FAILURES_AND_LEARNINGS.md) — aggregate non-combat puzzle data (`n=216` baseline + ablations + audits), PPO KL/gradient explosion postmortem, reward hacking (`ret=10.45` at `0%` exit), and DOOM `+use` edge failures.
4. **Correctness & Constraints:** [SOFTWARE_CORRECTNESS.md](SOFTWARE_CORRECTNESS.md) & [HARDWARE_BENCHMARKS.md](HARDWARE_BENCHMARKS.md) — verified termination/truncation/BPTT invariants, confirmed auto-close bounce bug, and Windows RTX 3070 / i7-11800H latency & VRAM measurements.
5. **Competition Compliance & Receiver Workflow:** [OFFICIAL_REQUIREMENTS.md](OFFICIAL_REQUIREMENTS.md), [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md), [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md), and [RECEIVER_INSTRUCTIONS.md](RECEIVER_INSTRUCTIONS.md).
6. **Sanitized Artifacts & Machine Inventory:** `reports/`, `diagrams/`, and [manifest.json](manifest.json).

---

## Executive Snapshot (Honest Current State)
| Area | What Is Verified | What Remains Unsolved / Pending |
| --- | --- | --- |
| **Framework & Contract** | `doom_env 1.0.0-draft`, `DoomAgent` contract, `validate.py --device cuda` (`PASSED with 2 warning(s)` on local `two_rooms.wad`), `99` automated non-combat tests + `16` targeted correctness checks | Local Docker CLI unavailable (`validate.py --docker` unverified); Linux `/proc` RAM & 1-CPU cgroup enforcement untested locally |
| **Recurrent Memory (`GRUCell(128)`)** | Outperforms parameter-matched MLP (`0.56 +/- 0.25` vs `0.28 +/- 0.36` toy branch; `100%` vs `<=0.8%` delayed symbol recall) and maintains post-occlusion state separation in ViZDoom | Reliable deterministic behavioral branching in multi-room ViZDoom forks (`unseen_memory_fork_north` still fails stochastically under frozen checkpoints) |
| **ViZDoom Non-Combat Puzzles** | Peak sampled snapshot (`extended_32896`) reached `53.33%` (`8/15`) unfamiliar & `41.67%` (`5/12`) dev; final procedural run (`spatial_48640`) ran `233` episodes with `0` rollout cutoffs, `77.78%` familiar / `20.0%` unfamiliar sampled completion, restored entropy (`3.71`), & cured `100%` deterministic `USE=1` hold (`corr 0.624`) | **Deterministic completion on door/keycard puzzles remained `0%`** (`familiar_corridor_exit` `3/3` only) across all runs; sampled generalization remains fragile (`20%–53.3%`), while combat & combined gauntlet stay untouched |
| **Combat & Official Submission** | Strict `submission/` separation preserved cleanly; Git LFS tracked | **Zero combat training, zero Tier 1 / Tier 4 testing, zero competition weights in `submission/weights/`** (only `.gitkeep`) |
