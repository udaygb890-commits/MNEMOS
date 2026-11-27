# Receiver Instructions (`RECEIVER_INSTRUCTIONS.md`)

Guide for any independent AI engineering assistant or team onboarding onto `handoff/`.

---

## Mandatory Onboarding Workflow

1. **Read `START_HERE.md` first:** Orient on overall project scope, completed vs. missing milestones, and package boundaries before drawing conclusions.
2. **Understand package layout & boundaries:**
   - Core documentation lives at top-level Markdown files (`PROJECT_OVERVIEW.md` through `KNOWN_LIMITATIONS.md`).
   - Supporting aggregate tables and sanitized reports sit in `reports/`.
   - Visual architecture schematics and aggregate learning/ablation/lifecycle plots sit in `diagrams/`.
   - Full file inventory and SHA-256 verification metadata reside in `manifest.json`.
3. **Inspect verified engineering findings & diagrams critically:**
   - Examine `ARCHITECTURE.md` alongside `diagrams/architecture_diagram.png` and `diagrams/ppo_bptt_lifecycle.png` to grasp the `1,041`-dim sensor encoding, `250,250`-param GRU core, and training/inference separation.
   - Read `FAILURES_AND_LEARNINGS.md` and `SOFTWARE_CORRECTNESS.md` carefully before writing any custom ViZDoom training loop—our exact bugs (unmasked disabled heads driving KL to `569k`, negative-advantage PPO clipping holes, `128`-step rollout cutoffs hiding stalled learning, auto-closing door penalties, and DOOM `+use` rising-edge latching) recur frequently in ViZDoom RL projects.
4. **Compare general software & RL engineering practices against your own codebase:**
   - Audit your training loop's episode accounting (do you log `attempted_exit_rate` and rollout cutoffs?).
   - Audit your `act()` inference determinism (do your button logits actually pulse `USE` `0 -> 1 -> 0` without exploration noise?).
   - Audit your BPTT chunking (do you store pre-step `h_before` and mask `1 - done[t-1]` inside chunks?).
   - Audit your shaped rewards vs. actual map completion (`corr(shaped_return, exit_reached)`).
5. **Independently verify any adopted lessons inside your own environment:**
   - Never assume hyperparameters, reward weights, or rollout latencies recorded here behave identically under your architecture, reward scaling, or Linux Docker environment.
   - Measure single-CPU (`OMP_NUM_THREADS=1`) latency, peak GPU memory under `torch.cuda.set_per_process_memory_fraction`, and actual `--docker` validation in your own repository.
6. **Avoid blind copying or premature extrapolation:**
   - **Do NOT blindly copy the `1,041`-dim sensor-only MLP+GRU** without evaluating whether your agent also needs `rgb`/`depth` perception for switches, elevation cues, visual landmarks, or combat targets.
   - **Do NOT assume our non-combat puzzle metrics transfer to competition performance:** Zero combat/Tier 1/Tier 4 maps were tested in MNEMOS, and all scores reported here are strictly from isolated synthetic or monster-free ViZDoom environments.
