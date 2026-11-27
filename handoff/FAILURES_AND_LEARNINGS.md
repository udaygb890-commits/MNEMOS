# Failures and Engineering Lessons Learned (`FAILURES_AND_LEARNINGS.md`)

A candid engineering postmortem of every major failure observed in MNEMOS so a receiving team avoids repeating the same traps.

---

## 1. Numerical Instability (KL Divergence `569,494` & Gradient Norm `11.82M`)
- **What was observed:** During unstabilized extended ViZDoom training (`steps 40k–49k`), `approx_kl` spiked to `569,494.38`, `policy_loss` jumped to `8,413.58`, and pre-clip `grad_norm` hit `11,819,363.16`, collapsing unfamiliar sampled completion from `53.33%` (`32,896`) to `20.0%` (`49,152`).
- **Root mechanisms:**
  1. Zeroing inactive buttons `[6, 8]` after action sampling while computing `dist.log_prob(act)` and `dist.entropy()` over all `9` heads pushed disabled logits continuously toward large negative magnitudes.
  2. Standard PPO clipping (`min(r * A, clip(r) * A)`) fails to clip **`r > 1 + eps` when `A < 0`**, causing `exp(new_logp - old_logp)` spikes on rare outlier steps to explode gradients across epochs.
  3. Multiple PPO optimization epochs over single-environment rollouts ran without a per-minibatch KL early-stop guard.
- **Why it matters:** Mask out any constrained/disabled action dimensions directly in log-prob & entropy computation, add Dual-Clip PPO (`adv < 0`) + log-ratio clamping + `target_kl` stopping, and keep stability parameters opt-in or calibrated so high-LR short runs don't freeze prematurely.

---

## 2. Reward Misspecification & Auto-Close Door Leakage
- **What was observed:** In `post_stabilization`, frozen evaluation scored higher mean shaped return on timeout failures (`+10.45`) than real corridor solves (`+4.07`), while the agent literally circled its rectangular spawn room (`88` grid cells) without opening a single door (`doors=0, exits=0`). Separately, isolated `door_puzzle` testing proved an idle agent (`USE=0`) receives `-2.40` (`16` bounce ticks) when DOOM's `150`-tic door timer closes an already-opened door.
- **Why it matters:** Dense per-cell exploration bonuses (`+0.15/cell`) scale unboundedly with room area and time spent wandering. If `exploration_bonus > exit_bonus`, PPO rationally avoids finishing episodes! Always cap exploration bonuses strictly below door/key milestones and make exit reward dominant, plus gate bounce penalties strictly to *pre-open* reversals (`started and not opened`).

---

## 3. Misleading Training Statistics (`train_exit_20 = 1.0` While Failing)
- **What was observed:** Between steps `20,608` and `23,680` (`3,072` steps), `episodes_total` froze at `136` and rolling `train_exit_20` displayed `1.0000` (`+12.83` return) even though **zero episodes succeeded** in that entire span. Later, `post_stabilization` reported `completed_exit_rate = 1.0000` while `attempted_exit_rate` had crashed to `0.0000`.
- **Why it matters:** Logging rolling averages solely over *completed* episodes blinds you to stagnation whenever harder episodes stop completing. Always log **completed episodes, true timeouts, artificial cutoffs, and `attempted_exit_rate`** side by side.

---

## 4. Episode-Accounting Errors & Artificial Rollout Cutoffs (`128` vs `150–350` Steps)
- **What was observed:** Closing and resetting ViZDoom at fixed `128`-step rollout boundaries threw away `80.1%` (`173/216`) of multi-room episodes mid-flight (`256/256` rollouts cut off in `post_stabilization`) and would have truncated **`100%` of slow valid unseen key-backtrack solutions (`135–230` steps)** before reaching Exit.
- **Why it matters:** Keep environments persistent across rollouts (resetting only on genuine `term or trunc` and bootstrapping `V(last_obs)` at buffer boundaries) or ensure rollout horizon exceeds maximum map tick caps.

---

## 5. Recurrent-State Lifecycle Verification Beyond `agent.reset()`
- **What was observed & verified:** Passing `agent.reset()` determinism checks is necessary but *insufficient*—training BPTT over shuffled sequence chunks can silently desync hidden states if the buffer stores `h_after` instead of `h_before`, or forgets `1 - done[t-1]` masking at mid-chunk resets.
- **Why it matters:** Always test step-by-step exact equivalence (`max |logit_rollout - logit_bptt| <= 1e-5`) across both mid-chunk and chunk-edge resets.

---

## 6. Computational Bottlenecks (`CPU vs CUDA`, Headless vs Rendered)
- **What was observed:** For a small `250,250`-param GRU with `batch=1`, 1,000 single-step forward calls took `0.167 ms` median on **1 CPU thread** vs. `0.838 ms` median on **CUDA** (`5x` slower on GPU per step due to kernel launch overhead!). Meanwhile, running unnecessary `render_buffers=True` renders and full multi-seed eval sweeps during rapid iteration dominated wall-clock runtime (`~3–6 min` per eval sweep vs `~7 min` per `16k` steps training).
- **Why it matters:** Reserve GPU primarily for minibatch BPTT updates (or large batch / CNN vision backbones); run lightweight headless `render_buffers=False` envs for sensor-based rollouts, and benchmark 1-CPU inference speed directly.

---

## 7. Excessive Diagnostic Testing vs. Targeted Signal
- **What was observed:** Re-running the entire 99-test integration suite (~`8` minutes) or repeating `216`-episode baselines (~`25` minutes) for minor helper changes burned precious iteration time without uncovering new signal.
- **Why it matters:** Separate fast isolated unit checks (`< 15s` on `corridor_exit` / `door_puzzle`), targeted audit subsets (`~2m`), and reusable frozen baseline JSON records from expensive full regression runs reserved only for shared trainer/contract changes.

---

## 8. Validator Passing != Competence or Generalization
- **What was observed:** Passing `validate.py` (`two_rooms.wad`, latency `3.2 ms`, VRAM `+177 MB`) only certifies schema, process IPC, resource limits, and zero-crash execution—NOT spatial competence! A policy that loops in circles (`0%` door opening) passes `validate.py` identically to a trained solver. Even worse, stochastic training policies (`53%` sampled) fell to **`0%` deterministic** on doors because `validate.py` / inference uses deterministic thresholding without exploration noise unless trained specifically for edge triggers.
