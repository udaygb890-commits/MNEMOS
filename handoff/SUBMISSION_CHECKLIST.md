# Competition Submission Checklist (`SUBMISSION_CHECKLIST.md`)

Use this checklist before finalizing any DevForge Track 1 repository submission.

---

## 1. Repository, Size & Git LFS Checks
- [ ] Repository is **public** on GitHub and derived from the official template (`CONTRACT_VERSION = 1.0.0-draft`).
- [ ] All trained model weight files inside `submission/weights/` are tracked by **Git LFS** (verify `git lfs ls-files --size` lists every weight file, not raw large blobs in Git history).
- [ ] Verify unpulled LFS pointer handling: ensure weights were actually pushed with `git lfs push` (`git lfs status` clean).
- [ ] Confirm evaluated commit size (`git ls-files` + LFS objects) is **`<= 1 GB`**.
- [ ] Verify `.gitignore` does **not** ignore anything required inside `submission/` (note: `validate.py` explicitly fails if anything under `submission/` is ignored or untracked).
- [ ] Confirm training code lives cleanly inside the repository (`training/`) so manual judging inspects reproducible original RL code.

## 2. Interface & Sandbox Correctness
- [ ] `submission/agent.py` exports `DoomAgent(observation_space, action_space, device)` with `reset()` and `act(observation)`.
- [ ] `submission/` imports **zero** modules from `training/` or external non-installed scripts.
- [ ] `reset()` clears **all** recurrent hidden states (`GRU`/`LSTM`), frame stacks, and temporal buffers before each unseen map.
- [ ] `act(observation)` sanitizes any `NaN`/`Inf` sensor values and returns `(9,)` integers strictly in `{0, 1}`.
- [ ] Agent performs **zero** disk writes inside the repository directory (uses only `/tmp` if scratch needed) and requires zero internet access.
- [ ] `submission/requirements.txt` contains only needed extra packages (`<= 50`, strict `package==version` format, no `-e`/`-r`/URLs).

## 3. Rules & Algorithmic Integrity
- [ ] **No hand-coded policy heuristics:** Actions derive solely from trained neural parameters (no `if/else` navigation/shooting scripts, `A*`/Dijkstra, `atan2` aimbots, or default SB3 wrappers).
- [ ] **No leakage or forbidden access:** Agent touches neither `env/` internals nor `DoomGame` / `privileged_state()`.
- [ ] **Actual task testing:** Confirm non-trivial completion in **both** stochastic and deterministic (`(logits > 0)` / argmax) evaluation modes on independent unseen combat, exploration, and keycard maps—do NOT rely solely on `validate.py` passing on `two_rooms.wad` or shaped training returns!

## 4. Mandatory Final Validation
- [ ] Commit all weights and `submission/` files locally (`validate.py` warns or fails on uncommitted `submission/` edits).
- [ ] Run `python validate.py --docker` inside the official Linux Docker image (`devforge-doom`) on a CUDA-capable host so CPU (`1` thread), RAM (`8 GB`), VRAM (`2 GB`), and timing quotas (`60s` init, `10s` first `act`, `40 ms/step` map budget) match the real scorer.
- [ ] Inspect recorded visual replays manually to verify genuine aiming, door `+use` pulsing (not bouncing/holding), key backtracking, and exit traversal.
