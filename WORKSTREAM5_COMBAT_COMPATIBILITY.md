# Workstream 5 — Existing Combat Module Compatibility Review

**Source:** KEYSTONE-DOOM @ `f6465ba` ("Point promoted agent at immutable champion checkpoint")
**Review type:** Generic software-interface checks only — no combat policy implementation, optimization, or execution
**Status:** COMPLETE — findings below

---

## 1. Module Dependencies and Checkpoint Requirements

| Component | Path | Dependencies | Checkpoint Required | Status |
|-----------|------|-------------|---------------------|--------|
| `TransferKeyStoneNet` | `transfer/cnn_adapter.py` | `keystone/*` (full stack), `torch`, `find_return_11.pth.tar` | `transfer/weights/champion_frozen.pt` + `find_return_11.pth.tar` | Isolated |
| `PretrainedConvEncoder` | `transfer/cnn_adapter.py:25` | `torch`, `find_return_11.pth.tar` (Ed Beeching MIT conv stem) | `find_return_11.pth.tar` (~1.59 MB) | Isolated |
| KEYSTONE `submission/agent.py` | `submission/agent.py` | `keystone/*`, `transfer/cnn_adapter.py`, `transfer/weights/*` | `champion_frozen.pt` + `find_return_11.pth.tar` | Not MNEMOS submission |
| KEYSTONE `keystone/actions.py` | `keystone/actions.py` | None (stdlib numpy only) | None | Interface-compatible |
| KEYSTONE `training/ppo.py` | `training/ppo.py` | `keystone/*`, `training/exit_finder.py` | None (training only) | Not for inference |

**Checkpoint provenance:**
- `transfer/weights/champion_frozen.pt`: 132-byte Git LFS pointer (not actual weights locally — requires `git lfs pull`)
- `transfer/weights/find_return_11.pth.tar`: ~1.59 MB, tracked by Git LFS in KEYSTONE but **not** in MNEMOS `.gitattributes` (KEYSTONE lacks `*.pth.tar` LFS rule — confirmed defect)
- Both loaded with `weights_only=False` (unsafe deserialization — confirmed KEYSTONE defect #7)

---

## 3. Licensing and Third-Party Model Provenance

| Artefact | Source | License | Provenance Verified? | MNEMOS Reuse? |
|----------|--------|---------|---------------------|---------------|
| `find_return_11.pth.tar` | `edbeeching/3d_control_deep_rl` (GitHub) | **MIT** (verified in `transfer/licenses/EDBEECHING_LICENSE.txt`) | Yes — commit SHA and license text preserved | **No** — KEYSTONE only; explicitly rejected for MNEMOS |
| `champion_frozen.pt` | KEYSTONE-DOOM `f6465ba` | Not stated (no root LICENSE in KEYSTONE-DOOM) | Partially — no commit SHAs recorded for weights | **No** — rejected |
| `cnn_adapter.py` | KEYSTONE-DOOM original | Not stated separately | Yes — source file reviewed | **No** — not imported into MNEMOS |
| `keystone/actions.py` (`legalize_action`) | KEYSTONE-DOOM original | Not stated separately | Yes — source file reviewed | **No** — MNEMOS uses its own action handling |

**License risk:** KEYSTONE-DOOM has no root `LICENSE` file. The Ed Beeching conv stem is MIT-licensed with proper attribution preserved. KEYSTONE's own code licence status is unverified — **do not claim any licence grant** for KEYSTONE-DOOM source code.

---

## 4. Runtime Dependency Conflicts

| Conflict | Detail | Severity |
|----------|--------|----------|
| `weights_only=False` | `cnn_adapter.py:34`, `submission/agent.py:30`, `training/train.py:135`, `training/evaluate.py:116`, `training/migrate.py:34` all use unsafe deserialization | **High** — blocked by MNEMOS `release_verify.py` `FORBIDDEN_SUBMISSION_TOKENS` |
| RGB render buffer | Combat agent requires `render_buffers=True` (RGB in obs); MNEMOS runs `render_buffers=False` | **Medium** — would double simulator step cost |
| `torch.load` without checksum | No SHA-256 sidecar verification on `champion_frozen.pt` or `find_return_11.pth.tar` | **High** — integrity cannot be verified |
| LFS pointer for `champion_frozen.pt` | 132-byte LFS pointer file, not actual weights | **Medium** — requires `git lfs pull` before loading |
| Missing `*.pth.tar` LFS rule | KEYSTONE `.gitattributes` tracks `*.pt`/`*.pth` but not `*.pth.tar` | **Medium** — 1.59 MB blob stored raw in Git (confirmed KEYSTONE defect #6) |

---

## 5. Existing Evaluation Reports and Documented Limitations

**KEYSTONE's own evaluation (`docs/novelty-and-limitations.md`):**
- Claims **zero measured exits** on held-out maps: "Short training budget. The sprint is ~5 hours on CPU-only local hardware; the 30k-step run is a feasibility result, not convergence."
- Documents `0/32` exits on legacy Bernoulli policy (root-cause analysis: exit target was misidentified as Demon monster type 3004)
- Documents TURN_L/turn-right bias (0.727 vs 0.003 after legalization) causing agent to spin left
- Documents novelty reward dominating exit reward (10.4 vs 10.0 per episode)
- Documents **0% deterministic door completion** across all checkpoints — same limitation as MNEMOS
- Marks GPU/VRAM checks as **"not verified locally"** (CPU-only Windows host)

**KEYSTONE's own architecture docs (`docs/architecture.md`) vs. deployed `submission/agent.py` mismatch (confirmed defect #4):**
- Docs describe structured-only Bernoulli `KeyStoneNet` (~1.3 MB `keystone.pt`)
- Deployed agent actually runs `TransferKeyStoneNet` with Ed Beeching RGB conv weights (`find_return_11.pth.tar`), `champion_frozen.pt`, and 17-macro argmax
- **MNEMOS correctly rejects this doc-vs-deployed mismatch**

---

## 6. Does KEYSTONE Combat Architecture Match Its Documentation?

**No — confirmed mismatch (KEYSTONE defect #4):**

| Claim in `docs/architecture.md` | Deployed Reality (`submission/agent.py` `f6465ba`) |
|--------------------------------|---------------------------------------------------|
| "Loads `submission/weights/keystone.pt`, recreates this exact graph" | Loads `champion_frozen.pt` + `find_return_11.pth.tar` via `TransferKeyStoneNet` |
| "Inference uses `torch.inference_mode()`, one CPU thread, deterministic argmax" | Uses `macro_action(int(np.argmax(logits)))` over 17 macros, not Bernoulli argmax |
| "9 independent Bernoulli logits" | 17-macro categorical head (`action_mode="macro"`) |
| No privileged inference input | `training/exit_finder.py` uses privileged `privileged_state()` for shaped rewards (training only — acceptable) |
| `keystone.pt` ~1.3 MB | `champion_frozen.pt` (132-byte LFS pointer) + `find_return_11.pth.tar` (~1.59 MB) |

---

## 7. Technical Risks if Integrated into MNEMOS

| Risk | Impact | Mitigation |
|------|--------|------------|
| Architecture incompatibility (RGB vs. structured sensors, 17-macro vs. 9-Bernoulli) | Cannot load KEYSTONE weights into MNEMOS `DoomPolicyNetwork` | Do not integrate combat weights; keep isolated |
| `weights_only=False` deserialization | Unsafe checkpoint loading, fails MNEMOS `release_verify.py` | Never import into `submission/` |
| No SHA-256 sidecars on combat checkpoints | Integrity cannot be verified | Do not transfer into MNEMOS checkpoint pipeline |
| Missing `*.pth.tar` LFS coverage | 1.59 MB blob outside Git LFS in KEYSTONE | Already fixed in MNEMOS `.gitattributes` |
| KEYSTONE-DOOM has no root LICENSE | Unverifiable licence grant for KEYSTONE source | Do not import KEYSTONE source into MNEMOS |
| `render_buffers=True` requirement | Doubles simulator cost, violates 40ms/step budget | Not compatible with MNEMOS headless rollouts |

---

## 8. Unresolved Requirements

1. **No combat weights exist in MNEMOS** — `submission/weights/` contains only `.gitkeep` (0 bytes). Zero combat training has been performed.
2. **No Tier 1/Tier 4 evaluation maps** — MNEMOS has only `maps/two_rooms.wad` (test map, not an evaluation map).
3. **Docker/Linux validation pending** — `validate.py --docker` cannot run on Windows host without Docker.
4. **KEYSTONE combat module preserved unmodified** at `C:\Users\\Admin\\DevForge\\KEYSTONE-DOOM\` (@ `f6465ba`) — zero files changed.
5. **MNEMOS submission preserved unmodified** — `submission/` has 0 KEYSTONE combat components, 0 macros, 0 RGB path, 0 `weights_only=False`.

---

## 9. Preservation Status

- **KEYSTONE-DOOM** (@ `f6465ba`): **0 files modified** — clean working tree, preserved as peer reference
- **MNEMOS `submission/`**: **0 files modified** — zero KEYSTONE combat policies, macros, or weights transferred
- **MNEMOS `.gitattributes`**: Upgraded with `*.pth.tar`, `*.pt.tar`, `*.tar` LFS rules (fixes KEYSTONE defect #6)
- **MNEMOS `training/release_verify.py`**: `FORBIDDEN_SUBMISSION_TOKENS` blocks `weights_only=False` and other combat-contaminated patterns

**Conclusion:** KEYSTONE's combat module is **software-interface incompatible** with MNEMOS's submission architecture (different observation encoding, action head, checkpoint format, and safety requirements). Both implementations are preserved independently. No combat code has been imported into MNEMOS, and none should be without a separate architecture redesign.