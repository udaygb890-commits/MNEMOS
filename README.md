# devforge-doom-template

Starter template for **Yugaantar 2026 · DevForge — Track 1: "Can It Play DOOM?"**

> For decades, *"Can it run DOOM?"* was the ultimate hardware test. Now: **can your neural network
> actually play DOOM?** Train an agent that plays unseen levels **zero-shot**: survive ambushes,
> navigate multi-room layouts, find keycards, unlock doors and reach the exit.

No dataset is provided. Your agent learns by interacting with the engine.

## Quickstart

1. Click **"Use this template"** on GitHub to create your team's (public) repository.
2. Set up the environment (Python 3.13, [uv](https://docs.astral.sh/uv/)):

   ```bash
   uv sync                 # installs vizdoom, gymnasium and the official wrapper (env/) in editable mode
   uv run python validate.py
   ```

   Or use the official image, which is exactly what the scorer runs:

   ```bash
   docker build -t devforge-doom .            # or: docker pull <official image tag, announced>
   python validate.py --docker --image devforge-doom   # installs requirements.txt, then runs sandboxed like the scorer
   ```

3. Replace the random baseline in `submission/agent.py` with your trained agent.
4. Put weights in `submission/weights/` (Git LFS) and training code in `training/`.
5. Run `python validate.py --docker` and submit your repo URL.

**Platforms:** Linux (x86-64/ARM), macOS on Apple Silicon (macOS 15+) and Windows (x86-64) all
work with `uv sync` and `validate.py`. Intel Macs have no `vizdoom` 1.3.3 wheel: use Docker or a
Linux machine. Evaluation runs on Linux, so `validate.py --docker` is the closest check.

## Repository layout

```
env/                  official ViZDoom Gymnasium wrapper (doom_env): spaces, sensors, protocol, limits
maps/                 one small test map (NOT an evaluation map); bring your own for training
submission/agent.py   your DoomAgent: the evaluation entry point
submission/weights/   model weights (Git LFS)
training/             your training pipeline
validate.py           run before submitting
tests/                tests for the wrapper and validator (uv run pytest)
docs/                 contract, rules, submission guide, evaluation details
```

## Using the environment

```python
from doom_env import make_env

env = make_env("maps/two_rooms.wad")     # test map; use your own maps for training
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Observations are a dict of `rgb`, `depth`, `vitals`, `rays` and `visible_entities`, all
ego-centric and partially observable. See [docs/CONTRACT.md](docs/CONTRACT.md).
The wrapper's `reward` is a basic default for convenience. Shape your own reward for training.

**Compute tip:** training only on raw pixels is expensive. The `rays`, `visible_entities` and
`vitals` signals run thousands of steps per second on a CPU. Hybrid pixel + spatial models are welcome.

## Hardware at evaluation

One NVIDIA **RTX 3090 (24 GB)** shared between evaluation workers. Each agent gets **2 GB VRAM,
8 GB RAM and 1 CPU thread**, so keep models compact and inference fast
(see [hardware](docs/EVALUATION.md#hardware) and [timeouts](docs/EVALUATION.md#timeouts)).
`validate.py` runs your agent under the same CPU/RAM limits and reports GPU memory.

## Documentation

| Doc | What's inside |
| --- | --- |
| [docs/CONTRACT.md](docs/CONTRACT.md) | Observation/action spaces and the `DoomAgent` interface |
| [docs/RULES.md](docs/RULES.md) | Ground rules: what's allowed, what gets you disqualified |
| [docs/SUBMISSION.md](docs/SUBMISSION.md) | Submission checklist, Git LFS, 1 GB limit, `requirements.txt` |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Map tiers, scoring categories, timeouts, replays |

## Rules in one minute

- Actions must come from **trained neural parameters**: no rule trees, no `A*`/Dijkstra, no `atan2` aimbots,
  no unmodified off-the-shelf SB3.
- Change anything you want **during training**. Evaluation uses the **vanilla engine**, the
  official wrapper and **unseen maps**.
- Create the repo during the hackathon. Libraries are fine; the core architecture and training must be yours.

---

## MNEMOS × KEYSTONE Integration Status

This repository (**MNEMOS**) is integrated with peer repository **KEYSTONE-DOOM** (@ `f6465ba`, preserved unmodified) on the `main` branch. Selective engineering integration is documented in `INTEGRATION_REPORT.md` and `COMPONENT_COMPARISON.md`. Key decisions:

- **Integrated:** JSON config serialization (`config_io.py`), Linux `/proc` hardware fallback, 1-CPU latency quantiles (`profiling.py`), bootstrap CI reporting (`reporting.py`), offline license audit (`license_audit.py`), release verification (`release_verify.py`), deterministic docgen (`docgen.py`), `*.pth.tar`/`.tar` Git LFS coverage (`.gitattributes`).
- **Retained (MNEMOS):** `submission/` competition agent (`agent.py`, `model.py`, `preprocessing.py`, `config.py`), custom recurrent PPO (`training/ppo.py`), `weights_only=True` SHA-256 checkpoint integrity (`training/checkpoint.py`), deterministic seeding (`training/seed.py`).
- **Rejected (KEYSTONE defects):** `EventMemory` (symmetry collapse), `KeyStoneNet` (zero-padding max-pool clamp), KEYSTONE `ppo.py` (`(T,N)` layout scrambling), `weights_only=False`, `17`-macro action controller, combat agent.py, `find_return_11.pth.tar` outside LFS.
- **Isolated research only:** MiniWorld/MiniGrid/CleanRL (`training/external/`), non-violent combined prototype (`training/research_combined/`), zero combat weights in `submission/weights/`.

**Validation:** `uv run --no-sync python validate.py --device cuda` → **PASSED** (525 steps, p50 3.2 ms, p99 5.7 ms, +177 MB GPU, init 2.0s). **35/35 tests** pass. **53/53 checkpoints** SHA-256 verified.
