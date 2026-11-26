# Training

Put your training pipeline here: environment setup, reward shaping, curriculum, model code, logs.
Judges review this folder during manual review.

You may modify the engine, maps and game variables freely **for training**. Evaluation always uses
the vanilla engine through the official `doom_env` wrapper, so train on `doom_env` observations.

## Phase 2 Foundation Modules

- `config.py`: `TrainingConfig` (embeds `submission.config.AgentConfig`).
- `seed.py`: `set_seed()` and `get_experiment_metadata()`.
- `validation.py`: `validate_observation()` and `validate_action()` schema/range/NaN checks.
- `checkpoint.py`: `save_checkpoint()`, `load_checkpoint()`, `verify_checkpoint()` with SHA-256 sidecar and `weights_only=True`-safe metadata.
- `logger.py`: `ExperimentLogger` CSV + JSON metadata logger.
- `profiling.py`: `measure_time()`, `measure_latency()`, `gpu_memory_snapshot()`, `reset_gpu_stats()`.

## Environment Note

PyTorch with CUDA is pre-installed in `.venv` (`torch==2.11.0+cu128`) and is provided in the
official evaluation image (`docker/requirements.lock`), intentionally omitted from `pyproject.toml`.
Always execute scripts and tests with `uv run --no-sync` so `uv` does not strip the pre-installed
CUDA PyTorch from `.venv`.
