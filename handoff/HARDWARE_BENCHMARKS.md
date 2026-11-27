# Hardware & Environment Benchmarks (`HARDWARE_BENCHMARKS.md`)

## 1. Development Workstation & Runtime Stack
| Resource / Package | Verified Specification |
| --- | --- |
| **GPU** | `NVIDIA GeForce RTX 3070 Laptop GPU` (`8.0 GB` VRAM) |
| **CPU** | `11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz` |
| **System RAM** | `32 GB` nominal (`31.72 GiB` physical usable reported by Windows) |
| **OS Platform** | `Windows 11` (`10.0.26200-SP0`) |
| **Python / Package Tool** | `Python 3.13.18` / `uv 0.13.10` |
| **Deep Learning Stack** | `PyTorch 2.11.0+cu128` (`CUDA 12.8`), `NumPy 2.5.5` |
| **Simulator / UI Stack** | `ViZDoom 1.3.3`, `Gymnasium 1.4.0`, `doom_env 1.0.0-draft`, `pygame-ce 2.5.8` |
| **Container Tooling** | Docker CLI not installed on the development machine |

---

## 2. Dependency Management Practices
- Project workspace uses `pyproject.toml` + `uv.lock` with local editable `env/` (`doom-env`), invoked consistently via `uv run --no-sync` to prevent unintentional solver churn across CUDA builds.
- Runtime inference dependencies inside `submission/requirements.txt` remain **empty** because `Python 3.13`, `vizdoom`, `gymnasium`, `torch`, `jax`, `flax`, `numpy`, `scipy`, `opencv-python-headless`, and `doom_env` are pre-installed in the official evaluation container (`docker/requirements.lock`).
- Research-only packages (such as `pygame-ce`) stay strictly outside `submission/`.

---

## 3. Generic Hardware Profiling Methodology
1. **CPU vs. GPU Neural Latency:** Pin PyTorch CPU threads (`torch.set_num_threads(1)` mirroring `OMP_NUM_THREADS=1`), warm up `50` steps, and time `1,000` forward passes with `torch.cuda.synchronize()` before/after GPU timings so async kernel queue latency is not hidden.
2. **End-to-End Simulator Profiling (`validate.py`):** Measure wall-clock init time, reset time, `first act()` JIT/warmup spike, `p50/p99` decision latency, whole-GPU delta VRAM, and total map compute budget across full `MAP01` episodes.
3. **Training Telemetry (`HardwareMonitor`):** Periodically log CPU%, RAM MB / % / process RSS MB, `nvidia-smi` GPU utilization %, GPU temp C, VRAM used MB, and `torch.cuda.max_memory_allocated()`, enforcing automatic halt thresholds (`88C`, `92% RAM`, `7600 MB VRAM`).

---

## 4. Measured CPU and GPU Benchmarks (`reports/hardware_latency_benchmarks.csv`)

### A. Single-Step Network Forward Pass (`250,250` params, `batch=1`, `1,000` iters)
| Execution Target | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Takeaway |
| --- | --- | --- | --- | --- | --- |
| **CPU (1 Thread)** | **`0.2018`** | **`0.1666`** | **`0.4108`** | **`0.5763`** | Fast L1/L2 cache fit; beats GPU for `batch=1` |
| **CUDA (`RTX 3070`)** | `0.9608` | `0.8380` | `1.8913` | `2.3038` | Kernel-launch overhead dominates tiny `128`-dim GRU |

### B. Full ViZDoom Wrapper & Official Validator End-to-End Measurements
- **`validate.py --device cuda` (`two_rooms.wad:MAP01`, `525` steps):**
  - Initialization: `2.9s` (limit `60s`)
  - First `act()` step: `117 ms` (limit `10,000 ms`)
  - Steady step latency: **`p50 = 3.2 ms`**, **`p99 = 5.2 ms`** (limit `40.0 ms/step` map average; `1.8s` agent time used of `21.0s` map budget)
  - Whole-GPU memory delta: **`+177 MB`** above idle (limit `2,048 MB`)
- **Multi-Scenario ViZDoom Research Runs (`cuda`, headless `render_buffers=False`):**
  - `extended_vizdoom` (`49,152` steps): `2,443.15s` wall clock; CPU `20.4%` mean / `32.2%` max; GPU util `24.3%` mean / `54.0%` max; GPU temp `63.9C` mean / `65.0C` max; RAM `14,979–15,299 MB` (`1,402.8 MB` RSS); PyTorch peak CUDA alloc `23.4 MB`; eval step `p50 = 5.13 ms` mean, `p99 <= 12.07 ms`.
  - `post_stabilization` (`32,768` steps): `1,367.03s` wall clock; CPU `21.0%` mean / `26.6%` max; GPU util `22.6%` mean / `48.0%` max; GPU temp `65.0C` mean / `67.0C` max; RAM `16,267–16,692 MB` (`1,418.4 MB` RSS); PyTorch peak CUDA alloc `22.8 MB`; eval step `p50 = 3.28 ms` mean, `p99 <= 7.55 ms`.
  - `spatial_research` (`48,640` steps, persistent headless + mid/final eval): `2,782.25s` total wall clock (`1,925.83s` train); CPU `16.8%` mean / `29.8%` max; GPU util `23.7%` mean / `48.0%` max; GPU temp `62.1C` mean / `66.0C` max; RAM `14,956–15,421 MB` (`1,416.4 MB` max RSS); PyTorch peak CUDA alloc `22.8 MB`.
- **Short Synthetic Toy Benchmark (`CUDA` vectorized envs):**
  - Phase 6 (`4` parallel envs, `20,480` steps/seed): `~49s` (`~418` steps/s), peak PyTorch CUDA allocation `24.9–29.7 MB`. ViZDoom engine stepping in real C++ maps is **~10x–20x slower** than synthetic toy stepping and is CPU/simulator bound rather than GPU-compute bound.
