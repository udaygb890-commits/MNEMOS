"""Resource-consumption and inference-latency measurement utilities."""

from __future__ import annotations

import time
from contextlib import contextmanager

import torch


@contextmanager
def measure_time():
    """Yield a dict whose ``elapsed_s`` key is set when the block exits.

    Usage::

        with measure_time() as t:
            do_work()
        print(t["elapsed_s"])
    """
    result: dict[str, float] = {"elapsed_s": 0.0}
    start = time.perf_counter()
    yield result
    result["elapsed_s"] = time.perf_counter() - start


def _should_sync_cuda(sync_cuda: bool | None) -> bool:
    if sync_cuda is not None:
        return bool(sync_cuda and torch.cuda.is_available())
    return torch.cuda.is_available() and torch.cuda.is_initialized()


def measure_latency(
    fn,
    *args,
    warmup: int = 5,
    iterations: int = 50,
    sync_cuda: bool | None = None,
    **kwargs,
) -> dict:
    """Call *fn* many times and return latency statistics in milliseconds."""
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}")

    for _ in range(warmup):
        fn(*args, **kwargs)
    do_sync = _should_sync_cuda(sync_cuda)
    if do_sync:
        torch.cuda.synchronize()

    times: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        if do_sync:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    times.sort()
    n = len(times)
    return {
        "min_ms": times[0] * 1000,
        "p50_ms": times[n // 2] * 1000,
        "p99_ms": times[min(n - 1, int(n * 0.99))] * 1000,
        "max_ms": times[-1] * 1000,
        "mean_ms": sum(times) / n * 1000,
        "iterations": n,
    }


def gpu_memory_snapshot() -> dict:
    """Current PyTorch CUDA tensor memory usage (empty dict if CUDA inactive).

    Note: measures PyTorch allocator usage, not CUDA driver/context overhead.
    """
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return {}
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }


def reset_gpu_stats() -> None:
    """Reset CUDA peak-memory counters and free cached memory when active."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    """Compute min/mean/p50/p95/p99/max summary statistics from millisecond samples."""
    if not latencies_ms:
        raise ValueError("latencies_ms must be non-empty")
    ordered = sorted(float(x) for x in latencies_ms)
    n = len(ordered)

    def _pct(q: float) -> float:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        return ordered[idx]

    return {
        "count": float(n),
        "min_ms": ordered[0],
        "mean_ms": sum(ordered) / n,
        "p50_ms": _pct(0.50),
        "p95_ms": _pct(0.95),
        "p99_ms": _pct(0.99),
        "max_ms": ordered[-1],
    }


def profile_agent_loop(
    agent,
    observations: list[dict],
    *,
    budget_ms: float = 40.0,
    pin_single_thread: bool = True,
) -> dict:
    """Profile an inference agent across *observations* (observation-only, no weights mutated)."""
    if not observations:
        raise ValueError("observations must be non-empty")
    import numpy as np

    prev_threads = torch.get_num_threads()
    if pin_single_thread:
        torch.set_num_threads(1)
    try:
        agent.reset()
        latencies_ms: list[float] = []
        prev_action = None
        repeated = 0
        valid_actions = True
        sync = torch.cuda.is_available() and torch.cuda.is_initialized()

        for obs in observations:
            t0 = time.perf_counter()
            act = agent.act(obs)
            if sync:
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(act)
            if arr.shape != (9,) or not np.all((arr == 0) | (arr == 1)):
                valid_actions = False
            if prev_action is not None and np.array_equal(arr, prev_action):
                repeated += 1
            prev_action = arr.copy()

        stats = summarize_latencies(latencies_ms)
        stuck_rate = repeated / max(1, len(observations) - 1) if len(observations) > 1 else 0.0
        return {
            **stats,
            "stuck_rate": float(stuck_rate),
            "valid_actions": bool(valid_actions),
            "budget_ms": float(budget_ms),
            "within_budget": bool(stats["mean_ms"] <= budget_ms and stats["p95_ms"] <= budget_ms),
        }
    finally:
        if pin_single_thread:
            torch.set_num_threads(prev_threads)
