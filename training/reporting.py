"""Experiment aggregation and bootstrap confidence-interval reporting.

Selectively integrates KEYSTONE's bootstrap CI summary pattern (training/report.py)
with MNEMOS's cutoff-aware metrics and CSV/JSONL experiment records.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_METRICS: tuple[str, ...] = (
    "attempted_exit_rate_20",
    "completed_exit_rate_20",
    "rollout_cutoffs",
    "approx_kl",
    "grad_norm",
    "train_return_20",
    "exit",
    "steps",
    "latency_p50_ms",
    "latency_p99_ms",
)


def bootstrap_ci(
    values: Iterable[float],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for the sample mean."""
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1 or n_resamples < 1:
        val = float(arr[0])
        return (val, val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) * 50.0
    lo, hi = np.percentile(means, (alpha, 100.0 - alpha))
    return (float(lo), float(hi))


def load_experiment_records(path: str | Path) -> list[dict]:
    """Load experiment rows from either CSV or JSONL files."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"experiment record file not found: {p}")
    if p.suffix.lower() == ".jsonl":
        records: list[dict] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
        return records
    if p.suffix.lower() == ".csv":
        with p.open("r", newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    raise ValueError(f"unsupported experiment file extension {p.suffix!r} (expected .csv or .jsonl)")


def summarize_records(
    records: list[dict],
    *,
    group_by: str | None = None,
    metrics: Iterable[str] = DEFAULT_METRICS,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, dict[str, float]]]:
    """Group records and compute count, mean, std, and 95% bootstrap CI per metric."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        key = str(rec.get(group_by, "all")) if group_by else "all"
        grouped[key].append(rec)

    summary: dict[str, dict[str, dict[str, float]]] = {}
    metrics_list = list(metrics)
    for gname, rows in grouped.items():
        g_stats: dict[str, dict[str, float]] = {}
        for m in metrics_list:
            vals: list[float] = []
            for r in rows:
                if m in r and r[m] not in (None, ""):
                    try:
                        v = float(r[m])
                        if np.isfinite(v):
                            vals.append(v)
                    except (TypeError, ValueError):
                        continue
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            lo, hi = bootstrap_ci(arr, n_resamples=n_resamples, seed=seed)
            g_stats[m] = {
                "n": float(arr.size),
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "min": float(arr.min()),
                "max": float(arr.max()),
                "ci95_low": lo,
                "ci95_high": hi,
            }
        summary[gname] = g_stats
    return summary


def format_summary_markdown(summary: dict[str, dict[str, dict[str, float]]]) -> str:
    """Format *summarize_records* output as concise Markdown tables."""
    lines: list[str] = []
    for group, mdict in summary.items():
        lines.append(f"### Group: `{group}`")
        lines.append("| Metric | n | Mean | SD | 95% Bootstrap CI |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for m, st in mdict.items():
            lines.append(
                f"| `{m}` | {int(st['n'])} | {st['mean']:.4f} | {st['std']:.4f} | "
                f"[{st['ci95_low']:.4f}, {st['ci95_high']:.4f}] |"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"
