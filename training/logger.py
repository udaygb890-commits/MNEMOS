"""CSV-based experiment logger. Zero external dependencies beyond stdlib."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import TextIO


class ExperimentLogger:
    """Append-only CSV logger for training metrics.

    Usage::

        with ExperimentLogger("runs", "ppo_v1") as log:
            log.save_metadata({"seed": 42, "lr": 3e-4})
            for step in range(1000):
                log.log({"step": step, "loss": 0.5, "reward": 1.0})
    """

    def __init__(
        self,
        log_dir: str | Path,
        name: str = "experiment",
        *,
        fieldnames: list[str] | None = None,
        append: bool = False,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / f"{name}.csv"
        self.meta_path = self.log_dir / f"{name}_meta.json"
        self._start = time.monotonic()
        self._fixed_fields = list(fieldnames) if fieldnames is not None else None
        self._fields: list[str] | None = list(fieldnames) if fieldnames is not None else None
        self._append = append
        self._fh: TextIO | None = None
        self._writer: csv.DictWriter[str] | None = None

        if self._append and self.csv_path.is_file() and self.csv_path.stat().st_size > 0:
            with open(self.csv_path, "r", newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                existing = next(reader, None)
            if existing:
                self._fields = existing
                self._fh = open(self.csv_path, "a", newline="", encoding="utf-8")
                self._writer = csv.DictWriter(
                    self._fh, fieldnames=self._fields, extrasaction="ignore",
                )

    def _open_fresh(self, fields: list[str]) -> None:
        self._fields = fields
        self._fh = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._fh, fieldnames=self._fields, extrasaction="ignore",
        )
        self._writer.writeheader()

    def _expand_schema(self, new_keys: list[str]) -> None:
        assert self._fields is not None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        with open(self.csv_path, "r", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        updated_fields = self._fields + new_keys
        self._open_fresh(updated_fields)
        assert self._writer is not None and self._fh is not None
        for r in rows:
            self._writer.writerow({k: r.get(k, "") for k in updated_fields})
        self._fh.flush()

    def log(self, metrics: dict) -> None:
        """Append one row without mutating *metrics*. *metrics* keys become CSV columns."""
        row = dict(metrics)
        row.setdefault("wall_s", round(time.monotonic() - self._start, 3))

        if self._fields is None:
            self._open_fresh(list(row.keys()))
        elif self._fh is None:
            self._open_fresh(self._fields)
        elif self._fixed_fields is None:
            new_keys = [k for k in row if k not in self._fields]
            if new_keys:
                self._expand_schema(new_keys)

        assert self._writer is not None and self._fh is not None and self._fields is not None
        self._writer.writerow({k: row.get(k, "") for k in self._fields})
        self._fh.flush()

    def save_metadata(self, meta: dict) -> None:
        """Write a JSON sidecar with experiment metadata."""
        self.meta_path.write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8",
        )

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._writer = None

    def __enter__(self) -> ExperimentLogger:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
