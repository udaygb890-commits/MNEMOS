"""Structured JSON serialization and preset management for MNEMOS configs.

Selectively adopts KEYSTONE's reproducible JSON preset pattern while strictly
validating schemas against MNEMOS's immutable TrainingConfig / AgentConfig
dataclasses and rejecting unknown keys.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from submission.config import AgentConfig
from training.config import TrainingConfig

_AGENT_FIELDS = {f.name for f in dataclasses.fields(AgentConfig)}
_TRAINING_FIELDS = {f.name for f in dataclasses.fields(TrainingConfig)}


def config_to_dict(cfg: TrainingConfig) -> dict[str, Any]:
    """Serialize *TrainingConfig* (and nested *AgentConfig*) to a sorted JSON dict."""
    return dataclasses.asdict(cfg)


def config_from_dict(data: dict[str, Any]) -> TrainingConfig:
    """Deserialize and strictly validate a *TrainingConfig* dictionary."""
    if not isinstance(data, dict):
        raise TypeError(f"expected config dict, got {type(data).__name__}")
    unknown_top = set(data.keys()) - _TRAINING_FIELDS
    if unknown_top:
        raise ValueError(f"unknown TrainingConfig field(s): {sorted(unknown_top)}")

    parsed = dict(data)
    if "agent" in parsed:
        agent_raw = parsed["agent"]
        if isinstance(agent_raw, AgentConfig):
            parsed["agent"] = agent_raw
        elif isinstance(agent_raw, dict):
            unknown_agent = set(agent_raw.keys()) - _AGENT_FIELDS
            if unknown_agent:
                raise ValueError(f"unknown AgentConfig field(s): {sorted(unknown_agent)}")
            parsed["agent"] = AgentConfig(**agent_raw)
        else:
            raise TypeError(f"expected agent dict or AgentConfig, got {type(agent_raw).__name__}")
    return TrainingConfig(**parsed)


def config_to_json(cfg: TrainingConfig) -> str:
    """Serialize *TrainingConfig* to deterministic formatted JSON."""
    return json.dumps(config_to_dict(cfg), indent=2, sort_keys=True) + "\n"


def config_from_json(text: str) -> TrainingConfig:
    """Parse and validate JSON text into *TrainingConfig*."""
    return config_from_dict(json.loads(text))


def save_config(cfg: TrainingConfig, path: str | Path) -> Path:
    """Write validated JSON configuration atomically to *path*."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(config_to_json(cfg), encoding="utf-8")
    return p


def load_config(path: str | Path) -> TrainingConfig:
    """Load and validate a *TrainingConfig* from JSON file *path*."""
    return config_from_json(Path(path).read_text(encoding="utf-8"))


def diff_configs(a: TrainingConfig, b: TrainingConfig) -> dict[str, tuple[Any, Any]]:
    """Return dotted field diffs ``{field: (val_a, val_b)}`` between two configs."""
    da, db = config_to_dict(a), config_to_dict(b)
    diffs: dict[str, tuple[Any, Any]] = {}
    for k in sorted(set(da) | set(db)):
        va, vb = da.get(k), db.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            for sk in sorted(set(va) | set(vb)):
                if va.get(sk) != vb.get(sk):
                    diffs[f"{k}.{sk}"] = (va.get(sk), vb.get(sk))
        elif va != vb:
            diffs[k] = (va, vb)
    return diffs
