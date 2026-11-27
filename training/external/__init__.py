"""Isolated external research utilities and provenance registry for MNEMOS.

Always exports pure PyTorch/NumPy/stdlib CleanRL-adapted helpers
(:mod:`training.external.cleanrl_utils`) and pinned provenance/reporting bridges
(:mod:`training.external.provenance`) in any Python environment (including
``MNEMOS/.venv`` without optional ``miniworld`` or ``minigrid`` installed).

Optional 3D/grid research labs (:mod:`training.external.miniworld_lab` and
:mod:`training.external.minigrid_memory_lab`) remain lazily loaded so importing
:mod:`training.external` never fails when optional research packages are absent.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from training.external import cleanrl_utils, provenance
from training.external.cleanrl_utils import (
    CLEANRL_COMMIT_SHA,
    CLEANRL_COMMIT_SHORT,
    REJECTED_CLEANRL_COMPONENTS,
    ClippedExperimentSpec,
    NormalizeRewardRMS,
    RunningMeanStd,
    SeedBundle,
    compute_ppo_diagnostics,
    explained_variance,
    init_actor_critic_heads,
    orthogonal_init,
    reproducible_seed_bundle,
)
from training.external.provenance import (
    KEYSTONE_COMMIT_SHA,
    MINIGRID_COMMIT_SHA,
    MINIWORLD_COMMIT_SHA,
    MNEMOS_COMMIT_SHA,
    SOURCE_PROVENANCE,
    ExternalSourceRecord,
    cross_check_cleanrl_diagnostics_on_results,
    get_source_provenance,
    list_source_records,
    provenance_as_dicts,
    summarize_external_benchmarks,
    verify_local_checkouts,
)

_OPTIONAL_LAB_MODULES: dict[str, tuple[str, ...]] = {
    "miniworld_lab": ("miniworld", "pyglet", "gymnasium"),
    "minigrid_memory_lab": ("minigrid", "gymnasium"),
}


def available_optional_labs() -> dict[str, bool]:
    """Check availability of always-ready modules and optional research labs."""
    out: dict[str, bool] = {
        "cleanrl_utils": True,
        "provenance": True,
    }
    for lab_name, req_pkgs in _OPTIONAL_LAB_MODULES.items():
        out[lab_name] = all(importlib.util.find_spec(pkg) is not None for pkg in req_pkgs)
    return out


def __getattr__(name: str) -> Any:
    if name in _OPTIONAL_LAB_MODULES:
        req_pkgs = _OPTIONAL_LAB_MODULES[name]
        missing = [pkg for pkg in req_pkgs if importlib.util.find_spec(pkg) is None]
        if missing:
            raise ImportError(
                f"Optional external research lab {name!r} requires packages {missing} "
                "(available inside isolated _ext_research_venv, excluded from MNEMOS .venv)."
            )
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "cleanrl_utils",
    "provenance",
    "available_optional_labs",
    "CLEANRL_COMMIT_SHA",
    "CLEANRL_COMMIT_SHORT",
    "KEYSTONE_COMMIT_SHA",
    "MINIGRID_COMMIT_SHA",
    "MINIWORLD_COMMIT_SHA",
    "MNEMOS_COMMIT_SHA",
    "REJECTED_CLEANRL_COMPONENTS",
    "ExternalSourceRecord",
    "SOURCE_PROVENANCE",
    "ClippedExperimentSpec",
    "NormalizeRewardRMS",
    "RunningMeanStd",
    "SeedBundle",
    "compute_ppo_diagnostics",
    "cross_check_cleanrl_diagnostics_on_results",
    "explained_variance",
    "get_source_provenance",
    "init_actor_critic_heads",
    "list_source_records",
    "orthogonal_init",
    "provenance_as_dicts",
    "reproducible_seed_bundle",
    "summarize_external_benchmarks",
    "verify_local_checkouts",
]
