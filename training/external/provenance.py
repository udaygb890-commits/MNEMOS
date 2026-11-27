"""Consolidated provenance registry and cross-benchmark diagnostics bridge.

Pins exact 40-character Git commits, verified license files and metadata
discrepancies, attribution notices, integrated components, and rejected
components across MNEMOS, KEYSTONE-DOOM, CleanRL, MiniWorld, and MiniGrid.

Also bridges ``training.reporting``, ``training.checkpoint``, and
``training.external.cleanrl_utils`` over the preserved external-research
artifacts without modifying ``training/ppo.py`` or ``submission/``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from training.checkpoint import inspect_checkpoint_safe
from training.external.cleanrl_utils import (
    CLEANRL_COMMIT_SHA,
    REJECTED_CLEANRL_COMPONENTS,
    ClippedExperimentSpec,
    RunningMeanStd,
    explained_variance,
)
from training.reporting import bootstrap_ci, load_experiment_records, summarize_records

MNEMOS_COMMIT_SHA = "87f2b7fa33ffadd52b080da2d426b7e2f851654e"
KEYSTONE_COMMIT_SHA = "f6465bad5dc9d6991a926b82dcb1b3724866415f"
MINIWORLD_COMMIT_SHA = "c660156dd73994e55ad81a4e2925582399446aba"
MINIGRID_COMMIT_SHA = "9b3916d7f6e32a6e6255a25894783ed5e18c43c7"


def _validate_sha40(name: str, value: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ValueError(f"{name} must be a 40-char lowercase hex git SHA, got {value!r}")
    return value


@dataclass(frozen=True)
class ExternalSourceRecord:
    """Immutable provenance, license, attribution, and disposition record."""

    key: str
    name: str
    upstream_url: str
    local_path: str
    commit_sha: str
    commit_short: str
    commit_subject: str
    declared_license: str
    verified_license: str
    license_file: str
    license_discrepancy_note: str
    attribution_notice: str
    integration_status: str
    target_env: str
    integrated_components: tuple[str, ...]
    rejected_components: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_sha40(f"{self.key}.commit_sha", self.commit_sha)
        if self.commit_short != self.commit_sha[:7]:
            raise ValueError(
                f"{self.key}.commit_short ({self.commit_short!r}) must match commit_sha[:7]"
            )
        for field_name in (
            "key",
            "name",
            "upstream_url",
            "local_path",
            "commit_subject",
            "declared_license",
            "verified_license",
            "license_file",
            "license_discrepancy_note",
            "attribution_notice",
            "integration_status",
            "target_env",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{self.key}.{field_name} must be a non-empty string")
        if not self.integrated_components:
            raise ValueError(f"{self.key}.integrated_components must be non-empty")
        if not self.rejected_components:
            raise ValueError(f"{self.key}.rejected_components must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        data = dataclasses.asdict(self)
        data["integrated_components"] = list(self.integrated_components)
        data["rejected_components"] = list(self.rejected_components)
        return data


_RECORDS: tuple[ExternalSourceRecord, ...] = (
    ExternalSourceRecord(
        key="cleanrl",
        name="CleanRL",
        upstream_url="https://github.com/vwxyzjn/cleanrl",
        local_path="_external_repos/cleanrl",
        commit_sha=CLEANRL_COMMIT_SHA,
        commit_short=CLEANRL_COMMIT_SHA[:7],
        commit_subject="docs: fix PPO title, variable typo, baselines URL, and PQN doc URL (#549)",
        declared_license='MIT (pyproject.toml license = "MIT"; LICENSE lines 1-21)',
        verified_license="MIT (selective MIT-only adaptation; aggregate LICENSE classified NOASSERTION)",
        license_file="LICENSE",
        license_discrepancy_note=(
            "Root LICENSE concatenates primary MIT notice (lines 1-21) with third-party "
            "Apache-2.0 (lines 26-45, 297-316), MIT (lines 48-71, 123-293), and BSD-2-Clause "
            "(lines 74-121) blocks, causing automated scanners to label the aggregate file "
            "NOASSERTION. Only MIT-licensed patterns from cleanrl/ppo.py, ppo_atari_lstm.py, "
            "ppo_continuous_action.py, and ppo_rnd_envpool.py were adapted; zero Apache-2.0 or "
            "BSD-2-Clause files are used."
        ),
        attribution_notice=(
            "Copyright (c) 2019 CleanRL developers (MIT License); adapted selectively in "
            "training/external/cleanrl_utils.py with full MIT notice preserved."
        ),
        integration_status="selectively_adapted_mit_patterns",
        target_env="MNEMOS .venv & _ext_research_venv (pure PyTorch/NumPy/stdlib)",
        integrated_components=(
            "training/external/cleanrl_utils.py::orthogonal_init",
            "training/external/cleanrl_utils.py::init_actor_critic_heads",
            "training/external/cleanrl_utils.py::explained_variance",
            "training/external/cleanrl_utils.py::RunningMeanStd",
            "training/external/cleanrl_utils.py::NormalizeRewardRMS",
            "training/external/cleanrl_utils.py::compute_ppo_diagnostics",
            "training/external/cleanrl_utils.py::ClippedExperimentSpec",
            "training/external/cleanrl_utils.py::SeedBundle & reproducible_seed_bundle",
        ),
        rejected_components=(
            "tyro CLI parser (replaced by strict ClippedExperimentSpec JSON validator)",
            "wandb online experiment tracking (MNEMOS enforces strictly offline logging)",
            "tensorboard SummaryWriter (replaced by offline CSV/JSONL ExperimentLogger)",
            "envpool (C++ Atari/Gym binding incompatible with ViZDoom & Python >=3.13)",
            "gym==0.23.1 & gymnasium==0.29.1 (conflicts with MNEMOS gymnasium 1.4.0)",
            "requires-python >=3.8,<3.11 & torch==2.4.1 (conflicts with Python 3.13.18 & torch 2.11.0+cu128)",
            "cleanrl_utils/atari_wrappers.py, FrameStack, cv2, ale-py",
            "Atari 84x84 grayscale Conv2d+LSTM+Categorical agent architecture",
            "cleanrl_utils cloud/CLI tools (reproduce/resume/submit_exp/docker_build/tuner/huggingface/plot)",
            "cleanrl_utils/evals/ppo_eval.py unsafe torch.load without weights_only=True",
            "Apache-2.0 (ppo_procgen, ppg_procgen, qdagger_*) & BSD-2-Clause (sac_continuous_action) scripts",
        ),
    ),
    ExternalSourceRecord(
        key="miniworld",
        name="Farama MiniWorld",
        upstream_url="https://github.com/Farama-Foundation/Miniworld",
        local_path="_external_repos/Miniworld",
        commit_sha=MINIWORLD_COMMIT_SHA,
        commit_short=MINIWORLD_COMMIT_SHA[:7],
        commit_subject="Bump actions/download-artifact from 4 to 7 (#138)",
        declared_license='Apache (setup.py license="Apache", license_files=("LICENSE",); README.md line 36 says MIT)',
        verified_license="Apache-2.0",
        license_file="license",
        license_discrepancy_note=(
            "Root lowercase 'license' file contains the complete 179-line Apache License Version 2.0 "
            "text (Copyright (c) 2019 Maxime Chevalier-Boisvert; Copyright (c) 2022 Farama Foundation) "
            "and installed miniworld==2.1.0 metadata reports 'Apache', whereas README.md line 36 still "
            "lists 'MIT license' and setup.py references uppercase 'LICENSE' vs lowercase 'license'."
        ),
        attribution_notice=(
            "Copyright (c) 2019 Maxime Chevalier-Boisvert; Copyright (c) 2022 Farama Foundation "
            "(Apache License 2.0). Isolated in _ext_research_venv and training/external/miniworld_lab.py."
        ),
        integration_status="isolated_research_sandbox",
        target_env="_ext_research_venv (Python 3.13 + pyglet 1.5.31 + miniworld 2.1.0 + CUDA PyTorch)",
        integrated_components=(
            "training/external/miniworld_lab.py::MiniWorldCNNGRU (196,996-param standalone 3D RGB CNN+GRUCell)",
            "training/external/miniworld_lab.py::NON_VIOLENT_MINIWORLD_ENVS allowlist",
            "training/external/miniworld_lab.py::close_miniworld_env & _MiniWorldEnvFactory (AsyncVectorEnv + shadow_window cleanup)",
            "training/external/miniworld_lab.py::compute_red_beacon_potential_batch (RGB-only training shaping)",
            "training/experiments/external_research/miniworld/ (SHA-256 weights_only=True checkpoints + JSONL/CSV/CI artifacts)",
        ),
        rejected_components=(
            "MiniWorld-CollectHealth-v0 (health-decay death loop & 8-action inventory semantics)",
            "Non-allowlisted manipulation/unrelated envs (PickupObjects, PutNext, RoomObjects, Sidewalk, Sign, YMaze*, Maze-v0)",
            "Privileged info['goal_pos'] shared numpy reference in MiniWorld-TMaze* (never accessed by policy/shaping)",
            "pyglet<2.0 (1.5.31) runtime dependency excluded from MNEMOS production .venv & docker/requirements.lock",
            "Direct weight or architecture transfer from MiniWorldCNNGRU into MNEMOS submission/ DoomPolicyNetwork",
        ),
    ),
    ExternalSourceRecord(
        key="minigrid",
        name="Farama MiniGrid",
        upstream_url="https://github.com/Farama-Foundation/Minigrid",
        local_path="_external_repos/Minigrid",
        commit_sha=MINIGRID_COMMIT_SHA,
        commit_short=MINIGRID_COMMIT_SHA[:7],
        commit_subject="Fix homepage logo visibility in dark mode (#560)",
        declared_license='MIT License (pyproject.toml license = { text = "MIT License" }, OSI MIT classifier)',
        verified_license="Apache-2.0 (LICENSE excerpt/patch artifact on disk) / MIT License (pyproject.toml & 3.2.0 metadata)",
        license_file="LICENSE",
        license_discrepancy_note=(
            "Upstream Minigrid checkout LICENSE file (40 lines) is an Apache-2.0 license excerpt "
            "containing a literal unified-diff hunk header ('@@ -154,49 +194,23 @@' at line 18, "
            "truncated between Section 1 and Sections 8-9, missing copyright lines), whereas "
            "pyproject.toml and installed minigrid==3.2.0 metadata declare 'MIT License'. Both "
            "forms are permissive; the exact file discrepancy is recorded verbatim."
        ),
        attribution_notice=(
            "Farama-Foundation/Minigrid (v3.2.0 pyproject.toml/metadata: MIT License; upstream LICENSE "
            "file at 9b3916d7 contains truncated Apache-2.0 patch excerpt). Isolated in _ext_research_venv "
            "and training/external/minigrid_memory_lab.py."
        ),
        integration_status="isolated_research_sandbox",
        target_env="_ext_research_venv (CPU-only PPO benchmark; minigrid 3.2.0 + gymnasium 1.4.0)",
        integrated_components=(
            "training/external/minigrid_memory_lab.py::CompactMiniGridObsWrapper & encode_minigrid_obs (984-D vs 2,835-D FlatObsWrapper)",
            "training/external/minigrid_memory_lab.py::MiniGridGRUPolicy (126,184 params) vs MiniGridMemorylessPolicy (126,217 params)",
            "training/external/minigrid_memory_lab.py::train_minigrid_ppo & evaluate_frozen_policy (CPU-only MemoryS7->S9 & DoorKey-6x6->8x8/Unlock)",
            "training/external/minigrid_memory_lab.py::probe_doom_agent_reset_lifecycle (read-only DoomAgent reset check)",
            "training/experiments/external_research/minigrid/ (4 SHA-256 weights_only=True checkpoints + minigrid_results.json)",
        ),
        rejected_components=(
            "minigrid.wrappers.FlatObsWrapper (2,835-D inflated vector replaced by 984-D CompactMiniGridObsWrapper)",
            "minigrid runtime dependency inside MNEMOS production .venv, docker/requirements.lock, or submission/",
            "Hazardous/adversarial/unrelated Minigrid envs (LavaGap, Crossing, DynamicObstacles, ObstructedMaze, BabyAI)",
            "Direct weight or architecture transfer from MiniGrid policies into MNEMOS submission/ DoomPolicyNetwork",
        ),
    ),
    ExternalSourceRecord(
        key="keystone_doom",
        name="KEYSTONE-DOOM",
        upstream_url="Peer local repository (KEYSTONE-DOOM)",
        local_path="KEYSTONE-DOOM",
        commit_sha=KEYSTONE_COMMIT_SHA,
        commit_short=KEYSTONE_COMMIT_SHA[:7],
        commit_subject="Point promoted agent at immutable champion checkpoint",
        declared_license="No root LICENSE file (devforge-doom-template derived; UNKNOWN)",
        verified_license="No root LICENSE file (audits in docs/research-and-license-audit.md; MIT EDBEECHING reference excluded)",
        license_file="None at root (docs/research-and-license-audit.md)",
        license_discrepancy_note=(
            "KEYSTONE-DOOM shares the unlicensed devforge-doom-template pyproject.toml and carries no root "
            "LICENSE file. Only non-policy engineering utilities (with confirmed defects removed) were "
            "selectively consolidated into MNEMOS; no KEYSTONE weights, agent, or policies were imported."
        ),
        attribution_notice="KEYSTONE-DOOM (peer repository pinned at f6465ba, unmodified).",
        integration_status="selective_engineering_reference",
        target_env="MNEMOS (consolidated engineering utilities only)",
        integrated_components=(
            "training/checkpoint.py::safe_migrate_state_dict & inspect_checkpoint_safe (hardened with weights_only=True & .bias safety)",
            "training/config_io.py (JSON config round-trip & diffing with strict unknown-key rejection)",
            "training/profiling.py::summarize_latencies & profile_agent_loop (1-CPU latency quantiles)",
            "training/reporting.py::bootstrap_ci, load_experiment_records, summarize_records",
            ".gitattributes (*.pth.tar, *.pt.tar, *.tar Git LFS rules) & training/release_verify.py",
            "training/research_combined/prototype.py (OrthogonalSlotMemory & -inf masked_max_pool in ToyPuzzleEnv)",
        ),
        rejected_components=(
            "keystone/memory.py::EventMemory (confirmed K-slot zero-init symmetry collapse)",
            "keystone/model.py::KeyStoneNet (confirmed zero-padding negative max-pool clamp & 1,249-D schema)",
            "KEYSTONE training/ppo.py (confirmed (T,N).reshape(T*N) env-interleaving BPTT bug)",
            "weights_only=False deserialization across KEYSTONE agent.py & training/*.py",
            "keystone/actions.py (17-macro controller), submission/agent.py, transfer/cnn_adapter.py, champion_frozen.pt, find_return_11.pth.tar",
            "KEYSTONE combat/curriculum WADs, mapgen.py, exit_finder.py, demos.py, bc.py, dagger.py",
        ),
    ),
    ExternalSourceRecord(
        key="mnemos",
        name="MNEMOS",
        upstream_url="Local primary repository (MNEMOS; base devforge-doom-template)",
        local_path="MNEMOS",
        commit_sha=MNEMOS_COMMIT_SHA,
        commit_short=MNEMOS_COMMIT_SHA[:7],
        commit_subject="Phase 5: Verify recurrent memory and puzzle generalization",
        declared_license="No root LICENSE file (doom-env 1.0.0.dev0 reports UNKNOWN in metadata)",
        verified_license="Local competition template workspace (doom-env UNKNOWN preserved honestly)",
        license_file="None at root (THIRD_PARTY_LICENSES.md audits 23 runtime packages)",
        license_discrepancy_note=(
            "Official starter template (devforge-doom-template / doom-env) has no LICENSE or NOTICE file; "
            "training/license_audit.py classifies doom-env honestly as UNKNOWN / unverified rather than "
            "assuming MIT. Installed runtime dependencies in MNEMOS .venv are 100% permissive or weak-copyleft "
            "(with LGPL v2.1 pygame-ce confined to training visualization only)."
        ),
        attribution_notice="MNEMOS primary workspace at main commit 87f2b7f (official files & submission/ preserved untouched).",
        integration_status="host_repository",
        target_env="MNEMOS .venv (Python 3.13.18 + torch 2.11.0+cu128 + vizdoom 1.3.3 + gymnasium 1.4.0)",
        integrated_components=(
            "submission/* (untouched DoomAgent, DoomPolicyNetwork 250,250 params, 1,041-D preprocessing)",
            "training/ppo.py & training/rollout.py (untouched Dual-Clip + KL early-stop + sequence-preserving RolloutBuffer)",
            "training/checkpoint.py, training/reporting.py, training/license_audit.py, training/release_verify.py, training/seed.py",
            "training/external/ (isolated external research utilities, provenance registry, and sandbox labs)",
        ),
        rejected_components=(
            "Direct coupling of external research labs, MiniWorld/MiniGrid packages, or CleanRL runtime deps into submission/ or training/ppo.py",
            "NonCombatProgressTracker door auto-close bounce penalty software bug (documented in tests/test_software_correctness_audit.py)",
        ),
    ),
)

SOURCE_PROVENANCE: Mapping[str, ExternalSourceRecord] = MappingProxyType(
    {rec.key: rec for rec in _RECORDS}
)


def get_source_provenance(key: str) -> ExternalSourceRecord:
    """Return the pinned :class:`ExternalSourceRecord` for *key*."""
    if key not in SOURCE_PROVENANCE:
        raise KeyError(
            f"Unknown external provenance key {key!r}; expected one of {sorted(SOURCE_PROVENANCE)}"
        )
    return SOURCE_PROVENANCE[key]


def list_source_records() -> tuple[ExternalSourceRecord, ...]:
    """Return all pinned :class:`ExternalSourceRecord` entries in canonical order."""
    return _RECORDS


def provenance_as_dicts() -> dict[str, dict[str, Any]]:
    """Return all provenance records as JSON-serializable nested dictionaries."""
    return {rec.key: rec.to_dict() for rec in _RECORDS}


def _git_head(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip().lower()


def verify_local_checkouts(workspace_root: str | Path) -> dict[str, Any]:
    """Verify git HEAD SHAs of local MNEMOS, KEYSTONE-DOOM, and _external_repos when present."""
    ws = Path(workspace_root).resolve()
    rel_map = {
        "mnemos": "MNEMOS",
        "keystone_doom": "KEYSTONE-DOOM",
        "cleanrl": "_external_repos/cleanrl",
        "miniworld": "_external_repos/Miniworld",
        "minigrid": "_external_repos/Minigrid",
    }
    checks: dict[str, dict[str, Any]] = {}
    all_matched = True
    for key, rel in rel_map.items():
        rec = SOURCE_PROVENANCE[key]
        candidate = ws / rel
        if not candidate.is_dir():
            checks[key] = {
                "present": False,
                "path": str(candidate),
                "expected_sha": rec.commit_sha,
                "actual_sha": None,
                "matched": None,
            }
            continue
        actual = _git_head(candidate)
        matched = actual == rec.commit_sha
        if actual is not None and not matched:
            all_matched = False
        checks[key] = {
            "present": True,
            "path": str(candidate),
            "expected_sha": rec.commit_sha,
            "actual_sha": actual,
            "matched": matched,
        }
    return {"workspace_root": str(ws), "all_present_matched": all_matched, "repos": checks}


def _inspect_external_checkpoints(ext_dir: Path) -> dict[str, dict[str, Any]]:
    """Safely inspect all external-research ``.pt`` checkpoints with ``weights_only=True``."""
    out: dict[str, dict[str, Any]] = {}
    for pt_path in sorted(ext_dir.rglob("*.pt")):
        rel = pt_path.relative_to(ext_dir).as_posix()
        info = inspect_checkpoint_safe(pt_path, verify_sidecar=True)
        out[rel] = {
            "file_bytes": info["file_bytes"],
            "sha256": info["sha256"],
            "sidecar_present": info["sidecar_present"],
            "parameter_count": info["parameter_count"],
            "parameter_bytes": info["parameter_bytes"],
            "tensor_count": info["tensor_count"],
            "has_optimizer": info["has_optimizer"],
            "metadata_keys": sorted((info.get("metadata") or {}).keys()),
            "metadata": info.get("metadata") or {},
        }
    return out


def _cross_check_miniworld(
    mw_dir: Path,
    ckpt_map: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    mw_res = json.loads((mw_dir / "miniworld_results.json").read_text(encoding="utf-8"))
    tc = mw_res["train_config"]
    spec = ClippedExperimentSpec(
        exp_name="miniworld_nonviolent_3d_ppo",
        seed=int(tc["seed"]),
        deterministic=False,
        learning_rate=float(tc["learning_rate"]),
        gamma=float(tc["gamma"]),
        gae_lambda=float(tc["gae_lambda"]),
        clip_coef=float(tc["ppo_clip"]),
        update_epochs=int(tc["ppo_epochs"]),
        ent_coef=float(tc["entropy_coeff"]),
        vf_coef=float(tc["value_loss_coeff"]),
        max_grad_norm=float(tc["max_grad_norm"]),
        rollout_steps=int(tc["rollout_steps"]),
        batch_size=int(tc["batch_seqs"]),
        num_envs=int(tc["num_envs"]),
        total_steps=int(mw_res["total_env_steps"]),
        target_kl=float(tc["target_kl"]),
        orthogonal_init=True,
    )

    train_rows = load_experiment_records(mw_dir / "miniworld_train.csv")
    kls = [float(r["approx_kl"]) for r in train_rows]
    value_losses = [float(r["value_loss"]) for r in train_rows]
    grad_norms = [float(r["grad_norm"]) for r in train_rows]
    entropies = [float(r["entropy"]) for r in train_rows]
    kl_stops = sum(float(r["kl_early_stops"]) for r in train_rows)
    recent_succ = [float(r["train_success_recent"]) for r in train_rows]
    recent_ret = [float(r["train_raw_return_recent"]) for r in train_rows]

    rms_kl = RunningMeanStd(shape=())
    rms_kl.update(kls)
    kl_ci = bootstrap_ci(kls, n_resamples=1000, seed=int(tc["seed"]))
    vloss_ci = bootstrap_ci(value_losses, n_resamples=1000, seed=int(tc["seed"]))
    ev_succ_ret = explained_variance(recent_succ, recent_ret)

    ep_rows = load_experiment_records(mw_dir / "miniworld_eval_episodes.jsonl")
    for row in ep_rows:
        row["group_key"] = f"{row['policy']}|{row['split']}|{row['mode']}|{row['env_id']}"
    recomputed_ci = summarize_records(
        ep_rows,
        group_by="group_key",
        metrics=("success", "return", "steps"),
        n_resamples=1000,
        seed=int(tc["seed"]),
    )
    ci_exact_parity = recomputed_ci == mw_res["bootstrap_ci_summary"]

    base_info = ckpt_map["miniworld/miniworld_baseline.pt"]
    trained_info = ckpt_map["miniworld/miniworld_trained.pt"]
    ckpt_sha_match = (
        base_info["sha256"] == mw_res["checkpoints"]["baseline_sha256"]
        and trained_info["sha256"] == mw_res["checkpoints"]["trained_sha256"]
    )

    return {
        "spec_bridged": spec.to_dict(),
        "train_updates_observed": len(train_rows),
        "approx_kl_rms": {
            "mean": float(rms_kl.mean),
            "std": float(rms_kl.std()),
            "max": max(kls),
            "target_kl": float(tc["target_kl"]),
            "within_target_kl": max(kls) <= float(tc["target_kl"]),
            "kl_early_stops_total": kl_stops,
            "bootstrap_ci95": [kl_ci[0], kl_ci[1]],
        },
        "value_loss_stats": {
            "first": value_losses[0],
            "last": value_losses[-1],
            "min": min(value_losses),
            "max": max(value_losses),
            "bootstrap_ci95": [vloss_ci[0], vloss_ci[1]],
        },
        "grad_norm_max": max(grad_norms),
        "entropy_first_last": [entropies[0], entropies[-1]],
        "explained_variance_recent_succ_vs_return": ev_succ_ret,
        "episode_records_count": len(ep_rows),
        "bootstrap_ci_groups_count": len(recomputed_ci),
        "bootstrap_ci_exact_parity": ci_exact_parity,
        "checkpoints_sha256_match": ckpt_sha_match,
    }


def _cross_check_minigrid(
    mg_dir: Path,
    ckpt_map: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    mg_res = json.loads((mg_dir / "minigrid_results.json").read_text(encoding="utf-8"))
    mg_seed = int(mg_res["seed"])

    prov_sha = mg_res["minigrid_provenance"]["commit_sha"]
    prov_match = prov_sha == MINIGRID_COMMIT_SHA

    specs_bridged: dict[str, dict[str, Any]] = {}
    ckpt_checks: dict[str, bool] = {}
    bootstrap_evals: dict[str, dict[str, Any]] = {}

    ckpt_rel_by_key = {
        ("memory_benchmark", "gru"): "minigrid/gru_memory.pt",
        ("memory_benchmark", "memoryless"): "minigrid/mlp_baseline.pt",
        ("doorkey_benchmark", "gru"): "minigrid/gru_doorkey.pt",
        ("doorkey_benchmark", "memoryless"): "minigrid/mlp_doorkey.pt",
    }

    for bench in ("memory_benchmark", "doorkey_benchmark"):
        bootstrap_evals[bench] = {}
        for kind in ("gru", "memoryless"):
            run_block = mg_res[bench][kind]
            train_meta = run_block["train"]["checkpoint_info"]["metadata"]
            cfg = train_meta["config"]
            spec = ClippedExperimentSpec(
                exp_name=f"minigrid_{bench}_{kind}",
                seed=int(cfg["seed"]),
                deterministic=False,
                learning_rate=float(cfg["lr"]),
                gamma=float(cfg["gamma"]),
                gae_lambda=float(cfg["gae_lambda"]),
                clip_coef=float(cfg["clip_eps"]),
                update_epochs=int(cfg["ppo_epochs"]),
                ent_coef=float(cfg["entropy_coef"]),
                vf_coef=float(cfg["value_coef"]),
                max_grad_norm=float(cfg["max_grad_norm"]),
                rollout_steps=int(cfg["rollout_steps"]),
                batch_size=int(cfg["minibatch_envs"]),
                num_envs=int(cfg["num_envs"]),
                total_steps=int(run_block["train"]["total_steps"]),
                orthogonal_init=True,
                source_commit=CLEANRL_COMMIT_SHA,
            )
            specs_bridged[f"{bench}:{kind}"] = spec.to_dict()

            rel_ckpt = ckpt_rel_by_key[(bench, kind)]
            info = ckpt_map[rel_ckpt]
            ckpt_checks[rel_ckpt] = (
                info["sha256"] == run_block["train"]["checkpoint_sha256"]
                and info["sha256"] == run_block["frozen_eval"]["verified_sha256"]
                and info["metadata"].get("minigrid_commit") == MINIGRID_COMMIT_SHA
            )

            kind_evals: dict[str, Any] = {}
            for env_id, modes in run_block["frozen_eval"]["evaluations"].items():
                kind_evals[env_id] = {}
                for mode_name in ("deterministic", "sampled"):
                    d = modes[mode_name]
                    wins = int(d["wins"])
                    episodes = int(d["episodes"])
                    outcomes = [1.0] * wins + [0.0] * (episodes - wins)
                    lo, hi = bootstrap_ci(outcomes, n_resamples=1000, seed=mg_seed)
                    kind_evals[env_id][mode_name] = {
                        "wins": wins,
                        "episodes": episodes,
                        "success_rate": float(d["success_rate"]),
                        "success_ci95": [round(lo, 4), round(hi, 4)],
                        "mean_return": float(d["mean_return"]),
                        "mean_steps": float(d["mean_steps"]),
                        "all_finite": bool(d["all_finite"]),
                    }
            bootstrap_evals[bench][kind] = kind_evals

    return {
        "provenance_commit_matches": prov_match,
        "specs_bridged": specs_bridged,
        "checkpoints_sha256_and_commit_match": all(ckpt_checks.values()),
        "checkpoint_checks": ckpt_checks,
        "bootstrap_success_evaluations": bootstrap_evals,
    }


def cross_check_cleanrl_diagnostics_on_results(repo_root: str | Path) -> dict[str, Any]:
    """Cross-check CleanRL specs, RMS/EV diagnostics, bootstrap CIs, and safe checkpoints."""
    root = Path(repo_root).resolve()
    ext_dir = root / "training" / "experiments" / "external_research"
    if not ext_dir.is_dir():
        raise FileNotFoundError(f"external research directory not found: {ext_dir}")

    cr_audit = json.loads((ext_dir / "cleanrl" / "cleanrl_audit.json").read_text(encoding="utf-8"))
    ckpt_map = _inspect_external_checkpoints(ext_dir)
    mw_check = _cross_check_miniworld(ext_dir / "miniworld", ckpt_map)
    mg_check = _cross_check_minigrid(ext_dir / "minigrid", ckpt_map)

    all_finite = (
        math.isfinite(mw_check["approx_kl_rms"]["mean"])
        and math.isfinite(mw_check["explained_variance_recent_succ_vs_return"])
        and mw_check["approx_kl_rms"]["within_target_kl"]
    )
    return {
        "cleanrl_commit_matches": cr_audit.get("commit_sha") == CLEANRL_COMMIT_SHA,
        "cleanrl_rejected_documented_count": len(REJECTED_CLEANRL_COMPONENTS),
        "external_checkpoints_verified": len(ckpt_map),
        "miniworld_diagnostics": mw_check,
        "minigrid_diagnostics": mg_check,
        "all_checks_passed": bool(
            cr_audit.get("commit_sha") == CLEANRL_COMMIT_SHA
            and mw_check["bootstrap_ci_exact_parity"]
            and mw_check["checkpoints_sha256_match"]
            and mg_check["provenance_commit_matches"]
            and mg_check["checkpoints_sha256_and_commit_match"]
            and all_finite
        ),
    }


def summarize_external_benchmarks(repo_root: str | Path) -> dict[str, Any]:
    """Consolidate pinned provenance, CleanRL/MiniWorld/MiniGrid results, and checkpoint checks."""
    root = Path(repo_root).resolve()
    ext_dir = root / "training" / "experiments" / "external_research"
    cr_audit = json.loads((ext_dir / "cleanrl" / "cleanrl_audit.json").read_text(encoding="utf-8"))
    mw_res = json.loads((ext_dir / "miniworld" / "miniworld_results.json").read_text(encoding="utf-8"))
    mg_res = json.loads((ext_dir / "minigrid" / "minigrid_results.json").read_text(encoding="utf-8"))
    ckpt_map = _inspect_external_checkpoints(ext_dir)
    cross_check = cross_check_cleanrl_diagnostics_on_results(root)

    return {
        "provenance": provenance_as_dicts(),
        "cleanrl": {
            "commit_sha": cr_audit["commit_sha"],
            "commit_short": cr_audit["commit_short"],
            "declared_license": cr_audit["pyproject_audit"]["declared_license"],
            "scanner_note": cr_audit["license_audit"]["automated_scanner_classification"],
            "implemented_symbols": cr_audit["implemented_symbols"],
            "rejected_components": cr_audit["rejected_components"],
        },
        "miniworld": {
            "status": mw_res["status"],
            "device": mw_res["device"],
            "total_env_steps": mw_res["total_env_steps"],
            "updates_completed": mw_res["updates_completed"],
            "train_elapsed_s": mw_res["train_elapsed_s"],
            "total_wall_s": mw_res["total_wall_s"],
            "steps_per_sec_train": mw_res["steps_per_sec_train"],
            "model": mw_res["model"],
            "evaluations": mw_res["evaluations"],
            "restored_logit_max_diff": mw_res["checkpoints"]["restored_logit_max_diff"],
            "tensor_benchmarks": mw_res["compatibility"]["tensor_benchmarks"],
            "cpu_cuda_max_abs_diff": mw_res["compatibility"]["cpu_cuda_max_abs_diff"],
        },
        "minigrid": {
            "device": mg_res["device"],
            "total_seconds": mg_res["total_seconds"],
            "wrapper_comparison": mg_res["wrapper_comparison"],
            "parameter_parity": mg_res["parameter_parity"],
            "memory_benchmark": {
                kind: mg_res["memory_benchmark"][kind]["frozen_eval"]["evaluations"]
                for kind in ("gru", "memoryless")
            },
            "doorkey_benchmark": {
                kind: mg_res["doorkey_benchmark"][kind]["frozen_eval"]["evaluations"]
                for kind in ("gru", "memoryless")
            },
            "doom_agent_reset_probe": mg_res["doom_agent_reset_probe"],
        },
        "checkpoints": {
            "count": len(ckpt_map),
            "all_sidecars_present": all(v["sidecar_present"] for v in ckpt_map.values()),
            "items": {
                k: {
                    "file_bytes": v["file_bytes"],
                    "parameter_count": v["parameter_count"],
                    "sha256": v["sha256"],
                    "has_optimizer": v["has_optimizer"],
                }
                for k, v in ckpt_map.items()
            },
        },
        "diagnostics_cross_check": cross_check,
    }


__all__ = [
    "CLEANRL_COMMIT_SHA",
    "KEYSTONE_COMMIT_SHA",
    "MINIGRID_COMMIT_SHA",
    "MINIWORLD_COMMIT_SHA",
    "MNEMOS_COMMIT_SHA",
    "ExternalSourceRecord",
    "SOURCE_PROVENANCE",
    "cross_check_cleanrl_diagnostics_on_results",
    "get_source_provenance",
    "list_source_records",
    "provenance_as_dicts",
    "summarize_external_benchmarks",
    "verify_local_checkouts",
]
