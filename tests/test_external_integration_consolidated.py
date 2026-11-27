"""Consolidated CPU-only integration tests for external research provenance, licensing, and reporting."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

import training.external as ext_pkg
from training.checkpoint import inspect_checkpoint_safe
from training.external import (
    CLEANRL_COMMIT_SHA,
    KEYSTONE_COMMIT_SHA,
    MINIGRID_COMMIT_SHA,
    MINIWORLD_COMMIT_SHA,
    MNEMOS_COMMIT_SHA,
    SOURCE_PROVENANCE,
    ExternalSourceRecord,
    available_optional_labs,
    cleanrl_utils,
    cross_check_cleanrl_diagnostics_on_results,
    get_source_provenance,
    list_source_records,
    provenance,
    provenance_as_dicts,
    summarize_external_benchmarks,
    verify_local_checkouts,
)
from training.license_audit import audit_environment, audit_external_attributions

ROOT = Path(__file__).resolve().parents[1]


def test_training_external_importable_without_optional_envs():
    # Importing training.external must succeed cleanly in MNEMOS/.venv without miniworld/minigrid
    assert ext_pkg.cleanrl_utils is cleanrl_utils
    assert ext_pkg.provenance is provenance

    avail = available_optional_labs()
    assert avail["cleanrl_utils"] is True
    assert avail["provenance"] is True

    has_miniworld = importlib.util.find_spec("miniworld") is not None
    has_minigrid = importlib.util.find_spec("minigrid") is not None

    if not has_miniworld:
        assert "miniworld" not in sys.modules
        assert avail["miniworld_lab"] is False
        with pytest.raises(ImportError, match="miniworld_lab"):
            _ = ext_pkg.miniworld_lab
    if not has_minigrid:
        assert "minigrid" not in sys.modules
        assert avail["minigrid_memory_lab"] is False
        with pytest.raises(ImportError, match="minigrid_memory_lab"):
            _ = ext_pkg.minigrid_memory_lab

    with pytest.raises(AttributeError):
        _ = ext_pkg.nonexistent_external_symbol  # type: ignore[attr-defined]


def test_pinned_40char_commits_and_license_discrepancies():
    expected_pins = {
        "cleanrl": ("fe8d8a03c41a7ef5b523e2e354bd01c363e786bb", CLEANRL_COMMIT_SHA),
        "miniworld": ("c660156dd73994e55ad81a4e2925582399446aba", MINIWORLD_COMMIT_SHA),
        "minigrid": ("9b3916d7f6e32a6e6255a25894783ed5e18c43c7", MINIGRID_COMMIT_SHA),
        "keystone_doom": ("f6465bad5dc9d6991a926b82dcb1b3724866415f", KEYSTONE_COMMIT_SHA),
        "mnemos": ("87f2b7fa33ffadd52b080da2d426b7e2f851654e", MNEMOS_COMMIT_SHA),
    }
    assert set(SOURCE_PROVENANCE.keys()) == set(expected_pins.keys())
    assert len(list_source_records()) == 5

    for key, (expected_sha, const_sha) in expected_pins.items():
        rec = get_source_provenance(key)
        assert isinstance(rec, ExternalSourceRecord)
        assert rec.commit_sha == expected_sha == const_sha
        assert len(rec.commit_sha) == 40
        assert rec.commit_short == expected_sha[:7]
        assert len(rec.integrated_components) >= 1
        assert len(rec.rejected_components) >= 1

    # Explicit license discrepancy assertions
    cleanrl_rec = SOURCE_PROVENANCE["cleanrl"]
    assert "NOASSERTION" in cleanrl_rec.verified_license
    assert "MIT" in cleanrl_rec.declared_license

    miniworld_rec = SOURCE_PROVENANCE["miniworld"]
    assert miniworld_rec.verified_license == "Apache-2.0"
    assert miniworld_rec.license_file == "license"

    minigrid_rec = SOURCE_PROVENANCE["minigrid"]
    assert "Apache-2.0" in minigrid_rec.verified_license
    assert "MIT License" in minigrid_rec.declared_license
    assert "@@ -154,49 +194,23 @@" in minigrid_rec.license_discrepancy_note

    as_dicts = provenance_as_dicts()
    assert set(as_dicts.keys()) == set(expected_pins.keys())

    with pytest.raises(KeyError):
        get_source_provenance("unknown_repo")

    with pytest.raises(ValueError, match="40-char"):
        ExternalSourceRecord(
            key="bad",
            name="Bad",
            upstream_url="https://example.invalid",
            local_path="bad",
            commit_sha="1234",
            commit_short="1234",
            commit_subject="bad",
            declared_license="MIT",
            verified_license="MIT",
            license_file="LICENSE",
            license_discrepancy_note="none",
            attribution_notice="none",
            integration_status="rejected",
            target_env="none",
            integrated_components=("a",),
            rejected_components=("b",),
        )

    # Verify local workspace checkouts match pinned SHAs when present on disk
    local_check = verify_local_checkouts(ROOT.parent)
    assert local_check["all_present_matched"] is True
    assert local_check["repos"]["mnemos"]["matched"] is True


def test_license_audit_external_attributions_and_existing_compat():
    # Existing audit_environment() remains 100% compatible
    env_audit = audit_environment(ROOT)
    assert env_audit["offline"] is True
    assert env_audit["submission_requirements"]["errors"] == []
    assert env_audit["missing_from_docker_lock"] == []
    assert env_audit["copyleft_flagged"] == []

    # New audit_external_attributions() works both without and with repo_root
    ext_no_root = audit_external_attributions()
    assert ext_no_root["offline"] is True
    assert ext_no_root["source_count"] == 5
    assert ext_no_root["copyleft_flagged"] == []

    ext_audit = audit_external_attributions(ROOT)
    assert ext_audit["offline"] is True
    assert ext_audit["source_count"] == 5
    assert ext_audit["copyleft_flagged"] == []
    assert ext_audit["artifact_pin_checks"]["cleanrl_audit_pin_matches"] is True
    assert ext_audit["artifact_pin_checks"]["minigrid_results_pin_matches"] is True
    assert ext_audit["artifact_pin_checks"]["third_party_licenses_present"] is True
    assert ext_audit["artifact_pin_checks"]["third_party_licenses_pins_recorded"] is True


def test_end_to_end_provenance_reporting_and_checkpoint_cross_check():
    diag = cross_check_cleanrl_diagnostics_on_results(ROOT)
    assert diag["cleanrl_commit_matches"] is True
    assert diag["external_checkpoints_verified"] == 6
    assert diag["all_checks_passed"] is True

    mw_diag = diag["miniworld_diagnostics"]
    assert mw_diag["train_updates_observed"] == 64
    assert mw_diag["approx_kl_rms"]["within_target_kl"] is True
    assert mw_diag["approx_kl_rms"]["kl_early_stops_total"] == 0.0
    assert mw_diag["explained_variance_recent_succ_vs_return"] > 0.99
    assert mw_diag["episode_records_count"] == 192
    assert mw_diag["bootstrap_ci_groups_count"] == 24
    assert mw_diag["bootstrap_ci_exact_parity"] is True
    assert mw_diag["checkpoints_sha256_match"] is True

    mg_diag = diag["minigrid_diagnostics"]
    assert mg_diag["provenance_commit_matches"] is True
    assert mg_diag["checkpoints_sha256_and_commit_match"] is True
    dk_gru = mg_diag["bootstrap_success_evaluations"]["doorkey_benchmark"]["gru"]
    assert dk_gru["MiniGrid-DoorKey-8x8-v0"]["sampled"]["success_rate"] == pytest.approx(0.74)
    lo, hi = dk_gru["MiniGrid-DoorKey-8x8-v0"]["sampled"]["success_ci95"]
    assert 0.0 <= lo <= 0.74 <= hi <= 1.0

    summary = summarize_external_benchmarks(ROOT)
    assert summary["checkpoints"]["count"] == 6
    assert summary["checkpoints"]["all_sidecars_present"] is True
    assert summary["miniworld"]["restored_logit_max_diff"] == 0.0
    assert summary["minigrid"]["wrapper_comparison"]["compression_ratio"] == pytest.approx(2.88)
    assert summary["minigrid"]["parameter_parity"]["gru_params"] == 126184
    assert summary["minigrid"]["parameter_parity"]["memoryless_params"] == 126217
    assert summary["minigrid"]["doom_agent_reset_probe"]["submission_unmodified"] is True

    # Independently verify all 6 external checkpoints with weights_only=True
    ext_dir = ROOT / "training" / "experiments" / "external_research"
    pts = sorted(ext_dir.rglob("*.pt"))
    assert len(pts) == 6
    for p in pts:
        info = inspect_checkpoint_safe(p, verify_sidecar=True)
        assert info["sidecar_present"] is True
        assert info["parameter_count"] > 0


def test_zero_mutation_to_submission_ppo_and_docs_consistency():
    forbidden_modules = ("training", "cleanrl", "miniworld", "minigrid", "keystone")
    for py in sorted((ROOT / "submission").rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(tok in alias.name.lower() for tok in forbidden_modules)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(tok in node.module.lower() for tok in forbidden_modules)

    ppo_src = (ROOT / "training" / "ppo.py").read_text(encoding="utf-8")
    for tok in ("training.external", "cleanrl", "miniworld", "minigrid"):
        assert tok not in ppo_src.lower()

    lic_doc = (ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert "23` Distributions" in lic_doc
    assert "Upstream External References Audited in `KEYSTONE-DOOM`" in lic_doc
    assert CLEANRL_COMMIT_SHA in lic_doc
    assert MINIWORLD_COMMIT_SHA in lic_doc
    assert MINIGRID_COMMIT_SHA in lic_doc

    rep_doc = (ROOT / "EXTERNAL_RESEARCH_REPORT.md").read_text(encoding="utf-8")
    for sha in (
        MNEMOS_COMMIT_SHA,
        KEYSTONE_COMMIT_SHA,
        CLEANRL_COMMIT_SHA,
        MINIWORLD_COMMIT_SHA,
        MINIGRID_COMMIT_SHA,
    ):
        assert sha in rep_doc
