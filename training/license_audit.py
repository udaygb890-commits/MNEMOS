"""Offline open-source license and dependency compliance auditor.

Inspects installed runtime distributions, ``docker/requirements.lock``,
``submission/requirements.txt``, and ``submission/*.py`` AST imports purely
using stdlib metadata (zero network calls).
"""

from __future__ import annotations

import ast
import importlib.metadata as md
import json
import re
import sys
from pathlib import Path
from typing import Any

from doom_env import limits as L


def normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def _extract_license(meta: md.PackageMetadata) -> str:
    lic_expr = (meta.get("License-Expression") or "").strip()
    if lic_expr:
        return lic_expr
    lic = (meta.get("License") or "").strip()
    if lic and lic.upper() != "UNKNOWN" and len(lic.splitlines()) == 1 and len(lic) <= 80:
        return lic
    classifiers = [
        c.split("::")[-1].strip()
        for c in (meta.get_all("Classifier") or [])
        if c.startswith("License ::")
    ]
    if classifiers:
        return "; ".join(dict.fromkeys(classifiers))
    if lic:
        first_line = lic.splitlines()[0].strip()
        if first_line and first_line.upper() != "UNKNOWN":
            return first_line[:80]
    return "UNKNOWN"


def _classify_license_risk(license_str: str) -> str:
    up = license_str.upper()
    if any(tok in up for tok in ("GPL", "AGPL")) and "LGPL" not in up:
        return "copyleft_review"
    if up in ("UNKNOWN", "", "NONE"):
        return "unverified"
    if any(tok in up for tok in ("MIT", "BSD", "APACHE", "PSF", "ISC", "MPL", "LGPL", "ZLIB", "HPND")):
        return "permissive_or_weak_copyleft"
    return "review"


def parse_lock_packages(lock_path: Path) -> set[str]:
    if not lock_path.is_file():
        return set()
    return {
        normalize_pkg_name(m.group(1))
        for m in re.finditer(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==", lock_path.read_text(encoding="utf-8", errors="replace"), re.M)
    }


def scan_submission_imports(repo_root: Path) -> set[str]:
    sub_dir = repo_root / "submission"
    if not sub_dir.is_dir():
        return set()
    modules: set[str] = set()
    for path in sub_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules.add(node.module.split(".")[0])
    local = {
        p.stem if p.suffix == ".py" else p.name
        for base in (sub_dir, repo_root)
        if base.is_dir()
        for p in base.iterdir()
        if p.suffix == ".py" or p.is_dir()
    }
    return {m for m in modules if m not in sys.stdlib_module_names and m not in local}


def parse_submission_requirements(repo_root: Path) -> dict[str, Any]:
    req_path = repo_root / "submission" / "requirements.txt"
    if not req_path.is_file():
        return {"exists": False, "entries": [], "errors": ["missing submission/requirements.txt"]}
    lines = [ln.split("#")[0].strip() for ln in req_path.read_text(encoding="utf-8", errors="replace").splitlines()]
    entries = [ln for ln in lines if ln]
    errors: list[str] = []
    if len(entries) > L.MAX_REQUIREMENTS:
        errors.append(f"too many requirements: {len(entries)} > {L.MAX_REQUIREMENTS}")
    for ln in entries:
        if not re.match(L.REQUIREMENT_PATTERN, ln):
            errors.append(f"invalid requirement format: {ln!r}")
        elif "==" not in ln:
            errors.append(f"unpinned requirement: {ln!r}")
    return {"exists": True, "entries": entries, "errors": errors}


def audit_environment(repo_root: str | Path) -> dict[str, Any]:
    """Audit installed distributions, submission imports, and requirement compliance offline."""
    root = Path(repo_root).resolve()
    lock_pkgs = parse_lock_packages(root / "docker" / "requirements.lock")
    lock_pkgs |= {"doom-env", "vizdoom", "pip", "setuptools"}
    req_info = parse_submission_requirements(root)
    for ln in req_info["entries"]:
        m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", ln)
        if m:
            lock_pkgs.add(normalize_pkg_name(m.group(1)))

    sub_imports = scan_submission_imports(root)
    pkg_dists = md.packages_distributions()
    missing_from_lock: list[str] = []
    for mod in sorted(sub_imports):
        dists = pkg_dists.get(mod) or []
        if not any(normalize_pkg_name(d) in lock_pkgs for d in dists):
            missing_from_lock.append(f"{mod} ({dists})")

    installed: dict[str, dict[str, Any]] = {}
    for dist in md.distributions():
        name = dist.metadata.get("Name") or dist.name
        norm = normalize_pkg_name(name)
        if norm in installed:
            continue
        lic = _extract_license(dist.metadata)
        installed[norm] = {
            "name": name,
            "version": dist.version,
            "license": lic,
            "risk": _classify_license_risk(lic),
            "in_docker_lock": norm in lock_pkgs,
        }

    rows = [installed[k] for k in sorted(installed)]
    gpl_risks = [r["name"] for r in rows if r["risk"] == "copyleft_review"]
    return {
        "offline": True,
        "installed_count": len(rows),
        "installed": rows,
        "submission_external_imports": sorted(sub_imports),
        "submission_requirements": req_info,
        "missing_from_docker_lock": missing_from_lock,
        "copyleft_flagged": gpl_risks,
    }


def audit_external_attributions(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Audit pinned external source provenance, license discrepancies, and attributions offline."""
    from training.external.provenance import SOURCE_PROVENANCE

    sources: list[dict[str, Any]] = []
    commit_pins: dict[str, str] = {}
    discrepancies: dict[str, str] = {}
    copyleft_flagged: list[str] = []

    for rec in SOURCE_PROVENANCE.values():
        risk = _classify_license_risk(rec.verified_license)
        if risk == "copyleft_review":
            copyleft_flagged.append(rec.key)
        commit_pins[rec.key] = rec.commit_sha
        discrepancies[rec.key] = rec.license_discrepancy_note
        sources.append(
            {
                "key": rec.key,
                "name": rec.name,
                "upstream_url": rec.upstream_url,
                "local_path": rec.local_path,
                "commit_sha": rec.commit_sha,
                "commit_short": rec.commit_short,
                "declared_license": rec.declared_license,
                "verified_license": rec.verified_license,
                "license_file": rec.license_file,
                "license_discrepancy_note": rec.license_discrepancy_note,
                "attribution_notice": rec.attribution_notice,
                "integration_status": rec.integration_status,
                "target_env": rec.target_env,
                "risk": risk,
                "integrated_count": len(rec.integrated_components),
                "rejected_count": len(rec.rejected_components),
            }
        )

    artifact_pin_checks: dict[str, Any] = {}
    if repo_root is not None:
        root = Path(repo_root).resolve()
        ext_dir = root / "training" / "experiments" / "external_research"
        cr_path = ext_dir / "cleanrl" / "cleanrl_audit.json"
        if cr_path.is_file():
            cr_data = json.loads(cr_path.read_text(encoding="utf-8"))
            artifact_pin_checks["cleanrl_audit_pin_matches"] = (
                cr_data.get("commit_sha") == commit_pins["cleanrl"]
            )
        mg_path = ext_dir / "minigrid" / "minigrid_results.json"
        if mg_path.is_file():
            mg_data = json.loads(mg_path.read_text(encoding="utf-8"))
            mg_prov = mg_data.get("minigrid_provenance") or {}
            artifact_pin_checks["minigrid_results_pin_matches"] = (
                mg_prov.get("commit_sha") == commit_pins["minigrid"]
            )
        lic_doc = root / "THIRD_PARTY_LICENSES.md"
        if lic_doc.is_file():
            lic_text = lic_doc.read_text(encoding="utf-8", errors="replace")
            artifact_pin_checks["third_party_licenses_present"] = True
            artifact_pin_checks["third_party_licenses_pins_recorded"] = all(
                commit_pins[k] in lic_text for k in ("cleanrl", "miniworld", "minigrid")
            )
        else:
            artifact_pin_checks["third_party_licenses_present"] = False
            artifact_pin_checks["third_party_licenses_pins_recorded"] = False

    return {
        "offline": True,
        "source_count": len(sources),
        "sources": sources,
        "commit_pins": commit_pins,
        "discrepancies_documented": discrepancies,
        "copyleft_flagged": copyleft_flagged,
        "artifact_pin_checks": artifact_pin_checks,
    }
