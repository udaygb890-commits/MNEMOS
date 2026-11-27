"""Offline release artifact, Git LFS, boundary, and checkpoint verifier.

Unifies repository checks aligned with validate.py plus MNEMOS's weights_only=True
SHA-256 integrity checks and KEYSTONE-lesson Git LFS coverage enforcement.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from typing import Any

from training.checkpoint import check_not_lfs_pointer, inspect_checkpoint_safe
from training.license_audit import parse_submission_requirements, scan_submission_imports

MAX_REPO_BYTES = 1024**3  # 1 GiB
LARGE_FILE_WARN_BYTES = 50 * 1024**2
WEIGHT_EXTS = (".pt", ".pth", ".pth.tar", ".pt.tar", ".safetensors", ".ckpt", ".onnx", ".bin", ".h5")
FORBIDDEN_SUBMISSION_TOKENS = (
    "privileged_state",
    "weights_only=False",
    "socket",
    "requests",
    "urllib",
    "http.client",
    "POSITION_X",
)


def _run_git(repo: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True, text=False, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", errors="replace")


def check_submission_boundaries(repo_root: Path) -> dict[str, Any]:
    """Verify submission/ has zero training imports and zero forbidden tokens."""
    sub = repo_root / "submission"
    if not sub.is_dir():
        return {"passed": False, "errors": ["submission/ directory missing"]}
    errors: list[str] = []
    for py in sorted(sub.rglob("*.py")):
        src = py.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "training" or a.name.startswith("training."):
                        errors.append(f"{py.name}: imports {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "training" or node.module.startswith("training."):
                    errors.append(f"{py.name}: imports {node.module}")
        for tok in FORBIDDEN_SUBMISSION_TOKENS:
            if tok in src:
                errors.append(f"{py.name}: contains forbidden token {tok!r}")

    req = parse_submission_requirements(repo_root)
    errors.extend(req["errors"])
    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "external_imports": sorted(scan_submission_imports(repo_root)),
    }


def check_git_lfs_and_size(repo_root: Path) -> dict[str, Any]:
    """Verify tracked repo size <= 1 GiB, Git LFS coverage, and unpulled pointers."""
    files_raw = _run_git(repo_root, "ls-files", "-z")
    if files_raw is None:
        return {"passed": False, "errors": ["not a git repository"]}
    rel_files = [f for f in files_raw.split("\0") if f]
    attr_out = _run_git(repo_root, "check-attr", "filter", "--", *rel_files[:5000]) or ""
    lfs_set = {
        ln.split(": filter: ")[0]
        for ln in attr_out.splitlines()
        if ln.endswith(": filter: lfs")
    }

    total_bytes = 0
    untracked_weight_blobs: list[str] = []
    lfs_pointers: list[str] = []
    large_non_lfs: list[str] = []

    for rel in rel_files:
        p = repo_root / rel
        if not p.is_file():
            continue
        sz = p.stat().st_size
        total_bytes += sz
        lower = rel.lower()
        if lower.endswith(WEIGHT_EXTS) and rel not in lfs_set:
            untracked_weight_blobs.append(rel)
        if sz >= LARGE_FILE_WARN_BYTES and rel not in lfs_set:
            large_non_lfs.append(f"{rel} ({sz} B)")
        try:
            check_not_lfs_pointer(p)
        except RuntimeError:
            lfs_pointers.append(rel)

    ignored_sub = [
        f for f in (_run_git(repo_root, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", "submission") or "").split("\0")
        if f and "__pycache__" not in f and not f.endswith(".pyc")
    ]
    errors: list[str] = []
    if total_bytes > MAX_REPO_BYTES:
        errors.append(f"tracked size {total_bytes} > {MAX_REPO_BYTES}")
    if untracked_weight_blobs:
        errors.append(f"weight artifacts not covered by Git LFS: {untracked_weight_blobs}")
    if large_non_lfs:
        errors.append(f"large non-LFS tracked files: {large_non_lfs}")
    if lfs_pointers:
        errors.append(f"unpulled Git LFS pointers present: {lfs_pointers}")
    if ignored_sub:
        errors.append(f"submission/ files ignored by .gitignore: {ignored_sub}")

    return {
        "passed": len(errors) == 0,
        "tracked_files": len(rel_files),
        "tracked_bytes": total_bytes,
        "lfs_tracked_count": len(lfs_set),
        "untracked_weight_blobs": untracked_weight_blobs,
        "lfs_pointers": lfs_pointers,
        "ignored_submission_files": ignored_sub,
        "errors": errors,
    }


def check_checkpoints_under(root_dir: str | Path, *, limit: int | None = None) -> dict[str, Any]:
    """Verify checkpoints safely via weights_only=True and .sha256 sidecars."""
    root = Path(root_dir)
    if not root.is_dir():
        return {"passed": True, "checked": 0, "failed": []}
    pts = sorted(root.rglob("*.pt"))
    if limit is not None:
        pts = pts[:limit]
    failed: list[dict[str, str]] = []
    for p in pts:
        try:
            inspect_checkpoint_safe(p, verify_sidecar=True)
        except Exception as exc:
            failed.append({"path": str(p), "error": str(exc)})
    return {"passed": len(failed) == 0, "checked": len(pts), "failed": failed}


def run_release_checks(
    repo_root: str | Path,
    *,
    checkpoint_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute full offline release verification across boundaries, LFS, size, and checkpoints."""
    root = Path(repo_root).resolve()
    boundary = check_submission_boundaries(root)
    git_lfs = check_git_lfs_and_size(root)
    ckpts = check_checkpoints_under(Path(checkpoint_dir) if checkpoint_dir else (root / "submission" / "weights"))
    return {
        "passed": boundary["passed"] and git_lfs["passed"] and ckpts["passed"],
        "submission_boundaries": boundary,
        "git_lfs_and_size": git_lfs,
        "checkpoints": ckpts,
    }
