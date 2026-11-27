"""Deterministic offline documentation section generator.

Generates live Markdown summaries from live dataclasses, license metadata,
and release verification checks so architecture and compliance docs stay accurate.
"""

from __future__ import annotations

from pathlib import Path

from training.config import TrainingConfig
from training.config_io import config_to_dict
from training.license_audit import audit_environment
from training.release_verify import run_release_checks


def generate_config_schema_markdown(cfg: TrainingConfig | None = None) -> str:
    """Render a deterministic Markdown reference of TrainingConfig & AgentConfig fields."""
    c = cfg or TrainingConfig()
    data = config_to_dict(c)
    lines = ["| Section | Field | Default Value |", "| --- | --- | --- |"]
    for k, v in data.items():
        if isinstance(v, dict):
            for sk, sv in v.items():
                lines.append(f"| `agent` | `{sk}` | `{sv}` |")
        else:
            lines.append(f"| `training` | `{k}` | `{v}` |")
    return "\n".join(lines) + "\n"


def generate_runtime_license_markdown(repo_root: str | Path) -> str:
    """Render verified offline runtime package licenses into a Markdown table."""
    audit = audit_environment(repo_root)
    lines = [
        "| Distribution | Version | License | In `docker/requirements.lock` | Risk Classification |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in audit["installed"]:
        lines.append(
            f"| `{row['name']}` | `{row['version']}` | {row['license']} | "
            f"{'yes' if row['in_docker_lock'] else 'no (dev/extra)'} | `{row['risk']}` |"
        )
    return "\n".join(lines) + "\n"


def generate_verification_summary_markdown(repo_root: str | Path) -> str:
    """Render offline release verification status into Markdown bullet points."""
    res = run_release_checks(repo_root)
    b = res["submission_boundaries"]
    g = res["git_lfs_and_size"]
    c = res["checkpoints"]
    return "\n".join([
        f"- **Overall offline release verification:** `{'PASSED' if res['passed'] else 'FAILED'}`",
        f"- **Submission isolation & requirements:** `{'PASSED' if b['passed'] else 'FAILED'}` (external imports: `{b['external_imports']}`)",
        f"- **Tracked repository size:** `{g.get('tracked_bytes', 0):,} bytes` across `{g.get('tracked_files', 0)}` tracked files (`<= 1 GiB` limit)",
        f"- **Git LFS coverage & unpulled pointers:** `untracked_weight_blobs={len(g.get('untracked_weight_blobs', []))}`, `lfs_pointers={len(g.get('lfs_pointers', []))}`",
        f"- **Submission checkpoints verified safely (`weights_only=True`):** `{c['checked']}` checked, `{len(c['failed'])}` failed",
    ]) + "\n"
