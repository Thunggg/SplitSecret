"""Run records (Section 10 of the implementation brief).

Every run directory gets ``run_record.json``. ``result_type`` is exactly one of
``synthetic_smoke_test`` or ``real_experiment``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

RESULT_TYPES = ("synthetic_smoke_test", "real_experiment")
SYNTHETIC_LABEL = "synthetic smoke-test output, not a paper result"

_PACKAGES = ("splitsecret", "numpy", "pandas", "PyYAML", "matplotlib", "pytest")


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def config_hash(config: dict[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def source_hash(package_root: Path | None = None) -> str:
    """Content hash of the package sources, used when git metadata is unavailable."""
    root = package_root or Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def hardware() -> dict[str, str]:
    return {
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "system": platform.system(),
        "release": platform.release(),
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_run_record(
    *,
    run_id: str,
    config: dict[str, Any],
    result_type: str,
    seeds: list[int],
    start_time: str,
    end_time: str,
    datasets: list[dict[str, Any]],
    outputs: dict[str, str],
) -> dict[str, Any]:
    if result_type not in RESULT_TYPES:
        raise ValueError(f"result_type must be one of {RESULT_TYPES}, got {result_type!r}")
    return {
        "run_id": run_id,
        "result_type": result_type,
        "label": SYNTHETIC_LABEL if result_type == "synthetic_smoke_test" else "real experiment output",
        "git_commit": git_commit(),
        "source_content_hash": source_hash(),
        "config": config,
        "config_sha256": config_hash(config),
        "seeds": seeds,
        "package_versions": package_versions(),
        "hardware": hardware(),
        "start_time": start_time,
        "end_time": end_time,
        "datasets": datasets,
        "models": [],
        "api_models": [],
        "output_sha256": outputs,
    }
