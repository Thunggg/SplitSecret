"""Copy a finished ``real_experiment`` run's CSVs into the paper's ``results/`` folder.

Refuses synthetic smoke tests, runs without a run record, and runs whose CSV checksums
no longer match the run record. Existing paper files are backed up first.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from splitsecret.experiments.export_paper_data import PAPER_FILES
from splitsecret.experiments.runner import load_run_record
from splitsecret.utils.provenance import file_sha256


class ExportRefused(RuntimeError):
    pass


def check_exportable(run_dir: Path) -> dict[str, Path]:
    record = load_run_record(run_dir)
    if record.get("result_type") != "real_experiment":
        raise ExportRefused(
            f"{run_dir} has result_type={record.get('result_type')!r}; only real_experiment outputs are exported"
        )
    files: dict[str, Path] = {}
    checksums = record.get("output_sha256", {})
    for name in PAPER_FILES:
        path = run_dir / "paper_csv" / name
        if not path.exists():
            raise ExportRefused(f"{path} missing; run the evaluate stage on a config with all five policies")
        expected = checksums.get(f"paper_csv/{name}")
        if expected is None or expected != file_sha256(path):
            raise ExportRefused(f"{path} does not match the checksum in run_record.json")
        files[name] = path
    return files


def export_to_paper(run_dir: Path, paper_dir: Path, dry_run: bool = False) -> list[Path]:
    files = check_exportable(run_dir)
    target = paper_dir / "results"
    planned = [target / name for name in files]
    if dry_run:
        return planned
    target.mkdir(parents=True, exist_ok=True)
    existing = [p for p in planned if p.exists()]
    if existing:
        backup = target / f"_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        backup.mkdir()
        for p in existing:
            shutil.copy2(p, backup / p.name)
    for name, src in files.items():
        shutil.copy2(src, target / name)
    return planned
