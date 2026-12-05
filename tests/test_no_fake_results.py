"""Fails if outputs/ holds a file without provenance, or a real_experiment claim without checksums,
or if a draft result value is typed into the source code or configs."""

import json
from pathlib import Path

from splitsecret.utils.provenance import RESULT_TYPES, file_sha256

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

# Values reported in the draft (abstract, Sections 5.3-5.5). They must come only from
# result files written by the evaluator, never from source code or configs.
DRAFT_RESULT_STRINGS = ("1.09", "8.54", "99.17", "5.98", "13.87", "0.14", "0.38", "1.76", "4.89", "1.093", "8.542")


def test_every_output_has_a_run_record() -> None:
    if not OUTPUTS.exists():
        return
    for entry in OUTPUTS.iterdir():
        if entry.name in (".gitkeep", "logs"):
            continue
        assert entry.is_dir(), f"stray file in outputs/: {entry.name}"
        record_path = entry / "run_record.json"
        if not record_path.exists() and (entry / "variants").exists():
            for variant in (entry / "variants").iterdir():
                _check_record(variant)
            continue
        _check_record(entry)


def _check_record(run_dir: Path) -> None:
    record_path = run_dir / "run_record.json"
    assert record_path.exists(), f"{run_dir} lacks run_record.json"
    record = json.loads(record_path.read_text())
    assert record.get("result_type") in RESULT_TYPES
    if record["result_type"] == "real_experiment":
        for key in ("config", "seeds", "source_content_hash", "output_sha256", "start_time", "end_time"):
            assert record.get(key), f"{run_dir}: real_experiment without {key}"
        for rel, digest in record["output_sha256"].items():
            path = run_dir / rel
            assert path.exists() and file_sha256(path) == digest, f"{run_dir}: {rel} does not match its checksum"
    else:
        assert "not a paper result" in record.get("label", "")


def test_no_draft_numbers_in_code_or_configs() -> None:
    for folder in ("src", "configs", "scripts"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix not in (".py", ".yaml", ".sh") or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for s in DRAFT_RESULT_STRINGS:
                assert s not in text, f"{path} contains draft result value {s}"
