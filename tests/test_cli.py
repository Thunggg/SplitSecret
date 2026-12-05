import json
import subprocess
import sys
from pathlib import Path

import pytest

from splitsecret.cli import main
from splitsecret.experiments.paper_export import ExportRefused, check_exportable


def _demo(tmp_path: Path, repo_root: Path) -> Path:
    rc = main(
        [
            "--log-level",
            "WARNING",
            "demo",
            "--config",
            str(repo_root / "configs" / "synthetic_demo.yaml"),
            "--run-id",
            "cli_demo",
            "--set",
            f"run.output_root={tmp_path}",
        ]
    )
    assert rc == 0
    return tmp_path / "cli_demo"


def test_help_runs() -> None:
    out = subprocess.run([sys.executable, "-m", "splitsecret.cli", "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "demo" in out.stdout


def test_demo_writes_labelled_outputs(tmp_path: Path, repo_root: Path) -> None:
    run_dir = _demo(tmp_path, repo_root)
    record = json.loads((run_dir / "run_record.json").read_text())
    assert record["result_type"] == "synthetic_smoke_test"
    assert "not a paper result" in record["label"]
    assert "not a paper result" in (run_dir / "README.txt").read_text()
    for name in ("populations", "summary", "main", "sweep", "stress", "counts"):
        assert (run_dir / "paper_csv" / f"{name}.csv").exists()
    plots = sorted((run_dir / "plots").glob("*.png"))
    assert plots and all(p.name.startswith("synthetic_smoke_test_") for p in plots)
    for rq in ("rq1", "rq2", "rq3"):
        assert "not a paper result" in (run_dir / f"{rq}_report.md").read_text()
    assert (run_dir / "raw" / "trace.jsonl").stat().st_size > 0


def test_export_refuses_synthetic(tmp_path: Path, repo_root: Path) -> None:
    run_dir = _demo(tmp_path, repo_root)
    with pytest.raises(ExportRefused):
        check_exportable(run_dir)
    assert main(["export", "--input", str(run_dir), "--paper-dir", str(tmp_path / "paper")]) == 3
    assert not (tmp_path / "paper").exists()


def test_stages_and_tampering(tmp_path: Path, repo_root: Path) -> None:
    common = [
        "--config",
        str(repo_root / "configs" / "rq3_smoke.yaml"),
        "--run-id",
        "staged",
        "--set",
        f"run.output_root={tmp_path}",
        "--set",
        "run.result_type=real_experiment",
    ]
    for stage in ("prepare", "run", "evaluate"):
        assert main(["--log-level", "WARNING", "run", "--stage", stage, *common]) == 0
    run_dir = tmp_path / "staged"
    assert (run_dir / "rq3_report.md").exists()
    # rq3 uses one threshold, so all six paper files exist and the checksums verify
    assert set(check_exportable(run_dir)) >= {"main.csv", "stress.csv"}
    paper = tmp_path / "paper"
    assert main(["export", "--input", str(run_dir), "--paper-dir", str(paper)]) == 0
    assert (paper / "results" / "main.csv").exists()
    (run_dir / "paper_csv" / "main.csv").write_text("tampered\n")
    with pytest.raises(ExportRefused):
        check_exportable(run_dir)


def test_sweep_config_runs(tmp_path: Path, repo_root: Path) -> None:
    rc = main(
        [
            "--log-level",
            "WARNING",
            "run",
            "--config",
            str(repo_root / "configs" / "ablations" / "coarse_granularity_smoke.yaml"),
            "--run-id",
            "sweep",
            "--set",
            f"run.output_root={tmp_path}",
        ]
    )
    assert rc == 0
    text = (tmp_path / "sweep" / "sweep_summary.csv").read_text().splitlines()
    assert text[0].startswith("support.bin_width,policy")
    assert len(text) == 1 + 3 * 5


def test_threat_model_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["threat-model"]) == 0
    assert '"tau": 5.0' in capsys.readouterr().out
