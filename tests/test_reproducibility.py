"""Bit-for-bit reproducibility, and parity with the draft's Node.js evaluator when available."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from splitsecret.experiments.runner import ExperimentRunner
from splitsecret.utils.config import load_config

PAPER_FILES = ("populations", "summary", "main", "sweep", "stress", "counts")


def _run(tmp: Path, config_path: Path, run_id: str, **overrides: object) -> Path:
    cfg = load_config(config_path, {"run.output_root": str(tmp), **overrides})
    runner = ExperimentRunner(cfg, run_id=run_id)
    runner.run_all()
    return runner.run_dir


def test_same_seed_same_outputs(tmp_path: Path, demo_config_path: Path) -> None:
    a = _run(tmp_path, demo_config_path, "a")
    b = _run(tmp_path, demo_config_path, "b")
    for name in PAPER_FILES:
        assert (a / "paper_csv" / f"{name}.csv").read_bytes() == (b / "paper_csv" / f"{name}.csv").read_bytes()
    for p in (a / "prepare").iterdir():
        assert p.read_bytes() == (b / "prepare" / p.name).read_bytes()
    assert (a / "raw" / "trace.jsonl").read_bytes() == (b / "raw" / "trace.jsonl").read_bytes()


def test_different_seed_different_population(tmp_path: Path, demo_config_path: Path) -> None:
    a = _run(tmp_path, demo_config_path, "a", **{"evaluation.seeds": [101]})
    b = _run(tmp_path, demo_config_path, "b", **{"evaluation.seeds": [102]})
    assert (a / "prepare" / "population_101.csv").read_bytes() != (b / "prepare" / "population_102.csv").read_bytes()


def _scaffold() -> Path | None:
    env = os.environ.get("SPLITSECRET_SCAFFOLD")
    candidates = [Path(env)] if env else []
    candidates.append(Path(__file__).resolve().parents[2] / "paper" / "code" / "evaluate.mjs")
    for c in candidates:
        if c.is_file():
            return c
    return None


@pytest.mark.skipif(
    shutil.which("node") is None or _scaffold() is None, reason="node or paper/code/evaluate.mjs not available"
)
def test_python_port_matches_draft_evaluator(tmp_path: Path, repo_root: Path) -> None:
    """Runs both evaluators on the paper protocol in a temp dir and compares the six CSVs.

    Nothing is written under outputs/ and no number is asserted: only byte equality.
    """
    scaffold = _scaffold()
    assert scaffold is not None
    (tmp_path / "node" / "code").mkdir(parents=True)
    shutil.copy(scaffold, tmp_path / "node" / "code" / "evaluate.mjs")
    subprocess.run(["node", "code/evaluate.mjs"], cwd=tmp_path / "node", check=True, capture_output=True)
    py = _run(tmp_path / "py", repo_root / "configs" / "default.yaml", "parity")
    for name in PAPER_FILES:
        node_bytes = (tmp_path / "node" / "results" / f"{name}.csv").read_bytes()
        assert (py / "paper_csv" / f"{name}.csv").read_bytes() == node_bytes, name
