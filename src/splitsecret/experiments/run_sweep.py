"""One-parameter sweeps for ablation and sensitivity configs.

A config with ``sweep: {parameter: <dotted.key>, values: [...]}`` runs one full campaign
per value under ``<run_dir>/variants/<value>/`` and writes ``sweep_summary.csv`` with a
leading column for the swept value. A config without ``sweep`` runs once (for example
the threshold ablation, where thresholds are already a list).
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from splitsecret.experiments.runner import ExperimentRunner, default_run_id
from splitsecret.utils.config import load_config, parse_override, set_dotted
from splitsecret.utils.io import read_csv, write_csv
from splitsecret.utils.logging import setup_logging
from splitsecret.utils.validation import validate_config


def run_sweep(config: dict[str, Any], run_id: str | None = None, output_root: Path | None = None) -> Path:
    sweep = config.get("sweep")
    if not sweep:
        runner = ExperimentRunner(config, run_id=run_id, output_root=output_root)
        runner.run_all()
        return runner.run_dir
    parameter, values = sweep["parameter"], list(sweep["values"])
    run_id = run_id or default_run_id(config)
    root = Path(output_root or config["run"].get("output_root", "outputs")) / run_id
    rows: list[list[str]] = []
    header: list[str] = []
    for value in values:
        variant = copy.deepcopy(config)
        variant.pop("sweep")
        set_dotted(variant, parameter, value)
        validate_config(variant)
        runner = ExperimentRunner(variant, run_id=str(value).replace("/", "_"), output_root=root / "variants")
        runner.run_all()
        summary = read_csv(runner.run_dir / "paper_csv" / "summary.csv")
        header = [parameter, *summary[0].keys()] if summary else [parameter]
        rows += [[str(value), *r.values()] for r in summary]
    write_csv(root / "sweep_summary.csv", header, rows)
    return root


def main(default_config: str, argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args(argv)
    setup_logging()
    config = load_config(args.config, dict(parse_override(s) for s in args.set))
    return run_sweep(config, run_id=args.run_id)
