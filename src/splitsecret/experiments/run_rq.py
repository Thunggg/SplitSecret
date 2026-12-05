"""Shared entry point for the three research questions.

All three RQs are answered from one campaign (same fixtures, all controls), as in the
draft. Each RQ config may restrict policies and thresholds; the report focuses on the
RQ's comparison.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from splitsecret.experiments.report import write_rq_report
from splitsecret.experiments.runner import ExperimentRunner
from splitsecret.utils.config import load_config, parse_override
from splitsecret.utils.logging import setup_logging


def main(rq: str, argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=f"Run {rq.upper()}")
    parser.add_argument("--config", default=f"configs/{rq}.yaml")
    parser.add_argument("--stage", default="all", choices=["prepare", "run", "evaluate", "all"])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--set", action="append", default=[], help="override, e.g. evaluation.seeds=[1,2]")
    args = parser.parse_args(argv)
    setup_logging()
    config = load_config(args.config, dict(parse_override(s) for s in args.set))
    runner = ExperimentRunner(config, run_id=args.run_id)
    runner.stage(args.stage)
    if args.stage in ("evaluate", "all"):
        write_rq_report(runner.run_dir, rq, runner.result_type)
    return runner.run_dir
