"""Command-line interface: ``python -m splitsecret.cli --help``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from splitsecret.experiments.paper_export import ExportRefused, export_to_paper
from splitsecret.experiments.plot_previews import make_plots
from splitsecret.experiments.report import write_rq_report
from splitsecret.experiments.run_sweep import run_sweep
from splitsecret.experiments.runner import STAGES, ExperimentRunner, load_run_record
from splitsecret.threat_model import ThreatModel
from splitsecret.utils.config import load_config, parse_override
from splitsecret.utils.logging import setup_logging


def _config(args: argparse.Namespace) -> dict[str, Any]:
    return load_config(args.config, dict(parse_override(s) for s in args.set))


def cmd_demo(args: argparse.Namespace) -> int:
    config = _config(args)
    if config["run"]["result_type"] != "synthetic_smoke_test":
        print("demo requires a synthetic_smoke_test config", file=sys.stderr)
        return 2
    runner = ExperimentRunner(config, run_id=args.run_id)
    runner.run_all()
    for rq in ("rq1", "rq2", "rq3"):
        write_rq_report(runner.run_dir, rq, runner.result_type)
    make_plots(runner.run_dir, runner.run_dir / "plots", synthetic=True)
    print(runner.run_dir)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    config = _config(args)
    if config.get("sweep"):
        print(run_sweep(config, run_id=args.run_id))
        return 0
    runner = ExperimentRunner(config, run_id=args.run_id)
    runner.stage(args.stage)
    rq = config["run"].get("rq")
    if rq and args.stage in ("evaluate", "all"):
        write_rq_report(runner.run_dir, rq, runner.result_type)
    print(runner.run_dir)
    return 0


def cmd_plots(args: argparse.Namespace) -> int:
    run_dir = Path(args.input)
    record = load_run_record(run_dir)
    out = Path(args.output) if args.output else run_dir / "plots"
    for p in make_plots(run_dir, out, synthetic=record["result_type"] == "synthetic_smoke_test"):
        print(p)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    try:
        for p in export_to_paper(Path(args.input), Path(args.paper_dir), dry_run=args.dry_run):
            print(("would write " if args.dry_run else "wrote ") + str(p))
    except (ExportRefused, FileNotFoundError) as exc:
        print(f"export refused: {exc}", file=sys.stderr)
        return 3
    return 0


def cmd_threat_model(args: argparse.Namespace) -> int:
    tm = ThreatModel.from_dict(_config(args).get("threat_model")) if args.config else ThreatModel()
    print(json.dumps(tm.to_dict(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="splitsecret", description="SplitSecret release-ledger experiments")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(p: argparse.ArgumentParser, default: str | None) -> None:
        p.add_argument("--config", default=default)
        p.add_argument("--set", action="append", default=[], help="dotted override key=value (YAML value)")
        p.add_argument("--run-id", default=None)

    p = sub.add_parser("demo", help="synthetic smoke test: all stages, RQ reports and plot previews")
    with_config(p, "configs/synthetic_demo.yaml")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("run", help="run a config stage (prepare, run, evaluate, all)")
    with_config(p, "configs/default.yaml")
    p.add_argument("--stage", default="all", choices=STAGES)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("plots", help="matplotlib previews for a run directory")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.set_defaults(func=cmd_plots)

    p = sub.add_parser("export", help="copy real_experiment CSVs into <paper-dir>/results")
    p.add_argument("--input", required=True)
    p.add_argument("--paper-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("threat-model", help="print the resolved threat model")
    with_config(p, None)
    p.set_defaults(func=cmd_threat_model)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
