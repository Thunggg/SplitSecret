"""Config-driven experiment runner with ``prepare``, ``run`` and ``evaluate`` stages.

Layout of ``outputs/<run_id>/``::

    resolved_config.yaml
    run_record.json                 provenance, result_type, output checksums
    README.txt                      label (synthetic runs carry the synthetic warning)
    prepare/population_<seed>.csv   reference table per seed (grouped cells)
    prepare/fixtures_<seed>.jsonl   episodes per seed
    raw/policy_runs.json            per (seed, threshold, policy) stratum counts
    raw/trace.jsonl                 per-event decisions (when run.trace is true)
    paper_csv/*.csv                 the files the paper reads (export_paper_data.py)
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from splitsecret.data.adapters import FixtureJSONLAdapter
from splitsecret.data.fixtures import FixtureSpec
from splitsecret.data.schemas import PolicyRun, StratumTotals
from splitsecret.data.synthetic import PopulationSpec
from splitsecret.experiments.evaluator import SeedData, prepare_seed, run_campaign
from splitsecret.experiments.export_paper_data import export_paper_csvs
from splitsecret.threat_model import ThreatModel
from splitsecret.utils.config import config_hash_short
from splitsecret.utils.io import append_jsonl, read_json, write_csv, write_json
from splitsecret.utils.provenance import SYNTHETIC_LABEL, build_run_record, file_sha256, utc_now
from splitsecret.utils.seeding import seed_everything

log = logging.getLogger(__name__)
STAGES = ("prepare", "run", "evaluate", "all")


def specs_from_config(config: dict[str, Any]) -> tuple[PopulationSpec, FixtureSpec, ThreatModel, dict[str, Any]]:
    pop = dict(config["population"])
    pop["domain_sizes"] = tuple(pop["domain_sizes"])
    population_spec = PopulationSpec(**pop)
    fixture_spec = FixtureSpec(**config["fixtures"])
    threat_model = ThreatModel.from_dict(config.get("threat_model"))
    support = {"coarse_fields": (0, 1), "bin_width": 2, **config.get("support", {})}
    return population_spec, fixture_spec, threat_model, support


def default_run_id(config: dict[str, Any]) -> str:
    run = config["run"]
    return f"{run['result_type']}__{run['name']}__{config_hash_short(config)}"


class ExperimentRunner:
    def __init__(self, config: dict[str, Any], run_id: str | None = None, output_root: Path | None = None) -> None:
        self.config = config
        self.run_id = run_id or default_run_id(config)
        root = Path(output_root or config["run"].get("output_root", "outputs"))
        self.run_dir = root / self.run_id
        self.result_type: str = config["run"]["result_type"]
        self.start_time = utc_now()
        self._seed_data: list[SeedData] | None = None
        self._runs: list[PolicyRun] | None = None

    # ------------------------------------------------------------------ stages
    def prepare(self) -> list[SeedData]:
        population_spec, fixture_spec, threat_model, support = specs_from_config(self.config)
        seeds = list(self.config["evaluation"]["seeds"])
        seed_everything(seeds[0])
        data = [
            prepare_seed(
                s, population_spec, fixture_spec, threat_model, support["coarse_fields"], int(support["bin_width"])
            )
            for s in seeds
        ]
        prep = self.run_dir / "prepare"
        for d in data:
            header = [f"f{i}" for i in range(d.population.n_fields)] + ["count"]
            write_csv(prep / f"population_{d.seed}.csv", header, [[*c.values, c.count] for c in d.population.cells])
            FixtureJSONLAdapter.dump(d.fixtures, prep / f"fixtures_{d.seed}.jsonl")
        self._write_common()
        self._seed_data = data
        self._write_record()
        log.info("prepared %d seeds in %s", len(data), self.run_dir)
        return data

    def run(self) -> list[PolicyRun]:
        if self._seed_data is None:
            self._seed_data = self._verified_prepare()
        ev = self.config["evaluation"]
        trace_path = self.run_dir / "raw" / "trace.jsonl"
        trace = None
        if self.config["run"].get("trace", False):
            trace_path.unlink(missing_ok=True)
            buffer: list[dict[str, Any]] = []

            def trace(rec: dict[str, Any]) -> None:
                buffer.append(rec)
                if len(buffer) >= 5000:
                    append_jsonl(trace_path, buffer)
                    buffer.clear()

        runs = run_campaign(
            self._seed_data,
            ev["thresholds"],
            ev["policies"],
            assert_exact_invariant=bool(ev.get("assert_exact_invariant", True)),
            trace=trace,
        )
        if trace is not None and buffer:
            append_jsonl(trace_path, buffer)
        write_json(
            self.run_dir / "raw" / "policy_runs.json",
            [
                {
                    "seed": r.seed,
                    "threshold": r.threshold,
                    "policy": r.policy,
                    "totals": {k: asdict(v) for k, v in r.totals.items()},
                }
                for r in runs
            ],
        )
        self._runs = runs
        self._write_record()
        return runs

    def evaluate(self) -> list[str]:
        if self._seed_data is None:
            self._seed_data = self._verified_prepare()
        if self._runs is None:
            raw = self.run_dir / "raw" / "policy_runs.json"
            self._runs = self._load_runs(raw) if raw.exists() else self.run()
        ev = self.config["evaluation"]
        written = export_paper_csvs(
            self.run_dir / "paper_csv",
            self._seed_data,
            self._runs,
            main_threshold=ev.get("main_threshold", 5),
            low_support_cutoff=int(self.config["fixtures"].get("low_max_count", 5)),
        )
        self._write_record()
        return written

    def run_all(self) -> list[str]:
        self.prepare()
        self.run()
        return self.evaluate()

    def stage(self, name: str) -> Any:
        if name not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        return {"prepare": self.prepare, "run": self.run, "evaluate": self.evaluate, "all": self.run_all}[name]()

    # ----------------------------------------------------------------- helpers
    def _verified_prepare(self) -> list[SeedData]:
        """Regenerate inputs and check them against files saved by an earlier prepare stage."""
        prep = self.run_dir / "prepare"
        saved = {p.name: p.read_bytes() for p in prep.glob("*")} if prep.exists() else {}
        data = self.prepare()
        for name, blob in saved.items():
            if (prep / name).read_bytes() != blob:
                raise RuntimeError(f"regenerated {name} differs from the prepared input")
        return data

    @staticmethod
    def _load_runs(path: Path) -> list[PolicyRun]:
        runs = []
        for obj in read_json(path):
            totals = {k: StratumTotals(**v) for k, v in obj["totals"].items()}
            runs.append(PolicyRun(seed=obj["seed"], threshold=obj["threshold"], policy=obj["policy"], totals=totals))
        return runs

    def _write_common(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(self.config, sort_keys=True), encoding="utf-8"
        )
        label = SYNTHETIC_LABEL if self.result_type == "synthetic_smoke_test" else "real experiment output"
        (self.run_dir / "README.txt").write_text(
            f"run_id: {self.run_id}\nresult_type: {self.result_type}\nlabel: {label}\nProvenance: run_record.json\n",
            encoding="utf-8",
        )

    def _write_record(self) -> None:
        self._write_common()
        outputs = {
            p.relative_to(self.run_dir).as_posix(): file_sha256(p)
            for p in sorted(self.run_dir.rglob("*"))
            if p.is_file() and p.name not in {"run_record.json"} and "plots" not in p.parts
        }
        datasets = [
            {
                "name": f"synthetic_population_seed_{d.seed}",
                "generator": "splitsecret.data.synthetic.make_population (Appendix A recipe)",
                "records": d.population.size,
                "file": f"prepare/population_{d.seed}.csv",
                "sha256": outputs.get(f"prepare/population_{d.seed}.csv"),
            }
            for d in (self._seed_data or [])
        ]
        record = build_run_record(
            run_id=self.run_id,
            config=self.config,
            result_type=self.result_type,
            seeds=list(self.config["evaluation"]["seeds"]),
            start_time=self.start_time,
            end_time=utc_now(),
            datasets=datasets,
            outputs=outputs,
        )
        write_json(self.run_dir / "run_record.json", record)


def load_run_record(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run_record.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: not a SplitSecret run directory")
    return dict(json.loads(path.read_text(encoding="utf-8")))
