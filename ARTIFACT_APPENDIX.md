# Artifact appendix

**Artifact.** Python package `splitsecret` with configs, tests and scripts that regenerate every data-driven table and figure in the submission (Table 1, Table 2, Figure 3) from fixed seeds.

**Requirements.** Python 3.11+, CPU only, under 1 GB RAM, no network, no dataset, no model, no credentials.

**Install and test (about 1 minute).**

```bash
python -m pip install -e .[dev]
pytest -q
```

**Reproduce the paper's CSVs (seconds).**

```bash
python scripts/run_experiment.py --config configs/rq2.yaml --stage all
ls outputs/real_experiment__rq2_count_variants__*/paper_csv/
```

The files `main.csv`, `sweep.csv`, `stress.csv`, `populations.csv`, `summary.csv` and `counts.csv` have the names and columns the LaTeX reads from `results/`. With the original Node.js evaluator present, `pytest tests/test_reproducibility.py` checks byte equality with it.

**Expected behavior that does not depend on the generated values.** The persistent exact ledger never admits a below-threshold release (the run aborts with `InvariantViolation` otherwise). The turn-local control releases every stress sequence when each single field value has support of at least τ.

**Provenance.** Each run writes `run_record.json` with config, seeds, versions, hardware, timestamps and output checksums. `scripts/export_for_paper.py` copies only `real_experiment` runs whose checksums verify.

**Scope.** The artifact evaluates the release rule on pre-attributed proposals over fictional populations, as in the paper. It contains no natural-language extraction, model inference or real data.
