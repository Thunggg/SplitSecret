# EC2 (or laptop) experiment guide

The draft's experiments are CPU-only and small. A GPU instance is not needed. A laptop works as well; EC2 is only useful for a clean, recorded environment.

**Suggested instance (a suggestion, not a requirement):** any small general-purpose CPU instance with 2 vCPUs and 4 GB RAM. No GPU, no data volume, no API key.

**Data and models to provision:** none. Populations are generated from seeds.

**Environment variables:** none for the draft's experiments. An end-to-end follow-up would read API keys from environment variables only (see `docs/baseline_adapters.md`).

## Setup

```bash
git clone <anonymous repo or unzip the archive> splitsecret && cd splitsecret
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt && python -m pip install -e .
pytest -q
```

## Runs

Peak memory is well under 1 GB for every config. Times were not measured for every config; the paper protocol (125 policy runs) took about 1.4 s on the development container, and each sweep scales with its number of values.

| Config | What it produces | Command |
|---|---|---|
| `configs/rq1.yaml` | All controls at τ ∈ {2,3,5,8,12}; RQ1 report | `make reproduce-rq1` |
| `configs/rq2.yaml` | Same campaign; RQ2 report; Table 1 and Figure 3 CSVs | `make reproduce-rq2` |
| `configs/rq3.yaml` | τ = 5 only; Table 2 CSV and RQ3 report | `make reproduce-rq3` |
| `configs/ablations/threshold_sweep.yaml` | Figure 3 sweep | `python scripts/run_experiment.py --config configs/ablations/threshold_sweep.yaml` |
| `configs/ablations/count_estimator.yaml` | marginal vs coarse vs exact (summary, counts) | same pattern |
| `configs/ablations/coarse_granularity.yaml` | coarse bin width 1, 2, 3 (`sweep_summary.csv`) | same pattern |
| `configs/sensitivity/fixture_mix.yaml` | extension: benign mix 0, 0.12, 0.25, 0.5 | same pattern |
| `configs/sensitivity/population_jitter.yaml` | extension: jitter levels 3, 5, 8 | same pattern |

Full campaign with logs and resume:

```bash
bash scripts/run_all_ec2.sh      # logs in outputs/logs/, a .done marker per finished config
```

## Exporting to the paper

```bash
python scripts/export_for_paper.py --input outputs/real_experiment__rq2_count_variants__<hash> --paper-dir ../paper --dry-run
python scripts/export_for_paper.py --input outputs/real_experiment__rq2_count_variants__<hash> --paper-dir ../paper
```

Existing paper CSVs are backed up to `paper/results/_backup_<timestamp>/` first. Then rebuild the PDF (`pdflatex`, `bibtex`, `pdflatex` twice).
