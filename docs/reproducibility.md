# Reproducibility

- **Randomness.** All sampling uses one 32-bit LCG per seed (`utils/seeding.py`), identical to the draft's evaluator. Python, numpy and torch (if installed) are also seeded, though the core method does not use them.
- **Determinism.** Same config and seeds give byte-identical `prepare/`, `paper_csv/` and `raw/trace.jsonl` files (`tests/test_reproducibility.py::test_same_seed_same_outputs`).
- **Parity with the draft.** `test_python_port_matches_draft_evaluator` runs `paper/code/evaluate.mjs` with Node and the Python port on the paper protocol in a temporary folder and compares all six CSVs byte for byte. It runs when `node` is installed and the scaffold is at `../paper/code/evaluate.mjs` or `$SPLITSECRET_SCAFFOLD`, and is skipped otherwise.
- **Stages.** `prepare` writes inputs; `run` regenerates them and refuses to continue if they differ from the prepared files; `evaluate` reads `raw/policy_runs.json`.
- **Provenance.** `run_record.json` holds `result_type` (`synthetic_smoke_test` or `real_experiment`), git commit (or null) plus a content hash of the package sources, the resolved config and its SHA-256, seeds, package versions, hardware, start and end time, dataset checksums and SHA-256 of every output file. The exporter re-checks those checksums.
- **Statistics.** The seed is the summary unit (episodes reuse cells within a population). Mean and sample SD over five seeds; no significance test, as in the draft.
- **Environment.** Tested with Python 3.13 and the versions in `requirements.txt`. The code avoids 3.12+ syntax and declares Python 3.11 or newer.
