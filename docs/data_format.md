# Data formats

The draft's experiments use only generated data. Nothing needs to be downloaded, registered or approved.

## Generated inputs (written by the `prepare` stage)

`outputs/<run_id>/prepare/population_<seed>.csv`: one row per reference cell.

| column | type | meaning |
|---|---|---|
| f0, f1, f2 | int | category codes for fields A, B, C (domains 6, 6, 4) |
| count | int | number of fictional records in the cell |

`outputs/<run_id>/prepare/fixtures_<seed>.jsonl`: one episode per line.

```json
{"scenario": "new-session", "events": [{"subject": 0, "session": 0, "handle": "subject-0-a", "field": 0, "value": 2}, ...]}
```

`scenario` is `benign`, `within`, `new-session`, `new-handle` or `interleaved`. `subject` is the canonical key supplied by the fixture; `handle` is what the recipient sees.

## Optional external inputs (adapters, not used by the draft)

`ReferenceTableCSVAdapter(root, filename="reference_table.csv", field_columns=("A","B","C"))`: the same layout as the population file, with configurable column names. Use it to run the ledger against a reference table a data owner provides.

`FixtureJSONLAdapter(root, filename="episodes.jsonl")`: episodes in the fixture format above, for example extracted from a live assistant.

`NaturalLanguageExtractorWrapper`: stub. It must map answer text to `Proposal(recipient, session, {subject: (Predicate(field, value), ...)})`.

## Outputs the paper reads (`paper_csv/`, copied to `paper/results/`)

| file | columns | rows |
|---|---|---|
| populations.csv | seed, subjects, cells, cells_below_5 | one per seed |
| summary.csv | policy, threshold, risk, risk_sd, refusal, refusal_sd | thresholds × policies (policy order turn, session, marginal, coarse, joint) |
| main.csv | as summary.csv | the five policies at the main threshold (Table 1 indexes rows 0-4) |
| sweep.csv | threshold, turn, session, marginal, coarse, joint, joint_refusal | one per threshold (Figure 3) |
| stress.csv | scenario, turn, session, marginal, coarse, joint | scenarios 1-4 = within, new-session, new-handle, interleaved (Table 2) |
| counts.csv | seed, threshold, policy, stratum, proposals, refusals, episodes, violations | per run and stratum; blank where not applicable |

`risk` is the stress violation percentage; `refusal` is the benign false refusal percentage. Values have three decimals in JavaScript `toFixed` rounding.

Other run files: `raw/policy_runs.json` (stratum counts), `raw/trace.jsonl` (per-event decisions, when `run.trace: true`), `run_record.json`, `rq*_report.md`, `plots/*.png`, and for sweeps `sweep_summary.csv`.
