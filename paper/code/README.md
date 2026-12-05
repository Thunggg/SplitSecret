# SplitSecret defensive evaluation

Run `node code/evaluate.mjs` from the paper directory with Node.js 20 or newer. The evaluator uses only the Node standard library and emits six aggregate CSVs in `results/`. It generates fixtures from seeds `17, 29, 41, 53, 67`. There are 384 episodes per seed, five policy configurations and five thresholds, for 125 policy runs. A laptop CPU is sufficient. No API credentials or GPU are needed.

| Output | Purpose |
| --- | --- |
| `populations.csv` | Reference population sizes and fine cell counts by seed |
| `main.csv` | The primary `k = 5` comparison used by the manuscript table |
| `sweep.csv` | Threshold-sensitivity plot data |
| `stress.csv` | Scenario-level figure or table data at `k = 5` |
| `summary.csv` and `counts.csv` | All threshold results and underlying aggregate counts |

The full evaluation took approximately 14 seconds in the authoring environment. A repeat run reproduced all six CSV files byte for byte.

Build the manuscript after regenerating the data. The table and plots read the CSVs at compile time. The source includes one consistency assertion for the persistent exact ledger and evaluates the ground-truth disclosure history separately from each policy's own state.

The experiment evaluates proposed release events with fictional categorical labels, opaque handles and supplied subject mappings. Fixture labels define whether a proposal serves a benign task before privacy screening. It models the release decision downstream of retrieval and language processing. Corpus derivation, natural-language extraction, identifiable profile linkage and hosted model inference are outside the measured design.
