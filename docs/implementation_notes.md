# Implementation notes

## How the draft became code

1. The draft's Section 4 (Eqs. 1-2, coarse variant, Algorithm 1) became `methods/support.py` and `methods/ledger.py`. The ledger is general: several subjects per proposal, a lock for serialized decisions, and staged all-or-nothing commits.
2. Section 5.2's five controls are configurations of the same `Ledger` class (`baselines/controls.py`), so they differ only in state scope and estimator, as the draft says.
3. Section 5.1 and Appendix A (population and fixture recipes) became `data/synthetic.py`, `data/fixtures.py` and `attacks/decomposition.py`.
4. The evaluator (`experiments/evaluator.py`) keeps the defending policy's state apart from a ground-truth tracker of released facts. This is the draft's "evaluated independently of the candidate policy's state".
5. The paper reads six CSVs from `results/` at compile time. `experiments/export_paper_data.py` writes them with the same names, columns, row order and number formatting.

## Reuse of the existing scaffold

`paper/code/evaluate.mjs` (Node.js, standard library only) is the evaluator that produced the draft's CSVs. Re-running it reproduced all six paper CSVs byte for byte. Its logic was ported, not copied:

| Scaffold | Package |
|---|---|
| `generator` (32-bit LCG) | `utils/seeding.py::LCG` |
| `makePopulation` | `data/synthetic.py::make_population` |
| `makeCounter` (joint, marginal, coarse, cache) | `methods/support.py` |
| `makeFixtures` | `data/fixtures.py::make_fixtures`, `attacks/decomposition.py` |
| `candidateWith` | `methods/ledger.py::merge_facts` |
| `runPolicy` | `experiments/evaluator.py::run_policy` (decisions go through `Ledger.decide`) |
| exact-ledger assertion | `run_campaign` raises `InvariantViolation` |
| `summarize`, CSV block | `metrics/statistics.py::mean_sd`, `experiments/aggregate.py`, `experiments/export_paper_data.py` |
| `toFixed(3)` | `utils/io.py::js_to_fixed` (JS rounds exact ties up, which Python's `format` does not) |

Details kept for exact parity: the random-draw order (population cells first, then per fixture: pool draw, pick draw, length draw for benign; pick draw and an optional decoy draw for stress), left-to-right float order in Eq. 2 and in the mean and SD, and ordering seeds → thresholds → policies.

No number from the scaffold or the draft appears in code or configs (`tests/test_no_fake_results.py` checks this).

## Design choices not fixed by the draft

- Recipient scope is one episode, as in the scaffold. A deployment must define it from its access model (draft Sec. 4).
- For a conflicting fact about one field of one subject, `merge_facts` raises `ConflictingFactsError`, as the scaffold does. The fixture schema never produces conflicts.
- Rates over an empty denominator return NaN.
- Threshold comparison: support equal to τ is released (draft: "at least τ").
