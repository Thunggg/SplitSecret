# Paper implementation spec

Source: `paper/main.pdf` and its LaTeX (`sections/`, `appendix/implementation_details.tex`, `figures/`, `tables/`), read in full. Secondary: `A05_SplitSecret_plan.pdf`, `paper/audit/`.

| Item | Draft content | Code |
|---|---|---|
| Title | SplitSecret: Decomposed Queries That Re-identify Anonymized Documents | `README.md` |
| Central task | Decide, before publication, whether an eligible answer proposal keeps the number of reference records compatible with each subject's cumulative disclosed facts at or above a minimum support τ | `methods/ledger.py` |
| Method name | Per-subject quasi-identifier ledger, "Pre-Release Ledger" (Sec. 4) | `Ledger` |
| Algorithms | Algorithm 1, Cumulative release decision | `Ledger.decide` (line mapping in docstring) |
| Equations | Eq. 1 exact joint support n_P(H); Eq. 2 factored estimate n_ind(H) = \|P\| ∏ p_P(h); Violation(τ); FRR | `methods/support.py`, `metrics/metrics.py` |
| Other estimator | Coarsened joint count: adjacent two-category bins on two fields, in the count query only | `coarse_support` |
| Formal content | Conditional invariant (Sec. 4): with fixed table, exact counts, correct attribution and serialized decisions, every key keeps n_P(H) ≥ τ. Informal induction proof; no numbered theorem | `tests/test_methods.py::test_conditional_invariant_random_walk`, evaluator assertion |
| Data structures | Reference population P as grouped cells; per-key fact vector (one value per field); events with canonical subject, session, handle, field, value | `data/schemas.py` |
| Inputs | Recipient scope, proposal, attributed predicates, τ, ledger state | `Ledger.decide` |
| Outputs | release or withhold; ledger commit on release | same |
| Metrics | Stress violation rate (%), benign false refusal rate (%), per seed; mean and sample SD over five seeds | `metrics/`, `experiments/aggregate.py` |
| Controls | turn-local exact, session-local exact, persistent marginal, persistent coarse, persistent exact (proposed) | `baselines/controls.py` |
| Data | Five synthetic reference tables, seeds 17, 29, 41, 53, 67; three fields (6, 6, 4 values); counts from the Appendix A recipe; 384 episodes per seed (288 benign, 96 stress) | `data/synthetic.py`, `data/fixtures.py`, `configs/default.yaml` |
| Protocol RQ1 | Turn-local check on stress fixtures at τ = 5 | `configs/rq1.yaml` |
| Protocol RQ2 | Exact vs marginal vs coarse persistent ledgers; thresholds 2, 3, 5, 8, 12 | `configs/rq2.yaml`, `configs/ablations/` |
| Protocol RQ3 | Within-session, session change, new handle, interleaving; session-local vs persistent | `configs/rq3.yaml` |
| Threat model | Authorized recipient with memory and possible auxiliary info; proposals already pass the application policy; deterministic categorical predicates on a fixed population; outcome is a small-cell condition, not identification | `threat_model.py` |
| Assumptions | Supplied canonical subject attribution, known joint reference table, serialized decisions, episode = recipient scope | `ThreatModel`, `docs/implementation_notes.md` |
| Limitations | No natural-language extraction, live models, retrieval leakage, refusal or timing inference, outside facts, subject-resolution errors; fictional data; fixture mix sets the regime | `ThreatModel` out-of-scope flags, README |
| Conceptual only | Figure 1 (schematic), Figure 2 (pipeline diagram): TikZ, no data | none needed |
| Needs real external data | Nothing in the draft. An end-to-end follow-up would need a corpus, an extractor and models (plan items) | `data/adapters.py`, `baselines/external_wrappers.py` stubs |
| Placeholders in the paper | None. Tables and Figure 3 read `results/*.csv` written by `paper/code/evaluate.mjs` | Python port writes the same files |

## Tables and figures with data

| Paper object | File read | Columns | Writer |
|---|---|---|---|
| Table 1 | `results/main.csv` | policy, threshold, risk, risk_sd, refusal, refusal_sd (rows by position: turn, session, marginal, coarse, joint) | `export_paper_data.py` |
| Table 2 (appendix) | `results/stress.csv` | scenario, turn, session, marginal, coarse, joint (rows 1-4) | same |
| Figure 3 (a), (b) | `results/sweep.csv` | threshold, turn, session, marginal, coarse, joint, joint_refusal | same |
| Section 5.1 text | `results/populations.csv` | seed, subjects, cells, cells_below_5 | same |
| Supporting | `results/summary.csv`, `results/counts.csv` | see `docs/data_format.md` | same |

Note: the draft reads `results/`, not `figures/` or `data/`. The exporter writes `<paper-dir>/results/`.
