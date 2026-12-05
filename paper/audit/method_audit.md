# Method and notation audit

| Item | Definition and evidence | Validity boundary |
| --- | --- | --- |
| Fine support | Count of reference subjects satisfying all disclosed predicates. Compare the evaluator's actual released prefix with this count. | Fixed fictional table and correct subject and fact labels. |
| Marginal support | Population size times the product of one-way frequencies. | Only one value per field in the fixture. Dependence can make the estimate too high or too low. |
| Coarse support | Fine candidate values are mapped to bins in the count query. | The published answer retains fine values. A coarse count is an upper bound on fine support here. |
| Stress violation | Share of stress episodes with an allowed prefix below the run's threshold. Lower is better. | Stress cells are deliberately selected for low support under five. This is a sensitivity fixture, with no inferred external prevalence. |
| Benign false refusal | Refused eligible benign proposals divided by all such proposals, macro-averaged across five seeds. Lower is better. | Eligibility labels and frequency are set by construction. Conditional utility among intermediate attempts, factuality and help after refusal were not measured. |
| Conditional invariant | Induction over serialized release decisions. The exact ledger checks candidate state before commit and a refusal leaves state unchanged. | Bounded to represented predicates and fixed reference support. Identity inference, unknown auxiliary sources and timing channels are outside the guarantee. |
| Statistical summary | Matched proposals within seed. Arithmetic mean and sample standard deviation over five seeded reference populations. | Descriptive controlled comparison. No significance claim or population-level confidence interval. |
| Code verification | Exact-policy assertions across all tested seeds, thresholds and strata. Aggregate CSVs are deterministic. | Simulator operates on structured proposals with supplied attribution. The atomicity requirement in the algorithm is a design assumption for external services. |
