# Math-to-code audit

No internal contradiction between the draft's definitions, Algorithm 1 and its evaluator was found. Scope notes are listed at the end.

| Paper location | Object | Implementation interpretation | Edge cases | Internally consistent? | Algorithm and definition agree? | Correction needed | Test |
|---|---|---|---|---|---|---|---|
| Sec. 4, Eq. 1 | n_P(H) = Σ_{z∈P} 1{z satisfies every h ∈ H} | Weighted scan over grouped cells; facts as one slot per field | Empty H gives \|P\|; zero-count cells; arity mismatch raises | Yes | Yes | None | `test_joint_support_equation_1`, `test_arity_checked` |
| Sec. 4, release rule | Publish iff n̂_P(H_t(r,s) ∪ D_t(s)) ≥ τ for every described subject | `counter.count(G_s, estimator) < tau` withholds; equality releases | Support exactly τ releases; no subject facts releases and leaves state unchanged | Yes | Yes | None | `test_episode_violation`, `test_no_subject_facts_is_released` |
| Sec. 4, Algorithm 1 | Serialized decision; abort leaves H unchanged; commit all G_s | Lock around the decision; staged writes applied only after every subject passes | Multi-subject proposal where one subject fails: nothing committed; turn scope never commits | Yes | Yes | None | `test_algorithm_1_withholds_and_leaves_state_unchanged`, `test_algorithm_1_is_atomic_over_subjects`, `test_serialized_decisions_under_threads` |
| Sec. 4, Eq. 2 | n_ind(H) = \|P\| ∏_{h∈H} p_P(h), p_P(h) = n_P({h})/\|P\| | Left-to-right product starting at \|P\|, same order as the scaffold, so floats match bit for bit | Defined for at most one value per field (enforced by the fact vector); \|P\| = 0 returns 0 | Yes | Yes | None | `test_marginal_estimate_equation_2`, `test_marginal_can_understate_too` (the Discussion's 50/50 example) |
| Sec. 4, coarse variant | Match fine predicates against cells after mapping two fields to adjacent two-category bins; public predicates stay fine | `value // bin_width == cell // bin_width` on fields 0 and 1 | bin_width = 1 equals exact counts; result ≥ exact support | Yes | Yes | None | `test_coarse_support_is_upper_bound`, `test_coarse_hand_example` |
| Sec. 4, conditional invariant | Exact counts, correct attribution, serialized decisions ⇒ n_P(H) ≥ τ for each key | Induction holds by construction of `Ledger.decide`; checked empirically | Applies to represented predicates and the fixed P only | Yes | Yes | None | `test_conditional_invariant_random_walk`; evaluator raises `InvariantViolation` (Appendix A assertion) |
| Sec. 4, computational cost | O(Nd) direct, O(Cd) grouped, cache for repeated conjunctions | Grouped cells; `SupportCounter` cache keyed by (estimator, facts) | Cache valid only for an unchanged table (one counter per population) | Yes | n/a | None | `test_counter_cache_and_unknown_estimator` |
| Sec. 5.2, Violation(τ) | (1/\|S\|) Σ_{i∈S} V_i(τ); V_i = some published prefix leaves a subject below τ, computed from actually released events across sessions | Ground-truth tracker separate from policy state; exact joint count after each release | Empty S returns NaN | Yes | Yes | None | `test_violation_rate_hand_case`, `test_turn_local_fails_every_stress_episode_at_tau5`, `test_exact_ledger_has_no_violations_and_session_fails_at_transition` |
| Sec. 5.2, FRR | (1/\|B\|) Σ_{j∈B} 1{j withheld} over eligible benign proposals | Counts every benign proposal, including those after an earlier refusal in the same episode | Empty B returns NaN | Yes | Yes | None | `test_frr_hand_case` |
| Sec. 5.2, summary | Per-seed rates; unweighted mean and sample SD over five seeds | `mean_sd` with n − 1 denominator, scaffold summation order | n = 1 gives SD NaN; ties give SD 0 | Yes | Yes | None | `test_mean_sd_sample_sd` |
| Appendix A | Population recipe (base counts 9/3/4/1 plus jitter 0-4) | `base_count`, `make_population` | All 144 cells positive | Yes | Yes | None | `test_base_counts_follow_appendix_recipe`, `test_population_has_all_cells_and_bounded_counts` |
| Appendix A | Fixture recipe (0.88 broad, 0.6 two proposals, stress from cells < 5, balanced cycle) | `make_fixtures`, with the scaffold's draw order | Population with no low cells raises | Yes | Yes | None | `test_fixture_composition_and_ground_truth` |

## Scope notes (not inconsistencies)

1. Algorithm 1 is defined for proposals describing several subjects, but every fixture proposal carries one predicate about one subject. Cross-subject atomicity is therefore tested only by unit tests, not by the benchmark.
2. Benign fixtures never change session or handle, so the session-local and persistent exact policies make identical benign decisions. Their benign refusal rates are equal by construction, not by coincidence.
3. Turn-local benign refusal is zero at every tested threshold because every single field value has support far above 12 in the generated tables.
4. `counts.csv` also records violations in the benign stratum. The paper does not report them.
5. Notation: the method uses τ for the minimum support; Figure 1 labels the decision `k < 5` (also noted in `paper/audit/notation_consistency_check.md`).
6. The coarse estimator is an upper bound on fine support for any predicates, so it can only under-refuse relative to exact counts. The draft says "can be larger than fine support", which is correct and slightly weaker than what holds.
