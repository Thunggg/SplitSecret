# Architecture & Implementation Notes

## Core Modules (`src/splitsecret/`)

1. **`defense/tier1_gate.py`**: Pre-retrieval simulatable schema-coarsening gate using Kish effective sample size ($n_{\mathrm{eff}}(C) = (\sum w_i)^2 / \sum w_i^2$) on $\mathcal{P}_{\mathrm{ref}}$, outputting elementwise strictest policy $\pi$ across multi-subject retrievals $\max_{s \in S_{\mathrm{ret}}} \ell_{\pi_s}(a)$.
2. **`defense/soft_ledger.py`**: Subject-keyed SQLite Bayesian soft ledger tracking posterior over the $10{,}000$-record reference population with temperature $T=1.0$, adaptive Dirichlet smoothing $\epsilon_{\mathrm{eff}} = \min(0.02, 0.25/N_{\mathrm{raw}})$, min-entropy support $k_\infty(P_t) = 1/\max_i P_t(i)$, and strict unsmoothed monotonic safety envelope.
3. **`defense/sanitizer.py`**: Bounded iterative rewriter (`range(max_iters + 1)`, up to `M=3` rewrites / `4` shadow audits) returning language-matched `GENERIC_SAFE_FALLBACK` when violations persist.
4. **`attack/adaptive_agent.py`**: EIG-guided multi-turn attacker (`direct_decomposed`, `implicit_semantic`, `side_channel_prober`, `auditor_evading`, `unstructured_qi`, `adaptive_continuity`) and open-world Bayesian linkage scorer (with `run_p0_llm_inference_adversary.py` for calibrated cross-family `DeepSeek V3.2` inference).
5. **`baselines/e2e_baselines.py`**: Implements `NoDefense`, `PresidioBaseline`, `LlamaGuard3Baseline`, `PrivacyPromptBaseline`, `PrivacyPromptRewriteBaseline`, `DPPromptPerturbationBaseline`, `PassiveCumulativeRefusalBaseline`, `Tier1Only`, `Tier2Only`, `TwoTierDefensePipeline`, `HybridOpenQIDefense`, `CumulativeOpenQIDefense`, and `SelectiveRoutingTwoTierDefense`.
