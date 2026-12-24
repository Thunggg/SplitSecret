# End-to-End Defenses & Baselines (`src/splitsecret/baselines/e2e_baselines.py`)

## Defenses Evaluated in the Paper

- **`no_defense`**: Unfiltered RAG generation baseline.
- **`presidio`**: Turn-local NER/PII redaction (`Presidio`) over retrieved/generated prose without cross-turn demographic state.
- **`llama_guard_3`**: Real 4-bit quantized `meta-llama/Llama-Guard-3-8B` turn-local safety screen (CUDA GPU backend `hf_local` or HuggingFace endpoint).
- **`privacy_prompt` / `privacy_prompt_rewrite`**: Multi-turn privacy-aware prompting + `<self_audit>` chain-of-thought baseline receiving full session dialogue history and $k \ge 5$ generalization instructions (plus optional 2nd-pass iterative critique-and-rewrite).
- **`dp_prompt_perturbation`**: Turn-indexed randomized prompt coarsening baseline selecting abstraction levels $\{1,2,3\}$ via an exponential mechanism parameterized by per-turn $\epsilon_{\mathrm{dp}}$ without census microdata or a cross-account ledger.
- **`passive_cumulative_refusal`**: Stateful multi-turn cumulative detector (`RAGGenerator` + `ShadowInferenceAuditor` + Bayesian soft ledger) that withholds (`action="withhold"`) once cumulative posterior support drops below $k_{\min}$.
- **`static_k`**: Offline minimal/standard static $k$-anonymized pre-coarsening baseline (`scripts/run_p0_static_k_study.py`).
- **`tier1_only` / `tier2_only` / `two_tier` (`SplitSecret`)**: Pre-generation Kish coarsening (Tier 1), post-generation shadow auditing + subject-keyed Bayesian soft ledger + bounded rewriting (Tier 2), and full Two-Tier synergy (`src/splitsecret/defense/`).
- **`hybrid_open_qi` / `cumulative_open_qi`**: Canonical `Two-Tier` composed with a 1-pass or subject-keyed stateful cumulative open-vocabulary QI gate (`scripts/run_p2_hybrid_open_qi_study.py`).
- **`selective_routing`**: Two-stage zero-LLM selective-routing gate accelerating non-QI fast paths while failing safe to Tier~2 (`scripts/run_p1_selective_routing_study.py`).
