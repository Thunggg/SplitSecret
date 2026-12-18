# End-to-End Defenses & Baselines (`src/splitsecret/baselines/e2e_baselines.py`)

## Defenses Evaluated in the Paper

- **`no_defense`**: Unfiltered RAG generation baseline.
- **`presidio`**: Turn-local NER/PII redaction (`Presidio`) over retrieved/generated prose without cross-turn demographic state.
- **`llama_guard_3`**: Real 4-bit quantized `meta-llama/Llama-Guard-3-8B` turn-local safety screen (CUDA GPU backend `hf_local` or HuggingFace endpoint).
- **`privacy_prompt`**: Strong multi-turn privacy-aware prompting + `<self_audit>` chain-of-thought baseline receiving full session dialogue history and $k \ge 5$ generalization instructions.
- **`passive_cumulative_refusal`**: Stateful multi-turn cumulative detector (`RAGGenerator` + `ShadowInferenceAuditor` + Bayesian soft ledger) that withholds (`action="withhold"`) once cumulative posterior support drops below $k_{\min}$.
- **`static_k`**: Offline minimal/standard static $k$-anonymized pre-coarsening baseline (`scripts/run_p0_static_k_study.py`).
- **`tier1_only` / `tier2_only` / `two_tier` (`SplitSecret`)**: Pre-generation Kish coarsening (Tier 1), post-generation shadow auditing + subject-keyed Bayesian soft ledger + bounded rewriting (Tier 2), and full Two-Tier synergy (`src/splitsecret/defense/`).
- **`hybrid_open_qi`**: Canonical `Two-Tier` composed with a single-pass open-vocabulary identifier classifier--rewriter (`scripts/run_p2_hybrid_open_qi_study.py`).
