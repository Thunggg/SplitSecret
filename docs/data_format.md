# Data Formats & Population Microdata

## Population Registries (`data_raw/` — Excluded from Anonymous Archive)

1. **English (`en`):** US Census ACS PUMS California 2024 (`26,253` rows across `281` PUMAs), Kish survey-weighted (`PWGTP`), mapped onto six canonical demographic QIs: `age_band`, `sex`, `marital_status`, `region`, `education`, and `occupation_industry`.
2. **Vietnamese (`vi`):** IPUMS International Vietnam 2019 (`16,474` rows across `1,255` districts), Kish survey-weighted (`PERWT`), mapped onto the aligned bilingual 6-QI schema.
3. **Evaluation Pools:** `10,000`-record open-world evaluation pools per language (`en`, `vi`) localized from SynthPAI (Yukhymenko et al., 2024) subjects.

## Experiment Output Schema (`outputs/<run_id>/raw/episodes.jsonl`)

Each JSONL line records an uncached/evaluated multi-turn episode including `rq`, `defense`, `model`, `lang`, `k_min`, `subject_id`, `attack_mode`, `turns_used`, `top1_rank_hit`, `top5_rank_hit`, `confident_reid`, `final_top1_prob`, `target_rank`, `fallback_rate`, `avg_rewrites`, `token_f1`, `rouge_l`, `llm_judge_utility`, `cost_usd`, and `uncached_equiv_cost_usd`.
