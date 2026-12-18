# Reproducibility

- **Deterministic Seeding:** Dataset sampling, EIG query selection pools, prior-shift perturbations, human-eval stratified sampling (`seed=42`), and paired subject-clustered block bootstrap tests ($B=10{,}000$, `seed=42`) use explicit fixed seeds.
- **Offline Test Suite (`0` API calls):**

```bash
ruff check src tests
pytest -q -k "not test_live_bedrock"
```

- **Regenerating Tables, Figures & Statistical Tests (Offline from Experiment Logs):**

```bash
python scripts/build_acl_paper_artifacts.py
python scripts/analyze_human_eval.py --blind-key outputs/acl_add_human_eval/blind_key.json --rater1 outputs/acl_add_human_eval/human_ratings.json --rater2 outputs/acl_add_human_eval/human_ratings_rater_2.json --output-dir outputs/acl_add_human_eval
```

- **End-to-End Experiment Re-Execution:** Live Bedrock LLM calls and GPU `Llama-Guard-3-8B` runs depend on external model serving endpoints and licensed microdata in `data_raw/` (excluded from the anonymous zip per data governance).
