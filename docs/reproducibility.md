# Reproducibility

- **Deterministic Seeding:** Dataset sampling, EIG query selection pools, prior-shift perturbations, human-eval stratified sampling (`seed=42`), and paired subject-clustered block bootstrap tests ($B=10{,}000$, `seed=42`) use explicit fixed seeds.
- **Offline Checks & Human-Eval Analysis Directly on Unpacked Zip (`0` API calls):**

```bash
ruff check src tests
pytest -q -k "not test_live_bedrock"
python scripts/analyze_human_eval.py --blind-key outputs/acl_v2_human_eval/blind_key.json --raters-dir outputs/acl_v2_human_eval/raters --exclude-raters author_01 --output-dir outputs/acl_v2_human_eval
```

- **Regenerating Tables & Figures (`build_acl_paper_artifacts.py`):**

Run `python scripts/build_acl_paper_artifacts.py` only *after* generating (or restoring) the full raw JSONL experiment logs under `outputs/acl_v2_*` (excluded from the anonymous code zip per size and data governance). The pre-generated LaTeX tables and vector figures used to compile `paper/main.pdf` are already bundled inside `paper/generated/`.

- **End-to-End Experiment Re-Execution:** Live Bedrock LLM calls and GPU `Llama-Guard-3-8B` runs depend on external model serving endpoints and licensed microdata in `data_raw/` (excluded from the anonymous zip per data governance).
