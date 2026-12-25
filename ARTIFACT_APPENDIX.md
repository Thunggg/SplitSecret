# Artifact Appendix

**Artifact.** Python package `splitsecret` (`src/splitsecret/`), end-to-end experiment scripts (`scripts/`), paper artifact builder (`scripts/build_acl_paper_artifacts.py`), offline test suite (`tests/`), anonymized blind human-evaluation records (`outputs/acl_v2_human_eval/`), and the LaTeX manuscript (`paper/`).

**Scope & Excluded Raw Files.** Per microdata licensing and double-blind constraints, raw census files (`data_raw/`, ACS PUMS California 2024 and IPUMS Vietnam 2019), API credentials (`.env`), and full raw Bedrock JSONL transcripts are excluded from the anonymous code archive. All derived paper tables (`paper/generated/tables/*.tex`), figures (`paper/generated/figures/*.pdf`), statistical test summaries (`paper/generated/analysis/statistical_tests.md`), and anonymized blind human-eval JSONs (`blind_items.json`, `blind_key.json`, `raters/human_ratings_external_01..08.json`, `raters/human_ratings_author_01.json`, `human_eval_report.md`) are included alongside scripts to reproduce the full pipeline.

**Install & Offline Verification (CPU, < 2 minutes, 0 API calls):**

```bash
python -m pip install -e .[dev]
ruff check src tests
pytest -q -k "not test_live_bedrock"
```

**Re-Running End-to-End LLM / GPU Experiments (Optional, Requires Own Credentials & Raw Census Files):**

- **API Models (AWS Bedrock `us-east-1`):** `Claude Sonnet 4.6`, `Nova Pro`, `DeepSeek V3.2`, `Llama 3.3 70B`, `Claude Haiku 4.5` (judge for Nova Pro), and `Cohere Embed Multilingual v3`.
- **GPU Guardrail (Optional `llama_guard_3`):** `meta-llama/Llama-Guard-3-8B` (4-bit quantization via `transformers` on CUDA GPU).
- Main end-to-end scripts: `scripts/run_e2e_experiments.py`, `scripts/backfill_rq4_v2_utility.py`, `scripts/run_p0_static_k_study.py`, `scripts/run_p0_llm_inference_adversary.py`, `scripts/run_p1_multisubject_rag.py`, `scripts/run_p1_adaptive_unstructured_stress.py`, `scripts/run_p1_benign_dos_study.py`, `scripts/run_benign_single_qi_probe.py`, `scripts/run_p1_selective_routing_study.py`, `scripts/run_m6_sensitivity_sweep.py`, `scripts/run_p1_side_channel_simulation.py`, `scripts/run_p2_hybrid_open_qi_study.py`.
- Recompute human evaluation statistics offline on the unpacked archive:

```bash
python scripts/analyze_human_eval.py --blind-key outputs/acl_v2_human_eval/blind_key.json --raters-dir outputs/acl_v2_human_eval/raters --exclude-raters author_01 --output-dir outputs/acl_v2_human_eval
```

**AI Assistance Disclosure.** Generative AI coding assistants were used to support implementation scaffolding, refactoring, offline test authoring, and documentation editing. All code paths, statistical checks, and experimental outputs were independently reviewed, executed, and verified by the authors.
