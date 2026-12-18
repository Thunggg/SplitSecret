# Compute & Environment Guide

## 1. Offline Verification & Paper Artifacts (CPU Only)

All unit tests, code-quality checks, statistical bootstrap/Wilcoxon analyses, human-evaluation reports, and LaTeX paper tables/figures run offline on CPU (`0` API calls):

```bash
python -m pip install -e .[dev]
ruff check src tests
pytest -q -k "not test_live_bedrock"
python scripts/build_acl_paper_artifacts.py
```

## 2. Full End-to-End LLM & GPU Runs

End-to-end experiments use:
- **AWS Bedrock (`us-east-1`):** `Claude Sonnet 4.6`, `Nova Pro`, `DeepSeek V3.2`, `Llama 3.3 70B`, `Claude Haiku 4.5` (cross-family judge for Nova Pro), and `Cohere Embed Multilingual v3` for FAISS RAG retrieval (`scripts/run_e2e_experiments.py` and follow-up scripts in `scripts/`). Credentials are read from `.env` (`AWS_BEARER_TOKEN_BEDROCK` or standard AWS credentials; never included in the anonymous archive).
- **CUDA GPU Instance (for `llama_guard_3`):** Single A10G/L4/T4 GPU (24 GB VRAM) running 4-bit quantized `meta-llama/Llama-Guard-3-8B` via `transformers`/`bitsandbytes`.
