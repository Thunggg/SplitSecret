# Responsible NLP Checklist Answers (Synchronized With Manuscript)

| Item | Answer |
|---|---|
| Code license | MIT (`LICENSE`). |
| Data & microdata | Uses synthetic personal profiles from SynthPAI (Yukhymenko et al., 2024) localized over public-use anonymized census microdata: US Census ACS PUMS California 2024 (26,253 rows, 281 PUMAs) and IPUMS Vietnam 2019 (16,474 rows, 1,255 districts). Raw microdata files are not redistributed in the artifact archive. |
| Intended use | Defensive research evaluation of cumulative multi-turn demographic linkage control and red-teaming auditing in RAG pipelines. Not a cryptographic worst-case privacy guarantee; residual unstructured-QI and non-frontier leakage limitations are documented in the paper. |
| Personal data | None. Only synthetic SynthPAI profiles and anonymized census statistical tables; case-study snippets use opaque identifiers (`Subject_EN_A`, `Subject_VI_B`). |
| Compute budget & hardware | End-to-end LLM evaluations invoke AWS Bedrock (`us-east-1`) for `Claude Sonnet 4.6`, `Nova Pro`, `DeepSeek V3.2`, `Llama 3.3 70B`, `Claude Haiku 4.5`, and `Cohere Embed Multilingual v3`, plus a CUDA GPU instance running 4-bit `meta-llama/Llama-Guard-3-8B` for the 180 GPU guardrail episodes. Offline unit tests and statistical artifact generation run on CPU. |
| Hyperparameters | Main operating threshold $k_{\min} = 5$ (sensitivity sweep $k_{\min} \in \{3, 5, 10\}$ in RQ4); temperature `0.0`; Dirichlet smoothing $\epsilon_{\mathrm{eff}} = \min(0.02, 0.25/N_{\mathrm{raw}})$; Tier-2 bounded rewriter max iterations $M = 3$. |
| Models used | `us.anthropic.claude-sonnet-4-6`, `us.amazon.nova-pro-v1:0`, `deepseek.v3.2`, `us.meta.llama3-3-70b-instruct-v1:0`, `us.anthropic.claude-haiku-4-5-20251001-v1:0`, `cohere.embed-multilingual-v3`, and `meta-llama/Llama-Guard-3-8B`. |
| Number of runs & stats | 3,454 unique uncached API/GPU runs (4,638 active evaluations across 14 active splits) covering 15–25 EN / 15–25 VI subjects per split; paired two-sided subject-clustered block bootstrap ($B = 10{,}000$) and subject-clustered Wilcoxon signed-rank tests with Holm–Bonferroni correction (Table 13). |
| Human annotators | Internal blind utility evaluation of 60 stratified EN/VI QA pairs (`20` each for `two_tier`, `privacy_prompt`, `presidio`) conducted independently by two bilingual co-authors (one implementing the system and one not involved in defense implementation). Zero external crowdworker PII exposure. |
| AI assistance disclosure | Disclosed in the ARR submission form per current ACL policy. |
