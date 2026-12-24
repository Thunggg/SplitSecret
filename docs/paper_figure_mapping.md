# Paper Figure and Table Mapping

All generated tables (`paper/generated/tables/*.tex`), figures (`paper/generated/figures/*.pdf`), and statistical analyses (`paper/generated/analysis/*.md`, `.json`) are generated programmatically by [`scripts/build_acl_paper_artifacts.py`](../scripts/build_acl_paper_artifacts.py).

| Object | Source File | Description |
| :--- | :--- | :--- |
| Figures 1–2 | Inline TikZ (`paper/figures/fig_overview.tex`, `fig_pipeline.tex`) | Attack paradigm & Two-Tier system architecture |
| Tables 1–5 | `paper/generated/tables/tab_rq1_main.tex` ... `tab_main_validations_summary.tex` | Main Body experimental results (Pages 6–8) |
| Tables 6–23 | `paper/generated/tables/*.tex` (included in `paper/appendix/extra_results.tex`) | Accounting matrix, attack-mode breakdowns, prior shift, human eval, Sybil, Holm tests, decoupling, benign/stress/side-channel/static-k/LLM-adv/Hybrid-Cumulative/Selective-Routing/Sensitivity/multi-subject tables |
| Figures 3–6 | `paper/generated/figures/fig_*.pdf` | RQ1 comparison, RQ2 ablation Pareto, RQ3 cross-model & Sybil, RQ4 tradeoff |
