# SplitSecret Manuscript (`paper/`)

Anonymous ACL-format LaTeX manuscript for *"SplitSecret: Mitigating Cumulative Multi-Turn Demographic Re-Identification in Anonymized Profile Question Answering"*.

## Build Instructions

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

All generated tables (`paper/generated/tables/*.tex`), figures (`paper/generated/figures/*.pdf`), and statistical summaries (`paper/generated/analysis/*.md`) are produced by `scripts/build_acl_paper_artifacts.py`.
