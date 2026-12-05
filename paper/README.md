# SplitSecret

An anonymous ACL-format manuscript and a reproducible evaluation of a pre-release disclosure ledger on synthetic fixtures.

1. Run the evaluation with `node code/evaluate.mjs` from this directory.
2. Build with `latexmk -pdf main.tex` if Perl and latexmk are available.
3. For a direct MiKTeX or TeX Live build, run `pdflatex main.tex`, then `bibtex main`, then `pdflatex main.tex` twice. The expected output is `main.pdf`.

The tables and plot read the results CSVs at compilation. See [evaluation details](code/README.md), [scope alignment](audit/topic_alignment_check.md), and [submission review](audit/reviewer_audit.md).

The reference figure previews are workspace review material. They are images of the supplied papers and are outside the manuscript and reproducibility artifact.
