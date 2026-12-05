# Paper figure and table mapping

| Paper object | Kind | Reads | Regenerate with | Copy to paper |
|---|---|---|---|---|
| Figure 1 | TikZ schematic | none | not a code output | n/a |
| Figure 2 | TikZ pipeline | none | not a code output | n/a |
| Table 1 | pgfplotstable | `results/main.csv` | `make reproduce-rq2` → `outputs/<run_id>/paper_csv/main.csv` | `scripts/export_for_paper.py` |
| Figure 3 (a), (b) | PGFPlots | `results/sweep.csv` (columns threshold, turn, session, marginal, coarse, joint, joint_refusal) | `make reproduce-rq2` → `paper_csv/sweep.csv` | same |
| Table 2 (appendix) | pgfplotstable | `results/stress.csv` | `make reproduce-rq2` or `make reproduce-rq3` → `paper_csv/stress.csv` | same |
| Sec. 5.1 population statistics (text) | prose | `results/populations.csv` | any paper-protocol run → `paper_csv/populations.csv` | same (text is typed by the authors) |
| Sec. 5.4 refusal rates by cutoff (text) | prose | `results/summary.csv` | `make reproduce-rq2` | same (text is typed by the authors) |
| Underlying counts | data | `results/counts.csv` | any paper-protocol run | same |

Preview PNGs: `python scripts/make_plots.py --input outputs/<run_id>`, giving `fig3_sweep.png`, `table1_main.png` and `table2_stress.png` (prefixed `synthetic_smoke_test_` for synthetic runs).

The abstract, introduction and Sections 5.3-5.5 quote numbers from these CSVs in prose. After a rerun, check those sentences against the new `summary.csv`, `main.csv` and `stress.csv`.
