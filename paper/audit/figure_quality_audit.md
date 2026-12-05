# Figure quality audit

The final review PDF was rendered at 150 dpi with Poppler. The overview, pipeline and results figure use a shared palette and TikZ styles. Figure 3 reads measured fixture summaries directly from the generated CSV. The schematic in Figure 1 is described as hypothetical in its caption.

| File and label | Page and width | Icons | Routing, overlap and readability | Style and caption | Render and comparison | Status |
| --- | --- | --- | --- | --- | --- | --- |
| fig_overview.tex, fig:overview | 2, full | None | Four aligned boxes per panel. Arrow labels fit between boxes. Distinct line styles carry direction in grayscale. | Pastel roles and bold finding. | Inspected at 150 dpi. Compared with the paired status blocks in PrivacyAlign and parallel slots in the decomposition paper. Moved to p. 2 and widened the threshold label's space. | Pass |
| fig_pipeline.tex, fig:pipeline | 3, single | None | A dashed boundary encloses attribution and checking. Directed edges use separate paths and clear labels. | Stable palette and an explicit release decision. | Inspected at 150 dpi and compared with stage grouping in AgentCIScope. | Pass |
| pgfplots_results.tex, fig:sweep | 6, full | None | Chart lines have distinct markers and dash patterns. Legends avoid the data paths. | Two titled panels and a claim-led caption. | Inspected at 150 dpi. Compared with the repeated axes of the linear-probe paper. The left legend was repositioned away from the coarse-count curve. | Pass |

The main and appendix tables were also inspected. The appendix table was converted to a single column to avoid a standalone float page and then tightened to eliminate its overfull box.
