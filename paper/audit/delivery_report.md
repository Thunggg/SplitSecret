# Delivery report

1. **Locked topic and fidelity** — The manuscript concerns cumulative disclosure in anonymized document QA. It evaluates the plan's synthetic-population fallback. The controlled evaluation changes the original end-to-end scope. See [scope alignment](topic_alignment_check.md).
2. **Title** — SplitSecret: Decomposed Queries That Re-identify Anonymized Documents.
3. **Contributions** — A fixed-fixture release benchmark, an exact-count pre-release ledger with a conditional support invariant, and a five-policy, five-threshold diagnostic comparison.
4. **Novelty** — Published work predates the broad cumulative-risk measurement and stateful per-entity tracking. The manuscript's comparison targets pre-release support enforcement and benign refusal. See [novelty audit](novelty_check.md).
5. **Files** — The LaTeX entry point and PDF are in the paper root. Sections, appendix, figures, tables, bibliography, evaluator, CSVs and audits are separate files. The pre-draft audit snapshot is in the backup folder.
6. **Pagination** — Six pages of main content within the eight-page ARR limit. Eight pages total.
7. **Venue** — Anonymous A4 review format. Limitations starts on p. 6, Ethical considerations and References on p. 7, and the appendix on p. 8. The official final ARR deadline for ACL 2027 is January 4, 2027 AoE. The commitment instructions and live submission form should be checked if submitting. [Official call](https://2027.aclweb.org/calls/main/)
8. **References** — Fourteen entries linked to manuscript claims, with five full-text and nine abstract-level checks. Two anchors retain anonymous submission metadata. Three excluded candidate sources or versions are documented. See [citation status](citation_todo.md).
9. **Figures** — Two TikZ diagrams and one two-panel PGFPlots result figure. Two results tables read generated CSV data. All final figure pages were inspected. See [figure audit](figure_quality_audit.md).
10. **Compilation** — pdfLaTeX and BibTeX succeeded. `latexmk` could not launch because Perl is unavailable on the host. The final LaTeX log contains no warnings for unresolved references, unresolved citations or overfull boxes. Underfull line-breaking diagnostics and MiKTeX's user-log and update notices remain.
11. **Formal statement** — The conditional exact-count support invariant is proved by induction over serialized release decisions. It applies to captured disclosure predicates and the specified reference table.
12. **Experiments** — The paper uses measured synthetic results, without placeholder results. The Node.js evaluator regenerates six CSVs from fixed seeds. It produced identical files on a rerun. The measured repeat took about 14 seconds in this environment.
13. **Citation follow-up** — Check later named versions of the two anonymous anchors. Sources for the planned model matrix and anonymizers remain unresolved because those experiments are outside this manuscript.
14. **Claim changes** — The broad priority claim, protection against real-person linkage and cross-model generalization were excluded. The refusal result is restricted to the fixture distribution.
15. **Open items** — Complete the live responsible-research form, confirm writing-assistance disclosure, and decide release license and venue positioning. See [submission blockers](TODO_before_submission.md).
