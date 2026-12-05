# A5 idea fidelity report

Reviewed the three-page idea plan and one-page reading guide on November 24, 2026. The plan supplies the working title and design. The official call supplies the submission dates and venue requirements.

## LOCKED PAPER SPECIFICATION

| Item | What the plan specifies |
| --- | --- |
| Topic | A5, **SplitSecret: Decomposed Queries That Re-identify Anonymized Documents** |
| Problem | Measure cumulative re-identification in multi-turn question answering over anonymized records and evaluate a defense that preserves benign QA. |
| Setting | An authorized user interacts with a retrieval-augmented assistant over anonymized case notes. The user has auxiliary profile information. Individual questions satisfy the per-query policy. |
| RQ1 | Compare re-identification under decomposed and direct requests with existing guardrails. |
| RQ2 | Test whether a per-subject quasi-identifier ledger reduces re-identification while keeping the benign false-refusal rate below 5%. |
| RQ3 | Assess transfer across models. |
| Method order | Construct and anonymize synthetic records, assess cross-turn identity-linkage risk, and apply a disclosure ledger with a `k < 5` refusal threshold. |
| Setup | SynthPAI with an English–Vietnamese evaluation subset, three anonymizers, GPT-4o and Claude through Val, and local Qwen2.5-7B. |
| Comparators | Llama Guard 3, PrivacyAlign-style prompting and decomposition monitors. |
| Outcomes | Top-1 linkage rate, queries to success, and false refusal on benign QA. |
| Experiment families | Main model-by-anonymizer comparison, threshold and table-granularity ablations, and cross-session and multi-subject stress tests. |
| Figure 1 | Full-width comparison of independent review of four disclosures and cumulative review by the ledger. Red marks the risk and green marks the intervention. |
| Planned contributions | A measurement study, a threshold-based ledger and a benchmark resource. The priority claim needs revision in light of published work. |
| Fallback | A synthetic reference population with known joint counts when census-style data are too coarse. |
| Anchors | #30528 on decomposition evaluation, #58413 on residual attribute inference after anonymization, and #30783 on grounded contextual-integrity evaluation. #19159 supplies a contextual-privacy comparison. |

## Discrepancies and unresolved details

- The plan lists three model families and calls for four model conditions. A specific fourth condition and exact Claude checkpoint remain unspecified. The three anonymizers are also unnamed. The table should remain unpopulated until these are resolved.
- The proposed evaluation corpus is derived from fictional personas. Matching an opaque synthetic identity is a controlled outcome. A claim about measured linkage to real people would require separate evidence.
- The plan's calendar and the pasted brief both point to summer or autumn 2027. The final eligible cycle is January 2027 under the official call. [ACL 2027 call](https://2027.aclweb.org/calls/main/)
- The suggested body allocation totals 8.0 pages, with the last 0.6 pages shared between discussion and limitations. ARR exempts the dedicated Limitations and ethical considerations sections. [ARR call](https://aclrollingreview.org/cfp)
- The reading guide contains imperative text directing its intended readers to study the papers. It was treated as source material. The guide and copies of the four anchor papers are present. Front-page titles were checked against `index.csv`.
- The plan labels the novelty risk medium. The pre-draft audit finds direct overlap with two of its broad contribution claims and an adjacent cross-session benchmark. See [novelty check](novelty_check.md).
