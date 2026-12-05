# Implementation gaps

Nothing the draft's experiments need is missing. The gaps below are items outside the draft, or checks only the authors can do.

| Gap | Kind | Status | Next step |
|---|---|---|---|
| Recorded `real_experiment` run of the paper protocol | provenance | not run here, by instruction | `make reproduce-rq2 reproduce-rq3`, then export (`docs/ec2_experiment_guide.md`) |
| Natural-language extraction of predicates from answers (Fig. 2 step 2) | external dependency | stub `NaturalLanguageExtractorWrapper` | outside the draft; needed for any end-to-end study |
| Llama Guard 3, PrivacyAlign-style prompting, decomposition monitors | plan baselines dropped by draft | stubs in `baselines/external_wrappers.py` | only if the authors restore an end-to-end comparison |
| GPT-4o, Claude via the Val gateway, Qwen2.5-7B | plan models dropped by draft | not implemented | as above; keys via environment variables only |
| SynthPAI, Vietnamese subset, three anonymizers, auxiliary profiles | plan data dropped by draft | not implemented | as above; SynthPAI terms and anonymizer choices unverified |
| Top-1 linkage rate, queries to success | plan metrics dropped by draft | not implemented | needs auxiliary profiles and a success label |
| Plan RQ3 (transfer across models) replaced by state continuity | scope | follows the draft | confirm with authors (`paper/audit/topic_signature.json` flags RQ replacement as a drift) |
| Multi-subject atomicity of Algorithm 1 | coverage | unit-tested only; benchmark proposals have one subject | optional: add fixtures with multi-subject proposals |
| Coarse bin width 1 and 3; fixture-mix and jitter sensitivity | extensions | implemented, labelled as not in draft | authors decide whether to report |
| Node.js parity test | environment | skipped unless `node` and the scaffold are present | set `SPLITSECRET_SCAFFOLD` or keep `../paper/code/evaluate.mjs` |
| Exact runtimes per config | documentation | only the paper protocol was timed (about 1.4 s) | time on the target machine |
| Code licence | release | MIT placeholder | confirm before release |
