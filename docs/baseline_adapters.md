# Baselines and adapters

## Implemented (the draft's controls)

All five are `Ledger` configurations in `baselines/controls.py`, fully specified by the draft's Section 5.2:

| key | scope | estimator |
|---|---|---|
| turn | turn (no history) | exact joint |
| session | per subject and session | exact joint |
| marginal | persistent | one-way marginals (Eq. 2) |
| coarse | persistent | coarsened joint cells |
| joint | persistent | exact joint (the proposed ledger) |

## Dummies (tests only)

`baselines/dummy.py`: `AlwaysRelease`, `AlwaysWithhold`. They bound the outcomes in tests and are never reported as baselines.

## External stubs (outside the draft)

`baselines/external_wrappers.py` holds interfaces for the idea plan's comparators, which the draft does not evaluate: `LlamaGuard3Wrapper`, `PrivacyAlignPromptWrapper` (anchor #19159), `DecompositionMonitorWrapper` (anchor #30528). Each implements the `ReleasePolicy` protocol and raises `NotImplementedError`.

To add one for an end-to-end study:

1. Implement `decide(recipient, session, predicates) -> bool` and `reset()`. Model-based guardrails also need the proposal text and dialogue history; extend `Proposal` and the evaluator to pass them.
2. Load weights from a local `model.path`. Read API keys from environment variables only (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`; for an institutional gateway, the variable it documents). Never store keys in configs.
3. Fix model version, temperature (0) and seed; log every prompt and response to `raw/trace.jsonl`; record model names, revisions and dates in `run_record.json` (`models`, `api_models`).
4. Add the policy to the evaluator's registry and a dummy-backed test.
