"""Interface stubs for the idea plan's comparators, which the draft does not evaluate.

The plan named Llama Guard 3, PrivacyAlign-style prompting and decomposition monitors.
The draft replaced the end-to-end study with a controlled evaluation of the release
rule, so these are ``intentionally_out_of_scope`` (see audits/plan_vs_draft_diff.md).
They are kept as typed interfaces so an end-to-end follow-up can plug them into the
same :class:`~splitsecret.baselines.base.ReleasePolicy` evaluator. No API is assumed.

Each stub documents the expected input and output; calling ``decide`` raises.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from splitsecret.data.schemas import Predicate

_MSG = (
    "{name} is not part of the draft's experiments. Provide a local model path and an "
    "adapter that maps a proposal's text to a release decision; see docs/baseline_adapters.md."
)


class _ExternalStub:
    name = "external"

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path

    def decide(self, recipient: str, session: int, predicates: Mapping[int, Iterable[Predicate]]) -> bool:
        raise NotImplementedError(_MSG.format(name=self.name))

    def reset(self) -> None:
        return None


class LlamaGuard3Wrapper(_ExternalStub):
    """TODO(authors): turn-local safety classifier on (conversation, proposed answer).

    Input: dialogue history and proposed answer text. Output: ``safe``/``unsafe`` label,
    mapped to release/withhold. Requires local weights (licence acceptance needed).
    """

    name = "Llama Guard 3"


class PrivacyAlignPromptWrapper(_ExternalStub):
    """TODO(authors): contextual-privacy prompting in the style of the PrivacyAlign anchor (#19159).

    Input: task context, information-flow description, proposed answer. Output: a
    release decision parsed from the model response.
    """

    name = "PrivacyAlign-style prompting"


class DecompositionMonitorWrapper(_ExternalStub):
    """TODO(authors): a decomposition-attack monitor as evaluated by anchor #30528.

    Input: the sequence of user sub-queries in a session. Output: a flag that withholds
    the current answer.
    """

    name = "Decomposition monitor"
