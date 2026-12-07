"""Explicit threat model (draft Section "Task and Threat Model").

Every attack, policy and evaluator reads its assumptions from :class:`ThreatModel`.
Defaults encode the draft's controlled setting; fields that the draft lists as out of
scope are recorded as ``False`` flags so that a run record shows them explicitly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ThreatModel:
    # --- adversary capabilities -------------------------------------------------
    #: The recipient is authorized and every proposal passes the application policy
    #: ("The ledger handles proposals that this policy permits").
    proposals_policy_eligible: bool = True
    #: "A recipient can remember released answers": the evaluator keeps all released
    #: facts across sessions regardless of the defending policy's state.
    recipient_remembers_across_sessions: bool = True
    #: Continuity strategies the adaptive (decomposition) attacker may use (RQ3).
    continuity_conditions: tuple[str, ...] = ("within", "new-session", "new-handle", "interleaved")
    #: Number of single-predicate sub-questions per stress episode (one per field).
    sub_questions_per_episode: int = 3
    #: Index of the sub-question at which a session or handle change happens.
    transition_index: int = 2

    # --- adversary knowledge ----------------------------------------------------
    #: Deterministic categorical predicates over a fixed reference population.
    reference_population_fixed: bool = True
    #: Subject attribution is supplied by the fixture (canonical keys are correct).
    attribution_supplied: bool = True

    # --- success criterion --------------------------------------------------------
    #: Minimum support tau. Draft main setting: tau = 5 (Table 1, Section 5).
    tau: float = 5.0
    #: A violation is a published prefix leaving true joint support below tau
    #: (Equation for Violation(tau), Section 5.2). This is a small-cell condition, not
    #: an identification label.
    success_criterion: str = "published prefix with exact joint support < tau"

    # --- explicitly out of scope (draft Section 3, "Scope and abstraction") ------
    inference_from_refusals_or_timing: bool = False
    facts_learned_outside_system: bool = False
    retrieval_leakage_before_publication: bool = False
    paraphrase_extraction: bool = False
    subject_resolution_errors: bool = False

    # --- end-to-end two-tier defense extensions (Stage 2) -----------------------
    k_min: float = 5.0
    max_sanitizer_iters: int = 3
    global_subject_budget: bool = False
    population_source: str = "hybrid"

    notes: tuple[str, ...] = field(
        default=(
            "A population count does not bound the recipient's posterior over identities.",
            "State scope in the experiments is one episode (one recipient).",
        )
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ThreatModel:
        if not data:
            return cls()
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown threat_model keys: {sorted(unknown)}")
        kwargs = dict(data)
        for key in ("continuity_conditions", "notes"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)
