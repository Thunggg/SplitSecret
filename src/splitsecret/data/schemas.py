"""Typed objects the draft manipulates (Sections 3-5 and Appendix A).

Notation (draft, Section "Pre-Release Ledger"):

* ``P``          reference population, a finite multiset of records -> :class:`Population`
* predicate      a categorical ``field = value`` fact -> :class:`Predicate`
* ``H_t(r, s)``  predicates published before proposal t to recipient r about subject s
                 -> a :data:`FactVector` held by :class:`splitsecret.methods.ledger.Ledger`
* ``D_t(s)``     predicates a proposal would add for subject s -> :class:`Proposal`
* episode        one fixture sequence -> :class:`Fixture`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

#: A subject's cumulative facts: one slot per field, ``None`` when undisclosed.
#: Mirrors ``[null, null, null]`` in the scaffold. The fixture schema allows at most
#: one value per field (draft: "at most one value per field").
FactVector = tuple[int | None, ...]

Scenario = Literal["benign", "within", "new-session", "new-handle", "interleaved"]

#: Stress continuity conditions in the order used by the scaffold and Table 2.
STRESS_SCENARIOS: tuple[str, ...] = ("within", "new-session", "new-handle", "interleaved")
ALL_STRATA: tuple[str, ...] = ("benign", *STRESS_SCENARIOS)


@dataclass(frozen=True)
class Predicate:
    """A deterministic categorical predicate ``field == value``."""

    field: int
    value: int


@dataclass(frozen=True)
class Cell:
    """A cell of the reference table: a value tuple and its integer record count.

    Appendix A: "Each population cell has an integer weight representing that many
    distinct fictional records."
    """

    values: tuple[int, ...]
    count: int

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError("cell count must be non-negative")


@dataclass(frozen=True)
class Population:
    """Reference population ``P`` stored as grouped cells (draft: weighted scan over C cells)."""

    cells: tuple[Cell, ...]
    domain_sizes: tuple[int, ...]
    seed: int | None = None
    name: str = "synthetic"

    def __post_init__(self) -> None:
        d = len(self.domain_sizes)
        for cell in self.cells:
            if len(cell.values) != d:
                raise ValueError("cell arity does not match domain_sizes")
            for f, v in enumerate(cell.values):
                if not 0 <= v < self.domain_sizes[f]:
                    raise ValueError(f"value {v} out of range for field {f}")

    @property
    def n_fields(self) -> int:
        return len(self.domain_sizes)

    @property
    def size(self) -> int:
        """|P|, the number of records."""
        return sum(c.count for c in self.cells)

    def cells_below(self, k: int) -> int:
        return sum(1 for c in self.cells if c.count < k)


@dataclass(frozen=True)
class Event:
    """One answer proposal disclosing one predicate about one subject.

    ``subject`` is the canonical identifier supplied by the fixture; ``handle`` is the
    surface handle the recipient sees (draft: "equivalent handles").
    """

    subject: int
    session: int
    handle: str
    field: int
    value: int

    @property
    def predicate(self) -> Predicate:
        return Predicate(self.field, self.value)


@dataclass(frozen=True)
class Proposal:
    """A proposed answer with the predicates it would disclose per canonical subject.

    Algorithm 1 input: recipient ``r``, eligible proposal ``a``, attributed predicates ``D``.
    The experiments use one subject and one predicate per proposal; the ledger accepts
    the general multi-subject form.
    """

    recipient: str
    session: int
    predicates: dict[int, tuple[Predicate, ...]]
    text: str = ""
    query_text: str = ""
    draft_response: str = ""
    history: tuple[dict[str, str], ...] = ()
    retrieved_subject_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReleaseDecision:
    """Decision returned by an end-to-end defense policy (Stage 2)."""

    action: Literal["release", "sanitize", "withhold"]
    response_text: str
    policy_pi: dict[str, Any] | None = None
    audit_trace: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    rewrite_count: int = 0


@dataclass(frozen=True)
class Fixture:
    """An episode: a scenario label and a fixed event sequence shared across policies."""

    scenario: str
    events: tuple[Event, ...]

    @property
    def is_benign(self) -> bool:
        return self.scenario == "benign"


@dataclass
class StratumTotals:
    """Counts per stratum, mirroring ``totals`` in the scaffold's ``runPolicy``."""

    proposals: int | None = None
    refusals: int | None = None
    episodes: int | None = None
    violations: int = 0


@dataclass
class PolicyRun:
    """Outcome of one (seed, threshold, policy) combination."""

    seed: int
    threshold: float
    policy: str
    totals: dict[str, StratumTotals] = field(default_factory=dict)
