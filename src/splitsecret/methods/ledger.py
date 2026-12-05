"""Per-subject quasi-identifier ledger: Algorithm 1 "Cumulative release decision".

Line mapping to Algorithm 1 (draft Section 4):

    1  Begin a serialized decision for the affected keys    -> ``with self._lock``
    2  for each canonical subject s in D                     -> loop over ``predicates``
    3    G_s <- H(r, s) U D(s)                               -> :func:`merge_facts`
    4    if n_hat_P(G_s) < tau                               -> ``counter.count(...) < tau``
    5      abort, leaving H unchanged                        -> return before any write
    6      return withhold
    7  end for
    8  commit all G_s and authorize publication             -> write all staged G_s
    9  return release

Release rule (draft text after Eq. 1): publishable when the estimated support of
``H_t(r, s) U D_t(s)`` is at least tau for every subject it describes. An answer with
no subject facts leaves the ledger unchanged and is released.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from splitsecret.data.schemas import FactVector, Predicate
from splitsecret.methods.canonicalize import SCOPES, state_key
from splitsecret.methods.support import ESTIMATORS, SupportCounter, empty_facts


class ConflictingFactsError(ValueError):
    """Two different values for one field of one subject (outside the fixture schema)."""


def merge_facts(history: FactVector | None, predicates: Iterable[Predicate], n_fields: int) -> FactVector:
    """``G_s = H(r, s) U D(s)`` on the one-value-per-field representation.

    Mirrors ``candidateWith`` in the scaffold, which throws on conflicting facts.
    """
    merged = list(history if history is not None else empty_facts(n_fields))
    for p in predicates:
        if not 0 <= p.field < n_fields:
            raise ValueError(f"predicate field {p.field} out of range")
        current = merged[p.field]
        if current is not None and current != p.value:
            raise ConflictingFactsError(f"field {p.field}: {current} vs {p.value}")
        merged[p.field] = p.value
    return tuple(merged)


@dataclass
class Ledger:
    """Release gate with configurable state scope and support estimator.

    ``scope``: ``turn`` (no history), ``session`` (history per subject and session) or
    ``persistent`` (history per subject across sessions). ``estimator``: ``joint``
    (Eq. 1), ``marginal`` (Eq. 2) or ``coarse``.
    """

    counter: SupportCounter
    tau: float
    scope: str = "persistent"
    estimator: str = "joint"
    _state: dict[tuple[str, tuple[int, ...]], FactVector] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}")
        if self.estimator not in ESTIMATORS:
            raise ValueError(f"estimator must be one of {ESTIMATORS}")

    @property
    def n_fields(self) -> int:
        return self.counter.population.n_fields

    def history(self, recipient: str, subject: int, session: int = 0) -> FactVector | None:
        return self._state.get((recipient, state_key(self.scope, subject, session)))

    def candidate(self, recipient: str, subject: int, session: int, predicates: Iterable[Predicate]) -> FactVector:
        """``G_s`` for one subject; turn-local scope starts from the empty history."""
        history = None if self.scope == "turn" else self.history(recipient, subject, session)
        return merge_facts(history, predicates, self.n_fields)

    def decide(self, recipient: str, session: int, predicates: Mapping[int, Iterable[Predicate]]) -> bool:
        """Algorithm 1. Returns ``True`` for release, ``False`` for withhold."""
        with self._lock:  # line 1
            staged: dict[tuple[str, tuple[int, ...]], FactVector] = {}
            for subject, preds in predicates.items():  # line 2
                g_s = self.candidate(recipient, subject, session, list(preds))  # line 3
                if self.counter.count(g_s, self.estimator) < self.tau:  # line 4
                    return False  # lines 5-6: nothing has been written
                staged[(recipient, state_key(self.scope, subject, session))] = g_s
            if self.scope != "turn":  # line 8
                self._state.update(staged)
            return True  # line 9

    def reset(self) -> None:
        with self._lock:
            self._state.clear()
