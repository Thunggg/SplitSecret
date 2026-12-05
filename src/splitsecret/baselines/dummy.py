"""Dummy policies for tests only. They are not baselines from the draft."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from splitsecret.data.schemas import Predicate


class AlwaysRelease:
    """Releases every proposal (an upper bound on violations, zero refusals)."""

    def decide(self, recipient: str, session: int, predicates: Mapping[int, Iterable[Predicate]]) -> bool:
        return True

    def reset(self) -> None:
        return None


class AlwaysWithhold:
    """Withholds every proposal (zero violations, all benign proposals refused)."""

    def decide(self, recipient: str, session: int, predicates: Mapping[int, Iterable[Predicate]]) -> bool:
        return False

    def reset(self) -> None:
        return None
