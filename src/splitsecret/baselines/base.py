"""Release-policy interface shared by the ledger, the draft's controls and dummies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from splitsecret.data.schemas import Predicate, ReleaseDecision


class ReleasePolicy(Protocol):
    """Decides whether one eligible proposal is published (True) or withheld (False)."""

    def decide(self, recipient: str, session: int, predicates: Mapping[int, Iterable[Predicate]]) -> bool: ...

    def reset(self) -> None: ...


class EndToEndDefensePolicy(Protocol):
    """End-to-end defense policy returning a full :class:`ReleaseDecision`."""

    def handle_query(
        self,
        recipient: str,
        session: int,
        query_text: str,
        *,
        subject_ids: Iterable[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReleaseDecision: ...

    def reset(self) -> None: ...
