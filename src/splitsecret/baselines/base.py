"""Release-policy interface shared by the ledger, the draft's controls and dummies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Protocol

from splitsecret.data.schemas import Predicate


class ReleasePolicy(Protocol):
    """Decides whether one eligible proposal is published (True) or withheld (False)."""

    def decide(self, recipient: str, session: int, predicates: Mapping[int, Iterable[Predicate]]) -> bool: ...

    def reset(self) -> None: ...
