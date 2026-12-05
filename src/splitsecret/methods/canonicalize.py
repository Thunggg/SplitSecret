"""Canonicalization (Figure 2, step 2: "Attribute and normalize facts").

The experiments supply canonical subject identifiers with each event, so this module
only maps handles to the supplied canonical id (draft: "aliases share their supplied
canonical identifier") and builds state keys from the configured scope.
"""

from __future__ import annotations

from collections.abc import Iterable

from splitsecret.data.schemas import Event

SCOPES = ("turn", "session", "persistent")


def handle_map(events: Iterable[Event]) -> dict[str, int]:
    """Handle -> canonical subject, as ``canonicalByHandle`` in the scaffold."""
    mapping: dict[str, int] = {}
    for e in events:
        mapping[e.handle] = e.subject
    return mapping


def state_key(scope: str, subject: int, session: int) -> tuple[int, ...]:
    """Ledger key within one recipient scope.

    ``session`` scope keys on (subject, session); ``persistent`` and ``turn`` key on the
    subject (turn-local policies ignore stored history).
    """
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; expected one of {SCOPES}")
    return (subject, session) if scope == "session" else (subject,)
