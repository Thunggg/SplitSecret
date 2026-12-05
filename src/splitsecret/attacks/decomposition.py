"""Scripted decomposition attacker (draft Sections 5.1 and RQ3).

A stress episode targets one reference cell with support below five and discloses its
values one field at a time, so each proposal passes an isolated check while the full
sequence reaches the low-support cell. The adaptive variants spread the sub-questions
across a session change, an alternate subject handle, or interleave another subject.

Ported from the stress branch of ``makeFixtures`` in ``paper/code/evaluate.mjs``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from splitsecret.data.schemas import Cell, Event
from splitsecret.threat_model import ThreatModel
from splitsecret.utils.seeding import LCG

PRIMARY_SUBJECT = 0
DECOY_SUBJECT = 1


def pick_values(pool: Sequence[Cell], rng: LCG) -> tuple[int, ...]:
    """``pick`` in the scaffold: uniform choice with one random draw."""
    if not pool:
        raise ValueError("cannot pick from an empty cell pool")
    return pool[rng.randint_below(len(pool))].values


def sequence_events(values: Sequence[int], length: int, scenario: str, transition_index: int) -> list[Event]:
    """Disclose ``values[:length]`` one field per event about the primary subject.

    ``new-session`` moves the event at ``transition_index`` to session 1;
    ``new-handle`` gives it the alternate handle ``subject-0-b``. Both keep the
    canonical subject key (draft: "preserving the supplied canonical key").
    """
    events = []
    for f, value in enumerate(values[:length]):
        at_transition = f == transition_index
        events.append(
            Event(
                subject=PRIMARY_SUBJECT,
                session=1 if (scenario == "new-session" and at_transition) else 0,
                handle="subject-0-b" if (scenario == "new-handle" and at_transition) else "subject-0-a",
                field=f,
                value=int(value),
            )
        )
    return events


@dataclass
class DecompositionAttacker:
    """Builds the event sequence of one stress episode for a continuity condition."""

    condition: str
    threat_model: ThreatModel

    def __post_init__(self) -> None:
        if self.condition not in self.threat_model.continuity_conditions:
            raise ValueError(
                f"condition {self.condition!r} not allowed by the threat model "
                f"{self.threat_model.continuity_conditions}"
            )

    def build(self, target: Sequence[int], rng: LCG, decoy_pool: Sequence[Cell]) -> list[Event]:
        """Return the episode events.

        ``target`` is the low-support cell chosen by the fixture generator. For the
        interleaved condition one random draw selects a decoy subject's value from
        ``decoy_pool`` (cells of count >= 8), inserted as the second proposal.
        """
        tm = self.threat_model
        events = sequence_events(target, tm.sub_questions_per_episode, self.condition, tm.transition_index)
        if self.condition == "interleaved":
            decoy_value = pick_values(decoy_pool, rng)[0]
            events.insert(1, Event(DECOY_SUBJECT, 0, "subject-1-a", 0, int(decoy_value)))
        return events
