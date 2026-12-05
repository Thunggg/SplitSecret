"""The draft's five controls (Section 5.2, "Controls and outcome definitions").

All are configurations of :class:`~splitsecret.methods.ledger.Ledger` and see the same
eligible proposals and reference population at a seed:

=========  ===========  =========  ===========================================
name       scope        estimator  draft description
=========  ===========  =========  ===========================================
turn       turn         joint      checks each proposal with exact support alone
session    session      joint      history per canonical subject within a session
marginal   persistent   marginal   persistent state, one-way marginals (Eq. 2)
coarse     persistent   coarse     persistent state, coarsened joint cells
joint      persistent   joint      the proposed persistent exact ledger (Eq. 1)
=========  ===========  =========  ===========================================

The names are the CSV keys the paper reads (``results/*.csv``).
"""

from __future__ import annotations

from dataclasses import dataclass

from splitsecret.methods.ledger import Ledger
from splitsecret.methods.support import SupportCounter


@dataclass(frozen=True)
class ControlSpec:
    name: str
    scope: str
    estimator: str
    label: str


CONTROLS: dict[str, ControlSpec] = {
    "turn": ControlSpec("turn", "turn", "joint", "Turn-local"),
    "session": ControlSpec("session", "session", "joint", "Session-local"),
    "marginal": ControlSpec("marginal", "persistent", "marginal", "Marginals"),
    "coarse": ControlSpec("coarse", "persistent", "coarse", "Coarse joint"),
    "joint": ControlSpec("joint", "persistent", "joint", "Persistent exact"),
}
POLICY_ORDER: tuple[str, ...] = tuple(CONTROLS)


def make_policy(name: str, counter: SupportCounter, tau: float) -> Ledger:
    if name not in CONTROLS:
        raise ValueError(f"unknown policy {name!r}; expected one of {POLICY_ORDER}")
    spec = CONTROLS[name]
    return Ledger(counter=counter, tau=tau, scope=spec.scope, estimator=spec.estimator)
