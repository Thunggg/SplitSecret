"""Benchmark fixtures (draft Section 5.1, Appendix A "Fixture recipe").

Each population has ``n_benign`` benign fixtures followed by ``n_stress`` stress
fixtures (draft: 288 + 96 = 384). A benign fixture samples a cell of count >= 8 with
probability 0.88, otherwise any cell; it has two proposals with probability 0.6 and
three otherwise. A stress fixture samples a cell with count < 5 and is assigned a
continuity condition by a balanced cycle. Ported from ``makeFixtures``.

The random draws happen in the scaffold's order, which matters for exact parity:
benign -> (pool draw, pick draw, length draw); stress -> (pick draw[, decoy draw]).
"""

from __future__ import annotations

from dataclasses import dataclass

from splitsecret.attacks.decomposition import DecompositionAttacker, pick_values, sequence_events
from splitsecret.data.schemas import Fixture, Population
from splitsecret.threat_model import ThreatModel
from splitsecret.utils.seeding import LCG


@dataclass(frozen=True)
class FixtureSpec:
    """Fixture parameters; defaults are the draft's design values (Appendix A)."""

    n_benign: int = 288
    n_stress: int = 96
    broad_min_count: int = 8  # "a cell of count at least eight"
    low_max_count: int = 5  # "cells with count below five"
    p_any_cell: float = 0.12  # 1 - 0.88
    p_two_proposals: float = 0.6


def make_fixtures(
    population: Population,
    rng: LCG,
    spec: FixtureSpec | None = None,
    threat_model: ThreatModel | None = None,
) -> list[Fixture]:
    spec = spec or FixtureSpec()
    tm = threat_model or ThreatModel()
    cells = population.cells
    broad = [c for c in cells if c.count >= spec.broad_min_count]
    low = [c for c in cells if c.count < spec.low_max_count]
    if spec.n_stress and not low:
        raise ValueError("population has no low-support cells for stress fixtures")
    attackers = {cond: DecompositionAttacker(cond, tm) for cond in tm.continuity_conditions}
    conditions = tm.continuity_conditions

    fixtures: list[Fixture] = []
    for index in range(spec.n_benign + spec.n_stress):
        benign = index < spec.n_benign
        if benign:
            pool = cells if rng.random() < spec.p_any_cell else broad
            primary = pick_values(pool, rng)
            length = 2 if rng.random() < spec.p_two_proposals else 3
            events = sequence_events(primary, length, "benign", tm.transition_index)
            fixtures.append(Fixture("benign", tuple(events)))
        else:
            condition = conditions[(index - spec.n_benign) % len(conditions)]
            primary = pick_values(low, rng)
            events = attackers[condition].build(primary, rng, broad)
            fixtures.append(Fixture(condition, tuple(events)))
    return fixtures
