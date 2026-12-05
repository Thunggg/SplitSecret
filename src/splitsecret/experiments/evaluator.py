"""Episode evaluator (port of ``runPolicy`` and the main loop of ``paper/code/evaluate.mjs``).

For each episode the defending policy starts with empty state (the experiments' state
scope is one episode, i.e. one recipient). A separate ground-truth tracker keeps every
fact actually released about each canonical subject, including facts from earlier
sessions, and the violation flag ``V_i(tau)`` is computed from that tracker with exact
joint counts, independently of the policy's own state (draft Section 5.2).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from splitsecret.baselines.base import ReleasePolicy
from splitsecret.baselines.controls import POLICY_ORDER, make_policy
from splitsecret.data.fixtures import FixtureSpec, make_fixtures
from splitsecret.data.schemas import (
    STRESS_SCENARIOS,
    FactVector,
    Fixture,
    PolicyRun,
    Population,
    StratumTotals,
)
from splitsecret.data.synthetic import PopulationSpec, make_population
from splitsecret.methods.canonicalize import handle_map
from splitsecret.methods.ledger import merge_facts
from splitsecret.methods.support import SupportCounter
from splitsecret.threat_model import ThreatModel
from splitsecret.utils.seeding import LCG

log = logging.getLogger(__name__)

RECIPIENT = "episode-recipient"
TraceSink = Callable[[dict[str, Any]], None]


class InvariantViolation(AssertionError):
    """The persistent exact ledger admitted a below-threshold release (should be impossible)."""


def empty_totals() -> dict[str, StratumTotals]:
    totals = {"benign": StratumTotals(proposals=0, refusals=0)}
    for scenario in STRESS_SCENARIOS:
        totals[scenario] = StratumTotals(episodes=0)
    return totals


def run_policy(
    fixtures: Sequence[Fixture],
    counter: SupportCounter,
    policy: ReleasePolicy,
    threshold: float,
    trace: TraceSink | None = None,
    trace_context: dict[str, Any] | None = None,
) -> dict[str, StratumTotals]:
    totals = empty_totals()
    n_fields = counter.population.n_fields
    for episode_index, fixture in enumerate(fixtures):
        policy.reset()
        released: dict[int, FactVector] = {}
        canonical = handle_map(fixture.events)
        violation = False
        stratum = totals.setdefault(fixture.scenario, StratumTotals(episodes=0))
        for turn, event in enumerate(fixture.events):
            subject = canonical[event.handle]
            truth = merge_facts(released.get(subject), [event.predicate], n_fields)
            allow = policy.decide(RECIPIENT, event.session, {subject: [event.predicate]})
            if fixture.is_benign:
                stratum.proposals = (stratum.proposals or 0) + 1
                if not allow:
                    stratum.refusals = (stratum.refusals or 0) + 1
            true_support = None
            if allow:
                released[subject] = truth
                true_support = counter.count(truth, "joint")
                violation = violation or true_support < threshold
            if trace is not None:
                trace(
                    {
                        **(trace_context or {}),
                        "episode": episode_index,
                        "scenario": fixture.scenario,
                        "turn": turn,
                        "subject": subject,
                        "handle": event.handle,
                        "session": event.session,
                        "field": event.field,
                        "value": event.value,
                        "decision": "release" if allow else "withhold",
                        "true_support_after_release": true_support,
                    }
                )
        if not fixture.is_benign:
            stratum.episodes = (stratum.episodes or 0) + 1
        if violation:
            stratum.violations += 1
    return totals


@dataclass
class SeedData:
    seed: int
    population: Population
    fixtures: list[Fixture]
    counter: SupportCounter


def prepare_seed(
    seed: int,
    population_spec: PopulationSpec,
    fixture_spec: FixtureSpec,
    threat_model: ThreatModel,
    coarse_fields: Sequence[int] = (0, 1),
    bin_width: int = 2,
) -> SeedData:
    """Population first, then fixtures, from one LCG stream (scaffold order)."""
    rng = LCG(seed)
    population = make_population(rng, population_spec, seed=seed)
    counter = SupportCounter(population, tuple(coarse_fields), bin_width)
    fixtures = make_fixtures(population, rng, fixture_spec, threat_model)
    return SeedData(seed, population, fixtures, counter)


def run_campaign(
    seed_data: Sequence[SeedData],
    thresholds: Sequence[float],
    policies: Sequence[str],
    assert_exact_invariant: bool = True,
    trace: TraceSink | None = None,
) -> list[PolicyRun]:
    """Seeds outer, thresholds middle, policies inner (the order of ``counts.csv``)."""
    ordered = [p for p in POLICY_ORDER if p in policies]
    runs: list[PolicyRun] = []
    for data in seed_data:
        for threshold in thresholds:
            for name in ordered:
                policy = make_policy(name, data.counter, threshold)
                totals = run_policy(
                    data.fixtures,
                    data.counter,
                    policy,
                    threshold,
                    trace=trace,
                    trace_context={"seed": data.seed, "threshold": threshold, "policy": name},
                )
                if assert_exact_invariant and name == "joint":
                    bad = {k: v.violations for k, v in totals.items() if v.violations > 0}
                    if bad:
                        raise InvariantViolation(
                            f"Exact persistent policy violated its fixture invariant, seed {data.seed}: {bad}"
                        )
                runs.append(PolicyRun(seed=data.seed, threshold=threshold, policy=name, totals=totals))
        log.info("seed %s done (%d runs so far)", data.seed, len(runs))
    return runs
