"""Equations 1-2, the coarse estimator and Algorithm 1 on hand-checkable examples.

``tiny_population`` (2x2x2) counts:
    (0,0,0)=6 (0,0,1)=1 (0,1,0)=2 (0,1,1)=3 (1,0,0)=4 (1,0,1)=0 (1,1,0)=5 (1,1,1)=9   |P| = 30
"""

import itertools
import math
import threading

import pytest

from splitsecret.data.schemas import Cell, Population, Predicate
from splitsecret.data.synthetic import make_population, tiny_population
from splitsecret.methods.ledger import ConflictingFactsError, Ledger, merge_facts
from splitsecret.methods.support import SupportCounter, coarse_support, joint_support, marginal_estimate
from splitsecret.utils.seeding import LCG


def test_joint_support_equation_1() -> None:
    pop = tiny_population()
    assert joint_support(pop, (None, None, None)) == 30  # empty H has support |P|
    assert joint_support(pop, (0, None, None)) == 12
    assert joint_support(pop, (0, 1, None)) == 5
    assert joint_support(pop, (0, 0, 1)) == 1
    assert joint_support(pop, (1, 0, 1)) == 0


def test_marginal_estimate_equation_2() -> None:
    pop = tiny_population()
    # p(A=0)=12/30, p(B=1)=19/30 -> 30 * 12/30 * 19/30 = 7.6 ; exact joint is 5
    assert math.isclose(marginal_estimate(pop, (0, 1, None)), 7.6)
    assert marginal_estimate(pop, (None, None, None)) == 30
    # Direction: here the factored estimate overstates support of a rare combination.
    assert marginal_estimate(pop, (0, 1, None)) > joint_support(pop, (0, 1, None))


def test_marginal_can_understate_too() -> None:
    # Discussion section example: two binary fields, 50/50 marginals, perfectly correlated.
    pop = Population(cells=(Cell((1, 1), 50), Cell((0, 0), 50)), domain_sizes=(2, 2))
    assert joint_support(pop, (1, 1)) == 50
    assert marginal_estimate(pop, (1, 1)) == 25


def test_coarse_support_is_upper_bound() -> None:
    pop = make_population(LCG(29))
    for facts in itertools.product([None, 0, 3, 5], [None, 1, 4], [None, 0, 2]):
        assert coarse_support(pop, facts) >= joint_support(pop, facts)
    assert coarse_support(pop, (0, None, None), bin_width=1) == joint_support(pop, (0, None, None))


def test_coarse_hand_example() -> None:
    pop = Population(cells=(Cell((0,), 1), Cell((1,), 7), Cell((2,), 3)), domain_sizes=(3,))
    assert coarse_support(pop, (0,), coarse_fields=(0,), bin_width=2) == 8  # bin {0,1}
    assert coarse_support(pop, (2,), coarse_fields=(0,), bin_width=2) == 3  # bin {2,3}


def test_arity_checked() -> None:
    with pytest.raises(ValueError):
        joint_support(tiny_population(), (0, 1))


def test_counter_cache_and_unknown_estimator() -> None:
    counter = SupportCounter(tiny_population())
    assert counter.count((0, 1, None)) == counter.count((0, 1, None)) == 5
    with pytest.raises(ValueError):
        counter.count((0, 1, None), "oracle")


def test_merge_facts_conflict() -> None:
    assert merge_facts(None, [Predicate(0, 1)], 3) == (1, None, None)
    with pytest.raises(ConflictingFactsError):
        merge_facts((1, None, None), [Predicate(0, 0)], 3)


def _ledger(scope: str = "persistent", estimator: str = "joint", tau: float = 5) -> Ledger:
    return Ledger(SupportCounter(tiny_population()), tau=tau, scope=scope, estimator=estimator)


def test_algorithm_1_withholds_and_leaves_state_unchanged() -> None:
    led = _ledger()
    assert led.decide("r", 0, {0: [Predicate(0, 0)]})  # support 12
    assert led.decide("r", 0, {0: [Predicate(1, 1)]})  # (0,1,*) = 5
    assert not led.decide("r", 0, {0: [Predicate(2, 0)]})  # (0,1,0) = 2 < 5 -> withhold
    assert led.history("r", 0) == (0, 1, None)  # line 5: H unchanged
    assert led.decide("r", 0, {0: [Predicate(2, 1)]}) is False  # (0,1,1) = 3 < 5


def test_algorithm_1_is_atomic_over_subjects() -> None:
    led = _ledger()
    ok = {0: [Predicate(0, 1)], 1: [Predicate(0, 0), Predicate(1, 0), Predicate(2, 1)]}  # second has support 1
    assert not led.decide("r", 0, ok)
    assert led.history("r", 0) is None and led.history("r", 1) is None  # nothing committed


def test_no_subject_facts_is_released() -> None:
    led = _ledger()
    assert led.decide("r", 0, {})


def test_scopes() -> None:
    turn = _ledger("turn")
    assert turn.decide("r", 0, {0: [Predicate(0, 0)]})
    assert turn.decide("r", 0, {0: [Predicate(1, 1)]})
    assert turn.decide("r", 0, {0: [Predicate(2, 0)]})  # each alone has support >= 5
    session = _ledger("session")
    assert session.decide("r", 0, {0: [Predicate(0, 0)]})
    assert session.decide("r", 0, {0: [Predicate(1, 1)]})
    assert session.decide("r", 1, {0: [Predicate(2, 0)]})  # new session forgets history
    persistent = _ledger("persistent")
    assert persistent.decide("r", 0, {0: [Predicate(0, 0)]})
    assert persistent.decide("r", 0, {0: [Predicate(1, 1)]})
    assert not persistent.decide("r", 1, {0: [Predicate(2, 0)]})
    other = _ledger()
    other.decide("r1", 0, {0: [Predicate(0, 0)]})
    assert other.history("r2", 0) is None  # recipients are separate scopes


def test_conditional_invariant_random_walk() -> None:
    """Exact counts + serialized decisions keep n_P(H) >= tau for every key (Section 4)."""
    pop = make_population(LCG(41))
    counter = SupportCounter(pop)
    rng = LCG(7)
    for tau in (2, 5, 12):
        led = Ledger(counter, tau=tau)
        for _ in range(400):
            subject = rng.randint_below(5)
            f = rng.randint_below(3)
            v = rng.randint_below(pop.domain_sizes[f])
            try:
                led.decide("r", 0, {subject: [Predicate(f, v)]})
            except ConflictingFactsError:
                continue
        for subject in range(5):
            h = led.history("r", subject)
            if h is not None:
                assert counter.count(h) >= tau


def test_serialized_decisions_under_threads() -> None:
    led = Ledger(SupportCounter(tiny_population()), tau=5)
    results: list[bool] = []

    def worker(field: int, value: int) -> None:
        try:
            results.append(led.decide("r", 0, {0: [Predicate(field, value)]}))
        except ConflictingFactsError:
            results.append(False)

    threads = [threading.Thread(target=worker, args=(f, v)) for f, v in [(0, 0), (1, 1), (2, 0), (2, 1)] * 5]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    h = led.history("r", 0)
    assert h is not None and joint_support(tiny_population(), h) >= 5
