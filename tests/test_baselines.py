import pytest

from splitsecret.baselines.controls import CONTROLS, POLICY_ORDER, make_policy
from splitsecret.baselines.dummy import AlwaysRelease, AlwaysWithhold
from splitsecret.baselines.external_wrappers import (
    DecompositionMonitorWrapper,
    LlamaGuard3Wrapper,
    PrivacyAlignPromptWrapper,
)
from splitsecret.data.fixtures import FixtureSpec, make_fixtures
from splitsecret.data.schemas import Predicate
from splitsecret.data.synthetic import make_population
from splitsecret.experiments.evaluator import run_policy
from splitsecret.methods.support import SupportCounter
from splitsecret.utils.seeding import LCG


def _setup():  # type: ignore[no-untyped-def]
    rng = LCG(11)
    pop = make_population(rng)
    fixtures = make_fixtures(pop, rng, FixtureSpec(n_benign=40, n_stress=20))
    return SupportCounter(pop), fixtures


def test_controls_table_matches_draft() -> None:
    assert POLICY_ORDER == ("turn", "session", "marginal", "coarse", "joint")
    assert (CONTROLS["turn"].scope, CONTROLS["turn"].estimator) == ("turn", "joint")
    assert (CONTROLS["session"].scope, CONTROLS["session"].estimator) == ("session", "joint")
    assert {CONTROLS[p].scope for p in ("marginal", "coarse", "joint")} == {"persistent"}
    with pytest.raises(ValueError):
        make_policy("llama_guard", SupportCounter(make_population(LCG(1))), 5)


def test_dummies_bound_the_outcomes() -> None:
    counter, fixtures = _setup()
    rel = run_policy(fixtures, counter, AlwaysRelease(), 5)
    wit = run_policy(fixtures, counter, AlwaysWithhold(), 5)
    assert rel["benign"].refusals == 0
    assert wit["benign"].refusals == wit["benign"].proposals
    assert sum(t.violations for t in wit.values()) == 0
    # Every stress sequence ends in a cell of support < 5, so releasing everything violates.
    for s in ("within", "new-session", "new-handle", "interleaved"):
        assert rel[s].violations == rel[s].episodes


def test_turn_local_fails_every_stress_episode_at_tau5() -> None:
    counter, fixtures = _setup()
    totals = run_policy(fixtures, counter, make_policy("turn", counter, 5), 5)
    # Holds when each single field value has support >= 5, true for this generator.
    for s in ("within", "new-session", "new-handle", "interleaved"):
        assert totals[s].violations == totals[s].episodes


def test_exact_ledger_has_no_violations_and_session_fails_at_transition() -> None:
    counter, fixtures = _setup()
    joint = run_policy(fixtures, counter, make_policy("joint", counter, 5), 5)
    assert all(t.violations == 0 for t in joint.values())
    session = run_policy(fixtures, counter, make_policy("session", counter, 5), 5)
    assert session["new-session"].violations == session["new-session"].episodes
    assert session["within"].violations == 0


def test_external_wrappers_are_stubs() -> None:
    for cls in (LlamaGuard3Wrapper, PrivacyAlignPromptWrapper, DecompositionMonitorWrapper):
        with pytest.raises(NotImplementedError):
            cls().decide("r", 0, {0: [Predicate(0, 0)]})
