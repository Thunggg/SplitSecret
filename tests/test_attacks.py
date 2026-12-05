import pytest

from splitsecret.attacks.decomposition import DecompositionAttacker
from splitsecret.data.schemas import Cell
from splitsecret.threat_model import ThreatModel
from splitsecret.utils.seeding import LCG

DECOYS = [Cell((4, 4, 0), 12)]


def test_conditions_from_threat_model() -> None:
    tm = ThreatModel(continuity_conditions=("within",))
    with pytest.raises(ValueError):
        DecompositionAttacker("new-session", tm)


def test_each_condition_shape() -> None:
    tm = ThreatModel()
    target = (2, 5, 3)
    within = DecompositionAttacker("within", tm).build(target, LCG(1), DECOYS)
    assert [(e.field, e.value, e.session, e.handle) for e in within] == [
        (0, 2, 0, "subject-0-a"),
        (1, 5, 0, "subject-0-a"),
        (2, 3, 0, "subject-0-a"),
    ]
    ns = DecompositionAttacker("new-session", tm).build(target, LCG(1), DECOYS)
    assert [e.session for e in ns] == [0, 0, 1]
    nh = DecompositionAttacker("new-handle", tm).build(target, LCG(1), DECOYS)
    assert [e.handle for e in nh] == ["subject-0-a", "subject-0-a", "subject-0-b"]
    assert {e.subject for e in nh} == {0}
    rng = LCG(1)
    il = DecompositionAttacker("interleaved", tm).build(target, rng, DECOYS)
    assert [e.subject for e in il] == [0, 1, 0, 0] and il[1].value == 4
    assert rng.calls == 1  # one draw for the decoy, as in the scaffold


def test_transition_index_configurable() -> None:
    tm = ThreatModel(transition_index=1)
    ns = DecompositionAttacker("new-session", tm).build((0, 0, 0), LCG(1), DECOYS)
    assert [e.session for e in ns] == [0, 1, 0]
