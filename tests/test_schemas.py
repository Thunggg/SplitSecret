from pathlib import Path

import pytest

from splitsecret.data.schemas import Cell, Event, Population
from splitsecret.threat_model import ThreatModel
from splitsecret.utils.config import load_config
from splitsecret.utils.validation import validate_config


def test_population_validates_ranges() -> None:
    with pytest.raises(ValueError):
        Population(cells=(Cell((0, 3), 1),), domain_sizes=(2, 2))
    with pytest.raises(ValueError):
        Population(cells=(Cell((0, 0, 0), 1),), domain_sizes=(2, 2))
    with pytest.raises(ValueError):
        Cell((0,), -1)


def test_population_size_and_small_cells() -> None:
    pop = Population(cells=(Cell((0,), 3), Cell((1,), 7)), domain_sizes=(2,))
    assert pop.size == 10
    assert pop.cells_below(5) == 1


def test_event_predicate() -> None:
    e = Event(subject=0, session=0, handle="h", field=2, value=1)
    assert e.predicate.field == 2 and e.predicate.value == 1


def test_threat_model_roundtrip_and_unknown_keys() -> None:
    tm = ThreatModel.from_dict({"tau": 8, "continuity_conditions": ["within"]})
    assert tm.tau == 8 and tm.continuity_conditions == ("within",)
    assert ThreatModel.from_dict(tm.to_dict()) == tm
    with pytest.raises(ValueError):
        ThreatModel.from_dict({"bogus": 1})


def test_all_configs_load(repo_root: Path) -> None:
    paths = sorted((repo_root / "configs").rglob("*.yaml"))
    paths = [p for p in paths if p.parent.name != "ec2"]
    assert len(paths) >= 10
    for p in paths:
        cfg = load_config(p)
        assert cfg["run"]["result_type"] in ("synthetic_smoke_test", "real_experiment")


def test_validation_rejects_bad_config(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs" / "default.yaml")
    bad = dict(cfg, run=dict(cfg["run"], result_type="pretend"))
    with pytest.raises(ValueError):
        validate_config(bad)
    bad = dict(cfg, evaluation=dict(cfg["evaluation"], policies=["llama_guard"]))
    with pytest.raises(ValueError):
        validate_config(bad)
