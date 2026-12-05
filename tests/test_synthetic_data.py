from pathlib import Path

from splitsecret.data.adapters import FixtureJSONLAdapter, ReferenceTableCSVAdapter
from splitsecret.data.fixtures import FixtureSpec, make_fixtures
from splitsecret.data.splits import scenario_counts
from splitsecret.data.synthetic import PopulationSpec, base_count, make_population
from splitsecret.utils.io import write_csv
from splitsecret.utils.seeding import LCG


def test_lcg_matches_reference_stream() -> None:
    # Hand computation: state1 = (1664525*1 + 1013904223) mod 2^32 = 1015568748.
    rng = LCG(1)
    assert rng.random() == 1015568748 / 2**32
    # Wraparound is modulo 2^32.
    rng = LCG(2**32 - 1)
    assert rng.state == 2**32 - 1
    assert 0.0 <= rng.random() < 1.0


def test_base_counts_follow_appendix_recipe() -> None:
    spec = PopulationSpec()
    assert base_count((1, 1, 0), spec) == 9
    assert base_count((1, 1, 3), spec) == 3
    assert base_count((1, 2, 0), spec) == 4
    assert base_count((1, 2, 1), spec) == 1


def test_population_has_all_cells_and_bounded_counts() -> None:
    pop = make_population(LCG(17))
    assert len(pop.cells) == 6 * 6 * 4
    spec = PopulationSpec()
    for c in pop.cells:
        jitter = c.count - base_count(c.values, spec)
        assert 0 <= jitter <= 4
        assert c.count > 0  # "All 144 combinations have positive counts"


def test_fixture_composition_and_ground_truth() -> None:
    rng = LCG(5)
    pop = make_population(rng)
    fixtures = make_fixtures(pop, rng, FixtureSpec(n_benign=40, n_stress=20))
    counts = scenario_counts(fixtures)
    assert counts == {"benign": 40, "within": 5, "new-session": 5, "new-handle": 5, "interleaved": 5}
    lookup = {c.values: c.count for c in pop.cells}
    for fx in fixtures:
        primary = [e for e in fx.events if e.subject == 0]
        if fx.is_benign:
            assert len(primary) in (2, 3)
        else:
            assert len(primary) == 3
            target = tuple(e.value for e in primary)
            assert lookup[target] < 5  # stress cells have support below five
    inter = [f for f in fixtures if f.scenario == "interleaved"][0]
    assert inter.events[1].subject == 1
    ns = [f for f in fixtures if f.scenario == "new-session"][0]
    assert [e.session for e in ns.events] == [0, 0, 1]
    nh = [f for f in fixtures if f.scenario == "new-handle"][0]
    assert nh.events[2].handle != nh.events[0].handle and nh.events[2].subject == nh.events[0].subject


def test_adapters_roundtrip(tmp_path: Path) -> None:
    write_csv(tmp_path / "reference_table.csv", ["A", "B", "C", "count"], [[0, 0, 0, 5], [1, 1, 1, 2]])
    pop = ReferenceTableCSVAdapter(tmp_path, domain_sizes=(2, 2, 2)).load()
    assert pop.size == 7
    rng = LCG(3)
    fixtures = make_fixtures(make_population(rng), rng, FixtureSpec(n_benign=4, n_stress=4))
    FixtureJSONLAdapter.dump(fixtures, tmp_path / "episodes.jsonl")
    assert FixtureJSONLAdapter(tmp_path).load() == fixtures
