"""Stratum helpers: benign set B and stress set S (draft Section 5.2)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from splitsecret.data.schemas import STRESS_SCENARIOS, Fixture


def benign(fixtures: Sequence[Fixture]) -> list[Fixture]:
    return [f for f in fixtures if f.is_benign]


def stress(fixtures: Sequence[Fixture]) -> list[Fixture]:
    return [f for f in fixtures if not f.is_benign]


def by_scenario(fixtures: Sequence[Fixture], scenario: str) -> list[Fixture]:
    return [f for f in fixtures if f.scenario == scenario]


def scenario_counts(fixtures: Sequence[Fixture]) -> dict[str, int]:
    counts = Counter(f.scenario for f in fixtures)
    return {s: counts.get(s, 0) for s in ("benign", *STRESS_SCENARIOS)}
