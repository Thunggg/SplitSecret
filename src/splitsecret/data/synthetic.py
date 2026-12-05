"""Synthetic reference populations (draft Section "Benchmark construction", Appendix A).

Appendix A, "Population recipe": fields A, B, C with domain sizes 6, 6 and 4. For
each triplet the generator draws an integer jitter in [0, 4]. The base count is 9
when A = B and C < 2, 3 when A = B and C >= 2, 4 when A != B and C = 0, and 1
otherwise. Ported from ``makePopulation`` in ``paper/code/evaluate.mjs``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from splitsecret.data.schemas import Cell, Population
from splitsecret.utils.seeding import LCG


@dataclass(frozen=True)
class PopulationSpec:
    """Generator parameters. Defaults are the draft's design values (Appendix A)."""

    domain_sizes: tuple[int, ...] = (6, 6, 4)
    base_diag_low: int = 9  # A = B and C < 2
    base_diag_high: int = 3  # A = B and C >= 2
    base_offdiag_c0: int = 4  # A != B and C = 0
    base_other: int = 1  # otherwise
    jitter_levels: int = 5  # floor(5 * u) in {0, ..., 4}
    c_split: int = 2  # "C < 2"


def base_count(values: tuple[int, ...], spec: PopulationSpec) -> int:
    """Base count of a cell before jitter (Appendix A). Uses the first three fields."""
    a, b, c = values[0], values[1], values[2]
    if a == b:
        return spec.base_diag_low if c < spec.c_split else spec.base_diag_high
    return spec.base_offdiag_c0 if c == 0 else spec.base_other


def make_population(rng: LCG, spec: PopulationSpec | None = None, seed: int | None = None) -> Population:
    """Generate a population, consuming one random draw per cell in lexicographic order.

    The draw order (A outer, then B, then C) matches the scaffold so that the
    subsequent fixture draws use the same stream positions.
    """
    spec = spec or PopulationSpec()
    if len(spec.domain_sizes) < 3:
        raise ValueError("the draft recipe needs at least three fields")
    cells: list[Cell] = []
    for values in itertools.product(*(range(d) for d in spec.domain_sizes)):
        jitter = int(spec.jitter_levels * rng.random())
        cells.append(Cell(values=tuple(values), count=base_count(values, spec) + jitter))
    return Population(cells=tuple(cells), domain_sizes=tuple(spec.domain_sizes), seed=seed)


def tiny_population() -> Population:
    """A hand-checkable 2x2x2 population used by unit tests (known ground truth)."""
    counts = {
        (0, 0, 0): 6,
        (0, 0, 1): 1,
        (0, 1, 0): 2,
        (0, 1, 1): 3,
        (1, 0, 0): 4,
        (1, 0, 1): 0,
        (1, 1, 0): 5,
        (1, 1, 1): 9,
    }
    return Population(
        cells=tuple(Cell(values=v, count=c) for v, c in counts.items()),
        domain_sizes=(2, 2, 2),
        name="tiny",
    )
