"""Reference support and its estimators (draft Section 4, "Support and release", "Count variants").

* :func:`joint_support`      Equation 1, ``n_P(H)``: records satisfying every predicate.
* :func:`marginal_estimate`  Equation 2, ``n_ind(H) = |P| prod_h p_P(h)``.
* :func:`coarse_support`     joint count after mapping two fields to adjacent two-category
                             bins in the count query only (public predicates keep fine values).

Facts are a :data:`~splitsecret.data.schemas.FactVector` (one slot per field, ``None``
for undisclosed), the scaffold's representation. Grouped cells give the weighted
``O(C d)`` scan described under "Computational cost"; :class:`SupportCounter` caches
repeated conjunctions under an unchanged table.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from splitsecret.data.schemas import FactVector, Population

ESTIMATORS = ("joint", "marginal", "coarse")


def empty_facts(n_fields: int) -> FactVector:
    return (None,) * n_fields


def _matches(facts: FactVector, cell_values: Sequence[int], coarse_fields: frozenset[int], bin_width: int) -> bool:
    for f, value in enumerate(facts):
        if value is None:
            continue
        if f in coarse_fields:
            if value // bin_width != cell_values[f] // bin_width:
                return False
        elif value != cell_values[f]:
            return False
    return True


def joint_support(population: Population, facts: FactVector) -> int:
    """Equation 1: ``n_P(H) = sum_{z in P} 1{z satisfies every h in H}``.

    The empty conjunction has support ``|P|`` (draft, "Conditional invariant").
    """
    _check_arity(population, facts)
    return sum(c.count for c in population.cells if _matches(facts, c.values, frozenset(), 1))


def one_way_frequency(population: Population, field_index: int, value: int) -> float:
    """``p_P(h) = n_P({h}) / |P|`` for ``h = (field == value)``. Returns 0.0 for empty P."""
    size = population.size
    if size == 0:
        return 0.0
    facts = list(empty_facts(population.n_fields))
    facts[field_index] = value
    return joint_support(population, tuple(facts)) / size


def marginal_estimate(population: Population, facts: FactVector) -> float:
    """Equation 2: ``n_ind(H) = |P| * prod_{h in H} p_P(h)``.

    Evaluated left to right as ``product = product * n_P({h}) / |P|`` starting from
    ``|P|``, the scaffold's order, so results are bit-identical. Defined only for
    conjunctions with at most one value per field, which the FactVector enforces.
    """
    _check_arity(population, facts)
    size = population.size
    product: float = size
    for f, value in enumerate(facts):
        if value is None:
            continue
        single = list(empty_facts(population.n_fields))
        single[f] = value
        product = product * joint_support(population, tuple(single)) / size if size else 0.0
    return product


def coarse_support(
    population: Population,
    facts: FactVector,
    coarse_fields: Sequence[int] = (0, 1),
    bin_width: int = 2,
) -> int:
    """Joint count where ``coarse_fields`` match on ``value // bin_width``.

    Draft: "replacing fine categories with adjacent two-category bins on two fields".
    Because every fine match is also a coarse match, this is an upper bound on
    :func:`joint_support` (tested).
    """
    _check_arity(population, facts)
    if bin_width < 1:
        raise ValueError("bin_width must be >= 1")
    cf = frozenset(coarse_fields)
    return sum(c.count for c in population.cells if _matches(facts, c.values, cf, bin_width))


def _check_arity(population: Population, facts: FactVector) -> None:
    if len(facts) != population.n_fields:
        raise ValueError(f"facts have {len(facts)} slots, population has {population.n_fields} fields")


@dataclass
class SupportCounter:
    """Cached support oracle for one fixed population (scaffold ``makeCounter``)."""

    population: Population
    coarse_fields: tuple[int, ...] = (0, 1)
    bin_width: int = 2
    _cache: dict[tuple[str, FactVector], float] = field(default_factory=dict, repr=False)

    @property
    def size(self) -> int:
        return self.population.size

    def count(self, facts: FactVector, estimator: str = "joint") -> float:
        key = (estimator, tuple(facts))
        if key in self._cache:
            return self._cache[key]
        if estimator == "joint":
            value: float = joint_support(self.population, facts)
        elif estimator == "marginal":
            value = marginal_estimate(self.population, facts)
        elif estimator == "coarse":
            value = coarse_support(self.population, facts, self.coarse_fields, self.bin_width)
        else:
            raise ValueError(f"unknown estimator {estimator!r}; expected one of {ESTIMATORS}")
        self._cache[key] = value
        return value
