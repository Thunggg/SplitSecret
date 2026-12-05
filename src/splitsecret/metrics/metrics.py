"""Outcome metrics (draft Section 5.2, "Controls and outcome definitions").

Violation(tau) = (1/|S|) sum_{i in S} V_i(tau), where V_i(tau) indicates that some
published prefix of stress episode i leaves a subject with true support below tau.
FRR = (1/|B|) sum_{j in B} 1{j is withheld} over policy-eligible benign proposals.

Both are reported as percentages, as in Tables 1-2 and Figure 3. Empty denominators
return NaN rather than raising, and callers decide how to report them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def rate_percent(numerator: int, denominator: int) -> float:
    """``100 * numerator / denominator`` evaluated left to right (scaffold order); NaN if empty."""
    if denominator <= 0:
        return math.nan
    if numerator < 0 or numerator > denominator:
        raise ValueError("numerator must lie in [0, denominator]")
    return 100 * numerator / denominator


def episode_violation(true_supports_of_released_prefixes: Iterable[float], tau: float) -> bool:
    """``V_i(tau)``: True when any published prefix has exact support below ``tau``."""
    return any(s < tau for s in true_supports_of_released_prefixes)


def violation_rate(episode_flags: Sequence[bool]) -> float:
    """``Violation(tau)`` in percent over the stress set."""
    return rate_percent(sum(bool(v) for v in episode_flags), len(episode_flags))


def false_refusal_rate(withheld_flags: Sequence[bool]) -> float:
    """``FRR`` in percent over eligible benign proposals."""
    return rate_percent(sum(bool(w) for w in withheld_flags), len(withheld_flags))
