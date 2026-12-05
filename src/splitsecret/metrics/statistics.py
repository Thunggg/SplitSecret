"""Seed aggregation (draft Section 5.2: "We compute rates per seed and summarize the five
seed rates with their unweighted mean and sample standard deviation").

The draft reports differences descriptively and makes no significance claim, so no
test is applied by default. :func:`t_interval` is provided for authors who want one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Unweighted mean and sample SD (``n - 1`` denominator), as the scaffold's ``summarize``.

    The sums run left to right from 0 so results match the scaffold bit for bit.
    Returns ``(nan, nan)`` for no values and ``(mean, nan)`` for one value.
    """
    n = len(values)
    if n == 0:
        return math.nan, math.nan
    total = 0.0
    for v in values:
        total = total + v
    mean = total / n
    if n < 2:
        return mean, math.nan
    sq = 0.0
    for v in values:
        sq = sq + (v - mean) ** 2
    return mean, math.sqrt(sq / (n - 1))


def t_interval(values: Sequence[float], confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided Student-t interval for the mean across seeds (optional; not in the draft)."""
    from scipy import stats  # optional dependency

    mean, sd = mean_sd(values)
    n = len(values)
    if n < 2 or math.isnan(sd):
        return math.nan, math.nan
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1)) * sd / math.sqrt(n)
    return mean - half, mean + half
