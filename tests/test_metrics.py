import math

import pytest

from splitsecret.metrics.metrics import episode_violation, false_refusal_rate, rate_percent, violation_rate
from splitsecret.metrics.statistics import mean_sd, t_interval
from splitsecret.utils.io import js_to_fixed


def test_violation_rate_hand_case() -> None:
    assert violation_rate([True, False, False, True]) == 50.0
    assert math.isnan(violation_rate([]))


def test_frr_hand_case() -> None:
    assert false_refusal_rate([False] * 7 + [True]) == 12.5
    assert math.isnan(false_refusal_rate([]))


def test_episode_violation() -> None:
    assert episode_violation([30, 12, 4], tau=5)
    assert not episode_violation([30, 12, 5], tau=5)  # support equal to tau is allowed
    assert not episode_violation([], tau=5)


def test_rate_percent_bounds() -> None:
    assert rate_percent(1, 96) == 100 * 1 / 96
    with pytest.raises(ValueError):
        rate_percent(5, 4)


def test_mean_sd_sample_sd() -> None:
    mean, sd = mean_sd([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    assert mean == 5.0
    assert math.isclose(sd, math.sqrt(32 / 7))
    assert math.isnan(mean_sd([])[0])
    m, s = mean_sd([3.0])
    assert m == 3.0 and math.isnan(s)
    assert mean_sd([1.0, 1.0]) == (1.0, 0.0)  # ties


def test_t_interval_contains_mean() -> None:
    pytest.importorskip("scipy")
    lo, hi = t_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lo < 3.0 < hi


def test_js_to_fixed_matches_javascript_rounding() -> None:
    assert js_to_fixed(100.0) == "100.000"
    assert js_to_fixed(0.0625) == "0.063"  # JS rounds exact ties up; Python format gives 0.062
    assert js_to_fixed(1.0005) == "1.000"  # 1.0005 is stored slightly below the tie
    assert js_to_fixed(8.541666666666666) == "8.542"
    assert js_to_fixed(float("nan")) == "NaN"
