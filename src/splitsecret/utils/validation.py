"""Config validation. Raises ``ValueError`` with a readable message on bad input."""

from __future__ import annotations

from typing import Any

from splitsecret.utils.provenance import RESULT_TYPES

POLICY_ORDER = ("turn", "session", "marginal", "coarse", "joint")


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    for section in ("run", "population", "fixtures", "evaluation"):
        if section not in config:
            raise ValueError(f"config is missing section '{section}'")
    run = config["run"]
    if run.get("result_type") not in RESULT_TYPES:
        raise ValueError(f"run.result_type must be one of {RESULT_TYPES}")
    seeds = config["evaluation"].get("seeds")
    if not seeds or not all(isinstance(s, int) for s in seeds):
        raise ValueError("evaluation.seeds must be a non-empty list of integers")
    thresholds = config["evaluation"].get("thresholds")
    if not thresholds or not all(isinstance(t, int | float) and t > 0 for t in thresholds):
        raise ValueError("evaluation.thresholds must be a non-empty list of positive numbers")
    policies = config["evaluation"].get("policies")
    if not policies or any(p not in POLICY_ORDER for p in policies):
        raise ValueError(f"evaluation.policies must be a subset of {POLICY_ORDER}")
    domains = config["population"].get("domain_sizes")
    if not domains or any(int(d) < 1 for d in domains):
        raise ValueError("population.domain_sizes must be positive integers")
    fx = config["fixtures"]
    if int(fx.get("n_benign", -1)) < 0 or int(fx.get("n_stress", -1)) < 0:
        raise ValueError("fixtures.n_benign and fixtures.n_stress must be >= 0")
    for key in ("p_any_cell", "p_two_proposals"):
        p = float(fx.get(key, -1))
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"fixtures.{key} must be in [0, 1]")
    return config
