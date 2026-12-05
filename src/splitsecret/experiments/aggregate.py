"""Seed-level rates and summaries (draft Section 5.2; scaffold summary block)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from splitsecret.baselines.controls import POLICY_ORDER
from splitsecret.data.schemas import STRESS_SCENARIOS, PolicyRun
from splitsecret.metrics.metrics import rate_percent
from splitsecret.metrics.statistics import mean_sd


@dataclass(frozen=True)
class SummaryRow:
    policy: str
    threshold: float
    risk: float
    risk_sd: float
    refusal: float
    refusal_sd: float


def stress_rate(run: PolicyRun) -> float:
    """Percentage of stress episodes with a violation for one run (all four conditions)."""
    violations = sum(run.totals[s].violations for s in STRESS_SCENARIOS)
    episodes = sum(run.totals[s].episodes or 0 for s in STRESS_SCENARIOS)
    return rate_percent(violations, episodes)


def refusal_rate(run: PolicyRun) -> float:
    benign = run.totals["benign"]
    return rate_percent(benign.refusals or 0, benign.proposals or 0)


def scenario_rate(run: PolicyRun, scenario: str) -> float:
    t = run.totals[scenario]
    return rate_percent(t.violations, t.episodes or 0)


def ordered_policies(runs: Sequence[PolicyRun]) -> list[str]:
    present = {r.policy for r in runs}
    return [p for p in POLICY_ORDER if p in present]


def ordered_thresholds(runs: Sequence[PolicyRun]) -> list[float]:
    seen: list[float] = []
    for r in runs:
        if r.threshold not in seen:
            seen.append(r.threshold)
    return seen


def summarize(runs: Sequence[PolicyRun]) -> list[SummaryRow]:
    rows = []
    for threshold in ordered_thresholds(runs):
        for policy in ordered_policies(runs):
            subset = [r for r in runs if r.threshold == threshold and r.policy == policy]
            if not subset:
                continue
            risk, risk_sd = mean_sd([stress_rate(r) for r in subset])
            refusal, refusal_sd = mean_sd([refusal_rate(r) for r in subset])
            rows.append(SummaryRow(policy, threshold, risk, risk_sd, refusal, refusal_sd))
    return rows


def stress_by_scenario(runs: Sequence[PolicyRun], threshold: float) -> dict[str, dict[str, float]]:
    """Mean violation percentage per continuity condition and policy (Table 2)."""
    out: dict[str, dict[str, float]] = {}
    for scenario in STRESS_SCENARIOS:
        out[scenario] = {}
        for policy in ordered_policies(runs):
            subset = [r for r in runs if r.threshold == threshold and r.policy == policy]
            if subset:
                out[scenario][policy] = mean_sd([scenario_rate(r, scenario) for r in subset])[0]
    return out
