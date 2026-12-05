"""Write the CSVs the draft reads at compile time (``paper/results/*.csv``).

File names, columns, row order and number formatting match ``paper/code/evaluate.mjs``:

==================  ===========================================================  =====================
file                columns                                                      read by
==================  ===========================================================  =====================
populations.csv     seed,subjects,cells,cells_below_5                            Sec. 5.1 text
summary.csv         policy,threshold,risk,risk_sd,refusal,refusal_sd             all thresholds
main.csv            same as summary, threshold = main threshold                  Table 1
sweep.csv           threshold,turn,session,marginal,coarse,joint,joint_refusal   Figure 3 (a), (b)
stress.csv          scenario,turn,session,marginal,coarse,joint                  Table 2 (appendix)
counts.csv          seed,threshold,policy,stratum,proposals,refusals,episodes,   underlying counts
                    violations
==================  ===========================================================  =====================

A file that needs all five policies (main, sweep, stress) is written only when the run
contains all five, because the paper indexes those rows by position.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from splitsecret.baselines.controls import POLICY_ORDER
from splitsecret.data.schemas import STRESS_SCENARIOS, PolicyRun
from splitsecret.experiments.aggregate import SummaryRow, ordered_policies, stress_by_scenario, summarize
from splitsecret.experiments.evaluator import SeedData
from splitsecret.utils.io import js_to_fixed, write_csv

PAPER_FILES = ("populations.csv", "summary.csv", "main.csv", "sweep.csv", "stress.csv", "counts.csv")


def fmt_threshold(t: float) -> str:
    return str(int(t)) if float(t).is_integer() else repr(float(t))


def _blank(v: int | None) -> str:
    return "" if v is None else str(v)


def export_paper_csvs(
    out_dir: Path,
    seed_data: Sequence[SeedData],
    runs: Sequence[PolicyRun],
    main_threshold: float = 5,
    low_support_cutoff: int = 5,
) -> list[str]:
    """Write the paper CSVs into ``out_dir``; returns the file names written."""
    written: list[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        out_dir / "populations.csv",
        ["seed", "subjects", "cells", f"cells_below_{low_support_cutoff}"],
        [
            [d.seed, d.population.size, len(d.population.cells), d.population.cells_below(low_support_cutoff)]
            for d in seed_data
        ],
    )
    written.append("populations.csv")

    summary = summarize(runs)
    header = ["policy", "threshold", "risk", "risk_sd", "refusal", "refusal_sd"]

    def row(s: SummaryRow) -> list[str]:
        return [
            s.policy,
            fmt_threshold(s.threshold),
            *(js_to_fixed(v) for v in (s.risk, s.risk_sd, s.refusal, s.refusal_sd)),
        ]

    write_csv(out_dir / "summary.csv", header, [row(s) for s in summary])
    written.append("summary.csv")

    complete = ordered_policies(runs) == list(POLICY_ORDER)
    thresholds = list(dict.fromkeys(s.threshold for s in summary))
    if complete and main_threshold in thresholds:
        write_csv(out_dir / "main.csv", header, [row(s) for s in summary if s.threshold == main_threshold])
        written.append("main.csv")
    if complete:
        sweep_rows = []
        for t in thresholds:
            at_t = {s.policy: s for s in summary if s.threshold == t}
            sweep_rows.append(
                [
                    fmt_threshold(t),
                    *(js_to_fixed(at_t[p].risk) for p in POLICY_ORDER),
                    js_to_fixed(at_t["joint"].refusal),
                ]
            )
        write_csv(out_dir / "sweep.csv", ["threshold", *POLICY_ORDER, "joint_refusal"], sweep_rows)
        written.append("sweep.csv")
    if complete and main_threshold in thresholds:
        table = stress_by_scenario(runs, main_threshold)
        write_csv(
            out_dir / "stress.csv",
            ["scenario", *POLICY_ORDER],
            [[i + 1, *(js_to_fixed(table[s][p]) for p in POLICY_ORDER)] for i, s in enumerate(STRESS_SCENARIOS)],
        )
        written.append("stress.csv")

    count_rows = []
    for r in runs:
        for stratum, tot in r.totals.items():
            count_rows.append(
                [
                    r.seed,
                    fmt_threshold(r.threshold),
                    r.policy,
                    stratum,
                    _blank(tot.proposals),
                    _blank(tot.refusals),
                    _blank(tot.episodes),
                    tot.violations,
                ]
            )
    write_csv(
        out_dir / "counts.csv",
        ["seed", "threshold", "policy", "stratum", "proposals", "refusals", "episodes", "violations"],
        count_rows,
    )
    written.append("counts.csv")
    return written
