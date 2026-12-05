"""Markdown reports generated from a run's ``paper_csv`` files. No numbers are typed in."""

from __future__ import annotations

from pathlib import Path

from splitsecret.utils.io import read_csv
from splitsecret.utils.provenance import SYNTHETIC_LABEL

RQ_FOCUS = {
    "rq1": (
        "RQ1: Isolated release",
        ["turn"],
        "How often do independent release decisions violate the cumulative floor?",
    ),
    "rq2": (
        "RQ2: Exact, marginal and coarse counts",
        ["marginal", "coarse", "joint"],
        "Does exact persistent state avoid violations with < 5% false refusals; how do estimator and threshold matter?",
    ),
    "rq3": (
        "RQ3: State continuity",
        ["session", "joint"],
        "Does the result persist across sessions, handles and interleaving?",
    ),
}
SCENARIO_NAMES = {"1": "Within session", "2": "Session change", "3": "New handle", "4": "Interleaving"}


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def write_rq_report(run_dir: Path, rq: str, result_type: str) -> Path:
    title, policies, question = RQ_FOCUS[rq]
    csv_dir = run_dir / "paper_csv"
    lines = [f"# {title}", ""]
    if result_type == "synthetic_smoke_test":
        lines += [f"**{SYNTHETIC_LABEL}**", ""]
    lines += [question, "", "Rates are percentages; mean and sample SD over seeds.", ""]
    summary = [r for r in read_csv(csv_dir / "summary.csv") if r["policy"] in policies]
    lines.append(
        _table(
            ["policy", "threshold", "stress violation", "sd", "benign refusal", "sd"],
            [[r["policy"], r["threshold"], r["risk"], r["risk_sd"], r["refusal"], r["refusal_sd"]] for r in summary],
        )
    )
    stress_path = csv_dir / "stress.csv"
    if rq == "rq3" and stress_path.exists():
        rows = read_csv(stress_path)
        cols = ["turn", "session", "marginal", "coarse", "joint"]
        lines += ["", "Stress violations by continuity condition (main threshold):", ""]
        lines.append(
            _table(
                ["condition", *cols],
                [[SCENARIO_NAMES.get(r["scenario"], r["scenario"]), *(r[c] for c in cols)] for r in rows],
            )
        )
    path = run_dir / f"{rq}_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
