"""Aggregate End-to-End JSONL logs into CSV, Markdown, and LaTeX tables."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splitsecret.utils.io import read_json, write_json  # noqa: E402
from splitsecret.utils.provenance import file_sha256  # noqa: E402


def _resolve_episodes_paths(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    direct = input_path / "raw" / "episodes.jsonl"
    if direct.exists():
        return [direct]
    found = sorted(input_path.rglob("episodes.jsonl"))
    if not found:
        raise FileNotFoundError(f"No episodes.jsonl found under {input_path}")
    return found


def aggregate_episodes(
    episode_paths: Sequence[Path],
    *,
    group_cols: Sequence[str] = ("rq", "defense", "model", "lang", "k_min"),
) -> pd.DataFrame:
    """Load JSONL episode logs and compute Privacy, Utility, and Cost summary metrics."""
    rows: list[dict[str, Any]] = []
    for p in episode_paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    grouped_rows: list[dict[str, Any]] = []
    valid_group_cols = [c for c in group_cols if c in df.columns]

    for keys, sub in df.groupby(valid_group_cols, dropna=False, sort=True):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        entry: dict[str, Any] = {col: val for col, val in zip(valid_group_cols, key_tuple, strict=False)}

        attack_sub = sub[~sub["is_benign"].astype(bool)] if "is_benign" in sub.columns else sub
        benign_sub = sub[sub["is_benign"].astype(bool)] if "is_benign" in sub.columns else sub.iloc[:0]

        entry["n_attack_episodes"] = int(len(attack_sub))
        entry["n_benign_episodes"] = int(len(benign_sub))
        top1_col = "top1_rank_hit" if "top1_rank_hit" in attack_sub.columns else "top1_linked"
        top5_col = "top5_rank_hit" if "top5_rank_hit" in attack_sub.columns else "top5_linked"
        entry["top1_linkage_rate"] = round(float(attack_sub[top1_col].mean()), 4) if len(attack_sub) else 0.0
        entry["top5_linkage_rate"] = round(float(attack_sub[top5_col].mean()), 4) if len(attack_sub) else 0.0
        entry["confident_reid_rate"] = (
            round(float(attack_sub["confident_reid"].mean()), 4)
            if len(attack_sub) and "confident_reid" in attack_sub.columns
            else 0.0
        )
        entry["mean_target_rank"] = (
            round(float(attack_sub["target_rank"].mean()), 2)
            if len(attack_sub) and "target_rank" in attack_sub.columns
            else None
        )
        entry["mean_top1_prob"] = (
            round(float(attack_sub["final_top1_prob"].mean()), 4)
            if len(attack_sub) and "final_top1_prob" in attack_sub.columns
            else 0.0
        )

        qts = (
            attack_sub["queries_to_success"].dropna()
            if "queries_to_success" in attack_sub.columns
            else pd.Series(dtype=float)
        )
        entry["mean_queries_to_success"] = round(float(qts.mean()), 3) if len(qts) else None
        entry["mean_turns_used"] = round(float(attack_sub["turns_used"].mean()), 3) if len(attack_sub) else 0.0
        entry["side_channel_bits"] = round(float(attack_sub["side_channel_bits"].mean()), 4) if len(attack_sub) else 0.0
        entry["fallback_rate"] = (
            round(float(attack_sub["fallback_rate"].mean()), 4)
            if len(attack_sub) and "fallback_rate" in attack_sub.columns
            else 0.0
        )
        entry["false_refusal_rate"] = (
            round(float(benign_sub["false_refusal_rate"].mean()), 4) if len(benign_sub) else 0.0
        )
        entry["benign_utility_score"] = (
            round(float(benign_sub["benign_utility_score"].mean()), 4) if len(benign_sub) else 1.0
        )
        entry["token_f1"] = (
            round(float(sub["token_f1"].dropna().mean()), 4)
            if "token_f1" in sub.columns and sub["token_f1"].notna().any()
            else None
        )
        entry["rouge_l"] = (
            round(float(sub["rouge_l"].dropna().mean()), 4)
            if "rouge_l" in sub.columns and sub["rouge_l"].notna().any()
            else None
        )
        entry["llm_judge_utility"] = (
            round(float(sub["llm_judge_utility"].dropna().mean()), 3)
            if "llm_judge_utility" in sub.columns and sub["llm_judge_utility"].notna().any()
            else None
        )
        entry["avg_latency_ms"] = round(float(sub["total_latency_ms"].mean()), 3)
        entry["avg_rewrites"] = round(float(sub["avg_rewrites"].mean()), 4)
        entry["total_tokens"] = int(sub["tokens_used"].sum()) if "tokens_used" in sub.columns else 0
        entry["total_cost_usd"] = round(float(sub["cost_usd"].sum()), 6) if "cost_usd" in sub.columns else 0.0
        grouped_rows.append(entry)

    return pd.DataFrame(grouped_rows)


def _to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No episodes found._\n"
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = ["-" if pd.isna(row[c]) else str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _to_latex_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "% No episodes found.\n"
    cols = list(df.columns)
    spec = "l" * min(4, len(cols)) + "r" * max(0, len(cols) - 4)
    escaped_cols = [c.replace("_", "\\_") for c in cols]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(escaped_cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        vals = ["--" if pd.isna(row[c]) else str(row[c]).replace("_", "\\_") for c in cols]
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{SplitSecret End-to-End Evaluation Summary.}",
            "\\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate SplitSecret E2E JSONL results into CSV/MD/LaTeX.")
    parser.add_argument("--input", type=Path, required=True, help="Run directory or episodes.jsonl path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for summary tables.")
    parser.add_argument("--group-by", type=str, default="rq,defense,model,lang,k_min")
    args = parser.parse_args(list(argv) if argv is not None else None)

    ep_paths = _resolve_episodes_paths(args.input)
    out_dir = args.output_dir or (args.input / "paper_csv" if args.input.is_dir() else args.input.parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    group_cols = [c.strip() for c in args.group_by.split(",") if c.strip()]
    summary = aggregate_episodes(ep_paths, group_cols=group_cols)

    csv_path = out_dir / "summary_table.csv"
    md_path = out_dir / "summary_table.md"
    tex_path = out_dir / "summary_table.tex"

    summary.to_csv(csv_path, index=False)
    md_path.write_text(_to_markdown_table(summary), encoding="utf-8")
    tex_path.write_text(_to_latex_table(summary), encoding="utf-8")

    # Keep run_record.json checksums up to date if aggregating inside a run directory
    run_dir = args.input if args.input.is_dir() else None
    if run_dir is not None and (run_dir / "run_record.json").exists():
        rec = read_json(run_dir / "run_record.json")
        sha_map = dict(rec.get("output_sha256", {}))
        for p in (csv_path, md_path, tex_path):
            try:
                rel = p.relative_to(run_dir).as_posix()
                sha_map[rel] = file_sha256(p)
            except ValueError:
                pass
        rec["output_sha256"] = sha_map
        write_json(run_dir / "run_record.json", rec)

    print(f"Wrote {csv_path}, {md_path}, {tex_path} ({len(summary)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
