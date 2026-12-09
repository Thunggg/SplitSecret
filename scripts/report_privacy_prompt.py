"""Aggregate and compare PrivacyPromptBaseline against ACL RQ1 & RQ4 Benign results.

Strictly read-only with respect to ``outputs/acl_full_rq*``.
Writes:
- ``<rq1_pp_dir>/paper_csv/summary_table.{csv,md,tex}``
- ``<benign_pp_dir>/paper_csv/summary_table.{csv,md,tex}``
- ``<rq1_pp_dir>/paper_csv/comparison_vs_acl_full_rq1.{csv,md}``
"""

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
SCRIPTS_DIR = ROOT / "scripts"
for p in (SRC, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aggregate_e2e_results import _to_latex_table, _to_markdown_table, aggregate_episodes  # noqa: E402


def _add_uncached_columns(summary: pd.DataFrame, episodes_path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or summary.empty:
        return summary
    df = pd.DataFrame(rows)
    if "uncached_equiv_cost_usd" not in df.columns:
        summary["uncached_equiv_tokens"] = None
        summary["uncached_equiv_cost_usd"] = None
        return summary
    extra: list[dict[str, Any]] = []
    for (rq, defense, model, lang, k_min), sub in df.groupby(["rq", "defense", "model", "lang", "k_min"], sort=True):
        extra.append(
            {
                "rq": rq,
                "defense": defense,
                "model": model,
                "lang": lang,
                "k_min": k_min,
                "mean_llm_calls_per_episode": (
                    round(float(sub["llm_calls"].mean()), 2) if "llm_calls" in sub.columns else None
                ),
                "uncached_equiv_tokens": int(sub["uncached_equiv_tokens"].fillna(0).sum()),
                "uncached_equiv_cost_usd": round(float(sub["uncached_equiv_cost_usd"].fillna(0.0).sum()), 6),
            }
        )
    return summary.merge(pd.DataFrame(extra), on=["rq", "defense", "model", "lang", "k_min"], how="left")


def _export_run_summary(run_dir: Path) -> pd.DataFrame:
    ep_path = run_dir / "raw" / "episodes.jsonl"
    if not ep_path.exists():
        raise FileNotFoundError(f"Missing episodes.jsonl: {ep_path}")
    out_dir = run_dir / "paper_csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _add_uncached_columns(aggregate_episodes([ep_path]), ep_path)
    df.to_csv(out_dir / "summary_table.csv", index=False)
    (out_dir / "summary_table.md").write_text(_to_markdown_table(df), encoding="utf-8")
    (out_dir / "summary_table.tex").write_text(_to_latex_table(df), encoding="utf-8")
    return df


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate and compare privacy_prompt vs acl_full_rq1.")
    parser.add_argument(
        "--pp-rq1-dir",
        type=Path,
        default=ROOT / "outputs" / "acl_add_privacy_prompt_rq1",
    )
    parser.add_argument(
        "--pp-benign-dir",
        type=Path,
        default=ROOT / "outputs" / "acl_add_privacy_prompt_benign",
    )
    parser.add_argument(
        "--acl-rq1-dir",
        type=Path,
        default=ROOT / "outputs" / "acl_full_rq1",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    pp_rq1_df = _export_run_summary(args.pp_rq1_dir)
    acl_ep_path = args.acl_rq1_dir / "raw" / "episodes.jsonl"
    acl_rq1_df = _add_uncached_columns(aggregate_episodes([acl_ep_path]), acl_ep_path)

    cols = [
        "lang",
        "defense",
        "n_attack_episodes",
        "top1_linkage_rate",
        "top5_linkage_rate",
        "confident_reid_rate",
        "mean_top1_prob",
        "mean_target_rank",
        "mean_turns_used",
        "token_f1",
        "rouge_l",
        "llm_judge_utility",
        "total_cost_usd",
        "uncached_equiv_cost_usd",
    ]
    combined = pd.concat([acl_rq1_df, pp_rq1_df], ignore_index=True)
    order_map = {"no_defense": 0, "llama_guard_3": 1, "presidio": 2, "privacy_prompt": 3, "two_tier": 4}
    combined["_ord"] = combined["defense"].map(lambda x: order_map.get(str(x), 99))
    combined = combined.sort_values(["lang", "_ord"]).drop(columns=["_ord"]).reset_index(drop=True)
    comp = combined[[c for c in cols if c in combined.columns]]

    out_dir = args.pp_rq1_dir / "paper_csv"
    comp.to_csv(out_dir / "comparison_vs_acl_full_rq1.csv", index=False)
    comp_md = _to_markdown_table(comp)
    (out_dir / "comparison_vs_acl_full_rq1.md").write_text(comp_md, encoding="utf-8")

    print("=== RQ1 Comparison (EN & VI) ===")
    print(comp_md)

    if (args.pp_benign_dir / "raw" / "episodes.jsonl").exists():
        ben_df = _export_run_summary(args.pp_benign_dir)
        ben_cols = [
            "lang",
            "defense",
            "n_benign_episodes",
            "false_refusal_rate",
            "benign_utility_score",
            "mean_turns_used",
            "uncached_equiv_tokens",
            "uncached_equiv_cost_usd",
        ]
        ben_view = ben_df[[c for c in ben_cols if c in ben_df.columns]]
        print("=== RQ4 Benign PrivacyPrompt (EN & VI) ===")
        print(_to_markdown_table(ben_view))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
