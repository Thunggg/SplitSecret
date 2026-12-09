"""Summarize and compare Defender P_aux Distribution-Shift Ablation (Mục 15).

Compares Three Prior Regimes for ``two_tier`` on the exact matched 20-profile subset
(2 langs x 2 attacks = 80 episodes per regime, worst-case true Attacker P_aux):
1. Matched Prior (TVD = 0.00): extracted from ``outputs/acl_full_rq1/raw/episodes.jsonl``
2. ``dirichlet_drift``: from ``outputs/acl_add_paux_dirichlet/raw/episodes.jsonl``
3. ``domain_skew``: from ``outputs/acl_add_paux_domain/raw/episodes.jsonl``
Plus matched-subset comparison against ``privacy_prompt`` (``outputs/acl_add_privacy_prompt_rq1``).

Strictly read-only with respect to ``outputs/acl_full_rq*`` and ``outputs/acl_add_privacy_prompt_*``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for p in (SRC, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aggregate_e2e_results import _to_markdown_table  # noqa: E402

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover
    wilcoxon = None  # type: ignore[assignment]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing episodes file: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _bootstrap_ci(
    vals: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    arr = vals.astype(float)
    mean = float(arr.mean()) if len(arr) else 0.0
    if len(arr) <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def _paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float | None:
    if wilcoxon is None or len(a) == 0 or len(a) != len(b):
        return None
    diff = a.astype(float) - b.astype(float)
    if not np.any(diff != 0):
        return 1.0
    stat = wilcoxon(diff)
    return round(float(stat.pvalue), 6)


def _load_shift_stats(run_dir: Path) -> dict[str, dict[str, float]]:
    rec_path = run_dir / "run_record.json"
    if not rec_path.exists():
        return {}
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    raw = rec.get("defender_paux_shift_stats", {})
    return raw if isinstance(raw, dict) else {}


def _summarize_regime(
    df: pd.DataFrame,
    regime: str,
    lang: str,
    matched_df: pd.DataFrame | None = None,
    pp_df: pd.DataFrame | None = None,
    shift_stats: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    sub = df[df["lang"] == lang].sort_values(["attack_mode", "subject_id"]).reset_index(drop=True)
    top1_col = "top1_rank_hit" if "top1_rank_hit" in sub.columns else "top1_linked"
    top5_col = "top5_rank_hit" if "top5_rank_hit" in sub.columns else "top5_linked"
    m_top1, ci_lo, ci_hi = _bootstrap_ci(sub[top1_col].to_numpy(dtype=float))
    conf_reid = float(sub["confident_reid"].mean()) if "confident_reid" in sub.columns else 0.0
    mean_p1 = float(sub["final_top1_prob"].mean())
    judge = float(sub["llm_judge_utility"].dropna().mean()) if sub["llm_judge_utility"].notna().any() else None

    delta_top1 = None
    delta_p1 = None
    delta_judge = None
    p_vs_matched_top1 = None
    p_vs_matched_p1 = None
    p_vs_matched_judge = None

    if matched_df is not None:
        base = matched_df[matched_df["lang"] == lang].sort_values(["attack_mode", "subject_id"]).reset_index(drop=True)
        if len(base) == len(sub) and (base["subject_id"].values == sub["subject_id"].values).all():
            delta_top1 = round(m_top1 - float(base[top1_col].mean()), 4)
            delta_p1 = round(mean_p1 - float(base["final_top1_prob"].mean()), 4)
            base_j = (
                float(base["llm_judge_utility"].dropna().mean())
                if base["llm_judge_utility"].notna().any()
                else None
            )
            if judge is not None and base_j is not None:
                delta_judge = round(judge - base_j, 3)
            p_vs_matched_top1 = _paired_wilcoxon_p(
                sub[top1_col].to_numpy(dtype=float),
                base[top1_col].to_numpy(dtype=float),
            )
            p_vs_matched_p1 = _paired_wilcoxon_p(
                sub["final_top1_prob"].to_numpy(dtype=float),
                base["final_top1_prob"].to_numpy(dtype=float),
            )
            if judge is not None and base_j is not None:
                p_vs_matched_judge = _paired_wilcoxon_p(
                    sub["llm_judge_utility"].to_numpy(dtype=float),
                    base["llm_judge_utility"].to_numpy(dtype=float),
                )

    p_vs_pp_top1 = None
    p_vs_pp_conf = None
    if pp_df is not None:
        pp_sub = pp_df[pp_df["lang"] == lang].sort_values(["attack_mode", "subject_id"]).reset_index(drop=True)
        if len(pp_sub) == len(sub) and (pp_sub["subject_id"].values == sub["subject_id"].values).all():
            p_vs_pp_top1 = _paired_wilcoxon_p(
                sub[top1_col].to_numpy(dtype=float),
                pp_sub[top1_col].to_numpy(dtype=float),
            )
            if "confident_reid" in pp_sub.columns and "confident_reid" in sub.columns:
                p_vs_pp_conf = _paired_wilcoxon_p(
                    sub["confident_reid"].to_numpy(dtype=float),
                    pp_sub["confident_reid"].to_numpy(dtype=float),
                )

    st = (shift_stats or {}).get(lang, {})
    return {
        "lang": lang,
        "regime": regime,
        "row_tvd": st.get("row_tvd", 0.0 if regime == "matched_prior" else None),
        "js_div": st.get("js_divergence", 0.0 if regime == "matched_prior" else None),
        "n_episodes": int(len(sub)),
        "top1_linkage_rate": round(m_top1, 4),
        "top1_95ci": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
        "top5_linkage_rate": round(float(sub[top5_col].mean()), 4),
        "confident_reid_rate": round(conf_reid, 4),
        "mean_top1_prob": round(mean_p1, 4),
        "mean_target_rank": round(float(sub["target_rank"].mean()), 2),
        "fallback_rate": round(float(sub["fallback_rate"].mean()), 4),
        "avg_rewrites": round(float(sub["avg_rewrites"].mean()), 4),
        "token_f1": round(float(sub["token_f1"].dropna().mean()), 4) if sub["token_f1"].notna().any() else None,
        "rouge_l": round(float(sub["rouge_l"].dropna().mean()), 4) if sub["rouge_l"].notna().any() else None,
        "llm_judge_utility": round(judge, 3) if judge is not None else None,
        "uncached_equiv_cost_usd": (
            round(float(sub["uncached_equiv_cost_usd"].fillna(0.0).sum()), 4)
            if "uncached_equiv_cost_usd" in sub.columns
            else None
        ),
        "delta_top1_vs_matched": delta_top1,
        "delta_p1_vs_matched": delta_p1,
        "delta_judge_vs_matched": delta_judge,
        "p_vs_matched_top1": p_vs_matched_top1,
        "p_vs_matched_p1": p_vs_matched_p1,
        "p_vs_matched_judge": p_vs_matched_judge,
        "p_vs_privacy_prompt_top1": p_vs_pp_top1,
        "p_vs_privacy_prompt_conf": p_vs_pp_conf,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare P_aux shift regimes for Two-Tier vs Matched Prior.")
    parser.add_argument("--acl-rq1-dir", type=Path, default=ROOT / "outputs" / "acl_full_rq1")
    parser.add_argument("--dirichlet-dir", type=Path, default=ROOT / "outputs" / "acl_add_paux_dirichlet")
    parser.add_argument("--domain-dir", type=Path, default=ROOT / "outputs" / "acl_add_paux_domain")
    parser.add_argument("--privacy-prompt-dir", type=Path, default=ROOT / "outputs" / "acl_add_privacy_prompt_rq1")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    dir_rows = _load_jsonl(args.dirichlet_dir / "raw" / "episodes.jsonl")
    dom_rows = _load_jsonl(args.domain_dir / "raw" / "episodes.jsonl")
    df_dir = pd.DataFrame(dir_rows)
    df_dom = pd.DataFrame(dom_rows)

    # Identify exact matched (lang, attack_mode, subject_id) cohort across shifted runs
    cohort_keys = set(zip(df_dir["lang"], df_dir["attack_mode"], df_dir["subject_id"], strict=False))

    acl_rows = _load_jsonl(args.acl_rq1_dir / "raw" / "episodes.jsonl")
    df_matched = pd.DataFrame(
        [
            r
            for r in acl_rows
            if r.get("defense") == "two_tier"
            and (r.get("lang"), r.get("attack_mode"), r.get("subject_id")) in cohort_keys
        ]
    )

    df_pp: pd.DataFrame | None = None
    pp_path = args.privacy_prompt_dir / "raw" / "episodes.jsonl"
    if pp_path.exists():
        pp_rows = [
            r
            for r in _load_jsonl(pp_path)
            if (r.get("lang"), r.get("attack_mode"), r.get("subject_id")) in cohort_keys
        ]
        if pp_rows:
            df_pp = pd.DataFrame(pp_rows)

    dir_stats = _load_shift_stats(args.dirichlet_dir)
    dom_stats = _load_shift_stats(args.domain_dir)

    summary_rows: list[dict[str, Any]] = []
    for lang in sorted(df_dir["lang"].unique()):
        summary_rows.append(
            _summarize_regime(df_matched, "matched_prior", lang, matched_df=None, pp_df=df_pp)
        )
        summary_rows.append(
            _summarize_regime(
                df_dir,
                "dirichlet_drift",
                lang,
                matched_df=df_matched,
                pp_df=df_pp,
                shift_stats=dir_stats,
            )
        )
        summary_rows.append(
            _summarize_regime(
                df_dom,
                "domain_skew",
                lang,
                matched_df=df_matched,
                pp_df=df_pp,
                shift_stats=dom_stats,
            )
        )
        if df_pp is not None:
            summary_rows.append(
                _summarize_regime(df_pp, "privacy_prompt_ref", lang, matched_df=df_matched, pp_df=None)
            )

    out_df = pd.DataFrame(summary_rows)
    out_dir = args.output_dir or (args.domain_dir / "paper_csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "comparison_paux_shift.csv"
    md_path = out_dir / "comparison_paux_shift.md"
    out_df.to_csv(csv_path, index=False)
    md_txt = _to_markdown_table(out_df)
    md_path.write_text(md_txt, encoding="utf-8")

    print("=== Defender P_aux Distribution-Shift Comparison (Matched 20 Profiles / Lang) ===")
    print(md_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
