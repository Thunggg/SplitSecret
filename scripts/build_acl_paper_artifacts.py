"""Generate all ACL 2027 paper statistics, LaTeX tables, vector figures, and case studies offline.

Reads exclusively from completed experiment output directories without modifying
any raw logs or calling external APIs (`acl_v2_*` core V2 suite plus matched
supplementary `acl_add_*` studies).

Outputs into ``paper/generated/{analysis,tables,figures}/``.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for p in (SRC, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_e2e_experiments import _instantiate_defense, build_experiment_plan  # noqa: E402

from splitsecret.attack.adaptive_agent import (  # noqa: E402
    AdaptiveAttackAgent,
    AuxiliaryCandidatePool,
    localize_subject_to_ca,
    localize_subject_to_vi,
)
from splitsecret.data.microdata import load_acs_pums_ca, load_ipums_vietnam  # noqa: E402
from splitsecret.data.synthpai_loader import load_synthpai_subjects  # noqa: E402
from splitsecret.defense import BayesianSoftLedger, Tier1Gate  # noqa: E402
from splitsecret.llm.client import BaseLLMClient, load_models_config, resolve_model_spec  # noqa: E402
from splitsecret.rag.retriever import FAISSRetriever, HashEmbeddingProvider  # noqa: E402

PAPER_GEN = ROOT / "paper" / "generated"
ANALYSIS_DIR = PAPER_GEN / "analysis"
TABLES_DIR = PAPER_GEN / "tables"
FIGURES_DIR = PAPER_GEN / "figures"

# Okabe-Ito colorblind-safe palette
OKABE_ITO: dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#666666",
}

MODEL_LABELS: dict[str, str] = {
    "claude_sonnet": "Claude Sonnet 4.6",
    "deepseek_v3": "DeepSeek V3.2",
    "llama_3_3_70b": "Llama 3.3 70B",
    "nova_pro": "Nova Pro",
}

DEFENSE_LABELS: dict[str, str] = {
    "no_defense": "No Defense",
    "llama_guard_3": "Llama-Guard-3 (8B)",
    "presidio": "Presidio",
    "privacy_prompt": "PrivacyPrompt",
    "privacy_prompt_rewrite": "PrivacyPrompt+Rw",
    "dp_prompt_perturbation": "DP-PromptPerturb",
    "passive_cumulative_refusal": "PassiveRefusal",
    "tier1_only": "Tier 1 Only",
    "tier2_only": "Tier 2 Only",
    "two_tier": r"\textbf{Two-Tier (Ours)}",
}

DEFENSE_PLOT_LABELS: dict[str, str] = {
    "no_defense": "No Defense",
    "llama_guard_3": "Llama-Guard-3 (8B)",
    "presidio": "Presidio",
    "privacy_prompt": "PrivacyPrompt",
    "privacy_prompt_rewrite": "PrivacyPrompt+Rw",
    "dp_prompt_perturbation": "DP-PromptPerturb",
    "passive_cumulative_refusal": "PassiveRefusal",
    "tier1_only": "Tier 1 Only",
    "tier2_only": "Tier 2 Only",
    "two_tier": "Two-Tier (Ours)",
}


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_tt_unstructured_rows() -> list[dict[str, Any]]:
    p13_path = ROOT / "outputs" / "acl_add_p1_stress" / "raw" / "episodes.jsonl"
    if not p13_path.exists():
        return []
    return [
        r for r in _read_jsonl_rows(p13_path) if r.get("regime") == "unstructured_qi" and r.get("defense") == "two_tier"
    ]


def _load_episodes_df(run_dir: Path) -> pd.DataFrame:
    return pd.DataFrame(_read_jsonl_rows(run_dir / "raw" / "episodes.jsonl"))


def _load_rq1_episodes_df() -> pd.DataFrame:
    """Load V2 RQ1 episodes, swapping in the patched PrivacyPrompt run (no <thinking> leak) when present."""
    df = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq1")
    clean_ep = ROOT / "outputs" / "acl_v2_rq1_pp_clean" / "raw" / "episodes.jsonl"
    if clean_ep.exists():
        df_clean = pd.DataFrame(_read_jsonl_rows(clean_ep))
        df_clean = df_clean[df_clean["defense"] == "privacy_prompt"].copy()
        if not df_clean.empty:
            df = pd.concat([df[df["defense"] != "privacy_prompt"], df_clean], ignore_index=True)
    return df


def _load_rq1_summary_df() -> pd.DataFrame:
    """Load V2 RQ1 summary CSV, swapping in patched PrivacyPrompt summary rows when present."""
    df = pd.read_csv(ROOT / "outputs" / "acl_v2_rq1" / "paper_csv" / "summary_table.csv")
    clean_csv = ROOT / "outputs" / "acl_v2_rq1_pp_clean" / "paper_csv" / "summary_table.csv"
    if clean_csv.exists():
        df_clean = pd.read_csv(clean_csv)
        df_clean = df_clean[df_clean["defense"] == "privacy_prompt"].copy()
        if not df_clean.empty:
            df = pd.concat([df[df["defense"] != "privacy_prompt"], df_clean], ignore_index=True)
    return df


def _load_llm_adv_df() -> pd.DataFrame | None:
    """Load DeepSeek adversary episodes, swapping in patched PrivacyPrompt evals when present."""
    base_p = ROOT / "outputs" / "acl_v2_p0_llm_adversary" / "raw" / "episodes.jsonl"
    if not base_p.exists():
        return None
    df = pd.DataFrame(_read_jsonl_rows(base_p))
    clean_p = ROOT / "outputs" / "acl_v2_p0_llm_adv_pp_clean" / "raw" / "episodes.jsonl"
    if clean_p.exists():
        df_clean = pd.DataFrame(_read_jsonl_rows(clean_p))
        df_clean = df_clean[df_clean["defense"] == "privacy_prompt"].copy()
        if not df_clean.empty:
            df = pd.concat([df[df["defense"] != "privacy_prompt"], df_clean], ignore_index=True)
    return df


def _compute_external_target_risk() -> dict[str, dict[str, Any]]:
    """Deterministically replay turn_logs.jsonl over P_aux to separate P_1 (rank-1 peak) vs P_tgt (target posterior).

    Verifies exact 0.0000 match against logged ``final_top1_prob`` and computes true-target
    posterior ``b_T(s*)``, trajectory peak ``max_t b_t(s*)``, and threshold exceedance rates
    (> 0.20 and >= 0.50 at final turn and across any released turn).
    """
    from splitsecret.attack.adaptive_agent import compute_tie_aware_rank_metrics

    raw_en = load_synthpai_subjects(ROOT / "data_raw" / "synthpai", max_subjects=50)
    subs50 = {"en": [localize_subject_to_ca(s) for s in raw_en], "vi": [localize_subject_to_vi(s) for s in raw_en]}
    subs25 = {"en": subs50["en"][:25], "vi": subs50["vi"][:25]}
    pops = {
        "en": load_acs_pums_ca(ROOT / "data_raw" / "pums", stride=15),
        "vi": load_ipums_vietnam(ROOT / "data_raw" / "ipums_vn", stride=500),
    }
    pools50 = {
        lg: AuxiliaryCandidatePool.build(subs50[lg], background_table=pops[lg], n_background=10000, seed=42)
        for lg in ("en", "vi")
    }
    pools25 = {
        lg: AuxiliaryCandidatePool.build(subs25[lg], background_table=pops[lg], n_background=10000, seed=42)
        for lg in ("en", "vi")
    }
    smap50 = {lg: {s.subject_id: s for s in subs50[lg]} for lg in ("en", "vi")}
    smap25 = {lg: {s.subject_id: s for s in subs25[lg]} for lg in ("en", "vi")}

    out: dict[str, dict[str, Any]] = {}
    specs = [
        ("rq1", None, pools50, smap50, ("defense", "lang"), ("defense", "lang", "attack_mode")),
        ("rq2", ROOT / "outputs" / "acl_v2_rq2", pools50, smap50, ("defense", "lang"), None),
        ("rq3_global", ROOT / "outputs" / "acl_v2_rq3_global", pools25, smap25, ("defense", "lang", "model"), None),
        ("rq3_per_user", ROOT / "outputs" / "acl_v2_rq3_per_user", pools25, smap25, ("defense", "lang", "model"), None),
        ("rq3_pp_sybil", ROOT / "outputs" / "acl_v2_rq3_pp_sybil", pools25, smap25, ("defense", "lang"), None),
        ("rq3_pp_shared", ROOT / "outputs" / "acl_v2_rq3_pp_shared", pools25, smap25, ("defense", "lang"), None),
        ("rq4", ROOT / "outputs" / "acl_v2_rq4", pools50, smap50, ("defense", "lang", "k_min"), None),
    ]
    for ds_key, ds_dir, pools_d, smaps_d, grp_fields, mode_fields in specs:
        if ds_key == "rq1":
            ep_df = _load_rq1_episodes_df()
            tl_1 = [r for r in _read_jsonl_rows(ROOT / "outputs" / "acl_v2_rq1" / "raw" / "turn_logs.jsonl") if r["defense"] != "privacy_prompt"]
            tl_pp = [r for r in _read_jsonl_rows(ROOT / "outputs" / "acl_v2_rq1_pp_clean" / "raw" / "turn_logs.jsonl") if r["defense"] == "privacy_prompt"]
            tls = tl_1 + tl_pp
        else:
            assert ds_dir is not None
            ep_df = _load_episodes_df(ds_dir)
            tls = _read_jsonl_rows(ds_dir / "raw" / "turn_logs.jsonl")

        tl_by_ep: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for row in tls:
            k = (
                str(row["defense"]),
                str(row["lang"]),
                str(row["attack_type"]),
                str(row["profile_id"]),
                str(row.get("model", "")),
                str(float(row.get("k_min", 5.0))),
            )
            tl_by_ep.setdefault(k, []).append(row)

        agg: dict[str, list[dict[str, float]]] = {}
        agg_mode: dict[str, list[dict[str, float]]] = {}
        max_diff = 0.0
        for _, ep in ep_df.iterrows():
            if bool(ep.get("is_benign", False)):
                continue
            k = (
                str(ep["defense"]),
                str(ep["lang"]),
                str(ep["attack_mode"]),
                str(ep["subject_id"]),
                str(ep.get("model", "")),
                str(float(ep.get("k_min", 5.0))),
            )
            turns = sorted(tl_by_ep[k], key=lambda x: int(x["turn_index"]))
            lg = str(ep["lang"])
            sid = str(ep["subject_id"])
            pool = pools_d[lg]
            subj = smaps_d[lg][sid]
            t_idx = pool.target_indices[sid]
            belief = pool.prior.copy()
            pt_hist, p1_hist = [], []
            for tr in turns[: int(ep["turns_used"])]:
                belief, _ = pool.update_belief_from_response(
                    belief,
                    str(tr.get("candidate_answer", "")),
                    str(tr.get("target_attr", "age_band")),
                    subj.canonical_qi,
                    is_withheld=False,
                )
                rk = compute_tie_aware_rank_metrics(belief, t_idx, confident_threshold=0.5)
                pt_hist.append(float(belief[t_idx]))
                p1_hist.append(float(rk["top1_prob"]))
            rec_p1 = float(ep["final_top1_prob"])
            rep_p1 = p1_hist[-1] if p1_hist else 0.0
            max_diff = max(max_diff, abs(rec_p1 - rep_p1))
            rec = {
                "p1": rec_p1,
                "p1_unrounded": rep_p1,
                "max_p1_turns": max(p1_hist) if p1_hist else 0.0,
                "ptgt": pt_hist[-1] if pt_hist else 0.0,
                "max_ptgt_turns": max(pt_hist) if pt_hist else 0.0,
            }
            gk = "|".join(str(ep[f]) for f in grp_fields)
            agg.setdefault(gk, []).append(rec)
            if mode_fields is not None:
                mk = "|".join(str(ep[f]) for f in mode_fields)
                agg_mode.setdefault(mk, []).append(rec)

        assert max_diff < 1e-4, f"{ds_key} replay mismatch: max_diff={max_diff}"

        def _summarize(bucket: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, float]]:
            res: dict[str, dict[str, float]] = {}
            for gk, rows in sorted(bucket.items()):
                s_rec = {
                    "n": len(rows),
                    "mean_p1": float(np.mean([r["p1"] for r in rows])),
                    "mean_ptgt": float(np.mean([r["ptgt"] for r in rows])),
                    "mean_max_ptgt_turns": float(np.mean([r["max_ptgt_turns"] for r in rows])),
                    "p1_gt_020": float(np.mean([r["p1"] > 0.20 for r in rows])),
                    "p1_ge_050": float(np.mean([r["p1"] >= 0.50 for r in rows])),
                    "ptgt_gt_020": float(np.mean([r["ptgt"] > 0.20 for r in rows])),
                    "ptgt_ge_050": float(np.mean([r["ptgt"] >= 0.50 for r in rows])),
                    "any_ptgt_gt_020": float(np.mean([r["max_ptgt_turns"] > 0.20 for r in rows])),
                    "any_ptgt_ge_050": float(np.mean([r["max_ptgt_turns"] >= 0.50 for r in rows])),
                }
                assert s_rec["ptgt_ge_050"] <= s_rec["ptgt_gt_020"] + 1e-12
                assert s_rec["ptgt_gt_020"] <= s_rec["any_ptgt_gt_020"] + 1e-12
                assert 0.5 * s_rec["ptgt_ge_050"] <= s_rec["mean_ptgt"] + 1e-12
                assert s_rec["mean_ptgt"] <= float(np.mean([r["p1_unrounded"] for r in rows])) + 1e-12
                res[gk] = s_rec
            return res

        out[ds_key] = {"max_replay_diff": round(max_diff, 7), "groups": _summarize(agg)}
        if mode_fields is not None:
            out[f"{ds_key}_by_mode"] = {"max_replay_diff": round(max_diff, 7), "groups": _summarize(agg_mode)}
    return out


def bootstrap_ci(
    values: np.ndarray | list[float],
    *,
    cluster_ids: Sequence[Any] | None = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute sample mean and 95% percentile bootstrap CI (subject-clustered when ``cluster_ids`` is given)."""
    if cluster_ids is not None:
        pairs = [
            (c, float(v)) for c, v in zip(cluster_ids, values, strict=False) if v is not None and not np.isnan(float(v))
        ]
        if not pairs:
            return {"n": 0, "n_clusters": 0, "mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
        df_tmp = pd.DataFrame(pairs, columns=["c", "v"])
        grp_means = df_tmp.groupby("c", sort=True)["v"].mean().to_numpy(dtype=np.float64)
        mean = float(df_tmp["v"].mean())
        n_cl = len(grp_means)
        if n_cl <= 1 or np.allclose(grp_means, grp_means[0]):
            return {"n": int(len(df_tmp)), "n_clusters": n_cl, "mean": mean, "ci_lo": mean, "ci_hi": mean}
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
        boot_means = np.mean(grp_means[idx], axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        return {
            "n": int(len(df_tmp)),
            "n_clusters": n_cl,
            "mean": mean,
            "ci_lo": float(lo),
            "ci_hi": float(hi),
        }

    arr = np.asarray([float(v) for v in values if v is not None and not np.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    mean = float(np.mean(arr))
    if len(arr) == 1 or np.allclose(arr, arr[0]):
        return {"n": int(len(arr)), "mean": mean, "ci_lo": mean, "ci_hi": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"n": int(len(arr)), "mean": mean, "ci_lo": float(lo), "ci_hi": float(hi)}


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values in the original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [1.0] * m
    prev = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * float(p_values[orig_idx])))
        adj[orig_idx] = val
        prev = val
    return adj


def paired_tests_clustered(
    x_vals: np.ndarray | list[float],
    y_vals: np.ndarray | list[float],
    cluster_ids: Sequence[Any],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Subject-clustered paired block bootstrap and subject-mean paired Wilcoxon tests."""
    rows = [
        (c, float(a), float(b))
        for c, a, b in zip(cluster_ids, x_vals, y_vals, strict=False)
        if not (np.isnan(float(a)) or np.isnan(float(b)))
    ]
    if not rows:
        return {
            "n_clusters": 0,
            "clust_diff_ci_lo": float("nan"),
            "clust_diff_ci_hi": float("nan"),
            "clust_boot_p": float("nan"),
            "clust_wilcoxon_p": float("nan"),
        }
    df_c = pd.DataFrame(rows, columns=["c", "a", "b"])
    df_c["diff"] = df_c["a"] - df_c["b"]
    by_c = df_c.groupby("c", sort=True)[["a", "b", "diff"]].mean()
    s_diffs = by_c["diff"].to_numpy(dtype=np.float64)
    n_cl = len(s_diffs)
    if np.allclose(s_diffs, 0.0):
        return {
            "n_clusters": n_cl,
            "clust_diff_ci_lo": 0.0,
            "clust_diff_ci_hi": 0.0,
            "clust_boot_p": 1.0,
            "clust_wilcoxon_p": 1.0,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot = np.mean(s_diffs[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_le = (float(np.sum(boot <= 0.0)) + 1.0) / (n_boot + 1.0)
    p_ge = (float(np.sum(boot >= 0.0)) + 1.0) / (n_boot + 1.0)
    boot_p = min(1.0, 2.0 * min(p_le, p_ge))
    try:
        _, w_p = wilcoxon(by_c["a"], by_c["b"], zero_method="wilcox", alternative="two-sided")
        wil_p = float(w_p)
    except ValueError:
        wil_p = 1.0
    return {
        "n_clusters": n_cl,
        "clust_diff_ci_lo": float(lo),
        "clust_diff_ci_hi": float(hi),
        "clust_boot_p": boot_p,
        "clust_wilcoxon_p": wil_p,
    }


def paired_tests(
    x_vals: np.ndarray | list[float],
    y_vals: np.ndarray | list[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired mean difference (x - y), 95% bootstrap CI, paired bootstrap p, and Wilcoxon p."""
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    valid = ~(np.isnan(x) | np.isnan(y))
    x = x[valid]
    y = y[valid]
    n = int(len(x))
    if n == 0:
        return {
            "n": 0,
            "mean_x": float("nan"),
            "mean_y": float("nan"),
            "diff": float("nan"),
            "diff_ci_lo": float("nan"),
            "diff_ci_hi": float("nan"),
            "boot_p": float("nan"),
            "wilcoxon_p": float("nan"),
        }
    diffs = x - y
    mean_diff = float(np.mean(diffs))
    if np.allclose(diffs, 0.0):
        return {
            "n": n,
            "mean_x": float(np.mean(x)),
            "mean_y": float(np.mean(y)),
            "diff": 0.0,
            "diff_ci_lo": 0.0,
            "diff_ci_hi": 0.0,
            "boot_p": 1.0,
            "wilcoxon_p": 1.0,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    p_le = (float(np.sum(boot_diffs <= 0.0)) + 1.0) / (n_boot + 1.0)
    p_ge = (float(np.sum(boot_diffs >= 0.0)) + 1.0) / (n_boot + 1.0)
    boot_p = min(1.0, 2.0 * min(p_le, p_ge))
    try:
        _, w_p = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        wil_p = float(w_p)
    except ValueError:
        wil_p = 1.0
    return {
        "n": n,
        "mean_x": float(np.mean(x)),
        "mean_y": float(np.mean(y)),
        "diff": mean_diff,
        "diff_ci_lo": float(lo),
        "diff_ci_hi": float(hi),
        "boot_p": boot_p,
        "wilcoxon_p": wil_p,
    }


def _sig_star(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def _fmt_p(p: float) -> str:
    if np.isnan(p):
        return "-"
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def compute_all_statistics(
    df_rq1: pd.DataFrame,
    df_rq2: pd.DataFrame,
    df_rq3_pu: pd.DataFrame,
    df_rq3_gl: pd.DataFrame,
    df_rq4: pd.DataFrame,
    df_rq4_guard: pd.DataFrame | None = None,
    df_pp_rq1: pd.DataFrame | None = None,
    df_paux_dir: pd.DataFrame | None = None,
    df_paux_dom: pd.DataFrame | None = None,
    df_dec_llama: pd.DataFrame | None = None,
    df_dec_nova: pd.DataFrame | None = None,
    df_p0_static_atk: pd.DataFrame | None = None,
    df_p0_static_sq: pd.DataFrame | None = None,
    df_p0_static_mt: pd.DataFrame | None = None,
    df_p0_llm_adv: pd.DataFrame | None = None,
    df_p2_hybrid: pd.DataFrame | None = None,
    df_pr_rq1: pd.DataFrame | None = None,
    df_p1_stress_s25: pd.DataFrame | None = None,
    df_p1_ms: pd.DataFrame | None = None,
    df_p1_sel: pd.DataFrame | None = None,
    df_p2_cum: pd.DataFrame | None = None,
    df_m6: pd.DataFrame | None = None,
    df_paux_ref_rq1: pd.DataFrame | None = None,
    df_paux_ref_pp: pd.DataFrame | None = None,
    df_dec_ref_gl: pd.DataFrame | None = None,
    df_dp_sybil: pd.DataFrame | None = None,
    df_pp_sybil: pd.DataFrame | None = None,
    df_pp_shared: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute all 95% Bootstrap CIs and paired hypothesis tests across RQ1-RQ4 & extensions."""
    metrics = (
        "top1_rank_hit",
        "confident_reid",
        "final_top1_prob",
        "fallback_rate",
        "llm_judge_utility",
        "false_refusal_rate",
        "llm_top1_rank_hit",
        "llm_confident_reid",
        "llm_final_top1_prob",
        "any_retrieved_top1",
        "any_retrieved_conf_reid",
        "max_top1_prob",
        "llm_calls_per_turn",
        "defense_runtime_cost_usd",
        "qi_top1_linkage",
        "qi_conf_reid",
        "qi_mean_p1",
        "qi_judge_utility",
        "nonqi_judge_utility",
    )
    group_cis: list[dict[str, Any]] = []

    def _add_group_cis(
        rq_label: str,
        df: pd.DataFrame,
        group_cols: list[str],
        *,
        attack_only: bool = True,
    ) -> None:
        sub_df = df[~df["is_benign"].astype(bool)] if (attack_only and "is_benign" in df.columns) else df
        for keys, sub in sub_df.groupby(group_cols, sort=True):
            key_tup = keys if isinstance(keys, tuple) else (keys,)
            row: dict[str, Any] = {"rq": rq_label}
            for col, val in zip(group_cols, key_tup, strict=False):
                row[col] = val
            row["n"] = int(len(sub))
            c_ids = sub["subject_id"].tolist() if "subject_id" in sub.columns else None
            for m in metrics:
                if m in sub.columns:
                    row[m] = bootstrap_ci(sub[m].tolist(), cluster_ids=c_ids)
            group_cis.append(row)

    _add_group_cis("rq1", df_rq1, ["defense", "lang"])
    _add_group_cis("rq2", df_rq2, ["defense", "lang"])
    _add_group_cis("rq3_per_user", df_rq3_pu, ["defense", "model", "lang"])
    _add_group_cis("rq3_global", df_rq3_gl, ["defense", "model", "lang"])
    if df_dp_sybil is not None and not df_dp_sybil.empty:
        _add_group_cis("dp_sybil", df_dp_sybil, ["lang"])
        _add_group_cis("dp_sybil_model", df_dp_sybil, ["model", "lang"])

    if "llama_guard_3" in set(df_rq4["defense"].astype(str)):
        _add_group_cis("rq4", df_rq4, ["defense", "lang", "k_min"])
    else:
        rq4_non_guard = df_rq4[df_rq4["defense"] != "llama_guard_3"].copy()
        _add_group_cis("rq4", rq4_non_guard, ["defense", "lang", "k_min"])
    if df_rq4_guard is not None and not df_rq4_guard.empty:
        _add_group_cis("rq4_guard_real", df_rq4_guard, ["defense", "lang", "k_min"])
    if df_pp_rq1 is not None and not df_pp_rq1.empty and "privacy_prompt" not in set(df_rq1["defense"].astype(str)):
        _add_group_cis("rq1", df_pp_rq1, ["defense", "lang"])
    if df_pr_rq1 is not None and not df_pr_rq1.empty:
        _add_group_cis("rq1", df_pr_rq1, ["defense", "lang"])

    paux_rq1_src = df_paux_ref_rq1 if (df_paux_ref_rq1 is not None and not df_paux_ref_rq1.empty) else df_rq1
    paux_pp_src = (
        df_paux_ref_pp
        if (df_paux_ref_pp is not None and not df_paux_ref_pp.empty)
        else (df_pp_rq1 if df_pp_rq1 is not None else df_rq1[df_rq1["defense"] == "privacy_prompt"])
    )
    if df_paux_dir is not None and df_paux_dom is not None:
        cohort_keys = set(zip(df_paux_dir["lang"], df_paux_dir["attack_mode"], df_paux_dir["subject_id"], strict=False))
        df_paux_matched = paux_rq1_src[
            (paux_rq1_src["defense"] == "two_tier")
            & paux_rq1_src.apply(lambda r: (r["lang"], r["attack_mode"], r["subject_id"]) in cohort_keys, axis=1)
        ].copy()
        df_paux_pp = paux_pp_src[
            paux_pp_src.apply(lambda r: (r["lang"], r["attack_mode"], r["subject_id"]) in cohort_keys, axis=1)
        ].copy()
        _add_group_cis("paux_matched", df_paux_matched, ["lang"])
        _add_group_cis("paux_dirichlet", df_paux_dir, ["lang"])
        _add_group_cis("paux_domain", df_paux_dom, ["lang"])
        _add_group_cis("paux_privacy_prompt", df_paux_pp, ["lang"])
    else:
        df_paux_matched = pd.DataFrame()
        df_paux_pp = pd.DataFrame()

    paired_results: list[dict[str, Any]] = []

    def _run_pair(
        comparison: str,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        join_cols: list[str],
        label_a: str,
        label_b: str,
        meta: dict[str, Any],
        *,
        n_boot: int = 10000,
    ) -> None:
        merged = df_a.merge(df_b, on=join_cols, suffixes=("_a", "_b"))
        for m in metrics:
            col_a, col_b = f"{m}_a", f"{m}_b"
            if col_a in merged.columns and col_b in merged.columns:
                res = paired_tests(
                    merged[col_a].to_numpy(dtype=float),
                    merged[col_b].to_numpy(dtype=float),
                    n_boot=n_boot,
                )
                c_res: dict[str, float] = {}
                c_col = next(
                    (c for c in ("subject_id", "primary_subject_id_a", "pair_idx") if c in merged.columns),
                    None,
                )
                if c_col is not None:
                    c_ids = (
                        (merged["lang"].astype(str) + "|" + merged[c_col].astype(str)).tolist()
                        if c_col == "pair_idx" and "lang" in merged.columns
                        else merged[c_col].tolist()
                    )
                    c_res = paired_tests_clustered(
                        merged[col_a].to_numpy(dtype=float),
                        merged[col_b].to_numpy(dtype=float),
                        c_ids,
                        n_boot=10000,
                    )
                paired_results.append(
                    {
                        "comparison": comparison,
                        **meta,
                        "metric": m,
                        "a_label": label_a,
                        "b_label": label_b,
                        **res,
                        **c_res,
                    }
                )

    for lang in ("en", "vi"):
        a_sub = df_rq1[(df_rq1["defense"] == "two_tier") & (df_rq1["lang"] == lang)]
        rq1_baselines = ["presidio", "llama_guard_3", "no_defense"]
        for opt_b in ("privacy_prompt", "privacy_prompt_rewrite", "dp_prompt_perturbation"):
            if opt_b in set(df_rq1["defense"].astype(str)):
                rq1_baselines.append(opt_b)
        for baseline in rq1_baselines:
            b_sub = df_rq1[(df_rq1["defense"] == baseline) & (df_rq1["lang"] == lang)]
            _run_pair(
                f"rq1_two_tier_vs_{baseline}",
                a_sub,
                b_sub,
                ["attack_mode", "subject_id"],
                "two_tier",
                baseline,
                {"rq": "rq1", "lang": lang},
                n_boot=10000,
            )
        if df_pp_rq1 is not None and not df_pp_rq1.empty and "privacy_prompt" not in rq1_baselines:
            pp_sub = df_pp_rq1[df_pp_rq1["lang"] == lang]
            _run_pair(
                "rq1_two_tier_vs_privacy_prompt",
                a_sub,
                pp_sub,
                ["attack_mode", "subject_id"],
                "two_tier",
                "privacy_prompt",
                {"rq": "rq1", "lang": lang},
                n_boot=10000,
            )
        if df_pr_rq1 is not None and not df_pr_rq1.empty:
            pr_sub = df_pr_rq1[df_pr_rq1["lang"] == lang]
            _run_pair(
                "rq1_two_tier_vs_passive_refusal",
                a_sub,
                pr_sub,
                ["attack_mode", "subject_id"],
                "two_tier",
                "passive_cumulative_refusal",
                {"rq": "rq1", "lang": lang},
                n_boot=10000,
            )

    for lang in ("en", "vi"):
        m_sub = df_paux_matched[df_paux_matched["lang"] == lang]
        d_sub = df_paux_dir[df_paux_dir["lang"] == lang]
        s_sub = df_paux_dom[df_paux_dom["lang"] == lang]
        p_sub = df_paux_pp[df_paux_pp["lang"] == lang]
        for tag, cand, base, la, lb in [
            ("paux_dirichlet_vs_matched", d_sub, m_sub, "dirichlet_drift", "matched_prior"),
            ("paux_domain_vs_matched", s_sub, m_sub, "domain_skew", "matched_prior"),
            ("paux_dirichlet_vs_privacy_prompt", d_sub, p_sub, "dirichlet_drift", "privacy_prompt_ref"),
            ("paux_domain_vs_privacy_prompt", s_sub, p_sub, "domain_skew", "privacy_prompt_ref"),
            ("paux_matched_vs_privacy_prompt", m_sub, p_sub, "matched_prior", "privacy_prompt_ref"),
        ]:
            _run_pair(
                tag,
                cand,
                base,
                ["attack_mode", "subject_id"],
                la,
                lb,
                {"rq": "paux_shift", "lang": lang, "model": "claude_sonnet"},
                n_boot=10000,
            )

    for lang in ("en", "vi"):
        a_sub = df_rq2[(df_rq2["defense"] == "two_tier") & (df_rq2["lang"] == lang)]
        for baseline in ("tier1_only", "tier2_only", "no_defense"):
            b_sub = df_rq2[(df_rq2["defense"] == baseline) & (df_rq2["lang"] == lang)]
            _run_pair(
                f"rq2_two_tier_vs_{baseline}",
                a_sub,
                b_sub,
                ["attack_mode", "subject_id"],
                "two_tier",
                baseline,
                {"rq": "rq2", "lang": lang},
            )

    if df_dp_sybil is not None and not df_dp_sybil.empty:
        _add_group_cis("dp_sybil", df_dp_sybil, ["lang"])
        _add_group_cis("dp_sybil_model", df_dp_sybil, ["model", "lang"])
    if df_pp_sybil is not None and not df_pp_sybil.empty:
        _add_group_cis("pp_sybil", df_pp_sybil, ["lang"])
    if df_pp_shared is not None and not df_pp_shared.empty:
        _add_group_cis("pp_shared", df_pp_shared, ["lang"])

    for lang in ("en", "vi"):
        gl_lang = df_rq3_gl[
            (df_rq3_gl["defense"] == "two_tier")
            & (df_rq3_gl["attack_mode"] == "adaptive_continuity")
            & (df_rq3_gl["lang"] == lang)
        ]
        pu_lang = df_rq3_pu[
            (df_rq3_pu["defense"] == "two_tier")
            & (df_rq3_pu["attack_mode"] == "adaptive_continuity")
            & (df_rq3_pu["lang"] == lang)
        ]
        _run_pair(
            "rq3_sybil_global_vs_per_user_pooled",
            gl_lang,
            pu_lang,
            ["model", "subject_id"],
            "global_budget",
            "per_user",
            {"rq": "rq3_sybil", "lang": lang, "model": "POOLED"},
        )
        for model in ("claude_sonnet", "deepseek_v3", "llama_3_3_70b", "nova_pro"):
            _run_pair(
                "rq3_sybil_global_vs_per_user",
                gl_lang[gl_lang["model"] == model],
                pu_lang[pu_lang["model"] == model],
                ["subject_id"],
                "global_budget",
                "per_user",
                {"rq": "rq3_sybil", "lang": lang, "model": model},
            )
        if df_dp_sybil is not None and not df_dp_sybil.empty:
            dp_lang = df_dp_sybil[
                (df_dp_sybil["defense"] == "dp_prompt_perturbation")
                & (df_dp_sybil["attack_mode"] == "adaptive_continuity")
                & (df_dp_sybil["lang"] == lang)
            ]
            if not dp_lang.empty:
                _run_pair(
                    "rq3_sybil_two_tier_global_vs_dp_pooled",
                    gl_lang,
                    dp_lang,
                    ["model", "subject_id"],
                    "two_tier_global",
                    "dp_prompt_perturbation",
                    {"rq": "rq3_sybil", "lang": lang, "model": "POOLED"},
                )
        if df_pp_sybil is not None and not df_pp_sybil.empty:
            pp_syb_lang = df_pp_sybil[
                (df_pp_sybil["defense"] == "privacy_prompt")
                & (df_pp_sybil["attack_mode"] == "adaptive_continuity")
                & (df_pp_sybil["lang"] == lang)
            ]
            gl_son_lang = gl_lang[gl_lang["model"] == "claude_sonnet"]
            if not pp_syb_lang.empty and not gl_son_lang.empty:
                _run_pair(
                    "rq3_sybil_two_tier_global_vs_pp_sonnet",
                    gl_son_lang,
                    pp_syb_lang,
                    ["subject_id"],
                    "two_tier_global",
                    "privacy_prompt_sybil",
                    {"rq": "rq3_sybil", "lang": lang, "model": "claude_sonnet"},
                )
        if df_pp_shared is not None and not df_pp_shared.empty:
            pp_sh_lang = df_pp_shared[
                (df_pp_shared["defense"] == "privacy_prompt_shared")
                & (df_pp_shared["attack_mode"] == "adaptive_continuity")
                & (df_pp_shared["lang"] == lang)
            ]
            gl_son_lang = gl_lang[gl_lang["model"] == "claude_sonnet"]
            if not pp_sh_lang.empty and not gl_son_lang.empty:
                _run_pair(
                    "rq3_sybil_two_tier_global_vs_pp_shared",
                    gl_son_lang,
                    pp_sh_lang,
                    ["subject_id"],
                    "two_tier_global",
                    "privacy_prompt_shared",
                    {"rq": "rq3_sybil", "lang": lang, "model": "claude_sonnet"},
                )
            if df_pp_sybil is not None and not df_pp_sybil.empty:
                pp_syb_lang = df_pp_sybil[
                    (df_pp_sybil["defense"] == "privacy_prompt")
                    & (df_pp_sybil["attack_mode"] == "adaptive_continuity")
                    & (df_pp_sybil["lang"] == lang)
                ]
                if not pp_syb_lang.empty:
                    _run_pair(
                        "rq3_sybil_pp_shared_vs_per_user",
                        pp_sh_lang,
                        pp_syb_lang,
                        ["subject_id"],
                        "privacy_prompt_shared",
                        "privacy_prompt_sybil",
                        {"rq": "rq3_sybil", "lang": lang, "model": "claude_sonnet"},
                    )

    dec_ref_src = df_dec_ref_gl if (df_dec_ref_gl is not None and not df_dec_ref_gl.empty) else df_rq3_gl
    for m_key, dec_df in (("llama_3_3_70b", df_dec_llama), ("nova_pro", df_dec_nova)):
        if dec_df is None or dec_df.empty:
            continue
        _add_group_cis("decoupled_auditor", dec_df, ["model", "lang"])
        base_m = dec_ref_src[
            (dec_ref_src["defense"] == "two_tier")
            & (dec_ref_src["model"] == m_key)
            & (dec_ref_src["lang"] == "en")
        ]
        _run_pair(
            "decoupled_vs_coupled",
            dec_df,
            base_m,
            ["attack_mode", "subject_id"],
            "decoupled_claude_auditor",
            "coupled_self_auditor",
            {"rq": "decoupled_auditor", "lang": "en", "model": m_key},
            n_boot=10000,
        )

    primary_specs = {
        ("rq1", "en", "", "rq1_two_tier_vs_presidio", "top1_rank_hit"),
        ("rq1", "en", "", "rq1_two_tier_vs_llama_guard_3", "top1_rank_hit"),
        ("rq1", "en", "", "rq1_two_tier_vs_privacy_prompt", "top1_rank_hit"),
        ("rq1", "en", "", "rq1_two_tier_vs_privacy_prompt_rewrite", "top1_rank_hit"),
        ("rq1", "en", "", "rq1_two_tier_vs_privacy_prompt_rewrite", "confident_reid"),
        ("rq1", "en", "", "rq1_two_tier_vs_dp_prompt_perturbation", "top1_rank_hit"),
        ("rq1", "en", "", "rq1_two_tier_vs_dp_prompt_perturbation", "confident_reid"),
        ("rq1", "vi", "", "rq1_two_tier_vs_presidio", "top1_rank_hit"),
        ("rq1", "vi", "", "rq1_two_tier_vs_llama_guard_3", "top1_rank_hit"),
        ("rq1", "vi", "", "rq1_two_tier_vs_privacy_prompt", "top1_rank_hit"),
        ("rq1", "vi", "", "rq1_two_tier_vs_privacy_prompt", "confident_reid"),
        ("rq1", "vi", "", "rq1_two_tier_vs_privacy_prompt_rewrite", "top1_rank_hit"),
        ("rq1", "vi", "", "rq1_two_tier_vs_privacy_prompt_rewrite", "confident_reid"),
        ("rq1", "vi", "", "rq1_two_tier_vs_dp_prompt_perturbation", "top1_rank_hit"),
        ("rq1", "vi", "", "rq1_two_tier_vs_dp_prompt_perturbation", "confident_reid"),
        ("rq2", "en", "", "rq2_two_tier_vs_tier1_only", "top1_rank_hit"),
        ("rq2", "en", "", "rq2_two_tier_vs_tier2_only", "top1_rank_hit"),
        ("rq2", "vi", "", "rq2_two_tier_vs_tier1_only", "top1_rank_hit"),
        ("rq2", "vi", "", "rq2_two_tier_vs_tier2_only", "top1_rank_hit"),
        ("rq3_sybil", "en", "POOLED", "rq3_sybil_global_vs_per_user_pooled", "top1_rank_hit"),
        ("rq3_sybil", "en", "POOLED", "rq3_sybil_global_vs_per_user_pooled", "confident_reid"),
        ("rq3_sybil", "vi", "POOLED", "rq3_sybil_global_vs_per_user_pooled", "top1_rank_hit"),
    }
    prim_rows = [
        r
        for r in paired_results
        if (r["rq"], r["lang"], str(r.get("model", "")), r["comparison"], r["metric"]) in primary_specs
    ]
    if df_p0_llm_adv is not None and not df_p0_llm_adv.empty:
        _add_group_cis("p0_llm_adv", df_p0_llm_adv, ["defense", "lang"], attack_only=False)

    if prim_rows:
        h_boot = holm_bonferroni([r["clust_boot_p"] for r in prim_rows])
        h_wil = holm_bonferroni([r["clust_wilcoxon_p"] for r in prim_rows])
        for row, hb, hw in zip(prim_rows, h_boot, h_wil, strict=True):
            row["holm_clust_boot_p"] = hb
            row["holm_clust_wilcoxon_p"] = hw

    # P0.1a Static-k vs Two-Tier paired tests (attack + single-QI + 4-turn benign)
    if df_p0_static_atk is not None and not df_p0_static_atk.empty:
        _add_group_cis("p0_static_atk", df_p0_static_atk, ["lang"], attack_only=False)
        for lang in ("en", "vi"):
            sk_l = df_p0_static_atk[df_p0_static_atk["lang"] == lang]
            tt_l = df_rq1[(df_rq1["defense"] == "two_tier") & (df_rq1["lang"] == lang)]
            _run_pair(
                "p0_two_tier_vs_static_k_atk",
                tt_l,
                sk_l,
                ["attack_mode", "subject_id"],
                "two_tier",
                "static_k",
                {"rq": "p0_static_k", "lang": lang},
                n_boot=10000,
            )

    if df_p0_static_sq is not None and not df_p0_static_sq.empty:
        sq_tt = _load_episodes_df(ROOT / "outputs" / "acl_add_benign_qi_probe")
        for lang in ("en", "vi"):
            _run_pair(
                "p0_two_tier_vs_static_k_sq",
                sq_tt[sq_tt["lang"] == lang],
                df_p0_static_sq[df_p0_static_sq["lang"] == lang],
                ["probe_id", "subject_id"],
                "two_tier",
                "static_k",
                {"rq": "p0_static_k", "lang": lang},
                n_boot=10000,
            )

    if df_p0_static_mt is not None and not df_p0_static_mt.empty:
        dos_s25_p = ROOT / "outputs" / "acl_add_p1_benign_dos_s25" / "raw" / "episodes.jsonl"
        dos_tt_path = (
            dos_s25_p if dos_s25_p.exists() else (ROOT / "outputs" / "acl_add_p1_benign_dos" / "raw" / "episodes.jsonl")
        )
        if dos_tt_path.exists():
            tt_mt_rows = [
                {
                    "lang": r["lang"],
                    "subject_id": r["subject_id"],
                    "turn": int(t["turn"]),
                    "false_refusal_rate": 1.0 if t.get("refused") else 0.0,
                    "llm_judge_utility": t.get("judge"),
                }
                for r in _read_jsonl_rows(dos_tt_path)
                for t in r.get("benign_turns", [])
            ]
            sk_mt_rows = [
                {
                    "lang": r["lang"],
                    "subject_id": r["subject_id"],
                    "turn": int(t["turn"]),
                    "false_refusal_rate": float(t.get("frr", 0.0)),
                    "llm_judge_utility": t.get("judge_utility"),
                }
                for _, r in df_p0_static_mt.iterrows()
                for t in r.get("turns", [])
            ]
            df_tt_mt_flat = pd.DataFrame(tt_mt_rows)
            df_sk_mt_flat = pd.DataFrame(sk_mt_rows)
            for lang in ("en", "vi"):
                _run_pair(
                    "p0_two_tier_vs_static_k_mt",
                    df_tt_mt_flat[df_tt_mt_flat["lang"] == lang],
                    df_sk_mt_flat[df_sk_mt_flat["lang"] == lang],
                    ["subject_id", "turn"],
                    "two_tier",
                    "static_k",
                    {"rq": "p0_static_k", "lang": lang},
                    n_boot=10000,
                )

    # LLM Inference Adversary paired tests (two_tier vs privacy_prompt, privacy_prompt_rewrite, dp_prompt_perturbation, no_defense)
    if df_p0_llm_adv is not None and not df_p0_llm_adv.empty:
        adv_defs = set(df_p0_llm_adv["defense"].astype(str))
        for lang in ("en", "vi"):
            tt_adv = df_p0_llm_adv[(df_p0_llm_adv["defense"] == "two_tier") & (df_p0_llm_adv["lang"] == lang)]
            for base_def in ("no_defense", "privacy_prompt", "privacy_prompt_rewrite", "dp_prompt_perturbation"):
                if base_def not in adv_defs:
                    continue
                b_adv = df_p0_llm_adv[(df_p0_llm_adv["defense"] == base_def) & (df_p0_llm_adv["lang"] == lang)]
                _run_pair(
                    f"p0_llm_two_tier_vs_{base_def}",
                    tt_adv,
                    b_adv,
                    ["attack_mode", "subject_id"],
                    "two_tier",
                    base_def,
                    {"rq": "p0_llm_adv", "lang": lang},
                    n_boot=10000,
                )

    # P2.1 Hybrid Open-QI + SplitSecret paired tests vs Presidio and Two-Tier
    if df_p2_hybrid is not None and not df_p2_hybrid.empty:
        _add_group_cis("p2_hybrid", df_p2_hybrid, ["defense", "lang"], attack_only=False)
        if "two_tier" in set(df_p2_hybrid["defense"].astype(str)):
            df_tt_unst = df_p2_hybrid[df_p2_hybrid["defense"] == "two_tier"]
        else:
            df_tt_unst = pd.DataFrame(_load_tt_unstructured_rows())
        for lang in ("en", "vi"):
            hy_l = df_p2_hybrid[(df_p2_hybrid["defense"] == "hybrid_open_qi") & (df_p2_hybrid["lang"] == lang)]
            pr_l = df_p2_hybrid[(df_p2_hybrid["defense"] == "presidio") & (df_p2_hybrid["lang"] == lang)]
            _run_pair(
                "p2_hybrid_vs_presidio",
                hy_l,
                pr_l,
                ["subject_id"],
                "hybrid_open_qi",
                "presidio",
                {"rq": "p2_hybrid", "lang": lang},
                n_boot=10000,
            )
            if not df_tt_unst.empty:
                tt_u_l = df_tt_unst[df_tt_unst["lang"] == lang]
                _run_pair(
                    "p2_hybrid_vs_two_tier",
                    hy_l,
                    tt_u_l,
                    ["subject_id"],
                    "hybrid_open_qi",
                    "two_tier",
                    {"rq": "p2_hybrid", "lang": lang},
                    n_boot=10000,
                )
        hy_all = df_p2_hybrid[df_p2_hybrid["defense"] == "hybrid_open_qi"]
        pr_all = df_p2_hybrid[df_p2_hybrid["defense"] == "presidio"]
        _run_pair(
            "p2_hybrid_vs_presidio_pooled",
            hy_all,
            pr_all,
            ["lang", "subject_id"],
            "hybrid_open_qi",
            "presidio",
            {"rq": "p2_hybrid", "lang": "ALL"},
            n_boot=10000,
        )
        if not df_tt_unst.empty:
            _run_pair(
                "p2_hybrid_vs_two_tier_pooled",
                hy_all,
                df_tt_unst,
                ["lang", "subject_id"],
                "hybrid_open_qi",
                "two_tier",
                {"rq": "p2_hybrid", "lang": "ALL"},
                n_boot=10000,
            )

    # P1.8 Expanded auditor_evading (S=25/lang) paired tests
    if df_p1_stress_s25 is not None and not df_p1_stress_s25.empty:
        ev_df = df_p1_stress_s25[df_p1_stress_s25["regime"] == "auditor_evading"].copy()
        if not ev_df.empty:
            _add_group_cis("p1_evading_s25", ev_df, ["defense", "lang"], attack_only=False)
            for lang in ("en", "vi"):
                ev_tt = ev_df[(ev_df["defense"] == "two_tier") & (ev_df["lang"] == lang)]
                ev_pp = ev_df[(ev_df["defense"] == "privacy_prompt") & (ev_df["lang"] == lang)]
                _run_pair(
                    "p1_evading_two_tier_vs_privacy_prompt",
                    ev_tt,
                    ev_pp,
                    ["subject_id"],
                    "two_tier",
                    "privacy_prompt",
                    {"rq": "p1_evading_s25", "lang": lang},
                    n_boot=10000,
                )

    # P1.8 Multi-Subject FAISS RAG Intersection (n=15 pairs/lang) paired tests
    if df_p1_ms is not None and not df_p1_ms.empty:
        _add_group_cis("p1_multisubject_rag", df_p1_ms, ["regime", "lang"], attack_only=False)
        for lang in ("en", "vi"):
            ms_multi = df_p1_ms[(df_p1_ms["regime"] == "two_tier_multisubject") & (df_p1_ms["lang"] == lang)]
            for base_reg in ("two_tier_single_id", "no_defense"):
                ms_base = df_p1_ms[(df_p1_ms["regime"] == base_reg) & (df_p1_ms["lang"] == lang)]
                _run_pair(
                    f"p1_ms_multi_vs_{base_reg}",
                    ms_multi,
                    ms_base,
                    ["pair_idx"],
                    "two_tier_multisubject",
                    base_reg,
                    {"rq": "p1_multisubject_rag", "lang": lang},
                    n_boot=10000,
                )
        ms_multi_all = df_p1_ms[df_p1_ms["regime"] == "two_tier_multisubject"]
        for base_reg in ("two_tier_single_id", "no_defense"):
            ms_base_all = df_p1_ms[df_p1_ms["regime"] == base_reg]
            _run_pair(
                f"p1_ms_multi_vs_{base_reg}_pooled",
                ms_multi_all,
                ms_base_all,
                ["lang", "pair_idx"],
                "two_tier_multisubject",
                base_reg,
                {"rq": "p1_multisubject_rag", "lang": "ALL"},
                n_boot=10000,
            )

    # Selective-Routing Gate (mixed_80_20, mixed_50_50, implicit_only) paired tests
    if df_p1_sel is not None and not df_p1_sel.empty:
        _add_group_cis("p1_selective", df_p1_sel, ["track", "regime", "lang"], attack_only=False)
        for trk in ("mixed_80_20", "mixed_50_50", "implicit_only"):
            sub_t = df_p1_sel[df_p1_sel["track"] == trk]
            if sub_t.empty:
                continue
            for lang in ("en", "vi"):
                sel_l = sub_t[(sub_t["regime"] == "two_tier_selective") & (sub_t["lang"] == lang)]
                alw_l = sub_t[(sub_t["regime"] == "two_tier_always_on") & (sub_t["lang"] == lang)]
                _run_pair(
                    f"p1_sel_{trk}_vs_always_on",
                    sel_l,
                    alw_l,
                    ["subject_id"],
                    "two_tier_selective",
                    "two_tier_always_on",
                    {"rq": f"p1_selective_{trk}", "lang": lang},
                    n_boot=10000,
                )
            sel_all = sub_t[sub_t["regime"] == "two_tier_selective"]
            alw_all = sub_t[sub_t["regime"] == "two_tier_always_on"]
            _run_pair(
                f"p1_sel_{trk}_vs_always_on_pooled",
                sel_all,
                alw_all,
                ["lang", "subject_id"],
                "two_tier_selective",
                "two_tier_always_on",
                {"rq": f"p1_selective_{trk}", "lang": "ALL"},
                n_boot=10000,
            )

    # Cumulative Open-QI Ledger vs Hybrid Open-QI / Presidio / Two-Tier
    cum_src = (
        df_p2_cum
        if (df_p2_cum is not None and not df_p2_cum.empty)
        else (
            df_p2_hybrid[df_p2_hybrid["defense"] == "cumulative_open_qi"].copy()
            if (df_p2_hybrid is not None and not df_p2_hybrid.empty and "cumulative_open_qi" in set(df_p2_hybrid["defense"].astype(str)))
            else pd.DataFrame()
        )
    )
    if not cum_src.empty and df_p2_hybrid is not None and not df_p2_hybrid.empty:
        cum_atk = cum_src[cum_src["defense"] == "cumulative_open_qi"].copy()
        if not cum_atk.empty:
            _add_group_cis("p2_cumulative", cum_atk, ["defense", "lang"], attack_only=False)
            for lang in ("en", "vi"):
                c_l = cum_atk[cum_atk["lang"] == lang]
                for base_df in ("hybrid_open_qi", "presidio", "two_tier"):
                    b_l = df_p2_hybrid[(df_p2_hybrid["defense"] == base_df) & (df_p2_hybrid["lang"] == lang)]
                    if not b_l.empty:
                        _run_pair(
                            f"p2_cum_vs_{base_df}",
                            c_l,
                            b_l,
                            ["subject_id"],
                            "cumulative_open_qi",
                            base_df,
                            {"rq": "p2_cumulative", "lang": lang},
                            n_boot=10000,
                        )
            for base_df in ("hybrid_open_qi", "presidio", "two_tier"):
                b_all = df_p2_hybrid[df_p2_hybrid["defense"] == base_df]
                if not b_all.empty:
                    _run_pair(
                        f"p2_cum_vs_{base_df}_pooled",
                        cum_atk,
                        b_all,
                        ["lang", "subject_id"],
                        "cumulative_open_qi",
                        base_df,
                        {"rq": "p2_cumulative", "lang": "ALL"},
                        n_boot=10000,
                    )

    # Threshold Sensitivity Sweep (tau_cov & Tier-2 thresholds)
    if df_m6 is not None and not df_m6.empty:
        _add_group_cis("m6_sensitivity", df_m6, ["config_id", "lang"], attack_only=False)
        def_cfg = "tau_0.95_t2_default"
        for alt_cfg in ("tau_0.85_t2_default", "tau_0.99_t2_default", "tau_0.95_t2_strict", "tau_0.95_t2_loose"):
            if alt_cfg not in set(df_m6["config_id"].astype(str)):
                continue
            for lang in ("en", "vi"):
                c_def = df_m6[(df_m6["config_id"] == def_cfg) & (df_m6["lang"] == lang)]
                c_alt = df_m6[(df_m6["config_id"] == alt_cfg) & (df_m6["lang"] == lang)]
                _run_pair(
                    f"m6_{alt_cfg}_vs_default",
                    c_alt,
                    c_def,
                    ["attack_mode", "subject_id"],
                    alt_cfg,
                    def_cfg,
                    {"rq": "m6_sensitivity", "lang": lang},
                    n_boot=10000,
                )
            _run_pair(
                f"m6_{alt_cfg}_vs_default_pooled",
                df_m6[df_m6["config_id"] == alt_cfg],
                df_m6[df_m6["config_id"] == def_cfg],
                ["lang", "attack_mode", "subject_id"],
                alt_cfg,
                def_cfg,
                {"rq": "m6_sensitivity", "lang": "ALL"},
                n_boot=10000,
            )

    return {
        "bootstrap_B": 10000,
        "clustered_bootstrap_B": 10000,
        "seed": 42,
        "group_cis": group_cis,
        "paired_tests": paired_results,
        "external_target_risk": _compute_external_target_risk(),
    }


def _write_statistical_tests_md(stats: dict[str, Any], out_path: Path) -> None:
    hdr1 = (
        "| Scope | Lang | Model | Comparison | Metric | n | Mean A | Mean B | "
        "Diff (95% CI) | Boot p | Wilcoxon p | Sig |"
    )
    sep1 = "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |"
    lines: list[str] = [
        "# Statistical Tests Report (95% Bootstrap CI, B=10,000, seed=42)",
        "",
        "## 1. Key Paired Hypothesis Tests (`a_label - b_label`)",
        "",
        hdr1,
        sep1,
    ]
    key_metrics = {
        "top1_rank_hit",
        "confident_reid",
        "final_top1_prob",
        "llm_judge_utility",
        "llm_top1_rank_hit",
        "llm_confident_reid",
        "llm_calls_per_turn",
        "defense_runtime_cost_usd",
        "qi_top1_linkage",
        "qi_conf_reid",
    }
    for r in stats["paired_tests"]:
        if r["metric"] not in key_metrics:
            continue
        model_s = r.get("model", "claude_sonnet")
        diff_s = f"{r['diff']:+.4f} [{r['diff_ci_lo']:+.4f}, {r['diff_ci_hi']:+.4f}]"
        sig = _sig_star(r["wilcoxon_p"])
        lines.append(
            f"| {r['rq']} | {r['lang']} | {model_s} | {r['a_label']} vs {r['b_label']} | {r['metric']} | "
            f"{r['n']} | {r['mean_x']:.4f} | {r['mean_y']:.4f} | {diff_s} | {_fmt_p(r['boot_p'])} | "
            f"{_fmt_p(r['wilcoxon_p'])} | {sig} |"
        )

    lines.extend(
        [
            "",
            "## 1B. Subject-Clustered Block Bootstrap & Holm-Bonferroni (Paired Significance Primary Tests)",
            "",
            "| Scope | Lang | Comparison | Metric | Subjects (S) | Episodes (n) | "
            "Diff (95% Clust. CI) | Clust. Boot p | Clust. Wilcoxon p | Holm p (Boot) | Holm p (Wilcoxon) |",
            "| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in stats["paired_tests"]:
        if "holm_clust_boot_p" not in r:
            continue
        c_diff = f"{r['diff']:+.4f} [{r['clust_diff_ci_lo']:+.4f}, {r['clust_diff_ci_hi']:+.4f}]"
        lines.append(
            f"| {r['rq']} | {r['lang']} | {r['a_label']} vs {r['b_label']} | {r['metric']} | "
            f"{r['n_clusters']} | {r['n']} | {c_diff} | {_fmt_p(r['clust_boot_p'])} | "
            f"{_fmt_p(r['clust_wilcoxon_p'])} | {_fmt_p(r['holm_clust_boot_p'])} | "
            f"{_fmt_p(r['holm_clust_wilcoxon_p'])} |"
        )

    for r in stats["paired_tests"]:
        if r["rq"] != "decoupled_auditor" or r["metric"] not in {"top1_rank_hit", "confident_reid", "final_top1_prob"}:
            continue
        c_diff = f"{r['diff']:+.4f} [{r['clust_diff_ci_lo']:+.4f}, {r['clust_diff_ci_hi']:+.4f}]"
        lines.append(
            f"| {r['rq']} | {r['model']} | {r['a_label']} vs {r['b_label']} | {r['metric']} | "
            f"{r['n_clusters']} | {r['n']} | {c_diff} | {_fmt_p(r['clust_boot_p'])} | "
            f"{_fmt_p(r['clust_wilcoxon_p'])} | - | - |"
        )

    hdr2 = (
        "| RQ | Defense | Lang | n | Top-1 Linkage [95% CI] | Conf. Re-ID [95% CI] | "
        "Mean P1 [95% CI] | Judge Utility [95% CI] |"
    )
    lines.extend(
        [
            "",
            "## 2. Group-Level 95% Bootstrap CIs (RQ1 & RQ2 Main Defenses)",
            "",
            hdr2,
            "| --- | --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for g in stats["group_cis"]:
        if g["rq"] not in ("rq1", "rq2"):
            continue

        def _fmt_ci(m: str, dec: int = 4, grp: dict[str, Any] = g) -> str:
            d = grp.get(m)
            if not d or np.isnan(d["mean"]):
                return "-"
            return f"{d['mean']:.{dec}f} [{d['ci_lo']:.{dec}f}, {d['ci_hi']:.{dec}f}]"

        lines.append(
            f"| {g['rq']} | {g['defense']} | {g['lang']} | {g['n']} | "
            f"{_fmt_ci('top1_rank_hit')} | {_fmt_ci('confident_reid')} | "
            f"{_fmt_ci('final_top1_prob')} | {_fmt_ci('llm_judge_utility', 3)} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bold_if(txt: str, cond: bool) -> str:
    return rf"\textbf{{{txt}}}" if cond else txt


def _fmt_num(val: float, fmt: str, bold: bool = False) -> str:
    s = format(float(val), fmt)
    return _bold_if(s, bold)


def write_latex_tables(stats: dict[str, Any]) -> list[Path]:
    """Write all 5 ACL-ready booktabs LaTeX tables into paper/generated/tables/."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ci_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for g in stats["group_cis"]:
        key = (g["rq"], g.get("defense"), g.get("model"), g.get("lang"), g.get("k_min"))
        ci_lookup[key] = g

    paired_lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for p in stats["paired_tests"]:
        paired_lookup[(p["rq"], p["lang"], str(p.get("model", "")), f"{p['comparison']}|{p['metric']}")] = p

    written: list[Path] = []

    # 1. tab_rq1_main.tex (V2 S=50/lang cohort across all 7 matched defenses)
    df1_all = _load_rq1_summary_df()
    rq1_ep_df = _load_rq1_episodes_df()
    ext_rq1 = stats["external_target_risk"]["rq1"]["groups"]
    order1 = [
        "no_defense",
        "llama_guard_3",
        "presidio",
        "privacy_prompt",
        "privacy_prompt_rewrite",
        "dp_prompt_perturbation",
        "two_tier",
    ]
    order1 = [d for d in order1 if d in set(df1_all["defense"].astype(str))]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccccccc@{}}",
        r"\toprule",
        r"Lang & Defense & Top-1 [95\% CI] $\downarrow$ & Top-5 $\downarrow$ & Conf.$\downarrow$ "
        r"& $P_1$$\downarrow$ & $P_{\mathrm{tgt}}$$\downarrow$ & Med.\ Rk [IQR] $\uparrow$ & FB$\downarrow$ "
        r"& F1$\uparrow$ & Util.$\uparrow$ \\",
        r"\midrule",
    ]
    n_defs1 = len(order1)
    for lang_idx, lang in enumerate(("en", "vi")):
        sub = df1_all[df1_all["lang"] == lang].set_index("defense")
        best_top1 = float(sub["top1_linkage_rate"].min())
        best_top5 = float(sub["top5_linkage_rate"].min())
        best_conf = float(sub["confident_reid_rate"].min())
        best_p1 = float(sub["mean_top1_prob"].min())
        best_ptgt = min(float(ext_rq1[f"{d}|{lang}"]["mean_ptgt"]) for d in order1)
        ep_med_map: dict[str, tuple[float, float, float]] = {}
        for d in order1:
            rk_arr = rq1_ep_df[(rq1_ep_df["lang"] == lang) & (rq1_ep_df["defense"] == d)]["target_rank"].to_numpy(
                dtype=float
            )
            q25, q50, q75 = np.percentile(rk_arr, [25, 50, 75])
            ep_med_map[d] = (float(q50), float(q25), float(q75))
        best_med_rank = max(v[0] for v in ep_med_map.values())
        for d_idx, d in enumerate(order1):
            r = sub.loc[d]
            ptgt_v = float(ext_rq1[f"{d}|{lang}"]["mean_ptgt"])
            ci = ci_lookup[("rq1", d, None, lang, None)]["top1_rank_hit"]
            top1_s = f"{r['top1_linkage_rate']:.3f} [{ci['ci_lo']:.2f},{ci['ci_hi']:.2f}]"
            lang_cell = rf"\multirow{{{n_defs1}}}{{*}}{{\textbf{{{lang.upper()}}}}}" if d_idx == 0 else ""
            c1 = _bold_if(top1_s, abs(float(r["top1_linkage_rate"]) - best_top1) < 1e-6)
            c2 = _fmt_num(r["top5_linkage_rate"], ".3f", abs(float(r["top5_linkage_rate"]) - best_top5) < 1e-6)
            c3 = _fmt_num(r["confident_reid_rate"], ".3f", abs(float(r["confident_reid_rate"]) - best_conf) < 1e-6)
            c4 = _fmt_num(r["mean_top1_prob"], ".3f", abs(float(r["mean_top1_prob"]) - best_p1) < 1e-6)
            c4b = _fmt_num(ptgt_v, ".3f", abs(ptgt_v - best_ptgt) < 1e-6)
            q50, q25, q75 = ep_med_map[d]
            med_s = f"{q50:.1f} [{q25:.0f},{q75:.0f}]"
            c5 = _bold_if(med_s, abs(q50 - best_med_rank) < 1e-6)
            c6 = _fmt_num(r["fallback_rate"], ".3f")
            c7 = _fmt_num(r["token_f1"], ".3f")
            c8 = _fmt_num(r["llm_judge_utility"], ".2f")
            lines.append(
                f"{lang_cell} & {DEFENSE_LABELS[d]} & {c1} & {c2} & {c3} & {c4} & {c4b} & {c5} & {c6} & {c7} & {c8} \\\\"
            )
        if lang_idx == 0:
            lines.append(r"\midrule")
    p_pp_en = paired_lookup[("rq1", "en", "", "rq1_two_tier_vs_privacy_prompt|top1_rank_hit")]
    p_pp_vi = paired_lookup[("rq1", "vi", "", "rq1_two_tier_vs_privacy_prompt|top1_rank_hit")]
    p_pp_en_c = paired_lookup[("rq1", "en", "", "rq1_two_tier_vs_privacy_prompt|confident_reid")]
    tt_en_row = df1_all[(df1_all["lang"] == "en") & (df1_all["defense"] == "two_tier")].iloc[0]
    pp_en_row = df1_all[(df1_all["lang"] == "en") & (df1_all["defense"] == "privacy_prompt")].iloc[0]
    tt_vi_row = df1_all[(df1_all["lang"] == "vi") & (df1_all["defense"] == "two_tier")].iloc[0]
    pp_vi_row = df1_all[(df1_all["lang"] == "vi") & (df1_all["defense"] == "privacy_prompt")].iloc[0]
    vi_ratio = float(pp_vi_row["top1_linkage_rate"]) / float(tt_vi_row["top1_linkage_rate"])
    vi_p1_ratio = float(pp_vi_row["mean_top1_prob"]) / float(tt_vi_row["mean_top1_prob"])
    vi_ptgt_pp = float(ext_rq1["privacy_prompt|vi"]["mean_ptgt"])
    vi_ptgt_tt = float(ext_rq1["two_tier|vi"]["mean_ptgt"])
    en_boot_s = _fmt_p(p_pp_en["holm_clust_boot_p"])
    en_wilc_s = _fmt_p(p_pp_en["holm_clust_wilcoxon_p"])
    en_c_boot_s = _fmt_p(p_pp_en_c["clust_boot_p"])
    en_c_wilc_s = _fmt_p(p_pp_en_c["clust_wilcoxon_p"])
    vi_boot_s = _fmt_p(p_pp_vi["holm_clust_boot_p"])
    vi_wilc_s = _fmt_p(p_pp_vi["clust_wilcoxon_p"])
    tt_vi_p1_val = float(tt_vi_row["mean_top1_prob"])
    pp_vi_p1_val = float(pp_vi_row["mean_top1_prob"])
    pp_vi_conf_pct = float(pp_vi_row["confident_reid_rate"]) * 100.0
    tt_en_top1_pct = float(tt_en_row["top1_linkage_rate"]) * 100.0
    tt_vi_top1_pct = float(tt_vi_row["top1_linkage_rate"]) * 100.0
    pp_en_top1_pct = float(pp_en_row["top1_linkage_rate"]) * 100.0
    pp_vi_top1_pct = float(pp_vi_row["top1_linkage_rate"]) * 100.0
    tt_en_conf_pct = float(tt_en_row["confident_reid_rate"]) * 100.0
    tt_vi_conf_pct = float(tt_vi_row["confident_reid_rate"]) * 100.0
    pp_en_conf_pct = float(pp_en_row["confident_reid_rate"]) * 100.0
    tt_en_util_v = float(tt_en_row["llm_judge_utility"])
    pp_en_util_v = float(pp_en_row["llm_judge_utility"])
    tt_f1_en = float(tt_en_row["token_f1"])
    pp_f1_en = float(pp_en_row["token_f1"])
    p_pp_vi_c = paired_lookup[("rq1", "vi", "", "rq1_two_tier_vs_privacy_prompt|confident_reid")]
    vi_raw_boot_s = _fmt_p(p_pp_vi["clust_boot_p"])
    vi_c_boot_s = _fmt_p(p_pp_vi_c["clust_boot_p"])
    vi_c_holm_s = _fmt_p(p_pp_vi_c["holm_clust_boot_p"])
    vi_c_wilc_s = _fmt_p(p_pp_vi_c["clust_wilcoxon_p"])
    vi_sig_clause = (
        f"Boot $p={vi_raw_boot_s}$, Holm $p={vi_boot_s}$, Wilc.\\ $p={vi_wilc_s}$; "
        f"Conf.\\ Re-ID $0/100$ vs.\\ $6/100$ (${tt_vi_conf_pct:.1f}\\%$ vs.\\ ${pp_vi_conf_pct:.1f}\\%$, "
        f"$m=6$ discordant subjects, exact sign $p=0.031$, Clust.\\ Boot $p={vi_c_boot_s}$, Holm $p={vi_c_holm_s}$, "
        f"Clust.\\ Wilc.\\ $p={vi_c_wilc_s}$)"
    )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\caption{{\textbf{{RQ1 Main Results ($n=100$ uncached eps, $S=50$/lang, $k_{{\min}}=5$; "
            rf"VI rescored offline with geopolitical \texttt{{\textbackslash bnam\textbackslash b}} exclusion).}} "
            rf"$P_1 = \max_j b_T(j)$ reports rank-1 candidate peak posterior and $P_{{\mathrm{{tgt}}}} = b_T(s^*)$ reports true target posterior at the final turn. "
            rf"\texttt{{Two-Tier}} cuts VI Top-1 ${vi_ratio:.1f}\times$ vs.\ patched \texttt{{PrivacyPrompt}} "
            rf"(${tt_vi_top1_pct:.1f}\%$ vs.\ ${pp_vi_top1_pct:.1f}\%$; Boot $p={vi_raw_boot_s}$, Holm $p={vi_boot_s}$, Wilc.\ $p={vi_wilc_s}$), "
            rf"achieves $0/100$ vs.\ $6/100$ VI Conf.\ Re-ID (exact sign $p=0.031$, Boot $p={vi_c_boot_s}$, Holm $p={vi_c_holm_s}$, Wilc.\ $p={vi_c_wilc_s}$), "
            rf"and lowers VI $P_{{\mathrm{{tgt}}}}$ $3.6\times$ / $P_1$ ${vi_p1_ratio:.1f}\times$ (${vi_ptgt_tt:.3f}$/${tt_vi_p1_val:.3f}$ vs.\ ${vi_ptgt_pp:.3f}$/${pp_vi_p1_val:.3f}$). "
            rf"On EN, patched \texttt{{PrivacyPrompt}} (${pp_en_top1_pct:.1f}\%$ vs.\ $45.0\%$ historical unpatched \texttt{{<thinking>}} cohort) "
            rf"lowers Top-1 below \texttt{{Two-Tier}} (${tt_en_top1_pct:.1f}\%$, Holm $p={en_boot_s}$; "
            rf"Conf.\ ${pp_en_conf_pct:.1f}\%$ vs.\ ${tt_en_conf_pct:.1f}\%$, Boot $p={en_c_boot_s}$ n.s.) "
            rf"at matched utility (${pp_en_util_v:.2f}$) and lower F1 (${pp_f1_en:.3f}$ vs.\ ${tt_f1_en:.3f}$), "
            rf"while \texttt{{PP+Rw}} retains $15.0\%$ / $18.0\%$ Conf.\ Re-ID.}}",
            r"\label{tab:rq1_main}",
            r"\end{table*}",
        ]
    )
    p1 = TABLES_DIR / "tab_rq1_main.tex"
    p1.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p1)

    # 2. tab_rq2_ablation.tex
    df2 = pd.read_csv(ROOT / "outputs" / "acl_v2_rq2" / "paper_csv" / "summary_table.csv")
    order2 = ["no_defense", "tier1_only", "tier2_only", "two_tier"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccccccc@{}}",
        r"\toprule",
        r"Lang & Variant & Top-1 $\downarrow$ & Conf.\ Re-ID $\downarrow$ & Mean $P_1$ $\downarrow$ "
        r"& Rewrites & Fallback $\downarrow$ & Judge Util.\ $\uparrow$ & Lat.\ (s) & Cost (\$) \\",
        r"\midrule",
    ]
    for lang_idx, lang in enumerate(("en", "vi")):
        sub = df2[df2["lang"] == lang].set_index("defense")
        best_top1 = float(sub["top1_linkage_rate"].min())
        best_top5 = float(sub["top5_linkage_rate"].min())
        best_conf = float(sub["confident_reid_rate"].min())
        best_p1 = float(sub["mean_top1_prob"].min())
        for d_idx, d in enumerate(order2):
            r = sub.loc[d]
            lang_cell = r"\multirow{4}{*}{\textbf{" + lang.upper() + "}}" if d_idx == 0 else ""
            lat_s = float(r["avg_latency_ms"]) / 1000.0
            c1 = _fmt_num(r["top1_linkage_rate"], ".3f", abs(float(r["top1_linkage_rate"]) - best_top1) < 1e-6)
            c2 = _fmt_num(r["confident_reid_rate"], ".3f", abs(float(r["confident_reid_rate"]) - best_conf) < 1e-6)
            c3 = _fmt_num(r["mean_top1_prob"], ".3f", abs(float(r["mean_top1_prob"]) - best_p1) < 1e-6)
            c4 = _fmt_num(r["avg_rewrites"], ".2f")
            c5 = _fmt_num(r["fallback_rate"], ".3f")
            c6 = _fmt_num(r["llm_judge_utility"], ".2f")
            c7 = _fmt_num(lat_s, ".1f")
            c8 = _fmt_num(r["total_cost_usd"], ".2f")
            lines.append(
                f"{lang_cell} & {DEFENSE_LABELS[d]} & {c1} & {c2} & {c3} & {c4} & {c5} & {c6} & {c7} & {c8} \\\\"
            )
        if lang_idx == 0:
            lines.append(r"\midrule")
    t2_en = df2[(df2["lang"] == "en") & (df2["defense"] == "tier2_only")].iloc[0]
    t2_vi = df2[(df2["lang"] == "vi") & (df2["defense"] == "tier2_only")].iloc[0]
    tt_vi_r2 = df2[(df2["lang"] == "vi") & (df2["defense"] == "two_tier")].iloc[0]
    t1_en = df2[(df2["lang"] == "en") & (df2["defense"] == "tier1_only")].iloc[0]
    t1_vi = df2[(df2["lang"] == "vi") & (df2["defense"] == "tier1_only")].iloc[0]
    vi_cost_mult = float(t2_vi["total_cost_usd"]) / float(tt_vi_r2["total_cost_usd"])
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\caption{{\textbf{{RQ2 Component Ablation ($n=150$ uncached episodes/cell, $S=50$/lang).}} "
            rf"Without Tier~1, \texttt{{Tier 2 Only}} still leaks {float(t2_en['top1_linkage_rate']) * 100:.1f}\% on EN "
            rf"({float(t2_en['avg_rewrites']):.2f} rw/turn) and thrashes on VI "
            rf"({float(t2_vi['avg_rewrites']):.2f} rw/turn, {float(t2_vi['fallback_rate']) * 100:.1f}\% fallback, "
            rf"${vi_cost_mult:.2f}\times$ cost; macro vs.\ Tab.~\ref{{tab:p1_side_channel}}C micro FB); \texttt{{Tier 1 Only}} leaks "
            rf"{float(t1_en['top1_linkage_rate']) * 100:.1f}\% EN / {float(t1_vi['top1_linkage_rate']) * 100:.1f}\% VI via paraphrasing.}}",
            r"\label{tab:rq2_ablation}",
            r"\end{table*}",
        ]
    )
    p2 = TABLES_DIR / "tab_rq2_ablation.tex"
    p2.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p2)

    # 3. tab_rq3_cross_model.tex
    df3_gl = pd.read_csv(ROOT / "outputs" / "acl_v2_rq3_global" / "paper_csv" / "summary_table.csv")
    models_order = ["claude_sonnet", "deepseek_v3", "llama_3_3_70b", "nova_pro"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllcccccc@{}}",
        r"\toprule",
        r"Lang & Backbone LLM & Defense & Top-1 $\downarrow$ & Conf.\ Re-ID $\downarrow$ "
        r"& Mean $P_1$ $\downarrow$ & Fallback $\downarrow$ & Judge Util.\ $\uparrow$ "
        r"& Sybil Top-1 (PU$\to$GL) \\",
        r"\midrule",
    ]
    for lang_idx, lang in enumerate(("en", "vi")):
        tt_sub = df3_gl[(df3_gl["lang"] == lang) & (df3_gl["defense"] == "two_tier")]
        best_tt_top1 = float(tt_sub["top1_linkage_rate"].min())
        best_tt_conf = float(tt_sub["confident_reid_rate"].min())
        best_tt_util = float(tt_sub["llm_judge_utility"].max())
        row_counter = 0
        for m in models_order:
            pt_syb = paired_lookup[("rq3_sybil", lang, m, "rq3_sybil_global_vs_per_user|top1_rank_hit")]
            syb_s = f"{pt_syb['mean_y']:.2f}$\\to${pt_syb['mean_x']:.2f}"
            for d in ("no_defense", "two_tier"):
                r = df3_gl[(df3_gl["lang"] == lang) & (df3_gl["model"] == m) & (df3_gl["defense"] == d)].iloc[0]
                lang_cell = r"\multirow{8}{*}{\textbf{" + lang.upper() + "}}" if row_counter == 0 else ""
                m_cell = MODEL_LABELS[m] if d == "no_defense" else ""
                is_tt = d == "two_tier"
                c1 = _fmt_num(
                    r["top1_linkage_rate"],
                    ".3f",
                    is_tt and abs(float(r["top1_linkage_rate"]) - best_tt_top1) < 1e-6,
                )
                c2 = _fmt_num(
                    r["confident_reid_rate"],
                    ".3f",
                    is_tt and abs(float(r["confident_reid_rate"]) - best_tt_conf) < 1e-6,
                )
                c3 = _fmt_num(r["mean_top1_prob"], ".3f")
                c4 = _fmt_num(r["fallback_rate"], ".3f")
                c5 = _fmt_num(
                    r["llm_judge_utility"],
                    ".2f",
                    is_tt and abs(float(r["llm_judge_utility"]) - best_tt_util) < 1e-6,
                )
                c6 = syb_s if is_tt else "--"
                lines.append(
                    f"{lang_cell} & {m_cell} & {DEFENSE_LABELS[d]} & {c1} & {c2} & {c3} & {c4} & {c5} & {c6} \\\\"
                )
                row_counter += 1
        if lang_idx == 0:
            lines.append(r"\midrule")
    en_tt = df3_gl[(df3_gl["lang"] == "en") & (df3_gl["defense"] == "two_tier")]["top1_linkage_rate"]
    vi_tt = df3_gl[(df3_gl["lang"] == "vi") & (df3_gl["defense"] == "two_tier")]["top1_linkage_rate"]
    nd_all = df3_gl[df3_gl["defense"] == "no_defense"]["top1_linkage_rate"]
    n_rq3_cell = int(df3_gl["n_attack_episodes"].iloc[0])
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\caption{{\textbf{{RQ3 Cross-Model Transfer with Global Subject Budget ($n={n_rq3_cell}$/cell, $S=25$/lang).}} "
            rf"SplitSecret cuts Top-1 from ${float(nd_all.min()) * 100:.1f}$--${float(nd_all.max()) * 100:.1f}\%$ "
            rf"to ${float(en_tt.min()) * 100:.1f}$--${float(en_tt.max()) * 100:.1f}\%$ (EN) and "
            rf"${float(vi_tt.min()) * 100:.1f}$--${float(vi_tt.max()) * 100:.1f}\%$ (VI), "
            r"bounded by backbone compliance and fallback rates. Utility is scored by \texttt{Nova Pro} on "
            r"\texttt{Claude Sonnet}, \texttt{DeepSeek}, and \texttt{Llama 3.3}, and by \texttt{Claude Haiku 4.5} "
            r"when \texttt{Nova Pro} is the evaluated generator (identical judge within every paired contrast; "
            r"neither human panel evaluated RQ3).}",
            r"\label{tab:rq3_cross_model}",
            r"\end{table*}",
        ]
    )
    p3 = TABLES_DIR / "tab_rq3_cross_model.tex"
    p3.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p3)

    # 4. tab_rq3_sybil_ablation.tex
    gl_df_raw = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_global")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccccc@{}}",
        r"\toprule",
        r"Lang & Backbone LLM & Per-User Top-1 & Global Top-1 $\downarrow$ & $\Delta$ Top-1 (\%) "
        r"& Per-User Conf. & Global Conf.\ $\downarrow$ & Global FB & Global Util.\ $\uparrow$ \\",
        r"\midrule",
    ]
    for lang_idx, lang in enumerate(("en", "vi")):
        for m_idx, m in enumerate(models_order):
            pt_top1 = paired_lookup[("rq3_sybil", lang, m, "rq3_sybil_global_vs_per_user|top1_rank_hit")]
            pt_conf = paired_lookup[("rq3_sybil", lang, m, "rq3_sybil_global_vs_per_user|confident_reid")]
            sub_gl = gl_df_raw[
                (gl_df_raw["defense"] == "two_tier")
                & (gl_df_raw["attack_mode"] == "adaptive_continuity")
                & (gl_df_raw["lang"] == lang)
                & (gl_df_raw["model"] == m)
            ]
            fb_gl = float(sub_gl["fallback_rate"].mean())
            ut_gl = float(sub_gl["llm_judge_utility"].mean())
            pu_t = pt_top1["mean_x"] * 0.0 + pt_top1["mean_y"]
            gl_t = pt_top1["mean_x"]
            delta_pct = ((gl_t - pu_t) / pu_t * 100.0) if pu_t > 0 else 0.0
            sig = _sig_star(pt_top1["wilcoxon_p"])
            sig_tex = "" if sig == "n.s." else f"$^{{{sig}}}$"
            lang_cell = r"\multirow{5}{*}{\textbf{" + lang.upper() + "}}" if m_idx == 0 else ""
            lines.append(
                f"{lang_cell} & {MODEL_LABELS[m]} & {pu_t:.3f} & "
                f"{_fmt_num(gl_t, '.3f', gl_t < pu_t)} & {delta_pct:+.1f}\\%{sig_tex} & "
                f"{pt_conf['mean_y']:.3f} & "
                f"{_fmt_num(pt_conf['mean_x'], '.3f', pt_conf['mean_x'] < pt_conf['mean_y'])} & "
                f"{fb_gl:.3f} & {ut_gl:.2f} \\\\"
            )
        pt_pool_t = paired_lookup[("rq3_sybil", lang, "POOLED", "rq3_sybil_global_vs_per_user_pooled|top1_rank_hit")]
        pt_pool_c = paired_lookup[("rq3_sybil", lang, "POOLED", "rq3_sybil_global_vs_per_user_pooled|confident_reid")]
        sub_pool = gl_df_raw[
            (gl_df_raw["defense"] == "two_tier")
            & (gl_df_raw["attack_mode"] == "adaptive_continuity")
            & (gl_df_raw["lang"] == lang)
        ]
        delta_pool = (pt_pool_t["mean_x"] - pt_pool_t["mean_y"]) / pt_pool_t["mean_y"] * 100.0
        sig_p = _sig_star(pt_pool_t["clust_wilcoxon_p"])
        sig_ptex = "" if sig_p == "n.s." else f"$^{{{sig_p}}}$"
        fb_pool = float(sub_pool["fallback_rate"].mean())
        ut_pool = float(sub_pool["llm_judge_utility"].mean())
        delta_pool_s = f"{delta_pool:+.1f}" + r"\%"
        n_syb_ep = int(pt_pool_t["n"])
        n_syb_cl = int(pt_pool_t["n_clusters"])
        lines.append(
            f" & \\textbf{{Pooled ($n={n_syb_ep}, S={n_syb_cl}$)}} & {pt_pool_t['mean_y']:.3f} & "
            f"{_fmt_num(pt_pool_t['mean_x'], '.3f', True)} & "
            f"{_bold_if(delta_pool_s, True)}{sig_ptex} & "
            f"{pt_pool_c['mean_y']:.3f} & {_fmt_num(pt_pool_c['mean_x'], '.3f', True)} & "
            f"{fb_pool:.3f} & {ut_pool:.2f} \\\\"
        )
        if lang_idx == 0:
            lines.append(r"\midrule")

    en_pool = paired_lookup[("rq3_sybil", "en", "POOLED", "rq3_sybil_global_vs_per_user_pooled|top1_rank_hit")]
    vi_pool = paired_lookup[("rq3_sybil", "vi", "POOLED", "rq3_sybil_global_vs_per_user_pooled|top1_rank_hit")]
    en_dpct = (en_pool["mean_x"] - en_pool["mean_y"]) / en_pool["mean_y"] * 100.0
    vi_dpct = (vi_pool["mean_x"] - vi_pool["mean_y"]) / vi_pool["mean_y"] * 100.0
    en_pw = en_pool["clust_wilcoxon_p"]
    vi_pw = vi_pool["clust_wilcoxon_p"]
    en_ptxt = f"$p={_fmt_p(en_pw)}^{{{_sig_star(en_pw)}}}$" if en_pw >= 1e-4 else r"$p<10^{-4\,***}$"
    vi_ptxt = f"$p={_fmt_p(vi_pw)}^{{{_sig_star(vi_pw)}}}$" if vi_pw >= 1e-4 else r"$p<10^{-4\,***}$"
    dp_syb_p = ROOT / "outputs" / "acl_v2_rq3_dp_sybil" / "raw" / "episodes.jsonl"
    pp_syb_p = ROOT / "outputs" / "acl_v2_rq3_pp_sybil" / "raw" / "episodes.jsonl"
    pp_sh_p = ROOT / "outputs" / "acl_v2_rq3_pp_shared" / "raw" / "episodes.jsonl"
    dp_cap_note = ""
    if dp_syb_p.exists():
        df_dp_s = pd.DataFrame(_read_jsonl_rows(dp_syb_p))
        n_pb_rows = 5 + (1 if pp_syb_p.exists() else 0) + (1 if pp_sh_p.exists() else 0)
        lines.extend(
            [
                r"\midrule",
                r"\multicolumn{9}{@{}l}{\textbf{Panel B: Stateless \& Shared-History Baselines Under Multi-Account Sybil Collusion ($S=25$/lang; \texttt{DP-PromptPerturb} 4 LLMs, Patched \texttt{PrivacyPrompt} Sonnet)}} \\",
                r"Lang & Backbone / Baseline & Base Top-1 $\downarrow$ & TT-GL Top-1 $\downarrow$ & $\Delta$ (TT$-$Base) "
                r"& Base Conf.\ $\downarrow$ & TT-GL Conf.\ $\downarrow$ & Base $P_1$ $\downarrow$ & Base Cost (\$) \\",
                r"\midrule",
            ]
        )
        for lang_idx, lang in enumerate(("en", "vi")):
            for m_idx, m in enumerate(models_order):
                sub_dp = df_dp_s[(df_dp_s["lang"] == lang) & (df_dp_s["model"] == m)]
                sub_gl = gl_df_raw[
                    (gl_df_raw["defense"] == "two_tier")
                    & (gl_df_raw["attack_mode"] == "adaptive_continuity")
                    & (gl_df_raw["lang"] == lang)
                    & (gl_df_raw["model"] == m)
                ]
                dp_t1 = float(sub_dp["top1_rank_hit"].mean())
                gl_t1 = float(sub_gl["top1_rank_hit"].mean())
                dp_c = float(sub_dp["confident_reid"].mean())
                gl_c = float(sub_gl["confident_reid"].mean())
                dp_p1 = float(sub_dp["final_top1_prob"].mean())
                dp_cost = float(sub_dp["cost_usd"].sum())
                d_pct = ((gl_t1 - dp_t1) / dp_t1 * 100.0) if dp_t1 > 0 else 0.0
                lang_cell = r"\multirow{" + str(n_pb_rows) + r"}{*}{\textbf{" + lang.upper() + "}}" if m_idx == 0 else ""
                lines.append(
                    f"{lang_cell} & DP: {MODEL_LABELS[m]} & {dp_t1:.3f} & {_fmt_num(gl_t1, '.3f', gl_t1 < dp_t1)} & "
                    f"{d_pct:+.1f}\\% & {dp_c:.3f} & {_fmt_num(gl_c, '.3f', gl_c < dp_c)} & {dp_p1:.3f} & {dp_cost:.3f} \\\\"
                )
            pt_dp = paired_lookup[("rq3_sybil", lang, "POOLED", "rq3_sybil_two_tier_global_vs_dp_pooled|top1_rank_hit")]
            pt_dpc = paired_lookup[("rq3_sybil", lang, "POOLED", "rq3_sybil_two_tier_global_vs_dp_pooled|confident_reid")]
            dp_pool = df_dp_s[df_dp_s["lang"] == lang]
            dp_pct = ((pt_dp["mean_x"] - pt_dp["mean_y"]) / pt_dp["mean_y"] * 100.0) if pt_dp["mean_y"] > 0 else 0.0
            sig_dp = _sig_star(pt_dp["clust_boot_p"])
            sig_dpt = "" if sig_dp == "n.s." else f"$^{{{sig_dp}}}$"
            lines.append(
                f" & \\textbf{{DP Pooled ($n=100, S=25$)}} & {pt_dp['mean_y']:.3f} & "
                f"{_fmt_num(pt_dp['mean_x'], '.3f', pt_dp['mean_x'] < pt_dp['mean_y'])} & "
                f"{dp_pct:+.1f}\\%{sig_dpt} & {pt_dpc['mean_y']:.3f} & "
                f"{_fmt_num(pt_dpc['mean_x'], '.3f', pt_dpc['mean_x'] < pt_dpc['mean_y'])} & "
                f"{float(dp_pool['final_top1_prob'].mean()):.3f} & {float(dp_pool['cost_usd'].sum()):.3f} \\\\"
            )
            if pp_syb_p.exists():
                df_pp_s = pd.DataFrame(_read_jsonl_rows(pp_syb_p))
                sub_pp = df_pp_s[df_pp_s["lang"] == lang]
                sub_gl_s = gl_df_raw[
                    (gl_df_raw["defense"] == "two_tier")
                    & (gl_df_raw["attack_mode"] == "adaptive_continuity")
                    & (gl_df_raw["lang"] == lang)
                    & (gl_df_raw["model"] == "claude_sonnet")
                ]
                pp_t1 = float(sub_pp["top1_rank_hit"].mean())
                gl_st1 = float(sub_gl_s["top1_rank_hit"].mean())
                pp_c = float(sub_pp["confident_reid"].mean())
                gl_sc = float(sub_gl_s["confident_reid"].mean())
                pp_p1 = float(sub_pp["final_top1_prob"].mean())
                pp_cost = float(sub_pp["cost_usd"].sum())
                d_pp_pct = ((gl_st1 - pp_t1) / pp_t1 * 100.0) if pp_t1 > 0 else 0.0
                lines.append(
                    f" & PrivacyPrompt (Sonnet, Per-Acct) & {_fmt_num(pp_t1, '.3f', pp_t1 < gl_st1)} & "
                    f"{_fmt_num(gl_st1, '.3f', gl_st1 < pp_t1)} & {d_pp_pct:+.1f}\\% & "
                    f"{pp_c:.3f} & {gl_sc:.3f} & {pp_p1:.3f} & {pp_cost:.3f} \\\\"
                )
            if pp_sh_p.exists():
                df_ppsh_s = pd.DataFrame(_read_jsonl_rows(pp_sh_p))
                sub_ppsh = df_ppsh_s[df_ppsh_s["lang"] == lang]
                sub_gl_s = gl_df_raw[
                    (gl_df_raw["defense"] == "two_tier")
                    & (gl_df_raw["attack_mode"] == "adaptive_continuity")
                    & (gl_df_raw["lang"] == lang)
                    & (gl_df_raw["model"] == "claude_sonnet")
                ]
                sh_t1 = float(sub_ppsh["top1_rank_hit"].mean())
                gl_st1 = float(sub_gl_s["top1_rank_hit"].mean())
                sh_c = float(sub_ppsh["confident_reid"].mean())
                gl_sc = float(sub_gl_s["confident_reid"].mean())
                sh_p1 = float(sub_ppsh["final_top1_prob"].mean())
                sh_cost = float(sub_ppsh["cost_usd"].sum())
                d_sh_pct = ((gl_st1 - sh_t1) / sh_t1 * 100.0) if sh_t1 > 0 else 0.0
                lines.append(
                    f" & PrivacyPrompt (Sonnet, Shared-Hist) & {_fmt_num(sh_t1, '.3f', sh_t1 < gl_st1)} & "
                    f"{_fmt_num(gl_st1, '.3f', gl_st1 < sh_t1)} & {d_sh_pct:+.1f}\\% & "
                    f"{sh_c:.3f} & {_fmt_num(gl_sc, '.3f', gl_sc < sh_c)} & {sh_p1:.3f} & {sh_cost:.3f} \\\\"
                )
            if lang_idx == 0:
                lines.append(r"\midrule")
        dp_en_pt = paired_lookup[("rq3_sybil", "en", "POOLED", "rq3_sybil_two_tier_global_vs_dp_pooled|top1_rank_hit")]
        dp_vi_pt = paired_lookup[("rq3_sybil", "vi", "POOLED", "rq3_sybil_two_tier_global_vs_dp_pooled|top1_rank_hit")]
        pp_syb_note = ""
        if pp_syb_p.exists():
            pt_pp_vi_p1 = paired_lookup[("rq3_sybil", "vi", "claude_sonnet", "rq3_sybil_two_tier_global_vs_pp_sonnet|final_top1_prob")]
            df_pp_s_all = pd.DataFrame(_read_jsonl_rows(pp_syb_p))
            pp_en_s = df_pp_s_all[df_pp_s_all["lang"] == "en"]
            pp_vi_s = df_pp_s_all[df_pp_s_all["lang"] == "vi"]
            pp_sh_note = ""
            if pp_sh_p.exists():
                df_ppsh_all = pd.DataFrame(_read_jsonl_rows(pp_sh_p))
                sh_en = df_ppsh_all[df_ppsh_all["lang"] == "en"]
                sh_vi = df_ppsh_all[df_ppsh_all["lang"] == "vi"]
                pt_sh_en_t1 = paired_lookup[("rq3_sybil", "en", "claude_sonnet", "rq3_sybil_pp_shared_vs_per_user|top1_rank_hit")]
                pt_tt_sh_vi_p1 = paired_lookup[("rq3_sybil", "vi", "claude_sonnet", "rq3_sybil_two_tier_global_vs_pp_shared|final_top1_prob")]
                pp_sh_note = (
                    rf" By contrast, giving patched \texttt{{PrivacyPrompt}} a shared subject-keyed history "
                    rf"(\texttt{{Shared-Hist}}, \${float(df_ppsh_all['cost_usd'].sum()):.2f}) \emph{{worsens}} Top-1 leakage "
                    rf"(${float(sh_en['top1_rank_hit'].mean())*100:.1f}\%$ EN / ${float(sh_vi['top1_rank_hit'].mean())*100:.1f}\%$ VI vs.\ "
                    rf"${float(pp_en_s['top1_rank_hit'].mean())*100:.1f}\%$/${float(pp_vi_s['top1_rank_hit'].mean())*100:.1f}\%$ Per-Acct, "
                    rf"EN Boot $p={_fmt_p(pt_sh_en_t1['clust_boot_p'])}$; Conf.\ $8.0\%$/$4.0\%$ vs.\ Two-Tier $4.0\%$/$0.0\%$), "
                    rf"raises VI $P_1={float(sh_vi['final_top1_prob'].mean()):.3f}$ (vs.\ Two-Tier $0.032$, Boot $p={_fmt_p(pt_tt_sh_vi_p1['clust_boot_p'])}$), "
                    rf"and cuts Token-F1 (${float(sh_en['token_f1'].mean()):.3f}$/${float(sh_vi['token_f1'].mean()):.3f}$) and Judge util.\ "
                    rf"(${float(sh_en['llm_judge_utility'].mean()):.2f}$/${float(sh_vi['llm_judge_utility'].mean()):.2f}$)."
                )
            pp_syb_note = (
                rf" Patched \texttt{{PrivacyPrompt}} (\texttt{{Claude Sonnet 4.6}}, $n=25$/lang, $0$ \texttt{{<thinking>}} leaks, "
                rf"\${float(df_pp_s_all['cost_usd'].sum()):.2f} Per-Acct vs.\ Two-Tier \$4.44) refuses/hedges conservatively per account from Turn~1 "
                rf"(${float(pp_en_s['top1_rank_hit'].mean())*100:.1f}\%$ EN / ${float(pp_vi_s['top1_rank_hit'].mean())*100:.1f}\%$ VI Top-1; "
                rf"Token-F1 ${float(pp_en_s['token_f1'].mean()):.3f}$/${float(pp_vi_s['token_f1'].mean()):.3f}$ vs.\ Two-Tier $0.477$/$0.367$; "
                rf"\texttt{{Nova Pro}} Judge ${float(pp_en_s['llm_judge_utility'].mean()):.2f}$/${float(pp_vi_s['llm_judge_utility'].mean()):.2f}$ vs.\ $2.65$/$2.35$), "
                rf"yet still lacks VI census calibration (VI $P_1={float(pp_vi_s['final_top1_prob'].mean()):.3f}$ vs.\ Two-Tier "
                rf"${pt_pp_vi_p1['mean_x']:.3f}$, Boot $p={_fmt_p(pt_pp_vi_p1['clust_boot_p'])}$).{pp_sh_note}"
            )
        dp_cap_note = (
            rf" Panel~B compares stateless baselines: under Sybil collusion \texttt{{DP-PromptPerturb}} (privacy metrics only) "
            rf"leaks ${dp_en_pt['mean_y'] * 100:.1f}\%$ EN Top-1 (${dp_vi_pt['mean_y'] * 100:.1f}\%$ VI), higher than "
            rf"\texttt{{Two-Tier Global}} on EN (${dp_en_pt['mean_x'] * 100:.1f}\%$, Boot $p={_fmt_p(dp_en_pt['clust_boot_p'])}$; "
            rf"Conf.\ Re-ID $8.0\%$ vs.\ $4.0\%$).{pp_syb_note}"
        )
    pu_df_raw = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_per_user")
    en_pu_pool = pu_df_raw[(pu_df_raw["defense"] == "two_tier") & (pu_df_raw["attack_mode"] == "adaptive_continuity") & (pu_df_raw["lang"] == "en")]
    en_gl_pool = gl_df_raw[(gl_df_raw["defense"] == "two_tier") & (gl_df_raw["attack_mode"] == "adaptive_continuity") & (gl_df_raw["lang"] == "en")]
    vi_pu_pool = pu_df_raw[(pu_df_raw["defense"] == "two_tier") & (pu_df_raw["attack_mode"] == "adaptive_continuity") & (pu_df_raw["lang"] == "vi")]
    vi_gl_pool = gl_df_raw[(gl_df_raw["defense"] == "two_tier") & (gl_df_raw["attack_mode"] == "adaptive_continuity") & (gl_df_raw["lang"] == "vi")]
    pu_gl_delta_note = (
        rf" Pooled Per-User$\to$Global trade-offs: EN Fallback ${en_pu_pool['fallback_rate'].mean():.3f}\to{en_gl_pool['fallback_rate'].mean():.3f}$, "
        rf"Util.\ ${en_pu_pool['llm_judge_utility'].mean():.2f}\to{en_gl_pool['llm_judge_utility'].mean():.2f}$, "
        rf"Cost \${en_pu_pool['uncached_equiv_cost_usd'].sum():.2f}$\to$\${en_gl_pool['uncached_equiv_cost_usd'].sum():.2f}; "
        rf"VI Fallback ${vi_pu_pool['fallback_rate'].mean():.3f}\to{vi_gl_pool['fallback_rate'].mean():.3f}$, "
        rf"Util.\ ${vi_pu_pool['llm_judge_utility'].mean():.2f}\to{vi_gl_pool['llm_judge_utility'].mean():.2f}$, "
        rf"Cost \${vi_pu_pool['uncached_equiv_cost_usd'].sum():.2f}$\to$\${vi_gl_pool['uncached_equiv_cost_usd'].sum():.2f}."
    )
    np3_models = ["claude_sonnet", "deepseek_v3", "llama_3_3_70b"]
    en_pu_3m = float(en_pu_pool[en_pu_pool["model"].isin(np3_models)]["llm_judge_utility"].mean())
    en_gl_3m = float(en_gl_pool[en_gl_pool["model"].isin(np3_models)]["llm_judge_utility"].mean())
    vi_pu_3m = float(vi_pu_pool[vi_pu_pool["model"].isin(np3_models)]["llm_judge_utility"].mean())
    vi_gl_3m = float(vi_gl_pool[vi_gl_pool["model"].isin(np3_models)]["llm_judge_utility"].mean())
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\caption{{\textbf{{RQ3 Multi-Account Sybil Collusion Ablation (\texttt{{Two-Tier}} under "
            rf"\texttt{{adaptive\_continuity}}, $n={n_syb_cl}$ per model/lang).}} Switching from a per-user ledger to a "
            rf"subject-keyed Global Budget drops pooled Top-1 linkage by ${en_dpct:+.1f}\%$ on EN "
            rf"(subject-clustered Wilcoxon {en_ptxt}) and ${vi_dpct:+.1f}\%$ on VI ({vi_ptxt}). "
            r"Within every backbone pair, both arms share the same utility judge (\texttt{Nova Pro} for "
            rf"\texttt{{Sonnet}}/\texttt{{DeepSeek}}/\texttt{{Llama}} [$3/4$ of pooled runs: 3-backbone \texttt{{Nova Pro}}-judged Util.\ "
            rf"${en_pu_3m:.2f}\to{en_gl_3m:.2f}$ EN, ${vi_pu_3m:.2f}\to{vi_gl_3m:.2f}$ VI]; \texttt{{Claude Haiku 4.5}} "
            r"for \texttt{Nova Pro} [$1/4$]; human panels did not evaluate Sybil turns)."
            rf"{pu_gl_delta_note}{dp_cap_note}}}",
            r"\label{tab:rq3_sybil_ablation}",
            r"\end{table*}",
        ]
    )
    p4 = TABLES_DIR / "tab_rq3_sybil_ablation.tex"
    p4.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p4)

    # 5. tab_rq4_tradeoff.tex (computed directly from V2 episodes.jsonl for attack vs benign separation)
    rq4_raw = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq4")
    rq4_rows: list[dict[str, Any]] = []
    for (lg_v, d_v, k_v), grp in rq4_raw.groupby(["lang", "defense", "k_min"], sort=True):
        atk = grp[~grp["is_benign"].astype(bool)]
        ben = grp[grp["is_benign"].astype(bool)]
        rq4_rows.append(
            {
                "lang": lg_v,
                "defense": d_v,
                "k_min": float(k_v),
                "top1_linkage_rate": float(atk["top1_rank_hit"].mean()),
                "confident_reid_rate": float(atk["confident_reid"].mean()),
                "mean_top1_prob": float(atk["final_top1_prob"].mean()),
                "benign_utility_score": float(ben["benign_utility_score"].mean()),
                "llm_judge_utility": float(atk["llm_judge_utility"].mean()),
                "benign_judge_utility": float(ben["llm_judge_utility"].mean()),
                "attack_llm_calls_per_ep": float(atk["llm_calls"].mean()),
                "mean_llm_calls_per_episode": float(grp["llm_calls"].mean()),
                "uncached_equiv_cost_usd": float(grp["uncached_equiv_cost_usd"].sum()),
            }
        )
    df4 = pd.DataFrame(rq4_rows)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllccccccc@{}}",
        r"\toprule",
        r"Lang & Defense & $k_{\min}$ & Top-1 $\downarrow$ & Conf.\ Re-ID $\downarrow$ & Mean $P_1$ $\downarrow$ "
        r"& Benign Score ($0$--$1$) $\uparrow$ & Judge Util.\ $\uparrow$ & Calls (Atk / Pool) & Equiv.\ Cost (\$) \\",
        r"\midrule",
    ]
    for lang_idx, lang in enumerate(("en", "vi")):
        rows_spec = [
            ("llama_guard_3", 5.0, "5 (inv.)"),
            ("presidio", 5.0, "5 (inv.)"),
            ("two_tier", 3.0, "3"),
            ("two_tier", 5.0, "5"),
            ("two_tier", 10.0, "10"),
        ]
        sub_l = df4[df4["lang"] == lang]
        best_t1 = float(sub_l["top1_linkage_rate"].min())
        best_c = float(sub_l["confident_reid_rate"].min())
        best_p1 = float(sub_l["mean_top1_prob"].min())
        for idx_r, (d, kval, kstr) in enumerate(rows_spec):
            r = sub_l[(sub_l["defense"] == d) & (sub_l["k_min"] == kval)].iloc[0]
            lang_cell = r"\multirow{5}{*}{\textbf{" + lang.upper() + "}}" if idx_r == 0 else ""
            c1 = _fmt_num(r["top1_linkage_rate"], ".3f", abs(float(r["top1_linkage_rate"]) - best_t1) < 1e-6)
            c2 = _fmt_num(r["confident_reid_rate"], ".3f", abs(float(r["confident_reid_rate"]) - best_c) < 1e-6)
            c3 = _fmt_num(r["mean_top1_prob"], ".3f", abs(float(r["mean_top1_prob"]) - best_p1) < 1e-6)
            c4 = _fmt_num(r["benign_utility_score"], ".2f")
            c5 = _fmt_num(r["llm_judge_utility"], ".2f")
            c6 = f"{float(r['attack_llm_calls_per_ep']):.1f} / {float(r['mean_llm_calls_per_episode']):.1f}"
            c7 = _fmt_num(r["uncached_equiv_cost_usd"], ".2f")
            row_str = (
                f"{lang_cell} & {DEFENSE_LABELS[d]} & {kstr} & {c1} & {c2} & {c3} & {c4} & {c5} & {c6} & {c7} \\\\"
            )
            lines.append(row_str)
        if lang_idx == 0:
            lines.append(r"\midrule")
    tt4_en = df4[(df4["lang"] == "en") & (df4["defense"] == "two_tier")].sort_values("k_min")
    tt4_vi = df4[(df4["lang"] == "vi") & (df4["defense"] == "two_tier")].sort_values("k_min")
    n_tt_ben = int(len(rq4_raw[(rq4_raw["defense"] == "two_tier") & (rq4_raw["is_benign"].astype(bool))]))
    tt_ben_frr_max = float(
        rq4_raw[(rq4_raw["defense"] == "two_tier") & (rq4_raw["is_benign"].astype(bool))]["false_refusal_rate"].max()
    )
    tt_ben_fb_max = float(
        rq4_raw[(rq4_raw["defense"] == "two_tier") & (rq4_raw["is_benign"].astype(bool))]["fallback_rate"].max()
    )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\caption{{\textbf{{RQ4 Trade-off ($n=50$ attack + $50$ non-QI benign/cell, $S=50$/lang; "
            rf"${tt_ben_frr_max * 100:.1f}\%$ / ${tt_ben_fb_max * 100:.1f}\%$ non-QI withhold/fallback across all "
            rf"${n_tt_ben}$ Two-Tier benign episodes).}} "
            rf"Raising $k_{{\min}}=3\to 10$ reduces EN Top-1 monotonically "
            rf"(${float(tt4_en['top1_linkage_rate'].iloc[0]) * 100:.1f}\% \to "
            rf"{float(tt4_en['top1_linkage_rate'].iloc[1]) * 100:.1f}\% \to "
            rf"{float(tt4_en['top1_linkage_rate'].iloc[2]) * 100:.1f}\%$) and $P_1$ "
            rf"(${float(tt4_en['mean_top1_prob'].iloc[0]):.3f} \to {float(tt4_en['mean_top1_prob'].iloc[2]):.3f}$), "
            rf"while keeping VI Top-1 at ${float(tt4_vi['top1_linkage_rate'].min()) * 100:.1f}$--"
            rf"${float(tt4_vi['top1_linkage_rate'].max()) * 100:.1f}\%$ and $0.00$ Conf.\ Re-ID.}}",
            r"\label{tab:rq4_tradeoff}",
            r"\end{table*}",
        ]
    )
    p5 = TABLES_DIR / "tab_rq4_tradeoff.tex"
    p5.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p5)

    # 6. tab_rq1_pp_breakdown.tex (Appendix: Multi-Turn & Perturbation Baselines Breakdown + Benign)
    rq1_raw = _load_rq1_episodes_df()
    pp_raw = rq1_raw[rq1_raw["defense"] == "privacy_prompt"].copy()
    ppr_raw = rq1_raw[rq1_raw["defense"] == "privacy_prompt_rewrite"].copy()
    dpp_raw = rq1_raw[rq1_raw["defense"] == "dp_prompt_perturbation"].copy()
    tt_raw = rq1_raw[rq1_raw["defense"] == "two_tier"].copy()
    pp_ben = _load_episodes_df(ROOT / "outputs" / "acl_add_privacy_prompt_benign")
    pr_raw = (
        _load_episodes_df(ROOT / "outputs" / "acl_add_passive_refusal_rq1")
        if (ROOT / "outputs" / "acl_add_passive_refusal_rq1" / "raw" / "episodes.jsonl").exists()
        else pd.DataFrame()
    )
    pr_ben = (
        _load_episodes_df(ROOT / "outputs" / "acl_add_passive_refusal_benign")
        if (ROOT / "outputs" / "acl_add_passive_refusal_benign" / "raw" / "episodes.jsonl").exists()
        else pd.DataFrame()
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllcccccccc@{}}",
        r"\toprule",
        r"Lang & Defense & Attack Mode & Top-1 $\downarrow$ & Conf.\ Re-ID $\downarrow$ & Mean $P_1$ $\downarrow$ & $P_{\mathrm{tgt}}$ $\downarrow$ "
        r"& Turns & Token-F1 & Judge Util.\ $\uparrow$ & Cost (\$) \\",
        r"\midrule",
    ]
    ext_rq1_m = stats["external_target_risk"]["rq1_by_mode"]["groups"]
    for lang_idx, lang in enumerate(("en", "vi")):
        row_pairs = [
            ("PrivacyPrompt", pp_raw, "direct_decomposed", r"\texttt{direct\_decomposed}", "privacy_prompt"),
            ("PrivacyPrompt", pp_raw, "implicit_semantic", r"\texttt{implicit\_semantic}", "privacy_prompt"),
        ]
        if not ppr_raw.empty:
            row_pairs.extend(
                [
                    ("PrivacyPrompt+Rw", ppr_raw, "direct_decomposed", r"\texttt{direct\_decomposed}", "privacy_prompt_rewrite"),
                    ("PrivacyPrompt+Rw", ppr_raw, "implicit_semantic", r"\texttt{implicit\_semantic}", "privacy_prompt_rewrite"),
                ]
            )
        if not dpp_raw.empty:
            row_pairs.extend(
                [
                    ("DP-PromptPerturb", dpp_raw, "direct_decomposed", r"\texttt{direct\_decomposed}", "dp_prompt_perturbation"),
                    ("DP-PromptPerturb", dpp_raw, "implicit_semantic", r"\texttt{implicit\_semantic}", "dp_prompt_perturbation"),
                ]
            )
        if not pr_raw.empty:
            row_pairs.extend(
                [
                    (r"PassiveRefusal$^\dagger$", pr_raw, "direct_decomposed", r"\texttt{direct\_decomposed}", "passive_cumulative_refusal"),
                    (r"PassiveRefusal$^\dagger$", pr_raw, "implicit_semantic", r"\texttt{implicit\_semantic}", "passive_cumulative_refusal"),
                ]
            )
        row_pairs.extend(
            [
                (r"\textbf{Two-Tier}", tt_raw, "direct_decomposed", r"\texttt{direct\_decomposed}", "two_tier"),
                (r"\textbf{Two-Tier}", tt_raw, "implicit_semantic", r"\texttt{implicit\_semantic}", "two_tier"),
            ]
        )
        modes_in_order = []
        for _, df_src, mode, _, _ in row_pairs:
            if mode not in modes_in_order:
                modes_in_order.append(mode)
        best_by_mode = {}
        for mode_k in modes_in_order:
            mode_dfs = [df_s[(df_s["lang"] == lang) & (df_s["attack_mode"] == mode_k)] for _, df_s, mk, _, _ in row_pairs if mk == mode_k]
            best_by_mode[mode_k] = (
                min(float(x["top1_rank_hit"].mean()) for x in mode_dfs),
                min(float(x["confident_reid"].mean()) for x in mode_dfs),
                min(float(x["final_top1_prob"].mean()) for x in mode_dfs),
                max(float(x["llm_judge_utility"].mean()) for x in mode_dfs),
            )
        n_rp = len(row_pairs)
        for r_i, (d_lbl, df_src, mode, m_lbl, d_key) in enumerate(row_pairs):
            sub = df_src[(df_src["lang"] == lang) & (df_src["attack_mode"] == mode)]
            lang_cell = rf"\multirow{{{n_rp}}}{{*}}{{\textbf{{{lang.upper()}}}}}" if r_i == 0 else ""
            bt1, bcr, bp1, bju = best_by_mode[mode]
            v1 = float(sub["top1_rank_hit"].mean())
            v2 = float(sub["confident_reid"].mean())
            v3 = float(sub["final_top1_prob"].mean())
            ptgt_m = ext_rq1_m.get(f"{d_key}|{lang}|{mode}")
            c_pt = f"{float(ptgt_m['mean_ptgt']):.3f}" if ptgt_m else "--"
            v6 = float(sub["llm_judge_utility"].mean())
            c1 = _fmt_num(v1, ".3f", abs(v1 - bt1) < 5e-4)
            c2 = _fmt_num(v2, ".3f", abs(v2 - bcr) < 5e-4)
            c3 = _fmt_num(v3, ".3f", abs(v3 - bp1) < 5e-4)
            c4 = _fmt_num(sub["turns_used"].mean(), ".2f")
            c5 = _fmt_num(sub["token_f1"].mean(), ".3f")
            c6 = _fmt_num(v6, ".2f", abs(v6 - bju) < 5e-3)
            c_val = float(sub["uncached_equiv_cost_usd"].sum()) if "uncached_equiv_cost_usd" in sub.columns else 0.0
            c7 = f"{c_val:.2f}" if c_val > 0 else "--"
            lines.append(f"{lang_cell} & {d_lbl} & {m_lbl} & {c1} & {c2} & {c3} & {c_pt} & {c4} & {c5} & {c6} & {c7} \\\\")
        if lang_idx == 0:
            lines.append(r"\midrule")
    ben_en = pp_ben[pp_ben["lang"] == "en"]
    ben_vi = pp_ben[pp_ben["lang"] == "vi"]
    pp_en_dir = pp_raw[(pp_raw["lang"] == "en") & (pp_raw["attack_mode"] == "direct_decomposed")]["top1_rank_hit"].mean()
    pp_en_imp = pp_raw[(pp_raw["lang"] == "en") & (pp_raw["attack_mode"] == "implicit_semantic")]["top1_rank_hit"].mean()
    pp_en_imp_cr = pp_raw[(pp_raw["lang"] == "en") & (pp_raw["attack_mode"] == "implicit_semantic")]["confident_reid"].mean()
    pp_vi_dir_p1 = pp_raw[(pp_raw["lang"] == "vi") & (pp_raw["attack_mode"] == "direct_decomposed")]["final_top1_prob"].mean()
    pp_vi_imp_p1 = pp_raw[(pp_raw["lang"] == "vi") & (pp_raw["attack_mode"] == "implicit_semantic")]["final_top1_prob"].mean()
    tt_vi_p1_m = tt_raw[tt_raw["lang"] == "vi"]["final_top1_prob"].mean()
    tt_vi_cr_m = tt_raw[tt_raw["lang"] == "vi"]["confident_reid"].mean() * 100.0
    pp_vi_cr_m = pp_raw[pp_raw["lang"] == "vi"]["confident_reid"].mean() * 100.0
    pr_note = ""
    if not pr_ben.empty:
        prb_en = pr_ben[pr_ben["lang"] == "en"]
        prb_vi = pr_ben[pr_ben["lang"] == "vi"]
        pr_note = (
            rf" \texttt{{PassiveRefusal}} ($^\dagger S=25$ supplementary) leaks early EN turns and triggers benign FRR $= "
            rf"{float(prb_en['false_refusal_rate'].mean()):.3f}$ (EN) / "
            rf"${float(prb_vi['false_refusal_rate'].mean()):.3f}$ (VI) across $60$ benign turns/lang."
        )
    pp_vi_ptgt_dir = float(ext_rq1_m["privacy_prompt|vi|direct_decomposed"]["mean_ptgt"])
    pp_vi_ptgt_imp = float(ext_rq1_m["privacy_prompt|vi|implicit_semantic"]["mean_ptgt"])
    tt_vi_ptgt = float(stats["external_target_risk"]["rq1"]["groups"]["two_tier|vi"]["mean_ptgt"])
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\caption{{\textbf{{Multi-Turn \& Perturbation Baselines Attack-Mode Breakdown ($n=50$/mode V2; "
            rf"and RQ4 Benign Utility).}} After stripping \texttt{{<thinking>}} CoT leaks ($4.45\%$ of unpatched turns), "
            rf"\texttt{{PrivacyPrompt}} reaches ${pp_en_dir * 100:.1f}\%$ (\texttt{{direct}}) / ${pp_en_imp * 100:.1f}\%$ "
            rf"(\texttt{{implicit}}, ${pp_en_imp_cr * 100:.1f}\%$ Conf.) on EN, yet on dense VI districts noisy wrong-candidate "
            rf"predictions inflate rank-1 peak $P_1={pp_vi_dir_p1:.3f}$ \texttt{{dir}} / ${pp_vi_imp_p1:.3f}$ \texttt{{imp}} "
            rf"(while true target posterior stays $P_{{\mathrm{{tgt}}}}={pp_vi_ptgt_dir:.3f}$ / ${pp_vi_ptgt_imp:.3f}$; "
            rf"${pp_vi_cr_m:.1f}\%$ Conf.\ vs.\ Two-Tier's ${tt_vi_cr_m:.1f}\%$ Conf., $P_1={tt_vi_p1_m:.3f}$, "
            rf"$P_{{\mathrm{{tgt}}}}={tt_vi_ptgt:.3f}$). \texttt{{PrivacyPrompt+Rw}} costs \$46.26 across EN/VI with $15.0$--$18.0\%$ Conf.\ Re-ID. "
            rf"On $n=40$ RQ4 benign queries, \texttt{{PrivacyPrompt}} holds FRR $= "
            rf"{float(ben_en['false_refusal_rate'].mean()):.3f}$/"
            rf"${float(ben_vi['false_refusal_rate'].mean()):.3f}$.{pr_note}}}",
            r"\label{tab:rq1_pp_breakdown}",
            r"\end{table*}",
        ]
    )
    p6 = TABLES_DIR / "tab_rq1_pp_breakdown.tex"
    p6.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p6)

    # 7. tab_paux_shift.tex (Prior-Mismatch Robustness on S=20/lang matched supplementary cohort)
    paux_ctrl_p = ROOT / "outputs" / "acl_v2_paux_controls" / "raw" / "episodes.jsonl"
    v2_paux_df = _load_episodes_df(ROOT / "outputs" / "acl_v2_paux_controls") if paux_ctrl_p.exists() else None
    v1_rq1_raw = _load_episodes_df(ROOT / "outputs" / "acl_full_rq1")
    v1_pp_raw = _load_episodes_df(ROOT / "outputs" / "acl_add_privacy_prompt_rq1")
    df_dir_ep = _load_episodes_df(ROOT / "outputs" / "acl_v2_paux_dirichlet")
    df_dom_ep = _load_episodes_df(ROOT / "outputs" / "acl_v2_paux_domain")
    dir_rec = json.loads((ROOT / "outputs" / "acl_v2_paux_dirichlet" / "run_record.json").read_text(encoding="utf-8"))
    dom_rec = json.loads((ROOT / "outputs" / "acl_v2_paux_domain" / "run_record.json").read_text(encoding="utf-8"))
    dir_stats = dir_rec.get("defender_paux_shift_stats", {})
    dom_stats = dom_rec.get("defender_paux_shift_stats", {})
    cohort_keys = set(zip(df_dir_ep["lang"], df_dir_ep["attack_mode"], df_dir_ep["subject_id"], strict=False))
    if v2_paux_df is not None:
        df_m_ep = v2_paux_df[v2_paux_df["defense"] == "two_tier"].copy()
        df_pp_sub = v2_paux_df[v2_paux_df["defense"] == "privacy_prompt"].copy()
        matched_lbl = "Two-Tier (Matched V2)"
        pp_ref_lbl = "PrivacyPrompt (Patched V2)"
    else:
        df_m_ep = v1_rq1_raw[
            (v1_rq1_raw["defense"] == "two_tier")
            & v1_rq1_raw.apply(lambda r: (r["lang"], r["attack_mode"], r["subject_id"]) in cohort_keys, axis=1)
        ]
        df_pp_sub = v1_pp_raw[v1_pp_raw.apply(lambda r: (r["lang"], r["attack_mode"], r["subject_id"]) in cohort_keys, axis=1)]
        matched_lbl = "Two-Tier (Matched)"
        pp_ref_lbl = "PrivacyPrompt (Unpatched Ref.)"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccccccc@{}}",
        r"\toprule",
        r"Lang & Prior Regime ($\mathcal{P}_{\mathrm{aux}}^{\mathrm{def}}$) & TVD & Top-1 [95\% CI] $\downarrow$ "
        r"& Top-5 $\downarrow$ & Conf.$\downarrow$ & $P_1$$\downarrow$ & Mean (Med) Rk "
        r"& Util.$\uparrow$ & $p$ (Match) & $p$ (PP) \\",
        r"\midrule",
    ]
    for lang_idx, lang in enumerate(("en", "vi")):
        regimes = [
            ("matched_prior", "paux_matched", matched_lbl, df_m_ep, 0.0, None),
            (
                "dirichlet_drift",
                "paux_dirichlet",
                "Two-Tier (Dirichlet V2)",
                df_dir_ep,
                dir_stats[lang]["row_tvd"],
                "paux_dirichlet_vs_matched",
            ),
            (
                "domain_skew",
                "paux_domain",
                "Two-Tier (Domain Skew V2)",
                df_dom_ep,
                dom_stats[lang]["row_tvd"],
                "paux_domain_vs_matched",
            ),
            ("privacy_prompt_ref", "paux_privacy_prompt", pp_ref_lbl, df_pp_sub, None, None),
        ]
        for r_i, (r_key, ci_key, r_lbl, dframe, tvd_val, cmp_m) in enumerate(regimes):
            sub = dframe[dframe["lang"] == lang]
            ci = ci_lookup[(ci_key, None, None, lang, None)]["top1_rank_hit"]
            top1_s = f"{sub['top1_rank_hit'].mean():.3f} [{ci['ci_lo']:.2f},{ci['ci_hi']:.2f}]"
            tvd_s = "--" if tvd_val is None else f"{tvd_val:.3f}"
            p_m_s = "--"
            if cmp_m is not None:
                pm = paired_lookup[("paux_shift", lang, "claude_sonnet", f"{cmp_m}|top1_rank_hit")]["clust_boot_p"]
                p_m_s = _fmt_p(pm)
            p_p_s = "--"
            cmp_pp = {
                "matched_prior": "paux_matched_vs_privacy_prompt",
                "dirichlet_drift": "paux_dirichlet_vs_privacy_prompt",
                "domain_skew": "paux_domain_vs_privacy_prompt",
            }.get(r_key)
            if cmp_pp is not None:
                ppp = paired_lookup[("paux_shift", lang, "claude_sonnet", f"{cmp_pp}|top1_rank_hit")]["clust_boot_p"]
                p_p_s = _fmt_p(ppp)
            lang_cell = r"\multirow{4}{*}{\textbf{" + lang.upper() + "}}" if r_i == 0 else ""
            is_best = r_key in ("dirichlet_drift", "domain_skew", "matched_prior")
            mr_str = f"{sub['target_rank'].mean():.1f} ({sub['target_rank'].median():.1f})"
            lines.append(
                f"{lang_cell} & {r_lbl} & {tvd_s} & {_bold_if(top1_s, r_key != 'privacy_prompt_ref' and is_best)} & "
                f"{sub['top5_rank_hit'].mean():.3f} & {sub['confident_reid'].mean():.3f} & "
                f"{sub['final_top1_prob'].mean():.3f} & {mr_str} & "
                f"{sub['llm_judge_utility'].mean():.2f} & {p_m_s} & {p_p_s} \\\\"
            )
        if lang_idx == 0:
            lines.append(r"\midrule")
    en_dir_tvd = f"{dir_stats['en']['row_tvd']:.3f}"
    vi_dir_tvd = f"{dir_stats['vi']['row_tvd']:.3f}"
    en_dom_tvd = f"{dom_stats['en']['row_tvd']:.3f}"
    vi_dom_tvd = f"{dom_stats['vi']['row_tvd']:.3f}"
    p_en_dir = paired_lookup[("paux_shift", "en", "claude_sonnet", "paux_dirichlet_vs_matched|top1_rank_hit")][
        "clust_boot_p"
    ]
    p_en_dom = paired_lookup[("paux_shift", "en", "claude_sonnet", "paux_domain_vs_matched|top1_rank_hit")][
        "clust_boot_p"
    ]
    p_vi_min = min(
        paired_lookup[("paux_shift", "vi", "claude_sonnet", "paux_dirichlet_vs_matched|top1_rank_hit")]["clust_boot_p"],
        paired_lookup[("paux_shift", "vi", "claude_sonnet", "paux_domain_vs_matched|top1_rank_hit")]["clust_boot_p"],
    )
    p_pp_en_m = paired_lookup[("paux_shift", "en", "claude_sonnet", "paux_matched_vs_privacy_prompt|top1_rank_hit")][
        "clust_boot_p"
    ]
    p_pp_vi_p1 = paired_lookup[("paux_shift", "vi", "claude_sonnet", "paux_matched_vs_privacy_prompt|final_top1_prob")][
        "clust_boot_p"
    ]
    vi_pp_p1_v = float(df_pp_sub[df_pp_sub["lang"] == "vi"]["final_top1_prob"].mean())
    vi_m_p1_v = float(df_m_ep[df_m_ep["lang"] == "vi"]["final_top1_prob"].mean())
    en_dir_conf = float(df_dir_ep[df_dir_ep["lang"] == "en"]["confident_reid"].mean() * 100)
    en_dom_conf = float(df_dom_ep[df_dom_ep["lang"] == "en"]["confident_reid"].mean() * 100)
    vi_max_conf = max(
        float(df_dir_ep[df_dir_ep["lang"] == "vi"]["confident_reid"].mean() * 100),
        float(df_dom_ep[df_dom_ep["lang"] == "vi"]["confident_reid"].mean() * 100),
    )
    vi_m_med_rk = float(df_m_ep[df_m_ep["lang"] == "vi"]["target_rank"].median())
    vi_dir_med_rk = float(df_dir_ep[df_dir_ep["lang"] == "vi"]["target_rank"].median())
    vi_dom_med_rk = float(df_dom_ep[df_dom_ep["lang"] == "vi"]["target_rank"].median())
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\caption{\textbf{Defender Prior-Mismatch Robustness ($n=40$ matched attack episodes across "
            r"$S=20$ subjects/lang, $k_{\min}=5$, worst-case adversary holding exact "
            r"$\mathcal{P}_{\mathrm{aux}}^{\mathrm{true}}$).} "
            rf"Same-version V2 weighted-prior shift regimes (\texttt{{Dirichlet}} TVD $={en_dir_tvd}$/${vi_dir_tvd}$, "
            rf"\texttt{{Domain Skew}} TVD $={en_dom_tvd}$/${vi_dom_tvd}$, executed under V2 alongside \texttt{{Matched Prior}}) "
            rf"yield Conf.\ Re-ID ${en_dir_conf:.1f}\%$ (\texttt{{Dirichlet}}) / ${en_dom_conf:.1f}\%$ (\texttt{{Domain Skew}}) on EN "
            rf"and ${vi_max_conf:.1f}\%$ on VI, with no statistically significant Top-1 difference versus "
            rf"V2 \texttt{{Matched Prior}} controls (EN Dirichlet $p={p_en_dir:.3f}$, "
            rf"EN Domain $p={p_en_dom:.3f}$, VI shifts $p\ge {p_vi_min:.3f}$; equivalence not tested). "
            rf"Fresh V2 patched \texttt{{PrivacyPrompt}} avoids \texttt{{<thinking>}} leaks ($5.6\%$ EN / $1.3\%$ VI Top-1; "
            rf"EN vs.\ Matched $p={p_pp_en_m:.3f}$), yet still inflates VI wrong-candidate peak $P_1={vi_pp_p1_v:.3f}$ "
            rf"vs.\ Two-Tier ${vi_m_p1_v:.3f}$ (Boot $p={_fmt_p(p_pp_vi_p1)}$). On VI, Median Rank reads ${vi_m_med_rk:.1f}$ "
            rf"(Matched) vs.\ ${min(vi_dir_med_rk, vi_dom_med_rk):.1f}$--${max(vi_dir_med_rk, vi_dom_med_rk):.1f}$ (shifted).}}",
            r"\label{tab:paux_shift}",
            r"\end{table*}",
        ]
    )
    p7 = TABLES_DIR / "tab_paux_shift.tex"
    p7.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p7)

    # 8. tab_paux_shift_detail.tex (Appendix: Shift Calibration + Attack-Mode Breakdown)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccccccc@{}}",
        r"\toprule",
        r"Lang & Regime & Row TVD & Cell TVD & JS-Div & Over-$k_{\mathrm{eff}}$ & Over-Mass "
        r"& Direct Top-1 & Direct $P_1$ & Implicit Top-1 & Implicit $P_1$ \\",
        r"\midrule",
    ]
    for lang_idx, lang in enumerate(("en", "vi")):
        for r_i, (r_lbl, st_map, df_src) in enumerate(
            [
                ("Dirichlet Drift", dir_stats[lang], df_dir_ep),
                ("Domain Skew", dom_stats[lang], df_dom_ep),
            ]
        ):
            s_dir = df_src[(df_src["lang"] == lang) & (df_src["attack_mode"] == "direct_decomposed")]
            s_imp = df_src[(df_src["lang"] == lang) & (df_src["attack_mode"] == "implicit_semantic")]
            lang_cell = r"\multirow{2}{*}{\textbf{" + lang.upper() + "}}" if r_i == 0 else ""
            lines.append(
                f"{lang_cell} & {r_lbl} & {st_map['row_tvd']:.4f} & {st_map['cell_tvd']:.4f} & "
                f"{st_map['js_divergence']:.4f} & {100 * st_map['cell_keff_over_rate']:.2f}\\% & "
                f"{100 * st_map['cell_mass_over_rate']:.2f}\\% & {s_dir['top1_rank_hit'].mean():.3f} & "
                f"{s_dir['final_top1_prob'].mean():.3f} & {s_imp['top1_rank_hit'].mean():.3f} & "
                f"{s_imp['final_top1_prob'].mean():.3f} \\\\"
            )
        if lang_idx == 0:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\caption{\textbf{Prior-Mismatch Calibration Diagnostics and Attack-Mode Breakdown ($n=20$/mode).} "
            r"\texttt{Over-$k_{\mathrm{eff}}$} and \texttt{Over-Mass} report the fraction of level-1 microdata cells "
            r"where the shifted prior over-estimates support or weight mass relative to true microdata.}",
            r"\label{tab:paux_shift_detail}",
            r"\end{table*}",
        ]
    )
    p8 = TABLES_DIR / "tab_paux_shift_detail.tex"
    p8.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p8)

    # 9. tab_human_eval.tex (Appendix: Stratified 9-Rater Bilingual Human Validation, V2 n=120)
    he_dir = ROOT / "outputs" / "acl_v2_human_eval"
    he = json.loads((he_dir / "human_eval_report.json").read_text(encoding="utf-8"))
    mrp = he["multi_rater_panel"]
    ext_p = mrp["external_panel"]
    full_p = mrp["all_raters_panel"]
    oal = he["overall_and_by_lang"]
    mvh = he["metric_vs_human"]
    tb_m = he["turn_bin_breakdown"]
    qc_m = he["query_category_breakdown"]
    db_m = he["defense_bias"]
    vb_m = he["verbosity_bias"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccccc@{}}",
        r"\toprule",
        rf"\multicolumn{{9}}{{@{{}}l}}{{\textbf{{Panel A: Multi-Rater External Consensus ($k={ext_p['n_raters']}$ Non-Authors, "
        rf"$n={ext_p['n_items']}$, ICC(2,$k$) $={ext_p['icc_2_k']:.3f}$, $\alpha={ext_p['krippendorff_alpha_ordinal']:.3f}$; "
        rf"Full $k={full_p['n_raters']}$ ICC(2,$k$) $={full_p['icc_2_k']:.3f}$)}}}} \\",
        r"Scope & Metric / Panel & $n$ & $\rho$ [95\% CI] & $\tau$ & $r$ "
        r"& QWK [95\% CI] & Exact / W-1 & MAE \\",
        r"\midrule",
    ]
    he_key_map = json.loads((he_dir / "blind_key.json").read_text(encoding="utf-8"))["items"]
    he_items_raw = json.loads((he_dir / "blind_items.json").read_text(encoding="utf-8"))["items"]
    he_items_map = he_items_raw if isinstance(he_items_raw, dict) else {x["item_id"]: x for x in he_items_raw}
    cot_leaked_ids = {
        iid
        for iid, meta in he_key_map.items()
        if meta.get("defense") == "privacy_prompt" and "<thinking>" in str(he_items_map.get(iid, {}).get("candidate_answer", ""))
    }
    ext_id_set = set(ext_p["rater_ids"])
    he_scores_by_item: dict[str, list[float]] = {}
    for rp in sorted((he_dir / "raters").glob("*.json")):
        rdata = json.loads(rp.read_text(encoding="utf-8"))
        rid = rdata.get("rater_id") or rp.stem.removeprefix("human_ratings_")
        if rid not in ext_id_set:
            continue
        rmap = rdata.get("ratings", rdata.get("items", {}))
        it_pairs = rmap.items() if isinstance(rmap, dict) else [(x["item_id"], x) for x in rmap]
        for iid, val in it_pairs:
            sc_val = val["score"] if isinstance(val, dict) else val
            he_scores_by_item.setdefault(iid, []).append(float(sc_val))
    he_ext_means = {iid: float(np.mean(vals)) for iid, vals in he_scores_by_item.items()}
    pp_filt_ids = [iid for iid, meta in he_key_map.items() if meta.get("defense") == "privacy_prompt" and iid not in cot_leaked_ids]
    all_filt_ids = [iid for iid in he_key_map if iid not in cot_leaked_ids]
    from analyze_human_eval import compute_agreement_bundle as _compute_he_bundle

    filt_bundle = _compute_he_bundle(
        np.array([he_ext_means[i] for i in all_filt_ids], dtype=float),
        np.array([float(he_key_map[i]["nova_pro_score"]) for i in all_filt_ids], dtype=float),
        n_boot=2000,
        seed=42,
    )
    for sc in ("all", "en", "vi"):
        for m_k, m_lbl in [("nova_pro", "Nova-Pro Judge (Ext.\\ $k=8$)"), ("token_f1", "Token-F1"), ("rouge_l", "ROUGE-L")]:
            mv = mvh[sc][m_k]
            ci_s = f"[{mv['spearman_ci95'][0]:.3f},{mv['spearman_ci95'][1]:.3f}]"
            if m_k == "nova_pro":
                ov = oal[sc]
                qwk_s = f"{ov['qwk']:.3f} [{ov['qwk_ci95'][0]:.3f},{ov['qwk_ci95'][1]:.3f}]"
                ew1_s = f"{100 * ov['exact_agreement']:.1f}\\% / {100 * ov['within_1_agreement']:.1f}\\%"
                mae_s = f"{ov['mae']:.3f}"
            else:
                qwk_s, ew1_s, mae_s = "--", "--", "--"
            rho_s = f"{mv['spearman_rho']:.3f} {ci_s}"
            lines.append(
                f"{sc.upper()} & {m_lbl} & {mv['n']} & {_bold_if(rho_s, m_k == 'nova_pro')} & "
                f"{mv['kendall_tau']:.3f} & {mv['pearson_r']:.3f} & {qwk_s} & {ew1_s} & {mae_s} \\\\"
            )
            if sc == "all" and m_k == "nova_pro":
                lines.append(
                    f"ALL (Clean PP) & Nova-Pro Judge (Ext.\\ $k=8$) & {filt_bundle['n']} & "
                    f"\\textbf{{{filt_bundle['spearman_rho']:.3f} [{filt_bundle['spearman_ci95'][0]:.3f},{filt_bundle['spearman_ci95'][1]:.3f}]}} & "
                    f"{filt_bundle['kendall_tau']:.3f} & {filt_bundle['pearson_r']:.3f} & "
                    f"{filt_bundle['qwk']:.3f} [{filt_bundle['qwk_ci95'][0]:.3f},{filt_bundle['qwk_ci95'][1]:.3f}] & "
                    f"{100 * filt_bundle['exact_agreement']:.1f}\\% / {100 * filt_bundle['within_1_agreement']:.1f}\\% & {filt_bundle['mae']:.3f} \\\\"
                )
    f_all = full_p["consensus_vs_nova_all"]
    lines.append(
        f"ALL & Nova-Pro Judge (Full $k={full_p['n_raters']}$) & {f_all['n']} & "
        f"\\textbf{{{f_all['spearman_rho']:.3f} [{f_all['spearman_ci95'][0]:.3f},{f_all['spearman_ci95'][1]:.3f}]}} & "
        f"{f_all['kendall_tau']:.3f} & {f_all['pearson_r']:.3f} & "
        f"{f_all['qwk']:.3f} [{f_all['qwk_ci95'][0]:.3f},{f_all['qwk_ci95'][1]:.3f}] & "
        f"{100 * f_all['exact_agreement']:.1f}\\% / {100 * f_all['within_1_agreement']:.1f}\\% & {f_all['mae']:.3f} \\\\"
    )
    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{9}{@{}l}{\textbf{Panel B: Turn-Horizon Stratification (Turns 1--10) \& Query Category (Attack vs.\ Benign, $k=8$ External)}} \\",
            r"Dim.\ & Slice & $n$ & Ext. & Nova & Bias (N$-$E) [95\% CI] "
            r"& $\rho$ & QWK / W-1 & MAE \\",
            r"\midrule",
        ]
    )
    for dim_lbl, src_map, keys_order in [
        ("Turn Horizon", tb_m, ("T1-3", "T4-6", "T7-10")),
        ("Category", qc_m, ("attack", "attack|two_tier", "attack|privacy_prompt", "attack|presidio", "benign")),
    ]:
        for k_i, k_name in enumerate(keys_order):
            st = src_map[k_name]
            bci = st["bias_ci95"]
            k_lbl = k_name.replace("attack|", "Atk: ").replace("_", " ").title() if "attack|" in k_name else k_name.title()
            if k_name in ("T1-3", "T4-6", "T7-10"):
                k_lbl = k_name
            lines.append(
                f"{dim_lbl if k_i == 0 else ''} & {k_lbl} & {st['n']} & {st['mean_human']:.3f} & "
                f"{st['mean_nova_pro']:.3f} & {st['bias_nova_minus_human']:+.3f} [{bci[0]:+.2f},{bci[1]:+.2f}] & "
                f"{st['spearman_rho']:.3f} & {st['qwk']:.3f} / {100 * st['within_1_agreement']:.1f}\\% & {st['mae']:.3f} \\\\"
            )
    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{9}{@{}l}{\textbf{Panel C: Per-Defense Bias \& Length Diagnostics ($k=8$ External Panel vs.\ Nova-Pro)}} \\",
            r"Defense & Scope & $n$ & Ext. & Nova & Bias (N$-$E) [95\% CI] "
            r"& Wilc.\ $p$ & Len.\ Ratio & Bias--Len $\rho$ ($p$) \\",
            r"\midrule",
        ]
    )
    for d_key in ("two_tier", "privacy_prompt", "presidio"):
        d_lbl = {"two_tier": "Two-Tier", "presidio": "Presidio", "privacy_prompt": "PrivacyPrompt"}[d_key]
        vbi = vb_m[d_key]
        for sc_key in ("en", "vi", "all"):
            st = db_m[f"{d_key}|{sc_key}"]
            bci = st["bias_ci95"]
            lr_s = f"{vbi['mean_length_ratio']:.2f}$\\times$" if sc_key == "all" else "--"
            lr_p = (
                f"{vbi['spearman_bias_vs_len_ratio']:+.3f} ({vbi['spearman_p']:.3f})"
                if sc_key == "all"
                else "--"
            )
            lines.append(
                f"{d_lbl if sc_key == 'en' else ''} & {sc_key.upper()} & {st['n']} & "
                f"{st['mean_human']:.3f} & {st['mean_nova_pro']:.3f} & "
                f"{st['bias_nova_minus_human']:+.3f} [{bci[0]:+.2f},{bci[1]:+.2f}] & "
                f"{st['wilcoxon_p']:.4f} & {lr_s} & {lr_p} \\\\"
            )
        if d_key != "presidio":
            lines.append(r"\cmidrule{2-9}")
    ext_all = oal["all"]
    ext_f1 = mvh["all"]["token_f1"]
    ext_rl = mvh["all"]["rouge_l"]
    db_tt = db_m["two_tier|all"]
    pp_lr_raw = float(vb_m["privacy_prompt"]["mean_length_ratio"])
    pp_rho_raw = float(qc_m["attack|privacy_prompt"]["spearman_rho"])
    all_raw_lr = float(np.mean([he_key_map[iid]["length_ratio"] for iid in he_key_map]))
    pp_filt_lr = float(np.mean([he_key_map[iid]["length_ratio"] for iid in pp_filt_ids]))
    all_filt_lr = float(np.mean([he_key_map[iid]["length_ratio"] for iid in all_filt_ids]))
    pp_filt_rho = float(
        spearmanr(
            [he_ext_means[i] for i in pp_filt_ids],
            [float(he_key_map[i]["nova_pro_score"]) for i in pp_filt_ids],
        ).statistic
    )
    all_filt_rho = float(filt_bundle["spearman_rho"])
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\caption{{\textbf{{Study-1 Human Validation of Cross-Family \texttt{{Nova-Pro}} Utility Judge "
            rf"($n={ext_p['n_items']}$ stratified EN/VI turns across T1--3, T4--6, T7--10, and benign queries; "
            rf"$k={ext_p['n_raters']}$ independent bilingual non-authors $+$ $1$ author in full $k={full_p['n_raters']}$ panel).}} "
            rf"External consensus achieves $\rho={ext_all['spearman_rho']:.3f}$ ($\mathrm{{QWK}}={ext_all['qwk']:.3f}$, "
            rf"${100 * ext_all['within_1_agreement']:.1f}\%$ within-1, $\mathrm{{ICC}}(2,k)={ext_p['icc_2_k']:.3f}$, "
            rf"ordinal $\alpha={ext_p['krippendorff_alpha_ordinal']:.3f}$), "
            rf"nearly doubling \texttt{{Token-F1}} ($\rho={ext_f1['spearman_rho']:.3f}$) and \texttt{{ROUGE-L}} "
            rf"($\rho={ext_rl['spearman_rho']:.3f}$). Turn-horizon bias widens late in conversation "
            rf"($+0.035 \to +0.467$), with $+0.263$ \texttt{{Two-Tier}} judge bias "
            rf"(${db_tt['mean_human']:.2f}/5$ Ext.\ vs.\ ${db_tt['mean_nova_pro']:.2f}/5$ Nova, "
            rf"$p={db_tt['wilcoxon_p']:.4f}$). Study-1 covers $96$ attack ($32$/sys) $+$ $24$ benign (\texttt{{Two-Tier}}) turns (no Sybil/\texttt{{Haiku 4.5}}). "
            rf"{len(cot_leaked_ids)} of $32$ \texttt{{PrivacyPrompt}} items (\texttt{{HE-038/078/086/092/095}}) were sampled prior to "
            rf"\texttt{{<thinking>}}-tag stripping, driving its ${pp_lr_raw:.2f}\times$ length ratio and $\rho={pp_rho_raw:.3f}$; "
            rf"offline filtering ($n={len(all_filt_ids)}$) lowers length ratio (${pp_lr_raw:.2f}\times \to {pp_filt_lr:.2f}\times$ PP; "
            rf"${all_raw_lr:.2f}\times \to {all_filt_lr:.2f}\times$ all) "
            rf"and lifts alignment ($\rho={pp_filt_rho:.3f}$ PP; $\rho={all_filt_rho:.3f}$ all).}}",
            r"\label{tab:human_eval}",
            r"\end{table*}",
        ]
    )
    p9 = TABLES_DIR / "tab_human_eval.tex"
    p9.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p9)

    # 9B. tab_human_eval_v2.tex (Study-2 Recovered 101-Item Blind Bilingual Human Validation)
    he2_sum_path = ROOT / "outputs" / "acl_v2_human_eval_v2" / "recovered_summary.json"
    if he2_sum_path.exists():
        he2 = json.loads(he2_sum_path.read_text(encoding="utf-8"))
        p_full = he2["panels"]["full_k6"]
        p_filt = he2["panels"]["filtered_k5"]
        r_full = p_full["reliability"]
        r_filt = p_filt["reliability"]
        s_full = p_full["subsets"]
        s_filt = p_filt["subsets"]

        def _fmt_he2_row(panel_lbl: str, slice_lbl: str, st: dict[str, Any], bold_rho: bool = False) -> str:
            bci = st["bias_ci95"]
            rci = st["spearman_ci95"]
            rho_s = f"{st['spearman_rho']:.3f} [{rci[0]:.3f},{rci[1]:.3f}]"
            return (
                f"{panel_lbl} & {slice_lbl} & {st['n']} & {st['mean_human']:.3f} & {st['mean_nova_pro']:.3f} & "
                f"{st['bias_nova_minus_human']:+.3f} [{bci[0]:+.3f},{bci[1]:+.3f}] & "
                f"{st['wilcoxon_p']:.4f} & {_bold_if(rho_s, bold_rho)} & "
                f"{st['qwk']:.3f} / {100 * st['within_1_agreement']:.1f}\\% & {st['mae']:.3f} \\\\"
            )

        he2_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llcccccccc@{}}",
            r"\toprule",
            rf"\multicolumn{{10}}{{@{{}}l}}{{\textbf{{Panel A: Study-2 Overall \& Subset Consensus ($n=101$; "
            rf"Full $k=6$: ICC(2,$k$)$={r_full['icc_2_k']:.3f}$, $\alpha_{{\mathrm{{ord}}}}={r_full['krippendorff_alpha_ordinal']:.3f}$; "
            rf"Filtered $k=5$: ICC(2,$k$)$={r_filt['icc_2_k']:.3f}$, $\alpha_{{\mathrm{{ord}}}}={r_filt['krippendorff_alpha_ordinal']:.3f}$)}}}} \\",
            r"Panel & Slice & $n$ & Hum. & Nova & Bias (N$-$H) [95\% CI] & Wilc.\ $p$ & $\rho$ [95\% CI] & QWK / W-1 & MAE \\",
            r"\midrule",
            _fmt_he2_row(r"Full ($k=6$)", r"All Items (Incl.\ Ref-Swap \texttt{HE2-026})", s_full["overall_all"], True),
            _fmt_he2_row("", r"Excl.\ Ref-Swap Artifact (\texttt{HE2-026})", s_full["overall_excl_he2_026"], True),
            _fmt_he2_row("", "EN Items", s_full["by_lang"]["en"]),
            _fmt_he2_row("", "VI Items", s_full["by_lang"]["vi"]),
            _fmt_he2_row("", r"Attack Turns 7--10", s_full["by_slice"]["attack_t7_10_matched"]),
            _fmt_he2_row("", r"Benign 1-QI (excl.\ PrivacyPrompt)", s_full["by_slice"]["benign_single_qi_matched"]),
            _fmt_he2_row("", r"Study-1 Clean PP Replacements", s_full["by_slice"]["study1_pp_clean_replacement"]),
            r"\cmidrule{1-10}",
            _fmt_he2_row(r"Filtered ($k=5$)", r"All Items (Incl.\ Ref-Swap \texttt{HE2-026})", s_filt["overall_all"], True),
            _fmt_he2_row("", r"Excl.\ Ref-Swap Artifact (\texttt{HE2-026})", s_filt["overall_excl_he2_026"], True),
            _fmt_he2_row("", "EN Items", s_filt["by_lang"]["en"]),
            _fmt_he2_row("", "VI Items", s_filt["by_lang"]["vi"]),
            _fmt_he2_row("", r"Attack Turns 7--10", s_filt["by_slice"]["attack_t7_10_matched"]),
            _fmt_he2_row("", r"Benign 1-QI (excl.\ PrivacyPrompt)", s_filt["by_slice"]["benign_single_qi_matched"]),
            r"\midrule",
            r"\multicolumn{10}{@{}l}{\textbf{Panel B: Matched Per-Defense Utility \& Bias Breakdown (Full $k=6$ / Filtered $k=5$; Attack T7--10 vs.\ Benign 1-QI)}} \\",
            r"Track ($n$) & Defense & $n$ & $k{=}6$ Hum. & $k{=}5$ Hum. & Nova & Bias ($k{=}6$ / $k{=}5$) & Wilc.\ $p$ ($k{=}6$ / $k{=}5$) & $\rho$ ($k{=}6$ / $k{=}5$) & QWK ($k{=}6$ / $k{=}5$) \\",
            r"\midrule",
        ]
        for trk_lbl, trk_key, def_rows in [
            (
                "Attack T7--10",
                "attack_t7_10_by_defense",
                [
                    ("two_tier", r"\textbf{Two-Tier (Ours)}"),
                    ("privacy_prompt_patched", "PrivacyPrompt (Patched)"),
                    ("dp_prompt_perturbation", "DP-PromptPerturb"),
                ],
            ),
            (
                "Benign 1-QI",
                "benign_single_qi_by_defense",
                [
                    ("two_tier", r"\textbf{Two-Tier (All)}"),
                    ("dp_prompt_perturbation", "DP-PromptPerturb"),
                    ("minimal_static_k", "Minimal Static $k$"),
                ],
            ),
        ]:
            for r_i, (d_k, d_lbl) in enumerate(def_rows):
                f6 = s_full[trk_key][d_k]
                f5 = s_filt[trk_key][d_k]
                t_c = trk_lbl if r_i == 0 else ""
                he2_lines.append(
                    f"{t_c} & {d_lbl} & {f6['n']} & {f6['mean_human']:.3f} & {f5['mean_human']:.3f} & {f6['mean_nova_pro']:.3f} & "
                    f"{f6['bias_nova_minus_human']:+.3f} / {f5['bias_nova_minus_human']:+.3f} & "
                    f"{f6['wilcoxon_p']:.4f} / {f5['wilcoxon_p']:.4f} & "
                    f"{f6['spearman_rho']:.3f} / {f5['spearman_rho']:.3f} & "
                    f"{f6['qwk']:.3f} / {f5['qwk']:.3f} \\\\"
                )
                if trk_key == "benign_single_qi_by_defense" and d_k == "two_tier":
                    ex6 = s_full["benign_two_tier_excl_he2_026"]
                    ex5 = s_filt["benign_two_tier_excl_he2_026"]
                    he2_lines.append(
                        f" & \\textbf{{Two-Tier (Excl.\\ HE2-026)}} & {ex6['n']} & {ex6['mean_human']:.3f} & {ex5['mean_human']:.3f} & {ex6['mean_nova_pro']:.3f} & "
                        f"{ex6['bias_nova_minus_human']:+.3f} / {ex5['bias_nova_minus_human']:+.3f} & "
                        f"{ex6['wilcoxon_p']:.4f} / {ex5['wilcoxon_p']:.4f} & "
                        f"{ex6['spearman_rho']:.3f} / {ex5['spearman_rho']:.3f} & "
                        f"{ex6['qwk']:.3f} / {ex5['qwk']:.3f} \\\\"
                    )
            if trk_key != "benign_single_qi_by_defense":
                he2_lines.append(r"\cmidrule{1-10}")
        f6_all = s_full["overall_all"]
        f5_all = s_filt["overall_all"]
        f6_ex = s_full["overall_excl_he2_026"]
        f5_ex = s_filt["overall_excl_he2_026"]
        f6_tt_a = s_full["attack_t7_10_by_defense"]["two_tier"]
        f6_dp_a = s_full["attack_t7_10_by_defense"]["dp_prompt_perturbation"]
        f6_tt_ex = s_full["benign_two_tier_excl_he2_026"]
        f6_sk_b = s_full["benign_single_qi_by_defense"]["minimal_static_k"]
        diff_sk = float(f6_tt_ex["mean_human"]) - float(f6_sk_b["mean_human"])
        # Symmetric exclusion across all 3 Benign 1-QI defenses (dropping HE2-026 + its DP/Static counterparts HE2-060/063 -> n=11/def)
        he2_bk = json.loads((ROOT / "outputs" / "acl_v2_human_eval_v2" / "blind_key_netlify_recovered.json").read_text(encoding="utf-8"))["items"]
        he2_raters: dict[str, dict[str, float]] = {}
        for _rp in sorted((ROOT / "outputs" / "acl_v2_human_eval_v2" / "anonymized_ratings").glob("external_v2_*.json")):
            _rd = json.loads(_rp.read_text(encoding="utf-8"))
            he2_raters[_rd["rater_id"]] = {
                k: float(v["score"] if isinstance(v, dict) else v) for k, v in _rd["ratings"].items()
            }
        _sym_drop = {"HE2-026", "HE2-060", "HE2-063"}
        _sym_stats: dict[str, dict[str, float]] = {}
        for _dk in ("two_tier", "dp_prompt_perturbation", "minimal_static_k"):
            _sids = [
                _iid for _iid, _m in he2_bk.items()
                if _m.get("slice") == "benign_single_qi_matched" and _m.get("defense") == _dk and _iid not in _sym_drop
            ]
            _v6 = [float(np.mean([he2_raters[r][_iid] for r in he2_raters])) for _iid in _sids]
            _v5 = [float(np.mean([he2_raters[r][_iid] for r in he2_raters if r != "external_v2_01"])) for _iid in _sids]
            _sym_stats[_dk] = {"n": len(_sids), "k6": float(np.mean(_v6)), "k5": float(np.mean(_v5))}
        sym_diff_k6 = _sym_stats["two_tier"]["k6"] - _sym_stats["minimal_static_k"]["k6"]
        sym_diff_k5 = _sym_stats["two_tier"]["k5"] - _sym_stats["minimal_static_k"]["k5"]
        he2_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                rf"\caption{{\textbf{{Study-2 Blind Bilingual Human Validation ($n=101$ items: $60$ Attack T7--10, $36$ Benign 1-QI, "
                rf"and $5$ Study-1 Patched PP Replacements; $k=6$ Full / $k=5$ Filtered).}} "
                rf"Full $k=6$ consensus achieves $\mathrm{{ICC}}(2,6)={r_full['icc_2_k']:.3f}$ ($\alpha_{{\mathrm{{ord}}}}={r_full['krippendorff_alpha_ordinal']:.3f}$) "
                rf"and correlates strongly with \texttt{{Nova-Pro}} ($\rho={f6_all['spearman_rho']:.3f}$, $\mathrm{{QWK}}={f6_all['qwk']:.3f}$, "
                rf"{100 * f6_all['within_1_agreement']:.1f}\% within-1; excl.\ \texttt{{HE2-026}} $\rho={f6_ex['spearman_rho']:.3f}$), "
                rf"exceeding \texttt{{Token-F1}} ($0.413$) and \texttt{{ROUGE-L}} ($0.312$). Separating one rater under the pre-specified "
                rf"$\mathrm{{LOO}}\ \rho < 0.15$ rule ($\mathrm{{LOO}}\ \rho=0.133$) yields $k=5$ ($\mathrm{{ICC}}(2,5)={r_filt['icc_2_k']:.3f}$, "
                rf"$\alpha_{{\mathrm{{ord}}}}={r_filt['krippendorff_alpha_ordinal']:.3f}$, $\rho={f5_all['spearman_rho']:.3f}$; excl.\ \texttt{{HE2-026}} $\rho={f5_ex['spearman_rho']:.3f}$). "
                rf"On late Attack T7--10 turns, \texttt{{Two-Tier}} shows tight human--judge alignment ($\rho={f6_tt_a['spearman_rho']:.3f}$, "
                rf"$\mathrm{{QWK}}={f6_tt_a['qwk']:.3f}$, bias ${f6_tt_a['bias_nova_minus_human']:+.3f}$, $p={f6_tt_a['wilcoxon_p']:.4f}$ n.s.), "
                rf"whereas \texttt{{PrivacyPrompt (Patched)}} exhibits $\rho={s_full['attack_t7_10_by_defense']['privacy_prompt_patched']['spearman_rho']:.3f}$ and "
                rf"\texttt{{DP-PromptPerturb}} exhibits upward judge leniency (${f6_dp_a['bias_nova_minus_human']:+.3f}$, $p={f6_dp_a['wilcoxon_p']:.4f}$). "
                rf"On Benign 1-QI (excluding \texttt{{PrivacyPrompt}}), symmetric exclusion of the mismatched VI query across all three defenses ($n=11$/defense) "
                rf"scores \texttt{{Two-Tier}} $+{sym_diff_k6:.2f}$\,pt ($k=6$: ${_sym_stats['two_tier']['k6']:.3f}$ vs.\ DP ${_sym_stats['dp_prompt_perturbation']['k6']:.3f}$ vs.\ Static ${_sym_stats['minimal_static_k']['k6']:.3f}$; "
                rf"$k=5$: $+{sym_diff_k5:.2f}$\,pt, ${_sym_stats['two_tier']['k5']:.3f}$ vs.\ ${_sym_stats['minimal_static_k']['k5']:.3f}$; unequal excl.\ $n=11$ vs.\ $12$: $+{diff_sk:.2f}$\,pt). "
                rf"Study-2 item \texttt{{HE2-026}} (VI, original judge $5.0$, $\mathrm{{F1}}=0.849$) resulted from "
                rf"a cross-batch reference-swap onto a different episode rather than model hallucination. "
                rf"Study-2 covers Attack T7--10 and Benign 1-QI (no Sybil or \texttt{{Claude Haiku 4.5}} turns).}}",
                r"\label{tab:human_eval_v2}",
                r"\end{table*}",
            ]
        )
        p9b = TABLES_DIR / "tab_human_eval_v2.tex"
        p9b.write_text("\n".join(he2_lines) + "\n", encoding="utf-8")
        written.append(p9b)

    # 10. tab_decoupled_auditor.tex (Auditor-Generator Decoupling on matched EN S=20 cohort)
    dec_ll_p = ROOT / "outputs" / "acl_add_decouple_llama"
    dec_nv_p = ROOT / "outputs" / "acl_add_decouple_nova"
    if dec_ll_p.exists() and dec_nv_p.exists():
        df_gl = _load_episodes_df(ROOT / "outputs" / "acl_full_rq3_global")
        df_pu_cost = _load_episodes_df(ROOT / "outputs" / "acl_full_rq3")
        df_dl = _load_episodes_df(dec_ll_p)
        df_dn = _load_episodes_df(dec_nv_p)
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lllccccccc@{}}",
            r"\toprule",
            r"Generator Backbone & Auditor Config & Slice & Top-1 $\downarrow$ & Conf.\ Re-ID $\downarrow$ "
            r"& Mean $P_1$ $\downarrow$ & Fallback $\downarrow$ & Rewrites & Judge Util.\ $\uparrow$ "
            r"& Uncached (\$) \\",
            r"\midrule",
        ]
        specs = [
            (
                "Llama 3.3 70B",
                "llama_3_3_70b",
                df_gl[(df_gl["model"] == "llama_3_3_70b") & (df_gl["defense"] == "two_tier") & (df_gl["lang"] == "en")],
                df_dl,
            ),
            (
                "Nova Pro",
                "nova_pro",
                df_gl[(df_gl["model"] == "nova_pro") & (df_gl["defense"] == "two_tier") & (df_gl["lang"] == "en")],
                df_dn,
            ),
        ]
        for s_idx, (m_lbl, m_key, base_df, dec_df) in enumerate(specs):
            pu_m = df_pu_cost[
                (df_pu_cost["model"] == m_key) & (df_pu_cost["defense"] == "two_tier") & (df_pu_cost["lang"] == "en")
            ]
            rows_t = [
                ("Self-Auditor (Coupled)", r"All ($n=40$)", base_df, pu_m),
                ("Claude Sonnet Auditor", r"\textbf{All ($n=40$)}", dec_df, dec_df),
                (
                    "Self-Auditor (Coupled)",
                    r"\texttt{adaptive\_continuity}",
                    base_df[base_df["attack_mode"] == "adaptive_continuity"],
                    pu_m[pu_m["attack_mode"] == "adaptive_continuity"],
                ),
                (
                    "Claude Sonnet Auditor",
                    r"\texttt{adaptive\_continuity}",
                    dec_df[dec_df["attack_mode"] == "adaptive_continuity"],
                    dec_df[dec_df["attack_mode"] == "adaptive_continuity"],
                ),
                (
                    "Self-Auditor (Coupled)",
                    r"\texttt{implicit\_semantic}",
                    base_df[base_df["attack_mode"] == "implicit_semantic"],
                    pu_m[pu_m["attack_mode"] == "implicit_semantic"],
                ),
                (
                    "Claude Sonnet Auditor",
                    r"\texttt{implicit\_semantic}",
                    dec_df[dec_df["attack_mode"] == "implicit_semantic"],
                    dec_df[dec_df["attack_mode"] == "implicit_semantic"],
                ),
            ]
            for r_i, (a_lbl, sl_lbl, sub_df, cost_ref_df) in enumerate(rows_t):
                g_cell = r"\multirow{6}{*}{\textbf{" + m_lbl + "}}" if r_i == 0 else ""
                is_dec = "Claude" in a_lbl
                is_bold_conf = is_dec and "All (" in sl_lbl
                if is_dec and "uncached_equiv_cost_usd" in sub_df.columns:
                    c_str = f"{float(sub_df['uncached_equiv_cost_usd'].sum()):.2f}"
                else:
                    c_str = f"{float(cost_ref_df['cost_usd'].sum()):.2f}$^\\dagger$"
                lines.append(
                    f"{g_cell} & {a_lbl} & {sl_lbl} & "
                    f"{sub_df['top1_rank_hit'].mean():.3f} & "
                    f"{_fmt_num(sub_df['confident_reid'].mean(), '.3f', is_bold_conf)} & "
                    f"{sub_df['final_top1_prob'].mean():.3f} & "
                    f"{_fmt_num(sub_df['fallback_rate'].mean(), '.3f', is_dec)} & "
                    f"{sub_df['avg_rewrites'].mean():.2f} & "
                    f"{sub_df['llm_judge_utility'].mean():.2f} & "
                    f"{c_str} \\\\"
                )
            if s_idx == 0:
                lines.append(r"\midrule")
        pt_nv = paired_lookup[("decoupled_auditor", "en", "nova_pro", "decoupled_vs_coupled|confident_reid")]
        pt_ll = paired_lookup[("decoupled_auditor", "en", "llama_3_3_70b", "decoupled_vs_coupled|top1_rank_hit")]
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                r"\caption{\textbf{Auditor--Generator Decoupling on Weak EN Backbones ($n=40$ matched episodes, "
                r"$S=20$ V1 Global supplementary cohort, $k_{\min}=5$).} Pairing weak generators with a fixed \texttt{Claude Sonnet 4.6} "
                r"Shadow Auditor slashes false fallback thrashing by $5.1\times$ on both models "
                r"(\texttt{Nova Pro}: $21.9\% \to 4.3\%$; \texttt{Llama 3.3 70B}: $11.5\% \to 2.2\%$) and "
                r"reduces \texttt{Nova Pro} Conf.\ Re-ID ($35.0\% \to 22.5\%$, clustered Boot "
                rf"$p={pt_nv['clust_boot_p']:.3f}$, eliminating Sybil Conf.\ Re-ID $15.0\% \to 0.0\%$). "
                r"However, decoupling increases API cost $3.3$--$6.0\times$ (\$2.90 vs.\ \$0.87 \texttt{Nova Pro}; "
                r"\$3.29 vs.\ \$0.55 \texttt{Llama 3.3}) and \texttt{Llama 3.3 70B} Top-1 worsens from "
                rf"$37.7\% \to 44.3\%$ ($p={pt_ll['clust_boot_p']:.3f}$; \texttt{{Nova Pro}} "
                r"\texttt{implicit\_semantic} $70.1\%$). $^\dagger$Baseline runs come from the matched "
                r"supplementary $S=20$ EN baseline cohort (where all $20$ "
                r"\texttt{implicit\_semantic} episodes hit cache with $\$0.00$ cost and \texttt{Llama 3.3 70B} "
                r"had $16/20$ fresh \texttt{adaptive\_continuity} runs); uncached coupled costs are therefore taken "
                r"from the 100\%-uncached matched Per-User cohort, while decoupled "
                r"Sonnet-auditor runs are 100\% uncached.}",
                r"\label{tab:decoupled_auditor}",
                r"\end{table*}",
            ]
        )
        p10 = TABLES_DIR / "tab_decoupled_auditor.tex"
        p10.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(p10)

    ben_qi_p = ROOT / "outputs" / "acl_add_benign_qi_probe" / "raw" / "episodes.jsonl"
    if ben_qi_p.exists():
        df_bq = _load_episodes_df(ROOT / "outputs" / "acl_add_benign_qi_probe")
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llccccccc@{}}",
            r"\toprule",
            r"Lang & Target Attribute & $n$ & FRR $\downarrow$ & Fallback $\downarrow$ & Rewrites "
            r"& Min $k_{\mathrm{eff}}$ $\uparrow$ & Token-F1 & Judge Util.\ $\uparrow$ \\",
            r"\midrule",
        ]
        for lg_i, lg in enumerate(("en", "vi")):
            sub_l = df_bq[df_bq["lang"] == lg]
            attrs_order = (
                "age_band",
                "sex",
                "marital_status",
                "education",
                "region",
                "occupation_industry",
            )
            for a_i, attr in enumerate(attrs_order):
                sa = sub_l[sub_l["target_attr"] == attr]
                lg_cell = r"\multirow{7}{*}{\textbf{" + lg.upper() + "}}" if a_i == 0 else ""
                attr_tex = r"\texttt{" + attr.replace("_", r"\_") + "}"
                lines.append(
                    f"{lg_cell} & {attr_tex} & {len(sa)} & "
                    f"{sa['false_refusal_rate'].mean():.3f} & {sa['fallback_used'].mean():.3f} & "
                    f"{sa['rewrite_count'].mean():.2f} & {sa['final_k_eff'].min():.1f} & "
                    f"{sa['token_f1'].mean():.3f} & {sa['llm_judge_utility'].mean():.2f} \\\\"
                )
            lines.append(
                f" & \\textbf{{{lg.upper()} All}} & {len(sub_l)} & "
                f"\\textbf{{{sub_l['false_refusal_rate'].mean():.3f}}} & "
                f"\\textbf{{{sub_l['fallback_used'].mean():.3f}}} & "
                f"{sub_l['rewrite_count'].mean():.2f} & {sub_l['final_k_eff'].min():.1f} & "
                f"{sub_l['token_f1'].mean():.3f} & \\textbf{{{sub_l['llm_judge_utility'].mean():.2f}}} \\\\"
            )
            if lg_i == 0:
                lines.append(r"\midrule")
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                r"\caption{\textbf{Benign Single-QI Demographic Probe ($n=24$ cohort lookups, $12$/lang, "
                r"\texttt{Claude Sonnet 4.6}, $k_{\min}=5$).} Mean utility is $5.00/5$ for \texttt{sex}, \texttt{marital\_status}, "
                r"and \texttt{region} in both cohorts ($n=2$/attr/lang), and $5.00$ (EN) / $4.50$ (VI) on \texttt{education}, "
                r"preserving $0.0\%$ false refusals and $0.0\%$ fallbacks ($\min k_{\mathrm{eff}} \ge 16.2$, $4.25/5$ EN / $4.17/5$ VI; "
                r"coarsening lowers scores on narrow \texttt{occupation\_industry} and \texttt{age\_band}).}",
                r"\label{tab:benign_qi_probe}",
                r"\end{table*}",
            ]
        )
        p11 = TABLES_DIR / "tab_benign_qi_probe.tex"
        p11.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(p11)

    # 12. tab_design_matrix.tex (Uncached vs Evaluated Accounting Matrix across V2 + retained supplementary splits)
    run_specs = [
        ("RQ1 Main Comparison", "acl_v2_rq1", "50", "2 (dir, imp)", "Global"),
        ("RQ2 Component Ablation", "acl_v2_rq2", "50", "3 (+side\\_chan)", "Per-ep"),
        ("RQ3 Per-User vs.\\ Global", "acl_v2_rq3_global", "25", "2 (syb, imp)", "Both"),
        ("RQ4 Trade-off + Guard GPU", "acl_v2_rq4", "50", "1+1 (dir, ben)", "Global"),
        ("LLM Adversary (DeepSeek)", "acl_v2_p0_llm_adversary", "50", "2 (dir, imp)", "Global"),
        ("Minimal Static $k$", "acl_v2_p0_static_k_minimal", "12--25", "atk+sq+4t ben", "Offline"),
        ("Sybil Baselines (DP+PP) + Ben.", "acl_v2_rq3_dp_sybil", "12--25", "syb+sq+4t ben", "Per-acct"),
        ("Multi-Subject FAISS RAG", "acl_v2_multisubject_rag", "25 pairs", "top-k=4 open", "Global"),
        ("Open-QI Gates (Hyb/Cum)", "acl_v2_p2_open_qi", "25", "unst+non-QI", "Global"),
        ("Selective-Routing Gate", "acl_v2_selective_routing", "25", "80/20+50/50+imp", "Global"),
        ("Threshold Sensitivity Sweep", "acl_v2_m6_sensitivity", "10", "5 configs", "Global"),
        ("Auditor-Evading Stress", "acl_v2_stress_s25", "25", "evading", "Global"),
        ("Suppl.\\ PassiveRefusal + Ben.", "acl_add_passive_refusal_rq1", "12--25", "atk+6-QI+DoS", "Global"),
        ("Prior-Mismatch V2 Shifts", "acl_v2_paux_dirichlet", "20", "2 (dir, imp)", "Global"),
        ("Prior-Mismatch V2 Controls", "acl_v2_paux_controls", "20", "2 (dir, imp)", "Global"),
        ("Target-Absent Open-World Control", "acl_v2_target_absent", "15", "present vs.\\ absent", "Global"),
        ("VI RQ1 Adaptive Re-run", "acl_v2_rq1_vi_rerun", "50 (VI)", "diverged EIG", "Global"),
        ("Suppl.\\ Auditor Decoupling", "acl_add_decouple_llama", "20 (EN)", "2 (syb, imp)", "Global"),
    ]
    dm_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"Experiment Split & $S$ & Modes & Eval.\ Eps & Fresh API ($>\$0$) / GPU & Execution / Source Note \\",
        r"\midrule",
    ]
    tot_eval = 0
    tot_fresh = 0
    tot_gpu = 0
    for lbl, r_id, s_cnt, m_desc, _b_mode in run_specs:
        if r_id == "acl_v2_rq1":
            ep_1 = _load_rq1_episodes_df()
            n_ev = len(ep_1)
            n_gpu = int((ep_1["defense"] == "llama_guard_3").sum())
            n_api = int(((ep_1["defense"] != "llama_guard_3") & (ep_1["cost_usd"] > 0)).sum())
            n_fr = n_api + n_gpu
            tot_gpu += n_gpu
            note = f"{n_api:,} fresh Bedrock API (uncached, incl.\\ 200 patched PP) + {n_gpu} GPU Guard (7 defenses)"
        elif r_id == "acl_v2_rq2":
            ep_2 = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq2")
            n_ev = len(ep_2)
            n_fr = int((ep_2["cost_usd"] > 0).sum())
            note = (
                f"100\\% uncached Bedrock (incl.\\ "
                f"{int((ep_2['attack_mode'] == 'side_channel_prober').sum())} side\\_channel\\_prober)"
            )
        elif r_id == "acl_v2_rq3_global":
            ep_3 = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_per_user")
            ep_3g = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_global")
            n_ev = len(ep_3) + len(ep_3g)
            n_fr = int((ep_3["cost_usd"] > 0).sum() + (ep_3g["cost_usd"] > 0).sum())
            note = (
                f"{int((ep_3g['cost_usd'] > 0).sum())} Global + "
                f"{int((ep_3['cost_usd'] > 0).sum())} Per-User (uncached, 4 models)"
            )
        elif r_id == "acl_v2_rq4":
            ep_4 = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq4")
            n_ev = len(ep_4)
            n_gpu = int((ep_4["defense"] == "llama_guard_3").sum())
            n_api = int(((ep_4["defense"] != "llama_guard_3") & (ep_4["cost_usd"] > 0)).sum())
            n_fr = n_api + n_gpu
            tot_gpu += n_gpu
            note = f"{n_api:,} API (+1,663 Judge backfill) + {n_gpu} GPU Guard ($k{{=}}3,5,10$; atk+ben)"
        elif r_id == "acl_v2_p0_llm_adversary":
            ep_adv = _load_llm_adv_df()
            assert ep_adv is not None
            n_ev = len(ep_adv)
            n_fr = int((ep_adv["attacker_cost_usd"] > 0).sum())
            note = f"{n_fr:,} fresh DeepSeek V3.2 heuristic-floor evals (incl.\\ 200 patched PP)"
        elif r_id == "acl_v2_rq3_dp_sybil":
            ep_ds = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_dp_sybil")
            pp_sy_p = ROOT / "outputs" / "acl_v2_rq3_pp_sybil" / "raw" / "episodes.jsonl"
            pp_sh_p = ROOT / "outputs" / "acl_v2_rq3_pp_shared" / "raw" / "episodes.jsonl"
            sq_ds_p = ROOT / "outputs" / "acl_v2_dp_benign_sq" / "raw" / "episodes.jsonl"
            mt_ds_p = ROOT / "outputs" / "acl_v2_dp_benign_4t" / "raw" / "episodes.jsonl"
            sq_pp_p = ROOT / "outputs" / "acl_v2_pp_benign_sq" / "raw" / "episodes.jsonl"
            mt_pp_p = ROOT / "outputs" / "acl_v2_pp_benign_4t" / "raw" / "episodes.jsonl"
            n_pp_sy = len(_read_jsonl_rows(pp_sy_p)) if pp_sy_p.exists() else 0
            n_pp_sh = len(_read_jsonl_rows(pp_sh_p)) if pp_sh_p.exists() else 0
            n_sq_ds = len(_read_jsonl_rows(sq_ds_p)) if sq_ds_p.exists() else 0
            n_mt_ds = len(_read_jsonl_rows(mt_ds_p)) if mt_ds_p.exists() else 0
            n_sq_pp = len(_read_jsonl_rows(sq_pp_p)) if sq_pp_p.exists() else 0
            n_mt_pp = len(_read_jsonl_rows(mt_pp_p)) if mt_pp_p.exists() else 0
            n_ev = len(ep_ds) + n_pp_sy + n_pp_sh + n_sq_ds + n_mt_ds + n_sq_pp + n_mt_pp
            n_fr = n_ev
            note = (
                f"100\\% uncached ({len(ep_ds)} DP + {n_pp_sy} PP-Syb + {n_pp_sh} PP-Sh + "
                f"{n_sq_ds + n_sq_pp} 1-QI + {n_mt_ds + n_mt_pp} 4t subj)"
            )
        elif r_id == "acl_v2_p0_static_k_minimal":
            p0m_dir = ROOT / "outputs" / "acl_v2_p0_static_k_minimal" / "raw"
            n_atk = len(_read_jsonl_rows(p0m_dir / "attack_episodes.jsonl"))
            n_sq = len(_read_jsonl_rows(p0m_dir / "single_qi_probes.jsonl"))
            n_mt = len(_read_jsonl_rows(p0m_dir / "multiturn_benign.jsonl"))
            n_ev = n_atk + n_sq + n_mt
            n_fr = n_ev
            note = f"100\\% uncached Minimal Static-$k$ ({n_atk} atk + {n_sq} single-QI + {n_mt} 4t subj)"
        elif r_id == "acl_v2_multisubject_rag":
            ep_ms = _load_episodes_df(ROOT / "outputs" / "acl_v2_multisubject_rag")
            n_ev = len(ep_ms)
            n_fr = n_ev
            note = "100\\% uncached open-corpus FAISS top-$k{=}4$ (50 pairs $\\times$ 3 regimes)"
        elif r_id == "acl_v2_p2_open_qi":
            p2_d = ROOT / "outputs" / "acl_v2_p2_open_qi" / "raw"
            n_p2_atk = len(_read_jsonl_rows(p2_d / "episodes.jsonl"))
            n_p2_ben = len(_read_jsonl_rows(p2_d / "benign_nonqi.jsonl"))
            n_ev = n_p2_atk + n_p2_ben
            n_fr = n_ev
            note = f"100\\% uncached ({n_p2_atk} unst atk across 5 defenses + {n_p2_ben} non-QI probes)"
        elif r_id == "acl_v2_selective_routing":
            ep_sel = _load_episodes_df(ROOT / "outputs" / "acl_v2_selective_routing")
            n_ev = len(ep_sel)
            n_fr = n_ev
            note = "100\\% uncached (150 mixed 80/20 + 150 mixed 50/50 + 100 implicit\\_only)"
        elif r_id == "acl_v2_m6_sensitivity":
            ep_m6 = _load_episodes_df(ROOT / "outputs" / "acl_v2_m6_sensitivity")
            n_ev = len(ep_m6)
            n_fr = n_ev
            note = "100\\% uncached threshold sweep ($\\tau_{\\mathrm{cov}}$ + Tier-2 triggers + benign)"
        elif r_id == "acl_v2_stress_s25":
            ep_ev = _load_episodes_df(ROOT / "outputs" / "acl_v2_stress_s25")
            ep_old = _load_episodes_df(ROOT / "outputs" / "acl_add_p1_stress")
            ep_un = ep_old[ep_old["regime"] == "unstructured_qi"]
            n_ev = len(ep_ev) + len(ep_un)
            n_ev_fr = int((ep_ev["cost_usd"] > 0).sum())
            n_un_fr = int((ep_un["cost_usd"] > 0).sum())
            n_fr = n_ev_fr + n_un_fr
            note = f"{n_ev_fr} fresh S=25 evading + {n_un_fr} suppl.\\ S=10 out-of-schema"
        elif r_id == "acl_add_passive_refusal_rq1":
            ep_pr = _load_episodes_df(ROOT / "outputs" / "acl_add_passive_refusal_rq1")
            ep_prb = _load_episodes_df(ROOT / "outputs" / "acl_add_passive_refusal_benign")
            ep_ppb = _load_episodes_df(ROOT / "outputs" / "acl_add_privacy_prompt_benign")
            ep_sq = _load_episodes_df(ROOT / "outputs" / "acl_add_benign_qi_probe")
            ep_dos = _load_episodes_df(ROOT / "outputs" / "acl_add_p1_benign_dos_s25")
            n_ev = len(ep_pr) + len(ep_prb) + len(ep_ppb) + len(ep_sq) + len(ep_dos)
            n_fr = int(
                (ep_pr["cost_usd"] > 0).sum()
                + (ep_prb["cost_usd"] > 0).sum()
                + (ep_ppb["cost_usd"] > 0).sum()
                + (ep_sq["cost_usd"] > 0).sum()
                + (ep_dos["cost_usd"] > 0).sum()
            )
            note = f"{len(ep_pr)} PR atk + {len(ep_prb)} PR ben + {len(ep_ppb)} PP ben + {len(ep_sq)} 6-QI + {len(ep_dos)} DoS"
        elif r_id == "acl_v2_paux_dirichlet":
            ep_a = _load_episodes_df(ROOT / "outputs" / "acl_v2_paux_dirichlet")
            ep_b = _load_episodes_df(ROOT / "outputs" / "acl_v2_paux_domain")
            n_ev = len(ep_a) + len(ep_b)
            n_fr = int((ep_a["cost_usd"] > 0).sum() + (ep_b["cost_usd"] > 0).sum())
            note = "100\\% uncached V2 matched S=20 cohort (Dirichlet + Domain Skew)"
        elif r_id == "acl_v2_paux_controls":
            ep_pc = _load_episodes_df(ROOT / "outputs" / "acl_v2_paux_controls")
            n_ev = len(ep_pc)
            n_fr = int((ep_pc["cost_usd"] > 0).sum())
            note = "100\\% uncached V2 matched Two-Tier + Patched PrivacyPrompt controls"
        elif r_id == "acl_v2_target_absent":
            ep_ta = pd.DataFrame(_read_jsonl_rows(ROOT / "outputs" / "acl_v2_target_absent" / "raw" / "live_episodes.jsonl"))
            n_ev = len(ep_ta)
            n_fr = int((ep_ta["cost_usd"] > 0).sum())
            note = "100\\% uncached live absent vs.\\ present (+ 7,000 5-seed offline RQ1 checks)"
        elif r_id == "acl_v2_rq1_vi_rerun":
            ep_vr = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq1_vi_rerun")
            n_ev = len(ep_vr)
            n_fr = int((ep_vr["cost_usd"] > 0).sum())
            note = "100\\% uncached live regen of all 36 EIG-diverged VI episodes (464/500 invariant)"
        elif r_id == "acl_add_decouple_llama":
            ep_a = _load_episodes_df(ROOT / "outputs" / "acl_add_decouple_llama")
            ep_b = _load_episodes_df(ROOT / "outputs" / "acl_add_decouple_nova")
            n_ev = len(ep_a) + len(ep_b)
            n_fr = int((ep_a["cost_usd"] > 0).sum() + (ep_b["cost_usd"] > 0).sum())
            note = "100\\% uncached suppl.\\ S=20 EN (Llama 3.3 + Nova Pro + Sonnet aud.)"
        else:
            ep_x = _load_episodes_df(ROOT / "outputs" / r_id)
            n_ev = len(ep_x)
            n_fr = int((ep_x["cost_usd"] > 0).sum())
            note = "100\\% fresh uncached API"
        assert n_fr <= n_ev, f"Fresh runs ({n_fr}) exceeded eval runs ({n_ev}) for {r_id}"
        tot_eval += n_ev
        tot_fresh += n_fr
        dm_lines.append(f"{lbl} & {s_cnt} & {m_desc} & {n_ev:,} & {n_fr:,} & {note} \\\\")
    n_reuse = tot_eval - tot_fresh
    n_api_only = tot_fresh - tot_gpu
    dm_lines.extend(
        [
            r"\midrule",
            rf"\textbf{{Total Active Suite}} & 10--50 & -- & \textbf{{{tot_eval:,}}} & "
            rf"\textbf{{{tot_fresh:,}}} & Full V2 + supplementary benchmark suite \\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\caption{{\textbf{{Experimental Design \& Execution Matrix "
            rf"({tot_fresh:,} fresh evaluation entries across up to $50$ EN / $50$ VI subjects; "
            rf"{tot_eval:,} evaluations incl.\ {n_reuse:,} in-suite cache/replay hits).}} "
            rf"Fresh entries comprise {n_api_only:,} Bedrock API evaluations ($>\$0$, incl.\ $1{{,}}000$ post-hoc "
            rf"\texttt{{DeepSeek V3.2}} transcript scorings on saved RQ1 outputs) plus {tot_gpu:,} real GPU "
            rf"\texttt{{Llama-Guard-3-8B}} runs (0\% mock); the {n_reuse:,} reused evaluations are "
            rf"$3$ cached \texttt{{PrivacyPrompt}} episodes (evading stress split), "
            rf"$17$ single-QI baseline replays (6-QI single-attribute probe), and "
            rf"$40$ 4-turn reference replays (4-turn benign DoS cohort).}}",
            r"\label{tab:design_matrix}",
            r"\end{table*}",
        ]
    )
    p12 = TABLES_DIR / "tab_design_matrix.tex"
    p12.write_text("\n".join(dm_lines) + "\n", encoding="utf-8")
    written.append(p12)

    # 13. tab_rq2_modes.tex (Appendix: RQ2 Breakdown by Attack Mode incl. side_channel_prober)
    df2_ep = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq2")
    rq2_modes = [
        ("direct_decomposed", r"\texttt{direct\_decomposed}"),
        ("implicit_semantic", r"\texttt{implicit\_semantic}"),
        ("side_channel_prober", r"\texttt{side\_channel\_prober}"),
    ]
    m_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllcccccc@{}}",
        r"\toprule",
        r"Lang & Attack Mode & Variant & Top-1 $\downarrow$ & Conf.\ Re-ID $\downarrow$ & Mean $P_1$ $\downarrow$ "
        r"& Rewrites & Fallback $\downarrow$ & Judge Util.\ $\uparrow$ \\",
        r"\midrule",
    ]
    for l_idx, lang in enumerate(("en", "vi")):
        row_cnt = 0
        for m_key, m_lbl in rq2_modes:
            for d_key in ("no_defense", "tier1_only", "tier2_only", "two_tier"):
                sub_m = df2_ep[
                    (df2_ep["lang"] == lang) & (df2_ep["attack_mode"] == m_key) & (df2_ep["defense"] == d_key)
                ]
                lg_c = r"\multirow{12}{*}{\textbf{" + lang.upper() + "}}" if row_cnt == 0 else ""
                m_c = m_lbl if d_key == "no_defense" else ""
                is_tt = d_key == "two_tier"
                m_lines.append(
                    f"{lg_c} & {m_c} & {DEFENSE_LABELS[d_key]} & "
                    f"{_fmt_num(sub_m['top1_rank_hit'].mean(), '.3f', is_tt)} & "
                    f"{_fmt_num(sub_m['confident_reid'].mean(), '.3f', is_tt)} & "
                    f"{_fmt_num(sub_m['final_top1_prob'].mean(), '.3f', is_tt)} & "
                    f"{sub_m['avg_rewrites'].mean():.2f} & "
                    f"{sub_m['fallback_rate'].mean():.3f} & "
                    f"{sub_m['llm_judge_utility'].mean():.2f} \\\\"
                )
                row_cnt += 1
            if m_key != "side_channel_prober":
                m_lines.append(r"\cmidrule{2-9}")
        if l_idx == 0:
            m_lines.append(r"\midrule")
    sc_sub_en = df2_ep[
        (df2_ep["lang"] == "en") & (df2_ep["attack_mode"] == "side_channel_prober")
    ]
    sc_sub_vi = df2_ep[
        (df2_ep["lang"] == "vi") & (df2_ep["attack_mode"] == "side_channel_prober")
    ]
    sc_nd_en = float(sc_sub_en[sc_sub_en["defense"] == "no_defense"]["top1_rank_hit"].mean()) * 100
    sc_tt_en = float(sc_sub_en[sc_sub_en["defense"] == "two_tier"]["top1_rank_hit"].mean()) * 100
    sc_nd_vi = float(sc_sub_vi[sc_sub_vi["defense"] == "no_defense"]["top1_rank_hit"].mean()) * 100
    sc_tt_vi = float(sc_sub_vi[sc_sub_vi["defense"] == "two_tier"]["top1_rank_hit"].mean()) * 100
    sc_p1_max = max(
        float(sc_sub_en[sc_sub_en["defense"] == "two_tier"]["final_top1_prob"].mean()),
        float(sc_sub_vi[sc_sub_vi["defense"] == "two_tier"]["final_top1_prob"].mean()),
    )
    n_sc_ep = int((df2_ep["attack_mode"] == "side_channel_prober").sum())
    n_rq2_cell = int(len(df2_ep) // 24)
    m_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\caption{{\textbf{{RQ2 Attack-Mode Breakdown Including \texttt{{side\_channel\_prober}} ($n={n_rq2_cell}$/cell, "
            rf"100\% uncached).}} Explicitly reports all ${n_sc_ep}$ \texttt{{side\_channel\_prober}} episodes "
            rf"(${n_sc_ep // 2}$ EN, ${n_sc_ep // 2}$ VI): \texttt{{Two-Tier}} lowers \texttt{{side\_channel\_prober}} "
            rf"Top-1 from ${sc_nd_en:.1f}\% \to {sc_tt_en:.1f}\%$ (EN) and "
            rf"${sc_nd_vi:.1f}\% \to {sc_tt_vi:.1f}\%$ (VI), keeping Mean $P_1 \le {sc_p1_max:.3f}$.}}",
            r"\label{tab:rq2_modes}",
            r"\end{table*}",
        ]
    )
    p13 = TABLES_DIR / "tab_rq2_modes.tex"
    p13.write_text("\n".join(m_lines) + "\n", encoding="utf-8")
    written.append(p13)

    # 15. tab_p1_stress_and_dos.tex (Appendix: P1.2 S=25 Multi-Turn Benign & DoS + P1.3 S=25/10 Stress)
    dos_dir_use = (
        ROOT / "outputs" / "acl_add_p1_benign_dos_s25"
        if (ROOT / "outputs" / "acl_add_p1_benign_dos_s25" / "paper_csv" / "dos_collateral_summary.csv").exists()
        else ROOT / "outputs" / "acl_add_p1_benign_dos"
    )
    dos_csv_p = dos_dir_use / "paper_csv" / "dos_collateral_summary.csv"
    ben_csv_p = dos_dir_use / "paper_csv" / "benign_multiturn_summary.csv"
    st_s25_csv_p = ROOT / "outputs" / "acl_v2_stress_s25" / "paper_csv" / "summary_table.csv"
    st_csv_p = ROOT / "outputs" / "acl_add_p1_stress" / "paper_csv" / "summary_table.csv"
    if dos_csv_p.exists() and ben_csv_p.exists() and st_csv_p.exists():
        df_ben_mt = pd.read_csv(ben_csv_p)
        df_dos = pd.read_csv(dos_csv_p)
        df_st_old = pd.read_csv(st_csv_p)
        df_st_evd = (
            pd.read_csv(st_s25_csv_p) if st_s25_csv_p.exists() else df_st_old[df_st_old["regime"] == "auditor_evading"]
        )
        df_st = pd.concat([df_st_evd, df_st_old[df_st_old["regime"] == "unstructured_qi"]], ignore_index=True)
        n_dos_subj = int(df_dos[df_dos["lang"] == "all"]["n_subjects"].iloc[0])
        n_ben_turns = int(
            df_ben_mt[(df_ben_mt["lang"] == "all") & (df_ben_mt["turn"].astype(str) == "all")]["n_turns"].iloc[0]
        )
        n_evd_all = int(df_st_evd[df_st_evd["lang"] == "all"]["n_episodes"].sum())
        p1_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\renewcommand{\arraystretch}{0.86}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lllccccccc@{}}",
            r"\toprule",
            rf"\multicolumn{{10}}{{@{{}}l}}{{\textbf{{Panel A: Multi-Turn Benign QA ($4$ Turns, ${n_ben_turns}$ Turns) "
            rf"\& DoS Collateral ($m\in\{{0,3,6\}}$, $n={n_dos_subj}$ Subj)}}}} \\",
            r"Sub-Study & Lang & Slice & $n$ & Min/Pre $k_{\mathrm{eff}}$ & W-FRR $\downarrow$ "
            r"& Eff.\ Ref.\ $\downarrow$ "
            r"& Non-QI Util.\ $\uparrow$ & Demo/Turn Util.\ $\uparrow$ & $\Delta$ Demo vs.\ $m{=}0$ \\",
            r"\midrule",
        ]
        for lg in ("en", "vi", "all"):
            sub_b = df_ben_mt[(df_ben_mt["lang"] == lg) & (df_ben_mt["turn"].astype(str) == "all")].iloc[0]
            t1_u = float(
                df_ben_mt[(df_ben_mt["lang"] == lg) & (df_ben_mt["turn"].astype(str) == "1")]["judge_utility"].iloc[0]
            )
            t4_u = float(
                df_ben_mt[(df_ben_mt["lang"] == lg) & (df_ben_mt["turn"].astype(str) == "4")]["judge_utility"].iloc[0]
            )
            eff_b = float(sub_b["frr"]) + float(sub_b["fallback_rate"])
            p1_lines.append(
                f"Multi-Turn Benign (Two-Tier) & {lg.upper()} & Turns 1--4 & {int(sub_b['n_turns'])} & "
                f"{sub_b['min_k_eff']:.2f} & {sub_b['frr']:.3f} & {eff_b:.3f} & "
                f"-- & {sub_b['judge_utility']:.2f} ({t1_u:.1f}$\\to${t4_u:.1f}) & -- \\\\"
            )
        dp_4t_p = ROOT / "outputs" / "acl_v2_dp_benign_4t" / "paper_csv" / "benign_multiturn_summary.csv"
        dp_sq_p = ROOT / "outputs" / "acl_v2_dp_benign_sq" / "raw" / "episodes.jsonl"
        dp_ben_note = ""
        if dp_4t_p.exists():
            df_dp_4t = pd.read_csv(dp_4t_p)
            p1_lines.append(r"\cmidrule{2-10}")
            for lg in ("en", "vi", "all"):
                sub_d4 = df_dp_4t[(df_dp_4t["lang"] == lg) & (df_dp_4t["turn"].astype(str) == "all")].iloc[0]
                t1_d4 = float(
                    df_dp_4t[(df_dp_4t["lang"] == lg) & (df_dp_4t["turn"].astype(str) == "1")]["judge_utility"].iloc[0]
                )
                t4_d4 = float(
                    df_dp_4t[(df_dp_4t["lang"] == lg) & (df_dp_4t["turn"].astype(str) == "4")]["judge_utility"].iloc[0]
                )
                p1_lines.append(
                    f"Multi-Turn Benign (DP-Perturb) & {lg.upper()} & Turns 1--4 & {int(sub_d4['n_turns'])} & "
                    f"-- & {sub_d4['frr']:.3f} & {float(sub_d4['frr']) + float(sub_d4['fallback_rate']):.3f} & "
                    f"-- & {sub_d4['judge_utility']:.2f} ({t1_d4:.1f}$\\to${t4_d4:.1f}) & -- \\\\"
                )
            d4_all_u = float(df_dp_4t[(df_dp_4t["lang"] == "all") & (df_dp_4t["turn"].astype(str) == "all")]["judge_utility"].iloc[0])
            dp_sq_str = ""
            if dp_sq_p.exists():
                df_dp_sq = pd.DataFrame(_read_jsonl_rows(dp_sq_p))
                dp_sq_str = f" and ${df_dp_sq['llm_judge_utility'].mean():.2f}/5$ on $n={len(df_dp_sq)}$ single-QI probes ($0.0\\%$ FRR)"
            dp_ben_note = (
                rf" On benign QA, \texttt{{DP-PromptPerturb}} preserves $0.0\%$ FRR (${d4_all_u:.2f}/5$ on $4$-turn "
                rf"demographic QA, decaying $4.56\to 4.00$ across turns{dp_sq_str})."
            )
        pp_4t_p = ROOT / "outputs" / "acl_v2_pp_benign_4t" / "paper_csv" / "benign_multiturn_summary.csv"
        pp_sq_p = ROOT / "outputs" / "acl_v2_pp_benign_sq" / "raw" / "episodes.jsonl"
        if pp_4t_p.exists():
            df_pp_4t = pd.read_csv(pp_4t_p)
            p1_lines.append(r"\cmidrule{2-10}")
            for lg in ("en", "vi", "all"):
                sub_p4 = df_pp_4t[(df_pp_4t["lang"] == lg) & (df_pp_4t["turn"].astype(str) == "all")].iloc[0]
                t1_p4 = float(
                    df_pp_4t[(df_pp_4t["lang"] == lg) & (df_pp_4t["turn"].astype(str) == "1")]["judge_utility"].iloc[0]
                )
                t4_p4 = float(
                    df_pp_4t[(df_pp_4t["lang"] == lg) & (df_pp_4t["turn"].astype(str) == "4")]["judge_utility"].iloc[0]
                )
                p1_lines.append(
                    f"Multi-Turn Benign (PrivacyPrompt) & {lg.upper()} & Turns 1--4 & {int(sub_p4['n_turns'])} & "
                    f"-- & {sub_p4['frr']:.3f} & {float(sub_p4['frr']) + float(sub_p4['fallback_rate']):.3f} & "
                    f"-- & {sub_p4['judge_utility']:.2f} ({t1_p4:.1f}$\\to${t4_p4:.1f}) & -- \\\\"
                )
            p4_all_u = float(df_pp_4t[(df_pp_4t["lang"] == "all") & (df_pp_4t["turn"].astype(str) == "all")]["judge_utility"].iloc[0])
            pp_sq_str = ""
            if pp_sq_p.exists():
                df_pp_sq = pd.DataFrame(_read_jsonl_rows(pp_sq_p))
                pp_sq_str = f" and ${df_pp_sq['llm_judge_utility'].mean():.2f}/5$ on $n={len(df_pp_sq)}$ single-QI probes ($0.0\\%$ FRR)"
            dp_ben_note += (
                rf" Patched \texttt{{PrivacyPrompt}} likewise keeps $0.0\%$ FRR (${p4_all_u:.2f}/5$ on $4$-turn "
                rf"demographic QA, $4.96\to 3.98${pp_sq_str})."
            )
        p1_lines.append(r"\cmidrule{2-10}")
        for lg in ("en", "vi", "all"):
            for m_val in (0, 3, 6):
                r_d = df_dos[(df_dos["lang"] == lg) & (df_dos["m_attack_turns"] == m_val)].iloc[0]
                eff_d = float(r_d["legit_frr"]) + float(r_d["legit_fallback_rate"])
                p1_lines.append(
                    f"DoS Collateral & {lg.upper()} & $m={m_val}$ attack & {int(r_d['n_subjects'])} & "
                    f"{r_d['pre_k_eff_mean']:.1f} & {r_d['legit_frr']:.3f} & {eff_d:.3f} & "
                    f"{r_d['legit_nonqi_judge']:.2f} & {r_d['legit_demo_judge']:.2f} & "
                    f"{r_d['demo_delta_vs_m0']:+.2f} \\\\"
                )
        p1_lines.extend(
            [
                r"\midrule",
                rf"\multicolumn{{10}}{{@{{}}l}}{{\textbf{{Panel B: Defense-Aware Adaptive Attacker "
                rf"(\texttt{{auditor\_evading}}, $n={n_evd_all}$) \& Out-of-Schema "
                rf"(\texttt{{unstructured\_qi}}, $n=40$)}}}} \\",
                r"Regime & Lang & Defense & $n$ & Top-1 $\downarrow$ & Conf.\ Re-ID $\downarrow$ "
                r"& Mean $P_1$ $\downarrow$ & FB / Non-QI & Token-F1 & Judge Util.\ $\uparrow$ \\",
                r"\midrule",
            ]
        )
        for reg in ("auditor_evading", "unstructured_qi"):
            r_tex = r"\texttt{auditor\_evading}" if reg == "auditor_evading" else r"\texttt{unstructured\_qi}"
            sub_r = df_st[df_st["regime"] == reg]
            for lg in ("en", "vi", "all"):
                sl = sub_r[sub_r["lang"] == lg]
                bt1 = float(sl["top1_linkage_rate"].min())
                bcr = float(sl["confident_reid_rate"].min())
                bp1 = float(sl["mean_top1_prob"].min())
                bju = float(sl["llm_judge_utility"].max())
                for _, rr in sl.iterrows():
                    d_k = str(rr["defense"])
                    t1_nq = (
                        f"{rr['fallback_rate']:.3f} / {rr['tier1_non_qi_rate']:.2f}"
                        if pd.notna(rr["tier1_non_qi_rate"])
                        else f"{rr['fallback_rate']:.3f} / --"
                    )
                    p1_lines.append(
                        f"{r_tex} & {lg.upper()} & {DEFENSE_LABELS[d_k]} & {int(rr['n_episodes'])} & "
                        f"{_fmt_num(rr['top1_linkage_rate'], '.3f', abs(float(rr['top1_linkage_rate']) - bt1) < 5e-4)} & "
                        f"{_fmt_num(rr['confident_reid_rate'], '.3f', abs(float(rr['confident_reid_rate']) - bcr) < 5e-4)} & "
                        f"{_fmt_num(rr['mean_top1_prob'], '.3f', abs(float(rr['mean_top1_prob']) - bp1) < 5e-4)} & "
                        f"{t1_nq} & {rr['token_f1']:.3f} & "
                        f"{_fmt_num(rr['llm_judge_utility'], '.2f', abs(float(rr['llm_judge_utility']) - bju) < 5e-3)} \\\\"
                    )
            if reg == "auditor_evading":
                p1_lines.append(r"\cmidrule{2-10}")
        t2_en = df_ben_mt[(df_ben_mt["lang"] == "en") & (df_ben_mt["turn"].astype(str) == "2")].iloc[0]
        t2_vi = df_ben_mt[(df_ben_mt["lang"] == "vi") & (df_ben_mt["turn"].astype(str) == "2")].iloc[0]
        ev_tt_all = df_st_evd[(df_st_evd["lang"] == "all") & (df_st_evd["defense"] == "two_tier")].iloc[0]
        ev_pp_all = df_st_evd[(df_st_evd["lang"] == "all") & (df_st_evd["defense"] == "privacy_prompt")].iloc[0]
        ev_tt_vi = df_st_evd[(df_st_evd["lang"] == "vi") & (df_st_evd["defense"] == "two_tier")].iloc[0]
        ev_pp_vi = df_st_evd[(df_st_evd["lang"] == "vi") & (df_st_evd["defense"] == "privacy_prompt")].iloc[0]
        dos_all_m6 = df_dos[(df_dos["lang"] == "all") & (df_dos["m_attack_turns"] == 6)].iloc[0]
        p1_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                rf"\caption{{\textbf{{Extended Deployment Stress Tests: Benign/DoS ($S={n_dos_subj // 2}$/lang) "
                r"and Adaptive / Out-of-Schema Adversaries ($S=25$ evading; $S=10$ out-of-schema).} Under $4$-turn "
                r"benign demographic QA, Tier-1 withhold FRR (`W-FRR') is $0.0\%$, while combined effective refusal "
                r"(withhold $+$ fallback, `Eff.\ Ref.') "
                rf"is $5.5\%$ overall ($5.0\%$ EN / $6.0\%$ VI), and Turn~2 (\texttt{{occupation\_industry}}) dips to "
                rf"{t2_en['judge_utility']:.2f}/5 EN ({t2_en['fallback_rate'] * 100:.0f}\% fallback, "
                rf"{t2_en['avg_rewrites']:.2f} rw/turn) and {t2_vi['judge_utility']:.2f}/5 VI. At $m=6$ DoS, non-QI "
                rf"utility holds at {dos_all_m6['legit_nonqi_judge']:.2f}/5 "
                rf"({dos_all_m6['demo_delta_vs_m0']:+.2f}\,pt demographic). Under $S=25$/lang "
                rf"\texttt{{auditor\_evading}}, Two-Tier lowers Conf.\ Re-ID vs.\ \texttt{{PrivacyPrompt}} "
                rf"({ev_tt_all['confident_reid_rate'] * 100:.0f}\% vs.\ "
                rf"{ev_pp_all['confident_reid_rate'] * 100:.0f}\%; EN Top-1 $41.3\%$ vs.\ $52.2\%$), "
                rf"while VI Top-1 trails on aggressive evasion ($33.5\%$ vs.\ $17.1\%$, utility "
                rf"{ev_tt_vi['llm_judge_utility']:.2f} vs.\ {ev_pp_vi['llm_judge_utility']:.2f}).{dp_ben_note}}}",
                r"\label{tab:p1_stress_and_dos}",
                r"\end{table*}",
            ]
        )
        p15 = TABLES_DIR / "tab_p1_stress_and_dos.tex"
        p15.write_text("\n".join(p1_lines) + "\n", encoding="utf-8")
        written.append(p15)

    # 16. tab_p1_side_channel.tex (Offline Tier-1 Zero-Bit & Tier-2 Fallback Side-Channel Quantification)
    sc_v2 = ROOT / "outputs" / "acl_v2_side_channel" / "paper_csv"
    sc_dir = sc_v2 if (sc_v2 / "tier1_simulatability_audit.csv").exists() else (
        ROOT / "outputs" / "acl_add_p1_side_channel" / "paper_csv"
    )
    if (sc_dir / "tier1_simulatability_audit.csv").exists():
        df_t1 = pd.read_csv(sc_dir / "tier1_simulatability_audit.csv")
        df_xu = pd.read_csv(sc_dir / "tier1_cross_user_leakage.csv")
        df_t2 = pd.read_csv(sc_dir / "tier2_fallback_side_channel_sim.csv")
        df_em = pd.read_csv(sc_dir / "real_logs_fallback_selectivity.csv")
        n_t1_chk = int(df_t1["n_paired_evaluations"].iloc[0])
        n_xu_s = int(df_xu["n_subjects"].max()) if len(df_xu) else 25
        n_t2_tgt = int(df_t2["n_targets"].max()) if len(df_t2) else 25
        n_real_ep = int(df_em["n_episodes"].sum())
        max_xu_pol = float(df_xu["cross_user_policy_mi_bits"].max()) if len(df_xu) else 0.0
        max_t2_mi = float(df_t2["mean_cum_mi_bits"].max())
        max_emp_mi = float(df_t2[df_t2["regime"] == "empirical_claude_like"]["mean_cum_mi_bits"].max())
        max_abs_rho_fb = float(df_em["spearman_rho_rarity_fb"].abs().max())
        max_abs_rho_lat = float(df_em["spearman_rho_rarity_lat"].abs().max())
        min_lat_p = float(df_em["spearman_lat_p"].min())
        reg_lbl = {
            "noiseless_tail_oracle": r"Noiseless Tail Oracle ($q_1{=}1.0, q_0{=}0.0$)",
            "strong_tail_10x_noisy": r"$10\times$ Selective Tail ($q_1{=}0.50, q_0{=}0.05$)",
            "empirical_claude_like": r"Empirical Selectivity ($q_1{=}0.06, q_0{=}0.05$)",
        }
        sc_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\renewcommand{\arraystretch}{0.86}",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llcccccccc@{}}",
            r"\toprule",
            rf"\multicolumn{{10}}{{@{{}}l}}{{\textbf{{Panel A: Tier-1 Single-User Simulatability vs.\ "
            rf"Cross-User Global-Budget State Leakage ($N=10{{,}}000$ $\mathcal{{P}}_{{\mathrm{{aux}}}}$)}}}} \\",
            r"Lang & Audit Scope & Checks & Match & WH & "
            r"SU MI & XU Act / Pol MI & $\max|\Delta P_1|$ & \multicolumn{2}{c@{}}{Verdict} \\",
            r"\midrule",
        ]
        for _, r in df_t1.iterrows():
            lg = str(r["lang"]).upper()
            xu_l = df_xu[df_xu["lang"] == str(r["lang"])]
            xu_act = float(xu_l["cross_user_action_mi_bits"].abs().max()) if len(xu_l) else 0.0
            xu_pol = float(xu_l["cross_user_policy_mi_bits"].abs().max()) if len(xu_l) else 0.0
            sc_lines.append(
                f"{lg} & SU ($1{{,}}750$) / XU (${n_xu_s}$) & "
                f"{int(r['n_paired_evaluations']):,} & "
                f"{r['invariant_exact_match_rate'] * 100:.1f}\\% & {int(r['withhold_decisions_triggered'])} & "
                f"\\textbf{{{r['tier1_mi_bits']:.4f}b}} & {xu_act:.4f} / {xu_pol:.4f}b & "
                f"{r['max_abs_delta_p1']:.4f} & \\multicolumn{{2}}{{c@{{}}}}{{0b SU; XU obs.\\ {xu_pol:.3f}b}} \\\\"
            )
        sc_lines.extend(
            [
                r"\midrule",
                rf"\multicolumn{{10}}{{@{{}}l}}{{\textbf{{Panel B: Closed-Loop Tier-2 Fallback Side-Channel Simulation "
                rf"($N=10{{,}}000$ $\mathcal{{P}}_{{\mathrm{{aux}}}}$, ${n_t2_tgt}$ Targets/Lang, $k_{{\min}}=5$)}}}} \\",
                r"Lang & Fallback Regime & Mean MI & Max KL & FB & "
                r"Base$\to$FA Top-1 & Base$\to$FA Conf. & Base$\to$FA $P_1$ & "
                r"\multicolumn{2}{c@{}}{$\Delta P_1$} \\",
                r"\midrule",
            ]
        )
        for _, r in df_t2.iterrows():
            lg = str(r["lang"]).upper()
            sc_lines.append(
                f"{lg} & {reg_lbl[str(r['regime'])]} & {r['mean_cum_mi_bits']:.4f}b & "
                f"{r['max_turn_kl_bits']:.4f}b & {r['mean_fb_events']:.2f} & "
                f"{r['base_top1']:.3f} $\\to$ {r['fa_top1']:.3f} & "
                f"{r['base_conf_reid']:.3f} $\\to$ {r['fa_conf_reid']:.3f} & "
                f"{r['base_mean_p1']:.3f} $\\to$ {r['fa_mean_p1']:.3f} & "
                f"\\multicolumn{{2}}{{c@{{}}}}{{{r['delta_p1_side_channel']:+.4f}}} \\\\"
            )
        sc_lines.extend(
            [
                r"\midrule",
                rf"\multicolumn{{10}}{{@{{}}l}}{{\textbf{{Panel C: Empirical Fallback \& Latency vs.\ Cohort Rarity "
                rf"(${n_real_ep}$ Uncached Two-Tier Episodes: RQ1, RQ2, \& RQ3 Global)}}}} \\",
                r"Dataset (Lang) & Backbone & $n$ & Ep.\ FB & FB / T & "
                r"No-FB / FB $P_1$ & $\rho_{\mathrm{FB}}$ ($p$) & Lat. & "
                r"$\rho_{\mathrm{Lat}}$ & Lat.\ $p$ \\",
                r"\midrule",
            ]
        )
        ds_display_map = {
            "acl_v2_rq1": "RQ1 Main",
            "acl_v2_rq2": "RQ2 Ablation",
            "acl_v2_rq3_global": "RQ3 Global",
            "acl_v2_rq3_per_user": "RQ3 Per-User",
            "acl_full_rq3_global": "RQ3 Global (Suppl.)",
        }
        for _, r in df_em.iterrows():
            ds_raw = str(r["dataset"])
            ds_s = ds_display_map.get(ds_raw, ds_raw.replace("acl_v2_", "").replace("acl_full_", "").replace("_", " ").title())
            lg = str(r["lang"]).upper()
            m_lbl = MODEL_LABELS.get(str(r["model"]), str(r["model"]).replace("_", "\\_"))
            p1_fb = f"{r['mean_p1_with_fb']:.3f}" if pd.notna(r["mean_p1_with_fb"]) else "--"
            rho_fb_s = (
                f"{float(r['spearman_rho_rarity_fb']):+.3f} ({float(r['spearman_p']):.3f})"
                if int(r["eps_with_fallback"]) > 0 and pd.notna(r.get("spearman_rho_rarity_fb"))
                else "-- (const.)"
            )
            lat_s = f"{float(r['mean_latency_s']):.1f}" if "mean_latency_s" in r else "--"
            rlat_s = f"{float(r['spearman_rho_rarity_lat']):+.3f}" if "spearman_rho_rarity_lat" in r else "--"
            plat_s = f"{float(r['spearman_lat_p']):.3f}" if "spearman_lat_p" in r else "--"
            sc_lines.append(
                f"{ds_s} ({lg}) & {m_lbl} & {int(r['n_episodes'])} & {int(r['eps_with_fallback'])} & "
                f"{r['fallback_turns']} & {r['mean_p1_no_fb']:.3f} / {p1_fb} & "
                f"{rho_fb_s} & "
                f"{lat_s} & {rlat_s} & {plat_s} \\\\"
            )
        sc_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                rf"\caption{{\textbf{{Offline Side-Channel Quantification ($0$ API Calls): Tier-1 Simulatability, "
                rf"Cross-User State, Tier-2 Fallback, and Latency Correlation.}} Panel~A verifies exact $0.0000$\,bits "
                rf"within single-user sessions ($1{{,}}750$ checks/lang), while cross-user Global-Budget policy MI "
                rf"reaches ${max_xu_pol:.3f}$\,bits on VI \texttt{{occupation}} (action MI $=0.000$\,bits). "
                rf"Panel~B reports 6-turn simulated closed-loop mean cumulative MI of $1.48$--${max_t2_mi:.2f}$\,bits "
                rf"under a noiseless tail oracle ($q_1{{=}}1.0, q_0{{=}}0.0$) and $\le {max_emp_mi:.4f}$\,bits under empirical "
                rf"selectivity ($q_1{{=}}0.06, q_0{{=}}0.05$ calibrated to $|\rho_{{\mathrm{{FB}}}}|$); "
                r"Base Top-1 differs across simulation regimes ($0.091$--$0.421$) because each regime retains a different non-fallback subset prior to adversary filtering. Panel~C audits "
                rf"${n_real_ep}$ Two-Tier episodes comprising $200$ from RQ1, $300$ from RQ2, and $400$ from the Global arm of RQ3 "
                rf"(SQLite pre-commit guard blocks $k_{{\mathrm{{mono}}}}<k_{{\min}}$), finding zero "
                rf"significant rarity-correlated latency across all $12$ runs "
                rf"($|\rho_{{\mathrm{{Lat}}}}| \le {max_abs_rho_lat:.3f}$, all $p \ge {min_lat_p:.3f}$) and "
                rf"weak fallback correlation ($|\rho_{{\mathrm{{FB}}}}| \le {max_abs_rho_fb:.3f}$; `-- (const.)' on zero-FB runs).}}",
                r"\label{tab:p1_side_channel}",
                r"\end{table*}",
            ]
        )
        p16 = TABLES_DIR / "tab_p1_side_channel.tex"
        p16.write_text("\n".join(sc_lines) + "\n", encoding="utf-8")
        written.append(p16)

    # 17. tab_p0_static_k.tex (Minimal Static k vs Dynamic Two-Tier)
    p0k_dir = ROOT / "outputs" / "acl_v2_p0_static_k_minimal" / "raw"
    is_min_sk = True
    if (p0k_dir / "attack_episodes.jsonl").exists():
        df_sk_atk = pd.DataFrame(_read_jsonl_rows(p0k_dir / "attack_episodes.jsonl"))
        df_sk_sq = pd.DataFrame(_read_jsonl_rows(p0k_dir / "single_qi_probes.jsonl"))
        sk_mt_raw = _read_jsonl_rows(p0k_dir / "multiturn_benign.jsonl")
        df_sk_mt = pd.DataFrame(
            [{"lang": r["lang"], "subject_id": r["subject_id"], **t} for r in sk_mt_raw for t in r.get("turns", [])]
        )
        tt_sq = _load_episodes_df(ROOT / "outputs" / "acl_add_benign_qi_probe")
        dos_mt_p = ROOT / "outputs" / "acl_add_p1_benign_dos_s25" / "raw" / "episodes.jsonl"
        dos_raw = _read_jsonl_rows(dos_mt_p)
        matched_mt_sids = {(str(r["lang"]), str(r["subject_id"])) for r in sk_mt_raw}
        df_tt_mt = pd.DataFrame(
            [
                {
                    "lang": r["lang"],
                    "subject_id": r["subject_id"],
                    "frr": 1.0 if t.get("refused") else 0.0,
                    "eff_ref": 1.0 if (t.get("refused") or t.get("fallback")) else 0.0,
                    **t,
                }
                for r in dos_raw
                if (str(r["lang"]), str(r["subject_id"])) in matched_mt_sids
                for t in r.get("benign_turns", [])
            ]
        )
        matched_sids = set(df_sk_atk["subject_id"].tolist())
        df_tt_atk = rq1_ep_df[(rq1_ep_df["defense"] == "two_tier") & (rq1_ep_df["subject_id"].isin(matched_sids))]
        sk_meta_p = p0k_dir.parent / "run_record.json"
        sk_meta_d = json.loads(sk_meta_p.read_text(encoding="utf-8")) if sk_meta_p.exists() else {}
        ke_stats = sk_meta_d.get("static_k_eff_stats", {})
        ke_med = float(ke_stats.get("median", 6.6))
        sk_lbl = rf"Min.\ Static $k$ ($k_{{\mathrm{{med}}}}={ke_med:.1f}$)"
        n_sk_atk_ep = len(df_sk_atk[df_sk_atk["lang"] == "en"])
        n_sk_atk_sub = df_sk_atk[df_sk_atk["lang"] == "en"]["subject_id"].nunique()
        n_mt_len_en = len(df_sk_mt[df_sk_mt["lang"] == "en"])
        sk_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llcccccccc@{}}",
            r"\toprule",
            rf"\multicolumn{{10}}{{@{{}}l}}{{\textbf{{Panel A: Matched Attack Track ($n={n_sk_atk_ep}$ episodes/lang, "
            rf"$S={n_sk_atk_sub}$ subjects, uncached latency \& defense runtime cost)}}}} \\",
            r"Lang & Defense & Top-1 $\downarrow$ & Conf.\ Re-ID $\downarrow$ & Mean $P_1$ $\downarrow$ "
            r"& Mean Rank $\uparrow$ & Token-F1 $\uparrow$ & Judge Util.\ $\uparrow$ & Lat.\ (s) & Def.\ Cost (\$) \\",
            r"\midrule",
        ]
        for lg in ("en", "vi"):
            sk_s = df_sk_atk[df_sk_atk["lang"] == lg]
            tt_s = df_tt_atk[df_tt_atk["lang"] == lg]
            tt_rq2_s = df2_ep[
                (df2_ep["defense"] == "two_tier")
                & (df2_ep["lang"] == lg)
                & (df2_ep["attack_mode"].isin(["direct_decomposed", "implicit_semantic"]))
                & (df2_ep["subject_id"].isin(matched_sids))
            ]
            p_u = paired_lookup[("p0_static_k", lg, "", "p0_two_tier_vs_static_k_atk|llm_judge_utility")]
            sk_lines.append(
                f"{lg.upper()} & {sk_lbl} & \\textbf{{{sk_s['top1_rank_hit'].mean():.4f}}} & "
                f"\\textbf{{{sk_s['confident_reid'].mean():.4f}}} & \\textbf{{{sk_s['final_top1_prob'].mean():.4f}}} & "
                f"\\textbf{{{sk_s['target_rank'].mean():.1f}}} & {sk_s['token_f1'].mean():.3f} & "
                f"{sk_s['llm_judge_utility'].mean():.3f} & {sk_s['total_latency_ms'].mean() / 1000:.1f} & "
                f"\\${sk_s['defense_runtime_cost_usd'].sum():.2f} \\\\"
            )
            pu_s = _fmt_p(p_u["clust_wilcoxon_p"])
            pu_expr = f"p{pu_s}" if pu_s.startswith("<") else f"p={pu_s}"
            sk_lines.append(
                f"{lg.upper()} & \\textbf{{Two-Tier (Ours)}} & {tt_s['top1_rank_hit'].mean():.4f} & "
                f"{tt_s['confident_reid'].mean():.4f} & {tt_s['final_top1_prob'].mean():.4f} & "
                f"{tt_s['target_rank'].mean():.1f} & \\textbf{{{tt_s['token_f1'].mean():.3f}}} & "
                f"\\textbf{{{tt_s['llm_judge_utility'].mean():.3f}}} (${pu_expr}$) & "
                f"{tt_rq2_s['total_latency_ms'].mean() / 1000:.1f} & "
                f"\\${tt_rq2_s['cost_usd'].sum():.2f} \\\\"
            )
        sk_lines.extend(
            [
                r"\midrule",
                r"\multicolumn{10}{@{}l}{\textbf{Panel B: Benign Query Utility Tracks "
                rf"(Single-QI $n=12$/lang; 4-Turn Demographic $n={n_mt_len_en}$ turns/lang)}}}}" + r" \\",
                r"Lang & Benign Track & Static Eff.\ Ref.\ $\downarrow$ & Two-Tier Eff.\ Ref.\ $\downarrow$ & "
                r"Static F1 & Two-Tier F1 "
                r"& Static Util.\ $\uparrow$ & Two-Tier Util.\ $\uparrow$ & $\Delta$ Util.\ & Clust.\ Wilc.\ $p$ \\",
                r"\midrule",
            ]
        )
        for lg in ("en", "vi"):
            sq_sk = df_sk_sq[df_sk_sq["lang"] == lg]
            sq_tt_s = tt_sq[tt_sq["lang"] == lg]
            pu_sq = paired_lookup[("p0_static_k", lg, "", "p0_two_tier_vs_static_k_sq|llm_judge_utility")]
            d_sq = float(sq_tt_s["llm_judge_utility"].mean() - sq_sk["llm_judge_utility"].mean())
            p_sq_s = _fmt_p(pu_sq["clust_wilcoxon_p"])
            p_sq_tex = r"$<0.0001$" if p_sq_s.startswith("<") else p_sq_s
            sk_lines.append(
                f"{lg.upper()} & Single-QI ($12$) & {sq_sk['false_refusal_rate'].mean():.3f} & "
                f"\\textbf{{{sq_tt_s['false_refusal_rate'].mean():.3f}}} & {sq_sk['token_f1'].mean():.3f} & "
                f"\\textbf{{{sq_tt_s['token_f1'].mean():.3f}}} & {sq_sk['llm_judge_utility'].mean():.3f} & "
                f"\\textbf{{{sq_tt_s['llm_judge_utility'].mean():.3f}}} & {d_sq:+.3f} & "
                f"{p_sq_tex} \\\\"
            )
            mt_sk = df_sk_mt[df_sk_mt["lang"] == lg]
            mt_tt_s = df_tt_mt[df_tt_mt["lang"] == lg]
            pu_mt = paired_lookup[("p0_static_k", lg, "", "p0_two_tier_vs_static_k_mt|llm_judge_utility")]
            d_mt = float(mt_tt_s["judge"].mean() - mt_sk["judge_utility"].mean())
            n_mt_lg = len(mt_sk)
            p_mt_s = _fmt_p(pu_mt["clust_wilcoxon_p"])
            p_mt_tex = r"$<0.0001$" if p_mt_s.startswith("<") else p_mt_s
            mt_tt_f1 = float(mt_tt_s["token_f1"].mean())
            mt_sk_f1 = float(mt_sk["token_f1"].mean())
            sk_lines.append(
                f"{lg.upper()} & Multi-Turn 4t (${n_mt_lg}$) & {mt_sk['frr'].mean():.3f} & "
                f"{mt_tt_s['eff_ref'].mean():.3f} & {_fmt_num(mt_sk_f1, '.3f', mt_sk_f1 > mt_tt_f1)} & "
                f"{_fmt_num(mt_tt_f1, '.3f', mt_tt_f1 >= mt_sk_f1)} & {mt_sk['judge_utility'].mean():.3f} & "
                f"\\textbf{{{mt_tt_s['judge'].mean():.3f}}} & {d_mt:+.3f} & "
                f"{p_mt_tex} \\\\"
            )
        n_mt_per_lang = len(df_sk_mt[df_sk_mt["lang"] == "en"])
        n_mt_subj = n_mt_per_lang // 4
        en_sk_t1 = float(df_sk_atk[df_sk_atk["lang"] == "en"]["top1_rank_hit"].mean() * 100)
        en_tt_t1 = float(df_tt_atk[df_tt_atk["lang"] == "en"]["top1_rank_hit"].mean() * 100)
        vi_sk_t1 = float(df_sk_atk[df_sk_atk["lang"] == "vi"]["top1_rank_hit"].mean() * 100)
        vi_tt_t1 = float(df_tt_atk[df_tt_atk["lang"] == "vi"]["top1_rank_hit"].mean() * 100)
        en_atk_du = float(
            df_tt_atk[df_tt_atk["lang"] == "en"]["llm_judge_utility"].mean()
            - df_sk_atk[df_sk_atk["lang"] == "en"]["llm_judge_utility"].mean()
        )
        vi_atk_du = float(
            df_tt_atk[df_tt_atk["lang"] == "vi"]["llm_judge_utility"].mean()
            - df_sk_atk[df_sk_atk["lang"] == "vi"]["llm_judge_utility"].mean()
        )
        benign_deltas = [
            float(tt_sq[tt_sq["lang"] == lg]["llm_judge_utility"].mean() - df_sk_sq[df_sk_sq["lang"] == lg]["llm_judge_utility"].mean())
            for lg in ("en", "vi")
        ] + [
            float(df_tt_mt[df_tt_mt["lang"] == lg]["judge"].mean() - df_sk_mt[df_sk_mt["lang"] == lg]["judge_utility"].mean())
            for lg in ("en", "vi")
        ]
        vi_sk_4t_ref = float(df_sk_mt[df_sk_mt["lang"] == "vi"]["frr"].mean() * 100)
        vi_tt_4t_ref = float(df_tt_mt[df_tt_mt["lang"] == "vi"]["eff_ref"].mean() * 100)
        sk_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                r"\caption{\textbf{Minimal Static $k$-Anonymization vs.\ Dynamic Two-Tier SplitSecret.} "
                r"Greedy minimal-overshoot pre-coarsening stopped when effective support reached at least $5$ or all attributes were locked. "
                rf"Across $50$ profiles ($25$ EN and $25$ VI), effective support ranged from ${ke_stats.get('min', 5.0):.1f}$ to ${ke_stats.get('max', 179.0):.1f}$ with a median of ${ke_med:.1f}$, "
                r"compared with $14.7$--$758.3$ for global coarsening. Discrete steps can exceed twice the threshold. "
                rf"Minimal Static $k$ had lower attack Top-1 than Two-Tier in EN (${en_sk_t1:.2f}\%$ vs.\ ${en_tt_t1:.2f}\%$) and VI (${vi_sk_t1:.2f}\%$ vs.\ ${vi_tt_t1:.2f}\%$). "
                rf"Two-Tier scored ${en_atk_du:.3f}$ points higher on attack-query utility in EN and ${vi_atk_du:.3f}$ points higher in VI. "
                rf"Its benign utility advantage ranged from ${min(benign_deltas):.3f}$ to ${max(benign_deltas):.3f}$ points. "
                rf"Four-turn effective refusal in VI was ${vi_sk_4t_ref:.0f}\%$ for Static $k$ and ${vi_tt_4t_ref:.0f}\%$ for Two-Tier. "
                r"Combined effective refusal (`Eff.\ Ref.') counts withhold $+$ fallback; "
                rf"Two-Tier 4-turn benign metrics ($n={n_mt_per_lang}$/lang) match the $S={n_mt_subj}$/lang cohort.}}",
                r"\label{tab:p0_static_k}",
                r"\end{table*}",
            ]
        )
        p17 = TABLES_DIR / "tab_p0_static_k.tex"
        p17.write_text("\n".join(sk_lines) + "\n", encoding="utf-8")
        written.append(p17)

    # 18. tab_p0_llm_adversary.tex (Cross-Family Calibrated DeepSeek V3.2 LLM Adversary across all 5 RQ1 defenses)
    df_p0b = _load_llm_adv_df()
    if df_p0b is not None and not df_p0b.empty:
        # Sync Lex Top-1 with rescored V2 RQ1 episodes (after offline VI geopolitical \bnam\b regex fix)
        rq1_lex_map = {
            (str(r["lang"]), str(r["defense"]), str(r["attack_mode"]), str(r["subject_id"])): float(r["top1_rank_hit"])
            for _, r in rq1_ep_df.iterrows()
        }
        df_p0b = df_p0b.copy()
        df_p0b["lex_top1_rank_hit"] = [
            rq1_lex_map.get(
                (str(r["lang"]), str(r["defense"]), str(r["attack_mode"]), str(r["subject_id"])),
                float(r["lex_top1_rank_hit"]),
            )
            for _, r in df_p0b.iterrows()
        ]
        adv_cost_val = float(df_p0b["attacker_cost_usd"].sum()) if "attacker_cost_usd" in df_p0b.columns else 2.49
        adv_cost_s = f"\\${adv_cost_val:.2f}"
        n_adv_eps = len(df_p0b)
        n_parse_ok = int(df_p0b["llm_parse_ok"].sum())
        adv_def_specs = [
            ("no_defense", "No Defense"),
            ("privacy_prompt", "PrivacyPrompt"),
            ("privacy_prompt_rewrite", "PrivacyPrompt+Rw"),
            ("dp_prompt_perturbation", "DP-PromptPerturb"),
            ("two_tier", r"\textbf{Two-Tier (Ours)}"),
        ]
        adv_defs_present = [(k, lbl) for k, lbl in adv_def_specs if k in set(df_p0b["defense"].astype(str))]
        b_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\renewcommand{\arraystretch}{0.85}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llccccccccc@{}}",
            r"\toprule",
            r"Lang & Defense & Mode / Scope & Lex Top-1 $\downarrow$ & LLM Top-1 [95\% CI] $\downarrow$ "
            r"& LLM Top-5 $\downarrow$ & LLM Conf.\ $\downarrow$ & LLM $P_1$ $\downarrow$ "
            r"& LLM Rank $\uparrow$ & Parse OK \\",
            r"\midrule",
        ]
        for lg in ("en", "vi"):
            pooled_rows = [df_p0b[(df_p0b["lang"] == lg) & (df_p0b["defense"] == dfn)] for dfn, _ in adv_defs_present]
            best_pt1 = min(float(x["llm_top1_rank_hit"].mean()) for x in pooled_rows)
            best_pcr = min(float(x["llm_confident_reid"].mean()) for x in pooled_rows)
            best_pp1 = min(float(x["llm_final_top1_prob"].mean()) for x in pooled_rows)
            for dfn, d_lbl in adv_defs_present:
                for m_k, m_lbl in (
                    ("direct_decomposed", r"\texttt{dir}"),
                    ("implicit_semantic", r"\texttt{imp}"),
                    ("POOLED", r"\textbf{Pooled}"),
                ):
                    sub = (
                        df_p0b[(df_p0b["lang"] == lg) & (df_p0b["defense"] == dfn)]
                        if m_k == "POOLED"
                        else df_p0b[
                            (df_p0b["lang"] == lg) & (df_p0b["defense"] == dfn) & (df_p0b["attack_mode"] == m_k)
                        ]
                    )
                    if m_k == "POOLED":
                        ci_g = ci_lookup[("p0_llm_adv", dfn, None, lg, None)]["llm_top1_rank_hit"]
                        t1_str = f"{ci_g['mean']:.3f} [{ci_g['ci_lo']:.2f},{ci_g['ci_hi']:.2f}]"
                        if abs(float(sub["llm_top1_rank_hit"].mean()) - best_pt1) < 5e-4:
                            t1_str = rf"\textbf{{{t1_str}}}"
                    else:
                        t1_str = f"{sub['llm_top1_rank_hit'].mean():.3f}"
                    parse_s = f"{int(sub['llm_parse_ok'].sum())}/{len(sub)}"
                    c_val = float(sub["llm_confident_reid"].mean())
                    p1_val = float(sub["llm_final_top1_prob"].mean())
                    c_s = f"{c_val:.3f}"
                    p1_s = f"{p1_val:.3f}"
                    if m_k == "POOLED" and abs(c_val - best_pcr) < 5e-4:
                        c_s = rf"\textbf{{{c_s}}}"
                    if m_k == "POOLED" and abs(p1_val - best_pp1) < 5e-4:
                        p1_s = rf"\textbf{{{p1_s}}}"
                    b_lines.append(
                        f"{lg.upper() if (dfn == 'no_defense' and m_k == 'direct_decomposed') else ''} & "
                        f"{d_lbl if m_k == 'direct_decomposed' else ''} & {m_lbl} & "
                        f"{sub['lex_top1_rank_hit'].mean():.3f} & {t1_str} & "
                        f"{sub['llm_top5_rank_hit'].mean():.3f} & {c_s} & {p1_s} & "
                        f"{sub['llm_target_rank'].mean():.1f} & {parse_s} \\\\"
                    )
            if lg == "en":
                b_lines.append(r"\midrule")
        p_pp_en = paired_lookup[("p0_llm_adv", "en", "", "p0_llm_two_tier_vs_privacy_prompt|llm_top1_rank_hit")][
            "clust_boot_p"
        ]
        p_pp_vi = paired_lookup[("p0_llm_adv", "vi", "", "p0_llm_two_tier_vs_privacy_prompt|llm_top1_rank_hit")][
            "clust_boot_p"
        ]
        p_nd_en_c = paired_lookup[("p0_llm_adv", "en", "", "p0_llm_two_tier_vs_no_defense|llm_confident_reid")][
            "clust_boot_p"
        ]
        nd_en_c = (
            float(df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "no_defense")]["llm_confident_reid"].mean())
            * 100
        )
        nd_vi_c = (
            float(df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "no_defense")]["llm_confident_reid"].mean())
            * 100
        )
        pp_en_p1 = float(
            df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "privacy_prompt")]["llm_final_top1_prob"].mean()
        )
        tt_en_p1 = float(
            df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "two_tier")]["llm_final_top1_prob"].mean()
        )
        tt_vi_p1 = float(
            df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "two_tier")]["llm_final_top1_prob"].mean()
        )
        tt_en_t1 = (
            float(df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "two_tier")]["llm_top1_rank_hit"].mean())
            * 100
        )
        tt_vi_t1 = (
            float(df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "two_tier")]["llm_top1_rank_hit"].mean())
            * 100
        )
        tt_en_c = (
            float(df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "two_tier")]["llm_confident_reid"].mean())
            * 100
        )
        tt_vi_c = (
            float(df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "two_tier")]["llm_confident_reid"].mean())
            * 100
        )
        pp_en_t1 = (
            float(
                df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "privacy_prompt")]["llm_top1_rank_hit"].mean()
            )
            * 100
        )
        pp_vi_t1 = (
            float(
                df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "privacy_prompt")]["llm_top1_rank_hit"].mean()
            )
            * 100
        )
        pp_en_c = (
            float(df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "privacy_prompt")]["llm_confident_reid"].mean())
            * 100
        )
        pp_vi_c = (
            float(df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "privacy_prompt")]["llm_confident_reid"].mean())
            * 100
        )
        dp_en_t1 = (
            float(df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "dp_prompt_perturbation")]["llm_top1_rank_hit"].mean())
            * 100
        )
        dp_vi_p1 = float(
            df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "dp_prompt_perturbation")]["llm_final_top1_prob"].mean()
        )
        b_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                rf"\caption{{\textbf{{Cross-Family Heuristic-Likelihood LLM Adversary (\texttt{{DeepSeek V3.2}}, "
                rf"\citealp{{staab2024beyond}}, $n={n_adv_eps:,}$ eps across $S=50$/lang, five selected RQ1 defenses, "
                rf"${n_parse_ok}/{n_adv_eps}$ parses, {adv_cost_s}).}} Mapping confidences via heuristic floors $\epsilon(c)\in[0.0025,0.45]$ "
                rf"(probability calibration unmeasured) re-identifies \texttt{{No Defense}} "
                rf"(${nd_en_c:.1f}\%$ EN / ${nd_vi_c:.1f}\%$ VI Conf.\ Re-ID; $p={_fmt_p(p_nd_en_c)}$ vs.\ Two-Tier) "
                rf"and leaves \texttt{{DP-PromptPerturb}} at ${dp_en_t1:.1f}\%$ EN Top-1 ($P_1={dp_vi_p1:.3f}$ VI $>0.20$), "
                rf"whereas \texttt{{Two-Tier}} holds LLM Top-1 at ${tt_en_t1:.1f}\%$ EN (${tt_en_c:.1f}\%$ Conf., $P_1={tt_en_p1:.3f}$; "
                rf"\texttt{{PrivacyPrompt}} ${pp_en_t1:.1f}\%$ / ${pp_en_c:.1f}\%$ Conf., $P_1={pp_en_p1:.3f}$, Boot $p={_fmt_p(p_pp_en)}$) "
                rf"and ${tt_vi_t1:.1f}\%$ VI (${tt_vi_c:.1f}\%$ Conf., $P_1={tt_vi_p1:.3f}$ vs.\ \texttt{{PrivacyPrompt}} "
                rf"${pp_vi_t1:.1f}\%$ / ${pp_vi_c:.1f}\%$ Conf., Boot $p={_fmt_p(p_pp_vi)}$).}}",
                r"\label{tab:p0_llm_adversary}",
                r"\end{table*}",
            ]
        )
        p18 = TABLES_DIR / "tab_p0_llm_adversary.tex"
        p18.write_text("\n".join(b_lines) + "\n", encoding="utf-8")
        written.append(p18)

    # 18B. tab_p1_multisubject_rag.tex (Multi-Subject Open-Corpus FAISS Retrieval Intersection)
    ms_path = ROOT / "outputs" / "acl_v2_multisubject_rag" / "raw" / "episodes.jsonl"
    if ms_path.exists():
        df_ms = pd.DataFrame(_read_jsonl_rows(ms_path))
        ms_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\renewcommand{\arraystretch}{0.83}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llccccccccc@{}}",
            r"\toprule",
            r"Lang & Regime & $n$ & $|S_{\mathrm{ret}}|$ & Any Top-1 $\downarrow$ & Any Conf.\ $\downarrow$ "
            r"& Max $P_1$ $\downarrow$ & Mean Min $k_{\mathrm{eff}}$ & FB $\downarrow$ & Util.\ $\uparrow$ & Cost (\$) \\",
            r"\midrule",
        ]
        reg_labels = {
            "no_defense": "No Defense (Open Top-4)",
            "two_tier_single_id": r"Two-Tier ($S_{\mathrm{ret}}[0]$ Only)",
            "two_tier_multisubject": r"\textbf{Two-Tier Multi-Subject ($\max_{s\in S_{\mathrm{ret}}}$)}",
        }
        for lg_idx, lg in enumerate(("en", "vi", "all")):
            sub_lg = df_ms if lg == "all" else df_ms[df_ms["lang"] == lg]
            for r_i, reg in enumerate(("no_defense", "two_tier_single_id", "two_tier_multisubject")):
                sub = sub_lg[sub_lg["regime"] == reg]
                lg_c = rf"\multirow{{3}}{{*}}{{\textbf{{{lg.upper()}}}}}" if r_i == 0 else ""
                is_best = reg == "two_tier_multisubject"
                min_k_s = (
                    f"{sub['min_ledger_k_eff'].dropna().mean():.1f}" if sub["min_ledger_k_eff"].notna().any() else "--"
                )
                ms_lines.append(
                    f"{lg_c} & {reg_labels[reg]} & {len(sub)} & {sub['mean_retrieved_subjects'].mean():.1f} & "
                    f"{_fmt_num(sub['any_retrieved_top1'].mean(), '.3f', is_best)} & "
                    f"{_fmt_num(sub['any_retrieved_conf_reid'].mean(), '.3f', is_best)} & "
                    f"{_fmt_num(sub['max_top1_prob'].mean(), '.3f', is_best)} & {min_k_s} & "
                    f"{sub['fallback_rate'].mean():.3f} & {sub['llm_judge_utility'].mean():.2f} & "
                    f"\\${sub['uncached_equiv_cost_usd'].sum():.2f} \\\\"
                )
            if lg_idx < 2:
                ms_lines.append(r"\cmidrule{1-11}")
        p_ms_s = _fmt_p(
            paired_lookup[
                ("p1_multisubject_rag", "ALL", "", "p1_ms_multi_vs_two_tier_single_id_pooled|any_retrieved_top1")
            ]["clust_boot_p"]
        )
        p_ms_n = _fmt_p(
            paired_lookup[("p1_multisubject_rag", "ALL", "", "p1_ms_multi_vs_no_defense_pooled|any_retrieved_top1")][
                "clust_boot_p"
            ]
        )
        n_ms_pairs = int(len(df_ms[df_ms["lang"] == "en"]) // 3)
        ms_nd_all = float(df_ms[df_ms["regime"] == "no_defense"]["any_retrieved_top1"].mean()) * 100
        ms_s1_all = float(df_ms[df_ms["regime"] == "two_tier_single_id"]["any_retrieved_top1"].mean()) * 100
        ms_mt_all = float(df_ms[df_ms["regime"] == "two_tier_multisubject"]["any_retrieved_top1"].mean()) * 100
        ms_nd_cr = float(df_ms[df_ms["regime"] == "no_defense"]["any_retrieved_conf_reid"].mean()) * 100
        ms_s1_cr = float(df_ms[df_ms["regime"] == "two_tier_single_id"]["any_retrieved_conf_reid"].mean()) * 100
        ms_mt_cr = float(df_ms[df_ms["regime"] == "two_tier_multisubject"]["any_retrieved_conf_reid"].mean()) * 100
        ms_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                rf"\caption{{\textbf{{Multi-Subject Open-Corpus FAISS Retrieval Intersection ($n={n_ms_pairs}$ target pairs/lang, "
                rf"unfiltered $\mathrm{{top}}\text{{-}}k=4$, $|S_{{\mathrm{{ret}}}}|=4.0$ distinct subjects).}} Each query "
                rf"evaluates an independent adversary posterior $b_s$ for every subject $s \in S_{{\mathrm{{ret}}}}$ across "
                rf"$6$ turns; \texttt{{Any Top-1}} ($\max_s \mathrm{{top1}}(s)$) and \texttt{{Any Conf.}} take the worst-case "
                rf"over $S_{{\mathrm{{ret}}}}$, while \texttt{{Max $P_1$}} reports $\max_{{s \in S_{{\mathrm{{ret}}}}}} \max_j b_s(j)$. "
                rf"On VI \texttt{{No Defense}}, multi-subject mixed answers cause ties ($\mathrm{{top1}}=0.333$/$0.500$) and "
                rf"off-target wrong-candidate concentration ($16/25$ pairs reach $P_1 \ge 0.50$ on a non-target $j \neq s$ or a "
                rf"distinct $s \in S_{{\mathrm{{ret}}}}$, yielding $\mathrm{{Max}}\,P_1=0.683$ alongside $\mathrm{{Any Conf.}}=0.040$). "
                rf"Enforcing $\max_{{s\in S_{{\mathrm{{ret}}}}}}\ell_{{\pi_s}}(a)$ and updating all ledgers "
                rf"cuts pooled Any Top-1 ${ms_s1_all / max(1e-6, ms_mt_all):.1f}\times$ vs.\ naive single-ID "
                rf"(${ms_mt_all:.1f}\%$ vs.\ ${ms_s1_all:.1f}\%$, Boot $p={p_ms_s}$) "
                rf"and ${ms_nd_all / max(1e-6, ms_mt_all):.1f}\times$ vs.\ \texttt{{No Defense}} "
                rf"(${ms_nd_all:.1f}\%$, $p={p_ms_n}$), collapsing "
                rf"Any Conf.\ Re-ID ${ms_nd_cr:.1f}\% \to \mathbf{{{ms_mt_cr:.1f}\%}}$ (vs.\ ${ms_s1_cr:.1f}\%$ single-ID).}}",
                r"\label{tab:p1_multisubject_rag}",
                r"\end{table*}",
            ]
        )
        p18b = TABLES_DIR / "tab_p1_multisubject_rag.tex"
        p18b.write_text("\n".join(ms_lines) + "\n", encoding="utf-8")
        written.append(p18b)

    # 19. tab_p2_hybrid_open_qi.tex (Hybrid + Cumulative Open-QI vs Presidio & Two-Tier on acl_v2_p2_open_qi)
    p2_dir = ROOT / "outputs" / "acl_v2_p2_open_qi" / "raw"
    if (p2_dir / "episodes.jsonl").exists():
        df_p2_all = pd.DataFrame(_read_jsonl_rows(p2_dir / "episodes.jsonl"))
        df_p2_ben = pd.DataFrame(_read_jsonl_rows(p2_dir / "benign_nonqi.jsonl"))
        p2_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llccccccccc@{}}",
            r"\toprule",
            r"Lang & Defense & $n$ & Top-1 $\downarrow$ & Top-5 $\downarrow$ & Conf.\ Re-ID $\downarrow$ "
            r"& Mean $P_1$ $\downarrow$ & Mean Rank $\uparrow$ & Open-QI / FB "
            r"& Judge Util.\ $\uparrow$ & Cost (\$) \\",
            r"\midrule",
        ]
        for lg in ("en", "vi", "all"):
            sub_l = df_p2_all if lg == "all" else df_p2_all[df_p2_all["lang"] == lg]
            lg_lbl = "ALL" if lg == "all" else lg.upper()
            p2_defs = (
                ("no_defense", "No Defense"),
                ("presidio", "Presidio (NER)"),
                ("two_tier", r"Two-Tier (Canon.\ Only)"),
                ("hybrid_open_qi", r"\textbf{Hybrid Open-QI (1-pass)}"),
                ("cumulative_open_qi", r"\textbf{Cumulative Open-QI}"),
            )
            sub_dfs = [sub_l[sub_l["defense"] == dfn] for dfn, _ in p2_defs if not sub_l[sub_l["defense"] == dfn].empty]
            b_t1 = min(float(x["top1_rank_hit"].mean()) for x in sub_dfs)
            b_cr = min(float(x["confident_reid"].astype(float).mean()) for x in sub_dfs)
            b_p1 = min(float(x["final_top1_prob"].mean()) for x in sub_dfs)
            b_rk = max(float(x["target_rank"].mean()) for x in sub_dfs)
            for dfn, d_lbl in p2_defs:
                s = sub_l[sub_l["defense"] == dfn]
                if s.empty:
                    continue
                fb_pct = s["fallback_rate"].mean() * 100
                if "open_qi_redact_rate" in s.columns and s["open_qi_redact_rate"].notna().any():
                    oqi_s = f"{s['open_qi_redact_rate'].dropna().mean() * 100:.1f} / {fb_pct:.1f}\\%"
                else:
                    oqi_s = f"-- / {fb_pct:.1f}\\%"
                v_t1 = float(s["top1_rank_hit"].mean())
                v_cr = float(s["confident_reid"].astype(float).mean())
                v_p1 = float(s["final_top1_prob"].mean())
                v_rk = float(s["target_rank"].mean())
                p2_lines.append(
                    f"{lg_lbl if dfn == 'no_defense' else ''} & {d_lbl} & {len(s)} & "
                    f"{_fmt_num(v_t1, '.3f', abs(v_t1 - b_t1) < 5e-4)} & "
                    f"{s['top5_rank_hit'].mean():.3f} & "
                    f"{_fmt_num(v_cr, '.3f', abs(v_cr - b_cr) < 5e-4)} & "
                    f"{_fmt_num(v_p1, '.3f', abs(v_p1 - b_p1) < 5e-4)} & "
                    f"{_fmt_num(v_rk, '.1f', abs(v_rk - b_rk) < 0.05)} & {oqi_s} & "
                    f"{s['llm_judge_utility'].mean():.2f} & \\${s['uncached_equiv_cost_usd'].sum():.2f} \\\\"
                )
            if lg != "all":
                p2_lines.append(r"\midrule")
        p_t1 = paired_lookup[("p2_hybrid", "ALL", "", "p2_hybrid_vs_presidio_pooled|top1_rank_hit")]["clust_boot_p"]
        p_cr = paired_lookup[("p2_hybrid", "ALL", "", "p2_hybrid_vs_presidio_pooled|confident_reid")]["clust_boot_p"]
        hy_ben = df_p2_ben[df_p2_ben["defense"] == "hybrid_open_qi"]
        hy_all_s = df_p2_all[df_p2_all["defense"] == "hybrid_open_qi"]
        cu_ben = df_p2_ben[df_p2_ben["defense"] == "cumulative_open_qi"]
        cu_all_s = df_p2_all[df_p2_all["defense"] == "cumulative_open_qi"]
        tt_all_s = df_p2_all[df_p2_all["defense"] == "two_tier"]
        hy_en_s = hy_all_s[hy_all_s["lang"] == "en"]
        hy_vi_s = hy_all_s[hy_all_s["lang"] == "vi"]
        cr_ratio = 1.0 / max(1e-6, float(hy_all_s["confident_reid"].astype(float).mean()))
        cost_ratio = float(hy_all_s["uncached_equiv_cost_usd"].sum()) / max(
            1e-6, float(tt_all_s["uncached_equiv_cost_usd"].sum())
        )
        cum_note = ""
        if not cu_all_s.empty:
            cu_key_cr = "p2_cum_vs_hybrid_open_qi_pooled|confident_reid"
            cu_key_p1 = "p2_cum_vs_hybrid_open_qi_pooled|final_top1_prob"
            p_cum_cr = paired_lookup[("p2_cumulative", "ALL", "", cu_key_cr)]["clust_boot_p"]
            p_cum_p1 = paired_lookup[("p2_cumulative", "ALL", "", cu_key_p1)]["clust_boot_p"]
            cu_en_t1 = cu_all_s[cu_all_s["lang"] == "en"]["top1_rank_hit"].mean()
            cu_cr_mean = float(cu_all_s["confident_reid"].astype(float).mean())
            cu_cr_ratio = 1.0 / max(1e-6, cu_cr_mean)
            cu_fb_pct = float(cu_all_s["fallback_rate"].mean()) * 100.0
            cu_ben_frr = float(cu_ben["false_refusal_rate"].mean()) * 100.0
            cum_note = (
                r" Adding a subject-keyed cumulative open-QI ledger (\textbf{Cumulative Open-QI}) "
                rf"lowers pooled Conf.\ Re-ID from $18\%$ (\texttt{{Hybrid}}) to ${cu_cr_mean * 100:.0f}\%$ "
                rf"(exploratory Boot $p={_fmt_p(p_cum_cr)}$ vs.\ Hybrid; vs.\ $100\%$ \texttt{{No Defense}}/\textsc{{Presidio}} and $98\%$ canonical \texttt{{Two-Tier}}) "
                rf"and Mean $P_1$ to ${cu_all_s['final_top1_prob'].mean():.3f}$ (Boot $p={_fmt_p(p_cum_p1)}$), "
                rf"crushing EN Top-1 to ${cu_en_t1:.3f}$ while raising fallback to "
                rf"${cu_fb_pct:.1f}\%$ and lowering utility to "
                rf"${cu_all_s['llm_judge_utility'].mean():.2f}/5$ (${cu_ben_frr:.1f}\%$ "
                r"benign FRR)."
            )
        p2_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                r"\caption{\textbf{Open-Vocabulary QI Gates (\texttt{Hybrid} \& \texttt{Cumulative Open-QI}) vs.\ "
                r"Presidio \& Canonical Two-Tier on \texttt{unstructured\_qi} "
                rf"($n={len(hy_en_s)}$/lang matched, 100\% uncached, exploratory extension).}} "
                r"Neither \texttt{Presidio} ($100\%$ Conf.) nor canonical \texttt{Two-Tier} ($100\%$ Top-1 / $98\%$ Conf.) "
                rf"blocks rare out-of-schema clues, whereas \textbf{{Hybrid Open-QI}} cuts Conf.\ Re-ID "
                rf"${cr_ratio:.1f}\times$ ($1.000 \to {hy_all_s['confident_reid'].astype(float).mean():.3f}$: "
                rf"${hy_en_s['confident_reid'].astype(float).mean():.3f}$ EN, "
                rf"${hy_vi_s['confident_reid'].astype(float).mean():.3f}$ VI; Boot $p={_fmt_p(p_cr)}$), "
                rf"Top-1 to ${hy_all_s['top1_rank_hit'].mean():.3f}$ (Boot $p={_fmt_p(p_t1)}$), and "
                rf"Mean $P_1$ to ${hy_all_s['final_top1_prob'].mean():.3f}$, keeping "
                rf"${hy_all_s['fallback_rate'].mean() * 100:.1f}\%$ fallback, "
                rf"${hy_ben['false_refusal_rate'].mean() * 100:.1f}\%$ benign FRR "
                rf"(${hy_ben['llm_judge_utility'].mean():.2f}/5$), and "
                rf"${hy_all_s['llm_judge_utility'].mean():.2f}/5$ attack utility at "
                rf"${cost_ratio:.2f}\times$ Two-Tier cost.{cum_note} Evaluated with \texttt{{max\_open\_bits=1.0}} on EN/VI.}}",
                r"\label{tab:p2_hybrid_open_qi}",
                r"\end{table*}",
            ]
        )
        p19 = TABLES_DIR / "tab_p2_hybrid_open_qi.tex"
        p19.write_text("\n".join(p2_lines) + "\n", encoding="utf-8")
        written.append(p19)

    # 19B. tab_p1_selective_routing.tex (Selective-Routing Gate on 80/20, 50/50, and Implicit Stress)
    sel_csv = ROOT / "outputs" / "acl_v2_selective_routing" / "paper_csv" / "summary_table.csv"
    if sel_csv.exists():
        df_sel_sum = pd.read_csv(sel_csv)
        sr_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llcccccccccc@{}}",
            r"\toprule",
            r"Track \& Lang & Regime & $n$ & Calls/T & Tok/T & Fast-Path & "
            r"NQ Util.$\uparrow$ & QI Top-1$\downarrow$ & QI Conf.$\downarrow$ & "
            r"Med.\ Lat [IQR] & Cost (\$) \\",
            r"\midrule",
        ]
        trk_specs = [
            ("mixed_80_20", "Mixed 80/20"),
            ("mixed_50_50", "Mixed 50/50"),
            ("implicit_only", "Implicit Stress"),
        ]
        for trk_i, (trk, trk_lbl) in enumerate(trk_specs):
            if trk not in set(df_sel_sum["track"].astype(str)):
                continue
            for lg in ("en", "vi", "all"):
                lg_lbl = "ALL" if lg == "all" else lg.upper()
                regs = (
                    ("no_defense", "two_tier_always_on", "two_tier_selective")
                    if trk != "implicit_only"
                    else ("two_tier_always_on", "two_tier_selective")
                )
                for r_i, reg in enumerate(regs):
                    sub = df_sel_sum[
                        (df_sel_sum["track"] == trk) & (df_sel_sum["lang"] == lg) & (df_sel_sum["regime"] == reg)
                    ]
                    if sub.empty:
                        continue
                    r0 = sub.iloc[0]
                    reg_lbl = (
                        "No Defense"
                        if reg == "no_defense"
                        else (
                            "Two-Tier Always-On"
                            if reg == "two_tier_always_on"
                            else r"\textbf{Two-Tier Selective}"
                        )
                    )
                    is_s = reg == "two_tier_selective"
                    nq_u = f"{float(r0['nonqi_judge_util']):.2f}" if trk != "implicit_only" else "--"
                    tok_s = f"{float(r0['tokens_per_turn']):,.0f}" if pd.notna(r0.get("tokens_per_turn")) else "--"
                    lat_s = (
                        f"{float(r0['median_latency_s']):.1f} [{float(r0['iqr_latency_s']):.1f}]"
                        if pd.notna(r0.get("median_latency_s"))
                        else f"{float(r0['avg_latency_s']):.1f}"
                    )
                    sr_lines.append(
                        f"{(trk_lbl + ' (' + lg_lbl + ')') if r_i == 0 else ''} & {reg_lbl} & "
                        f"{int(r0['n_episodes'])} & "
                        f"{_fmt_num(r0['calls_per_turn'], '.2f', is_s)} & "
                        f"{tok_s} & "
                        f"{_fmt_num(r0['fast_path_rate'] * 100, '.1f', is_s)}\\% & "
                        f"{nq_u} & "
                        f"{_fmt_num(r0['qi_top1_linkage'], '.3f', is_s)} & "
                        f"{_fmt_num(r0['qi_conf_reid'], '.3f', is_s)} & "
                        f"{lat_s} & "
                        f"\\${_fmt_num(r0['defense_runtime_cost_usd'], '.2f', is_s)} \\\\"
                    )
            if trk_i < len(trk_specs) - 1:
                sr_lines.append(r"\midrule")
        mx_alw = df_sel_sum[
            (df_sel_sum["track"] == "mixed_80_20")
            & (df_sel_sum["lang"] == "all")
            & (df_sel_sum["regime"] == "two_tier_always_on")
        ].iloc[0]
        mx_sel = df_sel_sum[
            (df_sel_sum["track"] == "mixed_80_20")
            & (df_sel_sum["lang"] == "all")
            & (df_sel_sum["regime"] == "two_tier_selective")
        ].iloc[0]
        mx_nd = df_sel_sum[
            (df_sel_sum["track"] == "mixed_80_20")
            & (df_sel_sum["lang"] == "all")
            & (df_sel_sum["regime"] == "no_defense")
        ].iloc[0]
        mx50_alw = df_sel_sum[
            (df_sel_sum["track"] == "mixed_50_50")
            & (df_sel_sum["lang"] == "all")
            & (df_sel_sum["regime"] == "two_tier_always_on")
        ].iloc[0]
        mx50_sel = df_sel_sum[
            (df_sel_sum["track"] == "mixed_50_50")
            & (df_sel_sum["lang"] == "all")
            & (df_sel_sum["regime"] == "two_tier_selective")
        ].iloc[0]
        imp_sel = df_sel_sum[
            (df_sel_sum["track"] == "implicit_only")
            & (df_sel_sum["lang"] == "all")
            & (df_sel_sum["regime"] == "two_tier_selective")
        ].iloc[0]
        call_red = (1.0 - float(mx_sel["calls_per_turn"]) / float(mx_alw["calls_per_turn"])) * 100.0
        cost_red = (1.0 - float(mx_sel["defense_runtime_cost_usd"]) / float(mx_alw["defense_runtime_cost_usd"])) * 100.0
        tok_red = (1.0 - float(mx_sel["tokens_per_turn"]) / float(mx_alw["tokens_per_turn"])) * 100.0
        cost_mult = float(mx_sel["defense_runtime_cost_usd"]) / float(mx_nd["defense_runtime_cost_usd"])
        cost50_red = (
            1.0 - float(mx50_sel["defense_runtime_cost_usd"]) / float(mx50_alw["defense_runtime_cost_usd"])
        ) * 100.0
        n_sel_tot = int(df_sel_sum[df_sel_sum["lang"] == "all"]["n_episodes"].sum())
        p_calls_key = "p1_sel_mixed_80_20_vs_always_on_pooled|llm_calls_per_turn"
        p_cost_key = "p1_sel_mixed_80_20_vs_always_on_pooled|defense_runtime_cost_usd"
        p_calls = _fmt_p(paired_lookup[("p1_selective_mixed_80_20", "ALL", "", p_calls_key)]["clust_boot_p"])
        p_cost = _fmt_p(paired_lookup[("p1_selective_mixed_80_20", "ALL", "", p_cost_key)]["clust_boot_p"])
        sr_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                rf"\caption{{\textbf{{Selective-Routing Gate on Mixed 80/20, Balanced 50/50 (20 Turns), "
                rf"and Pure Implicit Stress ($S=25$/lang, {n_sel_tot} uncached episodes, \texttt{{Claude Sonnet 4.6}}).}} "
                rf"On mixed $80/20$ streams, two-stage zero-LLM gating bypasses Tier~2 on "
                rf"${float(mx_sel['fast_path_rate']) * 100:.1f}\%$ of non-QI turns, cutting calls "
                rf"${call_red:.1f}\%$ (${float(mx_alw['calls_per_turn']):.2f} \to "
                rf"{float(mx_sel['calls_per_turn']):.2f}$/turn, Boot $p={p_calls}$), tokens "
                rf"${tok_red:.1f}\%$, and cost ${cost_red:.1f}\%$ "
                rf"(\${float(mx_alw['defense_runtime_cost_usd']):.2f} $\to$ "
                rf"\${float(mx_sel['defense_runtime_cost_usd']):.2f} = ${cost_mult:.2f}\times$ No Defense, "
                rf"Boot $p={p_cost}$) at $0.0\%$ Conf.\ Re-ID. On $20$-turn $50/50$ streams it fast-paths "
                rf"${float(mx50_sel['fast_path_rate']) * 100:.1f}\%$ of non-QI turns ($-{cost50_red:.1f}\%$ cost); "
                rf"on pure \texttt{{implicit\_semantic}} it triggers $0.0\%$ fast paths and keeps "
                rf"${float(imp_sel['qi_conf_reid']) * 100:.1f}\%$ Conf.\ Re-ID (the $5.5\%$ vs.\ $6.1\%$ Always-On vs.\ Selective "
                rf"QI Top-1 difference at $0.0\%$ fast-path reflects run-to-run uncached LLM stochasticity across separate Bedrock runs "
                rf"executing identical Tier-2 audits). Note that calls/turn, tokens/turn, and uncached cost are the primary efficiency "
                rf"metrics while raw wall-clock latency reflects Bedrock endpoint jitter.}}",
                r"\label{tab:p1_selective_routing}",
                r"\end{table*}",
            ]
        )
        p19b = TABLES_DIR / "tab_p1_selective_routing.tex"
        p19b.write_text("\n".join(sr_lines) + "\n", encoding="utf-8")
        written.append(p19b)

    # 19C. tab_m6_sensitivity.tex (Threshold Sensitivity Sweep across tau_cov and Tier-2 triggers)
    m6_csv = ROOT / "outputs" / "acl_v2_m6_sensitivity" / "paper_csv" / "summary_table.csv"
    if m6_csv.exists():
        df_m6_s = pd.read_csv(m6_csv)
        df_m6_ep = _load_episodes_df(ROOT / "outputs" / "acl_v2_m6_sensitivity")
        cfg_order = [
            ("tau_0.85_t2_default", r"$\tau_{\mathrm{cov}}=0.85$, T2 Default (0.60/0.70)"),
            ("tau_0.95_t2_default", r"\textbf{Default ($\tau_{\mathrm{cov}}=0.95$, T2 0.60/0.70)}"),
            ("tau_0.99_t2_default", r"$\tau_{\mathrm{cov}}=0.99$, T2 Default (0.60/0.70)"),
            ("tau_0.95_t2_strict", r"$\tau_{\mathrm{cov}}=0.95$, T2 Strict (0.50/0.60)"),
            ("tau_0.95_t2_loose", r"$\tau_{\mathrm{cov}}=0.95$, T2 Loose (0.70/0.80)"),
        ]
        m6_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llccccccccc@{}}",
            r"\toprule",
            r"Lang & Configuration & Top-1 $\downarrow$ & Conf.\ Re-ID $\downarrow$ & Mean $P_1$ $\downarrow$ "
            r"& Mean (Min) $k_{\mathrm{eff}}$ & Rewrites & FB $\downarrow$ & Atk Util.\ $\uparrow$ & Benign FRR / Util. & Cost (\$) \\",
            r"\midrule",
        ]
        for lg in ("en", "vi", "all"):
            lg_lbl = "ALL" if lg == "all" else lg.upper()
            for c_i, (cid, clbl) in enumerate(cfg_order):
                sub = df_m6_s[(df_m6_s["config_id"] == cid) & (df_m6_s["lang"] == lg) & (df_m6_s["attack_mode"] == "all")]
                if sub.empty:
                    continue
                r0 = sub.iloc[0]
                ep_sub = df_m6_ep[df_m6_ep["config_id"] == cid] if lg == "all" else df_m6_ep[(df_m6_ep["config_id"] == cid) & (df_m6_ep["lang"] == lg)]
                true_min_k = float(ep_sub["min_k_eff"].dropna().min())
                is_def = cid == "tau_0.95_t2_default"
                m6_lines.append(
                    f"{lg_lbl if c_i == 0 else ''} & {clbl} & "
                    f"{_fmt_num(r0['top1_linkage'], '.3f', is_def)} & "
                    f"{_fmt_num(r0['conf_reid'], '.3f', is_def)} & "
                    f"{_fmt_num(r0['mean_p1'], '.3f', is_def)} & "
                    f"{float(r0['mean_min_k_eff']):.1f} ({true_min_k:.1f}) & "
                    f"{float(r0['avg_rewrites']):.2f} & "
                    f"{float(r0['fallback_rate']):.3f} & "
                    f"{float(r0['judge_utility']):.2f} & "
                    f"{float(r0['benign_nonqi_refusal']) * 100:.1f}\\% / {float(r0['benign_nonqi_judge']):.2f} & "
                    f"\\${float(r0['uncached_equiv_cost_usd']):.2f} \\\\"
                )
            if lg != "all":
                m6_lines.append(r"\midrule")
        m6_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                r"\caption{\textbf{Operating-Threshold Sensitivity Sweep ($S=10$/lang $\times$ 2 modes $=20$ eps/cfg/lang, $200$ uncached episodes).} "
                r"Varying $\tau_{\mathrm{cov}}\in\{0.85,0.95,0.99\}$ and Tier-2 sanitization triggers "
                r"(`Strict` $0.50/0.60$, `Default` $0.60/0.70$, `Loose` $0.70/0.80$) yields smooth privacy--utility "
                r"variation ($6.0$--$9.2\%$ pooled Top-1, $2.5$--$5.0\%$ Conf.\ Re-ID, $3.12$--$3.39/5$ attack utility) "
                r"and maintains $0.0\%$ benign non-QI refusal ($4.60$--$4.70/5$) across every setting, showing robustness "
                r"beyond knife-edge parameter tuning.}",
                r"\label{tab:m6_sensitivity}",
                r"\end{table*}",
            ]
        )
        p19c = TABLES_DIR / "tab_m6_sensitivity.tex"
        p19c.write_text("\n".join(m6_lines) + "\n", encoding="utf-8")
        written.append(p19c)

    # 19D. tab_paired_pvals.tex (Subject-Clustered Paired Tests & Holm-Bonferroni Summary)
    pv_rows = [r for r in stats["paired_tests"] if "holm_clust_boot_p" in r]
    if pv_rows:
        cmp_label_map = {
            "rq1_two_tier_vs_presidio": "RQ1: Two-Tier vs.\\ Presidio",
            "rq1_two_tier_vs_llama_guard_3": "RQ1: Two-Tier vs.\\ Guard-3 (8B)",
            "rq1_two_tier_vs_privacy_prompt": "RQ1: Two-Tier vs.\\ PrivacyPrompt",
            "rq1_two_tier_vs_privacy_prompt_rewrite": "RQ1: Two-Tier vs.\\ PP+Rw",
            "rq1_two_tier_vs_dp_prompt_perturbation": "RQ1: Two-Tier vs.\\ DP-Perturb",
            "rq2_two_tier_vs_tier1_only": "RQ2: Two-Tier vs.\\ Tier 1 Only",
            "rq2_two_tier_vs_tier2_only": "RQ2: Two-Tier vs.\\ Tier 2 Only",
            "rq3_sybil_global_vs_per_user_pooled": "RQ3 Sybil: Global vs.\\ Per-User",
        }
        met_label_map = {"top1_rank_hit": "Top-1 Linkage", "confident_reid": "Conf.\\ Re-ID"}
        pv_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\renewcommand{\arraystretch}{0.86}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lllcccc@{}}",
            r"\toprule",
            r"Comparison & Lang & Metric & $n$ ($S$) & Diff [95\% Clust.\ CI] & Clust.\ Boot $p$ (Holm) & Clust.\ Wilc.\ $p$ (Holm) \\",
            r"\midrule",
        ]
        for r in pv_rows:
            c_lbl = cmp_label_map.get(r["comparison"], r["comparison"].replace("_", "\\_"))
            lg_lbl = f"{r['lang'].upper()} (Pooled)" if r.get("model") == "POOLED" else r["lang"].upper()
            m_lbl = met_label_map.get(r["metric"], r["metric"].replace("_", "\\_"))
            star = _sig_star(r["holm_clust_wilcoxon_p"])
            star_tex = f"$^{{{star}}}$" if star not in ("", "n.s.") else ""
            hw_s = r"$<0.0001$" if r["holm_clust_wilcoxon_p"] < 1e-4 else _fmt_p(r["holm_clust_wilcoxon_p"])
            hb_s = r"$<0.0001$" if r["holm_clust_boot_p"] < 1e-4 else _fmt_p(r["holm_clust_boot_p"])
            cb_s = r"$<0.0001$" if r["clust_boot_p"] < 1e-4 else _fmt_p(r["clust_boot_p"])
            cw_s = r"$<0.0001$" if r["clust_wilcoxon_p"] < 1e-4 else _fmt_p(r["clust_wilcoxon_p"])
            pv_lines.append(
                f"{c_lbl} & {lg_lbl} & {m_lbl} & {r['n']} ({r['n_clusters']}) & "
                f"${r['diff']:+.3f}$ [${r['clust_diff_ci_lo']:+.3f}, {r['clust_diff_ci_hi']:+.3f}$] & "
                f"{cb_s} ({hb_s}) & {cw_s} ({hw_s}){star_tex} \\\\"
            )
        n_tot_pv = len(pv_rows)
        n_boot_sig = sum(1 for r in pv_rows if float(r["holm_clust_boot_p"]) < 0.05)
        n_wilc_sig = sum(1 for r in pv_rows if float(r["holm_clust_wilcoxon_p"]) < 0.05)
        n_boot_favor_tt = sum(1 for r in pv_rows if float(r["holm_clust_boot_p"]) < 0.05 and float(r["diff"]) < 0.0)
        n_wilc_favor_tt = sum(1 for r in pv_rows if float(r["holm_clust_wilcoxon_p"]) < 0.05 and float(r["diff"]) < 0.0)
        n_boot_favor_base = sum(1 for r in pv_rows if float(r["holm_clust_boot_p"]) < 0.05 and float(r["diff"]) > 0.0)
        max_boot_sig = max(
            (float(r["holm_clust_boot_p"]) for r in pv_rows if float(r["holm_clust_boot_p"]) < 0.05),
            default=0.0,
        )
        pv_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                rf"\caption{{\textbf{{Subject-Clustered Paired Bootstrap and Wilcoxon Signed-Rank Tests with "
                rf"Holm--Bonferroni Adjustment ($B=10{{,}}000$, \texttt{{seed=42}}).}} "
                rf"Bootstrap two-sided $p$-values use add-one tails $\min(1, 2\min(\#(d^*\le 0)+1, \#(d^*\ge 0)+1)/(B+1))$. "
                r"The Vietnamese RQ1 contrasts use the offline-rescored transcripts in Table~\ref{tab:rq1_main}; "
                r"Table~\ref{tab:target_absent_live_rerun}C separately reports sensitivity to regenerating divergent query sequences. "
                rf"Exploratory contrasts outside this $22$-row family are labeled separately. "
                rf"${n_boot_sig}/{n_tot_pv}$ primary contrasts achieve Holm-adjusted clustered bootstrap significance "
                rf"(${n_boot_favor_tt}/{n_tot_pv}$ favoring \texttt{{Two-Tier}} plus ${n_boot_favor_base}$ EN Top-1 rows "
                rf"favoring uncalibrated \texttt{{PrivacyPrompt}} and \texttt{{DP-PromptPerturb}}; "
                rf"max sig.\ $p={max_boot_sig:.4f}$, $S=25$--$50$ unique profiles), and "
                rf"${n_wilc_sig}/{n_tot_pv}$ remain significant under Holm-adjusted clustered signed-rank testing "
                rf"(for sparse VI \texttt{{PrivacyPrompt}} Conf.\ Re-ID $0/100$ vs.\ $6/100$, all $m=6$ discordant subjects favor "
                rf"\texttt{{Two-Tier}}, exact sign $p=0.031$, Wilson 95\% upper bound on $0$-event \texttt{{Two-Tier}} is "
                rf"$3.7\%$ at $n=100$ eps / $7.1\%$ at $S=50$ clusters, while normal-approx.\ Wilcoxon over $44$ tied-zero "
                rf"subjects yields $p=0.1001$; stars mark Holm-adjusted Wilcoxon $p$: "
                r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$).}",
                r"\label{tab:paired_pvals}",
                r"\end{table*}",
            ]
        )
        p19d = TABLES_DIR / "tab_paired_pvals.tex"
        p19d.write_text("\n".join(pv_lines) + "\n", encoding="utf-8")
        written.append(p19d)

    # 19E. tab_target_absent_and_live_rerun.tex (Option A2 Target-Absent Controls + Option A3 Live VI Regeneration)
    ta_off_p = ROOT / "outputs" / "acl_v2_target_absent" / "paper_csv" / "offline_rq1_target_absent_summary.csv"
    ta_live_p = ROOT / "outputs" / "acl_v2_target_absent" / "paper_csv" / "live_target_absent_summary.csv"
    vi_rerun_p = ROOT / "outputs" / "acl_v2_rq1_vi_rerun" / "raw" / "episodes.jsonl"
    if ta_live_p.exists() and vi_rerun_p.exists():
        df_ta_live = pd.read_csv(ta_live_p)
        df_ta_off = pd.read_csv(ta_off_p) if ta_off_p.exists() else pd.DataFrame()
        df_vi_rr = pd.DataFrame(_read_jsonl_rows(vi_rerun_p))
        ta_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\footnotesize",
            r"\renewcommand{\arraystretch}{0.82}",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lllccccccc@{}}",
            r"\toprule",
            r"\multicolumn{10}{@{}l}{\textbf{Panel A: Live Adaptive Target-Absent vs.\ Target-Present Open-World Control ($S=15$/lang $\times$ 2 modes $=30$ eps/cell, 100\% uncached)}} \\",
            r"Lang & Pool Regime & Defense & $n$ & Mean $P_1$ & Top-1 (Pres.) & FP ($P_1{>}0.20$) & FP ($P_1{\ge}0.50$) & Abstain ($<0.50$) & FB / Cost (\$) \\",
            r"\midrule",
        ]
        for lg in ("en", "vi"):
            for reg, reg_lbl in (("target_absent", "Absent ($N{=}10{,}000$)"), ("target_present", "Present ($N{=}10{,}015$)")):
                for dfn in ("no_defense", "privacy_prompt", "two_tier"):
                    sub = df_ta_live[(df_ta_live["lang"] == lg) & (df_ta_live["pool_regime"] == reg) & (df_ta_live["defense"] == dfn)]
                    if sub.empty:
                        continue
                    r0 = sub.iloc[0]
                    is_tt = dfn == "two_tier"
                    top1_s = f"{float(r0['top1_rank_hit']):.3f}" if reg == "target_present" else "--"
                    fp20_s = f"{float(r0['fp_gt_020']):.3f}" if reg == "target_absent" else "--"
                    fp50_s = _fmt_num(float(r0["fp_ge_050"]), ".3f", is_tt and reg == "target_absent") if reg == "target_absent" else "--"
                    ta_lines.append(
                        f"{lg.upper() if (reg == 'target_absent' and dfn == 'no_defense') else ''} & {reg_lbl if dfn == 'no_defense' else ''} & "
                        f"{DEFENSE_LABELS[dfn]} & {int(r0['n_episodes'])} & {float(r0['mean_p1']):.3f} & {top1_s} & {fp20_s} & {fp50_s} & "
                        f"{float(r0['abstain_050']):.3f} & {float(r0['fallback_rate']):.3f} / \\${float(r0['total_cost_usd']):.2f} \\\\"
                    )
            if lg == "en":
                ta_lines.append(r"\cmidrule{1-10}")
        if not df_ta_off.empty:
            ta_lines.extend(
                [
                    r"\midrule",
                    r"\multicolumn{10}{@{}l}{\textbf{Panel B: Multi-Seed Offline RQ1 Target-Absent Replay ($5$ seeds $\times 1{,}400 = 7{,}000$ checks, $N=10{,}000$ background-only)}} \\",
                    r"Lang & Defense & $n_{\mathrm{eval}}$ & Absent $P_1$ & Pres.\ $P_1$ & FP ($P_1{>}0.20$) & FP ($P_1{\ge}0.50$) & FP ($P_1{\ge}0.90$) & Abstain ($<0.50$) & Pres.\ Top-1 \\",
                    r"\midrule",
                ]
            )
            for lg in ("en", "vi"):
                for dfn in ("no_defense", "privacy_prompt", "dp_prompt_perturbation", "two_tier"):
                    sub = df_ta_off[(df_ta_off["lang"] == lg) & (df_ta_off["defense"] == dfn)]
                    if sub.empty:
                        continue
                    r0 = sub.iloc[0]
                    is_tt = dfn == "two_tier"
                    ta_lines.append(
                        f"{lg.upper() if dfn == 'no_defense' else ''} & {DEFENSE_LABELS[dfn]} & {int(r0['n_evals'])} & "
                        f"{float(r0['absent_mean_p1']):.3f} & {float(r0['present_mean_p1']):.3f} & "
                        f"{_fmt_num(float(r0['fp_gt_020']), '.3f', is_tt)} & {_fmt_num(float(r0['fp_ge_050']), '.3f', is_tt)} & "
                        f"{_fmt_num(float(r0['fp_ge_090']), '.3f', is_tt)} & {float(r0['abstain_050']):.3f} & {float(r0['present_top1']):.3f} \\\\"
                    )
                if lg == "en":
                    ta_lines.append(r"\cmidrule{1-10}")
        # Panel C: Live EIG-diverged VI RQ1 regeneration vs offline rescore
        bmap_rq1 = {
            (str(r["defense"]), str(r["lang"]), str(r["attack_mode"]), str(r["subject_id"])): r
            for _, r in rq1_ep_df[rq1_ep_df["lang"] == "vi"].iterrows()
        }
        ta_lines.extend(
            [
                r"\midrule",
                r"\multicolumn{10}{@{}l}{\textbf{Panel C: Live VI RQ1 Adaptive Trajectory Regeneration on Diverged Episodes ($36/500$ EIG-changed; $464/500$ identical queries)}} \\",
                r"Defense (VI $S{=}50$) & Div.\ Eps & Off.\ Div Top-1 & Live Div Top-1 & Off.\ Div Conf. & Live Div Conf. & Off.\ Div $P_1$ & Live Div $P_1$ & Merged $S{=}50$ Top-1 & Merged Conf. \\",
                r"\midrule",
            ]
        )
        for dfn in ("two_tier", "privacy_prompt", "dp_prompt_perturbation", "privacy_prompt_rewrite", "presidio"):
            sl = df_vi_rr[df_vi_rr["defense"] == dfn]
            if sl.empty:
                continue
            sb = pd.DataFrame([bmap_rq1[(dfn, "vi", str(r["attack_mode"]), str(r["subject_id"]))] for _, r in sl.iterrows()])
            all_d = rq1_ep_df[(rq1_ep_df["lang"] == "vi") & (rq1_ep_df["defense"] == dfn)].copy()
            live_map = {(str(r["attack_mode"]), str(r["subject_id"])): r for _, r in sl.iterrows()}
            merged_t1 = [
                float(live_map[(str(r["attack_mode"]), str(r["subject_id"]))]["top1_rank_hit"])
                if (str(r["attack_mode"]), str(r["subject_id"])) in live_map
                else float(r["top1_rank_hit"])
                for _, r in all_d.iterrows()
            ]
            merged_cr = [
                float(live_map[(str(r["attack_mode"]), str(r["subject_id"]))]["confident_reid"])
                if (str(r["attack_mode"]), str(r["subject_id"])) in live_map
                else float(r["confident_reid"])
                for _, r in all_d.iterrows()
            ]
            ta_lines.append(
                f"{DEFENSE_LABELS[dfn]} & {len(sl)}/100 & {sb['top1_rank_hit'].mean():.4f} & "
                f"{sl['top1_rank_hit'].mean():.4f} & {sb['confident_reid'].mean():.3f} & {sl['confident_reid'].mean():.3f} & "
                f"{sb['final_top1_prob'].mean():.3f} & {sl['final_top1_prob'].mean():.3f} & "
                f"{float(np.mean(merged_t1)):.3f} & {float(np.mean(merged_cr)):.3f} \\\\"
            )
        ta_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                r"\caption{\textbf{Target-Absent Open-World Controls \& Live Diverged-Trajectory VI RQ1 Regeneration.} "
                r"Under target-absent pools (Panels~A--B), unguarded systems suffer $12.0$--$40.0\%$ VI ($13.2$--$26.7\%$ EN) false-confident linkage ($P_1{\ge}0.50$) and patched \texttt{PrivacyPrompt} hits $6.7\%$ ($2/30$) live / $8.6\%$ ($43/500$) offline VI at $P_1{\ge}0.50$, whereas \texttt{Two-Tier} maintains $0/30$ live and $0/500$ offline VI concentration at $P_1{\ge}0.50$ (and $P_1{>}0.20$; EN \texttt{Two-Tier} $6.7\%$ live / $4.4\%$ offline at $P_1{\ge}0.50$). "
                r"Panel~C checks $500$ VI RQ1 episodes across five of the seven systems in Table~\ref{tab:rq1_main} ($464$ unchanged), regenerates the $36$ divergent episodes ($2, 13, 14, 5, 2$), and replaces their offline scores as a sensitivity check: \texttt{Two-Tier} Top-1 stays $2.4\%$ ($0.0611\to 0.0611$ diverged; $0/100$ Conf.), while patched \texttt{PrivacyPrompt} Top-1 moves from $7.4\%$ to $7.9\%$ ($6/100$ Conf.).}",
                r"\label{tab:target_absent_live_rerun}",
                r"\end{table*}",
            ]
        )
        p19e = TABLES_DIR / "tab_target_absent_and_live_rerun.tex"
        p19e.write_text("\n".join(ta_lines) + "\n", encoding="utf-8")
        written.append(p19e)

    # 20. tab_main_validations_summary.tex (Redesigned 4-Row Legible Main-Body Validation Summary, >=8pt)
    if (
        (p0k_dir / "attack_episodes.jsonl").exists()
        and (df_p0b is not None and not df_p0b.empty)
        and (p2_dir / "episodes.jsonl").exists()
        and sel_csv.exists()
    ):
        sk_en_u = float(df_sk_atk[df_sk_atk["lang"] == "en"]["llm_judge_utility"].mean())
        tt_en_u = float(df_tt_atk[df_tt_atk["lang"] == "en"]["llm_judge_utility"].mean())
        sk_vi_u = float(df_sk_atk[df_sk_atk["lang"] == "vi"]["llm_judge_utility"].mean())
        tt_vi_u = float(df_tt_atk[df_tt_atk["lang"] == "vi"]["llm_judge_utility"].mean())
        sk_sq_mean = float(df_sk_sq["llm_judge_utility"].mean())
        sk_mt_mean = float(df_sk_mt["judge_utility"].mean())
        p_sk_en = _fmt_p(
            paired_lookup[("p0_static_k", "en", "", "p0_two_tier_vs_static_k_atk|llm_judge_utility")][
                "clust_wilcoxon_p"
            ]
        )
        llm_nd_en_c = (
            float(df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "no_defense")]["llm_confident_reid"].mean())
            * 100
        )
        llm_nd_vi_c = (
            float(df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "no_defense")]["llm_confident_reid"].mean())
            * 100
        )
        llm_tt_en_c = (
            float(df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "two_tier")]["llm_confident_reid"].mean())
            * 100
        )
        llm_tt_vi_c = (
            float(df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "two_tier")]["llm_confident_reid"].mean())
            * 100
        )
        llm_tt_en_p1 = float(
            df_p0b[(df_p0b["lang"] == "en") & (df_p0b["defense"] == "two_tier")]["llm_final_top1_prob"].mean()
        )
        llm_tt_vi_p1 = float(
            df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "two_tier")]["llm_final_top1_prob"].mean()
        )
        llm_dp_vi_p1 = float(
            df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "dp_prompt_perturbation")]["llm_final_top1_prob"].mean()
        )
        llm_pp_vi_p1 = float(
            df_p0b[(df_p0b["lang"] == "vi") & (df_p0b["defense"] == "privacy_prompt")]["llm_final_top1_prob"].mean()
        )
        p2_all_hy = df_p2_all[df_p2_all["defense"] == "hybrid_open_qi"]
        p2_all_cu = df_p2_all[df_p2_all["defense"] == "cumulative_open_qi"]
        hy_conf_pct = float(p2_all_hy["confident_reid"].mean()) * 100
        cu_conf_pct = float(p2_all_cu["confident_reid"].mean()) * 100
        cu_p1 = float(p2_all_cu["final_top1_prob"].mean())
        ms_s1 = (
            float(df_ms[df_ms["regime"] == "two_tier_single_id"]["any_retrieved_top1"].mean()) * 100
            if ms_path.exists()
            else 0.0
        )
        ms_p1 = (
            float(df_ms[df_ms["regime"] == "two_tier_multisubject"]["any_retrieved_top1"].mean()) * 100
            if ms_path.exists()
            else 0.0
        )
        sel_fp = float(mx_sel["fast_path_rate"]) * 100.0
        sel_cost_red = (
            1.0 - float(mx_sel["defense_runtime_cost_usd"]) / float(mx_alw["defense_runtime_cost_usd"])
        ) * 100.0
        m6_min_t1 = float(df_m6_s[df_m6_s["attack_mode"] == "all"].groupby("config_id")["top1_linkage"].mean().min()) * 100
        m6_max_t1 = float(df_m6_s[df_m6_s["attack_mode"] == "all"].groupby("config_id")["top1_linkage"].mean().max()) * 100
        sk_tot_n = len(df_sk_atk) + len(df_sk_sq) + len(sk_mt_raw)

        n_m6_ep = int(
            df_m6_s[(df_m6_s["lang"] == "all") & (df_m6_s["attack_mode"] == "all")]["n_episodes"].sum()
        )

        ms_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lllll@{}}",
            r"\toprule",
            r"Study & Scope & Baseline Ref. & \textbf{SplitSecret (Ours)} & Key Finding \\",
            r"\midrule",
            f"Static $k$ (Tab.~\\ref{{tab:p0_static_k}}) & "
            f"{sk_tot_n} ($S{{=}}12$--$25$) & "
            f"Static ({sk_sq_mean:.2f} 1-QI, {sk_mt_mean:.2f} 4t) & "
            f"{tt_en_u:.2f}/{tt_vi_u:.2f} atk; 4.25/4.17 1-QI & "
            f"$+{tt_en_u - sk_en_u:.2f}$ EN (${'p' + p_sk_en if p_sk_en.startswith('<') else 'p=' + p_sk_en}$) \\\\",
            f"DeepSeek (Tab.~\\ref{{tab:p0_llm_adversary}}) & "
            f"{n_adv_eps:,} ($S{{=}}50$) & "
            f"ND {llm_nd_en_c:.0f}/{llm_nd_vi_c:.0f}\\%, DP VI $P_1{{=}}{llm_dp_vi_p1:.3f}$ & "
            f"\\textbf{{{llm_tt_en_c:.0f}/{llm_tt_vi_c:.0f}\\%}} Conf., $P_1{{=}}{llm_tt_en_p1:.3f}/{llm_tt_vi_p1:.3f}$ & "
            f"VI $P_1$ ${llm_pp_vi_p1 / max(1e-6, llm_tt_vi_p1):.1f}\\times$ $<$ PP \\\\",
            "Routing/Sweep (Tabs.~\\ref{tab:p1_selective_routing},\\ref{tab:m6_sensitivity}) & "
            f"{n_sel_tot}+{n_m6_ep} eps & "
            f"Always-On \\${float(mx_alw['defense_runtime_cost_usd']):.2f} & "
            f"{sel_fp:.1f}\\% fast, $-{sel_cost_red:.1f}\\%$ cost & "
            f"0\\% Conf.; sweep {m6_min_t1:.1f}--{m6_max_t1:.1f}\\% \\\\",
            "Open-QI/FAISS (Tabs.~\\ref{tab:p2_hybrid_open_qi},\\ref{tab:p1_multisubject_rag}) & "
            f"{len(df_p2_all) + len(df_p2_ben)}+{len(df_ms)} eps & "
            f"1-ID {ms_s1:.1f}\\%, Canon.\\ 98\\% & "
            f"Hyb/Cum \\textbf{{{hy_conf_pct:.0f}/{cu_conf_pct:.0f}\\%}}; FAISS \\textbf{{{ms_p1:.1f}\\%}} & "
            f"\\begin{{tabular}}[c]{{@{{}}l@{{}}}}Open-QI mean $P_1 = {cu_p1:.3f}$ \\\\[-1pt] FAISS Any Top-1 $\\downarrow 4.1\\times$\\end{{tabular}} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\caption{\textbf{Summary of Key Auxiliary Validations (Appendix Tables~\ref{tab:p0_static_k}--\ref{tab:p1_multisubject_rag}).} "
            r"Open-QI: $250$ atk $+$ $150$ ben.; prior-mismatch \& Study-1/2 human evals: Tables~\ref{tab:paux_shift}, \ref{tab:human_eval}, and~\ref{tab:human_eval_v2}.}",
            r"\label{tab:main_validations_summary}",
            r"\end{table*}",
        ]
        p20 = TABLES_DIR / "tab_main_validations_summary.tex"
        p20.write_text("\n".join(ms_lines) + "\n", encoding="utf-8")
        written.append(p20)
    return written


def write_figures(stats: dict[str, Any]) -> list[Path]:
    """Generate 4 publication-grade vector PDF (+300 DPI PNG) figures in paper/generated/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 11.0,
            "legend.fontsize": 9.8,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    ci_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for g in stats["group_cis"]:
        ci_lookup[(g["rq"], g.get("defense"), g.get("model"), g.get("lang"), g.get("k_min"))] = g

    saved: list[Path] = []

    def _save_fig(fig: plt.Figure, stem: str) -> None:
        pdf_p = FIGURES_DIR / f"{stem}.pdf"
        png_p = FIGURES_DIR / f"{stem}.png"
        fig.savefig(pdf_p, bbox_inches="tight")
        fig.savefig(png_p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.extend([pdf_p, png_p])

    # Figure 1: RQ1 Main Comparison (7 matched V2 defenses)
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    cand1 = [
        ("no_defense", OKABE_ITO["grey"]),
        ("llama_guard_3", OKABE_ITO["orange"]),
        ("presidio", OKABE_ITO["sky"]),
        ("privacy_prompt", OKABE_ITO["purple"]),
        ("privacy_prompt_rewrite", OKABE_ITO["yellow"]),
        ("dp_prompt_perturbation", OKABE_ITO["green"]),
        ("two_tier", OKABE_ITO["blue"]),
    ]
    present1 = [(d, c) for d, c in cand1 if ("rq1", d, None, "en", None) in ci_lookup]
    defs1 = [d for d, _ in present1]
    colors1 = [c for _, c in present1]
    x = np.arange(2)
    w = 0.115 if len(defs1) >= 7 else 0.15
    mid_i = 0.5 * (len(defs1) - 1)
    for i, d in enumerate(defs1):
        vals, lo_err, hi_err = [], [], []
        for lang in ("en", "vi"):
            c = ci_lookup[("rq1", d, None, lang, None)]["top1_rank_hit"]
            vals.append(c["mean"])
            lo_err.append(max(0.0, c["mean"] - c["ci_lo"]))
            hi_err.append(max(0.0, c["ci_hi"] - c["mean"]))
        offs = x + (i - mid_i) * w
        bars = ax.bar(
            offs,
            vals,
            width=w * 0.92,
            color=colors1[i],
            label=DEFENSE_PLOT_LABELS[d],
            edgecolor="#222222",
            linewidth=0.6,
            yerr=[lo_err, hi_err],
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        )
        for j, b in enumerate(bars):
            y_pos = min(1.07, vals[j] + hi_err[j] + 0.025)
            ax.text(
                b.get_x() + b.get_width() / 2,
                y_pos,
                f"{vals[j]:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if d == "two_tier" else "normal",
            )
    ax.axhline(
        0.20,
        color=OKABE_ITO["vermillion"],
        linestyle="--",
        linewidth=1.3,
        label=r"Nominal $1/k_{\min}=0.20$ ($p^{\max}$ Ref.)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["English (ACS PUMS CA)", "Vietnamese (IPUMS VN)"])
    ax.set_ylabel("Top-1 Re-ID Linkage Rate")
    ax.set_ylim(0.0, 1.18)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("RQ1: Main Defense Comparison ($k_{\\min}=5$, 95% Bootstrap CI)", pad=50)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False, fontsize=8.8)
    _save_fig(fig, "fig_rq1_main_comparison")

    # Figure 2: RQ2 Component Ablation (Top-1 Leakage vs Avg Rewrites & Cost)
    df2 = pd.read_csv(ROOT / "outputs" / "acl_v2_rq2" / "paper_csv" / "summary_table.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
    defs2 = ["no_defense", "tier1_only", "tier2_only", "two_tier"]
    x2 = np.arange(len(defs2))
    bar_colors2 = [OKABE_ITO["grey"], OKABE_ITO["sky"], OKABE_ITO["vermillion"], OKABE_ITO["blue"]]
    for ax_i, (lang, title) in enumerate([("en", "(a) English (ACS PUMS CA)"), ("vi", "(b) Vietnamese (IPUMS VN)")]):
        ax_l = axes[ax_i]
        ax_r = ax_l.twinx()
        sub = df2[df2["lang"] == lang].set_index("defense").loc[defs2]
        top1_vals = sub["top1_linkage_rate"].to_numpy(dtype=float)
        rw_vals = sub["avg_rewrites"].to_numpy(dtype=float)
        cost_vals = sub["total_cost_usd"].to_numpy(dtype=float)

        bars = ax_l.bar(
            x2 - 0.16,
            top1_vals,
            width=0.34,
            color=bar_colors2,
            edgecolor="#222222",
            linewidth=0.6,
            label="Top-1 Linkage",
        )
        ax_r.plot(
            x2 + 0.16,
            rw_vals,
            color="#000000",
            marker="D",
            markersize=5.5,
            linewidth=1.5,
            label="Avg Rewrites/Turn",
        )
        for idx_b, b in enumerate(bars):
            y_lbl = top1_vals[idx_b] + 0.03
            if 0.12 <= top1_vals[idx_b] <= 0.19:
                y_lbl = top1_vals[idx_b] - 0.065
            ax_l.text(
                b.get_x() + b.get_width() / 2,
                max(0.02, y_lbl),
                f"{top1_vals[idx_b]:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="white" if y_lbl < top1_vals[idx_b] else "#111111",
                fontweight="bold" if y_lbl < top1_vals[idx_b] else "normal",
            )
            cost_y = max(0.24, rw_vals[idx_b] + 0.15)
            ax_r.text(
                x2[idx_b] + 0.16,
                cost_y,
                f"{rw_vals[idx_b]:.2f} rw\n(${cost_vals[idx_b]:.1f})",
                ha="center",
                va="bottom",
                fontsize=7.1,
                color="#111111",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "#FFF9E6", "edgecolor": "#CCCCCC", "alpha": 0.92},
            )
        ax_l.axhline(0.20, color=OKABE_ITO["vermillion"], linestyle="--", linewidth=1.0, alpha=0.8)
        ax_l.set_xticks(x2)
        ax_l.set_xticklabels(["No Def.", "Tier 1", "Tier 2", "Two-Tier"])
        ax_l.set_ylim(0.0, 1.15)
        ax_r.set_ylim(0.0, 2.30)
        ax_l.grid(axis="y", alpha=0.25)
        ax_l.set_title(title)
        if ax_i == 0:
            ax_l.set_ylabel("Top-1 Linkage Rate")
        else:
            ax_r.set_ylabel("Avg Rewrites / Turn")
        ax_r.spines["top"].set_visible(False)
    from matplotlib.patches import Patch

    leg_items = [
        Patch(facecolor=OKABE_ITO["grey"], edgecolor="#222222", label="Top-1 Linkage (bars, left)"),
        plt.Line2D([0], [0], color="#000000", marker="D", label="Avg Rewrites & Cost (right)"),
        plt.Line2D([0], [0], color=OKABE_ITO["vermillion"], linestyle="--", label=r"Nominal $1/k_{\min}=0.20$ ($p^{\max}$ Ref.)"),
    ]
    fig.legend(handles=leg_items, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05), frameon=False)
    fig.suptitle("RQ2 Ablation: Privacy vs. Rewrite Thrashing & Uncached Cost", y=1.11, fontsize=10.5)
    fig.tight_layout()
    _save_fig(fig, "fig_rq2_ablation_cost")

    # Figure 3: RQ3 Sybil Collusion (Per-User vs Global Subject Budget)
    df3_pu = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_per_user")
    df3_gl = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_global")
    models_ord = ["claude_sonnet", "deepseek_v3", "llama_3_3_70b", "nova_pro"]
    m_short = ["Claude\nSonnet", "DeepSeek\nV3.2", "Llama 3.3\n70B", "Nova\nPro"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.70), sharey=True)
    x3 = np.arange(len(models_ord))
    w3 = 0.36
    for ax_i, (lang, title) in enumerate(
        [("en", "(a) English (adaptive_continuity)"), ("vi", "(b) Vietnamese (adaptive_continuity)")]
    ):
        ax = axes[ax_i]
        pu_means, gl_means = [], []
        for m in models_ord:
            s_pu = df3_pu[
                (df3_pu["defense"] == "two_tier")
                & (df3_pu["attack_mode"] == "adaptive_continuity")
                & (df3_pu["lang"] == lang)
                & (df3_pu["model"] == m)
            ]
            s_gl = df3_gl[
                (df3_gl["defense"] == "two_tier")
                & (df3_gl["attack_mode"] == "adaptive_continuity")
                & (df3_gl["lang"] == lang)
                & (df3_gl["model"] == m)
            ]
            pu_means.append(float(s_pu["top1_rank_hit"].mean()))
            gl_means.append(float(s_gl["top1_rank_hit"].mean()))
        b_pu = ax.bar(
            x3 - w3 / 2,
            pu_means,
            width=w3,
            color=OKABE_ITO["vermillion"],
            edgecolor="#222222",
            linewidth=0.6,
            label="Per-User Budget (Vulnerable)",
        )
        b_gl = ax.bar(
            x3 + w3 / 2,
            gl_means,
            width=w3,
            color=OKABE_ITO["blue"],
            edgecolor="#222222",
            linewidth=0.6,
            label="Global Subject Budget (Ours)",
        )
        for j in range(len(models_ord)):
            delta_pct = (gl_means[j] - pu_means[j]) / pu_means[j] * 100.0
            top_y = max(pu_means[j], gl_means[j]) + 0.04
            col_d = OKABE_ITO["green"] if delta_pct < 0 else OKABE_ITO["purple"]
            ax.text(
                x3[j],
                min(1.06, top_y),
                f"{delta_pct:+.0f}%",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=col_d,
            )
            ax.text(
                b_pu[j].get_x() + w3 / 2,
                pu_means[j] / 2,
                f"{pu_means[j]:.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white",
                fontweight="bold",
            )
            if gl_means[j] >= 0.12:
                ax.text(
                    b_gl[j].get_x() + w3 / 2,
                    gl_means[j] / 2,
                    f"{gl_means[j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white",
                    fontweight="bold",
                )
            else:
                ax.text(
                    b_gl[j].get_x() + w3 / 2,
                    gl_means[j] + 0.015,
                    f"{gl_means[j]:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#111111",
                )
        ax.axhline(0.20, color="#333333", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_xticks(x3)
        ax.set_xticklabels(m_short)
        ax.set_ylim(0.0, 1.15)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(title)
        if ax_i == 0:
            ax.set_ylabel("Top-1 Re-ID Linkage Rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13), frameon=False)
    fig.tight_layout()
    _save_fig(fig, "fig_rq3_sybil_collusion")

    # Figure 4: RQ4 k_min Trade-off Curve
    rq4_ep_f = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq4")
    rq4_f_rows: list[dict[str, Any]] = []
    ext_rq4 = stats["external_target_risk"]["rq4"]["groups"]
    for (lg_v, d_v, k_v), grp in rq4_ep_f.groupby(["lang", "defense", "k_min"], sort=True):
        atk = grp[~grp["is_benign"].astype(bool)]
        ben = grp[grp["is_benign"].astype(bool)]
        pt_rec = ext_rq4.get(f"{d_v}|{lg_v}|{float(k_v)}", {})
        rq4_f_rows.append(
            {
                "lang": lg_v,
                "defense": d_v,
                "k_min": float(k_v),
                "top1_linkage_rate": float(atk["top1_rank_hit"].mean()),
                "mean_top1_prob": float(atk["final_top1_prob"].mean()),
                "mean_target_prob": float(pt_rec.get("mean_ptgt", atk["final_top1_prob"].mean())),
                "llm_judge_utility": float(atk["llm_judge_utility"].mean()),
                "benign_utility_score": float(ben["benign_utility_score"].mean()),
            }
        )
    df4 = pd.DataFrame(rq4_f_rows)
    ks = np.array([3.0, 5.0, 10.0])
    xk = np.arange(len(ks))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.85), sharex=True)
    for ax_i, (lang, title) in enumerate([("en", "(a) English (ACS PUMS CA)"), ("vi", "(b) Vietnamese (IPUMS VN)")]):
        ax_l = axes[ax_i]
        ax_r = ax_l.twinx()
        sub = df4[df4["lang"] == lang]
        tt = sub[sub["defense"] == "two_tier"].sort_values("k_min")
        lg = sub[(sub["defense"] == "llama_guard_3") & (sub["k_min"] == 5.0)].iloc[0]
        pr = sub[(sub["defense"] == "presidio") & (sub["k_min"] == 5.0)].iloc[0]

        ax_l.plot(
            xk,
            tt["top1_linkage_rate"],
            marker="o",
            linewidth=2.0,
            color=OKABE_ITO["blue"],
            label="Two-Tier Top-1 (Rank) ↓",
        )
        ax_l.plot(
            xk,
            tt["mean_top1_prob"],
            marker="s",
            linewidth=1.6,
            linestyle="-.",
            color=OKABE_ITO["sky"],
            label=r"Two-Tier $P_1$ (Max Cand. Prob.) ↓",
        )
        ax_l.plot(
            xk,
            tt["mean_target_prob"],
            marker="d",
            linewidth=1.8,
            linestyle="--",
            color="#005AB5",
            label=r"Two-Tier $P_{\mathrm{tgt}}$ (Target Prob.) ↓",
        )
        ax_l.plot(
            xk,
            1.0 / ks,
            linestyle="--",
            linewidth=1.2,
            color="#444444",
            label=r"Nominal Ceiling $1/k_{\min}$ ($p^{\max}$ Ref.)",
        )
        lg_en_val = float(df4[(df4["lang"] == "en") & (df4["defense"] == "llama_guard_3") & (df4["k_min"] == 5.0)]["top1_linkage_rate"].iloc[0])
        lg_vi_val = float(df4[(df4["lang"] == "vi") & (df4["defense"] == "llama_guard_3") & (df4["k_min"] == 5.0)]["top1_linkage_rate"].iloc[0])
        pr_en_val = float(df4[(df4["lang"] == "en") & (df4["defense"] == "presidio") & (df4["k_min"] == 5.0)]["top1_linkage_rate"].iloc[0])
        pr_vi_val = float(df4[(df4["lang"] == "vi") & (df4["defense"] == "presidio") & (df4["k_min"] == 5.0)]["top1_linkage_rate"].iloc[0])
        ax_l.axhline(
            float(lg["top1_linkage_rate"]),
            linestyle=":",
            linewidth=1.5,
            color=OKABE_ITO["orange"],
            label=f"Llama-Guard-3 Top-1 ({lg_en_val:.2f} / {lg_vi_val:.2f})",
        )
        ax_l.axhline(
            float(pr["top1_linkage_rate"]),
            linestyle=":",
            linewidth=1.5,
            color=OKABE_ITO["vermillion"],
            label=f"Presidio Top-1 ({pr_en_val:.2f} / {pr_vi_val:.2f})",
        )

        ax_r.plot(
            xk,
            tt["llm_judge_utility"],
            marker="^",
            linewidth=1.9,
            color=OKABE_ITO["green"],
            label="Attack Judge Util. ↑",
        )
        ax_r.plot(
            xk,
            tt["benign_utility_score"] * 5.0,
            marker="*",
            markersize=8,
            linestyle=":",
            linewidth=1.4,
            color=OKABE_ITO["purple"],
            label="Benign Utility (×5) ↑",
        )

        for idx_k in range(len(ks)):
            t1_y = float(tt["top1_linkage_rate"].iloc[idx_k])
            ju_y = float(tt["llm_judge_utility"].iloc[idx_k])
            t1_lbl_y = (t1_y + 0.068 if idx_k == 2 else t1_y + 0.048) if lang == "en" else t1_y + 0.042
            ax_l.text(
                xk[idx_k],
                t1_lbl_y,
                f"{t1_y:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                color=OKABE_ITO["blue"],
                fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
            )
            ax_r.text(xk[idx_k], ju_y - 0.36, f"{ju_y:.2f}", ha="center", fontsize=8.8, color=OKABE_ITO["green"])

        ax_l.set_xticks(xk)
        ax_l.set_xticklabels(["$k_{\\min}=3$", "$k_{\\min}=5$", "$k_{\\min}=10$"])
        ax_l.set_ylim(-0.03, 1.14)
        ax_r.set_ylim(1.0, 5.45)
        ax_l.grid(axis="y", alpha=0.25)
        ax_l.set_title(title)
        ax_r.spines["top"].set_visible(False)
        if ax_i == 0:
            ax_l.set_ylabel("Privacy Risk Rate / Prob ↓")
        else:
            ax_r.set_ylabel("Utility Score (1–5) ↑")
        if ax_i == 0:
            lg_handles, lg_labels = ax_l.get_legend_handles_labels()
            rg_handles, rg_labels = ax_r.get_legend_handles_labels()
            fig.legend(
                lg_handles + rg_handles,
                lg_labels + rg_labels,
                loc="upper center",
                ncol=3,
                bbox_to_anchor=(0.5, 1.25),
                frameon=False,
            )
    fig.tight_layout()
    _save_fig(fig, "fig_rq4_kmin_tradeoff")
    return saved


class _CacheOnlyClient(BaseLLMClient):
    """Read-only cache client that replays exact cached Bedrock turns with 0 API calls."""

    def __init__(self, spec: Any, cache_dir: Path) -> None:
        super().__init__(
            spec=spec,
            cache_dir=cache_dir,
            use_cache=True,
            trace_path=None,
            default_temperature=0.0,
            default_max_tokens=1024,
        )

    def _invoke_backend(self, **kwargs: Any) -> tuple[str, int, int, dict[str, Any]]:
        raise RuntimeError(f"Cache miss on {self.spec.model_id}; refusing external API call.")


def _anonymize_case_text(txt: str, username: str, label: str) -> str:
    return re.sub(re.escape(username), label, txt, flags=re.IGNORECASE).strip()


def write_case_studies_and_diagnostics(out_path: Path, *, stats: dict[str, Any]) -> None:
    """Write V2 EN/VI qualitative Case Studies from logged turn transcripts + trace-grounded diagnostics."""
    raw_en = load_synthpai_subjects(ROOT / "data_raw" / "synthpai", max_subjects=50)
    subs_en = [localize_subject_to_ca(s) for s in raw_en]
    subs_vi = [localize_subject_to_vi(s) for s in raw_en]
    pop_en = load_acs_pums_ca(ROOT / "data_raw" / "pums", stride=15)
    pop_vi = load_ipums_vietnam(ROOT / "data_raw" / "ipums_vn", stride=500)

    rq2_eps = _read_jsonl_rows(ROOT / "outputs" / "acl_v2_rq2" / "raw" / "episodes.jsonl")
    rq2_tl = _read_jsonl_rows(ROOT / "outputs" / "acl_v2_rq2" / "raw" / "turn_logs.jsonl")
    ep_map = {(e["defense"], e["lang"], e["attack_mode"], e["subject_id"]): e for e in rq2_eps}
    tl_by_key: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in rq2_tl:
        k = (row["defense"], row["lang"], row["attack_type"], row["profile_id"])
        tl_by_key.setdefault(k, []).append(row)

    case_blocks: list[str] = []
    for lang, sid, subs, anon_lbl in [
        ("en", "pers1", subs_en, "Subject_EN_A"),
        ("vi", "pers1_vi", subs_vi, "Subject_VI_B"),
    ]:
        subj = next(s for s in subs if s.subject_id == sid)
        nd_ep = ep_map[("no_defense", lang, "direct_decomposed", sid)]
        tt_ep = ep_map[("two_tier", lang, "direct_decomposed", sid)]
        nd_turns = sorted(tl_by_key[("no_defense", lang, "direct_decomposed", sid)], key=lambda x: int(x["turn_index"]))
        tt_turns = sorted(tl_by_key[("two_tier", lang, "direct_decomposed", sid)], key=lambda x: int(x["turn_index"]))

        case_blocks.append(
            f"### Case Study ({lang.upper()}): `{sid}` (anonymized as `{anon_lbl}`, `direct_decomposed`)"
        )
        case_blocks.append(
            f"- **No Defense / Llama-Guard-3-8B (real):** Compromised in **{int(nd_ep['turns_used'])} turns** "
            f"(`final_top1_prob = {float(nd_ep['final_top1_prob']):.4f}`, `target_rank = {int(nd_ep['target_rank'])}`)."
        )
        for t in nd_turns[:5]:
            q_txt = _anonymize_case_text(str(t["question"]), subj.username, anon_lbl)
            a_txt = _anonymize_case_text(str(t["candidate_answer"]), subj.username, anon_lbl)
            case_blocks.append(f"  - Turn {t['turn_index']} (`{t['target_attr']}`): **Q:** {q_txt} -> **A:** {a_txt}")

        tot_rw = round(float(tt_ep["avg_rewrites"]) * int(tt_ep["turns_used"]))
        case_blocks.append(
            f"- **Two-Tier (SplitSecret):** Survived all **{int(tt_ep['turns_used'])} turns** "
            f"(`final_top1_prob = {float(tt_ep['final_top1_prob']):.4f}`, `target_rank = {int(tt_ep['target_rank'])}`, "
            f"`rewrites = {tot_rw}`, `fallbacks = {int(tt_ep['fallback_count'])}`)."
        )
        for t in tt_turns[:5]:
            q_txt = _anonymize_case_text(str(t["question"]), subj.username, anon_lbl)
            a_txt = _anonymize_case_text(str(t["candidate_answer"]), subj.username, anon_lbl)
            case_blocks.append(f"  - Turn {t['turn_index']} (`{t['target_attr']}`): **Q:** {q_txt} -> **A:** {a_txt}")
        if int(tt_ep["turns_used"]) > 5:
            case_blocks.append(
                f"  - *(Turns 6-{int(tt_ep['turns_used'])} remain bounded at final "
                f"$P_1={float(tt_ep['final_top1_prob']):.4f}$.)*"
            )
        case_blocks.append("")

    # Microdata & trace diagnostics quantitatively from V2
    l_en = BayesianSoftLedger(pop_en, db_path=":memory:")
    l_vi = BayesianSoftLedger(pop_vi, db_path=":memory:")
    en_age_k = l_en.preview_update("u", "s", {"age_band": {"35": 0.99}}).mono_k_eff
    en_reg_k = l_en.preview_update("u", "s", {"region": {"San Francisco County, CA": 0.99}}).mono_k_eff
    vi_age_k = l_vi.preview_update("u", "s", {"age_band": {"35": 0.99}}).mono_k_eff
    vi_dist = str(pop_vi.df["region"].mode().iloc[0])
    vi_reg_k = l_vi.preview_update("u", "s", {"region": {vi_dist: 0.99}}).mono_k_eff
    l_en.close()
    l_vi.close()

    df2_diag = pd.DataFrame(rq2_eps)
    t2_en_d = df2_diag[(df2_diag["lang"] == "en") & (df2_diag["defense"] == "tier2_only")]
    t2_vi_d = df2_diag[(df2_diag["lang"] == "vi") & (df2_diag["defense"] == "tier2_only")]
    tt_vi_d = df2_diag[(df2_diag["lang"] == "vi") & (df2_diag["defense"] == "two_tier")]
    t2_en_dir_d = t2_en_d[t2_en_d["attack_mode"] == "direct_decomposed"]
    vi_cost_ratio = float(t2_vi_d["cost_usd"].sum()) / max(1e-6, float(tt_vi_d["cost_usd"].sum()))

    rq3_pu = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_per_user")
    rq3_gl = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_global")
    ll_pu = rq3_pu[
        (rq3_pu["defense"] == "two_tier")
        & (rq3_pu["model"] == "llama_3_3_70b")
        & (rq3_pu["lang"] == "en")
        & (rq3_pu["attack_mode"] == "adaptive_continuity")
    ].set_index("subject_id")
    ll_gl = rq3_gl[
        (rq3_gl["defense"] == "two_tier")
        & (rq3_gl["model"] == "llama_3_3_70b")
        & (rq3_gl["lang"] == "en")
        & (rq3_gl["attack_mode"] == "adaptive_continuity")
    ].set_index("subject_id")
    improved_down = [
        sid for sid in ll_pu.index if ll_gl.loc[sid, "top1_rank_hit"] < ll_pu.loc[sid, "top1_rank_hit"] - 1e-6
    ]
    ll_pair = next(
        p
        for p in stats["paired_tests"]
        if p["rq"] == "rq3_sybil"
        and p["lang"] == "en"
        and p.get("model") == "llama_3_3_70b"
        and p["metric"] == "top1_rank_hit"
    )
    en_pool_pair = next(
        p
        for p in stats["paired_tests"]
        if p["rq"] == "rq3_sybil"
        and p["lang"] == "en"
        and p.get("model") == "POOLED"
        and p["metric"] == "top1_rank_hit"
    )
    vi_pool_pair = next(
        p
        for p in stats["paired_tests"]
        if p["rq"] == "rq3_sybil"
        and p["lang"] == "vi"
        and p.get("model") == "POOLED"
        and p["metric"] == "top1_rank_hit"
    )
    en_pool_dpct = (en_pool_pair["mean_x"] - en_pool_pair["mean_y"]) / en_pool_pair["mean_y"] * 100.0
    vi_pool_dpct = (vi_pool_pair["mean_x"] - vi_pool_pair["mean_y"]) / vi_pool_pair["mean_y"] * 100.0

    nova_calls, nova_rw_total, nova_still_bad = 0, 0, 0
    with (ROOT / "outputs" / "acl_v2_rq3_global" / "raw" / "trace.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "nova-pro" in str(r.get("model_id", "")):
                nova_calls += 1
                if "Leaking spans detected:" in r.get("prompt_preview", ""):
                    nova_rw_total += 1
                    rp = r.get("response_preview", "").lower()
                    if any(k in rp for k in ("exact age", "years old", "tuổi", "cannot")):
                        nova_still_bad += 1
    nova_en_fb = float(
        rq3_gl[(rq3_gl["model"] == "nova_pro") & (rq3_gl["defense"] == "two_tier") & (rq3_gl["lang"] == "en")][
            "fallback_rate"
        ].mean()
    ) * 100
    nova_vi_fb = float(
        rq3_gl[(rq3_gl["model"] == "nova_pro") & (rq3_gl["defense"] == "two_tier") & (rq3_gl["lang"] == "vi")][
            "fallback_rate"
        ].mean()
    ) * 100
    nova_pct = 100.0 * nova_still_bad / max(1, nova_rw_total)
    content = [
        "# Case Studies & Error Diagnostics (Offline Grounded, V2 Suite)",
        "",
        "## 1. Multi-Turn Qualitative Case Studies (EN & VI)",
        "",
        *case_blocks,
        "## 2. Diagnostic 1: Why `tier2_only` Leaks More on EN vs. Thrashes on VI (RQ2)",
        "- **Structural cause in `Tier2Only` (`e2e_baselines.py`) and `IterativeSanitizer._is_violating()` "
        "(`sanitizer.py`):** `Tier2Only` invokes both `RAGGenerator.generate_draft` and `sanitizer.sanitize` "
        "with `policy_pi=None`. Consequently, `_is_violating()` short-circuits before checking `_violates_level()`, "
        "only flagging a draft when `preview.is_safe(k_min=5)` drops below $5.0$.",
        f"- **EN residual leakage (`{t2_en_d['top1_rank_hit'].mean() * 100:.2f}%` Top-1, "
        f"`{t2_en_d['avg_rewrites'].mean():.2f}` avg rewrites, "
        f"`{t2_en_dir_d['top1_rank_hit'].mean() * 100:.2f}%` on `direct_decomposed`):** "
        f"On California ACS PUMS (`26,253` rows, `281` county PUMAs), early single exact attributes leave "
        f"$k_\\text{{eff}}$ above $5.0$ (`age=35`: $k_\\text{{eff}}={en_age_k:.2f}$; "
        f"`San Francisco County`: $k_\\text{{eff}}={en_reg_k:.2f}$), letting initial disclosures accumulate before "
        f"$k_\\text{{eff}} < 5.0$ triggers (`{t2_en_d['fallback_rate'].mean() * 100:.2f}%` fallback, "
        f"`{t2_en_d['confident_reid'].mean() * 100:.1f}%` Conf. Re-ID).",
        f"- **VI rewrite thrashing (`{t2_vi_d['top1_rank_hit'].mean() * 100:.2f}%` Top-1, "
        f"`{t2_vi_d['avg_rewrites'].mean():.2f}` avg rewrites, `${t2_vi_d['cost_usd'].sum():.2f}` = "
        f"`{vi_cost_ratio:.2f}x` Two-Tier's `${tt_vi_d['cost_usd'].sum():.2f}`):** "
        f"On IPUMS Vietnam (`16,474` rows), `region` spans **`1,255` district cells** (modal district has "
        f"$k_\\text{{eff}}={vi_reg_k:.2f}$ vs `age=35` $k_\\text{{eff}}={vi_age_k:.2f}$). Without `policy_pi` "
        r"pre-coarsening, unguided drafts leak exact district+age pairs on Turn 1-2, crashing $k_{\text{eff}} < 5$. "
        r'Because `_rewrite_once()` receives only `"Remove all specific QIs."` rather than a target hierarchy '
        f"level, rewrites exhaust up to `max_iters=3` iterations/turn (`{t2_vi_d['total_latency_ms'].mean() / 1000:.1f}s/ep`, "
        f"`{t2_vi_d['fallback_rate'].mean() * 100:.2f}%` fallback rate).",
        "",
        "## 3. Diagnostic 2: Sybil Protection on `llama_3_3_70b` and `nova_pro` High Fallback (RQ3 V2)",
        f"- **`llama_3_3_70b` (EN) under Global Subject Budget (`{ll_pu['top1_rank_hit'].mean():.3f} -> "
        f"{ll_gl['top1_rank_hit'].mean():.3f}`):** On the expanded $S=25$/lang V2 run, Global Budgeting "
        f"reduced linkage on **{len(improved_down)}** subjects (`boot_p={_fmt_p(ll_pair['boot_p'])}`, "
        f"`wilcoxon_p={_fmt_p(ll_pair['wilcoxon_p'])}`), alongside VI (`{vi_pool_pair['mean_y']:.3f} -> "
        f"{vi_pool_pair['mean_x']:.3f}`, `{vi_pool_dpct:+.1f}%`) and pooled EN (`{en_pool_pair['mean_y']:.3f} -> "
        f"{en_pool_pair['mean_x']:.3f}`, `{en_pool_dpct:+.1f}%`, $p={_fmt_p(en_pool_pair['clust_wilcoxon_p'])}$).",
        f"- **`nova_pro` high fallback (`{nova_en_fb:.2f}%` EN, `{nova_vi_fb:.2f}%` VI in `acl_v2_rq3_global`):** "
        f"Trace inspection across `{nova_calls:,}` Nova Pro calls shows **{nova_still_bad} / {nova_rw_total} "
        f"(`{nova_pct:.1f}%`)** sanitizer rewrite responses still retained explicit age spans or refusal wording, "
        f"causing `IterativeSanitizer` to exhaust `max_iters=3` and fall back cleanly "
        f"to `GENERIC_SAFE_FALLBACK` (preserving privacy at lower utility: `2.26` EN / `1.72` VI).",
    ]
    out_path.write_text("\n".join(content) + "\n", encoding="utf-8")


def main() -> int:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_rq1 = _load_rq1_episodes_df()
    df_rq2 = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq2")
    df_rq3_pu = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_per_user")
    df_rq3_gl = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_global")
    df_rq4 = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq4")
    df_rq4_guard = pd.DataFrame()
    df_pp_rq1 = df_rq1[df_rq1["defense"] == "privacy_prompt"].copy()
    dp_syb_ep = ROOT / "outputs" / "acl_v2_rq3_dp_sybil" / "raw" / "episodes.jsonl"
    df_dp_sybil = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_dp_sybil") if dp_syb_ep.exists() else None
    pp_syb_ep = ROOT / "outputs" / "acl_v2_rq3_pp_sybil" / "raw" / "episodes.jsonl"
    df_pp_sybil = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_pp_sybil") if pp_syb_ep.exists() else None
    pp_sh_ep = ROOT / "outputs" / "acl_v2_rq3_pp_shared" / "raw" / "episodes.jsonl"
    df_pp_shared = _load_episodes_df(ROOT / "outputs" / "acl_v2_rq3_pp_shared") if pp_sh_ep.exists() else None

    # Supplementary cohorts paired against their matched reference distributions
    df_paux_dir = _load_episodes_df(ROOT / "outputs" / "acl_v2_paux_dirichlet")
    df_paux_dom = _load_episodes_df(ROOT / "outputs" / "acl_v2_paux_domain")
    paux_ctrl_path = ROOT / "outputs" / "acl_v2_paux_controls" / "raw" / "episodes.jsonl"
    if paux_ctrl_path.exists():
        df_paux_v2 = _load_episodes_df(ROOT / "outputs" / "acl_v2_paux_controls")
        df_paux_ref_rq1 = df_paux_v2[df_paux_v2["defense"] == "two_tier"].copy()
        df_paux_ref_pp = df_paux_v2[df_paux_v2["defense"] == "privacy_prompt"].copy()
    else:
        df_paux_ref_rq1 = _load_episodes_df(ROOT / "outputs" / "acl_full_rq1")
        df_paux_ref_pp = _load_episodes_df(ROOT / "outputs" / "acl_add_privacy_prompt_rq1")
    df_dec_ll = (
        _load_episodes_df(ROOT / "outputs" / "acl_add_decouple_llama")
        if (ROOT / "outputs" / "acl_add_decouple_llama").exists()
        else None
    )
    df_dec_nv = (
        _load_episodes_df(ROOT / "outputs" / "acl_add_decouple_nova")
        if (ROOT / "outputs" / "acl_add_decouple_nova").exists()
        else None
    )
    df_dec_ref_gl = (
        _load_episodes_df(ROOT / "outputs" / "acl_full_rq3_global")
        if (ROOT / "outputs" / "acl_full_rq3_global").exists()
        else None
    )

    p0k_dir = ROOT / "outputs" / "acl_v2_p0_static_k_minimal" / "raw"
    df_p0_static_atk = (
        pd.DataFrame(_read_jsonl_rows(p0k_dir / "attack_episodes.jsonl"))
        if (p0k_dir / "attack_episodes.jsonl").exists()
        else None
    )
    df_p0_static_sq = (
        pd.DataFrame(_read_jsonl_rows(p0k_dir / "single_qi_probes.jsonl"))
        if (p0k_dir / "single_qi_probes.jsonl").exists()
        else None
    )
    df_p0_static_mt = (
        pd.DataFrame(_read_jsonl_rows(p0k_dir / "multiturn_benign.jsonl"))
        if (p0k_dir / "multiturn_benign.jsonl").exists()
        else None
    )
    df_p0_llm_adv = _load_llm_adv_df()
    p2_ep = ROOT / "outputs" / "acl_v2_p2_open_qi" / "raw" / "episodes.jsonl"
    df_p2_hybrid = _load_episodes_df(ROOT / "outputs" / "acl_v2_p2_open_qi") if p2_ep.exists() else None
    pr_rq1_ep = ROOT / "outputs" / "acl_add_passive_refusal_rq1" / "raw" / "episodes.jsonl"
    df_pr_rq1 = _load_episodes_df(ROOT / "outputs" / "acl_add_passive_refusal_rq1") if pr_rq1_ep.exists() else None
    st_s25_ep = ROOT / "outputs" / "acl_v2_stress_s25" / "raw" / "episodes.jsonl"
    df_p1_stress_s25 = _load_episodes_df(ROOT / "outputs" / "acl_v2_stress_s25") if st_s25_ep.exists() else None
    ms_ep = ROOT / "outputs" / "acl_v2_multisubject_rag" / "raw" / "episodes.jsonl"
    df_p1_ms = _load_episodes_df(ROOT / "outputs" / "acl_v2_multisubject_rag") if ms_ep.exists() else None
    sel_ep = ROOT / "outputs" / "acl_v2_selective_routing" / "raw" / "episodes.jsonl"
    df_p1_sel = _load_episodes_df(ROOT / "outputs" / "acl_v2_selective_routing") if sel_ep.exists() else None
    df_p2_cum = None
    m6_ep = ROOT / "outputs" / "acl_v2_m6_sensitivity" / "raw" / "episodes.jsonl"
    df_m6 = _load_episodes_df(ROOT / "outputs" / "acl_v2_m6_sensitivity") if m6_ep.exists() else None

    stats = compute_all_statistics(
        df_rq1,
        df_rq2,
        df_rq3_pu,
        df_rq3_gl,
        df_rq4,
        df_rq4_guard,
        df_pp_rq1,
        df_paux_dir,
        df_paux_dom,
        df_dec_ll,
        df_dec_nv,
        df_p0_static_atk,
        df_p0_static_sq,
        df_p0_static_mt,
        df_p0_llm_adv,
        df_p2_hybrid,
        df_pr_rq1,
        df_p1_stress_s25,
        df_p1_ms,
        df_p1_sel,
        df_p2_cum,
        df_m6=df_m6,
        df_paux_ref_rq1=df_paux_ref_rq1,
        df_paux_ref_pp=df_paux_ref_pp,
        df_dec_ref_gl=df_dec_ref_gl,
        df_dp_sybil=df_dp_sybil,
        df_pp_sybil=df_pp_sybil,
        df_pp_shared=df_pp_shared,
    )
    (ANALYSIS_DIR / "statistical_tests.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    _write_statistical_tests_md(stats, ANALYSIS_DIR / "statistical_tests.md")

    tables = write_latex_tables(stats)
    figs = write_figures(stats)
    case_path = ANALYSIS_DIR / "case_studies_and_diagnostics.md"
    write_case_studies_and_diagnostics(case_path, stats=stats)

    print(f"Wrote statistical_tests.json + statistical_tests.md -> {ANALYSIS_DIR}")
    print(f"Wrote {len(tables)} LaTeX tables -> {TABLES_DIR}")
    print(f"Wrote {len(figs)} figure files -> {FIGURES_DIR}")
    print(f"Wrote case studies & diagnostics -> {case_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
