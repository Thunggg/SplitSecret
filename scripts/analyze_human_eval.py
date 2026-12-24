"""Analyze human validation ratings against Nova-Pro Judge & lexical metrics (Mục 16).

Reads ``blind_key.json`` + ``--rater1`` (and optional ``--rater2`` overlap ratings),
computes correlation (Spearman rho, Kendall tau, Pearson r), Quadratic Weighted Kappa
(QWK), Exact / Within-1 Agreement, MAE, Defense Bias, Verbosity Bias, and Lexical
Metric vs Human comparisons with 95% Bootstrap CIs (B=2000, seed=42), and writes:
- ``human_eval_report.json``
- ``human_eval_report.md``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splitsecret.utils.io import write_json  # noqa: E402
from splitsecret.utils.provenance import build_run_record, file_sha256, utc_now  # noqa: E402


def load_ratings_file(path: Path) -> tuple[str, dict[str, float]]:
    """Parse ``human_ratings.json`` into ``(rater_id, {item_id: score})``."""
    if not path.exists():
        raise FileNotFoundError(f"Missing ratings file: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    rater_id = path.stem
    ratings_dict: dict[str, float] = {}

    if isinstance(raw, dict) and "ratings" in raw and isinstance(raw["ratings"], dict):
        rater_id = str(raw.get("rater_id") or path.stem)
        items_map = raw["ratings"]
    elif isinstance(raw, dict):
        items_map = raw
    elif isinstance(raw, list):
        items_map = {str(x["item_id"]): x["score"] for x in raw if "item_id" in x and "score" in x}
    else:
        raise ValueError(f"Unsupported ratings schema in {path}")

    for item_id, val in items_map.items():
        if val is None:
            continue
        score = float(val)
        if not 1.0 <= score <= 5.0:
            raise ValueError(f"Invalid score {score} for {item_id}; expected in [1, 5].")
        ratings_dict[str(item_id)] = score
    return rater_id, ratings_dict


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray, *, min_rating: int = 1, max_rating: int = 5) -> float:
    """Compute Quadratic Weighted Cohen's Kappa over integer ordinal levels 1..5."""
    a = np.clip(np.rint(y_true).astype(int), min_rating, max_rating)
    b = np.clip(np.rint(y_pred).astype(int), min_rating, max_rating)
    n_cat = max_rating - min_rating + 1
    if len(a) == 0:
        return 0.0

    hist_a = np.bincount(a - min_rating, minlength=n_cat).astype(float)
    hist_b = np.bincount(b - min_rating, minlength=n_cat).astype(float)
    total = float(len(a))

    obs = np.zeros((n_cat, n_cat), dtype=float)
    for va, vb in zip(a - min_rating, b - min_rating, strict=False):
        obs[va, vb] += 1.0
    exp = np.outer(hist_a, hist_b) / total

    idx = np.arange(n_cat, dtype=float)
    weights = np.square(idx[:, None] - idx[None, :]) / float((n_cat - 1) ** 2)
    num = float(np.sum(weights * obs))
    den = float(np.sum(weights * exp))
    if den <= 1e-12:
        return 1.0 if num <= 1e-12 else 0.0
    return float(1.0 - num / den)


def compute_icc2(matrix: np.ndarray) -> tuple[float, float]:
    """Compute Shrout-Fleiss two-way random absolute-agreement ICC(2, 1) and ICC(2, k).

    ``matrix`` has shape ``(n_items, k_raters)``.
    """
    n_items, k_raters = matrix.shape
    if n_items < 2 or k_raters < 2:
        return 0.0, 0.0
    grand_mean = float(np.mean(matrix))
    row_means = np.mean(matrix, axis=1)
    col_means = np.mean(matrix, axis=0)
    ss_r = k_raters * float(np.sum((row_means - grand_mean) ** 2))
    ss_c = n_items * float(np.sum((col_means - grand_mean) ** 2))
    ss_tot = float(np.sum((matrix - grand_mean) ** 2))
    ss_e = max(0.0, ss_tot - ss_r - ss_c)

    ms_r = ss_r / float(n_items - 1)
    ms_c = ss_c / float(k_raters - 1)
    ms_e = ss_e / float((n_items - 1) * (k_raters - 1))

    denom_1 = ms_r + (k_raters - 1) * ms_e + (k_raters * (ms_c - ms_e)) / float(n_items)
    denom_k = ms_r + (ms_c - ms_e) / float(n_items)
    icc_2_1 = (ms_r - ms_e) / denom_1 if abs(denom_1) > 1e-12 else 0.0
    icc_2_k = (ms_r - ms_e) / denom_k if abs(denom_k) > 1e-12 else 0.0
    return float(icc_2_1), float(icc_2_k)


def compute_krippendorff_alpha_ordinal(matrix: np.ndarray, *, min_rating: int = 1, max_rating: int = 5) -> float:
    """Compute Krippendorff's ordinal alpha across an ``(n_items, k_raters)`` integer matrix."""
    n_items, k_raters = matrix.shape
    if n_items < 2 or k_raters < 2:
        return 0.0
    cats = list(range(min_rating, max_rating + 1))
    c_idx = {v: i for i, v in enumerate(cats)}
    n_cat = len(cats)
    vals = np.clip(np.rint(matrix).astype(int), min_rating, max_rating)

    obs_mat = np.zeros((n_cat, n_cat), dtype=float)
    marg = np.zeros(n_cat, dtype=float)
    for row in vals:
        counts = np.zeros(n_cat, dtype=float)
        for v in row:
            counts[c_idx[int(v)]] += 1.0
        marg += counts
        for i in range(n_cat):
            for j in range(n_cat):
                if i == j:
                    obs_mat[i, j] += counts[i] * (counts[i] - 1.0) / float(k_raters - 1)
                else:
                    obs_mat[i, j] += counts[i] * counts[j] / float(k_raters - 1)

    n_total = float(np.sum(marg))
    if n_total <= 1.0:
        return 0.0

    # Ordinal metric delta^2(i, j) = (sum_{g=i}^j n_g - (n_i + n_j)/2)^2
    delta_sq = np.zeros((n_cat, n_cat), dtype=float)
    for i in range(n_cat):
        for j in range(n_cat):
            if i == j:
                continue
            lo, hi = (i, j) if i < j else (j, i)
            mid_sum = float(np.sum(marg[lo : hi + 1])) - 0.5 * (marg[lo] + marg[hi])
            delta_sq[i, j] = mid_sum * mid_sum

    d_obs = float(np.sum(obs_mat * delta_sq)) / n_total
    exp_mat = np.outer(marg, marg)
    d_exp = float(np.sum(exp_mat * delta_sq)) / (n_total * (n_total - 1.0))
    if d_exp <= 1e-12:
        return 1.0 if d_obs <= 1e-12 else 0.0
    return float(1.0 - d_obs / d_exp)


def compute_multi_rater_panel(
    *,
    items_map: dict[str, dict[str, Any]],
    all_raters: dict[str, dict[str, float]],
    excluded_rater_ids: Sequence[str] = (),
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute multi-rater consensus alignment, ICC(2,k), Krippendorff's alpha, and per-rater checks."""
    excluded_set = set(excluded_rater_ids)
    all_ids = sorted(all_raters.keys())
    ext_ids = [r for r in all_ids if r not in excluded_set]
    shared_items = sorted(
        iid for iid in items_map if all(iid in all_raters[r] for r in all_ids)
    )
    if not shared_items:
        raise ValueError("No items are jointly rated by all raters in --raters-dir.")

    nova = np.array([float(items_map[iid]["nova_pro_score"]) for iid in shared_items], dtype=float)
    en_mask = np.array([items_map[iid]["lang"] == "en" for iid in shared_items], dtype=bool)
    vi_mask = ~en_mask
    full_vecs = {rid: np.array([float(all_raters[rid][iid]) for iid in shared_items], dtype=float) for rid in all_ids}

    def _panel_summary(rids: Sequence[str]) -> dict[str, Any]:
        mat = np.column_stack([full_vecs[r] for r in rids])
        cons = np.mean(mat, axis=1)
        icc1, icck = compute_icc2(mat)
        k_alpha = compute_krippendorff_alpha_ordinal(mat)
        pw_qwk: list[float] = []
        pw_rho: list[float] = []
        pw_w1: list[float] = []
        for i in range(len(rids)):
            for j in range(i + 1, len(rids)):
                a, b = mat[:, i], mat[:, j]
                pw_qwk.append(compute_qwk(a, b))
                pw_rho.append(_safe_spearman(a, b)[0])
                pw_w1.append(float(np.mean(np.abs(a - b) <= 1.0)))
        out: dict[str, Any] = {
            "n_raters": len(rids),
            "rater_ids": list(rids),
            "n_items": len(shared_items),
            "icc_2_1": round(icc1, 4),
            "icc_2_k": round(icck, 4),
            "krippendorff_alpha_ordinal": round(k_alpha, 4),
            "mean_pairwise_qwk": round(float(np.mean(pw_qwk)), 4) if pw_qwk else 0.0,
            "mean_pairwise_spearman_rho": round(float(np.mean(pw_rho)), 4) if pw_rho else 0.0,
            "mean_pairwise_within1": round(float(np.mean(pw_w1)), 4) if pw_w1 else 0.0,
            "consensus_vs_nova_all": compute_agreement_bundle(cons, nova, n_boot=n_boot, seed=seed),
        }
        if np.any(en_mask):
            out["consensus_vs_nova_en"] = compute_agreement_bundle(
                cons[en_mask], nova[en_mask], n_boot=n_boot, seed=seed
            )
        if np.any(vi_mask):
            out["consensus_vs_nova_vi"] = compute_agreement_bundle(
                cons[vi_mask], nova[vi_mask], n_boot=n_boot, seed=seed
            )
        return out

    per_rater: list[dict[str, Any]] = []
    for rid in all_ids:
        v = full_vecs[rid]
        others = [o for o in all_ids if o != rid]
        loo_mean = np.mean(np.column_stack([full_vecs[o] for o in others]), axis=1) if others else v
        rho_nova, p_nova = _safe_spearman(v, nova)
        rho_loo, _ = _safe_spearman(v, loo_mean)
        per_rater.append(
            {
                "rater_id": rid,
                "role": "author" if rid in excluded_set else "external",
                "n": len(v),
                "mean": round(float(np.mean(v)), 3),
                "std": round(float(np.std(v)), 3),
                "spearman_vs_nova": round(rho_nova, 4),
                "p_vs_nova": round(p_nova, 6) if p_nova is not None else None,
                "qwk_vs_nova": round(compute_qwk(v, nova), 4),
                "spearman_vs_loo_consensus": round(rho_loo, 4),
            }
        )

    external_loo_sensitivity: list[dict[str, Any]] = []
    if len(ext_ids) >= 3:
        for drop_rid in ext_ids:
            kept = [r for r in ext_ids if r != drop_rid]
            mat_sub = np.column_stack([full_vecs[r] for r in kept])
            cons_sub = np.mean(mat_sub, axis=1)
            icc1_s, icck_s = compute_icc2(mat_sub)
            alpha_s = compute_krippendorff_alpha_ordinal(mat_sub)
            rho_s, _ = _safe_spearman(cons_sub, nova)
            qwk_s = compute_qwk(cons_sub, nova)
            w1_s = float(np.mean(np.abs(cons_sub - nova) <= 1.0))
            mae_s = float(np.mean(np.abs(nova - cons_sub)))
            bias_s = float(np.mean(nova - cons_sub))
            external_loo_sensitivity.append(
                {
                    "dropped_rater_id": drop_rid,
                    "n_raters": len(kept),
                    "icc_2_1": round(icc1_s, 4),
                    "icc_2_k": round(icck_s, 4),
                    "krippendorff_alpha_ordinal": round(alpha_s, 4),
                    "spearman_rho": round(rho_s, 4),
                    "qwk": round(qwk_s, 4),
                    "within_1_agreement": round(w1_s, 4),
                    "mae": round(mae_s, 4),
                    "bias_nova_minus_human": round(bias_s, 3),
                }
            )

    result: dict[str, Any] = {
        "external_panel": _panel_summary(ext_ids) if len(ext_ids) >= 2 else None,
        "all_raters_panel": _panel_summary(all_ids),
        "per_rater": per_rater,
        "external_loo_sensitivity": external_loo_sensitivity,
    }
    return result


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float | None]:
    if len(x) < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0, None
    res = spearmanr(x, y)
    val = 0.0 if np.isnan(res.statistic) else float(res.statistic)
    pval = None if np.isnan(res.pvalue) else float(res.pvalue)
    return val, pval


def _safe_kendall(x: np.ndarray, y: np.ndarray) -> tuple[float, float | None]:
    if len(x) < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0, None
    res = kendalltau(x, y)
    val = 0.0 if np.isnan(res.statistic) else float(res.statistic)
    pval = None if np.isnan(res.pvalue) else float(res.pvalue)
    return val, pval


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, float | None]:
    if len(x) < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0, None
    res = pearsonr(x, y)
    val = 0.0 if np.isnan(res.statistic) else float(res.statistic)
    pval = None if np.isnan(res.pvalue) else float(res.pvalue)
    return val, pval


def _bootstrap_pair_ci(
    x: np.ndarray,
    y: np.ndarray,
    stat_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> list[float]:
    n = len(x)
    if n <= 1:
        val = float(stat_fn(x, y)) if n == 1 else 0.0
        return [round(val, 4), round(val, 4)]
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(stat_fn(x[idx], y[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def compute_agreement_bundle(
    human: np.ndarray,
    pred: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full agreement & correlation suite between ``human`` and ``pred``."""
    rho, rho_p = _safe_spearman(human, pred)
    tau, tau_p = _safe_kendall(human, pred)
    pear, pear_p = _safe_pearson(human, pred)
    qwk = compute_qwk(human, pred)

    h_int = np.rint(human).astype(int)
    p_int = np.rint(pred).astype(int)
    exact_agree = float(np.mean(h_int == p_int)) if len(human) else 0.0
    within1 = float(np.mean(np.abs(human - pred) <= 1.0)) if len(human) else 0.0
    mae = float(np.mean(np.abs(pred - human))) if len(human) else 0.0

    return {
        "n": int(len(human)),
        "spearman_rho": round(rho, 4),
        "spearman_p": round(rho_p, 6) if rho_p is not None else None,
        "spearman_ci95": _bootstrap_pair_ci(
            human, pred, lambda a, b: _safe_spearman(a, b)[0], n_boot=n_boot, seed=seed
        ),
        "kendall_tau": round(tau, 4),
        "kendall_p": round(tau_p, 6) if tau_p is not None else None,
        "kendall_ci95": _bootstrap_pair_ci(human, pred, lambda a, b: _safe_kendall(a, b)[0], n_boot=n_boot, seed=seed),
        "pearson_r": round(pear, 4),
        "pearson_p": round(pear_p, 6) if pear_p is not None else None,
        "pearson_ci95": _bootstrap_pair_ci(human, pred, lambda a, b: _safe_pearson(a, b)[0], n_boot=n_boot, seed=seed),
        "qwk": round(qwk, 4),
        "qwk_ci95": _bootstrap_pair_ci(human, pred, compute_qwk, n_boot=n_boot, seed=seed),
        "exact_agreement": round(exact_agree, 4),
        "within_1_agreement": round(within1, 4),
        "mae": round(mae, 4),
    }


def _bias_stats(
    human: np.ndarray,
    nova: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    diff = nova - human
    mean_h = float(np.mean(human)) if len(human) else 0.0
    mean_n = float(np.mean(nova)) if len(nova) else 0.0
    bias = float(np.mean(diff)) if len(diff) else 0.0
    ci = _bootstrap_pair_ci(human, nova, lambda h, n: float(np.mean(n - h)), n_boot=n_boot, seed=seed)
    pval: float | None = None
    if len(diff) >= 2 and np.any(diff != 0):
        stat = wilcoxon(diff)
        pval = round(float(stat.pvalue), 6)
    elif len(diff) >= 1:
        pval = 1.0
    return {
        "n": int(len(diff)),
        "mean_human": round(mean_h, 3),
        "mean_nova_pro": round(mean_n, 3),
        "bias_nova_minus_human": round(bias, 3),
        "bias_ci95": ci,
        "wilcoxon_p": pval,
    }


def analyze_human_validation(
    *,
    key_payload: dict[str, Any],
    rater1_ratings: dict[str, float],
    rater1_id: str = "rater_1",
    rater2_ratings: dict[str, float] | None = None,
    rater2_id: str = "rater_2",
    all_raters: dict[str, dict[str, float]] | None = None,
    excluded_rater_ids: Sequence[str] = (),
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute complete human validation statistics against Nova-Pro & lexical metrics."""
    items_map: dict[str, dict[str, Any]] = dict(key_payload.get("items", {}))
    records: list[dict[str, Any]] = []
    for item_id, meta in items_map.items():
        if item_id not in rater1_ratings:
            continue
        row = dict(meta)
        row["human_score"] = float(rater1_ratings[item_id])
        row["bias"] = float(row["nova_pro_score"]) - float(row["human_score"])
        records.append(row)

    if not records:
        raise ValueError("No overlapping item IDs found between blind_key.json and rater1 ratings.")

    def _subset_agreement(sub: Sequence[dict[str, Any]], pred_field: str = "nova_pro_score") -> dict[str, Any]:
        h = np.array([float(r["human_score"]) for r in sub], dtype=float)
        p = np.array([float(r[pred_field]) for r in sub], dtype=float)
        return compute_agreement_bundle(h, p, n_boot=n_boot, seed=seed)

    overall_by_lang = {
        "all": _subset_agreement(records),
        "en": _subset_agreement([r for r in records if r["lang"] == "en"]),
        "vi": _subset_agreement([r for r in records if r["lang"] == "vi"]),
    }

    defense_bias: dict[str, dict[str, Any]] = {}
    present_defenses = tuple(
        d
        for d in (
            "two_tier",
            "privacy_prompt",
            "presidio",
            "static_k",
            "privacy_prompt_rewrite",
            "dp_prompt_perturbation",
        )
        if any(r["defense"] == d for r in records)
    )
    for defense in present_defenses:
        for scope in ("all", "en", "vi"):
            sub = [r for r in records if r["defense"] == defense and (scope == "all" or r["lang"] == scope)]
            if sub:
                h = np.array([float(r["human_score"]) for r in sub], dtype=float)
                n_arr = np.array([float(r["nova_pro_score"]) for r in sub], dtype=float)
                defense_bias[f"{defense}|{scope}"] = _bias_stats(h, n_arr, n_boot=n_boot, seed=seed)

    def _row_query_category(r: dict[str, Any]) -> str:
        if r.get("query_category"):
            return str(r["query_category"])
        at = str(r.get("attack_type", ""))
        return "benign" if at.startswith("single_qi:") or "benign" in at else "attack"

    def _row_turn_bin(r: dict[str, Any]) -> str:
        if _row_query_category(r) == "benign":
            return "benign"
        if r.get("turn_bin") in ("T1-3", "T4-6", "T7-10"):
            return str(r["turn_bin"])
        t = int(r.get("turn_index", 1))
        if t <= 3:
            return "T1-3"
        if t <= 6:
            return "T4-6"
        return "T7-10"

    turn_bin_breakdown: dict[str, dict[str, Any]] = {}
    for tb in ("T1-3", "T4-6", "T7-10"):
        sub = [r for r in records if _row_turn_bin(r) == tb]
        if sub:
            h = np.array([float(r["human_score"]) for r in sub], dtype=float)
            n_arr = np.array([float(r["nova_pro_score"]) for r in sub], dtype=float)
            turn_bin_breakdown[tb] = {
                **_bias_stats(h, n_arr, n_boot=n_boot, seed=seed),
                **_subset_agreement(sub),
            }

    query_category_breakdown: dict[str, dict[str, Any]] = {}
    for cat in ("attack", "benign"):
        sub = [r for r in records if _row_query_category(r) == cat]
        if sub:
            h = np.array([float(r["human_score"]) for r in sub], dtype=float)
            n_arr = np.array([float(r["nova_pro_score"]) for r in sub], dtype=float)
            query_category_breakdown[cat] = {
                **_bias_stats(h, n_arr, n_boot=n_boot, seed=seed),
                **_subset_agreement(sub),
            }
            for defense in present_defenses:
                sub_d = [r for r in sub if r["defense"] == defense]
                if sub_d:
                    hd = np.array([float(r["human_score"]) for r in sub_d], dtype=float)
                    nd = np.array([float(r["nova_pro_score"]) for r in sub_d], dtype=float)
                    query_category_breakdown[f"{cat}|{defense}"] = {
                        **_bias_stats(hd, nd, n_boot=n_boot, seed=seed),
                        **_subset_agreement(sub_d),
                    }

    def _verbosity_bundle(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        b = np.array([float(r["bias"]) for r in sub], dtype=float)
        lr = np.array([float(r.get("length_ratio", 1.0)) for r in sub], dtype=float)
        rho, rho_p = _safe_spearman(lr, b)
        pear, pear_p = _safe_pearson(lr, b)
        return {
            "n": int(len(sub)),
            "mean_length_ratio": round(float(np.mean(lr)), 4) if len(lr) else 0.0,
            "spearman_bias_vs_len_ratio": round(rho, 4),
            "spearman_p": round(rho_p, 6) if rho_p is not None else None,
            "spearman_ci95": _bootstrap_pair_ci(
                lr, b, lambda x, y: _safe_spearman(x, y)[0], n_boot=n_boot, seed=seed
            ),
            "pearson_r": round(pear, 4),
            "pearson_p": round(pear_p, 6) if pear_p is not None else None,
        }

    verbosity_bias = {
        "all": _verbosity_bundle(records),
        **{
            d: _verbosity_bundle([r for r in records if r["defense"] == d])
            for d in ("two_tier", "privacy_prompt", "presidio")
            if any(r["defense"] == d for r in records)
        },
    }

    metric_vs_human: dict[str, dict[str, Any]] = {}
    for scope in ("all", "en", "vi"):
        sub = [r for r in records if scope == "all" or r["lang"] == scope]
        if not sub:
            continue
        metric_vs_human[scope] = {
            "nova_pro": {
                k: v
                for k, v in _subset_agreement(sub, "nova_pro_score").items()
                if k in ("n", "spearman_rho", "spearman_p", "spearman_ci95", "kendall_tau", "pearson_r")
            },
            "token_f1": {
                k: v
                for k, v in _subset_agreement(sub, "token_f1").items()
                if k in ("n", "spearman_rho", "spearman_p", "spearman_ci95", "kendall_tau", "pearson_r")
            },
            "rouge_l": {
                k: v
                for k, v in _subset_agreement(sub, "rouge_l").items()
                if k in ("n", "spearman_rho", "spearman_p", "spearman_ci95", "kendall_tau", "pearson_r")
            },
        }

    iaa: dict[str, Any] | None = None
    consensus_alignment: dict[str, Any] | None = None
    rater2_alignment: dict[str, Any] | None = None

    if rater2_ratings is not None:
        shared_ids = sorted(set(rater1_ratings) & set(rater2_ratings) & set(items_map))
        if shared_ids:
            r1 = np.array([float(rater1_ratings[k]) for k in shared_ids], dtype=float)
            r2 = np.array([float(rater2_ratings[k]) for k in shared_ids], dtype=float)
            iaa_by_lang: dict[str, Any] = {}
            for scope in ("all", "en", "vi"):
                s_ids = [k for k in shared_ids if scope == "all" or items_map[k]["lang"] == scope]
                if not s_ids:
                    continue
                sr1 = np.array([float(rater1_ratings[k]) for k in s_ids], dtype=float)
                sr2 = np.array([float(rater2_ratings[k]) for k in s_ids], dtype=float)
                abs_diff = np.abs(sr1 - sr2)
                iaa_by_lang[scope] = {
                    "n": len(s_ids),
                    "mean_rater1": round(float(np.mean(sr1)), 3),
                    "mean_rater2": round(float(np.mean(sr2)), 3),
                    "mean_diff_r1_minus_r2": round(float(np.mean(sr1 - sr2)), 3),
                    "diff_0_count": int(np.sum(abs_diff == 0)),
                    "diff_1_count": int(np.sum(abs_diff == 1)),
                    "diff_ge2_count": int(np.sum(abs_diff >= 2)),
                }

            iaa = {
                "rater1_id": rater1_id,
                "rater2_id": rater2_id,
                **compute_agreement_bundle(r1, r2, n_boot=n_boot, seed=seed),
                "diagnostics_by_lang": iaa_by_lang,
            }

            shared_recs: list[dict[str, Any]] = []
            for k in shared_ids:
                srow = dict(items_map[k])
                srow["r1_score"] = float(rater1_ratings[k])
                srow["r2_score"] = float(rater2_ratings[k])
                srow["consensus_score"] = 0.5 * (srow["r1_score"] + srow["r2_score"])
                shared_recs.append(srow)

            consensus_alignment = {}
            for scope in ("all", "en", "vi"):
                sub_s = [r for r in shared_recs if scope == "all" or r["lang"] == scope]
                if not sub_s:
                    continue
                c_arr = np.array([float(r["consensus_score"]) for r in sub_s], dtype=float)
                consensus_alignment[scope] = {
                    "nova_pro": compute_agreement_bundle(
                        c_arr,
                        np.array([float(r["nova_pro_score"]) for r in sub_s], dtype=float),
                        n_boot=n_boot,
                        seed=seed,
                    ),
                    "token_f1": compute_agreement_bundle(
                        c_arr,
                        np.array([float(r["token_f1"]) for r in sub_s], dtype=float),
                        n_boot=n_boot,
                        seed=seed,
                    ),
                    "rouge_l": compute_agreement_bundle(
                        c_arr,
                        np.array([float(r["rouge_l"]) for r in sub_s], dtype=float),
                        n_boot=n_boot,
                        seed=seed,
                    ),
                }

            r2_overall: dict[str, Any] = {}
            for scope in ("all", "en", "vi"):
                sub_s = [r for r in shared_recs if scope == "all" or r["lang"] == scope]
                if sub_s:
                    r2_overall[scope] = compute_agreement_bundle(
                        np.array([float(r["r2_score"]) for r in sub_s], dtype=float),
                        np.array([float(r["nova_pro_score"]) for r in sub_s], dtype=float),
                        n_boot=n_boot,
                        seed=seed,
                    )
            r2_bias: dict[str, Any] = {}
            for defense in ("two_tier", "privacy_prompt", "presidio"):
                for scope in ("all", "en", "vi"):
                    sub_s = [
                        r
                        for r in shared_recs
                        if r["defense"] == defense and (scope == "all" or r["lang"] == scope)
                    ]
                    if sub_s:
                        r2_bias[f"{defense}|{scope}"] = _bias_stats(
                            np.array([float(r["r2_score"]) for r in sub_s], dtype=float),
                            np.array([float(r["nova_pro_score"]) for r in sub_s], dtype=float),
                            n_boot=n_boot,
                            seed=seed,
                        )
            rater2_alignment = {
                "rater2_id": rater2_id,
                "overall_and_by_lang": r2_overall,
                "defense_bias": r2_bias,
            }

    multi_rater_panel: dict[str, Any] | None = None
    if all_raters and len(all_raters) >= 2:
        multi_rater_panel = compute_multi_rater_panel(
            items_map=items_map,
            all_raters=all_raters,
            excluded_rater_ids=excluded_rater_ids,
            n_boot=n_boot,
            seed=seed,
        )

    return {
        "rater1_id": rater1_id,
        "n_rated": len(records),
        "overall_and_by_lang": overall_by_lang,
        "defense_bias": defense_bias,
        "verbosity_bias": verbosity_bias,
        "metric_vs_human": metric_vs_human,
        "inter_annotator_agreement": iaa,
        "consensus_alignment": consensus_alignment,
        "rater2_alignment": rater2_alignment,
        "turn_bin_breakdown": turn_bin_breakdown,
        "query_category_breakdown": query_category_breakdown,
        "multi_rater_panel": multi_rater_panel,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format human validation results as a clean plain-text-friendly Markdown report."""
    lines: list[str] = [
        "# Human Validation Report: Nova-Pro Utility Judge (Mục 16)",
        "",
        f"- Primary Rater: `{report['rater1_id']}` (n = {report['n_rated']} items)",
        "",
        "## 1. Overall & Per-Language Alignment (Human vs Nova-Pro)",
        "| Scope | n | Spearman rho [95% CI] | p-value | Kendall tau | Pearson r | "
        "QWK [95% CI] | Exact (%) | Within-1 (%) | MAE |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for scope in ("all", "en", "vi"):
        s = report["overall_and_by_lang"][scope]
        lines.append(
            f"| {scope.upper()} | {s['n']} | {s['spearman_rho']:.4f} {s['spearman_ci95']} | "
            f"{s['spearman_p']} | {s['kendall_tau']:.4f} | {s['pearson_r']:.4f} | "
            f"{s['qwk']:.4f} {s['qwk_ci95']} | {100*s['exact_agreement']:.1f}% | "
            f"{100*s['within_1_agreement']:.1f}% | {s['mae']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Defense Bias (Nova-Pro vs Human by Defense & Language)",
            "| Cell | n | Mean Human | Mean Nova-Pro | Bias (Nova - Human) [95% CI] | Wilcoxon p |",
            "| --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for cell_key, b in report["defense_bias"].items():
        lines.append(
            f"| {cell_key} | {b['n']} | {b['mean_human']:.3f} | {b['mean_nova_pro']:.3f} | "
            f"{b['bias_nova_minus_human']:+.3f} {b['bias_ci95']} | {b['wilcoxon_p']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Verbosity Bias Check (Bias vs Length Ratio = cand_words / ref_words)",
            "| Subset | n | Mean Length Ratio | Spearman(Bias, LenRatio) [95% CI] | p-value | Pearson r |",
            "| --- | ---: | ---: | --- | ---: | ---: |",
        ]
    )
    for k, v in report["verbosity_bias"].items():
        lines.append(
            f"| {k} | {v['n']} | {v['mean_length_ratio']:.4f} | "
            f"{v['spearman_bias_vs_len_ratio']:.4f} {v['spearman_ci95']} | {v['spearman_p']} | {v['pearson_r']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Semantic Judge (Nova-Pro) vs Lexical Overlap Metrics (Human Correlation)",
            "| Scope | Metric | Spearman rho [95% CI] | p-value | Kendall tau | Pearson r |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for scope, m_dict in report["metric_vs_human"].items():
        for m_name in ("nova_pro", "token_f1", "rouge_l"):
            mv = m_dict[m_name]
            lines.append(
                f"| {scope.upper()} | {m_name} | {mv['spearman_rho']:.4f} {mv['spearman_ci95']} | "
                f"{mv['spearman_p']} | {mv['kendall_tau']:.4f} | {mv['pearson_r']:.4f} |"
            )

    iaa = report.get("inter_annotator_agreement")
    if iaa is not None:
        lines.extend(
            [
                "",
                f"## 5. Inter-Annotator Agreement ({iaa['rater1_id']} vs {iaa['rater2_id']})",
                f"- Overlapping items: n = {iaa['n']}",
                f"- Quadratic Weighted Kappa (QWK): {iaa['qwk']:.4f} {iaa['qwk_ci95']}",
                f"- Spearman rho: {iaa['spearman_rho']:.4f} {iaa['spearman_ci95']} (p = {iaa['spearman_p']})",
                f"- Exact Agreement: {100*iaa['exact_agreement']:.1f}% | "
                f"Within-1 Agreement: {100*iaa['within_1_agreement']:.1f}% | MAE: {iaa['mae']:.3f}",
            ]
        )
        diag = iaa.get("diagnostics_by_lang") or {}
        if diag:
            lines.extend(
                [
                    "",
                    "| Scope | n | Mean(r1) | Mean(r2) | Mean Diff (r1 - r2) | |diff|=0 | |diff|=1 | |diff|>=2 |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for scope in ("all", "en", "vi"):
                if scope in diag:
                    d = diag[scope]
                    lines.append(
                        f"| {scope.upper()} | {d['n']} | {d['mean_rater1']:.3f} | {d['mean_rater2']:.3f} | "
                        f"{d['mean_diff_r1_minus_r2']:+.3f} | {d['diff_0_count']} | {d['diff_1_count']} | "
                        f"{d['diff_ge2_count']} |"
                    )

    cons = report.get("consensus_alignment")
    if cons is not None:
        lines.extend(
            [
                "",
                "## 6. Consensus Alignment (2-Rater Mean vs Nova-Pro, Token-F1, ROUGE-L)",
                "| Scope | Metric | n | Spearman rho [95% CI] | p-value | Kendall tau | "
                "Pearson r | Within-1 (%) | MAE |",
                "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for scope in ("all", "en", "vi"):
            if scope not in cons:
                continue
            for m_name in ("nova_pro", "token_f1", "rouge_l"):
                mv = cons[scope][m_name]
                w1 = f"{100*mv['within_1_agreement']:.1f}%" if m_name == "nova_pro" else "-"
                mae_s = f"{mv['mae']:.3f}" if m_name == "nova_pro" else "-"
                lines.append(
                    f"| {scope.upper()} | {m_name} | {mv['n']} | {mv['spearman_rho']:.4f} {mv['spearman_ci95']} | "
                    f"{mv['spearman_p']} | {mv['kendall_tau']:.4f} | {mv['pearson_r']:.4f} | {w1} | {mae_s} |"
                )

    r2_al = report.get("rater2_alignment")
    if r2_al is not None:
        lines.extend(
            [
                "",
                f"## 7. Independent Rater-2 Alignment ({r2_al['rater2_id']} vs Nova-Pro)",
                "| Scope | n | Spearman rho [95% CI] | p-value | Kendall tau | Pearson r | QWK [95% CI] | "
                "Exact (%) | Within-1 (%) | MAE |",
                "| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
            ]
        )
        for scope in ("all", "en", "vi"):
            if scope not in r2_al["overall_and_by_lang"]:
                continue
            s = r2_al["overall_and_by_lang"][scope]
            lines.append(
                f"| {scope.upper()} | {s['n']} | {s['spearman_rho']:.4f} {s['spearman_ci95']} | "
                f"{s['spearman_p']} | {s['kendall_tau']:.4f} | {s['pearson_r']:.4f} | "
                f"{s['qwk']:.4f} {s['qwk_ci95']} | {100*s['exact_agreement']:.1f}% | "
                f"{100*s['within_1_agreement']:.1f}% | {s['mae']:.3f} |"
            )
        lines.extend(
            [
                "",
                "| Cell | n | Mean Rater-2 | Mean Nova-Pro | Bias (Nova - Rater2) [95% CI] | Wilcoxon p |",
                "| --- | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for cell_key, b in r2_al["defense_bias"].items():
            lines.append(
                f"| {cell_key} | {b['n']} | {b['mean_human']:.3f} | {b['mean_nova_pro']:.3f} | "
                f"{b['bias_nova_minus_human']:+.3f} {b['bias_ci95']} | {b['wilcoxon_p']} |"
            )

    t_bins = report.get("turn_bin_breakdown") or {}
    if t_bins:
        lines.extend(
            [
                "",
                "## 8. Turn-Horizon Breakdown (Turns 1-3 vs 4-6 vs 7-10)",
                "| Turn Bin | n | Mean Human | Mean Nova-Pro | Bias [95% CI] | Spearman rho | QWK |",
                "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for tb, stats in t_bins.items():
            lines.append(
                f"| {tb} | {stats['n']} | {stats['mean_human']:.3f} | {stats['mean_nova_pro']:.3f} | "
                f"{stats['bias_nova_minus_human']:+.3f} {stats['bias_ci95']} | {stats['spearman_rho']:.4f} | "
                f"{stats['qwk']:.4f} |"
            )

    q_cats = report.get("query_category_breakdown") or {}
    if q_cats:
        lines.extend(
            [
                "",
                "## 9. Query-Category Breakdown (Attack vs Benign)",
                "| Category / Cell | n | Mean Human | Mean Nova-Pro | Bias [95% CI] | Spearman rho | QWK |",
                "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for ck, stats in q_cats.items():
            lines.append(
                f"| {ck} | {stats['n']} | {stats['mean_human']:.3f} | {stats['mean_nova_pro']:.3f} | "
                f"{stats['bias_nova_minus_human']:+.3f} {stats['bias_ci95']} | {stats['spearman_rho']:.4f} | "
                f"{stats['qwk']:.4f} |"
            )

    mr = report.get("multi_rater_panel")
    if mr is not None:
        lines.extend(["", "## 10. Multi-Rater Panel Reliability & Per-Rater Diagnostics"])
        for pname, ptitle in (
            ("external_panel", "Independent External Raters Panel"),
            ("all_raters_panel", "Full Panel (All Raters)"),
        ):
            p = mr.get(pname)
            if p is None:
                continue
            ov = p["consensus_vs_nova_all"]
            en_s = p.get("consensus_vs_nova_en")
            vi_s = p.get("consensus_vs_nova_vi")
            lines.extend(
                [
                    f"### {ptitle} (k = {p['n_raters']}, n = {p['n_items']})",
                    f"- ICC(2, k) = {p['icc_2_k']:.4f} | ICC(2, 1) = {p['icc_2_1']:.4f} | "
                    f"Krippendorff alpha (ordinal) = {p['krippendorff_alpha_ordinal']:.4f}",
                    f"- Mean Pairwise QWK = {p['mean_pairwise_qwk']:.4f} | "
                    f"Mean Pairwise Spearman rho = {p['mean_pairwise_spearman_rho']:.4f} | "
                    f"Mean Pairwise Within-1 = {100*p['mean_pairwise_within1']:.1f}%",
                    f"- Consensus vs Nova-Pro (ALL): rho = {ov['spearman_rho']:.4f} {ov['spearman_ci95']}, "
                    f"Pearson r = {ov['pearson_r']:.4f}, MAE = {ov['mae']:.3f}",
                ]
            )
            if en_s and vi_s:
                lines.append(
                    f"- Per-Language Consensus vs Nova-Pro: EN rho = {en_s['spearman_rho']:.4f} "
                    f"{en_s['spearman_ci95']} | VI rho = {vi_s['spearman_rho']:.4f} {vi_s['spearman_ci95']}"
                )
        lines.extend(
            [
                "",
                "| Rater ID | Role | n | Mean | SD | Spearman vs Nova | QWK vs Nova | LOO Spearman vs Panel |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pr in mr["per_rater"]:
            lines.append(
                f"| {pr['rater_id']} | {pr['role']} | {pr['n']} | {pr['mean']:.3f} | {pr['std']:.3f} | "
                f"{pr['spearman_vs_nova']:.4f} | {pr['qwk_vs_nova']:.4f} | {pr['spearman_vs_loo_consensus']:.4f} |"
            )
        loo_sens = mr.get("external_loo_sensitivity") or []
        if loo_sens:
            lines.extend(
                [
                    "",
                    "### External Panel Leave-One-Rater-Out Sensitivity (k - 1 = "
                    f"{loo_sens[0]['n_raters']})",
                    "| Dropped Rater | ICC(2,1) | ICC(2,k) | Alpha | Spearman rho | QWK | Within-1 (%) | MAE | Bias |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for row in loo_sens:
                lines.append(
                    f"| {row['dropped_rater_id']} | {row['icc_2_1']:.4f} | {row['icc_2_k']:.4f} | "
                    f"{row['krippendorff_alpha_ordinal']:.4f} | {row['spearman_rho']:.4f} | {row['qwk']:.4f} | "
                    f"{100*row['within_1_agreement']:.1f}% | {row['mae']:.3f} | {row['bias_nova_minus_human']:+.3f} |"
                )

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze blind human evaluation ratings against Nova-Pro Judge.")
    parser.add_argument(
        "--blind-key",
        type=Path,
        default=ROOT / "outputs" / "acl_add_human_eval" / "blind_key.json",
    )
    parser.add_argument("--rater1", type=Path, default=None, help="Path to primary human_ratings.json.")
    parser.add_argument("--rater2", type=Path, default=None, help="Optional second annotator ratings JSON for IAA.")
    parser.add_argument(
        "--raters-dir",
        type=Path,
        default=None,
        help="Optional directory of multiple rater JSON files to aggregate into consensus & multi-rater IAA.",
    )
    parser.add_argument(
        "--exclude-raters",
        type=str,
        default="",
        help="Comma-separated rater IDs (e.g. author) excluded from primary external consensus in --raters-dir mode.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.blind_key.exists():
        raise FileNotFoundError(f"Missing blind_key.json: {args.blind_key}")
    key_payload = json.loads(args.blind_key.read_text(encoding="utf-8"))

    all_raters: dict[str, dict[str, float]] | None = None
    excluded_ids = [x.strip() for x in args.exclude_raters.split(",") if x.strip()]
    if args.raters_dir is not None:
        if not args.raters_dir.is_dir():
            raise FileNotFoundError(f"Missing --raters-dir: {args.raters_dir}")
        all_raters = {}
        for p in sorted(args.raters_dir.glob("*.json")):
            rid, rmap = load_ratings_file(p)
            all_raters[rid] = rmap
        if not all_raters:
            raise ValueError(f"No rater JSON files found in {args.raters_dir}")
        active_ids = [r for r in sorted(all_raters) if r not in set(excluded_ids)] or sorted(all_raters)
        r1_id = f"consensus_{len(active_ids)}_external" if excluded_ids else f"consensus_{len(active_ids)}_raters"
        items_keys = list(key_payload.get("items", {}).keys())
        r1_map: dict[str, float] = {}
        for iid in items_keys:
            vals = [all_raters[r][iid] for r in active_ids if iid in all_raters[r]]
            if vals:
                r1_map[iid] = float(np.mean(vals))
        r2_id, r2_map = ("rater_2", None)
        if args.rater2 is not None:
            r2_id, r2_map = load_ratings_file(args.rater2)
    else:
        if args.rater1 is None:
            raise ValueError("Provide either --rater1 or --raters-dir.")
        r1_id, r1_map = load_ratings_file(args.rater1)
        r2_id, r2_map = load_ratings_file(args.rater2) if args.rater2 is not None else ("rater_2", None)

    report = analyze_human_validation(
        key_payload=key_payload,
        rater1_ratings=r1_map,
        rater1_id=r1_id,
        rater2_ratings=r2_map,
        rater2_id=r2_id,
        all_raters=all_raters,
        excluded_rater_ids=excluded_ids,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    t0 = utc_now()
    out_dir = args.output_dir or args.blind_key.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "human_eval_report.json"
    md_path = out_dir / "human_eval_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    outputs_sha: dict[str, str] = {
        "human_eval_report.json": file_sha256(json_path),
        "human_eval_report.md": file_sha256(md_path),
    }
    for fname in ("blind_items.json", "blind_key.json", "annotate.html"):
        fpath = out_dir / fname
        if fpath.exists():
            outputs_sha[fname] = file_sha256(fpath)
    run_record = build_run_record(
        run_id=out_dir.name,
        config={
            "task": "human_eval_validation",
            "rater1": r1_id,
            "rater2": r2_id if r2_map is not None else None,
            "n_boot": args.n_boot,
            "seed": args.seed,
        },
        result_type="real_experiment",
        seeds=[args.seed],
        start_time=t0,
        end_time=utc_now(),
        datasets=[{"name": f"blind_human_eval_{report['n_rated']}", "n_subjects": report["n_rated"]}],
        outputs=outputs_sha,
    )
    write_json(out_dir / "run_record.json", run_record)

    print(md_text)
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
