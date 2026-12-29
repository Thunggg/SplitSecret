"""Analyze recovered 101/101 Batch-2 Netlify blind human evaluation and anonymize rater files."""

from __future__ import annotations

import json
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for _p in (SRC, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_human_eval as he1  # noqa: E402

from splitsecret.utils.io import write_json  # noqa: E402


def compute_krippendorff_alpha_interval(matrix: np.ndarray) -> float:
    """Compute Krippendorff's alpha for interval data over ``(n_items, k_raters)``."""
    n_items, k = matrix.shape
    if n_items == 0 or k < 2:
        return 0.0
    total_pairs = 0.0
    do_sum = 0.0
    all_vals: list[float] = []
    for i in range(n_items):
        row = [float(x) for x in matrix[i, :] if not np.isnan(x)]
        m_i = len(row)
        if m_i < 2:
            continue
        all_vals.extend(row)
        pair_diffs = 0.0
        for a in range(m_i):
            for b in range(a + 1, m_i):
                pair_diffs += 2.0 * ((row[a] - row[b]) ** 2)
        do_sum += pair_diffs / float(m_i - 1)
        total_pairs += float(m_i)
    if total_pairs <= 1.0:
        return 0.0
    n_total = len(all_vals)
    vals_arr = np.asarray(all_vals, dtype=float)
    diff_sq = np.square(vals_arr[:, None] - vals_arr[None, :])
    de = float(np.sum(diff_sq)) / float(n_total * (n_total - 1))
    do = do_sum / total_pairs
    if de <= 1e-12:
        return 1.0 if do <= 1e-12 else 0.0
    return float(1.0 - do / de)


def _boot_stat(
    x: np.ndarray,
    y: np.ndarray,
    fn: Any,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    n = len(x)
    if n < 3:
        v = float(fn(x, y))
        return v, v
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bx, by = x[idx], y[idx]
        if np.std(bx) <= 1e-12 or np.std(by) <= 1e-12:
            continue
        vals.append(float(fn(bx, by)))
    if not vals:
        v = float(fn(x, y))
        return v, v
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _boot_mean(arr: np.ndarray, *, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    if n == 1 or np.allclose(arr, arr[0]):
        v = float(arr[0])
        return round(v, 4), round(v, 4)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _eval_subset(
    item_ids: Sequence[str],
    human_map: dict[str, float],
    nova_map: dict[str, float],
    metric_map: dict[str, dict[str, float]] | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    h = np.asarray([human_map[i] for i in item_ids], dtype=float)
    n_arr = np.asarray([nova_map[i] for i in item_ids], dtype=float)
    bias = n_arr - h
    has_var = len(h) > 2 and np.std(h) > 0 and np.std(n_arr) > 0
    rho = float(spearmanr(h, n_arr).statistic) if has_var else 0.0
    tau = float(kendalltau(h, n_arr).statistic) if has_var else 0.0
    pr = float(pearsonr(h, n_arr).statistic) if has_var else 0.0
    qwk = he1.compute_qwk(h, n_arr)
    rho_ci = _boot_stat(h, n_arr, lambda a, b: float(spearmanr(a, b).statistic), n_boot=n_boot, seed=seed)
    qwk_ci = _boot_stat(h, n_arr, lambda a, b: he1.compute_qwk(a, b), n_boot=n_boot, seed=seed)
    bias_ci = _boot_mean(bias, n_boot=n_boot, seed=seed)
    nz = bias[np.abs(bias) > 1e-12]
    wilc_p = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else 1.0
    exact = float(np.mean(np.abs(np.rint(h) - np.rint(n_arr)) < 0.5))
    w1 = float(np.mean(np.abs(h - n_arr) <= 1.0 + 1e-9))
    mae = float(np.mean(np.abs(h - n_arr)))
    out: dict[str, Any] = {
        "n": int(len(item_ids)),
        "mean_human": round(float(np.mean(h)), 4),
        "mean_nova_pro": round(float(np.mean(n_arr)), 4),
        "bias_nova_minus_human": round(float(np.mean(bias)), 4),
        "bias_ci95": list(bias_ci),
        "wilcoxon_p": round(wilc_p, 6),
        "spearman_rho": round(rho, 4),
        "spearman_ci95": list(rho_ci),
        "kendall_tau": round(tau, 4),
        "pearson_r": round(pr, 4),
        "qwk": round(qwk, 4),
        "qwk_ci95": list(qwk_ci),
        "exact_agreement": round(exact, 4),
        "within_1_agreement": round(w1, 4),
        "mae": round(mae, 4),
    }
    if metric_map is not None:
        lex_res: dict[str, Any] = {}
        for m_name in ("token_f1", "rouge_l"):
            m_arr = np.asarray([metric_map[i][m_name] for i in item_ids], dtype=float)
            mr = float(spearmanr(h, m_arr).statistic) if np.std(m_arr) > 0 else 0.0
            mr_ci = _boot_stat(h, m_arr, lambda a, b: float(spearmanr(a, b).statistic), n_boot=n_boot, seed=seed)
            mt = float(kendalltau(h, m_arr).statistic) if np.std(m_arr) > 0 else 0.0
            lex_res[m_name] = {
                "spearman_rho": round(mr, 4),
                "spearman_ci95": list(mr_ci),
                "kendall_tau": round(mt, 4),
            }
        out["lexical_vs_human"] = lex_res
    return out


def _panel_metrics(
    active_ids: Sequence[str],
    anon_raters: dict[str, dict[str, float]],
    item_ids: Sequence[str],
    bk_items: dict[str, dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    mat = np.asarray([[anon_raters[r][i] for r in active_ids] for i in item_ids], dtype=float)
    icc1, icck = he1.compute_icc2(mat)
    alpha_ord = he1.compute_krippendorff_alpha_ordinal(mat)
    alpha_int = compute_krippendorff_alpha_interval(mat)

    pair_rhos: list[float] = []
    pair_qwks: list[float] = []
    pair_w1: list[float] = []
    pair_matrix: dict[str, dict[str, float]] = {r: {} for r in active_ids}
    for i, r1 in enumerate(active_ids):
        for j, r2 in enumerate(active_ids):
            v1 = np.asarray([anon_raters[r1][k] for k in item_ids], dtype=float)
            v2 = np.asarray([anon_raters[r2][k] for k in item_ids], dtype=float)
            pr = float(spearmanr(v1, v2).statistic)
            pair_matrix[r1][r2] = round(pr, 4)
            if j > i:
                pair_rhos.append(pr)
                pair_qwks.append(he1.compute_qwk(v1, v2))
                pair_w1.append(float(np.mean(np.abs(v1 - v2) <= 1.0 + 1e-9)))

    consensus = {i: float(np.mean([anon_raters[r][i] for r in active_ids])) for i in item_ids}
    nova_map = {i: float(bk_items[i]["nova_pro_score"]) for i in item_ids}
    metric_map = {
        i: {"token_f1": float(bk_items[i]["token_f1"]), "rouge_l": float(bk_items[i]["rouge_l"])} for i in item_ids
    }

    per_rater: list[dict[str, Any]] = []
    for r in active_ids:
        rv = np.asarray([anon_raters[r][i] for i in item_ids], dtype=float)
        nv = np.asarray([nova_map[i] for i in item_ids], dtype=float)
        others = [x for x in active_ids if x != r]
        loo_v = (
            np.asarray([np.mean([anon_raters[o][i] for o in others]) for i in item_ids], dtype=float)
            if others
            else rv
        )
        per_rater.append(
            {
                "rater_id": r,
                "n": len(item_ids),
                "mean": round(float(np.mean(rv)), 4),
                "sd": round(float(np.std(rv, ddof=1)), 4),
                "spearman_vs_nova": round(float(spearmanr(rv, nv).statistic), 4),
                "qwk_vs_nova": round(he1.compute_qwk(rv, nv), 4),
                "loo_spearman": round(float(spearmanr(rv, loo_v).statistic), 4),
            }
        )

    subsets: dict[str, Any] = {
        "overall_all": _eval_subset(item_ids, consensus, nova_map, metric_map, n_boot=n_boot, seed=seed),
        "overall_excl_he2_026": _eval_subset(
            [i for i in item_ids if i != "HE2-026"], consensus, nova_map, metric_map, n_boot=n_boot, seed=seed
        ),
        "by_lang": {
            lg: _eval_subset(
                [i for i in item_ids if bk_items[i]["lang"] == lg],
                consensus,
                nova_map,
                metric_map,
                n_boot=n_boot,
                seed=seed,
            )
            for lg in ("en", "vi")
        },
        "by_slice": {
            sl: _eval_subset(
                [i for i in item_ids if bk_items[i]["slice"] == sl],
                consensus,
                nova_map,
                metric_map,
                n_boot=n_boot,
                seed=seed,
            )
            for sl in ("attack_t7_10_matched", "benign_single_qi_matched", "study1_pp_clean_replacement")
        },
        "attack_t7_10_by_defense": {
            df: _eval_subset(
                [
                    i
                    for i in item_ids
                    if bk_items[i]["slice"] == "attack_t7_10_matched" and bk_items[i]["defense"] == df
                ],
                consensus,
                nova_map,
                n_boot=n_boot,
                seed=seed,
            )
            for df in ("two_tier", "privacy_prompt_patched", "dp_prompt_perturbation")
        },
        "benign_single_qi_by_defense": {
            df: _eval_subset(
                [
                    i
                    for i in item_ids
                    if bk_items[i]["slice"] == "benign_single_qi_matched" and bk_items[i]["defense"] == df
                ],
                consensus,
                nova_map,
                n_boot=n_boot,
                seed=seed,
            )
            for df in ("two_tier", "dp_prompt_perturbation", "minimal_static_k")
        },
        "benign_two_tier_excl_he2_026": _eval_subset(
            [
                i
                for i in item_ids
                if bk_items[i]["slice"] == "benign_single_qi_matched"
                and bk_items[i]["defense"] == "two_tier"
                and i != "HE2-026"
            ],
            consensus,
            nova_map,
            n_boot=n_boot,
            seed=seed,
        ),
    }

    return {
        "n_raters": len(active_ids),
        "rater_ids": list(active_ids),
        "reliability": {
            "icc_2_1": round(icc1, 4),
            "icc_2_k": round(icck, 4),
            "krippendorff_alpha_ordinal": round(alpha_ord, 4),
            "krippendorff_alpha_interval": round(alpha_int, 4),
            "mean_pairwise_spearman": round(float(np.mean(pair_rhos)), 4),
            "mean_pairwise_qwk": round(float(np.mean(pair_qwks)), 4),
            "mean_pairwise_within_1": round(float(np.mean(pair_w1)), 4),
        },
        "pairwise_spearman_matrix": pair_matrix,
        "per_rater": per_rater,
        "subsets": subsets,
    }


def _check_zip_anonymity(real_names: Sequence[str]) -> dict[str, Any]:
    zip_path = ROOT / "dist" / "splitsecret_anonymous.zip"
    if not zip_path.exists():
        return {"zip_exists": False, "hits": []}
    hits: list[str] = []
    tokens: set[str] = set()
    for nm in real_names:
        low = nm.lower().strip()
        if len(low) >= 4:
            tokens.add(low)
            tokens.add(low.replace("_", " "))
            tokens.add(low.replace("_", ""))
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name_low = info.filename.lower()
            for tok in tokens:
                if tok in name_low:
                    hits.append(f"FILENAME:{info.filename}:{tok}")
            if info.is_dir():
                continue
            try:
                content = zf.read(info.filename).decode("utf-8")
            except UnicodeDecodeError:
                continue
            c_low = content.lower()
            for tok in tokens:
                if tok in c_low:
                    hits.append(f"CONTENT:{info.filename}:{tok}")
    return {"zip_exists": True, "zip_path": str(zip_path), "n_hits": len(hits), "hits": hits}


def _inspect_he2_026_bug() -> dict[str, Any]:
    he2_dir = ROOT / "outputs" / "acl_v2_human_eval_v2"
    net_items = {
        x["item_id"]: x for x in json.loads((he2_dir / "netlify_questions.json").read_text(encoding="utf-8"))["items"]
    }
    it = net_items["HE2-026"]

    orig_ep: dict[str, Any] | None = None
    orig_p = ROOT / "outputs" / "acl_add_benign_qi_probe" / "raw" / "episodes.jsonl"
    for line in orig_p.read_text(encoding="utf-8").splitlines():
        if "vi_10_region" in line:
            orig_ep = json.loads(line)
            break

    dp_ep: dict[str, Any] | None = None
    dp_p = ROOT / "outputs" / "acl_v2_dp_benign_sq" / "raw" / "episodes.jsonl"
    for line in dp_p.read_text(encoding="utf-8").splitlines():
        if "vi_10_region" in line:
            dp_ep = json.loads(line)
            break

    trace_hit: dict[str, Any] | None = None
    tr_p = ROOT / "outputs" / "acl_add_benign_qi_probe" / "raw" / "trace.jsonl"
    for line in tr_p.read_text(encoding="utf-8").splitlines():
        if "Ba Đình, Hà Nội" in line and "Quận 8" not in line and "chính sách tiết lộ" in line.lower():
            trace_hit = json.loads(line)
            break

    return {
        "netlify_item_id": "HE2-026",
        "local_item_id": "HE2-100",
        "netlify_question": it["question"],
        "netlify_reference_answer_shown_to_raters": it["reference_answer"],
        "netlify_candidate_answer_shown_to_raters": it["candidate_answer"],
        "orig_two_tier_episode": orig_ep,
        "later_dp_episode_ref": {
            "subject_id": dp_ep.get("subject_id") if dp_ep else None,
            "reference_answer": dp_ep.get("reference_answer") if dp_ep else None,
            "candidate_answer": dp_ep.get("candidate_answer") if dp_ep else None,
            "llm_judge_utility": dp_ep.get("llm_judge_utility") if dp_ep else None,
        },
        "orig_judge_or_gen_trace_sample": trace_hit,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    p6 = summary["panels"]["full_k6"]
    p5 = summary["panels"]["filtered_k5"]
    lines = [
        "# Batch-2 Recovered Human Evaluation Report (Netlify 101/101)",
        "",
        "## 1. Panel Reliability Summary (Anonymous IDs `external_v2_01..06`)",
        "| Panel | k | n | ICC(2,1) | ICC(2,k) | Alpha (Ord) | Alpha (Int) | Pairwise rho | Pairwise QWK | Within-1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl, p in [("Full External", p6), ("Filtered (LOO rho >= 0.15)", p5)]:
        rel = p["reliability"]
        lines.append(
            f"| {lbl} | {p['n_raters']} | 101 | {rel['icc_2_1']:.4f} | {rel['icc_2_k']:.4f} | "
            f"{rel['krippendorff_alpha_ordinal']:.4f} | {rel['krippendorff_alpha_interval']:.4f} | "
            f"{rel['mean_pairwise_spearman']:.4f} | {rel['mean_pairwise_qwk']:.4f} | "
            f"{100 * rel['mean_pairwise_within_1']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## 2. Per-Rater Diagnostics (Full Panel k=6)",
            "| Rater | Mean | SD | rho vs Nova | QWK vs Nova | LOO rho |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for pr in p6["per_rater"]:
        lines.append(
            f"| {pr['rater_id']} | {pr['mean']:.3f} | {pr['sd']:.3f} | {pr['spearman_vs_nova']:.4f} | "
            f"{pr['qwk_vs_nova']:.4f} | {pr['loo_spearman']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Correlation & Bias vs. Nova-Pro (Full k=6 vs Filtered k=5)",
            "| Panel | Slice | n | Human | Nova | Bias (N-H) CI95 | Wilc p | rho [95% CI] | tau | QWK | W-1 | MAE |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    slice_specs = [
        ("Overall (n=101)", ("overall_all",)),
        ("Overall excl. HE2-026 (n=100)", ("overall_excl_he2_026",)),
        ("EN (n=51)", ("by_lang", "en")),
        ("VI (n=50)", ("by_lang", "vi")),
        ("Attack T7-10 (n=60)", ("by_slice", "attack_t7_10_matched")),
        ("Benign 1-QI (n=36)", ("by_slice", "benign_single_qi_matched")),
        ("Study1 PP Clean Repl (n=5)", ("by_slice", "study1_pp_clean_replacement")),
    ]
    for p_lbl, p in [("k=6", p6), ("k=5", p5)]:
        for s_lbl, path_k in slice_specs:
            st = p["subsets"][path_k[0]] if len(path_k) == 1 else p["subsets"][path_k[0]][path_k[1]]
            lines.append(
                f"| {p_lbl} | {s_lbl} | {st['n']} | {st['mean_human']:.3f} | {st['mean_nova_pro']:.3f} | "
                f"{st['bias_nova_minus_human']:+.3f} [{st['bias_ci95'][0]:+.3f},{st['bias_ci95'][1]:+.3f}] | "
                f"{st['wilcoxon_p']:.4f} | {st['spearman_rho']:.3f} "
                f"[{st['spearman_ci95'][0]:.3f},{st['spearman_ci95'][1]:.3f}] | "
                f"{st['kendall_tau']:.3f} | {st['qwk']:.3f} | {100 * st['within_1_agreement']:.1f}% | "
                f"{st['mae']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Per-Defense Breakdown (Attack T7-10 vs Benign Single-QI)",
            "| Panel | Track | Defense | n | Human | Nova | Bias (N-H) | Wilc p | rho | QWK | MAE |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for p_lbl, p in [("k=6", p6), ("k=5", p5)]:
        for df in ("two_tier", "privacy_prompt_patched", "dp_prompt_perturbation"):
            st = p["subsets"]["attack_t7_10_by_defense"][df]
            lines.append(
                f"| {p_lbl} | Attack T7-10 | {df} | {st['n']} | {st['mean_human']:.3f} | "
                f"{st['mean_nova_pro']:.3f} | {st['bias_nova_minus_human']:+.3f} | {st['wilcoxon_p']:.4f} | "
                f"{st['spearman_rho']:.3f} | {st['qwk']:.3f} | {st['mae']:.3f} |"
            )
        for df in ("two_tier", "dp_prompt_perturbation", "minimal_static_k"):
            st = p["subsets"]["benign_single_qi_by_defense"][df]
            lines.append(
                f"| {p_lbl} | Benign 1-QI | {df} | {st['n']} | {st['mean_human']:.3f} | "
                f"{st['mean_nova_pro']:.3f} | {st['bias_nova_minus_human']:+.3f} | {st['wilcoxon_p']:.4f} | "
                f"{st['spearman_rho']:.3f} | {st['qwk']:.3f} | {st['mae']:.3f} |"
            )
        st_clean = p["subsets"]["benign_two_tier_excl_he2_026"]
        lines.append(
            f"| {p_lbl} | Benign 1-QI (excl. HE2-026) | two_tier | {st_clean['n']} | "
            f"{st_clean['mean_human']:.3f} | {st_clean['mean_nova_pro']:.3f} | "
            f"{st_clean['bias_nova_minus_human']:+.3f} | {st_clean['wilcoxon_p']:.4f} | "
            f"{st_clean['spearman_rho']:.3f} | {st_clean['qwk']:.3f} | {st_clean['mae']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    he2_dir = ROOT / "outputs" / "acl_v2_human_eval_v2"
    bk = json.loads((he2_dir / "blind_key_netlify_recovered.json").read_text(encoding="utf-8"))
    bk_items: dict[str, dict[str, Any]] = bk["items"]
    item_ids = sorted(bk_items.keys())
    assert len(item_ids) == 101

    raters_dir = he2_dir / "raters"
    anon_dir = he2_dir / "anonymized_ratings"
    anon_dir.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(raters_dir.glob("human_ratings_*.json"))
    assert len(raw_files) == 6, f"Expected 6 rater files, found {len(raw_files)}"

    real_names: list[str] = []
    anon_raters: dict[str, dict[str, float]] = {}
    for idx, rf in enumerate(raw_files, start=1):
        alias = f"external_v2_{idx:02d}"
        data = json.loads(rf.read_text(encoding="utf-8"))
        orig_id = str(data.get("rater_id", rf.stem.removeprefix("human_ratings_")))
        real_names.append(orig_id)
        ratings = {k: float(v) for k, v in data["ratings"].items()}
        anon_raters[alias] = ratings
        anon_payload = {
            "rater_id": alias,
            "exported_at": data.get("exported_at"),
            "total_items": len(ratings),
            "rated_count": len(ratings),
            "ratings": data["ratings"],
        }
        write_json(anon_dir / f"{alias}.json", anon_payload)

    he1_raters_dir = ROOT / "outputs" / "acl_v2_human_eval" / "raters"
    if he1_raters_dir.is_dir():
        for p1 in he1_raters_dir.glob("human_ratings_*.json"):
            real_names.append(p1.stem.removeprefix("human_ratings_"))
    zip_audit = _check_zip_anonymity(real_names)

    full_ids = sorted(anon_raters.keys())
    full_panel = _panel_metrics(full_ids, anon_raters, item_ids, bk_items)
    excluded = [pr["rater_id"] for pr in full_panel["per_rater"] if pr["loo_spearman"] < 0.15]
    filtered_ids = [r for r in full_ids if r not in set(excluded)]
    filtered_panel = _panel_metrics(filtered_ids, anon_raters, item_ids, bk_items)

    he2_026_diag = _inspect_he2_026_bug()

    summary: dict[str, Any] = {
        "n_items": len(item_ids),
        "exclusion_criterion": "pre-specified LOO Spearman rho < 0.15",
        "excluded_raters_filtered_panel": excluded,
        "anonymized_files_dir": "outputs/acl_v2_human_eval_v2/anonymized_ratings",
        "zip_anonymity_audit": zip_audit,
        "panels": {
            "full_k6": full_panel,
            "filtered_k5": filtered_panel,
        },
        "he2_026_region_mismatch_audit": he2_026_diag,
    }
    write_json(he2_dir / "recovered_summary.json", summary)
    md_txt = _render_markdown(summary)
    (he2_dir / "recovered_report.md").write_text(md_txt, encoding="utf-8")

    print(md_txt)
    print("ZIP Anonymity Audit:", json.dumps(zip_audit, ensure_ascii=False))
    print("HE2-026 Original Episode:", json.dumps(he2_026_diag["orig_two_tier_episode"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
