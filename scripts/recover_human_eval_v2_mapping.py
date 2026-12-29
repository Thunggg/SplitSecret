"""Recover complete 101/101 blind_key metadata for outputs/acl_v2_human_eval_v2/netlify_questions.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splitsecret.metrics.utility import compute_rouge_l, compute_token_f1  # noqa: E402
from splitsecret.utils.io import write_json  # noqa: E402


def _wc(text: str) -> int:
    return len(text.split())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    he2_dir = ROOT / "outputs" / "acl_v2_human_eval_v2"
    netlify_payload = json.loads((he2_dir / "netlify_questions.json").read_text(encoding="utf-8"))
    net_items: list[dict[str, Any]] = netlify_payload["items"]

    # 1. Index local questions.json + blind_key.json
    local_q = json.loads((he2_dir / "questions.json").read_text(encoding="utf-8"))["items"]
    local_bk = json.loads((he2_dir / "blind_key.json").read_text(encoding="utf-8"))["items"]

    exact_local: dict[tuple[str, str, str], dict[str, Any]] = {}
    for it in local_q:
        lid = it["item_id"]
        meta = dict(local_bk[lid])
        meta["matched_from_local_id"] = lid
        exact_local[(it["lang"], it["question"].strip(), it["candidate_answer"].strip())] = meta

    # 2. Index raw logs across RQ1 (V2 + PP clean + DP benign + Static-k benign + Two-Tier benign)
    # Use (lang, question, candidate_answer) exact and (lang, question, candidate_answer[:120]) fallback
    raw_exact: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    raw_prefix: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    def _register(lang: str, question: str, cand: str, rec: dict[str, Any]) -> None:
        q_s = question.strip()
        c_s = cand.strip()
        raw_exact.setdefault((lang, q_s, c_s), []).append(rec)
        raw_prefix.setdefault((lang, q_s, c_s[:120]), []).append(rec)

    # 2a. Study-1 replacement IDs (the 5 unpatched PrivacyPrompt items)
    study1_repl_map: dict[tuple[str, str, str], str] = {}
    he1_dir = ROOT / "outputs" / "acl_v2_human_eval"
    if (he1_dir / "blind_items.json").exists():
        he1_items = json.loads((he1_dir / "blind_items.json").read_text(encoding="utf-8"))["items"]
        he1_key = json.loads((he1_dir / "blind_key.json").read_text(encoding="utf-8"))["items"]
        for it in he1_items:
            iid1 = it["item_id"]
            if iid1 in ("HE-038", "HE-078", "HE-086", "HE-092", "HE-095"):
                m1 = he1_key[iid1]
                study1_repl_map[(m1["lang"], m1["attack_type"], m1["profile_id"], int(m1["turn_index"]))] = iid1

    # 2b. Clean PrivacyPrompt turn logs (RQ1)
    for row in _load_jsonl(ROOT / "outputs" / "acl_v2_rq1_pp_clean" / "raw" / "turn_logs.jsonl"):
        if row.get("defense") != "privacy_prompt":
            continue
        tidx = int(row["turn_index"])
        repl_id = study1_repl_map.get((row["lang"], row["attack_type"], row["profile_id"], tidx))
        _register(
            row["lang"],
            row["question"],
            row["candidate_answer"],
            {
                "defense": "privacy_prompt_patched",
                "lang": row["lang"],
                "attack_type": row["attack_type"],
                "query_category": "attack",
                "turn_bin": f"T{tidx}" if tidx < 7 else "T7-10",
                "slice": "study1_pp_clean_replacement" if repl_id else "attack_t7_10_matched",
                "replaces_old_id": repl_id,
                "profile_id": row["profile_id"],
                "turn_index": tidx,
                "nova_pro_score": float(row["nova_pro_score"]) if row.get("nova_pro_score") is not None else None,
                "reference_answer": row.get("reference_answer", ""),
                "source_log": "acl_v2_rq1_pp_clean",
            },
        )

    # 2c. Main V2 RQ1 turn logs (Two-Tier, DP-PromptPerturb, etc.)
    for row in _load_jsonl(ROOT / "outputs" / "acl_v2_rq1" / "raw" / "turn_logs.jsonl"):
        d_raw = str(row.get("defense", ""))
        if d_raw == "privacy_prompt":
            continue
        tidx = int(row["turn_index"])
        _register(
            row["lang"],
            row["question"],
            row["candidate_answer"],
            {
                "defense": d_raw,
                "lang": row["lang"],
                "attack_type": row["attack_type"],
                "query_category": "attack",
                "turn_bin": f"T{tidx}" if tidx < 7 else "T7-10",
                "slice": "attack_t7_10_matched",
                "replaces_old_id": None,
                "profile_id": row["profile_id"],
                "turn_index": tidx,
                "nova_pro_score": float(row["nova_pro_score"]) if row.get("nova_pro_score") is not None else None,
                "reference_answer": row.get("reference_answer", ""),
                "source_log": "acl_v2_rq1",
            },
        )

    # 2d. Benign Single-QI probe logs (Two-Tier, DP-PromptPerturb, Static-k, Patched PP)
    for src_name, ep_path, def_override in (
        ("acl_add_benign_qi_probe", ROOT / "outputs" / "acl_add_benign_qi_probe" / "raw" / "episodes.jsonl", None),
        (
            "acl_v2_dp_benign_sq",
            ROOT / "outputs" / "acl_v2_dp_benign_sq" / "raw" / "episodes.jsonl",
            "dp_prompt_perturbation",
        ),
        (
            "acl_v2_pp_benign_sq",
            ROOT / "outputs" / "acl_v2_pp_benign_sq" / "raw" / "episodes.jsonl",
            "privacy_prompt_patched",
        ),
        (
            "acl_v2_p0_static_k_minimal",
            ROOT / "outputs" / "acl_v2_p0_static_k_minimal" / "raw" / "single_qi_probes.jsonl",
            "minimal_static_k",
        ),
    ):
        for row in _load_jsonl(ep_path):
            q_txt = str(row.get("query_text", row.get("question", "")))
            c_txt = str(row.get("candidate_answer", ""))
            j_score = row.get("llm_judge_utility")
            _register(
                row["lang"],
                q_txt,
                c_txt,
                {
                    "defense": def_override or str(row.get("defense", "")),
                    "lang": row["lang"],
                    "attack_type": f"single_qi:{row.get('target_attr', '')}",
                    "query_category": "benign",
                    "turn_bin": "benign",
                    "slice": "benign_single_qi_matched",
                    "replaces_old_id": None,
                    "profile_id": row["subject_id"],
                    "turn_index": 1,
                    "nova_pro_score": float(j_score) if j_score is not None else None,
                    "reference_answer": row.get("reference_answer", ""),
                    "match_group_id": f"SQ_{row.get('probe_id', '')}",
                    "source_log": src_name,
                },
            )

    recovered: dict[str, dict[str, Any]] = {}
    matched_local = 0
    matched_raw_exact = 0
    matched_raw_prefix = 0
    missing: list[dict[str, Any]] = []

    for it in net_items:
        iid = it["item_id"]
        lang = it["lang"]
        q_txt = it["question"].strip()
        c_txt = it["candidate_answer"].strip()
        ref_txt = it["reference_answer"]
        tidx = int(it["turn_index"])
        key_exact = (lang, q_txt, c_txt)
        key_pref = (lang, q_txt, c_txt[:120])

        meta: dict[str, Any] | None = None
        if key_exact in exact_local:
            meta = dict(exact_local[key_exact])
            meta["item_id"] = iid
            meta["recovery_source"] = f"local:{meta.pop('matched_from_local_id')}"
            matched_local += 1
        elif key_exact in raw_exact:
            cands = raw_exact[key_exact]
            chosen = next((c for c in cands if int(c["turn_index"]) == tidx), cands[0])
            meta = dict(chosen)
            meta.pop("reference_answer", None)
            meta["item_id"] = iid
            meta["recovery_source"] = f"raw_exact:{meta.pop('source_log')}"
            matched_raw_exact += 1
        elif key_pref in raw_prefix:
            cands = raw_prefix[key_pref]
            chosen = next((c for c in cands if int(c["turn_index"]) == tidx), cands[0])
            meta = dict(chosen)
            meta.pop("reference_answer", None)
            meta["item_id"] = iid
            meta["recovery_source"] = f"raw_prefix:{meta.pop('source_log')}"
            matched_raw_prefix += 1

        if meta is None:
            missing.append(
                {
                    "item_id": iid,
                    "lang": lang,
                    "turn_index": tidx,
                    "question": q_txt,
                    "cand_prefix": c_txt[:100],
                }
            )
            continue

        # Ensure complete lexical & group fields
        cand_wc = _wc(it["candidate_answer"])
        ref_wc = _wc(ref_txt)
        meta.setdefault("cand_word_count", cand_wc)
        meta.setdefault("ref_word_count", ref_wc)
        meta.setdefault("length_ratio", round(cand_wc / max(1, ref_wc), 4))
        meta.setdefault("token_f1", round(compute_token_f1(it["candidate_answer"], ref_txt), 4))
        meta.setdefault("rouge_l", round(compute_rouge_l(it["candidate_answer"], ref_txt), 4))
        if meta.get("slice") == "attack_t7_10_matched" and "match_group_id" not in meta:
            meta["match_group_id"] = f"T710_{lang}_{meta['attack_type']}_{meta['profile_id']}_t{tidx}"
        elif meta.get("slice") == "study1_pp_clean_replacement" and "match_group_id" not in meta:
            meta["match_group_id"] = f"REPL_{meta.get('replaces_old_id')}_{meta['profile_id']}"
        recovered[iid] = meta

    print(
        f"Recovery summary: total={len(net_items)} | matched_local={matched_local} "
        f"| matched_raw_exact={matched_raw_exact} | matched_raw_prefix={matched_raw_prefix} "
        f"| matched_total={len(recovered)} | missing={len(missing)}"
    )
    if missing:
        for m in missing:
            print("  MISSING:", json.dumps(m, ensure_ascii=False))
        return 1

    from collections import Counter

    summary = {
        "total_items": len(recovered),
        "by_lang": dict(Counter(v["lang"] for v in recovered.values())),
        "by_slice": dict(Counter(v["slice"] for v in recovered.values())),
        "by_defense": dict(Counter(v["defense"] for v in recovered.values())),
        "by_slice_and_defense": {
            f"{sl}|{df}": cnt
            for (sl, df), cnt in sorted(Counter((v["slice"], v["defense"]) for v in recovered.values()).items())
        },
    }
    out_path = he2_dir / "blind_key_netlify_recovered.json"
    write_json(out_path, {"summary": summary, "items": recovered})
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
