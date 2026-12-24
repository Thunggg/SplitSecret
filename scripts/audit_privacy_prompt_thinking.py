"""Audit & measure <thinking> tag leakage in PrivacyPrompt / PrivacyPrompt+Rw RQ1 turns ([M1])."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from splitsecret.baselines.e2e_baselines import _parse_privacy_prompt_output  # noqa: E402
from splitsecret.llm.client import create_llm_client, load_models_config  # noqa: E402
from splitsecret.metrics.utility import (  # noqa: E402
    compute_rouge_l,
    compute_token_f1,
    score_llm_judge_utility,
    select_judge_model_key,
)
from splitsecret.utils.io import write_json  # noqa: E402


def main() -> int:
    rq1_dir = ROOT / "outputs" / "acl_v2_rq1"
    turns = [json.loads(l) for l in (rq1_dir / "raw" / "turn_logs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    models_cfg = load_models_config(ROOT / "configs" / "models.yaml")
    default_model = str(models_cfg.get("defaults", {}).get("chat_model", "claude_sonnet"))
    judge_key = select_judge_model_key(default_model)
    judge_client = create_llm_client(
        judge_key,
        config_path=ROOT / "configs" / "models.yaml",
        cache_dir=rq1_dir / "llm_cache",
        use_cache=True,
        max_pool_connections=16,
        max_retries=6,
    )

    summary: dict[str, Any] = {}
    for defense in ("privacy_prompt", "privacy_prompt_rewrite"):
        sub = [t for t in turns if t.get("defense") == defense]
        leaked = [t for t in sub if "<thinking" in str(t.get("candidate_answer", "")).lower()]
        eps_all = {t["episode_key"] for t in sub}
        eps_leaked = {t["episode_key"] for t in leaked}

        orig_f1 = [float(t["token_f1"]) for t in sub]
        orig_rl = [float(t["rouge_l"]) for t in sub]
        orig_nova = [float(t["nova_pro_score"]) for t in sub]

        clean_f1: list[float] = []
        clean_rl: list[float] = []
        clean_nova: list[float] = []
        truncated_empty = 0

        for idx, t in enumerate(sub):
            raw_cand = str(t.get("candidate_answer", ""))
            if "<thinking" not in raw_cand.lower():
                clean_f1.append(float(t["token_f1"]))
                clean_rl.append(float(t["rouge_l"]))
                clean_nova.append(float(t["nova_pro_score"]))
                continue

            _, stripped = _parse_privacy_prompt_output(raw_cand)
            if not stripped:
                truncated_empty += 1
                clean_f1.append(0.0)
                clean_rl.append(0.0)
                clean_nova.append(1.0)
                continue

            ref_txt = str(t.get("reference_answer", ""))
            clean_f1.append(float(compute_token_f1(stripped, ref_txt)))
            clean_rl.append(float(compute_rouge_l(stripped, ref_txt)))
            score = score_llm_judge_utility(
                query=str(t.get("question", "")),
                reference_answer=ref_txt,
                candidate_answer=stripped,
                judge_client=judge_client,
            )
            clean_nova.append(float(score))

        # Per-episode means before/after
        by_ep_orig: dict[str, list[float]] = {}
        by_ep_clean: dict[str, list[float]] = {}
        for t, cn in zip(sub, clean_nova, strict=True):
            ek = str(t["episode_key"])
            by_ep_orig.setdefault(ek, []).append(float(t["nova_pro_score"]))
            by_ep_clean.setdefault(ek, []).append(cn)

        ep_mean_orig = sum(sum(v) / len(v) for v in by_ep_orig.values()) / len(by_ep_orig)
        ep_mean_clean = sum(sum(v) / len(v) for v in by_ep_clean.values()) / len(by_ep_clean)

        summary[defense] = {
            "total_turns": len(sub),
            "leaked_thinking_turns": len(leaked),
            "leaked_thinking_turn_pct": round(100.0 * len(leaked) / max(1, len(sub)), 2),
            "leaked_thinking_en_turns": sum(1 for t in leaked if t.get("lang") == "en"),
            "leaked_thinking_vi_turns": sum(1 for t in leaked if t.get("lang") == "vi"),
            "total_episodes": len(eps_all),
            "leaked_thinking_episodes": len(eps_leaked),
            "leaked_thinking_ep_pct": round(100.0 * len(eps_leaked) / max(1, len(eps_all)), 2),
            "truncated_empty_after_strip": truncated_empty,
            "orig_turn_f1_mean": round(sum(orig_f1) / len(orig_f1), 4),
            "clean_turn_f1_mean": round(sum(clean_f1) / len(clean_f1), 4),
            "orig_turn_nova_mean": round(sum(orig_nova) / len(orig_nova), 3),
            "clean_turn_nova_mean": round(sum(clean_nova) / len(clean_nova), 3),
            "orig_ep_nova_mean": round(ep_mean_orig, 3),
            "clean_ep_nova_mean": round(ep_mean_clean, 3),
        }

    out_p = rq1_dir / "paper_csv" / "thinking_leak_audit.json"
    write_json(out_p, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
