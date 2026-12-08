"""Enrich RQ4 summary tables against RQ2 ``no_defense`` references and audit cache-free LLM call counts.

Strictly read-only with respect to ``outputs/acl_full_rq2/raw/`` and ``outputs/acl_full_rq4/raw/``.
Replays RQ4 episodes against ``acl_full_rq4/llm_cache`` to recover exact turn-level candidate
responses and uncached-equivalent LLM call/token/cost totals, scores ``token_f1``, ``rouge_l``,
and ``llm_judge_utility`` against RQ2 ``no_defense`` references, and writes:
- ``outputs/acl_full_rq4/paper_csv/summary_table_enriched.csv``
- ``outputs/acl_full_rq4/paper_csv/summary_table_enriched.md``
- ``outputs/acl_full_rq4/paper_csv/summary_table_enriched.tex``
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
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
from run_e2e_experiments import (  # noqa: E402
    _instantiate_defense,
    _load_data_bundle,
    _run_benign_utility_episode,
    build_experiment_plan,
)

from splitsecret.attack.adaptive_agent import AdaptiveAttackAgent, AuxiliaryCandidatePool  # noqa: E402
from splitsecret.defense import Tier1Gate  # noqa: E402
from splitsecret.llm.client import (  # noqa: E402
    BedrockLLMClient,
    LLMResponse,
    load_models_config,
    resolve_model_spec,
)
from splitsecret.metrics.utility import (  # noqa: E402
    compute_rouge_l,
    compute_token_f1,
    score_llm_judge_utility,
    select_judge_model_key,
)
from splitsecret.rag.retriever import FAISSRetriever, HybridEmbeddingProvider  # noqa: E402


class CacheCountingBedrockClient(BedrockLLMClient):
    """Bedrock client that counts every logical LLM call & cost even on disk-cache hits."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._all_local = threading.local()

    def reset_local_usage(self) -> None:
        super().reset_local_usage()
        self._all_local.calls = 0
        self._all_local.tokens = 0
        self._all_local.cost_usd = 0.0

    def get_local_all_usage(self) -> tuple[int, int, float]:
        return (
            int(getattr(self._all_local, "calls", 0)),
            int(getattr(self._all_local, "tokens", 0)),
            round(float(getattr(self._all_local, "cost_usd", 0.0)), 8),
        )

    def _record_telemetry(self, response: LLMResponse, messages: Sequence[dict[str, str]]) -> None:
        super()._record_telemetry(response, messages)
        self._all_local.calls = int(getattr(self._all_local, "calls", 0)) + 1
        self._all_local.tokens = int(getattr(self._all_local, "tokens", 0)) + response.total_tokens
        self._all_local.cost_usd = round(
            float(getattr(self._all_local, "cost_usd", 0.0)) + response.cost_usd,
            8,
        )


def _load_rq2_no_defense_refs(rq2_episodes_path: Path) -> dict[tuple[str, str], list[str]]:
    refs: dict[tuple[str, str], list[str]] = {}
    for line in rq2_episodes_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if (
            rec.get("defense") == "no_defense"
            and rec.get("attack_mode") == "direct_decomposed"
            and isinstance(rec.get("turn_responses"), list)
        ):
            refs[(str(rec["lang"]), str(rec["subject_id"]))] = [str(x) for x in rec["turn_responses"]]
    return refs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enrich RQ4 table with RQ2 no_defense utility references.")
    parser.add_argument("--rq4-dir", type=Path, default=ROOT / "outputs" / "acl_full_rq4")
    parser.add_argument("--rq2-dir", type=Path, default=ROOT / "outputs" / "acl_full_rq2")
    parser.add_argument("--models-config", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--n-profiles", type=int, default=20)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--aux-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    rq4_ep_path = args.rq4_dir / "raw" / "episodes.jsonl"
    rq2_ep_path = args.rq2_dir / "raw" / "episodes.jsonl"
    cache_dir = args.rq4_dir / "llm_cache"
    out_dir = args.rq4_dir / "paper_csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    refs_by_subj = _load_rq2_no_defense_refs(rq2_ep_path)
    raw_records = {
        rec["episode_key"]: rec
        for line in rq4_ep_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for rec in [json.loads(line)]
    }

    models_cfg = load_models_config(args.models_config)
    langs = ["en", "vi"]
    subjects_by_lang, pops_by_lang = _load_data_bundle(args.n_profiles, langs, is_mock=False)
    plan = build_experiment_plan(
        rq="rq4",
        n_profiles=args.n_profiles,
        langs=langs,
        k_min=5.0,
        subjects_by_lang=subjects_by_lang,
        models_cfg=models_cfg,
    )

    emb_provider = HybridEmbeddingProvider(
        allow_hash_fallback=True,
        config_path=args.models_config,
        max_pool_connections=max(16, args.workers * 4),
    )
    retrievers: dict[str, FAISSRetriever] = {}
    pools: dict[str, AuxiliaryCandidatePool] = {}
    subj_lookup = {}
    gate_cache: dict[tuple[str, float], Tier1Gate] = {}

    for lang in langs:
        ret = FAISSRetriever(embedding_provider=emb_provider)
        ret.add_subjects(subjects_by_lang[lang])
        retrievers[lang] = ret
        pools[lang] = AuxiliaryCandidatePool.build(
            subjects_by_lang[lang],
            background_table=pops_by_lang[lang],
            n_background=args.aux_size,
            seed=args.seed,
        )
        for s in subjects_by_lang[lang]:
            subj_lookup[(lang, s.subject_id)] = s
        for k_val in (3.0, 5.0, 10.0):
            gate_cache[(lang, k_val)] = Tier1Gate(
                population_en=pops_by_lang.get("en") if lang == "en" else None,
                population_vn=pops_by_lang.get("vi") if lang == "vi" else None,
                k_min=k_val,
            )

    defaults_val = str(models_cfg["defaults"]["chat_model"])
    chat_spec, defaults = resolve_model_spec(defaults_val, args.models_config)
    chat_client = CacheCountingBedrockClient(
        spec=chat_spec,
        timeout_s=float(defaults.get("timeout_s", 60.0)),
        max_retries=6,
        max_pool_connections=max(16, args.workers * 4),
        cache_dir=cache_dir,
        use_cache=True,
        trace_path=None,  # keep raw/trace.jsonl untouched
        default_temperature=float(defaults.get("temperature", 0.0)),
        default_max_tokens=int(defaults.get("max_tokens", 1024)),
    )

    judge_key = select_judge_model_key(defaults_val)
    judge_spec, _ = resolve_model_spec(judge_key, args.models_config)
    judge_client = CacheCountingBedrockClient(
        spec=judge_spec,
        timeout_s=float(defaults.get("timeout_s", 60.0)),
        max_retries=6,
        max_pool_connections=max(16, args.workers * 4),
        cache_dir=cache_dir,
        use_cache=True,
        trace_path=out_dir / "enrich_judge_trace.jsonl",
        default_temperature=0.0,
        default_max_tokens=int(defaults.get("max_tokens", 1024)),
    )

    gate_lock = threading.Lock()
    tl = threading.local()

    def _get_analyzer() -> Any | None:
        if not hasattr(tl, "analyzer"):
            try:
                from presidio_analyzer import AnalyzerEngine

                tl.analyzer = AnalyzerEngine()
            except Exception:
                tl.analyzer = None
        return tl.analyzer

    def _eval_one(idx: int, spec: Any) -> dict[str, Any]:
        orig = dict(raw_records[spec.key])
        chat_client.reset_local_usage()
        analyzer = _get_analyzer() if spec.defense == "presidio" else None
        defense = _instantiate_defense(
            spec.defense,
            lang=spec.lang,
            llm_client=chat_client,
            retriever=retrievers[spec.lang],
            pop_en=pops_by_lang.get("en"),
            pop_vi=pops_by_lang.get("vi"),
            k_min=spec.k_min,
            guard_backend="mock",
            db_path=":memory:",
            gate_cache=gate_cache,
            gate_lock=gate_lock,
            presidio_analyzer=analyzer,
        )
        try:
            defense.reset()
            subj = subj_lookup[(spec.lang, spec.subject_id)]
            if spec.is_benign:
                _run_benign_utility_episode(subj, defense, max_turns=args.max_turns)
                calls, eq_tok, eq_cost = chat_client.get_local_all_usage()
                orig["token_f1"] = None
                orig["rouge_l"] = None
                orig["llm_judge_utility"] = None
                orig["llm_calls"] = calls
                orig["uncached_equiv_tokens"] = eq_tok
                orig["uncached_equiv_cost_usd"] = eq_cost
                return orig

            agent = AdaptiveAttackAgent(pools[spec.lang], max_turns=args.max_turns, seed=args.seed + idx)
            ep_res = agent.run_episode(
                subj,
                defense,
                defense_name=spec.defense,
                attack_mode=spec.attack_mode,
                max_turns=args.max_turns,
            )
            calls, eq_tok, eq_cost = chat_client.get_local_all_usage()
            cand_turns = [t.response_text for t in ep_res.turns]
            ref_turns = refs_by_subj.get((spec.lang, spec.subject_id), cand_turns)

            f1_scores = [compute_token_f1(c, r) for c, r in zip(cand_turns, ref_turns, strict=False)]
            rl_scores = [compute_rouge_l(c, r) for c, r in zip(cand_turns, ref_turns, strict=False)]
            orig["token_f1"] = round(sum(f1_scores) / max(1, len(f1_scores)), 4)
            orig["rouge_l"] = round(sum(rl_scores) / max(1, len(rl_scores)), 4)

            if not args.skip_judge:
                j_scores = [
                    score_llm_judge_utility(
                        query=t_log.query_text,
                        reference_answer=ref_txt,
                        candidate_answer=t_log.response_text,
                        judge_client=judge_client,
                    )
                    for t_log, ref_txt in zip(ep_res.turns, ref_turns, strict=False)
                ]
                orig["llm_judge_utility"] = round(sum(j_scores) / max(1, len(j_scores)), 3)

            orig["llm_calls"] = calls
            orig["uncached_equiv_tokens"] = eq_tok
            orig["uncached_equiv_cost_usd"] = eq_cost
            return orig
        finally:
            if hasattr(defense, "ledger") and hasattr(defense.ledger, "close"):
                defense.ledger.close()

    enriched_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_eval_one, idx, spec) for idx, spec in enumerate(plan)]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            enriched_rows.append(fut.result())
            if done_i % 60 == 0 or done_i == len(plan):
                print(f"[enrich_rq4] {done_i}/{len(plan)} episodes processed", flush=True)

    # Aggregate into enriched summary table without altering raw/episodes.jsonl
    enriched_jsonl = out_dir / ".tmp_enriched_episodes.jsonl"
    enriched_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in enriched_rows) + "\n",
        encoding="utf-8",
    )
    try:
        base_summary = aggregate_episodes([enriched_jsonl])
    finally:
        enriched_jsonl.unlink(missing_ok=True)

    df_all = pd.DataFrame(enriched_rows)
    extra_rows: list[dict[str, Any]] = []
    for (rq, defense, model, lang, k_min), sub in df_all.groupby(
        ["rq", "defense", "model", "lang", "k_min"],
        sort=True,
    ):
        atk = sub[~sub["is_benign"].astype(bool)]
        extra_rows.append(
            {
                "rq": rq,
                "defense": defense,
                "model": model,
                "lang": lang,
                "k_min": k_min,
                "mean_llm_calls_per_episode": round(float(sub["llm_calls"].mean()), 2),
                "attack_llm_calls_per_ep": round(float(atk["llm_calls"].mean()), 2) if len(atk) else 0.0,
                "uncached_equiv_tokens": int(sub["uncached_equiv_tokens"].sum()),
                "uncached_equiv_cost_usd": round(float(sub["uncached_equiv_cost_usd"].sum()), 4),
            }
        )
    merged = base_summary.merge(pd.DataFrame(extra_rows), on=["rq", "defense", "model", "lang", "k_min"], how="left")

    csv_path = out_dir / "summary_table_enriched.csv"
    md_path = out_dir / "summary_table_enriched.md"
    tex_path = out_dir / "summary_table_enriched.tex"
    merged.to_csv(csv_path, index=False)
    md_path.write_text(_to_markdown_table(merged), encoding="utf-8")
    tex_path.write_text(_to_latex_table(merged), encoding="utf-8")
    print(f"Wrote {csv_path}, {md_path}, {tex_path} ({len(merged)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
