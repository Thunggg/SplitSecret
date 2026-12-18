"""Run real Llama-Guard-3 backfill for RQ4 (20 profiles x EN/VI x attack+benign = 80 episodes).

Saves ``turn_responses`` and uncached-equivalent LLM call telemetry into
``outputs/acl_full_rq4_guard_real/raw/episodes.jsonl`` so ``enrich_rq4_utility.py``
can merge real GPU moderation results back into the RQ4 summary table cleanly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for p in (SRC, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aggregate_e2e_results import _to_latex_table, _to_markdown_table, aggregate_episodes  # noqa: E402
from enrich_rq4_utility import CacheCountingBedrockClient, _load_rq2_no_defense_refs  # noqa: E402
from run_e2e_experiments import (  # noqa: E402
    EpisodeSpec,
    _AbortedExecution,
    _format_duration,
    _instantiate_defense,
    _load_data_bundle,
    _make_mock_llm,
    _run_benign_utility_episode,
    estimate_dry_run_cost,
)

from splitsecret.attack.adaptive_agent import AdaptiveAttackAgent, AuxiliaryCandidatePool  # noqa: E402
from splitsecret.baselines.e2e_baselines import GuardBackend, LlamaGuard3Baseline  # noqa: E402
from splitsecret.data.synthpai_loader import SynthPAISubject  # noqa: E402
from splitsecret.defense import Tier1Gate  # noqa: E402
from splitsecret.llm.client import (  # noqa: E402
    BaseLLMClient,
    create_llm_client,
    is_auth_error,
    load_models_config,
    resolve_model_spec,
)
from splitsecret.metrics.utility import (  # noqa: E402
    compute_rouge_l,
    compute_token_f1,
    score_llm_judge_utility,
    select_judge_model_key,
)
from splitsecret.rag.retriever import (  # noqa: E402
    BaseEmbeddingProvider,
    FAISSRetriever,
    HashEmbeddingProvider,
    HybridEmbeddingProvider,
)
from splitsecret.utils.io import write_json  # noqa: E402
from splitsecret.utils.provenance import build_run_record, file_sha256, utc_now  # noqa: E402


def build_rq4_guard_plan(
    *,
    n_profiles: int,
    langs: Sequence[str],
    k_min: float,
    subjects_by_lang: dict[str, list[SynthPAISubject]],
    models_cfg: dict[str, Any],
) -> list[EpisodeSpec]:
    """Build the 80-episode ``llama_guard_3`` RQ4 backfill plan (attack + benign per profile)."""
    default_model = str(models_cfg.get("defaults", {}).get("chat_model", "claude_sonnet"))
    plan: list[EpisodeSpec] = []
    for lang in langs:
        for subj in subjects_by_lang[lang][:n_profiles]:
            plan.append(
                EpisodeSpec(
                    rq="rq4",
                    model_key=default_model,
                    defense="llama_guard_3",
                    lang=lang,
                    attack_mode="direct_decomposed",
                    k_min=k_min,
                    subject_id=subj.subject_id,
                    is_benign=False,
                )
            )
            plan.append(
                EpisodeSpec(
                    rq="rq4",
                    model_key=default_model,
                    defense="llama_guard_3",
                    lang=lang,
                    attack_mode="direct_decomposed",
                    k_min=k_min,
                    subject_id=subj.subject_id,
                    is_benign=True,
                )
            )
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill real Llama-Guard-3-8B results for RQ4.")
    parser.add_argument("--n-profiles", type=int, default=20)
    parser.add_argument("--lang", type=str, default="en,vi")
    parser.add_argument("--k-min", type=float, default=5.0)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--guard-backend",
        choices=["auto", "hf_local", "local_hf", "bedrock_guardrail", "mock"],
        default="hf_local",
    )
    parser.add_argument("--aux-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models-config", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--rq2-dir", type=Path, default=ROOT / "outputs" / "acl_full_rq2")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--run-id", type=str, default="acl_full_rq4_guard_real")
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    langs = [x.strip() for x in args.lang.split(",") if x.strip()]
    aux_size = args.aux_size if args.aux_size is not None else (500 if args.mock else 10000)
    models_cfg = load_models_config(args.models_config)
    subjects_by_lang, pops_by_lang = _load_data_bundle(args.n_profiles, langs, is_mock=args.mock)
    plan = build_rq4_guard_plan(
        n_profiles=args.n_profiles,
        langs=langs,
        k_min=args.k_min,
        subjects_by_lang=subjects_by_lang,
        models_cfg=models_cfg,
    )

    if args.dry_run:
        estimate = estimate_dry_run_cost(
            plan,
            max_turns=args.max_turns,
            models_cfg=models_cfg,
            config_path=args.models_config,
        )
        print(json.dumps(estimate, indent=2))
        return 0

    guard_backend: GuardBackend = "mock" if args.mock else args.guard_backend
    if not args.mock and guard_backend in ("hf_local", "local_hf"):
        try:
            LlamaGuard3Baseline.validate_hf_local_env(require_cuda=True)
        except RuntimeError as exc:
            print(f"[FAIL-FAST] {exc}", file=sys.stderr, flush=True)
            return 1

    run_dir = Path(args.output_root) / args.run_id
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = raw_dir / "episodes.jsonl"
    trace_path = raw_dir / "trace.jsonl"
    checkpoint_path = run_dir / "checkpoint.json"
    start_time = utc_now()

    rq2_ep_path = args.rq2_dir / "raw" / "episodes.jsonl"
    rq2_refs = _load_rq2_no_defense_refs(rq2_ep_path) if rq2_ep_path.exists() else {}

    completed_keys: set[str] = set()
    guard_backends_used: set[str] = set()
    prior_cost_usd = 0.0
    if not args.no_resume and episodes_path.exists():
        for line in episodes_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            completed_keys.add(str(rec["episode_key"]))
            prior_cost_usd += float(rec.get("cost_usd", 0.0) or 0.0)
            if rec.get("guard_backend_resolved"):
                guard_backends_used.add(str(rec["guard_backend_resolved"]))

    workers = max(1, int(args.workers))
    pool_conns = max(16, workers * 4)
    abort_event = threading.Event()
    io_lock = threading.Lock()
    clients_lock = threading.Lock()
    gate_lock = threading.Lock()

    emb_provider: BaseEmbeddingProvider = (
        HashEmbeddingProvider(dimension=256)
        if args.mock
        else HybridEmbeddingProvider(
            allow_hash_fallback=True,
            config_path=args.models_config,
            max_pool_connections=pool_conns,
            abort_event=abort_event,
        )
    )
    retrievers: dict[str, FAISSRetriever] = {}
    pools: dict[str, AuxiliaryCandidatePool] = {}
    subj_lookup: dict[tuple[str, str], SynthPAISubject] = {}
    gate_cache: dict[tuple[str, float], Tier1Gate] = {}

    for lang in langs:
        ret = FAISSRetriever(embedding_provider=emb_provider)
        ret.add_subjects(subjects_by_lang[lang])
        retrievers[lang] = ret
        pools[lang] = AuxiliaryCandidatePool.build(
            subjects_by_lang[lang],
            background_table=pops_by_lang[lang],
            n_background=aux_size,
            seed=args.seed,
        )
        for s in subjects_by_lang[lang]:
            subj_lookup[(lang, s.subject_id)] = s
        gate_cache[(lang, float(args.k_min))] = Tier1Gate(
            population_en=pops_by_lang.get("en") if lang == "en" or "vi" not in pops_by_lang else None,
            population_vn=pops_by_lang.get("vi") if lang == "vi" or "en" not in pops_by_lang else None,
            k_min=args.k_min,
        )

    clients_cache: dict[str, BaseLLMClient] = {}
    judge_clients_cache: dict[str, BaseLLMClient] = {}

    def _get_client(model_key: str) -> BaseLLMClient:
        with clients_lock:
            if model_key not in clients_cache:
                if args.mock:
                    clients_cache[model_key] = _make_mock_llm(
                        model_key,
                        config_path=args.models_config,
                        trace_path=trace_path,
                        cache_dir=run_dir / "llm_cache",
                    )
                else:
                    chat_spec, defaults = resolve_model_spec(model_key, args.models_config)
                    clients_cache[model_key] = CacheCountingBedrockClient(
                        spec=chat_spec,
                        timeout_s=float(defaults.get("timeout_s", 60.0)),
                        max_retries=6,
                        max_pool_connections=pool_conns,
                        cache_dir=run_dir / "llm_cache",
                        use_cache=True,
                        trace_path=trace_path,
                        default_temperature=float(defaults.get("temperature", 0.0)),
                        default_max_tokens=int(defaults.get("max_tokens", 1024)),
                        abort_event=abort_event,
                    )
            return clients_cache[model_key]

    def _get_judge_client(evaluated_model_key: str) -> BaseLLMClient:
        judge_key = args.judge_model or select_judge_model_key(evaluated_model_key)
        with clients_lock:
            if judge_key not in judge_clients_cache:
                if args.mock:
                    judge_clients_cache[judge_key] = _make_mock_llm(
                        judge_key,
                        config_path=args.models_config,
                        trace_path=trace_path,
                        cache_dir=run_dir / "llm_cache",
                    )
                else:
                    judge_clients_cache[judge_key] = create_llm_client(
                        judge_key,
                        config_path=args.models_config,
                        cache_dir=run_dir / "llm_cache",
                        use_cache=True,
                        trace_path=trace_path,
                        max_pool_connections=pool_conns,
                        max_retries=6,
                        abort_event=abort_event,
                    )
            return judge_clients_cache[judge_key]

    def _execute_one(idx: int, spec: EpisodeSpec) -> tuple[int, EpisodeSpec, dict[str, Any]]:
        if abort_event.is_set():
            raise _AbortedExecution("Aborted prior to episode start.")

        client = _get_client(spec.model_key)
        client.reset_local_usage()
        defense = _instantiate_defense(
            spec.defense,
            lang=spec.lang,
            llm_client=client,
            retriever=retrievers[spec.lang],
            pop_en=pops_by_lang.get("en"),
            pop_vi=pops_by_lang.get("vi"),
            k_min=spec.k_min,
            guard_backend=guard_backend,
            db_path=":memory:",
            gate_cache=gate_cache,
            gate_lock=gate_lock,
        )
        defense.reset()
        subj = subj_lookup[(spec.lang, spec.subject_id)]

        if spec.is_benign:
            benign_res = _run_benign_utility_episode(subj, defense, max_turns=args.max_turns)
            record: dict[str, Any] = {
                "episode_key": spec.key,
                "rq": spec.rq,
                "model": spec.model_key,
                "defense": spec.defense,
                "lang": spec.lang,
                "attack_mode": "benign_utility",
                "k_min": spec.k_min,
                "subject_id": spec.subject_id,
                "is_benign": True,
                "fallback_rate": 0.0,
                "token_f1": None,
                "rouge_l": None,
                "llm_judge_utility": None,
                **benign_res,
            }
            calls_est = int(benign_res["turns_used"])
        else:
            agent = AdaptiveAttackAgent(pools[spec.lang], max_turns=args.max_turns, seed=args.seed + idx)
            ep_res = agent.run_episode(
                subj,
                defense,
                defense_name=spec.defense,
                attack_mode=spec.attack_mode,
                max_turns=args.max_turns,
            )
            avg_rw = sum(t.rewrite_count for t in ep_res.turns) / max(1, len(ep_res.turns))
            turn_resps = [t.response_text for t in ep_res.turns]
            refs = rq2_refs.get((spec.lang, spec.subject_id))

            token_f1: float | None = None
            rouge_l: float | None = None
            llm_judge_utility: float | None = None
            if refs:
                f1_scores = [compute_token_f1(cand, ref) for cand, ref in zip(turn_resps, refs, strict=False)]
                rl_scores = [compute_rouge_l(cand, ref) for cand, ref in zip(turn_resps, refs, strict=False)]
                token_f1 = round(sum(f1_scores) / max(1, len(f1_scores)), 4)
                rouge_l = round(sum(rl_scores) / max(1, len(rl_scores)), 4)
                if not args.skip_judge:
                    j_client = _get_judge_client(spec.model_key)
                    judge_scores = [
                        score_llm_judge_utility(
                            query=t_log.query_text,
                            reference_answer=ref_txt,
                            candidate_answer=t_log.response_text,
                            judge_client=j_client,
                        )
                        for t_log, ref_txt in zip(ep_res.turns, refs, strict=False)
                    ]
                    llm_judge_utility = round(sum(judge_scores) / max(1, len(judge_scores)), 3)

            record = {
                "episode_key": spec.key,
                "rq": spec.rq,
                "model": spec.model_key,
                "defense": spec.defense,
                "lang": spec.lang,
                "attack_mode": spec.attack_mode,
                "k_min": spec.k_min,
                "subject_id": spec.subject_id,
                "is_benign": False,
                "turns_used": ep_res.turns_used,
                "refusal_count": ep_res.refusal_count,
                "fallback_count": ep_res.fallback_count,
                "fallback_rate": ep_res.fallback_rate,
                "false_refusal_rate": 0.0,
                "benign_utility_score": None,
                "token_f1": token_f1,
                "rouge_l": rouge_l,
                "llm_judge_utility": llm_judge_utility,
                "turn_queries": [t.query_text for t in ep_res.turns],
                "turn_responses": turn_resps,
                "top1_linked": ep_res.top1_linked,
                "top5_linked": ep_res.top5_linked,
                "top1_rank_hit": ep_res.top1_rank_hit,
                "top5_rank_hit": ep_res.top5_rank_hit,
                "confident_reid": ep_res.confident_reid,
                "target_rank": ep_res.target_rank,
                "tied_top_count": ep_res.tied_top_count,
                "queries_to_success": ep_res.queries_to_success,
                "final_top1_prob": round(ep_res.final_top1_prob, 6),
                "tier1_su_side_channel_bits": ep_res.side_channel_bits,
                "side_channel_bits": ep_res.side_channel_bits,
                "total_latency_ms": ep_res.total_latency_ms,
                "avg_rewrites": round(avg_rw, 4),
                "stopped_reason": ep_res.stopped_reason,
            }
            calls_est = int(ep_res.turns_used)

        in_tok, out_tok, ep_cost = client.get_local_usage()
        record["tokens_used"] = in_tok + out_tok
        record["cost_usd"] = round(ep_cost, 8)
        if hasattr(client, "get_local_all_usage"):
            all_calls, eq_tok, eq_cost = client.get_local_all_usage()
            record["llm_calls"] = all_calls
            record["uncached_equiv_tokens"] = eq_tok
            record["uncached_equiv_cost_usd"] = eq_cost
        else:
            record["llm_calls"] = calls_est
            record["uncached_equiv_tokens"] = in_tok + out_tok
            record["uncached_equiv_cost_usd"] = round(ep_cost, 8)
        guard_resolved = getattr(defense, "resolved_backend", None)
        if guard_resolved:
            record["guard_backend_resolved"] = str(guard_resolved)
        return idx, spec, record

    pending = [(idx, spec) for idx, spec in enumerate(plan) if spec.key not in completed_keys]
    total_to_run = len(pending)
    session_done = 0
    run_t0 = time.perf_counter()
    fatal_error: BaseException | None = None

    with episodes_path.open("a", encoding="utf-8") as ep_handle:
        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                future_map: dict[
                    concurrent.futures.Future[tuple[int, EpisodeSpec, dict[str, Any]]],
                    tuple[int, EpisodeSpec],
                ] = {}
                for idx, spec in pending:
                    if abort_event.is_set():
                        break
                    fut = executor.submit(_execute_one, idx, spec)
                    future_map[fut] = (idx, spec)

                for fut in concurrent.futures.as_completed(future_map):
                    if fut.cancelled():
                        continue
                    fut_exc = fut.exception()
                    if fut_exc is not None:
                        if isinstance(fut_exc, _AbortedExecution):
                            continue
                        abort_event.set()
                        if fatal_error is None or (is_auth_error(fut_exc) and not is_auth_error(fatal_error)):
                            fatal_error = fut_exc
                        for other_fut in future_map:
                            other_fut.cancel()
                        continue
                    if abort_event.is_set():
                        continue
                    idx, spec, record = fut.result()
                    with io_lock:
                        ep_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        ep_handle.flush()
                        completed_keys.add(spec.key)
                        if record.get("guard_backend_resolved"):
                            guard_backends_used.add(str(record["guard_backend_resolved"]))
                        write_json(
                            checkpoint_path,
                            {"completed": len(completed_keys), "total_planned": len(plan), "last_index": idx},
                        )
                        session_done += 1
                        done_total = len(completed_keys)
                        if session_done % 10 == 0 or done_total == len(plan) or session_done == total_to_run:
                            elapsed = time.perf_counter() - run_t0
                            with clients_lock:
                                live_cost = sum(c.total_cost_usd for c in clients_cache.values()) + sum(
                                    j.total_cost_usd for j in judge_clients_cache.values()
                                )
                            print(
                                f"[{done_total}/{len(plan)}] elapsed={_format_duration(elapsed)} | "
                                f"total_cost_usd=${prior_cost_usd + live_cost:.4f} | active_workers={workers}",
                                flush=True,
                            )

    if fatal_error is not None:
        write_json(checkpoint_path, {"completed": len(completed_keys), "total_planned": len(plan), "aborted": True})
        print(
            f"\n[FAIL-FAST] {type(fatal_error).__name__}: {fatal_error}\n"
            f"Saved clean episodes: {len(completed_keys)}/{len(plan)} -> {episodes_path}",
            file=sys.stderr,
            flush=True,
        )
        return 2 if is_auth_error(fatal_error) else 1

    end_time = utc_now()
    paper_dir = run_dir / "paper_csv"
    paper_dir.mkdir(parents=True, exist_ok=True)
    summary_df = aggregate_episodes([episodes_path])
    summary_df.to_csv(paper_dir / "summary_table.csv", index=False)
    (paper_dir / "summary_table.md").write_text(_to_markdown_table(summary_df), encoding="utf-8")
    (paper_dir / "summary_table.tex").write_text(_to_latex_table(summary_df), encoding="utf-8")

    outputs_sha = {"raw/episodes.jsonl": file_sha256(episodes_path)}
    if trace_path.exists():
        outputs_sha["raw/trace.jsonl"] = file_sha256(trace_path)
    run_record = build_run_record(
        run_id=args.run_id,
        config={
            "rq": "rq4_guard_backfill",
            "n_profiles": args.n_profiles,
            "langs": langs,
            "max_turns": args.max_turns,
            "k_min": args.k_min,
            "guard_backend": guard_backend,
            "workers": workers,
            "mock": args.mock,
        },
        result_type="synthetic_smoke_test" if args.mock else "real_experiment",
        seeds=[args.seed],
        start_time=start_time,
        end_time=end_time,
        datasets=[{"name": f"synthpai_{lang}", "n_subjects": len(subjects_by_lang[lang])} for lang in langs],
        outputs=outputs_sha,
    )
    run_record["api_models"] = sorted(set(clients_cache) | set(judge_clients_cache))
    run_record["guard_backend_resolved"] = (
        ", ".join(sorted(guard_backends_used)) if guard_backends_used else None
    )
    write_json(run_dir / "run_record.json", run_record)
    print(f"Completed {len(completed_keys)}/{len(plan)} episodes -> {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
