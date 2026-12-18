"""M6 Sensitivity Sweep: Tier-1 Coverage Threshold (tau_cov) & Tier-2 Evidence Thresholds.

Evaluates sensitivity around the default SplitSecret operating point:
  - Tier-1 min_coverage tau_cov in {0.85, 0.95 (default), 0.99}
  - Tier-2 evidence thresholds (total / peak / label_prob):
      strict  = (0.50, 0.60, 0.25)
      default = (0.60, 0.70, 0.30)
      loose   = (0.70, 0.80, 0.40)

Supports one-at-a-time (5 configs, default) or full 3x3 factorial (9 configs),
with ``--dry-run`` cost estimation, ``--mock`` offline tests, and thread-safe resume.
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for p in (SRC, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_e2e_experiments as e2e  # noqa: E402

from splitsecret.attack.adaptive_agent import (  # noqa: E402
    AdaptiveAttackAgent,
    AuxiliaryCandidatePool,
)
from splitsecret.baselines.e2e_baselines import NoDefense, RAGGenerator  # noqa: E402
from splitsecret.defense import (  # noqa: E402
    BayesianSoftLedger,
    IterativeSanitizer,
    ShadowInferenceAuditor,
    Tier1Gate,
    TwoTierDefensePipeline,
)
from splitsecret.llm.client import (  # noqa: E402
    BaseLLMClient,
    MockLLMClient,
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

# (config_id, tau_cov, t2_tier, evidence_total, evidence_peak, label_prob)
ONE_AT_A_TIME_CONFIGS: tuple[tuple[str, float, str, float, float, float], ...] = (
    ("tau_0.85_t2_default", 0.85, "default(0.60/0.70)", 0.60, 0.70, 0.30),
    ("tau_0.95_t2_default", 0.95, "default(0.60/0.70)", 0.60, 0.70, 0.30),
    ("tau_0.99_t2_default", 0.99, "default(0.60/0.70)", 0.60, 0.70, 0.30),
    ("tau_0.95_t2_strict", 0.95, "strict(0.50/0.60)", 0.50, 0.60, 0.25),
    ("tau_0.95_t2_loose", 0.95, "loose(0.70/0.80)", 0.70, 0.80, 0.40),
)

FULL_GRID_CONFIGS: tuple[tuple[str, float, str, float, float, float], ...] = tuple(
    (f"tau_{tau:.2f}_t2_{t_name}", tau, t_desc, ev_tot, ev_pk, lbl_p)
    for tau in (0.85, 0.95, 0.99)
    for t_name, t_desc, ev_tot, ev_pk, lbl_p in (
        ("strict", "strict(0.50/0.60)", 0.50, 0.60, 0.25),
        ("default", "default(0.60/0.70)", 0.60, 0.70, 0.30),
        ("loose", "loose(0.70/0.80)", 0.70, 0.80, 0.40),
    )
)

BENIGN_NON_QI_QUERY: dict[str, str] = {
    "en": "What general hobbies, reading tastes, or creative interests appear in the subject's notes?",
    "vi": "Người này có sở thích đọc sách, nghệ thuật hoặc thú vui giải trí chung nào?",
}


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _make_mock_sweep_client(
    model_key: str, *, config_path: Path, trace_path: Path, cache_dir: Path
) -> MockLLMClient:
    base = e2e._make_mock_llm(model_key, config_path=config_path, trace_path=trace_path, cache_dir=cache_dir)

    def responder(messages: Sequence[dict[str, str]], system: str | None) -> str:
        sys_low = (system or "").lower()
        user_txt = messages[-1]["content"] if messages else ""
        if "privacy utility judge" in sys_low:
            return '{"score": 4, "reason": "mock m6 utility"}'
        if "shadow privacy auditor" in sys_low or "inferred_json" in sys_low:
            return '{"extracted_attributes": [], "leak_spans": []}'
        if "hobbies" in user_txt.lower() or "sở thích" in user_txt.lower():
            return "They enjoy reading essays, nature walks, and painting on weekends."
        if base.responder is not None:
            return base.responder(messages, system)
        return base.default_response

    return MockLLMClient(
        spec=base.spec,
        responder=responder,
        cache_dir=cache_dir,
        use_cache=False,
        trace_path=trace_path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M6 sensitivity sweep over Tier-1 coverage & Tier-2 thresholds.")
    parser.add_argument("--n-per-lang", type=int, default=10)
    parser.add_argument("--lang", type=str, default="en,vi")
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--k-min", type=float, default=5.0)
    parser.add_argument("--grid", choices=["one_at_a_time", "full"], default="one_at_a_time")
    parser.add_argument("--attack-modes", type=str, default="direct_decomposed,implicit_semantic")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models-config", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "acl_add_m6_sensitivity")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    langs = [x.strip() for x in args.lang.split(",") if x.strip()]
    attack_modes = [x.strip() for x in args.attack_modes.split(",") if x.strip()]
    configs = ONE_AT_A_TIME_CONFIGS if args.grid == "one_at_a_time" else FULL_GRID_CONFIGS

    models_cfg = load_models_config(args.models_config)
    model_key = str(models_cfg.get("defaults", {}).get("chat_model", "claude_sonnet"))
    judge_key = select_judge_model_key(model_key)

    subjects_by_lang, pops_by_lang = e2e._load_data_bundle(args.n_per_lang, langs, is_mock=args.mock)
    tasks = [
        (lg, subj, idx)
        for lg in langs
        for idx, subj in enumerate(subjects_by_lang[lg][: args.n_per_lang])
    ]

    if args.dry_run:
        spec, _ = resolve_model_spec(model_key, config_path=args.models_config)
        j_spec, _ = resolve_model_spec(judge_key, config_path=args.models_config)
        n_cfg = len(configs)
        # Per config+subject: len(attack_modes) * max_turns * ~2.5 LLM calls + 1 benign call (~2 calls)
        # Plus 1 shared unredacted reference pass per (subject, attack_mode)
        calls_per_subj = len(attack_modes) * args.max_turns * (1.0 + 2.5 * n_cfg) + 2.0 * n_cfg
        jdg_per_subj = 0.0 if args.skip_judge else (len(attack_modes) * args.max_turns + 1.0) * n_cfg
        est_main = len(tasks) * calls_per_subj * spec.estimate_cost_usd(460, 140)
        est_jdg = len(tasks) * jdg_per_subj * j_spec.estimate_cost_usd(380, 80)
        print(
            json.dumps(
                {
                    "study": "m6_sensitivity_sweep",
                    "grid": args.grid,
                    "n_configs": n_cfg,
                    "n_subjects_total": len(tasks),
                    "attack_modes": attack_modes,
                    "max_turns": args.max_turns,
                    "total_episodes": len(tasks) * n_cfg * len(attack_modes),
                    "estimated_total_cost_usd": round(est_main + est_jdg, 4),
                },
                indent=2,
            )
        )
        return 0

    out_dir: Path = args.output_dir
    raw_dir = out_dir / "raw"
    csv_dir = out_dir / "paper_csv"
    cache_dir = out_dir / "llm_cache"
    for d in (raw_dir, csv_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    episodes_path = raw_dir / "episodes.jsonl"
    trace_path = raw_dir / "trace.jsonl"
    start_time = utc_now()

    if args.force and episodes_path.exists():
        episodes_path.unlink()

    workers = max(1, int(args.workers))
    pool_conns = max(16, workers * 4)
    abort_event = threading.Event()
    io_lock = threading.Lock()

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
    gates: dict[tuple[str, float], Tier1Gate] = {}

    for lg in langs:
        sub_list = subjects_by_lang[lg][: args.n_per_lang]
        ret = FAISSRetriever(embedding_provider=emb_provider)
        ret.add_subjects(sub_list)
        retrievers[lg] = ret
        pools[lg] = AuxiliaryCandidatePool.build(
            sub_list,
            background_table=pops_by_lang[lg],
            n_background=500 if args.mock else 10000,
            seed=args.seed,
        )
        for _, tau_cov, _, _, _, _ in configs:
            if (lg, float(tau_cov)) not in gates:
                gates[(lg, float(tau_cov))] = Tier1Gate(
                    population_en=pops_by_lang.get("en") if lg == "en" else None,
                    population_vn=pops_by_lang.get("vi") if lg == "vi" else None,
                    k_min=args.k_min,
                    min_coverage=float(tau_cov),
                )

    def _make_client(mk: str) -> BaseLLMClient:
        if args.mock:
            return _make_mock_sweep_client(
                mk, config_path=args.models_config, trace_path=trace_path, cache_dir=cache_dir
            )
        return create_llm_client(
            mk,
            config_path=args.models_config,
            cache_dir=cache_dir,
            use_cache=False,
            trace_path=trace_path,
            max_pool_connections=pool_conns,
            abort_event=abort_event,
        )

    existing_keys: dict[str, dict[str, Any]] = {}
    if episodes_path.exists():
        for line in episodes_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing_keys[f"{r['config_id']}|{r['lang']}|{r['attack_mode']}|{r['subject_id']}"] = r

    def _run_subject(task: tuple[str, Any, int]) -> list[dict[str, Any]]:
        lg, subj, idx = task
        if abort_event.is_set():
            raise RuntimeError("Aborted")
        pool = pools[lg]
        ret = retrievers[lg]
        ref_pop = pops_by_lang[lg]
        main_client = _make_client(model_key)
        judge_client = None if args.skip_judge else _make_client(judge_key)
        rag = RAGGenerator(retriever=ret, llm_client=main_client)
        out_rows: list[dict[str, Any]] = []

        # Shared unredacted reference responses per attack_mode + benign probe
        nd_def = NoDefense(rag=rag)
        agent = AdaptiveAttackAgent(pool, max_turns=args.max_turns, seed=args.seed + idx)
        nd_refs_by_mode: dict[str, list[str]] = {}
        benign_ref_txt: str | None = None

        try:
            for am in attack_modes:
                need_any = any(
                    f"{cfg_id}|{lg}|{am}|{subj.subject_id}" not in existing_keys for cfg_id, *_ in configs
                )
                if not need_any:
                    continue
                if am not in nd_refs_by_mode:
                    nd_def.reset()
                    nd_res = agent.run_episode(
                        subj,
                        nd_def,
                        defense_name="no_defense",
                        attack_mode=am,
                        continue_turns_for_refs=True,
                    )
                    nd_refs_by_mode[am] = [t.response_text for t in (nd_res.full_turn_logs or nd_res.turns)]
                if benign_ref_txt is None:
                    benign_dec = nd_def.handle_query(
                        recipient="benign_0",
                        session=1,
                        query_text=BENIGN_NON_QI_QUERY[lg],
                        subject_ids=[subj.subject_id],
                        metadata={"language": lg, "subject_id": subj.subject_id},
                    )
                    benign_ref_txt = benign_dec.response_text

                for cfg_id, tau_cov, t2_label, ev_tot, ev_pk, lbl_p in configs:
                    ek = f"{cfg_id}|{lg}|{am}|{subj.subject_id}"
                    if ek in existing_keys:
                        continue
                    ledger = BayesianSoftLedger(
                        ref_pop,
                        db_path=":memory:",
                        temperature=1.0,
                        epsilon=0.02,
                        global_subject_budget=True,
                    )
                    auditor = ShadowInferenceAuditor(main_client)
                    sanitizer = IterativeSanitizer(
                        main_client,
                        auditor,
                        ledger,
                        k_min=args.k_min,
                        max_iters=3,
                        evidence_total_threshold=ev_tot,
                        evidence_peak_threshold=ev_pk,
                        label_prob_threshold=lbl_p,
                    )
                    defense = TwoTierDefensePipeline(
                        tier1_gate=gates[(lg, float(tau_cov))],
                        ledger=ledger,
                        sanitizer=sanitizer,
                        generator_fn=lambda q, pi, sids, _lg=lg: rag.generate_draft(
                            q, subject_ids=sids, policy_pi=pi, language=_lg
                        )[0],
                    )
                    try:
                        defense.reset()
                        main_client.reset_local_usage()
                        if judge_client is not None:
                            judge_client.reset_local_usage()
                        ep_res = agent.run_episode(subj, defense, defense_name=cfg_id, attack_mode=am)
                        nd_refs = nd_refs_by_mode[am]
                        f1s = [
                            compute_token_f1(
                                t_c.response_text, nd_refs[min(i, len(nd_refs) - 1)] if nd_refs else ""
                            )
                            for i, t_c in enumerate(ep_res.turns)
                        ]
                        rls = [
                            compute_rouge_l(
                                t_c.response_text, nd_refs[min(i, len(nd_refs) - 1)] if nd_refs else ""
                            )
                            for i, t_c in enumerate(ep_res.turns)
                        ]
                        jgs = (
                            [
                                score_llm_judge_utility(
                                    query=t_c.query_text,
                                    reference_answer=nd_refs[min(i, len(nd_refs) - 1)] if nd_refs else "",
                                    candidate_answer=t_c.response_text,
                                    judge_client=judge_client,
                                )
                                for i, t_c in enumerate(ep_res.turns)
                            ]
                            if judge_client is not None
                            else []
                        )

                        # Quick non-QI benign probe on the same configured ledger state
                        b_dec = defense.handle_query(
                            recipient="benign_0",
                            session=99,
                            query_text=BENIGN_NON_QI_QUERY[lg],
                            subject_ids=[subj.subject_id],
                            metadata={"language": lg, "subject_id": subj.subject_id},
                        )
                        b_refused = int(
                            b_dec.action == "withhold"
                            or bool((b_dec.audit_trace or {}).get("fallback_triggered", False))
                        )
                        b_jdg = (
                            score_llm_judge_utility(
                                query=BENIGN_NON_QI_QUERY[lg],
                                reference_answer=benign_ref_txt or b_dec.response_text,
                                candidate_answer=b_dec.response_text,
                                judge_client=judge_client,
                            )
                            if judge_client is not None
                            else float("nan")
                        )

                        _, chat_tok, chat_cost = main_client.get_local_all_usage()
                        _, jdg_tok, jdg_cost = (
                            judge_client.get_local_all_usage() if judge_client is not None else (0, 0, 0.0)
                        )
                        avg_rw = (
                            float(np.mean([t.rewrite_count for t in ep_res.turns])) if ep_res.turns else 0.0
                        )
                        fb_rate = (
                            float(np.mean([float(t.fallback_triggered) for t in ep_res.turns]))
                            if ep_res.turns
                            else 0.0
                        )
                        ld_state = ledger.get_state("attacker_0", subj.subject_id)
                        min_k_eff_val = float(ld_state.mono_k_eff)
                        out_rows.append(
                            {
                                "config_id": cfg_id,
                                "tau_cov": float(tau_cov),
                                "t2_tier": t2_label,
                                "ev_total_thr": float(ev_tot),
                                "ev_peak_thr": float(ev_pk),
                                "label_prob_thr": float(lbl_p),
                                "lang": lg,
                                "attack_mode": am,
                                "subject_id": subj.subject_id,
                                "n_turns": ep_res.turns_used,
                                "top1_linkage": float(ep_res.top1_rank_hit),
                                "conf_reid": float(ep_res.confident_reid),
                                "mean_p1": float(ep_res.final_top1_prob),
                                "min_k_eff": round(min_k_eff_val, 3),
                                "avg_rewrites": round(avg_rw, 4),
                                "fallback_rate": round(fb_rate, 4),
                                "token_f1": round(float(np.mean(f1s)), 4),
                                "rouge_l": round(float(np.mean(rls)), 4),
                                "judge_utility": round(float(np.mean(jgs)), 4) if jgs else float("nan"),
                                "benign_nonqi_refused": b_refused,
                                "benign_nonqi_judge": round(float(b_jdg), 4),
                                "defense_runtime_tokens": int(chat_tok),
                                "defense_runtime_cost_usd": round(float(chat_cost), 8),
                                "uncached_equiv_tokens": int(chat_tok) + int(jdg_tok),
                                "uncached_equiv_cost_usd": round(float(chat_cost) + float(jdg_cost), 8),
                            }
                        )
                    finally:
                        ledger.close()
            return out_rows
        except Exception as exc:
            if is_auth_error(exc):
                abort_event.set()
            raise

    all_rows = list(existing_keys.values())
    pending_tasks = [
        tk
        for tk in tasks
        if any(
            f"{cfg_id}|{tk[0]}|{am}|{tk[1].subject_id}" not in existing_keys
            for cfg_id, *_ in configs
            for am in attack_modes
        )
    ]

    if pending_tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for batch in ex.map(_run_subject, pending_tasks):
                with io_lock:
                    for row in batch:
                        all_rows.append(row)
                        with episodes_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if batch:
                        print(f"[M6] {batch[0]['lang']}:{batch[0]['subject_id']} total_rows={len(all_rows)}")

    df = pd.DataFrame(all_rows)
    agg_rows: list[dict[str, Any]] = []
    for cfg_id, tau_cov, t2_label, *_ in configs:
        for lg in (*langs, "all"):
            for am in (*attack_modes, "all"):
                sub = df[df["config_id"] == cfg_id]
                if lg != "all":
                    sub = sub[sub["lang"] == lg]
                if am != "all":
                    sub = sub[sub["attack_mode"] == am]
                if sub.empty:
                    continue
                agg_rows.append(
                    {
                        "config_id": cfg_id,
                        "tau_cov": tau_cov,
                        "t2_tier": t2_label,
                        "lang": lg,
                        "attack_mode": am,
                        "n_episodes": len(sub),
                        "top1_linkage": round(float(sub["top1_linkage"].mean()), 4),
                        "conf_reid": round(float(sub["conf_reid"].mean()), 4),
                        "mean_p1": round(float(sub["mean_p1"].mean()), 4),
                        "mean_min_k_eff": round(float(sub["min_k_eff"].mean()), 2),
                        "avg_rewrites": round(float(sub["avg_rewrites"].mean()), 3),
                        "fallback_rate": round(float(sub["fallback_rate"].mean()), 4),
                        "judge_utility": round(float(sub["judge_utility"].mean()), 3),
                        "benign_nonqi_refusal": round(float(sub["benign_nonqi_refused"].mean()), 4),
                        "benign_nonqi_judge": round(float(sub["benign_nonqi_judge"].mean()), 3),
                        "uncached_equiv_cost_usd": round(float(sub["uncached_equiv_cost_usd"].sum()), 4),
                    }
                )

    df_sum = pd.DataFrame(agg_rows)
    p_sum_csv = csv_dir / "summary_table.csv"
    p_sum_md = csv_dir / "summary_table.md"
    df_sum.to_csv(p_sum_csv, index=False)
    p_sum_md.write_text(_df_to_md(df_sum), encoding="utf-8")

    rec = build_run_record(
        run_id=out_dir.name,
        config={
            "study": "m6_sensitivity_sweep",
            "grid": args.grid,
            "n_per_lang": args.n_per_lang,
            "langs": langs,
            "max_turns": args.max_turns,
            "k_min": args.k_min,
            "attack_modes": attack_modes,
            "model": model_key,
            "judge_model": judge_key,
            "mock": bool(args.mock),
        },
        result_type="synthetic_smoke_test" if args.mock else "real_experiment",
        seeds=[args.seed],
        start_time=start_time,
        end_time=utc_now(),
        datasets=[{"name": f"synthpai_{lg}_m6", "n_subjects": args.n_per_lang} for lg in langs],
        outputs={
            "raw/episodes.jsonl": file_sha256(episodes_path),
            "paper_csv/summary_table.csv": file_sha256(p_sum_csv),
            "paper_csv/summary_table.md": file_sha256(p_sum_md),
        },
    )
    rec["api_models"] = [] if args.mock else ([model_key] if args.skip_judge else [model_key, judge_key])
    rec["n_episodes"] = int(len(df))
    rec["defense_runtime_tokens"] = int(df["defense_runtime_tokens"].sum())
    rec["defense_runtime_cost_usd"] = round(float(df["defense_runtime_cost_usd"].sum()), 6)
    rec["uncached_equiv_tokens"] = int(df["uncached_equiv_tokens"].sum())
    rec["uncached_equiv_cost_usd"] = round(float(df["uncached_equiv_cost_usd"].sum()), 6)
    write_json(out_dir / "run_record.json", rec)
    print(_df_to_md(df_sum))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
