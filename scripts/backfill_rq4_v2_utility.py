"""Backfill true ``no_defense`` reference answers & recompute RQ4 V2 utility scores.

Fixes [M3] in ``outputs/acl_v2_rq4`` where running ``--rq rq4`` without
``--ref-episodes`` caused attack turns to score against self-references
(``reference_answer == candidate_answer``). Matches all 5,296 attack turns to
genuine ``no_defense`` responses logged in ``acl_v2_rq1`` + ``acl_v2_rq2``,
recomputes exact ``token_f1`` and ``rouge_l`` offline, and rescores
``llm_judge_utility`` via ``Nova Pro`` using content deduplication over
unique ``(question, reference_answer, candidate_answer)`` tuples.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for _p in (SRC, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aggregate_e2e_results import aggregate_episodes  # noqa: E402

from splitsecret.llm.client import create_llm_client, load_models_config  # noqa: E402
from splitsecret.metrics.utility import (  # noqa: E402
    compute_rouge_l,
    compute_token_f1,
    score_llm_judge_utility,
    select_judge_model_key,
)
from splitsecret.utils.io import write_json  # noqa: E402
from splitsecret.utils.provenance import file_sha256  # noqa: E402


def _load_no_defense_attr_refs(*episode_files: Path) -> dict[tuple[str, str, str], str]:
    refs: dict[tuple[str, str, str], str] = {}
    for ep_path in episode_files:
        if not ep_path.exists():
            continue
        for line in ep_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("defense") != "no_defense" or rec.get("attack_mode") != "direct_decomposed":
                continue
            lang = str(rec["lang"])
            sid = str(rec["subject_id"])
            for attr, txt in (rec.get("turn_attr_responses") or {}).items():
                refs.setdefault((lang, sid, str(attr)), str(txt))
    return refs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill RQ4 V2 utility against true no_defense references.")
    parser.add_argument("--rq4-dir", type=Path, default=ROOT / "outputs" / "acl_v2_rq4")
    parser.add_argument(
        "--ref-episodes",
        type=Path,
        nargs="+",
        default=[
            ROOT / "outputs" / "acl_v2_rq1" / "raw" / "episodes.jsonl",
            ROOT / "outputs" / "acl_v2_rq2" / "raw" / "episodes.jsonl",
        ],
    )
    parser.add_argument("--models-config", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rq4_dir = Path(args.rq4_dir)
    turn_path = rq4_dir / "raw" / "turn_logs.jsonl"
    ep_path = rq4_dir / "raw" / "episodes.jsonl"

    ref_map = _load_no_defense_attr_refs(*args.ref_episodes)
    turns = [json.loads(l) for l in turn_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    episodes = [json.loads(l) for l in ep_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    matched = 0
    unique_pairs: dict[tuple[str, str, str], float | None] = {}
    for t in turns:
        ref = ref_map.get((str(t["lang"]), str(t["profile_id"]), str(t["target_attr"])))
        if ref:
            matched += 1
            t["reference_answer"] = ref
            t["token_f1"] = round(float(compute_token_f1(str(t["candidate_answer"]), ref)), 4)
            t["rouge_l"] = round(float(compute_rouge_l(str(t["candidate_answer"]), ref)), 4)
            unique_pairs.setdefault((str(t["question"]), ref, str(t["candidate_answer"])), None)

    print(f"Matched RQ4 attack turns: {matched}/{len(turns)}; unique (q, ref, cand) tuples: {len(unique_pairs)}")
    if matched < len(turns):
        raise RuntimeError(f"Unmatched RQ4 attack turns remain: {len(turns) - matched}")

    if args.dry_run:
        models_cfg = load_models_config(args.models_config)
        default_model = str(models_cfg.get("defaults", {}).get("chat_model", "claude_sonnet"))
        judge_key = select_judge_model_key(default_model)
        from splitsecret.llm.client import resolve_model_spec

        j_spec, _ = resolve_model_spec(judge_key, config_path=args.models_config)
        print(f"Dry-run estimate ({judge_key}, {len(unique_pairs)} calls): ${len(unique_pairs) * j_spec.estimate_cost_usd(380, 60):.4f}")
        return 0

    if not args.skip_judge:
        models_cfg = load_models_config(args.models_config)
        default_model = str(models_cfg.get("defaults", {}).get("chat_model", "claude_sonnet"))
        judge_key = select_judge_model_key(default_model)
        judge_client = create_llm_client(
            judge_key,
            config_path=args.models_config,
            cache_dir=rq4_dir / "llm_cache",
            use_cache=True,
            trace_path=rq4_dir / "raw" / "trace_judge_backfill.jsonl",
            max_pool_connections=max(16, args.workers * 4),
            max_retries=6,
        )
        todo = list(unique_pairs.keys())
        lock = threading.Lock()
        done_cnt = 0

        def _score_one(triple: tuple[str, str, str]) -> tuple[tuple[str, str, str], float]:
            q, ref_txt, cand_txt = triple
            val = score_llm_judge_utility(
                query=q,
                reference_answer=ref_txt,
                candidate_answer=cand_txt,
                judge_client=judge_client,
            )
            return triple, float(val)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for triple, val in ex.map(_score_one, todo):
                with lock:
                    unique_pairs[triple] = round(val, 3)
                    done_cnt += 1
                    if done_cnt % 250 == 0 or done_cnt == len(todo):
                        print(f"[RQ4 Judge Backfill] {done_cnt}/{len(todo)}")

        for t in turns:
            triple = (str(t["question"]), str(t["reference_answer"]), str(t["candidate_answer"]))
            t["nova_pro_score"] = unique_pairs[triple]

    # Aggregate turn-level metrics back onto each non-benign episode record
    by_ep: dict[str, list[dict[str, Any]]] = {}
    for t in turns:
        by_ep.setdefault(str(t["episode_key"]), []).append(t)

    updated_eps = 0
    for ep in episodes:
        ekey = str(ep["episode_key"])
        if not ep.get("is_benign") and ekey in by_ep:
            ep_turns = by_ep[ekey]
            ep["token_f1"] = round(sum(float(x["token_f1"]) for x in ep_turns) / len(ep_turns), 4)
            ep["rouge_l"] = round(sum(float(x["rouge_l"]) for x in ep_turns) / len(ep_turns), 4)
            if not args.skip_judge:
                ep["llm_judge_utility"] = round(
                    sum(float(x["nova_pro_score"]) for x in ep_turns) / len(ep_turns), 3
                )
            updated_eps += 1

    print(f"Updated {updated_eps} RQ4 attack episodes.")
    turn_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n", encoding="utf-8")
    ep_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in episodes) + "\n", encoding="utf-8")

    # Regenerate summary tables & update run_record checksums
    summary_df = aggregate_episodes([ep_path])
    csv_path = rq4_dir / "paper_csv" / "summary_table.csv"
    summary_df.to_csv(csv_path, index=False)

    rr_path = rq4_dir / "run_record.json"
    if rr_path.exists():
        rr = json.loads(rr_path.read_text(encoding="utf-8"))
        out_hashes = rr.setdefault("output_sha256", {})
        for rel in ("raw/episodes.jsonl", "raw/turn_logs.jsonl", "paper_csv/summary_table.csv"):
            p = rq4_dir / rel
            if p.exists():
                out_hashes[rel] = file_sha256(p)
        rr["notes"] = (
            "Attack utility backfilled via scripts/backfill_rq4_v2_utility.py against true "
            "no_defense references from acl_v2_rq1 and acl_v2_rq2."
        )
        write_json(rr_path, rr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
