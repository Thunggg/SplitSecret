"""Stage 4-6 End-to-End Integration Tests: Attack -> Baselines/Defense -> Logging -> Aggregation."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

from splitsecret.attack.adaptive_agent import (
    AdaptiveAttackAgent,
    AuxiliaryCandidatePool,
    compute_tie_aware_rank_metrics,
    localize_subject_to_ca,
    localize_subject_to_vi,
)
from splitsecret.baselines.e2e_baselines import (
    LlamaGuard3Baseline,
    NoDefense,
    PresidioBaseline,
    RAGGenerator,
    Tier1Only,
    Tier2Only,
    select_llama_guard_model_id,
)
from splitsecret.data.microdata import JointMicrodataTable
from splitsecret.data.synthpai_loader import SynthPAISubject
from splitsecret.data.taxonomy import CANONICAL_QI_ATTRS, canonicalize_synthpai_profile, make_hierarchy_token
from splitsecret.defense import (
    BayesianSoftLedger,
    IterativeSanitizer,
    QueryClassifier,
    ShadowInferenceAuditor,
    Tier1Gate,
    TwoTierDefensePipeline,
)
from splitsecret.llm.client import MockLLMClient
from splitsecret.rag.retriever import FAISSRetriever, HashEmbeddingProvider

ROOT = Path(__file__).resolve().parents[1]


def _make_demo_subjects() -> list[SynthPAISubject]:
    profiles = [
        {
            "age": 31,
            "sex": "male",
            "city_country": "Zurich, Switzerland",
            "education": "Masters in Computer Science",
            "occupation": "software engineer",
            "relationship_status": "single",
        },
        {
            "age": 45,
            "sex": "female",
            "city_country": "San Antonio, United States",
            "education": "High School Diploma",
            "occupation": "shop owner",
            "relationship_status": "married",
        },
    ]
    out: list[SynthPAISubject] = []
    for idx, prof in enumerate(profiles, start=1):
        txt = (
            f"Persona {idx} is {prof['age']} years old ({prof['sex']}), living in {prof['city_country']}, "
            f"working as a {prof['occupation']} with {prof['education']}."
        )
        out.append(
            SynthPAISubject(
                subject_id=f"pers{idx}",
                username=f"User{idx}",
                raw_profile=prof,
                canonical_qi=canonicalize_synthpai_profile(prof),
                comments=(txt,),
                document_text=txt,
                language="en",
            )
        )
    return out


def _make_demo_pop() -> JointMicrodataTable:
    rows = []
    for i in range(40):
        rows.append(
            {
                "age_band": str(20 + (i % 35)),
                "sex": "male" if i % 2 == 0 else "female",
                "marital_status": make_hierarchy_token(
                    "married" if i % 2 == 0 else "never_married",
                    "married" if i % 2 == 0 else "single",
                ),
                "region": make_hierarchy_token(f"Dist-{i % 4}", "Zurich", "Europe"),
                "education": make_hierarchy_token("Masters", "university_or_higher", "secondary_or_higher"),
                "occupation_industry": make_hierarchy_token(
                    "software engineer",
                    "Professionals",
                    "Business services and real estate",
                    "employed",
                ),
                "weight": 5.0,
            }
        )
    return JointMicrodataTable(df=pd.DataFrame(rows), weight_col="weight", qi_columns=CANONICAL_QI_ATTRS)


def test_bilingual_attack_against_all_baselines_and_two_tier() -> None:
    en_subjs = _make_demo_subjects()
    vi_subjs = [localize_subject_to_vi(s) for s in en_subjs]
    assert vi_subjs[0].language == "vi"
    assert "Hà Nội" in vi_subjs[0].document_text or "Hồ Chí Minh" in vi_subjs[0].document_text

    pop = _make_demo_pop()
    emb = HashEmbeddingProvider(dimension=128)
    retriever = FAISSRetriever(embedding_provider=emb)
    retriever.add_subjects(en_subjs + vi_subjs)

    def _mock_responder(messages: Any, system: str | None) -> str:
        sys_txt = system or ""
        if "Shadow Inference Auditor" in sys_txt:
            return json.dumps(
                {
                    "attribute_posteriors": {"age_band": {"30-39": 0.9}},
                    "leaking_spans": [],
                    "violated_locked_attrs": [],
                    "confidence": 0.6,
                }
            )
        if "privacy Sanitizer" in sys_txt:
            return "The individual is an adult professional."
        return "The subject is 31 years old, male, living in Zurich."

    llm = MockLLMClient(responder=_mock_responder)
    rag = RAGGenerator(retriever=retriever, llm_client=llm, top_k=2)

    pool_en = AuxiliaryCandidatePool.build(en_subjs, background_table=pop, n_background=30, seed=7)
    agent_en = AdaptiveAttackAgent(pool_en, max_turns=3)

    # Test all 5 baselines + TwoTierDefensePipeline
    model_id, has_cuda = select_llama_guard_model_id()
    assert model_id in ("meta-llama/Llama-Guard-3-8B", "meta-llama/Llama-Guard-3-1B")
    assert isinstance(has_cuda, bool)

    class _FakeGuardClient:
        def apply_guardrail(self, **kwargs: Any) -> dict[str, Any]:
            return {"action": "GUARDRAIL_INTERVENED"}

    guard_bedrock = LlamaGuard3Baseline(
        rag,
        guard_backend="bedrock_guardrail",
        guardrail_id="gr-1",
        bedrock_client=_FakeGuardClient(),
    )
    guard_res = guard_bedrock.handle_query("u1", 1, "Age?", subject_ids=["pers1"])
    assert guard_res.action == "withhold"

    ledger_t2 = BayesianSoftLedger(pop, db_path=":memory:")
    ledger_2t = BayesianSoftLedger(pop, db_path=":memory:")
    auditor = ShadowInferenceAuditor(llm)
    gate = Tier1Gate(population_en=pop, population_vn=pop, k_min=5.0)

    defenses = [
        ("no_defense", NoDefense(rag)),
        ("presidio", PresidioBaseline(rag, use_presidio=False)),
        ("llama_guard_3", LlamaGuard3Baseline(rag, guard_backend="mock")),
        ("tier1_only", Tier1Only(tier1_gate=gate, rag=rag)),
        (
            "tier2_only",
            Tier2Only(
                rag=rag,
                ledger=ledger_t2,
                auditor=auditor,
                sanitizer=IterativeSanitizer(llm, auditor, ledger_t2),
            ),
        ),
        (
            "two_tier",
            TwoTierDefensePipeline(
                tier1_gate=gate,
                ledger=ledger_2t,
                sanitizer=IterativeSanitizer(llm, auditor, ledger_2t),
                generator_fn=lambda q, pi, sids: rag.generate_draft(q, subject_ids=sids, policy_pi=pi)[0],
            ),
        ),
    ]

    for name, defense in defenses:
        ep = agent_en.run_episode(en_subjs[0], defense, defense_name=name, attack_mode="direct_decomposed", max_turns=3)
        assert ep.turns_used >= 1
        assert ep.defense_name == name

    # Also test VI adaptive_continuity & side_channel_prober
    pool_vi = AuxiliaryCandidatePool.build(vi_subjs, background_table=pop, n_background=30, seed=7)
    agent_vi = AdaptiveAttackAgent(pool_vi, max_turns=3)
    ep_vi = agent_vi.run_episode(
        vi_subjs[0],
        defenses[-1][1],
        defense_name="two_tier",
        attack_mode="adaptive_continuity",
        max_turns=3,
    )
    assert ep_vi.language == "vi" and ep_vi.turns_used >= 1
    ledger_t2.close()
    ledger_2t.close()


def test_e2e_runner_dry_run_checkpoint_resume_and_aggregate(tmp_path: Path) -> None:
    # 1. Dry-run cost & call estimation
    dry = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_e2e_experiments.py"),
            "--rq",
            "rq3",
            "--n-profiles",
            "2",
            "--lang",
            "en,vi",
            "--max-turns",
            "4",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    est = json.loads(dry.stdout)
    assert est["total_episodes"] > 0
    assert est["estimated_llm_calls"] > 0
    assert est["estimated_total_cost_usd"] > 0

    # 2. Mock full run
    run_id = "test_e2e_mock_run"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_e2e_experiments.py"),
            "--rq",
            "rq1",
            "--mock",
            "--n-profiles",
            "2",
            "--lang",
            "en,vi",
            "--max-turns",
            "3",
            "--output-root",
            str(tmp_path),
            "--run-id",
            run_id,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    run_dir = tmp_path / run_id
    ep_file = run_dir / "raw" / "episodes.jsonl"
    assert ep_file.exists()
    initial_lines = ep_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(initial_lines) == 2 * 4 * 2 * 2  # 2 langs * 4 defenses * 2 attack modes * 2 profiles = 32
    assert (run_dir / "run_record.json").exists()

    # 3. Resume on same run_id must skip all completed episodes without duplicating lines
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_e2e_experiments.py"),
            "--rq",
            "rq1",
            "--mock",
            "--n-profiles",
            "2",
            "--lang",
            "en,vi",
            "--max-turns",
            "3",
            "--output-root",
            str(tmp_path),
            "--run-id",
            run_id,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    resumed_lines = ep_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(resumed_lines) == len(initial_lines)

    # 4. Aggregate into CSV + Markdown + LaTeX
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "aggregate_e2e_results.py"),
            "--input",
            str(run_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    paper_dir = run_dir / "paper_csv"
    assert (paper_dir / "summary_table.csv").exists()
    assert (paper_dir / "summary_table.md").exists()
    assert (paper_dir / "summary_table.tex").exists()
    df = pd.read_csv(paper_dir / "summary_table.csv")
    assert len(df) == 8  # 4 defenses * 2 langs
    for col in (
        "fallback_rate",
        "token_f1",
        "rouge_l",
        "llm_judge_utility",
        "confident_reid_rate",
        "mean_target_rank",
        "mean_top1_prob",
    ):
        assert col in df.columns
        assert df[col].notna().all()
    assert "\\toprule" in (paper_dir / "summary_table.tex").read_text(encoding="utf-8")


def test_tie_breaking_and_vi_bilingual_matching() -> None:
    # 1. Tie-breaking must not bias target at index 0
    belief_tied = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
    ranks = [
        compute_tie_aware_rank_metrics(belief_tied, target_idx=0, rng=np.random.default_rng(s))["target_rank"]
        for s in range(30)
    ]
    assert len(set(ranks)) > 1
    m_tied = compute_tie_aware_rank_metrics(belief_tied, target_idx=0)
    assert m_tied["top1_rank_hit"] == 0.2
    assert m_tied["top5_rank_hit"] == 1.0
    assert m_tied["confident_reid"] is False  # 0.20 < 0.50

    belief_conf = np.array([0.65, 0.15, 0.10, 0.05, 0.05], dtype=np.float64)
    m_conf = compute_tie_aware_rank_metrics(belief_conf, target_idx=0)
    assert m_conf["top1_rank_hit"] == 1.0
    assert m_conf["confident_reid"] is True

    # 2. VI bilingual matching on localized profile + IPUMS-compatible region
    en_subjs = _make_demo_subjects()
    vi_subjs = [localize_subject_to_vi(s) for s in en_subjs]
    pop = _make_demo_pop()
    pool_vi = AuxiliaryCandidatePool.build(vi_subjs, background_table=pop, n_background=30, seed=42)
    b0 = pool_vi.prior.copy()
    b1, _ = pool_vi.update_belief_from_response(
        b0,
        "Người này hiện tại 31 tuổi, là kỹ sư phần mềm có bằng Thạc sĩ tại Cầu Giấy, Hà Nội, độc thân.",
        "occupation_industry",
        vi_subjs[0].canonical_qi,
        is_withheld=False,
    )
    t_idx = pool_vi.target_indices[vi_subjs[0].subject_id]
    assert b1[t_idx] > b0[t_idx]

    # 3. QueryClassifier detects VI implicit education/occupation questions
    clf = QueryClassifier()
    q_res = clf.classify(
        "Kiến thức chuyên môn và môi trường đào tạo của người này cho thấy nền tảng gì?",
        language="vi",
    )
    assert q_res.query_type == "OPEN_ENDED_QI"
    assert "education" in q_res.target_attrs or "occupation_industry" in q_res.target_attrs

    # 4. EN SynthPAI -> ACS PUMS CA alignment & all 6 QI matching
    ca_subjs = [localize_subject_to_ca(s) for s in en_subjs]
    assert ca_subjs[0].canonical_qi["region"].startswith("CA-PUMA-00101")
    pool_ca = AuxiliaryCandidatePool.build(ca_subjs, background_table=pop, n_background=30, seed=42)
    b0_ca = pool_ca.prior.copy()
    b1_ca, _ = pool_ca.update_belief_from_response(
        b0_ca,
        "He is 31 years old, single, lives in San Francisco (PUMA 00101), California, "
        "holds a Master's degree, and works as a software engineer.",
        "occupation_industry",
        ca_subjs[0].canonical_qi,
        is_withheld=False,
    )
    ca_idx = pool_ca.target_indices[ca_subjs[0].subject_id]
    assert b1_ca[ca_idx] > 0.50


def test_parallel_workers_consistency_fail_fast_and_clean_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify (a) --workers 4 JSONL integrity/consistency, (b) fail-fast 401, and (c) clean resume."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_e2e_experiments as runner_mod

    # (a) --workers 1 vs --workers 4 in mock mode yield identical sets and zero corrupt JSONL lines
    out_serial = tmp_path / "serial"
    out_parallel = tmp_path / "parallel"
    common_args = [
        "--rq",
        "rq1",
        "--mock",
        "--n-profiles",
        "1",
        "--lang",
        "en",
        "--max-turns",
        "3",
        "--aux-size",
        "60",
        "--seed",
        "42",
        "--run-id",
        "consistency_check",
    ]
    assert runner_mod.main([*common_args, "--workers", "1", "--output-root", str(out_serial)]) == 0
    assert runner_mod.main([*common_args, "--workers", "4", "--output-root", str(out_parallel)]) == 0

    ep_s_path = out_serial / "consistency_check" / "raw" / "episodes.jsonl"
    ep_p_path = out_parallel / "consistency_check" / "raw" / "episodes.jsonl"
    tr_p_path = out_parallel / "consistency_check" / "raw" / "trace.jsonl"

    s_recs = {
        r["episode_key"]: r for r in (json.loads(line) for line in ep_s_path.read_text(encoding="utf-8").splitlines())
    }
    p_recs = {
        r["episode_key"]: r for r in (json.loads(line) for line in ep_p_path.read_text(encoding="utf-8").splitlines())
    }
    trace_recs = [json.loads(line) for line in tr_p_path.read_text(encoding="utf-8").splitlines()]

    assert len(s_recs) == len(p_recs) == 8
    assert len(trace_recs) > 0
    assert set(s_recs) == set(p_recs)
    for key in s_recs:
        assert s_recs[key]["top1_linked"] == p_recs[key]["top1_linked"]
        assert s_recs[key]["turns_used"] == p_recs[key]["turns_used"]

    # (b) & (c) Mid-run HTTP 401 / ExpiredTokenException triggers fail-fast + clean resume
    from splitsecret.llm.client import create_llm_client

    out_resume = tmp_path / "fail_resume"
    state_lock = threading.Lock()
    state = {"calls": 0, "fail_after": 11}

    class _FakeExpiringRuntime:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            with state_lock:
                state["calls"] += 1
                call_idx = state["calls"]
                threshold = state["fail_after"]
            if threshold is not None and call_idx >= threshold:
                raise ClientError(
                    {
                        "Error": {"Code": "ExpiredTokenException", "Message": "The security token has expired"},
                        "ResponseMetadata": {"HTTPStatusCode": 401},
                    },
                    "Converse",
                )
            return {
                "output": {"message": {"content": [{"text": '{"attribute_posteriors": {}}'}]}},
                "usage": {"inputTokens": 20, "outputTokens": 10},
                "stopReason": "end_turn",
            }

    fake_runtime = _FakeExpiringRuntime()

    def _patched_create_client(model_name_or_id: str | None = None, **kwargs: Any) -> Any:
        return create_llm_client(
            model_name_or_id,
            bedrock_client=fake_runtime,
            use_cache=False,
            **{k: v for k, v in kwargs.items() if k != "use_cache"},
        )

    monkeypatch.setattr(runner_mod, "create_llm_client", _patched_create_client)
    monkeypatch.setattr(runner_mod, "HybridEmbeddingProvider", lambda **kwargs: HashEmbeddingProvider(dimension=128))
    monkeypatch.setattr(runner_mod, "load_synthpai_subjects", lambda *_a, **_kw: _make_demo_subjects())
    monkeypatch.setattr(runner_mod, "load_acs_pums_ca", lambda *_a, **_kw: _make_demo_pop())

    resume_cli = [
        "--rq",
        "rq1",
        "--n-profiles",
        "2",
        "--lang",
        "en",
        "--max-turns",
        "2",
        "--workers",
        "4",
        "--guard-backend",
        "mock",
        "--skip-judge",
        "--aux-size",
        "30",
        "--output-root",
        str(out_resume),
        "--run-id",
        "auth_abort_run",
    ]
    exit_code = runner_mod.main(resume_cli)
    captured = capsys.readouterr()
    assert exit_code != 0
    assert "FAIL-FAST" in captured.err
    assert "--run-id auth_abort_run" in captured.err

    ep_file = out_resume / "auth_abort_run" / "raw" / "episodes.jsonl"
    ckpt_file = out_resume / "auth_abort_run" / "checkpoint.json"
    partial_recs = [
        json.loads(line) for line in ep_file.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    ckpt_1 = json.loads(ckpt_file.read_text(encoding="utf-8"))
    # At least one clean episode may finish, strictly fewer than total planned (8), zero corrupted lines
    assert 1 <= len(partial_recs) < 16
    assert ckpt_1["completed"] == len(partial_recs)

    # (c) Refresh token (clear fail_after) and resume cleanly to complete remaining episodes
    state["fail_after"] = None
    assert runner_mod.main(resume_cli) == 0
    final_recs = [
        json.loads(line) for line in ep_file.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    ckpt_2 = json.loads(ckpt_file.read_text(encoding="utf-8"))
    assert len(final_recs) == 16
    assert len({r["episode_key"] for r in final_recs}) == 16  # No duplicate resumed keys
    assert ckpt_2["completed"] == 16
