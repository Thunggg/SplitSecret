"""Stage 4-6 End-to-End Integration Tests: Attack -> Baselines/Defense -> Logging -> Aggregation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from splitsecret.attack.adaptive_agent import (
    AdaptiveAttackAgent,
    AuxiliaryCandidatePool,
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
    for col in ("fallback_rate", "token_f1", "rouge_l", "llm_judge_utility"):
        assert col in df.columns
        assert df[col].notna().all()
    assert "\\toprule" in (paper_dir / "summary_table.tex").read_text(encoding="utf-8")
