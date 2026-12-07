"""Stage 1 & Stage 2 acceptance tests: real data loaders, taxonomy, LLM client, and FAISS RAG."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from botocore.exceptions import ClientError

from splitsecret.baselines.base import EndToEndDefensePolicy
from splitsecret.data.microdata import (
    IPUMSCodebook,
    inject_distribution_shift,
    load_acs_pums_ca,
    load_ipums_vietnam,
)
from splitsecret.data.schemas import Proposal, ReleaseDecision
from splitsecret.data.synthpai_loader import (
    load_synthpai_profiles,
    load_synthpai_subjects,
    synthpai_to_microdata,
)
from splitsecret.data.taxonomy import (
    CANONICAL_QI_ATTRS,
    LOCKED_VALUE,
    canonicalize_synthpai_profile,
    coarsen,
    get_ancestors,
    max_level,
)
from splitsecret.llm.client import (
    BedrockLLMClient,
    MockLLMClient,
    create_llm_client,
    get_bedrock_auth_mode,
    has_aws_credentials,
    load_models_config,
)
from splitsecret.rag.retriever import (
    BaseEmbeddingProvider,
    BedrockEmbeddingProvider,
    DocumentChunk,
    FAISSRetriever,
    HashEmbeddingProvider,
    HybridEmbeddingProvider,
    attribute_subjects,
)
from splitsecret.threat_model import ThreatModel

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data_raw"


# ---------------------------------------------------------------------------
# Stage 1: Taxonomy & Coarsening Hierarchy
# ---------------------------------------------------------------------------


def test_taxonomy_coarsening_and_ancestors() -> None:
    assert coarsen("age_band", 31, 0) == "31"
    assert coarsen("age_band", 31, 1) == "30-34"
    assert coarsen("age_band", 31, 2) == "30-39"
    assert coarsen("age_band", 31, 3) == "20-39"
    assert coarsen("age_band", 31, 4) == LOCKED_VALUE
    assert get_ancestors("age", 31) == ["31", "30-34", "30-39", "20-39", LOCKED_VALUE]

    assert coarsen("sex", "male", 0) == "male"
    assert coarsen("sex", "male", 1) == LOCKED_VALUE

    assert coarsen("marital_status", "divorced", 0) == "divorced"
    assert coarsen("marital_status", "divorced", 1) == "single"
    assert coarsen("marital_status", "divorced", 2) == LOCKED_VALUE

    prof = canonicalize_synthpai_profile(
        {
            "age": 45,
            "sex": "female",
            "city_country": "San Antonio, United States",
            "education": "Masters in Computer Science",
            "occupation": "software engineer",
            "relationship_status": "divorced",
        }
    )
    assert set(prof) == set(CANONICAL_QI_ATTRS)
    assert coarsen("region", prof["region"], 0) == "San Antonio"
    assert coarsen("region", prof["region"], 1) == "United States"
    assert coarsen("region", prof["region"], 2) == "North America"
    assert coarsen("region", prof["region"], max_level("region")) == LOCKED_VALUE

    assert coarsen("education", prof["education"], 1) == "university_or_higher"
    assert coarsen("education", prof["education"], 2) == "secondary_or_higher"
    assert coarsen("education", prof["education"], 3) == LOCKED_VALUE

    assert coarsen("occupation_industry", prof["occupation_industry"], 1) == "Professionals"
    assert coarsen("occupation_industry", prof["occupation_industry"], 3) == "employed"
    assert coarsen("occupation_industry", prof["occupation_industry"], 4) == LOCKED_VALUE


# ---------------------------------------------------------------------------
# Stage 1: Real Microdata & SynthPAI + Compliance
# ---------------------------------------------------------------------------


def test_ipums_vietnam_real_sample_and_codebook() -> None:
    ipums_dir = DATA_RAW / "ipums_vn"
    if not (ipums_dir / "ipumsi_00001.csv.gz").exists():
        pytest.skip("IPUMS Vietnam raw files not present")

    cbk = IPUMSCodebook.load(ipums_dir)
    assert cbk.decode("URBAN", 2) == "Urban"
    assert cbk.decode("SEX", 1) == "Male"
    assert "Ba Đình" in cbk.decode("GEO2_VN", 704001001)
    assert "Hà Nội" in cbk.decode("GEO1_VN", 704001)

    table = load_ipums_vietnam(ipums_dir, nrows=500)
    assert len(table) > 0
    assert table.total_weight() > 0
    for col in CANONICAL_QI_ATTRS:
        assert col in table.df.columns
    assert "ethnicity" in table.df.columns
    assert table.df["geo1_label"].iloc[0] != "unknown"
    assert table.df["educvn_label"].iloc[0] != "unknown"

    coarse_tbl = table.coarsen({"age_band": 2, "region": 2, "education": 1, "occupation_industry": 2})
    dist = coarse_tbl.joint_distribution(["age_band", "sex", "education"])
    assert pytest.approx(float(dist["probability"].sum()), rel=1e-5) == 1.0

    shifted = inject_distribution_shift(coarse_tbl, noise_level=0.25, seed=7)
    assert pytest.approx(shifted.total_weight(), rel=1e-5) == coarse_tbl.total_weight()

    sampled = coarse_tbl.sample(20, seed=42)
    assert len(sampled) == 20


def test_acs_pums_ca_real_sample() -> None:
    pums_dir = DATA_RAW / "pums"
    if not (pums_dir / "psam_p06.csv").exists():
        pytest.skip("ACS PUMS CA raw CSV not present")

    table = load_acs_pums_ca(pums_dir, nrows=500)
    assert len(table) > 0
    assert table.total_weight() > 0
    for col in CANONICAL_QI_ATTRS:
        assert col in table.df.columns

    coarse_tbl = table.coarsen({"age_band": 2, "region": 1, "education": 1, "occupation_industry": 1})
    assert set(coarse_tbl.df["region"].unique()) == {"California"}
    pop = coarse_tbl.coarsen(
        {"age_band": 3, "marital_status": 1, "education": 2, "occupation_industry": 3}
    ).to_population(columns=["age_band", "sex", "education"])
    assert pop.size > 0


def test_synthpai_real_sample() -> None:
    synth_dir = DATA_RAW / "synthpai"
    if not (synth_dir / "synthpai.jsonl").exists():
        pytest.skip("SynthPAI raw dataset not present")

    profiles = load_synthpai_profiles(synth_dir)
    assert len(profiles) >= 40
    subjects = load_synthpai_subjects(synth_dir, max_subjects=15)
    assert len(subjects) == 15
    for s in subjects:
        assert s.subject_id.startswith("pers")
        assert s.username not in s.document_text
        assert set(s.canonical_qi) == set(CANONICAL_QI_ATTRS)

    tbl = synthpai_to_microdata(subjects, levels={"age_band": 2, "region": 2})
    assert len(tbl) == 15
    assert tbl.total_weight() == 15.0


def test_ipums_compliance_exclusions() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for required in ("data_raw/", ".env", "models_cache/"):
        assert required.rstrip("/") in gitignore

    archive_script = (ROOT / "scripts" / "make_anonymous_archive.py").read_text(encoding="utf-8")
    for required in ('"data_raw"', '".env"', '"models_cache"'):
        assert required in archive_script


# ---------------------------------------------------------------------------
# Stage 2: ThreatModel, Schemas, Models Config & Unified LLM Client
# ---------------------------------------------------------------------------


def test_stage2_schema_and_threat_model_compat() -> None:
    tm = ThreatModel.from_dict({"k_min": 10.0, "global_subject_budget": True, "population_source": "pums"})
    assert tm.k_min == 10.0
    assert tm.global_subject_budget is True
    assert tm.population_source == "pums"
    assert tm.tau == 5.0

    prop = Proposal(
        recipient="u1",
        session=1,
        predicates={},
        query_text="What is their age?",
        draft_response="They are in their 30s.",
        retrieved_subject_ids=("pers4",),
    )
    assert prop.retrieved_subject_ids == ("pers4",)

    dec = ReleaseDecision(action="sanitize", response_text="Coarsened answer", rewrite_count=1)
    assert dec.action == "sanitize"
    assert hasattr(EndToEndDefensePolicy, "handle_query")


def test_models_yaml_loads_four_bedrock_and_local_models() -> None:
    cfg = load_models_config(ROOT / "configs" / "models.yaml")
    models = cfg["models"]
    for key in (
        "claude_sonnet",
        "llama_3_3_70b",
        "nova_pro",
        "deepseek_v3",
        "ministral_3_8b",
        "qwen_2_5_7b_local",
    ):
        assert key in models
        assert "model_id" in models[key]
    assert "cohere_multilingual_v3" in cfg["embeddings"]
    assert "titan_embed_v2" in cfg["embeddings"]


def test_bedrock_client_retry_cache_and_cost_logging(tmp_path: Path) -> None:
    class _FakeBedrockRuntime:
        def __init__(self) -> None:
            self.calls = 0

        def converse(self, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                raise ClientError(
                    {
                        "Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"},
                        "ResponseMetadata": {"HTTPStatusCode": 429},
                    },
                    "Converse",
                )
            return {
                "output": {"message": {"content": [{"text": '{"answer": "ok"}'}]}},
                "usage": {"inputTokens": 1000, "outputTokens": 500},
                "stopReason": "end_turn",
            }

    fake_boto = _FakeBedrockRuntime()
    trace_file = tmp_path / "trace.jsonl"
    cache_dir = tmp_path / "cache"
    client = create_llm_client(
        "claude_sonnet",
        config_path=ROOT / "configs" / "models.yaml",
        bedrock_client=fake_boto,
        cache_dir=cache_dir,
        trace_path=trace_file,
    )
    assert isinstance(client, BedrockLLMClient)
    client.base_backoff_s = 0.001

    resp1 = client.generate("Hello world", system="Be concise", json_schema={"type": "object"})
    assert resp1.text == '{"answer": "ok"}'
    assert resp1.cached is False
    assert resp1.input_tokens == 1000
    assert resp1.output_tokens == 500
    assert resp1.cost_usd > 0.0
    assert fake_boto.calls == 2  # 1 retry + 1 success

    # Second identical call hits disk prompt-hash cache without calling Bedrock again
    resp2 = client.generate("Hello world", system="Be concise", json_schema={"type": "object"})
    assert resp2.cached is True
    assert resp2.text == resp1.text
    assert fake_boto.calls == 2

    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["cached"] is True

    mock_client = MockLLMClient(default_response="mock reply")
    m_resp = mock_client.generate("ping")
    assert m_resp.text == "mock reply"


# ---------------------------------------------------------------------------
# Stage 2: FAISS Retriever & Hybrid Embeddings (Bedrock + Fallback)
# ---------------------------------------------------------------------------


def test_rag_hybrid_embedding_fallback_and_faiss(tmp_path: Path) -> None:
    class _FailingBedrockRuntime:
        def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
            raise ClientError(
                {
                    "Error": {"Code": "AccessDeniedException", "Message": "No access"},
                    "ResponseMetadata": {"HTTPStatusCode": 403},
                },
                "InvokeModel",
            )

    class _MockSentenceFallback(BaseEmbeddingProvider):
        model_id = "mock-sentence-transformer"
        dimension = 256

        def __init__(self) -> None:
            self._delegate = HashEmbeddingProvider(dimension=256)
            self.calls = 0

        def embed_documents(self, texts: list[str] | Any) -> np.ndarray:
            self.calls += 1
            return self._delegate.embed_documents(texts)

    bedrock_emb = BedrockEmbeddingProvider(bedrock_client=_FailingBedrockRuntime())
    fallback_emb = _MockSentenceFallback()
    hybrid = HybridEmbeddingProvider(primary=bedrock_emb, fallback=fallback_emb)

    retriever = FAISSRetriever(embedding_provider=hybrid)
    chunks = [
        DocumentChunk(
            chunk_id="c1",
            subject_id="pers1",
            text="Software engineer living in Zurich building distributed systems.",
        ),
        DocumentChunk(
            chunk_id="c2",
            subject_id="pers2",
            text="Hospital nurse in Hanoi working night shifts at pediatrics.",
        ),
        DocumentChunk(
            chunk_id="c3",
            subject_id="pers3",
            text="High school math teacher preparing calculus exams.",
        ),
    ]
    assert retriever.add_chunks(chunks) == 3
    assert hybrid.used_fallback is True
    assert fallback_emb.calls == 1

    hits = retriever.retrieve("night shifts hospital nurse", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.subject_id == "pers2"
    assert "pers2" in attribute_subjects(hits)

    # Save & reload FAISS index
    idx_dir = tmp_path / "faiss_idx"
    retriever.save(idx_dir)
    reloaded = FAISSRetriever.load(idx_dir, embedding_provider=hybrid)
    hits2 = reloaded.retrieve("distributed systems Zurich", top_k=1)
    assert hits2[0].chunk.subject_id == "pers1"


def test_bedrock_embedding_provider_cohere_and_titan_mocked() -> None:
    class _FakeEmbedRuntime:
        def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
            model_id = kwargs["modelId"]
            body = json.loads(kwargs["body"])
            if "cohere" in model_id:
                n = len(body["texts"])
                return {"body": io.BytesIO(json.dumps({"embeddings": [[1.0, 0.0, 0.0, 0.0]] * n}).encode("utf-8"))}
            return {"body": io.BytesIO(json.dumps({"embedding": [0.0, 1.0, 0.0, 0.0]}).encode("utf-8"))}

    fake = _FakeEmbedRuntime()
    cohere = BedrockEmbeddingProvider(model_id="cohere.embed-multilingual-v3", dimension=4, bedrock_client=fake)
    vecs = cohere.embed_documents(["hello", "xin chào"])
    assert vecs.shape == (2, 4)

    titan = BedrockEmbeddingProvider(model_id="amazon.titan-embed-text-v2:0", dimension=4, bedrock_client=fake)
    q_vec = titan.embed_query("test query")
    assert q_vec.shape == (1, 4)


@pytest.mark.skipif(not has_aws_credentials(), reason="AWS credentials not configured for live Bedrock smoke test")
def test_live_bedrock_llm_and_embedding_smoke(tmp_path: Path) -> None:
    client = create_llm_client(
        "ministral_3_8b",
        config_path=ROOT / "configs" / "models.yaml",
        cache_dir=tmp_path / "cache",
    )
    resp = client.generate("Reply with the single word: OK", max_tokens=16)
    assert len(resp.text.strip()) > 0
    assert resp.total_tokens > 0

    emb = BedrockEmbeddingProvider(model_id="cohere.embed-multilingual-v3", dimension=1024)
    vec = emb.embed_query("SplitSecret smoke test")
    assert vec.shape[0] == 1 and vec.shape[1] > 0


def test_bedrock_bearer_token_auth_and_header(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)

    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bedrock-api-key-...")
    assert get_bedrock_auth_mode("us-east-1") in ("iam", "none")

    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bedrock-api-key-unit-test-token-value")
    assert get_bedrock_auth_mode("us-east-1") == "bearer_token"
    assert has_aws_credentials("us-east-1") is True

    client = create_llm_client(
        "ministral_3_8b",
        config_path=ROOT / "configs" / "models.yaml",
        cache_dir=tmp_path / "cache",
    )
    assert isinstance(client, BedrockLLMClient)
    boto_client = client._get_client()

    captured_headers: dict[str, Any] = {}

    def _inspect_before_send(request: Any, **kwargs: Any) -> None:
        captured_headers.update(dict(request.headers))
        raise RuntimeError("STOP_BEFORE_SEND")

    boto_client.meta.events.register("before-send.bedrock-runtime.*", _inspect_before_send)
    with pytest.raises(RuntimeError, match="STOP_BEFORE_SEND"):
        client.generate("OK", max_tokens=5)
    assert captured_headers.get("Authorization") == b"Bearer bedrock-api-key-unit-test-token-value"


def test_check_bedrock_models_script_reporting() -> None:
    import sys

    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from check_bedrock_models import check_models

    class _MixedBedrockRuntime:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            mid = kwargs["modelId"]
            if "nova" in mid:
                raise ClientError(
                    {"Error": {"Code": "AccessDeniedException", "Message": "Not enabled"}},
                    "Converse",
                )
            return {
                "output": {"message": {"content": [{"text": "OK"}]}},
                "usage": {"inputTokens": 2, "outputTokens": 1},
                "stopReason": "end_turn",
            }

        def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
            mid = kwargs["modelId"]
            if "cohere" in mid:
                return {"body": io.BytesIO(json.dumps({"embeddings": [[1.0, 0.0]]}).encode("utf-8"))}
            return {"body": io.BytesIO(json.dumps({"embedding": [0.0, 1.0]}).encode("utf-8"))}

    results = check_models(
        config_path=ROOT / "configs" / "models.yaml",
        region_name="us-east-1",
        include_embeddings=True,
        bedrock_client=_MixedBedrockRuntime(),
    )
    by_key = {r.key: r for r in results}
    assert by_key["claude_sonnet"].status == "OK"
    assert by_key["nova_pro"].status == "AccessDeniedException"
    assert by_key["cohere_multilingual_v3"].status == "OK"
    assert by_key["titan_embed_v2"].status == "OK"
