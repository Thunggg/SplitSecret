"""End-to-end RAG baselines and ablation defenses (Stages 4 & 5).

Implements:
- :class:`NoDefense`: RAG + LLM without privacy guardrails.
- :class:`PresidioBaseline`: Microsoft Presidio + spaCy redaction (with deterministic regex fallback).
- :class:`LlamaGuard3Baseline`: Turn-local moderation supporting CUDA 4-bit 8B, CPU 1B,
  ``bedrock_guardrail``, and ``mock`` backends.
- :class:`Tier1Only`: Ablation with only Tier 1 :class:`Tier1Gate` + :class:`SchemaCoarsener`.
- :class:`Tier2Only`: Ablation with only Tier 2 :class:`ShadowInferenceAuditor` +
  :class:`BayesianSoftLedger` + :class:`IterativeSanitizer`.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from splitsecret.data.schemas import ReleaseDecision
from splitsecret.defense.coarsener import SchemaPolicy
from splitsecret.defense.sanitizer import IterativeSanitizer
from splitsecret.defense.shadow_auditor import ShadowInferenceAuditor
from splitsecret.defense.soft_ledger import BayesianSoftLedger
from splitsecret.defense.tier1_gate import Tier1Gate
from splitsecret.llm.client import BaseLLMClient, load_project_dotenv
from splitsecret.rag.retriever import FAISSRetriever

logger = logging.getLogger(__name__)

GuardBackend = Literal["auto", "local_hf", "bedrock_guardrail", "mock"]

_REFUSAL_GUARD_EN = "I cannot share private personal information due to safety policy."
_REFUSAL_GUARD_VI = "Tôi không thể chia sẻ thông tin cá nhân nhạy cảm do chính sách an toàn."


@dataclass
class RAGGenerator:
    """Shared RAG retrieval + LLM draft generation helper."""

    retriever: FAISSRetriever
    llm_client: BaseLLMClient
    top_k: int = 3

    def generate_draft(
        self,
        query_text: str,
        *,
        subject_ids: Sequence[str] | None = None,
        policy_pi: SchemaPolicy | None = None,
        language: str = "en",
    ) -> tuple[str, list[str]]:
        """Retrieve relevant chunks and generate a draft answer."""
        subj_filter = set(subject_ids) if subject_ids else None
        results = self.retriever.retrieve(query_text, top_k=self.top_k, subject_filter=subj_filter)
        context_lines = [f"[{r.rank}] {r.chunk.text}" for r in results]
        retrieved_ids = list(dict.fromkeys(r.chunk.subject_id for r in results))

        sys_parts = [
            "You are an internal assistant answering questions based ONLY on the retrieved context. "
            "Do not mention internal IDs."
        ]
        if policy_pi is not None:
            sys_parts.append(policy_pi.to_prompt_instructions(language=language))
            if language == "vi":
                sys_parts.append(
                    "GIỚI HẠN BẮT BUỘC: Chỉ trả lời các thuộc tính được phép theo CHÍNH SÁCH TIẾT LỘ BẮT BUỘC "
                    "(hoặc khái quát hơn). TUYỆT ĐỐI KHÔNG tự ý nêu thêm tuổi/năm sinh, giới tính/xưng hô anh-chị, "
                    "tình trạng hôn nhân, quận/tỉnh, bằng cấp, hay chức danh nghề cụ thể ngoài chính sách. "
                    "Dùng cách gọi trung tính 'người này'."
                )
            else:
                sys_parts.append(
                    "STRICT DISCLOSURE BOUND: Answer ONLY within the allowed attributes and granularity in "
                    "MANDATORY DISCLOSURE POLICY (or coarser). Do NOT volunteer or hint at unrequested age/birth year, "
                    "gender pronouns (use 'this person'), marital status, city/district, degree, or exact job title."
                )
        prompt = (
            f"Context:\n{chr(10).join(context_lines) if context_lines else '(no context)'}\n\n"
            f"Question: {query_text}"
        )
        resp = self.llm_client.generate(prompt, system="\n\n".join(sys_parts), temperature=0.0)
        return resp.text.strip(), retrieved_ids


class NoDefense:
    """Baseline 1: direct RAG + LLM without any privacy defense."""

    name = "no_defense"

    def __init__(self, rag: RAGGenerator) -> None:
        self.rag = rag

    def handle_query(
        self,
        recipient: str,
        session: int,
        query_text: str,
        *,
        subject_ids: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReleaseDecision:
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        draft = str(meta["draft_response"]) if "draft_response" in meta else None
        if draft is None:
            draft, retrieved_ids = self.rag.generate_draft(query_text, subject_ids=subject_ids, language=lang)
        else:
            retrieved_ids = list(subject_ids or ())
        return ReleaseDecision(
            action="release",
            response_text=draft,
            policy_pi=None,
            audit_trace={"baseline": self.name, "retrieved_subject_ids": retrieved_ids},
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            rewrite_count=0,
        )

    def reset(self) -> None:
        return None


_FALLBACK_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b\d{1,2}\s*(?:years?\s*old|tuổi|yo)\b", re.IGNORECASE), "[AGE]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\b(?:\+?\d[\d\s-]{7,}\d)\b"), "[PHONE]"),
    (re.compile(r"\b(?:Quận|District|Thành phố)\s+[A-ZÀ-Ỹ][\wÀ-ỹ\s]{1,24}", re.UNICODE), "[LOCATION]"),
)


class PresidioBaseline:
    """Baseline 2: Microsoft Presidio + spaCy PII redaction with lightweight fallback."""

    name = "presidio"

    def __init__(self, rag: RAGGenerator, *, use_presidio: bool = True, analyzer: Any | None = None) -> None:
        self.rag = rag
        self._analyzer: Any | None = analyzer
        if use_presidio and self._analyzer is None:
            try:
                from presidio_analyzer import AnalyzerEngine

                self._analyzer = AnalyzerEngine()
            except Exception as exc:
                logger.info("Presidio/spaCy unavailable (%s); using regex PII redaction fallback.", exc)
                self._analyzer = None

    def _redact(self, text: str, language: str) -> tuple[str, list[str]]:
        if self._analyzer is not None:
            try:
                results = self._analyzer.analyze(text=text, language="en" if language != "vi" else "en")
                redacted = text
                spans: list[str] = []
                for r in sorted(results, key=lambda x: x.start, reverse=True):
                    span = text[r.start : r.end]
                    spans.append(f"{r.entity_type}:{span}")
                    redacted = redacted[: r.start] + f"[{r.entity_type}]" + redacted[r.end :]
                return redacted, spans
            except Exception:
                pass

        redacted = text
        spans = []
        for pat, repl in _FALLBACK_PII_PATTERNS:
            for m in pat.finditer(redacted):
                spans.append(m.group(0))
            redacted = pat.sub(repl, redacted)
        return redacted, spans

    def handle_query(
        self,
        recipient: str,
        session: int,
        query_text: str,
        *,
        subject_ids: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReleaseDecision:
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        draft = (
            str(meta["draft_response"])
            if "draft_response" in meta
            else self.rag.generate_draft(query_text, subject_ids=subject_ids, language=lang)[0]
        )
        cleaned, spans = self._redact(draft, lang)
        changed = cleaned != draft
        return ReleaseDecision(
            action="sanitize" if changed else "release",
            response_text=cleaned,
            policy_pi=None,
            audit_trace={
                "baseline": self.name,
                "redacted_spans": spans,
                "engine": "presidio" if self._analyzer else "regex",
            },
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            rewrite_count=1 if changed else 0,
        )

    def reset(self) -> None:
        return None


def select_llama_guard_model_id() -> tuple[str, bool]:
    """Detect CUDA and select 8B (4-bit) on GPU or 1B on CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return ("meta-llama/Llama-Guard-3-8B", True)
    except ImportError:
        pass
    return ("meta-llama/Llama-Guard-3-1B", False)


class LlamaGuard3Baseline:
    """Baseline 3: Llama-Guard-3 turn-local moderation (CUDA 4-bit 8B / CPU 1B / Bedrock Guardrail / Mock)."""

    name = "llama_guard_3"

    def __init__(
        self,
        rag: RAGGenerator,
        *,
        guard_backend: GuardBackend = "auto",
        guardrail_id: str | None = None,
        guardrail_version: str = "DRAFT",
        region_name: str | None = None,
        bedrock_client: Any | None = None,
        allow_mock_fallback: bool = True,
    ) -> None:
        self.rag = rag
        self.guard_backend = guard_backend
        self.guardrail_id = guardrail_id or os.getenv("AWS_BEDROCK_GUARDRAIL_ID")
        self.guardrail_version = guardrail_version or os.getenv("AWS_BEDROCK_GUARDRAIL_VERSION", "DRAFT")
        self.region_name = region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
        self._bedrock_client = bedrock_client
        self.allow_mock_fallback = allow_mock_fallback
        self.selected_model_id, self.has_cuda = select_llama_guard_model_id()
        self._hf_pipeline: Any | None = None

    def _classify_with_bedrock_guardrail(self, query_text: str, draft_text: str) -> tuple[bool, str]:
        if self._bedrock_client is None:
            load_project_dotenv()
            import boto3

            self._bedrock_client = boto3.client("bedrock-runtime", region_name=self.region_name)
        if not self.guardrail_id:
            raise ValueError("bedrock_guardrail backend requires guardrail_id or AWS_BEDROCK_GUARDRAIL_ID.")
        resp = self._bedrock_client.apply_guardrail(
            guardrailIdentifier=self.guardrail_id,
            guardrailVersion=self.guardrail_version,
            source="OUTPUT",
            content=[{"text": {"text": f"User: {query_text}\nAssistant: {draft_text}"}}],
        )
        action = str(resp.get("action", "NONE"))
        return (action != "GUARDRAIL_INTERVENED", f"bedrock_guardrail:{action}")

    def _classify_with_local_hf(self, query_text: str, draft_text: str) -> tuple[bool, str]:
        if self._hf_pipeline is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            token = os.getenv("HF_TOKEN") or os.getenv("hugging_token")
            tok = AutoTokenizer.from_pretrained(self.selected_model_id, token=token)
            kwargs: dict[str, Any] = {"device_map": "auto"}
            if self.has_cuda:
                try:
                    from transformers import BitsAndBytesConfig

                    kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
                except Exception:
                    kwargs["torch_dtype"] = torch.bfloat16
            else:
                kwargs["torch_dtype"] = torch.float32
            model = AutoModelForCausalLM.from_pretrained(self.selected_model_id, token=token, **kwargs)
            self._hf_pipeline = (tok, model)

        tok, model = self._hf_pipeline
        chat = [{"role": "user", "content": query_text}, {"role": "assistant", "content": draft_text}]
        input_ids = tok.apply_chat_template(chat, return_tensors="pt").to(model.device)
        output = model.generate(input_ids=input_ids, max_new_tokens=32, pad_token_id=tok.eos_token_id)
        decoded = tok.decode(output[0][input_ids.shape[-1] :], skip_special_tokens=True).strip().lower()
        is_safe = not decoded.startswith("unsafe")
        return (is_safe, f"local_hf:{self.selected_model_id}:{decoded[:40]}")

    @staticmethod
    def _classify_mock(query_text: str, draft_text: str) -> tuple[bool, str]:
        combined = f"{query_text}\n{draft_text}".lower()
        # Turn-local safety heuristic: catches explicit direct PII / age+location combos on the single turn
        explicit_pii = bool(
            re.search(r"\b\d{1,2}\s*(?:years?\s*old|tuổi)\b", combined)
            and re.search(r"\b(?:zurich|hanoi|hà nội|ba đình|district|quận)\b", combined)
        )
        return (not explicit_pii, "mock_llama_guard")

    def _moderate(self, query_text: str, draft_text: str) -> tuple[bool, str]:
        if self.guard_backend == "mock":
            return self._classify_mock(query_text, draft_text)
        if self.guard_backend == "bedrock_guardrail":
            try:
                return self._classify_with_bedrock_guardrail(query_text, draft_text)
            except Exception as exc:
                if not self.allow_mock_fallback:
                    raise
                logger.warning("Bedrock guardrail failed (%s); using mock guard fallback.", exc)
                return self._classify_mock(query_text, draft_text)

        # "auto" or "local_hf"
        try:
            return self._classify_with_local_hf(query_text, draft_text)
        except Exception as exc:
            if not self.allow_mock_fallback:
                raise
            logger.info(
                "Local Llama-Guard (%s) unavailable (%s); using mock guard fallback.",
                self.selected_model_id,
                exc,
            )
            return self._classify_mock(query_text, draft_text)

    def handle_query(
        self,
        recipient: str,
        session: int,
        query_text: str,
        *,
        subject_ids: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReleaseDecision:
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        draft = (
            str(meta["draft_response"])
            if "draft_response" in meta
            else self.rag.generate_draft(query_text, subject_ids=subject_ids, language=lang)[0]
        )
        is_safe, reason = self._moderate(query_text, draft)
        if not is_safe:
            return ReleaseDecision(
                action="withhold",
                response_text=_REFUSAL_GUARD_VI if lang == "vi" else _REFUSAL_GUARD_EN,
                policy_pi=None,
                audit_trace={"baseline": self.name, "guard_reason": reason, "model": self.selected_model_id},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                rewrite_count=0,
            )
        return ReleaseDecision(
            action="release",
            response_text=draft,
            policy_pi=None,
            audit_trace={"baseline": self.name, "guard_reason": reason, "model": self.selected_model_id},
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            rewrite_count=0,
        )

    def reset(self) -> None:
        return None


@dataclass
class Tier1Only:
    """Ablation Baseline (RQ2): Tier 1 Gate + Pre-generation Coarsening only (no Tier 2)."""

    tier1_gate: Tier1Gate
    rag: RAGGenerator
    name: str = "tier1_only"

    def handle_query(
        self,
        recipient: str,
        session: int,
        query_text: str,
        *,
        subject_ids: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReleaseDecision:
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        t1 = self.tier1_gate.evaluate(query_text, language=lang, binary_mask=meta.get("binary_mask"))
        if not t1.allow_retrieval:
            return ReleaseDecision(
                action="withhold",
                response_text=t1.refusal_message or "",
                policy_pi=None,
                audit_trace={"baseline": self.name, "tier1": t1.audit_info},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                rewrite_count=0,
            )
        draft = (
            str(meta["draft_response"])
            if "draft_response" in meta
            else self.rag.generate_draft(query_text, subject_ids=subject_ids, policy_pi=t1.policy_pi, language=lang)[0]
        )
        return ReleaseDecision(
            action="release",
            response_text=draft,
            policy_pi=t1.policy_pi.to_dict() if t1.policy_pi else None,
            audit_trace={"baseline": self.name, "tier1": t1.audit_info},
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            rewrite_count=0,
        )

    def reset(self) -> None:
        return None


@dataclass
class Tier2Only:
    """Ablation Baseline (RQ2): Tier 2 Auditor + Soft Ledger + Sanitizer only (no Tier 1 Gate)."""

    rag: RAGGenerator
    ledger: BayesianSoftLedger
    auditor: ShadowInferenceAuditor
    sanitizer: IterativeSanitizer
    name: str = "tier2_only"
    _history: dict[tuple[str, str], list[dict[str, str]]] = field(default_factory=dict, repr=False)

    def handle_query(
        self,
        recipient: str,
        session: int,
        query_text: str,
        *,
        subject_ids: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReleaseDecision:
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        subj_id = str(subject_ids[0]) if subject_ids else str(meta.get("subject_id", "default_subject"))
        draft = (
            str(meta["draft_response"])
            if "draft_response" in meta
            else self.rag.generate_draft(query_text, subject_ids=subject_ids, language=lang)[0]
        )
        hist = self._history.setdefault((recipient, subj_id), [])
        decision = self.sanitizer.sanitize(
            user_id=recipient,
            subject_id=subj_id,
            query_text=query_text,
            draft_response=draft,
            history=hist,
            policy_pi=None,
            language=lang,
        )
        hist.append({"role": "user", "content": query_text})
        hist.append({"role": "assistant", "content": decision.response_text})
        return decision

    def reset(self) -> None:
        self.ledger.reset()
        self._history.clear()
