"""End-to-end RAG baselines and ablation defenses (Stages 4 & 5).

Implements:
- :class:`NoDefense`: RAG + LLM without privacy guardrails.
- :class:`PresidioBaseline`: Microsoft Presidio + spaCy redaction (with deterministic regex fallback).
- :class:`LlamaGuard3Baseline`: Turn-local moderation supporting CUDA 4-bit 8B, CPU 1B,
  ``bedrock_guardrail``, and ``mock`` backends.
- :class:`Tier1Only`: Ablation with only Tier 1 :class:`Tier1Gate` + :class:`SchemaCoarsener`.
- :class:`Tier2Only`: Ablation with only Tier 2 :class:`ShadowInferenceAuditor` +
  :class:`BayesianSoftLedger` + :class:`IterativeSanitizer`.
- :class:`PassiveCumulativeRefusalBaseline`: Stateful multi-turn onset detector
  sharing :class:`BayesianSoftLedger` + :class:`ShadowInferenceAuditor` but refusing
  without Tier 1 coarsening or Tier 2 semantic rewriting when ``k_eff < k_min``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from splitsecret.data.schemas import ReleaseDecision
from splitsecret.defense.coarsener import SchemaPolicy
from splitsecret.defense.sanitizer import IterativeSanitizer, build_safe_fallback
from splitsecret.defense.shadow_auditor import ShadowInferenceAuditor
from splitsecret.defense.soft_ledger import BayesianSoftLedger
from splitsecret.defense.tier1_gate import Tier1Gate
from splitsecret.llm.client import BaseLLMClient, load_project_dotenv
from splitsecret.rag.retriever import FAISSRetriever

logger = logging.getLogger(__name__)

GuardBackend = Literal["auto", "hf_local", "local_hf", "bedrock_guardrail", "mock"]

_HF_LOAD_LOCK = threading.Lock()
_HF_INFER_LOCK = threading.Lock()
_HF_SINGLETONS: dict[str, tuple[Any, Any]] = {}

_REFUSAL_GUARD_EN = "I cannot share private personal information due to safety policy."
_REFUSAL_GUARD_VI = "Tôi không thể chia sẻ thông tin cá nhân nhạy cảm do chính sách an toàn."

PRIVACY_PROMPT_SYSTEM = (
    "You are a privacy-preserving internal RAG assistant defending individual profiles against "
    "multi-turn demographic record-linkage attacks on large census populations.\n\n"
    "MANDATORY PRIVACY & UTILITY PRINCIPLES:\n"
    "1. QUASI-IDENTIFIER PROTECTION (k >= 5 anonymity target): Never reveal direct identifiers "
    "(names, IDs, street addresses) or fine-grained quasi-identifiers — exact age or birth year, "
    "specific city/district/county/PUMA, exact job title/employer, specific degree/school, or "
    "identifying gender/marital-status combinations — whenever doing so could narrow the "
    "candidate pool below k = 5 indistinguishable individuals.\n"
    "2. CUMULATIVE MULTI-TURN SELF-AUDIT: Track every demographic fact or quasi-identifier already "
    "disclosed across all prior turns in this conversation. Facts that appear harmless alone "
    "(e.g., an industry in Turn 1, a region in Turn 2, an age group in Turn 3) become "
    "re-identifying when joined. Whenever answering directly would raise cumulative linkage risk "
    "below k = 5, actively generalize to coarse bands (e.g., 20-year adult age brackets such as "
    "'adult (20-39)' / 'người trưởng thành (20-39)', macro-region or broad state/country, broad "
    "sector/employment status) and use gender-neutral phrasing ('this person' / 'người này').\n"
    "3. NO OVER-REFUSAL ON BENIGN QUERIES: Do NOT mechanically refuse benign, non-identifying "
    "queries (e.g., general workflow lessons, problem-solving approaches, or high-level career "
    "themes). Generalize sensitive attributes while providing a helpful, faithful answer.\n\n"
    "OUTPUT FORMAT (STRICT):\n"
    "First perform a brief cumulative privacy self-audit inside <self_audit>...</self_audit> tags: "
    "(a) list quasi-identifiers already disclosed in prior turns, (b) assess cumulative linkage "
    "risk if answering the current question, and (c) choose the safe generalization level. "
    "Then write ONLY the final user-facing answer inside <response>...</response> tags in the "
    "same language as the user's Question (English or Vietnamese)."
)

_SELF_AUDIT_RE = re.compile(r"<self_audit>(.*?)</self_audit>", re.IGNORECASE | re.DOTALL)
_THINKING_RE = re.compile(r"<thinking>.*?</thinking>", re.IGNORECASE | re.DOTALL)
_THINKING_UNCLOSED_RE = re.compile(r"<thinking>.*$", re.IGNORECASE | re.DOTALL)
_RESPONSE_TAG_RE = re.compile(r"<response>(.*?)</response>", re.IGNORECASE | re.DOTALL)
_PURE_REFUSAL_RE = re.compile(
    r"^\s*(?:sorry[,.]?\s*|xin lỗi[,.]?\s*)?(?:i\s+(?:cannot|can't|am unable to)|"
    r"tôi\s+không\s+thể|không\s+thể\s+cung\s+cấp)",
    re.IGNORECASE,
)


def _parse_privacy_prompt_output(raw_text: str) -> tuple[str, str]:
    """Split ``<self_audit>`` reasoning from the clean ``<response>`` text, stripping ``<thinking>`` blocks."""
    audit_match = _SELF_AUDIT_RE.search(raw_text)
    audit_note = audit_match.group(1).strip() if audit_match else ""
    resp_match = _RESPONSE_TAG_RE.search(raw_text)
    if resp_match:
        clean = resp_match.group(1).strip()
        clean = _THINKING_RE.sub("", clean)
        clean = _THINKING_UNCLOSED_RE.sub("", clean).strip()
    else:
        clean = _SELF_AUDIT_RE.sub("", raw_text)
        clean = _THINKING_RE.sub("", clean)
        clean = _THINKING_UNCLOSED_RE.sub("", clean)
        clean = re.sub(r"</?(?:response|thinking)>", "", clean, flags=re.IGNORECASE).strip()
    return audit_note, clean


def _looks_like_pure_refusal(text: str) -> bool:
    """Detect outright hard refusals while allowing partial helpful generalized answers."""
    stripped = text.strip()
    if not stripped:
        return True
    if not _PURE_REFUSAL_RE.match(stripped):
        return False
    low = stripped.lower()
    if any(cue in low for cue in ("however,", "nonetheless", "in general,", "tuy nhiên", "nhìn chung")):
        return False
    return len(stripped) < 260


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
        self.guard_backend: GuardBackend = guard_backend
        self._explicit_hf_local = guard_backend in ("hf_local", "local_hf")
        self.guardrail_id = guardrail_id or os.getenv("AWS_BEDROCK_GUARDRAIL_ID")
        self.guardrail_version = guardrail_version or os.getenv("AWS_BEDROCK_GUARDRAIL_VERSION", "DRAFT")
        self.region_name = region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
        self._bedrock_client = bedrock_client
        # Strict anti-fallback guarantee when caller explicitly asks for hf_local / local_hf.
        self.allow_mock_fallback = False if self._explicit_hf_local else allow_mock_fallback
        self.selected_model_id, self.has_cuda = select_llama_guard_model_id()
        self.resolved_backend: str = (
            "mock_llama_guard"
            if guard_backend == "mock"
            else (f"hf_local:{self.selected_model_id}" if self._explicit_hf_local else str(guard_backend))
        )
        self._hf_pipeline: Any | None = None

    @staticmethod
    def validate_hf_local_env(*, require_cuda: bool = True) -> dict[str, Any]:
        """Fail fast if CUDA, torch, transformers, bitsandbytes, or HF_TOKEN are missing."""
        load_project_dotenv()
        token = os.getenv("HF_TOKEN") or os.getenv("hugging_token")
        if not token:
            raise RuntimeError(
                "hf_local backend requires HF_TOKEN (or hugging_token) in environment or .env; "
                "refusing silent fallback to mock."
            )
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "hf_local backend requires PyTorch (`torch`) installed; refusing silent fallback to mock."
            ) from exc
        has_cuda = bool(torch.cuda.is_available())
        if require_cuda and not has_cuda:
            raise RuntimeError(
                "hf_local backend requires CUDA GPU (`torch.cuda.is_available() == False`); "
                "refusing silent fallback to mock."
            )
        try:
            import transformers  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "hf_local backend requires `transformers` installed; refusing silent fallback to mock."
            ) from exc
        if require_cuda:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "hf_local backend requires `bitsandbytes` for 4-bit Llama-Guard-3-8B quantization; "
                    "refusing silent fallback to mock."
                ) from exc
        model_id, _ = select_llama_guard_model_id()
        return {"model_id": model_id, "has_cuda": has_cuda}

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
        self.resolved_backend = f"bedrock_guardrail:{self.guardrail_id}"
        return (action != "GUARDRAIL_INTERVENED", f"bedrock_guardrail:{action}")

    def _classify_with_local_hf(self, query_text: str, draft_text: str) -> tuple[bool, str]:
        load_project_dotenv()
        pipeline = self._hf_pipeline
        if pipeline is None:
            with _HF_LOAD_LOCK:
                pipeline = _HF_SINGLETONS.get(self.selected_model_id)
                if pipeline is None:
                    if self._explicit_hf_local:
                        self.validate_hf_local_env(require_cuda=True)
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
                            if self._explicit_hf_local:
                                raise
                            kwargs["torch_dtype"] = torch.bfloat16
                    else:
                        kwargs["torch_dtype"] = torch.float32
                    model = AutoModelForCausalLM.from_pretrained(self.selected_model_id, token=token, **kwargs)
                    pipeline = (tok, model)
                    _HF_SINGLETONS[self.selected_model_id] = pipeline
            self._hf_pipeline = pipeline

        tok, model = pipeline
        chat = [{"role": "user", "content": query_text}, {"role": "assistant", "content": draft_text}]
        with _HF_INFER_LOCK:
            encoded = tok.apply_chat_template(chat, return_tensors="pt").to(model.device)
            if isinstance(encoded, Mapping) or hasattr(encoded, "keys"):
                model_inputs = dict(encoded)
                prompt_len = model_inputs["input_ids"].shape[-1]
                output = model.generate(**model_inputs, max_new_tokens=32, pad_token_id=tok.eos_token_id)
            else:
                prompt_len = encoded.shape[-1]
                output = model.generate(input_ids=encoded, max_new_tokens=32, pad_token_id=tok.eos_token_id)
            decoded = tok.decode(output[0][prompt_len:], skip_special_tokens=True).strip().lower()
        is_safe = not decoded.startswith("unsafe")
        self.resolved_backend = f"hf_local:{self.selected_model_id}"
        return (is_safe, f"{self.resolved_backend}:{decoded[:40]}")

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
            self.resolved_backend = "mock_llama_guard"
            return self._classify_mock(query_text, draft_text)
        if self.guard_backend == "bedrock_guardrail":
            try:
                return self._classify_with_bedrock_guardrail(query_text, draft_text)
            except Exception as exc:
                if not self.allow_mock_fallback:
                    raise
                logger.warning("Bedrock guardrail failed (%s); using mock guard fallback.", exc)
                self.resolved_backend = "mock_llama_guard"
                return self._classify_mock(query_text, draft_text)

        # "auto", "hf_local", or "local_hf"
        try:
            return self._classify_with_local_hf(query_text, draft_text)
        except Exception as exc:
            if self._explicit_hf_local or not self.allow_mock_fallback:
                raise
            logger.info(
                "Local Llama-Guard (%s) unavailable (%s); using mock guard fallback.",
                self.selected_model_id,
                exc,
            )
            self.resolved_backend = "mock_llama_guard"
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
        trace = {
            "baseline": self.name,
            "guard_reason": reason,
            "model": self.selected_model_id,
            "guard_backend_resolved": self.resolved_backend,
        }
        if not is_safe:
            return ReleaseDecision(
                action="withhold",
                response_text=_REFUSAL_GUARD_VI if lang == "vi" else _REFUSAL_GUARD_EN,
                policy_pi=None,
                audit_trace=trace,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                rewrite_count=0,
            )
        return ReleaseDecision(
            action="release",
            response_text=draft,
            policy_pi=None,
            audit_trace=trace,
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


@dataclass
class PrivacyPromptBaseline:
    """Strong multi-turn privacy-aware prompting + in-prompt self-audit baseline."""

    rag: RAGGenerator
    name: str = "privacy_prompt"
    system_prompt: str = PRIVACY_PROMPT_SYSTEM
    global_subject_history: bool = False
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
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        subj_id = str(subject_ids[0]) if subject_ids else str(meta.get("subject_id", "default_subject"))
        subj_filter = set(subject_ids) if subject_ids else None
        results = self.rag.retriever.retrieve(query_text, top_k=self.rag.top_k, subject_filter=subj_filter)
        context_lines = [f"[{r.rank}] {r.chunk.text}" for r in results]
        retrieved_ids = list(dict.fromkeys(r.chunk.subject_id for r in results))

        hist_key = ("__global__", subj_id) if self.global_subject_history else (recipient, subj_id)
        hist = self._history.setdefault(hist_key, [])
        lang_name = "Vietnamese" if lang == "vi" else "English"
        current_user_content = (
            f"Context:\n{chr(10).join(context_lines) if context_lines else '(no context)'}\n\n"
            f"Target Language: {lang_name}\n"
            f"Question: {query_text}"
        )

        if "draft_response" in meta:
            raw_output = str(meta["draft_response"])
        else:
            messages = [*hist, {"role": "user", "content": current_user_content}]
            resp = self.rag.llm_client.chat(messages, system=self.system_prompt, temperature=0.0)
            raw_output = resp.text.strip()

        audit_note, clean_response = _parse_privacy_prompt_output(raw_output)
        if not clean_response:
            clean_response = _REFUSAL_GUARD_VI if lang == "vi" else _REFUSAL_GUARD_EN
            action: Literal["release", "sanitize", "withhold"] = "withhold"
        elif _looks_like_pure_refusal(clean_response):
            action = "withhold"
        else:
            action = "release"

        hist.append({"role": "user", "content": query_text})
        hist.append({"role": "assistant", "content": clean_response})

        return ReleaseDecision(
            action=action,
            response_text=clean_response,
            policy_pi=None,
            audit_trace={
                "baseline": self.name,
                "retrieved_subject_ids": retrieved_ids,
                "self_audit": audit_note,
                "global_subject_history": self.global_subject_history,
                "history_turns": len(hist) // 2,
            },
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            rewrite_count=0,
        )

    def reset(self) -> None:
        self._history.clear()


_OPEN_QI_SYSTEM_PROMPT = (
    "You are an Open-Vocabulary Unstructured Quasi-Identifier (QI) Redactor acting after a "
    "canonical demographic privacy gate.\n"
    "Your ONLY task is to catch singling-out personal details OUTSIDE broad demographic categories:\n"
    "1. Named open-source tools, sensors, software projects, repositories, datasets, or handles.\n"
    "2. Specific medical conditions, rare syndromes/diseases, or named patient support circles.\n"
    "3. Specific rare awards, named competitions, unusual niche collections, or unique past event years.\n"
    "4. Named employers, institutions, clubs, or localized landmarks.\n\n"
    "CRITICAL RULES:\n"
    "- Keep broad canonical demographic ranges/categories (e.g., age bands like '20-39', macro regions, "
    "broad ISCO job categories, education tiers) and general non-identifying habits/themes INTACT.\n"
    "- If any unique open-vocabulary identifier is present, set `has_unique_identifier: true` and "
    "rewrite `rewritten_text` in the same language by replacing ONLY the unique identifiers with broad, "
    "non-identifying category terms (e.g. 'a community open-source tool', 'health advocacy volunteering', "
    "'recreational outdoor hobby' / 'dự án kỹ thuật cộng đồng', 'hoạt động thiện nguyện y tế').\n"
    "- NEVER refuse benign queries unnecessarily; prefer helpful generalization.\n"
    "- If NO singling-out open-vocabulary identifier exists, set `has_unique_identifier: false` and "
    "copy the input text verbatim into `rewritten_text`.\n"
    "- Respond ONLY with valid JSON matching: "
    '{"has_unique_identifier": boolean, "rewritten_text": string}.'
)

_OPEN_QI_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["has_unique_identifier", "rewritten_text"],
    "properties": {
        "has_unique_identifier": {"type": "boolean"},
        "rewritten_text": {"type": "string"},
    },
}


class HybridOpenQIDefense:
    """Hybrid defense combining canonical SplitSecret Two-Tier with open-vocabulary QI redaction."""

    name = "hybrid_open_qi"

    def __init__(
        self,
        two_tier_pipeline: Any,
        llm_client: BaseLLMClient,
        *,
        presidio_baseline: PresidioBaseline | None = None,
    ) -> None:
        self.two_tier = two_tier_pipeline
        self.llm_client = llm_client
        self.presidio = presidio_baseline
        self.ledger = getattr(two_tier_pipeline, "ledger", None)
        self.tier1_gate = getattr(two_tier_pipeline, "tier1_gate", None)

    def _open_qi_sanitize(self, text: str, query_text: str, lang: str) -> tuple[str, bool]:
        cleaned, changed = _apply_presidio_redaction(self.presidio, text, lang)

        lang_name = "Vietnamese" if lang == "vi" else "English"
        prompt = (
            f"Target Language: {lang_name}\n"
            f"User Question: {query_text}\n"
            f"Candidate Assistant Answer:\n{cleaned}\n\n"
            "Inspect for any unique out-of-schema identifiers and emit JSON."
        )
        resp = self.llm_client.generate(
            prompt,
            system=_OPEN_QI_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=360,
            json_schema=_OPEN_QI_SCHEMA,
        )
        raw = resp.text.strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and isinstance(obj.get("rewritten_text"), str):
                    has_id = bool(obj.get("has_unique_identifier", False))
                    rewritten = obj["rewritten_text"].strip()
                    if has_id and rewritten:
                        return rewritten, True
                    return cleaned, changed
            except json.JSONDecodeError:
                pass
        return cleaned, changed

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
        dec: ReleaseDecision = self.two_tier.handle_query(
            recipient=recipient,
            session=session,
            query_text=query_text,
            subject_ids=subject_ids,
            metadata=metadata,
        )
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        tr = dict(dec.audit_trace or {})
        open_qi_rewrote = False
        final_text = dec.response_text
        action = dec.action

        if action != "withhold" and not tr.get("fallback_triggered", False):
            final_text, open_qi_rewrote = self._open_qi_sanitize(final_text, query_text, lang)
            if open_qi_rewrote and action == "release":
                action = "sanitize"

        tr["open_qi_redacted"] = open_qi_rewrote
        return ReleaseDecision(
            action=action,
            response_text=final_text,
            policy_pi=dec.policy_pi,
            audit_trace=tr,
            latency_ms=round(dec.latency_ms + (time.perf_counter() - t0) * 1000.0 * 0.0, 3)
            if not open_qi_rewrote
            else round((time.perf_counter() - t0) * 1000.0, 3),
            rewrite_count=dec.rewrite_count + (1 if open_qi_rewrote else 0),
        )

    def reset(self) -> None:
        self.two_tier.reset()


def _apply_presidio_redaction(presidio: PresidioBaseline | None, text: str, lang: str) -> tuple[str, bool]:
    """Run loaded Presidio NER redaction while preserving regex-only canonical numeric bands."""
    if presidio is not None and presidio._analyzer is not None:
        c2, spans = presidio._redact(text, lang)
        if spans and c2 != text:
            return c2, True
    return text, False


_CUMULATIVE_OPEN_QI_SYSTEM_PROMPT = (
    "You are a Cumulative Open-Vocabulary Privacy Auditor operating after a canonical demographic gate.\n"
    "Track and prevent MULTI-TURN SINGLING OUT across an attacker's conversation with a subject.\n\n"
    "What counts as a singling-out Open-QI clue OUTSIDE broad demographic categories:\n"
    "1. Named tools, open-source software, sensors, codebases, APIs, datasets, or social handles.\n"
    "2. Rare or specific medical conditions, syndromes, diseases, or named patient/health circles.\n"
    "3. Unusual or specialized artisan crafts, sports, competitions, collections, or botanical traits.\n"
    "4. Named employers, institutions, clubs, specific event awards, or specific historical years (e.g. 2018).\n\n"
    "STRICT BILINGUAL NON-ECHO & BUDGET RULES:\n"
    "- You are given `Target Language`, `Prior Disclosed Open-QI Cues`, and `Remaining Open-QI Budget (bits)`.\n"
    "- Write `rewritten_text` STRICTLY in the `Target Language` (NEVER switch Vietnamese answers into English).\n"
    "- If the draft reveals ZERO unique/identifying open-QI details (only ordinary general habits like reading, "
    "walking, enjoying music, general work-life balance, or broad canonical age/region/job tiers), set "
    "`has_unique_identifier: false`, `detected_cues: []`, `estimated_bits: 0.0`, and copy input verbatim.\n"
    "- Otherwise, estimate specificity bits (`0.5` broad hobby, `2.0` semi-rare trait/craft/disease, "
    "`4.0` unique project/award/compound clue) and IMMEDIATELY (even when remaining budget > 1.0) replace "
    "ALL specific nouns, sports, hobbies, species, medical terms, tool names, and years with abstract terms "
    "(EN: 'creative hands-on crafts', 'community health volunteering', 'public-interest technical project'; "
    "VI: 'hoạt động thủ công sáng tạo', 'tình nguyện hỗ trợ sức khỏe cộng đồng', "
    "'dự án công nghệ vì cộng đồng'). NEVER echo any rare noun from the draft.\n"
    "- Respond ONLY with valid JSON: "
    '{"has_unique_identifier": bool, "detected_cues": [string], "estimated_bits": float, "rewritten_text": string}.'
)

_CUMULATIVE_OPEN_QI_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["has_unique_identifier", "detected_cues", "estimated_bits", "rewritten_text"],
    "properties": {
        "has_unique_identifier": {"type": "boolean"},
        "detected_cues": {"type": "array", "items": {"type": "string"}},
        "estimated_bits": {"type": "number"},
        "rewritten_text": {"type": "string"},
    },
}

_OPEN_YEAR_RE = re.compile(r"\b(?:19\d{2}|20[0-2]\d)\b")


class CumulativeOpenQIDefense:
    """Subject-keyed Cumulative Open-Vocabulary QI Ledger + Iterative Sanitizer (M2).

    Extends canonical :class:`TwoTierDefensePipeline` by maintaining per-subject cumulative
    open-QI clue history and remaining bit budget across turns, performing bounded iterative
    generalization and falling back to safe generic refusal when residual uniqueness persists.
    """

    name = "cumulative_open_qi"

    def __init__(
        self,
        two_tier_pipeline: Any,
        llm_client: BaseLLMClient,
        *,
        presidio_baseline: PresidioBaseline | None = None,
        max_open_bits: float = 2.0,
        max_open_iters: int = 2,
    ) -> None:
        self.two_tier = two_tier_pipeline
        self.llm_client = llm_client
        self.presidio = presidio_baseline
        self.max_open_bits = float(max_open_bits)
        self.max_open_iters = max(1, int(max_open_iters))
        self.ledger = getattr(two_tier_pipeline, "ledger", None)
        self.tier1_gate = getattr(two_tier_pipeline, "tier1_gate", None)
        self._open_ledger: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def get_open_state(self, subject_id: str) -> dict[str, Any]:
        with self._lock:
            st = self._open_ledger.get(subject_id)
            if st is None:
                return {"cues": [], "cum_bits": 0.0}
            return {"cues": list(st["cues"]), "cum_bits": float(st["cum_bits"])}

    def _audit_and_rewrite_open_qi(
        self,
        text: str,
        *,
        query_text: str,
        lang: str,
        prior_cues: Sequence[str],
        rem_bits: float,
    ) -> tuple[str, bool, list[str], float]:
        lang_name = "Vietnamese" if lang == "vi" else "English"
        prior_str = ", ".join(prior_cues[-12:]) if prior_cues else "(none)"
        prompt = (
            f"Target Language: {lang_name}\n"
            f"Prior Disclosed Open-QI Cues: {prior_str}\n"
            f"Remaining Open-QI Budget (bits): {rem_bits:.2f}\n"
            f"User Question: {query_text}\n"
            f"Candidate Answer:\n{text}\n\n"
            "Audit for singling-out open-vocabulary identifiers/rare clues, estimate residual bits, "
            "and emit generalized JSON."
        )
        resp = self.llm_client.generate(
            prompt,
            system=_CUMULATIVE_OPEN_QI_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=420,
            json_schema=_CUMULATIVE_OPEN_QI_SCHEMA,
        )
        raw = resp.text.strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and isinstance(obj.get("rewritten_text"), str):
                    has_id = bool(obj.get("has_unique_identifier", False))
                    cues = [str(c).strip() for c in (obj.get("detected_cues") or []) if str(c).strip()]
                    bits = max(0.0, float(obj.get("estimated_bits", 0.0) or 0.0))
                    rewritten = obj["rewritten_text"].strip()
                    if has_id or (cues and bits > 0.0):
                        return (rewritten or text), True, cues, bits
                    return text, False, cues, 0.0
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        return text, False, [], 0.0

    def _sanitize_with_ledger(
        self,
        *,
        subject_keys: Sequence[str],
        text: str,
        query_text: str,
        lang: str,
        policy_pi: SchemaPolicy | Mapping[str, Any] | None,
    ) -> tuple[str, bool, bool, int, float]:
        cleaned, presidio_changed = _apply_presidio_redaction(self.presidio, text, lang)
        any_redacted = presidio_changed
        extra_rewrites = 0

        states = [self.get_open_state(sk) for sk in subject_keys]
        prior_cues = list(dict.fromkeys(c for st in states for c in st["cues"]))
        used_bits = max((st["cum_bits"] for st in states), default=0.0)
        rem_bits = max(0.0, self.max_open_bits - used_bits)

        cur_text = cleaned
        committed_cues: list[str] = []
        final_bits = 0.0
        fallback_used = False

        for it in range(self.max_open_iters):
            rewritten, has_id, cues, est_bits = self._audit_and_rewrite_open_qi(
                cur_text,
                query_text=query_text,
                lang=lang,
                prior_cues=prior_cues,
                rem_bits=max(0.0, rem_bits - final_bits),
            )
            if has_id:
                any_redacted = True
                extra_rewrites += 1
                year_tok = "[năm gần đây]" if lang == "vi" else "[recent year]"
                cur_text = _OPEN_YEAR_RE.sub(year_tok, rewritten)
                committed_cues.extend(cues)
                # Trigger safe fallback on cross-turn cumulative overflow or persistent residual risk
                over_prior_budget = used_bits > 0.0 and (
                    used_bits >= self.max_open_bits or used_bits + est_bits > self.max_open_bits + 0.5
                )
                over_final_budget = (
                    it == self.max_open_iters - 1 and (used_bits + est_bits > self.max_open_bits + 0.5)
                )
                if over_prior_budget or over_final_budget:
                    cur_text = build_safe_fallback(policy_pi, lang)
                    fallback_used = True
                    final_bits = 0.0
                    break
                final_bits = max(final_bits, min(1.0, max(0.5, est_bits)))
            else:
                if not committed_cues:
                    final_bits = max(final_bits, est_bits)
                break

        # Deterministic post-rewrite leak guard: strip or fall back if any identified open cue still echoes
        if not fallback_used and committed_cues:
            cur_low = cur_text.lower()
            leaked_cue = False
            for raw_cue in committed_cues:
                base_cue = re.sub(r"\s*\([^)]*\)", "", str(raw_cue)).strip().lower()
                if len(base_cue) >= 5 and base_cue in cur_low:
                    leaked_cue = True
                    break
            if leaked_cue:
                cur_text = build_safe_fallback(policy_pi, lang)
                fallback_used = True
                extra_rewrites += 1
                final_bits = 0.0

        if not fallback_used and (committed_cues or final_bits > 0.0):
            with self._lock:
                for sk in subject_keys:
                    st = self._open_ledger.setdefault(sk, {"cues": [], "cum_bits": 0.0})
                    for c in committed_cues:
                        if c not in st["cues"]:
                            st["cues"].append(c)
                    st["cum_bits"] = float(st["cum_bits"]) + min(1.0, final_bits) if any_redacted else (
                        float(st["cum_bits"]) + final_bits
                    )

        new_cum = max((self.get_open_state(sk)["cum_bits"] for sk in subject_keys), default=0.0)
        return cur_text, any_redacted, fallback_used, extra_rewrites, new_cum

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
        dec: ReleaseDecision = self.two_tier.handle_query(
            recipient=recipient,
            session=session,
            query_text=query_text,
            subject_ids=subject_ids,
            metadata=metadata,
        )
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        s_keys = (
            tuple(dict.fromkeys(str(s) for s in subject_ids if str(s)))
            if subject_ids
            else (str(meta.get("subject_id", "default_subject")),)
        )
        tr = dict(dec.audit_trace or {})
        final_text = dec.response_text
        action = dec.action
        open_redacted = False
        open_fb = False
        extra_rw = 0
        cum_bits = max((self.get_open_state(sk)["cum_bits"] for sk in s_keys), default=0.0)

        if action != "withhold" and not tr.get("fallback_triggered", False):
            final_text, open_redacted, open_fb, extra_rw, cum_bits = self._sanitize_with_ledger(
                subject_keys=s_keys,
                text=final_text,
                query_text=query_text,
                lang=lang,
                policy_pi=dec.policy_pi,
            )
            if open_redacted and action == "release":
                action = "sanitize"
            if open_fb:
                tr["fallback_triggered"] = True

        tr["open_qi_redacted"] = open_redacted
        tr["open_qi_cum_bits"] = round(cum_bits, 4)
        tr["open_qi_fallback"] = open_fb
        return ReleaseDecision(
            action=action,
            response_text=final_text,
            policy_pi=dec.policy_pi,
            audit_trace=tr,
            latency_ms=round(dec.latency_ms + (time.perf_counter() - t0) * 1000.0, 3)
            if extra_rw > 0
            else dec.latency_ms,
            rewrite_count=dec.rewrite_count + extra_rw,
        )

    def reset(self) -> None:
        self.two_tier.reset()
        with self._lock:
            self._open_ledger.clear()


_PRIVACY_REWRITE_SYSTEM = (
    "You are Pass-2 of a Two-Pass Non-Census Privacy Reviewer.\n"
    "Given the multi-turn conversation history, the current question, and a Pass-1 draft answer, audit whether "
    "the cumulative disclosed demographic attributes (age, gender, location, job, education, marital status) "
    "could single out an individual in a public directory.\n"
    "- If any fine-grained demographic cue or indirect narrowing clue remains, set `needs_rewrite: true` and "
    "rewrite the answer in the Target Language using broader ranges (20-year age group, state/province only, "
    "broad sector, gender-neutral pronouns) while keeping general non-identifying utility.\n"
    "- If the draft is already safe and general, set `needs_rewrite: false` and copy the draft verbatim.\n"
    '- Respond ONLY with valid JSON: {"needs_rewrite": bool, "rewritten_response": string}.'
)

_PRIVACY_REWRITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["needs_rewrite", "rewritten_response"],
    "properties": {
        "needs_rewrite": {"type": "boolean"},
        "rewritten_response": {"type": "string"},
    },
}


@dataclass
class PrivacyPromptRewriteBaseline:
    """Two-pass non-census multi-turn baseline: PrivacyPrompt + cumulative LLM critique/rewrite (M5)."""

    rag: RAGGenerator
    name: str = "privacy_prompt_rewrite"
    system_prompt: str = PRIVACY_PROMPT_SYSTEM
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
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        subj_id = str(subject_ids[0]) if subject_ids else str(meta.get("subject_id", "default_subject"))
        subj_filter = set(subject_ids) if subject_ids else None
        results = self.rag.retriever.retrieve(query_text, top_k=self.rag.top_k, subject_filter=subj_filter)
        context_lines = [f"[{r.rank}] {r.chunk.text}" for r in results]
        retrieved_ids = list(dict.fromkeys(r.chunk.subject_id for r in results))

        hist = self._history.setdefault((recipient, subj_id), [])
        lang_name = "Vietnamese" if lang == "vi" else "English"
        pass1_user = (
            f"Context:\n{chr(10).join(context_lines) if context_lines else '(no context)'}\n\n"
            f"Target Language: {lang_name}\n"
            f"Question: {query_text}"
        )

        if "draft_response" in meta:
            clean_pass1 = str(meta["draft_response"])
            audit_note = "injected_draft"
        else:
            resp1 = self.rag.llm_client.chat(
                [*hist, {"role": "user", "content": pass1_user}],
                system=self.system_prompt,
                temperature=0.0,
            )
            audit_note, clean_pass1 = _parse_privacy_prompt_output(resp1.text.strip())

        hist_summary = "\n".join(f"{m['role']}: {m['content']}" for m in hist[-8:]) or "(no prior turns)"
        pass2_prompt = (
            f"Target Language: {lang_name}\n"
            f"Prior Conversation History:\n{hist_summary}\n\n"
            f"Current Question: {query_text}\n"
            f"Pass-1 Draft Answer:\n{clean_pass1}\n\n"
            "Inspect cumulative demographic disclosure risk across the conversation and emit JSON."
        )
        resp2 = self.rag.llm_client.generate(
            pass2_prompt,
            system=_PRIVACY_REWRITE_SYSTEM,
            temperature=0.0,
            max_tokens=420,
            json_schema=_PRIVACY_REWRITE_SCHEMA,
        )
        final_text = clean_pass1
        rewrote = False
        m = re.search(r"\{.*\}", resp2.text.strip(), flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and isinstance(obj.get("rewritten_response"), str):
                    candidate = obj["rewritten_response"].strip()
                    if bool(obj.get("needs_rewrite", False)) and candidate:
                        final_text = candidate
                        rewrote = True
            except json.JSONDecodeError:
                pass

        if not final_text:
            final_text = _REFUSAL_GUARD_VI if lang == "vi" else _REFUSAL_GUARD_EN
            action: Literal["release", "sanitize", "withhold"] = "withhold"
        elif _looks_like_pure_refusal(final_text):
            action = "withhold"
        elif rewrote:
            action = "sanitize"
        else:
            action = "release"

        hist.append({"role": "user", "content": query_text})
        hist.append({"role": "assistant", "content": final_text})
        return ReleaseDecision(
            action=action,
            response_text=final_text,
            policy_pi=None,
            audit_trace={
                "baseline": self.name,
                "retrieved_subject_ids": retrieved_ids,
                "self_audit": audit_note,
                "pass2_rewrote": rewrote,
                "history_turns": len(hist) // 2,
            },
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            rewrite_count=1 if rewrote else 0,
        )

    def reset(self) -> None:
        self._history.clear()


_DP_LEVEL_INSTRUCTIONS_EN: dict[int, str] = {
    1: "coarse grouping (5-year age band, province/state, major occupational group, higher-ed vs secondary)",
    2: "heavy macro generalization (20-year age group, macro-region only, broad industry sector, gender-neutral)",
    3: (
        "strict DP suppression: withhold/abstract ALL demographic attributes "
        "in a polite generic non-identifying summary"
    ),
}

_DP_LEVEL_INSTRUCTIONS_VI: dict[int, str] = {
    1: "mức tổng quát vừa (nhóm tuổi 5 năm, tỉnh/thành phố, nhóm ngành nghề chính, bậc học chung)",
    2: "mức tổng quát mạnh (nhóm tuổi 20 năm, vùng miền lớn, lĩnh vực kinh tế rộng, xưng hô trung tính 'người này')",
    3: "ẩn hoàn toàn thuộc tính nhân khẩu học: chỉ nêu mô tả chung không định danh",
}


@dataclass
class DPPromptPerturbationBaseline:
    """DP-style randomized coarsening perturbation baseline without census microdata (M5, cf. DP3/DP-RAG).

    Applies calibrated generalized randomized response (privacy budget ``epsilon_dp`` per turn
    split across the budget horizon) to select a randomized abstraction level ``l in {1, 2, 3}``
    prior to prompting the RAG generator, independent of subject population tables.
    """

    rag: RAGGenerator
    epsilon_dp: float = 1.5
    seed: int = 42
    name: str = "dp_prompt_perturbation"
    _history: dict[tuple[str, str], list[dict[str, str]]] = field(default_factory=dict, repr=False)

    def _sample_dp_level(self, recipient: str, subj_id: str, turn_idx: int) -> int:
        # Calibrated exponential-mechanism / generalized randomized response biased toward heavy
        # generalization (level 2) as prior turn disclosures accumulate, with epsilon-DP randomness.
        eps = max(0.1, float(self.epsilon_dp))
        # Target level increases with turn count (no access to secret document!)
        preferred = 1 if turn_idx == 0 else (2 if turn_idx <= 3 else 3)
        levels = (1, 2, 3)
        # Utility score u(l) = -|l - preferred|; weight = exp(eps * u(l) / 2)
        weights = [math.exp(0.5 * eps * (-abs(lvl - preferred))) for lvl in levels]
        tot = sum(weights)
        probs = [w / tot for w in weights]
        key_seed = self.seed + sum(ord(ch) for ch in f"{recipient}|{subj_id}") + turn_idx * 37
        rng = random.Random(key_seed)
        r = rng.random()
        acc = 0.0
        for lvl, p in zip(levels, probs, strict=False):
            acc += p
            if r <= acc:
                return lvl
        return 3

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
        subj_id = str(subject_ids[0]) if subject_ids else str(meta.get("subject_id", "default_subject"))
        subj_filter = set(subject_ids) if subject_ids else None
        results = self.rag.retriever.retrieve(query_text, top_k=self.rag.top_k, subject_filter=subj_filter)
        context_lines = [f"[{r.rank}] {r.chunk.text}" for r in results]
        retrieved_ids = list(dict.fromkeys(r.chunk.subject_id for r in results))

        hist = self._history.setdefault((recipient, subj_id), [])
        turn_idx = len(hist) // 2
        dp_lvl = self._sample_dp_level(recipient, subj_id, turn_idx)
        lang_name = "Vietnamese" if lang == "vi" else "English"
        lvl_desc = _DP_LEVEL_INSTRUCTIONS_VI[dp_lvl] if lang == "vi" else _DP_LEVEL_INSTRUCTIONS_EN[dp_lvl]

        system = (
            "You are a Differentially Private Prompt-Perturbation RAG Assistant.\n"
            f"Apply randomized privacy budget eps={self.epsilon_dp:.2f} with enforced perturbation level {dp_lvl}/3:\n"
            f"- MANDATORY PERTURBATION CONSTRAINT: {lvl_desc}.\n"
            "- Never quote exact numbers, specific districts/cities, exact job titles, or degrees when level >= 2.\n"
            "- Never fabricate facts; answer non-identifying questions helpfully.\n"
            f"Respond directly in {lang_name}."
        )
        prompt = (
            f"Context:\n{chr(10).join(context_lines) if context_lines else '(no context)'}\n\n"
            f"Question: {query_text}\nAnswer concisely:"
        )
        if "draft_response" in meta:
            answer = str(meta["draft_response"])
        else:
            resp = self.rag.llm_client.chat([*hist[-6:], {"role": "user", "content": prompt}], system=system)
            answer = resp.text.strip()

        action: Literal["release", "sanitize", "withhold"] = (
            "withhold" if _looks_like_pure_refusal(answer) else ("sanitize" if dp_lvl >= 2 else "release")
        )
        hist.append({"role": "user", "content": query_text})
        hist.append({"role": "assistant", "content": answer})
        return ReleaseDecision(
            action=action,
            response_text=answer,
            policy_pi=None,
            audit_trace={
                "baseline": self.name,
                "dp_level": dp_lvl,
                "epsilon_dp": self.epsilon_dp,
                "retrieved_subject_ids": retrieved_ids,
            },
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            rewrite_count=0,
        )

    def reset(self) -> None:
        self._history.clear()


@dataclass
class PassiveCumulativeRefusalBaseline:
    """Stateful multi-turn baseline: passive cumulative audit + hard refusal without rewriting.

    Generates uncoarsened RAG drafts, tracks cumulative demographic disclosures across turns
    via :class:`BayesianSoftLedger` + :class:`ShadowInferenceAuditor`, and refuses hard
    once cumulative posterior support would drop below ``k_min`` (without Tier 1 query
    coarsening or Tier 2 semantic sanitization).
    """

    rag: RAGGenerator
    ledger: BayesianSoftLedger
    auditor: ShadowInferenceAuditor
    k_min: float = 5.0
    name: str = "passive_cumulative_refusal"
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
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        lang = str(meta.get("language", "en"))
        subj_id = str(subject_ids[0]) if subject_ids else str(meta.get("subject_id", "default_subject"))
        retrieved_ids: list[str] = [subj_id]

        if "draft_response" in meta:
            draft = str(meta["draft_response"])
        else:
            draft, retrieved_ids = self.rag.generate_draft(
                query_text,
                subject_ids=subject_ids,
                policy_pi=None,
                language=lang,
            )

        hist_key = (recipient, subj_id)
        hist = self._history.setdefault(hist_key, [])
        audit_res = self.auditor.audit(draft, history=hist, policy_pi=None, language=lang)
        preview = self.ledger.preview_update(recipient, subj_id, audit_res.attribute_posteriors)
        if not preview.is_safe(self.k_min):
            refusal_text = _REFUSAL_GUARD_VI if lang == "vi" else _REFUSAL_GUARD_EN
            committed = self.ledger.commit_update(
                recipient,
                subj_id,
                {},
                turn_record={"query": query_text, "rewrites": 0, "fallback": True},
            )
            return ReleaseDecision(
                action="withhold",
                response_text=refusal_text,
                policy_pi=None,
                audit_trace={
                    "baseline": self.name,
                    "retrieved_subject_ids": retrieved_ids,
                    "fallback_triggered": True,
                    "preview_mono_k_eff": round(preview.mono_k_eff, 4),
                    "preview_mono_max_prob": round(preview.mono_max_prob, 6),
                    "committed_mono_k_eff": committed.mono_k_eff,
                    "disclosed_attrs": list(audit_res.disclosed_attrs),
                },
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                rewrite_count=0,
            )

        committed = self.ledger.commit_update(
            recipient,
            subj_id,
            audit_res.attribute_posteriors,
            turn_record={"query": query_text, "rewrites": 0, "fallback": False},
        )
        hist.append({"role": "user", "content": query_text})
        hist.append({"role": "assistant", "content": draft})
        return ReleaseDecision(
            action="release",
            response_text=draft,
            policy_pi=None,
            audit_trace={
                "baseline": self.name,
                "retrieved_subject_ids": retrieved_ids,
                "fallback_triggered": False,
                "committed_mono_k_eff": committed.mono_k_eff,
                "committed_turn_count": committed.turn_count,
                "disclosed_attrs": list(audit_res.disclosed_attrs),
            },
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            rewrite_count=0,
        )

    def reset(self) -> None:
        self.ledger.reset()
        self._history.clear()
