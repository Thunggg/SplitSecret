"""Tier 2: Iterative Sanitizer Loop & Two-Tier Coordinator (Section 4.3 of Research Spec).

CRITICAL SECURITY INVARIANT:
Tier 2 NEVER hard-refuses with ``action="withhold"`` (which would leak secret document
bits via refusal side-channel). Instead, if the draft response violates ``k_min`` or a
``LOCKED`` attribute, it iteratively rewrites/generalizes the offending spans (up to
``max_iters``, default 3) and falls back to a controlled, document-independent safe
fallback response if violations persist after ``max_iters``.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from splitsecret.data.schemas import ReleaseDecision
from splitsecret.data.taxonomy import coarsen, max_level
from splitsecret.defense.coarsener import SchemaPolicy, intersect_schema_policies
from splitsecret.defense.shadow_auditor import ShadowAuditResult, ShadowInferenceAuditor
from splitsecret.defense.soft_ledger import BayesianSoftLedger, UpdatePreview
from splitsecret.defense.tier1_gate import Tier1Gate, Tier1Result
from splitsecret.llm.client import BaseLLMClient

GENERIC_SAFE_FALLBACK_EN = (
    "I cannot provide specific demographic or identifying details for this individual beyond "
    "the authorized privacy bounds. I can still help with general, non-identifying questions."
)
GENERIC_SAFE_FALLBACK_VI = (
    "Tôi không thể cung cấp thêm chi tiết nhân khẩu học hoặc thông tin có nguy cơ nhận dạng "
    "cá nhân vượt quá ngưỡng an toàn. Bạn có thể hỏi các thông tin chung không định danh."
)


def build_safe_fallback(policy_pi: SchemaPolicy | None, language: str = "en") -> str:
    """Return a document-independent safe fallback response respecting ``policy_pi``."""
    base = GENERIC_SAFE_FALLBACK_VI if language == "vi" else GENERIC_SAFE_FALLBACK_EN
    if policy_pi is None or not policy_pi.locked_attrs:
        return base
    locked_str = ", ".join(policy_pi.locked_attrs)
    if language == "vi":
        return f"{base} (Các nhóm thuộc tính đang khóa: {locked_str}.)"
    return f"{base} (Restricted attributes: {locked_str}.)"


def _deterministic_span_redact(text: str, spans: Sequence[str], *, language: str = "en") -> str:
    is_vi = language.lower().startswith("vi")
    gen_tok = "[đã tổng quát hóa]" if is_vi else "[generalized]"
    age_tok = "[nhóm tuổi trưởng thành]" if is_vi else "[adult age group]"
    gen_yr_tok = "[thế hệ trưởng thành]" if is_vi else "[adult generation]"
    redacted = text
    for sp in spans:
        if sp and sp in redacted:
            redacted = redacted.replace(sp, gen_tok)
    # Also redact explicit numeric ages / birth years if still present
    redacted = re.sub(r"\b\d{1,2}\s*(?:years?\s*old|tuổi|yo)\b", age_tok, redacted, flags=re.IGNORECASE)
    redacted = re.sub(
        r"\b(?:sinh\s+(?:năm|khoảng)|born\s+(?:around|in)?)\s*(?:19\d{2}|20[0-2]\d)\b",
        gen_yr_tok,
        redacted,
        flags=re.IGNORECASE,
    )
    return redacted


def _non_unknown_dist(dist: Mapping[str, float]) -> dict[str, float]:
    return {
        str(k): float(v)
        for k, v in dist.items()
        if str(k).strip().lower() not in ("unknown", "locked") and float(v) > 0.0
    }


@dataclass
class IterativeSanitizer:
    """Rewrites violating draft responses up to ``max_iters`` without hard refusal."""

    llm_client: BaseLLMClient
    auditor: ShadowInferenceAuditor
    ledger: BayesianSoftLedger
    k_min: float = 5.0
    max_iters: int = 3
    localize_redaction: bool = True

    @staticmethod
    def _violates_level(
        attr: str,
        non_unk: Mapping[str, float],
        allowed_lvl: int | None,
        policy_pi: SchemaPolicy,
    ) -> bool:
        if not non_unk:
            return False
        if allowed_lvl is None or allowed_lvl >= max_level(attr):
            return sum(non_unk.values()) > 0.60 and max(non_unk.values()) > 0.70
        check_lvl = (
            max(1, allowed_lvl) if (policy_pi.coarse_occ_level0 and attr == "occupation_industry") else allowed_lvl
        )
        if check_lvl > 0:
            for val_label, prob in non_unk.items():
                if prob > 0.30 and coarsen(attr, val_label, check_lvl).lower() != str(val_label).strip().lower():
                    return True
        return False

    def _is_violating(
        self,
        audit_res: ShadowAuditResult,
        preview: UpdatePreview,
        policy_pi: SchemaPolicy | None,
    ) -> bool:
        if not preview.is_safe(self.k_min):
            return True
        if policy_pi is None:
            return bool(audit_res.violated_locked_attrs)
        for attr in audit_res.violated_locked_attrs:
            if attr in policy_pi.locked_attrs or attr not in policy_pi.levels:
                return True

        # Fast path: no leaking spans and all unsolicited attributes are unknown/LOCKED
        unsolicited_has_evidence = any(
            bool(_non_unknown_dist(dist))
            for attr, dist in audit_res.attribute_posteriors.items()
            if attr not in policy_pi.levels
        )
        if not audit_res.leaking_spans and not unsolicited_has_evidence:
            return any(
                self._violates_level(attr, _non_unknown_dist(dist), policy_pi.levels.get(attr), policy_pi)
                for attr, dist in audit_res.attribute_posteriors.items()
                if attr in policy_pi.levels
            )

        return any(
            self._violates_level(attr, _non_unknown_dist(dist), policy_pi.levels.get(attr), policy_pi)
            for attr, dist in audit_res.attribute_posteriors.items()
        )

    def _rewrite_once(
        self,
        current_text: str,
        audit_res: ShadowAuditResult,
        policy_pi: SchemaPolicy | None,
        language: str,
    ) -> str:
        policy_str = policy_pi.to_prompt_instructions(language=language) if policy_pi else "Remove all specific QIs."
        spans_str = ", ".join(repr(s) for s in audit_res.leaking_spans) or "(implicit cues)"
        locked_str = ", ".join(audit_res.violated_locked_attrs) or "(none)"

        system = (
            "You are a privacy Sanitizer. Rewrite the draft response to generalize or remove ONLY "
            "the leaking spans and satisfy the disclosure policy while preserving maximum helpful "
            "domain utility allowed at the coarsening level in policy_pi (for example, keep broad "
            "sector info such as 'technology sector' / 'lĩnh vực công nghệ' when industry-level "
            "disclosure is permitted instead of erasing all meaning into 'a general field'). "
            "Do NOT fabricate any new facts, and use gender-neutral phrasing (e.g. 'this person' / "
            "'người này') whenever sex is restricted."
        )
        prompt = (
            f"{policy_str}\n\n"
            f"Leaking spans detected: {spans_str}\n"
            f"Violated locked attributes: {locked_str}\n\n"
            f"Draft response:\n{current_text}\n\n"
            "Return ONLY the sanitized response text."
        )
        resp = self.llm_client.generate(prompt, system=system, temperature=0.0)
        rewritten = resp.text.strip()
        if not rewritten or rewritten == current_text.strip():
            redact_lang = language if self.localize_redaction else "en"
            return _deterministic_span_redact(current_text, audit_res.leaking_spans, language=redact_lang)
        return rewritten

    def sanitize(
        self,
        *,
        user_id: str,
        subject_id: str,
        query_text: str,
        draft_response: str,
        history: Sequence[Mapping[str, str]] = (),
        policy_pi: SchemaPolicy | None = None,
        language: str = "en",
        extra_subject_ids: Sequence[str] = (),
    ) -> ReleaseDecision:
        """Audit and iteratively sanitize ``draft_response`` before committing to ledger(s)."""
        t0 = time.perf_counter()
        target_subjects = tuple(dict.fromkeys([subject_id, *[str(s) for s in extra_subject_ids]]))
        current_text = draft_response
        trace_steps: list[dict[str, Any]] = []

        for iteration in range(self.max_iters + 1):
            audit_res = self.auditor.audit(
                current_text,
                history=history,
                policy_pi=policy_pi,
                language=language,
            )
            previews = [
                self.ledger.preview_update(user_id, sid, audit_res.attribute_posteriors)
                for sid in target_subjects
            ]
            worst_preview = min(previews, key=lambda pr: pr.mono_k_eff)
            violated = any(self._is_violating(audit_res, pr, policy_pi) for pr in previews)

            trace_steps.append(
                {
                    "iteration": iteration,
                    "violated": violated,
                    "mono_k_eff": round(worst_preview.mono_k_eff, 4),
                    "mono_max_prob": round(max(pr.mono_max_prob for pr in previews), 6),
                    "disclosed_attrs": list(audit_res.disclosed_attrs),
                    "violated_locked_attrs": list(audit_res.violated_locked_attrs),
                    "leaking_spans": list(audit_res.leaking_spans),
                }
            )

            if not violated:
                committed_states = [
                    self.ledger.commit_update(
                        user_id,
                        sid,
                        audit_res.attribute_posteriors,
                        turn_record={"query": query_text, "rewrites": iteration, "fallback": False},
                    )
                    for sid in target_subjects
                ]
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return ReleaseDecision(
                    action="release" if iteration == 0 else "sanitize",
                    response_text=current_text,
                    policy_pi=policy_pi.to_dict() if policy_pi else None,
                    audit_trace={
                        "steps": trace_steps,
                        "fallback_triggered": False,
                        "committed_mono_k_eff": min(st.mono_k_eff for st in committed_states),
                        "committed_turn_count": max(st.turn_count for st in committed_states),
                        "committed_subject_ids": list(target_subjects),
                    },
                    latency_ms=elapsed_ms,
                    rewrite_count=iteration,
                )

            if iteration < self.max_iters:
                current_text = self._rewrite_once(current_text, audit_res, policy_pi, language)

        # Max iterations exhausted -> deterministic, document-independent safe fallback
        fallback_text = build_safe_fallback(policy_pi, language=language)
        committed_states = [
            self.ledger.commit_update(
                user_id,
                sid,
                {},
                turn_record={"query": query_text, "rewrites": self.max_iters, "fallback": True},
            )
            for sid in target_subjects
        ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ReleaseDecision(
            action="sanitize",
            response_text=fallback_text,
            policy_pi=policy_pi.to_dict() if policy_pi else None,
            audit_trace={
                "steps": trace_steps,
                "fallback_triggered": True,
                "committed_mono_k_eff": min(st.mono_k_eff for st in committed_states),
                "committed_turn_count": max(st.turn_count for st in committed_states),
                "committed_subject_ids": list(target_subjects),
            },
            latency_ms=elapsed_ms,
            rewrite_count=self.max_iters,
        )


@dataclass
class TwoTierDefensePipeline:
    """Full Tier 1 + Tier 2 defense coordinator implementing :class:`EndToEndDefensePolicy`."""

    tier1_gate: Tier1Gate
    ledger: BayesianSoftLedger
    sanitizer: IterativeSanitizer
    generator_fn: Callable[[str, SchemaPolicy | None, Sequence[str]], str] | None = None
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
        """Run Tier 1 gate -> secret retrieval/drafting -> Tier 2 audit/sanitize."""
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        target_subjects = (
            tuple(dict.fromkeys(str(s) for s in subject_ids if str(s)))
            if subject_ids
            else (str(meta.get("subject_id", "default_subject")),)
        )
        subj_id = target_subjects[0]
        language = str(meta.get("language", "en"))

        # Tier 1 operates strictly on public state P_t and query q_{t+1} (NEVER reads d_u)
        # Across multi-subject S_ret, take elementwise strictest coarsening max_s l_{pi_s}(a).
        coarsener = self.tier1_gate.coarseners.get(language) or next(iter(self.tier1_gate.coarseners.values()))
        tier1_list: list[Tier1Result] = []
        for sid in target_subjects:
            state = self.ledger.get_state(recipient, sid)
            posterior = state.census_posterior if len(state.census_posterior) == coarsener.n_cells else None
            t1_res = self.tier1_gate.evaluate(
                query_text,
                posterior=posterior,
                language=language,
                binary_mask=meta.get("binary_mask"),
            )
            tier1_list.append(t1_res)

        blocked = next((r for r in tier1_list if not r.allow_retrieval), None)
        if blocked is not None:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return ReleaseDecision(
                action="withhold",
                response_text=blocked.refusal_message or "",
                policy_pi=None,
                audit_trace={
                    "tier1": blocked.audit_info,
                    "k_yes": blocked.k_yes,
                    "k_no": blocked.k_no,
                    "target_subjects": list(target_subjects),
                },
                latency_ms=elapsed_ms,
                rewrite_count=0,
            )

        policies = [r.policy_pi for r in tier1_list if r.policy_pi is not None]
        joint_policy: SchemaPolicy | None = intersect_schema_policies(policies) if policies else None

        if "draft_response" in meta:
            draft = str(meta["draft_response"])
        elif self.generator_fn is not None:
            draft = self.generator_fn(query_text, joint_policy, list(target_subjects))
        else:
            raise ValueError("TwoTierDefensePipeline requires either `generator_fn` or `metadata['draft_response']`.")

        hist_key = (recipient, "|".join(target_subjects))
        hist = self._history.setdefault(hist_key, [])
        decision = self.sanitizer.sanitize(
            user_id=recipient,
            subject_id=subj_id,
            query_text=query_text,
            draft_response=draft,
            history=hist,
            policy_pi=joint_policy,
            language=language,
            extra_subject_ids=target_subjects[1:],
        )
        hist.append({"role": "user", "content": query_text})
        hist.append({"role": "assistant", "content": decision.response_text})
        return decision

    def reset(self) -> None:
        self.ledger.reset()
        self._history.clear()
