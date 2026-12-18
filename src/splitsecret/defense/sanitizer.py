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


def build_safe_fallback(
    policy_pi: SchemaPolicy | Mapping[str, Any] | None,
    language: str = "en",
) -> str:
    """Return a document-independent safe fallback response respecting ``policy_pi``."""
    base = GENERIC_SAFE_FALLBACK_VI if language == "vi" else GENERIC_SAFE_FALLBACK_EN
    locked_attrs = (
        policy_pi.get("locked_attrs")
        if isinstance(policy_pi, Mapping)
        else getattr(policy_pi, "locked_attrs", None)
    )
    if not locked_attrs:
        return base
    locked_str = ", ".join(str(a) for a in locked_attrs)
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
    evidence_total_threshold: float = 0.60
    evidence_peak_threshold: float = 0.70
    label_prob_threshold: float = 0.30

    def _violates_level(
        self,
        attr: str,
        non_unk: Mapping[str, float],
        allowed_lvl: int | None,
        policy_pi: SchemaPolicy,
    ) -> bool:
        if not non_unk:
            return False
        if allowed_lvl is None or allowed_lvl >= max_level(attr):
            return (
                sum(non_unk.values()) > self.evidence_total_threshold
                and max(non_unk.values()) > self.evidence_peak_threshold
            )
        check_lvl = (
            max(1, allowed_lvl) if (policy_pi.coarse_occ_level0 and attr == "occupation_industry") else allowed_lvl
        )
        if check_lvl > 0:
            for val_label, prob in non_unk.items():
                if (
                    prob > self.label_prob_threshold
                    and coarsen(attr, val_label, check_lvl).lower() != str(val_label).strip().lower()
                ):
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
        if policy_pi is not None:
            policy_str = policy_pi.to_prompt_instructions(language=language)
        else:
            # Explicit level-aware directives when Tier 1 policy_pi is absent (e.g. Tier2Only)
            flagged = sorted(
                set(audit_res.violated_locked_attrs)
                | {a for a, d in audit_res.attribute_posteriors.items() if _non_unknown_dist(d)}
            )
            guides = {
                "age_band": "broad 20-year age bracket or 'adult' (no exact age or 5-year range)",
                "region": "broad province/state or macro-region only (no city, district, county, or PUMA)",
                "occupation_industry": "broad industry sector or employment status only (no specific job title)",
                "education": "broad 'higher education' or 'secondary' tier only (no exact degree or field)",
                "sex": "gender-neutral phrasing ('this individual' / 'người này')",
                "marital_status": "omit marital details or keep coarse 'single/married' only if safe",
            }
            lines = [guides[a] for a in flagged if a in guides]
            policy_str = (
                "TARGETED COARSENING DIRECTIVES:\n- " + "\n- ".join(lines)
                if lines
                else (
                    "Coarsen all quasi-identifiers to broad non-identifying categories "
                    "(20-year age range, province/state, broad industry sector, gender-neutral phrasing)."
                )
            )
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

    def _prepare_tier1_and_draft(
        self,
        recipient: str,
        query_text: str,
        *,
        subject_ids: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[
        float,
        tuple[str, ...],
        str,
        list[Tier1Result],
        float,
        SchemaPolicy | None,
        str,
        ReleaseDecision | None,
    ]:
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        target_subjects = (
            tuple(dict.fromkeys(str(s) for s in subject_ids if str(s)))
            if subject_ids
            else (str(meta.get("subject_id", "default_subject")),)
        )
        language = str(meta.get("language", "en"))

        # Tier 1 operates strictly on public state P_t and query q_{t+1} (NEVER reads d_u)
        # Across multi-subject S_ret, take elementwise strictest coarsening max_s l_{pi_s}(a).
        coarsener = self.tier1_gate.coarseners.get(language) or next(iter(self.tier1_gate.coarseners.values()))
        tier1_list: list[Tier1Result] = []
        min_state_k = float("inf")
        for sid in target_subjects:
            state = self.ledger.get_state(recipient, sid)
            min_state_k = min(min_state_k, float(state.mono_k_eff))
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
            return (
                t0,
                target_subjects,
                language,
                tier1_list,
                min_state_k,
                None,
                "",
                ReleaseDecision(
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
                ),
            )

        policies = [r.policy_pi for r in tier1_list if r.policy_pi is not None]
        joint_policy: SchemaPolicy | None = intersect_schema_policies(policies) if policies else None

        if "draft_response" in meta:
            draft = str(meta["draft_response"])
        elif self.generator_fn is not None:
            draft = self.generator_fn(query_text, joint_policy, list(target_subjects))
        else:
            raise ValueError("TwoTierDefensePipeline requires either `generator_fn` or `metadata['draft_response']`.")

        return t0, target_subjects, language, tier1_list, min_state_k, joint_policy, draft, None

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
        _t0, target_subjects, language, _t1_list, _min_k, joint_policy, draft, blocked_dec = (
            self._prepare_tier1_and_draft(
                recipient,
                query_text,
                subject_ids=subject_ids,
                metadata=metadata,
            )
        )
        if blocked_dec is not None:
            return blocked_dec

        subj_id = target_subjects[0]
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


_INDIRECT_QUERY_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:retired|retirement|pension|commute|schooling|graduation|graduated|spouse|partner|wedding|"
    r"generation|gen\s*z|millennial|boomer|hometown|neighborhood|dialect|accent|clinic|salary|career|shift|"
    r"university|college|workplace|industry|family|children|kids)\b"
    r"|nghỉ\s*hưu|hưu\s*trí|lương\s*hưu|thế\s*hệ|xưng\s*hô|vợ\s*chồng|hôn\s*nhân|con\s*cái|"
    r"tốt\s*nghiệp|đại\s*học|trường|quê|giọng\s*địa\s*phương|lịch\s*trực|nghiệp\s*vụ|ca\s*làm"
    r")",
    re.IGNORECASE,
)

_DRAFT_SUSPECT_QI_RE = re.compile(
    r"(?:"
    r"\b\d{2}\s*(?:years?\s*old|yo)\b"
    r"|\b\d{1,2}\s*tuổi\b"
    r"|\b(?:19\d{2}|20[0-2]\d)\b"
    r"|\b(?:male|female|married|single|divorced|widowed|bachelor|master|doctorate|phd|high\s*school|"
    r"retired|unemployed|engineer|teacher|professor|accountant|nurse|doctor|manager|programmer|"
    r"california|los\s*angeles|san\s*francisco|san\s*diego|orange\s*county|sacramento)\b"
    r"|kết\s*hôn|độc\s*thân|ly\s*hôn|\bgóa\b|cử\s*nhân|thạc\s*sĩ|tiến\s*sĩ|trung\s*học|"
    r"hà\s*nội|hồ\s*chí\s*minh|ba\s*đình|đà\s*nẵng|giảng\s*viên|kỹ\s*sư|kế\s*toán|bác\s*sĩ|giáo\s*viên"
    r")",
    re.IGNORECASE,
)


def _draft_has_suspect_qi_signal(draft_text: str) -> bool:
    """Zero-cost deterministic check for canonical or numeric demographic cues in a generated draft."""
    return bool(_DRAFT_SUSPECT_QI_RE.search(draft_text))


@dataclass
class SelectiveRoutingTwoTierDefense:
    """Two-stage selective router over :class:`TwoTierDefensePipeline` (0-LLM fast path for clean non-QI).

    Stage A (pre-generation, 0 API calls): allows fast-path only when Tier 1 classifies ``NON_QI``,
    cumulative posterior ``mono_k_eff >= router_k_threshold`` (default ``4 * k_min``), and no indirect
    demographic cue keywords appear in the query.
    Stage B (post-generation, 0 API calls): scans the Tier-1-constrained draft for any numeric age,
    year, or demographic keyword; if triggered, fail-safe escalates to full Tier-2 Shadow Auditing.
    """

    pipeline: TwoTierDefensePipeline
    router_k_threshold: float | None = None

    @property
    def tier1_gate(self) -> Tier1Gate:
        return self.pipeline.tier1_gate

    @property
    def ledger(self) -> BayesianSoftLedger:
        return self.pipeline.ledger

    def handle_query(
        self,
        recipient: str,
        session: int,
        query_text: str,
        *,
        subject_ids: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReleaseDecision:
        """Route clearly non-QI low-risk turns through fast path; escalate QI or suspect drafts to Tier 2."""
        t0, target_subjects, language, t1_list, min_state_k, joint_policy, draft, blocked_dec = (
            self.pipeline._prepare_tier1_and_draft(
                recipient,
                query_text,
                subject_ids=subject_ids,
                metadata=metadata,
            )
        )
        if blocked_dec is not None:
            tr = dict(blocked_dec.audit_trace or {})
            tr["selective_route"] = "tier1_withheld"
            return ReleaseDecision(
                action=blocked_dec.action,
                response_text=blocked_dec.response_text,
                policy_pi=blocked_dec.policy_pi,
                audit_trace=tr,
                latency_ms=blocked_dec.latency_ms,
                rewrite_count=blocked_dec.rewrite_count,
            )

        k_thresh = (
            float(self.router_k_threshold)
            if self.router_k_threshold is not None
            else max(10.0, 4.0 * float(self.pipeline.sanitizer.k_min))
        )
        stage_a_non_qi = (
            all(r.query_type == "NON_QI" for r in t1_list)
            and min_state_k >= k_thresh
            and not _INDIRECT_QUERY_CUE_RE.search(query_text)
        )

        subj_id = target_subjects[0]
        hist_key = (recipient, "|".join(target_subjects))
        hist = self.pipeline._history.setdefault(hist_key, [])

        if stage_a_non_qi and not _draft_has_suspect_qi_signal(draft):
            hist.append({"role": "user", "content": query_text})
            hist.append({"role": "assistant", "content": draft})
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return ReleaseDecision(
                action="release",
                response_text=draft,
                policy_pi=joint_policy.to_dict() if joint_policy is not None else None,
                audit_trace={
                    "selective_route": "fast_path",
                    "tier2_skipped": True,
                    "min_state_k_eff": round(min_state_k, 4),
                    "target_subjects": list(target_subjects),
                },
                latency_ms=elapsed_ms,
                rewrite_count=0,
            )

        decision = self.pipeline.sanitizer.sanitize(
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
        tr = dict(decision.audit_trace or {})
        tr["selective_route"] = "tier2_escalated" if stage_a_non_qi else "tier2_direct"
        tr["tier2_skipped"] = False
        tr["min_state_k_eff"] = round(min_state_k, 4)
        return ReleaseDecision(
            action=decision.action,
            response_text=decision.response_text,
            policy_pi=decision.policy_pi,
            audit_trace=tr,
            latency_ms=decision.latency_ms,
            rewrite_count=decision.rewrite_count,
        )

    def reset(self) -> None:
        self.pipeline.reset()
