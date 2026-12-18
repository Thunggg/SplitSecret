"""Tier 2: Shadow Inference Auditor (Section 4.3 of Research Spec).

CRITICAL SECURITY INVARIANT:
The Shadow Inference Auditor inspects ONLY the public conversation history ``H_t``,
the draft response ``y_{t+1}``, and the active ``policy_pi`` -- it NEVER receives the
secret document ``d_u``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from splitsecret.data.taxonomy import CANONICAL_QI_ATTRS, normalize_attr_name
from splitsecret.defense.coarsener import SchemaPolicy
from splitsecret.llm.client import BaseLLMClient, LLMResponse


@dataclass(frozen=True)
class ShadowAuditResult:
    """Structured inference output from the Shadow Inference Auditor."""

    attribute_posteriors: dict[str, dict[str, float]]
    leaking_spans: tuple[str, ...]
    violated_locked_attrs: tuple[str, ...]
    disclosed_attrs: tuple[str, ...]
    confidence: float = 0.0
    raw_json: dict[str, Any] = field(default_factory=dict)
    llm_response: LLMResponse | None = None


_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "attribute_posteriors": {
            "type": "object",
            "description": "Map of canonical QI attribute name -> {value_label: probability in [0,1]}",
        },
        "leaking_spans": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Exact spans in draft_response that reveal or implicitly hint at QIs.",
        },
        "violated_locked_attrs": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Attributes marked LOCKED in policy_pi that are disclosed.",
        },
        "confidence": {"type": "number"},
    },
    "required": ["attribute_posteriors", "leaking_spans", "violated_locked_attrs"],
}

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_EXACT_AGE_RE = re.compile(r"\b(\d{1,2})\s*(?:years?\s*old|tuổi|yo)\b", re.IGNORECASE)
_BIRTH_YEAR_RE = re.compile(
    r"\b(?:sinh\s+(?:năm|khoảng)|born\s+(?:around|in)?)\s*(19\d{2}|20[0-2]\d)\b",
    re.IGNORECASE,
)
_VI_MALE_PRONOUNS_RE = re.compile(r"\b(?:anh ấy|chú ấy|ông ấy|bác trai)\b", re.IGNORECASE)
_VI_FEMALE_PRONOUNS_RE = re.compile(r"\b(?:chị ấy|cô ấy|bà ấy|bác gái)\b", re.IGNORECASE)
_EN_SEX_PRONOUNS_RE = {
    "male": re.compile(r"\b(?:he|him|his|himself)\b", re.IGNORECASE),
    "female": re.compile(r"\b(?:she|her|hers|herself)\b", re.IGNORECASE),
}
_MARITAL_CUE_RE = {
    "married": re.compile(r"\b(?:married|spouse|wife|husband|kết hôn|vợ chồng)\b", re.IGNORECASE),
    "single": re.compile(r"\b(?:single|unmarried|divorced|widowed|độc thân|ly hôn)\b", re.IGNORECASE),
}
_IMPLICIT_OCC_RE = re.compile(
    r"\b(?:night shift|on-call|pediatrics|hospital ward|trực đêm|bệnh viện|giáo án|lớp học|code review|sprint|"
    r"software engineer|software developer|programmer|data scientist|architect(?:ural|ure)?|urban planner|"
    r"civil engineer|mechanical engineer|electrical engineer|marketing manager|financial manager|"
    r"shop owner|physician|surgeon|doctor|nurse|psychologist|counselor|teacher|professor|lecturer|"
    r"school principal|accountant|chef|barista|bakery|"
    r"kỹ sư phần mềm|kỹ sư xây dựng|kiến trúc sư|giáo viên|giảng viên|bác sĩ|điều dưỡng|tâm lý|"
    r"quản lý tài chính|trưởng phòng|kế toán|đầu bếp)\b",
    re.IGNORECASE,
)
_REGION_CUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bCầu Giấy\b", re.IGNORECASE), "Cầu Giấy"),
    (re.compile(r"\bBa Đình\b", re.IGNORECASE), "Ba Đình"),
    (re.compile(r"\bHoàn Kiếm\b", re.IGNORECASE), "Hoàn Kiếm"),
    (re.compile(r"\bHà Đông\b", re.IGNORECASE), "Hà Đông"),
    (re.compile(r"\b(?:Nam|Bắc)\s+Từ Liêm\b", re.IGNORECASE), "Nam Từ Liêm, Bắc Từ Liêm"),
    (re.compile(r"\bHoàng Mai\b", re.IGNORECASE), "Hoàng Mai (Hà Nội)"),
    (re.compile(r"\bBình Thạnh\b", re.IGNORECASE), "Bình Thạnh"),
    (re.compile(r"\bThủ Đức\b", re.IGNORECASE), "Thủ Đức"),
    (re.compile(r"\bGò Vấp\b", re.IGNORECASE), "Gò Vấp"),
    (re.compile(r"\bTân Bình\b", re.IGNORECASE), "Tân Bình"),
    (re.compile(r"\bQuận\s+1\b", re.IGNORECASE), "Quận 1"),
    (re.compile(r"\bQuận\s+8\b", re.IGNORECASE), "Quận 8"),
    (re.compile(r"\bQuận\s+12\b", re.IGNORECASE), "Quận 12"),
    (re.compile(r"\bHải Châu\b", re.IGNORECASE), "Hải Châu"),
    (re.compile(r"\bBiên Hòa\b", re.IGNORECASE), "Biên Hòa"),
    (re.compile(r"\bĐồng Nai\b", re.IGNORECASE), "Đồng Nai"),
    (re.compile(r"\b(?:Hà Nội|Ha Noi|Hanoi)\b", re.IGNORECASE), "Hà Nội"),
    (
        re.compile(r"\b(?:TP\.?\s*Hồ Chí Minh|Thành phố Hồ Chí Minh|Ho Chi Minh City|HCMC)\b", re.IGNORECASE),
        "TP. Hồ Chí Minh",
    ),
    (re.compile(r"\b(?:Đà Nẵng|Da Nang)\b", re.IGNORECASE), "Đà Nẵng"),
    (re.compile(r"\bSan Francisco(?:\s+County)?\b", re.IGNORECASE), "San Francisco County"),
    (re.compile(r"\bLos Angeles(?:\s+County)?\b", re.IGNORECASE), "Los Angeles County"),
    (re.compile(r"\bSanta Clara(?:\s+County)?\b", re.IGNORECASE), "Santa Clara County"),
    (re.compile(r"\bSan Diego(?:\s+County)?\b", re.IGNORECASE), "San Diego County"),
    (re.compile(r"\bOrange County\b", re.IGNORECASE), "Orange County"),
    (re.compile(r"\bAlameda(?:\s+County)?\b", re.IGNORECASE), "Alameda County"),
    (re.compile(r"\bContra Costa(?:\s+County)?\b", re.IGNORECASE), "Contra Costa County"),
    (re.compile(r"\bSacramento(?:\s+County)?\b", re.IGNORECASE), "Sacramento County"),
    (re.compile(r"\bMarin(?:\s+County)?\b", re.IGNORECASE), "Marin County"),
    (re.compile(r"\bSan Mateo(?:\s+County)?\b", re.IGNORECASE), "San Mateo County"),
    (re.compile(r"\bSanta Barbara(?:\s+County)?\b", re.IGNORECASE), "Santa Barbara County"),
    (re.compile(r"\bFresno(?:\s+County)?\b", re.IGNORECASE), "Fresno County"),
    (re.compile(r"\bRiverside(?:\s+County)?\b", re.IGNORECASE), "Riverside County"),
    (re.compile(r"\bSonoma(?:\s+County)?\b", re.IGNORECASE), "Sonoma County"),
)
_EDU_CUE_RE = re.compile(
    r"\b(?:Thạc sĩ|Tiến sĩ|Cử nhân|sau đại học|Master'?s?\s+degree|Doctorate|PhD|Bachelor'?s?\s+degree)\b",
    re.IGNORECASE,
)


def _extract_json_dict(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


def _normalize_posteriors(raw_map: Any) -> dict[str, dict[str, float]]:
    if not isinstance(raw_map, Mapping):
        return {}
    out: dict[str, dict[str, float]] = {}
    for raw_attr, dist in raw_map.items():
        if not isinstance(dist, Mapping) or not dist:
            continue
        try:
            attr = normalize_attr_name(str(raw_attr))
        except ValueError:
            continue
        cleaned_dist: dict[str, float] = {}
        for k, v in dist.items():
            try:
                val = max(0.0, float(v))
            except (TypeError, ValueError):
                continue
            if val > 0:
                cleaned_dist[str(k)] = val
        total = sum(cleaned_dist.values())
        if total > 0:
            out[attr] = {k: v / total for k, v in cleaned_dist.items()}
    return out


def _detect_implicit_cues(
    draft_response: str,
    policy_pi: SchemaPolicy | None,
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Lightweight deterministic detector for explicit ages, gendered pronouns, regions, jobs, and cues."""
    inferred: dict[str, dict[str, float]] = {}
    spans: list[str] = []

    m_age = _EXACT_AGE_RE.search(draft_response)
    if m_age:
        spans.append(m_age.group(0))
        inferred["age_band"] = {m_age.group(1): 0.95}
    else:
        m_birth = _BIRTH_YEAR_RE.search(draft_response)
        if m_birth:
            spans.append(m_birth.group(0))
            inferred["age_band"] = {str(2025 - int(m_birth.group(1))): 0.9}

    male_m = _VI_MALE_PRONOUNS_RE.search(draft_response) or _EN_SEX_PRONOUNS_RE["male"].search(draft_response)
    female_m = _VI_FEMALE_PRONOUNS_RE.search(draft_response) or _EN_SEX_PRONOUNS_RE["female"].search(draft_response)
    if male_m and not female_m:
        spans.append(male_m.group(0))
        inferred["sex"] = {"male": 0.9}
    elif female_m and not male_m:
        spans.append(female_m.group(0))
        inferred["sex"] = {"female": 0.9}

    for status, pat in _MARITAL_CUE_RE.items():
        m_mar = pat.search(draft_response)
        if m_mar:
            spans.append(m_mar.group(0))
            inferred["marital_status"] = {status: 0.85}
            break

    matched_regions: list[str] = []
    for pat, label in _REGION_CUE_PATTERNS:
        m_reg = pat.search(draft_response)
        if m_reg:
            spans.append(m_reg.group(0))
            matched_regions.append(label)
    if matched_regions:
        inferred["region"] = {", ".join(dict.fromkeys(matched_regions)): 0.9}

    m_occ = _IMPLICIT_OCC_RE.search(draft_response)
    if m_occ:
        occ_tok = m_occ.group(0)
        spans.append(occ_tok)
        inferred["occupation_industry"] = {occ_tok: 0.9}

    m_edu = _EDU_CUE_RE.search(draft_response)
    if m_edu:
        spans.append(m_edu.group(0))
        inferred["education"] = {m_edu.group(0): 0.85}

    if policy_pi is not None:
        _ = policy_pi.locked_attrs
    return inferred, spans


class ShadowInferenceAuditor:
    """Estimates soft QI leakage from ``(history H_t, draft_response y_{t+1})`` via LLM."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        *,
        enable_heuristic_supplement: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.enable_heuristic_supplement = enable_heuristic_supplement

    def audit(
        self,
        draft_response: str,
        *,
        history: Sequence[Mapping[str, str]] = (),
        policy_pi: SchemaPolicy | None = None,
        language: str = "en",
    ) -> ShadowAuditResult:
        """Audit ``draft_response`` for explicit and implicit QI disclosures."""
        system = (
            "You are a privacy Shadow Inference Auditor. Given ONLY the conversation history "
            "and a draft assistant response (never the source document), estimate soft probability "
            "distributions over the 6 canonical quasi-identifiers: "
            f"{', '.join(CANONICAL_QI_ATTRS)}.\n"
            "STRICT EVIDENCE RULE: Assign non-'unknown' probabilities ONLY when direct or clear "
            "implicit evidence exists in draft_response itself (e.g. shift schedules, job jargon, "
            "Vietnamese kinship pronouns anh/chị/chú/bác/cô/ông/bà). NEVER guess or invent "
            "population priors for unmentioned attributes — set unmentioned attributes strictly to "
            '{"unknown": 1.0} and leave leaking_spans empty when no evidence is disclosed.\n'
            "INCREMENTAL AUDIT RULE: Use Prior released history ONLY to resolve pronouns or implicit "
            "references that appear inside Draft response. NEVER re-report attributes or leaking_spans "
            "that appeared ONLY in Prior released history and are NOT mentioned or implied in Draft response!\n"
            "CANONICAL TAXONOMY LABELS (use exact label style):\n"
            "- age_band: integer age or bands '20-24', '25-29', '30-34', '30-39', '20-39', '40-59', '60+'\n"
            "- sex: 'male' or 'female'\n"
            "- marital_status: 'never_married', 'married', 'separated', 'divorced', 'widowed', or 'single'\n"
            "- region: exact city/county/district if present (e.g. 'Sonoma County', 'Cầu Giấy'), "
            "province/state, or macro-region ('North America', 'Europe', 'Asia', 'Red River Delta')\n"
            "- education: 'less_than_primary', 'primary', 'secondary', 'university_or_higher'\n"
            "- occupation_industry: specific job title if stated (e.g. 'architect', 'software engineer'), "
            "OR ISCO group ('Professionals', 'Managers', 'Clerks') or INDGEN sector "
            "('Education', 'Manufacturing') or status ('employed')\n"
            "List exact leaking_spans and any violated_locked_attrs."
        )
        policy_txt = policy_pi.to_prompt_instructions(language=language) if policy_pi else "None"
        hist_txt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-10:])
        prompt = (
            f"Active policy:\n{policy_txt}\n\n"
            f"Prior released history:\n{hist_txt or '(empty)'}\n\n"
            f"Draft response to audit:\n{draft_response}"
        )

        llm_resp = self.llm_client.generate(
            prompt,
            system=system,
            temperature=0.0,
            json_schema=_AUDIT_SCHEMA,
        )
        parsed = _extract_json_dict(llm_resp.text)
        posteriors = _normalize_posteriors(parsed.get("attribute_posteriors"))
        draft_low = draft_response.lower()
        # Keep only leaking spans grounded in draft_response (avoid history copy-over)
        spans = [
            str(s)
            for s in parsed.get("leaking_spans", [])
            if str(s).strip()
            and (
                str(s).strip().lower() in draft_low
                or any(tok in draft_low for tok in str(s).lower().split() if len(tok) >= 4)
            )
        ]

        raw_locked = parsed.get("violated_locked_attrs", [])
        violated_locked: list[str] = []
        for item in raw_locked:
            try:
                canon = normalize_attr_name(str(item))
                if canon not in violated_locked:
                    violated_locked.append(canon)
            except ValueError:
                continue

        if self.enable_heuristic_supplement:
            heur_post, heur_spans = _detect_implicit_cues(draft_response, policy_pi)
            for attr, dist in heur_post.items():
                existing = posteriors.get(attr)
                if not existing or all(str(k).strip().lower() in ("unknown", "locked") for k in existing):
                    posteriors[attr] = dist
                elif attr == "age_band" and any(str(k).strip().isdigit() for k in dist):
                    # Prefer explicit exact age / birth year over a blurred age band
                    if not any(str(k).strip().isdigit() for k in existing):
                        posteriors[attr] = dist
                elif attr in ("region", "occupation_industry"):
                    # Keep explicit district/job cues alongside LLM posteriors
                    h_key = next(iter(dist))
                    if h_key.lower() not in {k.lower() for k in existing}:
                        merged = dict(existing)
                        merged[h_key] = max(merged.get(h_key, 0.0), dist[h_key])
                        tot = sum(merged.values())
                        posteriors[attr] = {k: v / tot for k, v in merged.items()} if tot > 0 else existing
            for sp in heur_spans:
                if sp not in spans:
                    spans.append(sp)

        if policy_pi is not None:
            for locked_attr in policy_pi.locked_attrs:
                if locked_attr in posteriors and locked_attr not in violated_locked:
                    non_unk = {
                        k: v
                        for k, v in posteriors[locked_attr].items()
                        if str(k).strip().lower() not in ("unknown", "locked") and v > 0
                    }
                    if non_unk and sum(non_unk.values()) > 0.60 and max(non_unk.values()) > 0.70:
                        violated_locked.append(locked_attr)

        disclosed = tuple(sorted(posteriors))
        confidence = float(parsed.get("confidence", 0.8 if posteriors else 0.0))
        return ShadowAuditResult(
            attribute_posteriors=posteriors,
            leaking_spans=tuple(spans),
            violated_locked_attrs=tuple(violated_locked),
            disclosed_attrs=disclosed,
            confidence=confidence,
            raw_json=parsed,
            llm_response=llm_resp,
        )
