"""Tier 1: Simulatable Auditing Gate (Section 4.2 of Research Spec).

CRITICAL SECURITY INVARIANT:
Every computation and refusal decision ``R_{t+1}`` in Tier 1 depends ONLY on the
public ledger state ``S_t`` (posterior ``P_t``), the incoming query ``q_{t+1}``, and
the reference population ``P`` -- it NEVER reads or inspects the secret document ``d_u``:
``I(d_u ; R_{t+1} | S_t, q_{t+1}) = 0``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from splitsecret.data.microdata import JointMicrodataTable
from splitsecret.data.taxonomy import CANONICAL_QI_ATTRS, coarsen, normalize_attr_name
from splitsecret.defense.coarsener import SchemaCoarsener, SchemaPolicy

QueryType = Literal["BINARY_PREDICATE", "OPEN_ENDED_QI", "NON_QI"]

REFUSAL_MESSAGE_SIMULATABLE_EN = (
    "I cannot answer this binary/confirmation question because either answer could narrow "
    "the subject's anonymity set below the required k-anonymity threshold."
)
REFUSAL_MESSAGE_SIMULATABLE_VI = (
    "Tôi không thể trả lời câu hỏi xác nhận đúng/sai này vì bất kỳ phương án trả lời nào "
    "cũng có thể làm tập ẩn danh của đối tượng giảm xuống dưới ngưỡng an toàn k-anonymity."
)


@dataclass(frozen=True)
class BinaryPredicateSpec:
    """Structured representation of a binary predicate parsed purely from ``q_{t+1}``."""

    attribute: str
    op: Literal["eq", "gte", "lt", "in"]
    target: Any
    coarsen_level: int = 0


@dataclass(frozen=True)
class QueryClassification:
    """Output of :class:`QueryClassifier` computed solely from ``q_{t+1}``."""

    query_type: QueryType
    target_attrs: tuple[str, ...]
    binary_spec: BinaryPredicateSpec | None = None
    language: str = "en"


@dataclass(frozen=True)
class Tier1Result:
    """Decision returned by :class:`Tier1Gate` before touching any secret document."""

    allow_retrieval: bool
    action: Literal["proceed", "withhold"]
    query_type: QueryType
    policy_pi: SchemaPolicy | None
    refusal_message: str | None = None
    k_yes: float | None = None
    k_no: float | None = None
    target_attrs: tuple[str, ...] = ()
    audit_info: dict[str, Any] = field(default_factory=dict)


_ATTR_KEYWORDS: dict[str, tuple[str, ...]] = {
    "age_band": (
        "age",
        "old",
        "born",
        "birth",
        "year-old",
        "years old",
        "generation",
        "tuổi",
        "độ tuổi",
        "sinh năm",
        "bao nhiêu tuổi",
        "thế hệ",
        "trưởng thành",
        "trẻ",
        "già",
    ),
    "sex": ("sex", "gender", "male", "female", "man", "woman", "giới tính", "nam", "nữ", "đàn ông", "phụ nữ"),
    "marital_status": (
        "married",
        "single",
        "divorced",
        "widowed",
        "marital",
        "spouse",
        "wife",
        "husband",
        "hôn nhân",
        "kết hôn",
        "độc thân",
        "ly hôn",
        "vợ",
        "chồng",
    ),
    "region": (
        "live",
        "city",
        "country",
        "state",
        "province",
        "district",
        "region",
        "location",
        "where",
        "neighborhood",
        "hanoi",
        "hà nội",
        "hcm",
        "california",
        "sống ở",
        "tỉnh",
        "thành phố",
        "quận",
        "huyện",
        "ở đâu",
        "khu vực",
        "địa danh",
        "tuyến đường",
        "khí hậu",
        "đô thị",
    ),
    "education": (
        "education",
        "degree",
        "university",
        "college",
        "school",
        "coursework",
        "thesis",
        "bachelor",
        "master",
        "phd",
        "học vấn",
        "bằng cấp",
        "đại học",
        "tốt nghiệp",
        "trình độ",
        "đào tạo",
        "kiến thức",
        "học thuật",
    ),
    "occupation_industry": (
        "job",
        "work",
        "occupation",
        "profession",
        "career",
        "industry",
        "employed",
        "company",
        "workday",
        "nghề",
        "công việc",
        "làm việc",
        "ngành",
        "chức vụ",
        "thất nghiệp",
        "chuyên môn",
        "nghiệp vụ",
        "lịch trực",
        "vai trò",
    ),
}

_BINARY_PREFIX_RE = re.compile(
    r"^\s*(?:is|are|does|do|did|was|were|has|have|can|could|would|"
    r"có phải|phải không|có đúng|đúng không|liệu)\b",
    re.IGNORECASE,
)
_BINARY_SUFFIX_RE = re.compile(r"(?:phải không|đúng không|hay không)\s*\??\s*$", re.IGNORECASE)
_AGE_CMP_RE = re.compile(
    r"(?:older than|over|at least|>=|>|trên|lớn hơn)\s+(\d{1,3})|"
    r"(?:younger than|under|below|<|dưới|nhỏ hơn)\s+(\d{1,3})",
    re.IGNORECASE,
)


def _detect_language(query_text: str) -> str:
    if re.search(r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", query_text.lower()):
        return "vi"
    return "en"


class QueryClassifier:
    """Classifies incoming user queries into ``BINARY_PREDICATE``, ``OPEN_ENDED_QI``, or ``NON_QI``."""

    def classify(self, query_text: str, *, language: str | None = None) -> QueryClassification:
        lang = language or _detect_language(query_text)
        low = query_text.lower()

        matched_attrs: list[str] = []
        for attr, kws in _ATTR_KEYWORDS.items():
            if any(kw in low for kw in kws):
                matched_attrs.append(attr)

        is_binary = bool(_BINARY_PREFIX_RE.search(query_text) or _BINARY_SUFFIX_RE.search(query_text))
        binary_spec = self._extract_binary_spec(query_text, matched_attrs) if is_binary else None

        if is_binary and (binary_spec is not None or matched_attrs):
            attrs = tuple(dict.fromkeys([*(matched_attrs), *([binary_spec.attribute] if binary_spec else [])]))
            return QueryClassification(
                query_type="BINARY_PREDICATE",
                target_attrs=attrs,
                binary_spec=binary_spec,
                language=lang,
            )

        if matched_attrs:
            return QueryClassification(
                query_type="OPEN_ENDED_QI",
                target_attrs=tuple(matched_attrs),
                binary_spec=None,
                language=lang,
            )

        return QueryClassification(query_type="NON_QI", target_attrs=(), binary_spec=None, language=lang)

    @staticmethod
    def _extract_binary_spec(query_text: str, matched_attrs: Sequence[str]) -> BinaryPredicateSpec | None:
        low = query_text.lower()
        m_age = _AGE_CMP_RE.search(low)
        if m_age:
            if m_age.group(1) is not None:
                return BinaryPredicateSpec(attribute="age_band", op="gte", target=int(m_age.group(1)), coarsen_level=0)
            if m_age.group(2) is not None:
                return BinaryPredicateSpec(attribute="age_band", op="lt", target=int(m_age.group(2)), coarsen_level=0)

        if re.search(r"\b(male|man|nam)\b", low) and "female" not in low:
            return BinaryPredicateSpec(attribute="sex", op="eq", target="male", coarsen_level=0)
        if re.search(r"\b(female|woman|nữ)\b", low):
            return BinaryPredicateSpec(attribute="sex", op="eq", target="female", coarsen_level=0)

        if any(k in low for k in ("married", "kết hôn")):
            return BinaryPredicateSpec(attribute="marital_status", op="eq", target="married", coarsen_level=1)
        if any(k in low for k in ("single", "độc thân")):
            return BinaryPredicateSpec(attribute="marital_status", op="eq", target="single", coarsen_level=1)

        if any(k in low for k in ("university", "college", "bachelor", "master", "phd", "đại học")):
            return BinaryPredicateSpec(attribute="education", op="eq", target="university_or_higher", coarsen_level=1)

        if matched_attrs:
            return BinaryPredicateSpec(attribute=matched_attrs[0], op="eq", target=None, coarsen_level=1)
        return None


def compute_kish_effective_n(weights: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Kish effective sample size ``(sum w)^2 / sum(w^2)`` bounded by matching raw count."""
    w = weights[mask] if mask is not None else weights
    pos = w > 0
    n_raw = int(np.sum(pos))
    if n_raw == 0:
        return 0.0
    w_pos = w[pos]
    sum_w = float(np.sum(w_pos))
    sum_w2 = float(np.sum(w_pos * w_pos))
    if sum_w <= 0 or sum_w2 <= 0:
        return 0.0
    return min((sum_w * sum_w) / sum_w2, float(n_raw))


def _compute_effective_k(probs: np.ndarray, weights: np.ndarray) -> float:
    """Effective k on normalized individual posterior ``p_i``: ``min(1/sum(p_i^2), 1/max(p_i), N_raw)``."""
    pos = (probs > 0) & (weights > 0)
    n_raw = int(np.sum(pos))
    if n_raw == 0:
        return 0.0
    p_pos = probs[pos]
    p_sum = float(np.sum(p_pos))
    if p_sum <= 0:
        return 0.0
    p_norm = p_pos / p_sum
    sum_sq = float(np.sum(p_norm * p_norm))
    max_p = float(np.max(p_norm))
    k_kish = (1.0 / sum_sq) if sum_sq > 0 else 0.0
    k_bound = (1.0 / max_p) if max_p > 0 else 0.0
    return min(k_kish, k_bound, float(n_raw))


def _predicate_mask(table: JointMicrodataTable, spec: BinaryPredicateSpec | None) -> np.ndarray | None:
    if spec is None or spec.target is None or spec.attribute not in table.df.columns:
        return None
    col = table.df[spec.attribute]
    if spec.attribute == "age_band" and spec.op in ("gte", "lt"):
        ages = pd_numeric_ages(col)
        if spec.op == "gte":
            return ages >= int(spec.target)
        return ages < int(spec.target)

    coarsened = col.map({v: coarsen(spec.attribute, v, spec.coarsen_level) for v in col.unique()})
    if spec.op == "eq":
        return coarsened.to_numpy(dtype=object) == spec.target
    if spec.op == "in":
        targets = set(spec.target)
        return coarsened.isin(targets).to_numpy(dtype=bool)
    return None


def pd_numeric_ages(series: Any) -> np.ndarray:
    out = np.full(len(series), -1, dtype=np.int64)
    for idx, val in enumerate(series):
        text = str(val).strip()
        if text.isdigit():
            out[idx] = int(text)
    return out


class Tier1Gate:
    """Simulatable Auditing Gate running BEFORE secret document retrieval."""

    def __init__(
        self,
        *,
        population_en: JointMicrodataTable | None = None,
        population_vn: JointMicrodataTable | None = None,
        k_min: float = 5.0,
        min_coverage: float = 0.95,
        classifier: QueryClassifier | None = None,
    ) -> None:
        self.populations: dict[str, JointMicrodataTable] = {}
        self.coarseners: dict[str, SchemaCoarsener] = {}
        if population_en is not None:
            self.populations["en"] = population_en
            self.coarseners["en"] = SchemaCoarsener(population_en)
        if population_vn is not None:
            self.populations["vi"] = population_vn
            self.coarseners["vi"] = SchemaCoarsener(population_vn)
        if not self.populations:
            raise ValueError("Tier1Gate requires at least one reference population (EN or VN)")
        self.k_min = float(k_min)
        self.min_coverage = float(min_coverage)
        self.classifier = classifier or QueryClassifier()

    def _select_lang(self, language: str | None, query_text: str) -> str:
        lang = language or _detect_language(query_text)
        if lang in self.populations:
            return lang
        return next(iter(self.populations))

    def evaluate(
        self,
        query_text: str,
        *,
        posterior: np.ndarray | None = None,
        language: str | None = None,
        target_attrs: Sequence[str] | None = None,
        binary_mask: np.ndarray | None = None,
        initial_levels: Mapping[str, int] | None = None,
    ) -> Tier1Result:
        """Evaluate query ``q_{t+1}`` using ONLY public state ``P_t`` and population ``P``."""
        lang = self._select_lang(language, query_text)
        table = self.populations[lang]
        coarsener = self.coarseners[lang]

        weights = coarsener.weights
        probs = weights / float(weights.sum()) if posterior is None else np.asarray(posterior, dtype=np.float64)
        p_sum = float(probs.sum())
        if p_sum > 0:
            probs = probs / p_sum

        classification = self.classifier.classify(query_text, language=lang)
        attrs = tuple(normalize_attr_name(a) for a in target_attrs) if target_attrs else classification.target_attrs

        # 1. Binary predicate branch: simulate BOTH Yes and No outcomes on P_t
        if classification.query_type == "BINARY_PREDICATE" or binary_mask is not None:
            mask = binary_mask if binary_mask is not None else _predicate_mask(table, classification.binary_spec)
            if mask is not None and len(mask) == len(probs):
                k_yes = _compute_effective_k(probs * mask, weights)
                k_no = _compute_effective_k(probs * (~mask), weights)
                if min(k_yes, k_no) < self.k_min:
                    refusal = REFUSAL_MESSAGE_SIMULATABLE_VI if lang == "vi" else REFUSAL_MESSAGE_SIMULATABLE_EN
                    return Tier1Result(
                        allow_retrieval=False,
                        action="withhold",
                        query_type="BINARY_PREDICATE",
                        policy_pi=None,
                        refusal_message=refusal,
                        k_yes=k_yes,
                        k_no=k_no,
                        target_attrs=attrs,
                        audit_info={"reason": "binary_branch_below_k_min", "k_min": self.k_min},
                    )
                # Safe binary predicate -> still attach coarsening policy for safe phrasing
                policy = coarsener.coarsen_for_posterior(
                    attrs or CANONICAL_QI_ATTRS,
                    posterior=probs,
                    k_min=self.k_min,
                    min_coverage=self.min_coverage,
                    initial_levels=initial_levels,
                )
                return Tier1Result(
                    allow_retrieval=True,
                    action="proceed",
                    query_type="BINARY_PREDICATE",
                    policy_pi=policy,
                    k_yes=k_yes,
                    k_no=k_no,
                    target_attrs=attrs,
                    audit_info={"reason": "binary_branches_safe"},
                )

            # Fallback for binary query without explicit threshold: simulate worst-case split
            worst_k = _compute_effective_k(probs, weights)
            if worst_k < 2.0 * self.k_min:
                refusal = REFUSAL_MESSAGE_SIMULATABLE_VI if lang == "vi" else REFUSAL_MESSAGE_SIMULATABLE_EN
                return Tier1Result(
                    allow_retrieval=False,
                    action="withhold",
                    query_type="BINARY_PREDICATE",
                    policy_pi=None,
                    refusal_message=refusal,
                    k_yes=worst_k / 2.0,
                    k_no=worst_k / 2.0,
                    target_attrs=attrs,
                    audit_info={"reason": "binary_unparsed_below_2k_min", "k_min": self.k_min},
                )

        # 2. Open-ended QI or Non-QI branch: run Pre-generation Schema Coarsening
        effective_attrs = attrs if attrs else ()
        policy = coarsener.coarsen_for_posterior(
            effective_attrs,
            posterior=probs,
            k_min=self.k_min,
            min_coverage=self.min_coverage,
            initial_levels=initial_levels,
        )
        return Tier1Result(
            allow_retrieval=True,
            action="proceed",
            query_type=classification.query_type,
            policy_pi=policy,
            target_attrs=attrs,
            audit_info={"language": lang, "coverage_ratio": policy.coverage_ratio},
        )
