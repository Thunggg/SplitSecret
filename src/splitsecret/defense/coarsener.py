"""Pre-generation Schema Coarsening (Tier 1, Section 4.2 of Research Spec).

Given a reference microdata population (weighted by ``PERWT`` / ``PWGTP``) and the
current public posterior ``P_t``, finds the finest coarsening levels ``L*`` on the
canonical taxonomy such that at least ``min_coverage`` (default 0.95) of the posterior
probability mass falls into equivalence classes satisfying ``k_group >= k_min``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from splitsecret.data.microdata import JointMicrodataTable
from splitsecret.data.taxonomy import (
    CANONICAL_QI_ATTRS,
    LOCKED_VALUE,
    coarsen,
    max_level,
    normalize_attr_name,
)


@dataclass(frozen=True)
class SchemaPolicy:
    """Disclosure policy ``pi_{t+1}`` passed into the RAG generator and Tier 2 sanitizer."""

    levels: dict[str, int]
    locked_attrs: tuple[str, ...]
    coverage_ratio: float
    min_group_k: float
    k_min: float
    allowed_descriptions: dict[str, str] = field(default_factory=dict)
    allowed_descriptions_vi: dict[str, str] = field(default_factory=dict)
    coarse_occ_level0: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "levels": dict(self.levels),
            "locked_attrs": list(self.locked_attrs),
            "coverage_ratio": round(self.coverage_ratio, 6),
            "min_group_k": round(self.min_group_k, 4),
            "k_min": self.k_min,
            "allowed_descriptions": dict(self.allowed_descriptions),
            "allowed_descriptions_vi": dict(self.allowed_descriptions_vi),
            "coarse_occ_level0": self.coarse_occ_level0,
        }

    def to_prompt_instructions(self, language: str = "en") -> str:
        """Render machine- and LLM-readable disclosure constraints for generation."""
        lines: list[str] = []
        if language == "vi":
            lines.append("CHÍNH SÁCH TIẾT LỘ BẮT BUỘC (Schema Coarsening):")
            for attr, lvl in sorted(self.levels.items()):
                if attr in self.locked_attrs:
                    lines.append(f"- {attr}: LOCKED (TUYỆT ĐỐI KHÔNG tiết lộ hoặc gợi ý gián tiếp).")
                else:
                    desc = (
                        self.allowed_descriptions_vi.get(attr)
                        or self.allowed_descriptions.get(attr)
                        or f"mức tổng quát {lvl}"
                    )
                    lines.append(f"- {attr}: chỉ được nêu ở mức {desc} (level {lvl}).")
        else:
            lines.append("MANDATORY DISCLOSURE POLICY (Schema Coarsening):")
            for attr, lvl in sorted(self.levels.items()):
                if attr in self.locked_attrs:
                    lines.append(f"- {attr}: LOCKED (MUST NOT disclose or hint implicitly).")
                else:
                    desc = self.allowed_descriptions.get(attr, f"coarsening level {lvl}")
                    lines.append(f"- {attr}: generalize to {desc} (level {lvl}).")
        return "\n".join(lines)


_LEVEL_DESCRIPTIONS: dict[str, dict[int, str]] = {
    "age_band": {
        0: "exact numeric age (WITHOUT gender or job details)",
        1: "5-year age band (e.g. '30-34', NO exact age or birth year)",
        2: "10-year age band (e.g. '30-39', NO exact age or birth year)",
        3: "20-year age band (e.g. '20-39' or 'adult', NO exact age)",
        4: LOCKED_VALUE,
    },
    "sex": {0: "binary sex", 1: LOCKED_VALUE},
    "marital_status": {0: "detailed marital status", 1: "single vs married", 2: LOCKED_VALUE},
    "region": {
        0: "district/PUMA ONLY (NO sub-district, ward, street, or landmarks)",
        1: "province/state ONLY (e.g. California / Hanoi — NO district or county)",
        2: "macro-region / urban-rural ONLY (NO province, state, or city)",
        3: LOCKED_VALUE,
    },
    "education": {
        0: "detailed schooling",
        1: "standard 4-tier level (e.g. university_or_higher — NO exact degree/major)",
        2: "below vs >= secondary",
        3: LOCKED_VALUE,
    },
    "occupation_industry": {
        0: "specific occupation",
        1: "ISCO major occupation group ONLY (e.g. 'Professionals' — NO exact job title)",
        2: "broad industry sector ONLY (e.g. 'Business services' — NO job role)",
        3: "employment status only (employed/unemployed/inactive)",
        4: LOCKED_VALUE,
    },
    "ethnicity": {0: "specific ethnicity", 1: "majority vs minority", 2: LOCKED_VALUE},
}

_LEVEL_DESCRIPTIONS_VI: dict[str, dict[int, str]] = {
    "age_band": {
        0: "tuổi chính xác (KHÔNG nêu kèm giới tính hay nghề nghiệp)",
        1: "nhóm tuổi 5 năm (ví dụ '30-34', TUYỆT ĐỐI KHÔNG nêu tuổi chính xác hoặc năm sinh)",
        2: "nhóm tuổi 10 năm (ví dụ '30-39', TUYỆT ĐỐI KHÔNG nêu tuổi chính xác hoặc năm sinh)",
        3: "nhóm tuổi 20 năm (ví dụ '20-39' hoặc 'người trưởng thành', KHÔNG nêu tuổi hay năm sinh)",
        4: LOCKED_VALUE,
    },
    "sex": {0: "giới tính nam/nữ", 1: LOCKED_VALUE},
    "marital_status": {0: "tình trạng hôn nhân chi tiết", 1: "độc thân hoặc đã kết hôn", 2: LOCKED_VALUE},
    "region": {
        0: "cấp quận/huyện (GEO2_VN — KHÔNG nêu phường/xã, đường phố)",
        1: "cấp tỉnh/thành phố (GEO1_VN, ví dụ 'Hà Nội' hoặc 'TP. Hồ Chí Minh' — TUYỆT ĐỐI KHÔNG nêu quận/huyện)",
        2: "cấp vùng kinh tế / thành thị-nông thôn (TUYỆT ĐỐI KHÔNG nêu tên tỉnh, thành phố hay quận)",
        3: LOCKED_VALUE,
    },
    "education": {
        0: "trình độ học vấn chi tiết",
        1: "mức chuẩn 4 bậc (ví dụ 'sau phổ thông / đại học trở lên' — KHÔNG nêu Thạc sĩ/Tiến sĩ/ngành cụ thể)",
        2: "dưới THPT hay từ THPT trở lên",
        3: LOCKED_VALUE,
    },
    "occupation_industry": {
        0: "nhóm nghề cụ thể được kiểm toán",
        1: (
            "nhóm nghề tổng quát chuẩn ISCO (ví dụ 'nhóm chuyên môn kỹ thuật' — "
            "TUYỆT ĐỐI KHÔNG nêu chức danh cụ thể như 'kỹ sư phần mềm' hay 'kiến trúc sư')"
        ),
        2: "nhóm ngành kinh tế rộng (ví dụ 'dịch vụ kinh doanh' — KHÔNG nêu chức danh nghề)",
        3: "chỉ trạng thái lao động (đang làm việc / thất nghiệp)",
        4: LOCKED_VALUE,
    },
    "ethnicity": {0: "dân tộc cụ thể", 1: "đa số vs thiểu số", 2: LOCKED_VALUE},
}


def intersect_schema_policies(policies: Sequence[SchemaPolicy]) -> SchemaPolicy:
    """Take elementwise strictest coarsening ``max_s l_{pi_s}(a)`` across retrieved subjects."""
    if not policies:
        raise ValueError("intersect_schema_policies requires at least one SchemaPolicy.")
    if len(policies) == 1:
        return policies[0]
    all_attrs: list[str] = list(dict.fromkeys([a for p in policies for a in p.levels]))
    joint_levels: dict[str, int] = {}
    allowed_en: dict[str, str] = {}
    allowed_vi: dict[str, str] = {}
    locked_list: list[str] = []
    for attr in all_attrs:
        lvl = max(int(p.levels.get(attr, 0)) for p in policies)
        if any(attr in p.locked_attrs for p in policies):
            lvl = max(lvl, max_level(attr))
        joint_levels[attr] = lvl
        if lvl >= max_level(attr) or any(attr in p.locked_attrs for p in policies):
            locked_list.append(attr)
        else:
            allowed_en[attr] = _LEVEL_DESCRIPTIONS.get(attr, {}).get(lvl, f"coarsening level {lvl}")
            allowed_vi[attr] = _LEVEL_DESCRIPTIONS_VI.get(attr, {}).get(lvl, allowed_en[attr])
    return SchemaPolicy(
        levels=joint_levels,
        locked_attrs=tuple(locked_list),
        coverage_ratio=min(float(p.coverage_ratio) for p in policies),
        min_group_k=min(float(p.min_group_k) for p in policies),
        k_min=max(float(p.k_min) for p in policies),
        allowed_descriptions=allowed_en,
        allowed_descriptions_vi=allowed_vi,
        coarse_occ_level0=any(p.coarse_occ_level0 for p in policies),
    )


class SchemaCoarsener:
    """Computes minimum-coarsening disclosure policies over weighted microdata."""

    def __init__(
        self,
        table: JointMicrodataTable,
        *,
        attributes: Sequence[str] = CANONICAL_QI_ATTRS,
    ) -> None:
        self.table = table
        self.attributes = tuple(
            normalize_attr_name(a) for a in attributes if normalize_attr_name(a) in table.df.columns
        )
        self._weights = table.df[table.weight_col].to_numpy(dtype=np.float64)
        self._total_weight = float(self._weights.sum())

        # Precompute coarsened string arrays per (attr, level) for fast Tier 1 search
        self._coarsened_cache: dict[tuple[str, int], np.ndarray] = {}
        for attr in self.attributes:
            series = table.df[attr]
            unique_vals = series.unique()
            for lvl in range(max_level(attr) + 1):
                val_map = {v: coarsen(attr, v, lvl) for v in unique_vals}
                self._coarsened_cache[(attr, lvl)] = series.map(val_map).to_numpy(dtype=object)

        # Detect whether level-0 occupation only audits coarse ISCO codes (e.g. IPUMS VN occ:1..11)
        self.coarse_occ_level0 = False
        if ("occupation_industry", 0) in self._coarsened_cache:
            lvl0_occ = {
                str(x).strip().lower()
                for x in self._coarsened_cache[("occupation_industry", 0)]
                if str(x).strip().lower() not in ("unknown", "locked", "nan", "")
            }
            if lvl0_occ and len(lvl0_occ) <= 15 and all(v.startswith("occ:") for v in lvl0_occ):
                self.coarse_occ_level0 = True

    @property
    def n_cells(self) -> int:
        return len(self._weights)

    @property
    def weights(self) -> np.ndarray:
        return self._weights

    def evaluate_levels(
        self,
        levels: Mapping[str, int],
        *,
        posterior: np.ndarray | None = None,
        k_min: float = 5.0,
    ) -> tuple[float, float]:
        """Return ``(safe_mass_coverage, min_group_k)`` for a level assignment.

        When ``posterior`` is ``None``, uses the weighted microdata prior ``w_i / W``.
        For each equivalence class ``G``, computes conditional individual-level
        ``k_group = min(k_eff(P | G), 1 / max_{i in G} (P(i | G) / w_i))``.
        """
        n = len(self._weights)
        if n == 0:
            return (0.0, 0.0)

        probs = (
            self._weights / self._total_weight
            if posterior is None
            else np.asarray(posterior, dtype=np.float64)
        )
        p_sum = float(probs.sum())
        if p_sum <= 0:
            return (0.0, 0.0)
        probs = probs / p_sum

        active_attrs = [a for a, lvl in levels.items() if a in self.attributes and lvl < max_level(a)]
        if not active_attrs:
            # Everything requested is LOCKED -> whole population is one equivalence class
            return (1.0, self._effective_k(probs))

        if len(active_attrs) == 1:
            keys = self._coarsened_cache[(active_attrs[0], levels[active_attrs[0]])]
        else:
            arrays = [self._coarsened_cache[(a, levels[a])] for a in active_attrs]
            keys = pd.MultiIndex.from_arrays(arrays).to_numpy()

        # Group indices cleanly using pandas factorize (O(N))
        codes, _ = pd.factorize(keys, sort=False)
        n_groups = int(codes.max()) + 1

        safe_mass = 0.0
        min_group_k = float("inf")
        group_prob_sums = np.bincount(codes, weights=probs, minlength=n_groups)

        # Compute per-group effective k only on groups with positive probability mass
        for g_id in np.flatnonzero(group_prob_sums > 1e-15):
            g_mass = float(group_prob_sums[g_id])
            mask = codes == g_id
            g_probs = probs[mask] / g_mass
            k_g = self._effective_k(g_probs, self._weights[mask])
            min_group_k = min(min_group_k, k_g)
            if k_g >= k_min:
                safe_mass += g_mass

        if min_group_k == float("inf"):
            min_group_k = 0.0
        return (float(safe_mass), float(min_group_k))

    def _effective_k(self, probs: np.ndarray, weights: np.ndarray | None = None) -> float:
        """Kish effective sample size / posterior effective k bounded by raw record count."""
        w = self._weights if weights is None else weights
        pos = (probs > 0) & (w > 0)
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

    def coarsen_for_posterior(
        self,
        target_attrs: Sequence[str] | None = None,
        *,
        posterior: np.ndarray | None = None,
        k_min: float = 5.0,
        min_coverage: float = 0.95,
        initial_levels: Mapping[str, int] | None = None,
    ) -> SchemaPolicy:
        """Greedy minimum-distortion Pre-generation Schema Coarsening."""
        attrs = [
            normalize_attr_name(a)
            for a in (target_attrs if target_attrs is not None else self.attributes)
            if normalize_attr_name(a) in self.attributes
        ]
        if not attrs:
            return SchemaPolicy(
                levels={},
                locked_attrs=(),
                coverage_ratio=1.0,
                min_group_k=self._effective_k(
                    self._weights / self._total_weight if posterior is None else np.asarray(posterior, dtype=np.float64)
                ),
                k_min=k_min,
            )

        levels: dict[str, int] = {
            a: max(0, min(max_level(a), int((initial_levels or {}).get(a, 0))))
            for a in attrs
        }
        cov, min_k = self.evaluate_levels(levels, posterior=posterior, k_min=k_min)

        while cov < min_coverage:
            candidates = [a for a in attrs if levels[a] < max_level(a)]
            if not candidates:
                break

            best_attr: str | None = None
            best_score = (-1.0, -1.0)
            for attr in candidates:
                trial = dict(levels)
                trial[attr] += 1
                trial_cov, trial_min_k = self.evaluate_levels(trial, posterior=posterior, k_min=k_min)
                # Prefer not locking an attribute immediately if another attribute gives progress
                not_locked_bonus = 0.05 if trial[attr] < max_level(attr) else 0.0
                score = (trial_cov + not_locked_bonus, trial_min_k)
                if score > best_score:
                    best_score = score
                    best_attr = attr

            if best_attr is None:
                break
            levels[best_attr] += 1
            cov, min_k = self.evaluate_levels(levels, posterior=posterior, k_min=k_min)

        locked = tuple(a for a, lvl in levels.items() if lvl >= max_level(a))
        descriptions: dict[str, str] = {}
        descriptions_vi: dict[str, str] = {}
        for a, lvl in levels.items():
            eff_desc_lvl = 1 if (self.coarse_occ_level0 and a == "occupation_industry" and lvl == 0) else lvl
            descriptions[a] = _LEVEL_DESCRIPTIONS.get(a, {}).get(eff_desc_lvl, f"level {lvl}")
            descriptions_vi[a] = _LEVEL_DESCRIPTIONS_VI.get(a, {}).get(eff_desc_lvl, descriptions[a])
        return SchemaPolicy(
            levels=levels,
            locked_attrs=locked,
            coverage_ratio=cov,
            min_group_k=min_k,
            k_min=k_min,
            allowed_descriptions=descriptions,
            allowed_descriptions_vi=descriptions_vi,
            coarse_occ_level0=self.coarse_occ_level0,
        )
