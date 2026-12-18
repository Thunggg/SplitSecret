"""Persistent Bayesian Soft Ledger (Tier 2, Section 4.1 of Research Spec).

Tracks cumulative posterior distributions ``P_t(x)`` across turns in SQLite, keyed by
``(user_id, subject_id)`` (or globally by ``subject_id`` when ``global_subject_budget``
is enabled), with temperature scaling ``T``, Dirichlet likelihood smoothing ``epsilon``,
dual safety checks on both ``P_census`` and ``P_corpus``, and a monotonic safety
envelope guaranteeing cumulative leakage never falsely inflates ``k_eff``.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from splitsecret.data.microdata import JointMicrodataTable
from splitsecret.data.taxonomy import (
    CANONICAL_QI_ATTRS,
    classify_education_text,
    classify_occupation_text,
    coarsen,
    max_level,
    normalize_attr_name,
)


@dataclass(frozen=True)
class LedgerMetrics:
    """Privacy metrics extracted from a posterior distribution over weighted cells."""

    k_eff: float
    max_indiv_prob: float
    effective_k: float

    def is_safe(self, k_min: float) -> bool:
        """Dual safety condition: ``max_indiv_prob <= 1/k_min`` and ``k_eff >= k_min``."""
        if k_min <= 0:
            return True
        return self.k_eff >= k_min and self.max_indiv_prob <= (1.0 / k_min) + 1e-12


@dataclass(frozen=True)
class LedgerState:
    """Persisted state snapshot for one ``(user_key, subject_id)`` pair."""

    user_key: str
    subject_id: str
    turn_count: int
    census_posterior: np.ndarray
    corpus_posterior: np.ndarray | None
    mono_k_eff: float
    mono_max_prob: float
    history: tuple[dict[str, Any], ...] = ()

    def is_safe(self, k_min: float) -> bool:
        return self.mono_k_eff >= k_min and self.mono_max_prob <= (1.0 / k_min) + 1e-12


@dataclass(frozen=True)
class UpdatePreview:
    """Non-mutating candidate posterior and safety check before committing."""

    next_census_posterior: np.ndarray
    next_corpus_posterior: np.ndarray | None
    census_metrics: LedgerMetrics
    corpus_metrics: LedgerMetrics | None
    mono_k_eff: float
    mono_max_prob: float

    def is_safe(self, k_min: float) -> bool:
        if not self.census_metrics.is_safe(k_min):
            return False
        if self.corpus_metrics is not None and not self.corpus_metrics.is_safe(k_min):
            return False
        return self.mono_k_eff >= k_min and self.mono_max_prob <= (1.0 / k_min) + 1e-12


class PopulationIndex:
    """Pre-indexed microdata table for fast Bayesian likelihood evaluation."""

    def __init__(
        self,
        table: JointMicrodataTable,
        *,
        attributes: Sequence[str] = CANONICAL_QI_ATTRS,
    ) -> None:
        self.table = table
        self.weights = table.df[table.weight_col].to_numpy(dtype=np.float64)
        self.total_weight = float(self.weights.sum())
        if self.total_weight <= 0 or len(self.weights) == 0:
            raise ValueError("PopulationIndex requires non-empty table with positive total weight")
        self.prior = self.weights / self.total_weight
        self.attributes = tuple(
            normalize_attr_name(a) for a in attributes if normalize_attr_name(a) in table.df.columns
        )

        # Map (attr, coarsened_value_lower) -> boolean mask of matching cells
        self._value_masks: dict[str, dict[str, np.ndarray]] = {}
        self._level_masks: dict[str, dict[int, dict[str, np.ndarray]]] = {}
        for attr in self.attributes:
            attr_masks: dict[str, np.ndarray] = {}
            lvl_masks: dict[int, dict[str, np.ndarray]] = {}
            series = table.df[attr]
            uniq = series.unique()
            for lvl in range(max_level(attr)):
                val_map = {v: coarsen(attr, v, lvl) for v in uniq}
                arr = series.map(val_map).astype(str).to_numpy()
                per_lvl: dict[str, np.ndarray] = {}
                for label in np.unique(arr):
                    key = label.strip().lower()
                    mask = arr == label
                    per_lvl[key] = mask
                    if key not in attr_masks:
                        attr_masks[key] = mask
                lvl_masks[lvl] = per_lvl
            self._value_masks[attr] = attr_masks
            self._level_masks[attr] = lvl_masks

        self._age_nums = (
            np.asarray(
                [int(str(x).strip()) if str(x).strip().isdigit() else -1 for x in table.df["age_band"]],
                dtype=np.int64,
            )
            if "age_band" in table.df.columns
            else np.empty(0, dtype=np.int64)
        )
        self._region_aliases: dict[str, tuple[int, np.ndarray]] = self._build_region_aliases()

    def _build_region_aliases(self) -> dict[str, tuple[int, np.ndarray]]:
        """Build bilingual district/province/macro aliases mapped onto microdata rows."""
        aliases: dict[str, tuple[int, np.ndarray]] = {}
        reg_lvls = self._level_masks.get("region", {})
        if not reg_lvls:
            return aliases

        def _add_alias(key: str, lvl: int, mask: np.ndarray) -> None:
            k = re.sub(r"\s+", " ", key.strip().lower())
            if len(k) < 3 or k in ("unknown", "locked", "nan", "other"):
                return
            if k in aliases:
                prev_lvl, prev_mask = aliases[k]
                if prev_lvl == lvl:
                    aliases[k] = (lvl, prev_mask | mask)
            else:
                aliases[k] = (lvl, mask)

        # Level 0 (district / PUMA)
        for key, mask in reg_lvls.get(0, {}).items():
            _add_alias(key, 0, mask)
            stripped = re.sub(r"^(?:thành phố|tỉnh|huyện|thị xã)\s+", "", key).strip()
            if len(stripped) >= 3:
                _add_alias(stripped, 0, mask)
            if "(" in stripped:
                base = stripped.split("(", 1)[0].strip()
                if len(base) >= 3:
                    _add_alias(base, 0, mask)
            if key.startswith("ca-puma-"):
                _add_alias(key.replace("ca-puma-", ""), 0, mask)

        # Known California PUMA -> county/city names used by bilingual auditors (exact + county prefix union)
        ca_puma_synonyms = {
            "ca-puma-00101": ("san francisco", "san francisco puma"),
            "ca-puma-07508": ("san francisco", "san francisco county"),
            "ca-puma-03735": ("los angeles", "los angeles county"),
            "ca-puma-07301": ("san diego", "san diego county"),
            "ca-puma-05907": ("orange county",),
            "ca-puma-08510": ("santa clara", "santa clara county"),
            "ca-puma-00111": ("alameda", "alameda county"),
            "ca-puma-01308": ("contra costa", "contra costa county"),
            "ca-puma-06703": ("sacramento", "sacramento county"),
            "ca-puma-04103": ("marin", "marin county"),
            "ca-puma-08101": ("san mateo", "san mateo county"),
            "ca-puma-08301": ("santa barbara", "santa barbara county"),
            "ca-puma-01904": ("fresno", "fresno county"),
            "ca-puma-06501": ("riverside", "riverside county"),
            "ca-puma-09702": ("sonoma", "sonoma county"),
        }
        ca_county_prefixes = {
            "ca-puma-075": ("san francisco", "san francisco county"),
            "ca-puma-037": ("los angeles", "los angeles county"),
            "ca-puma-073": ("san diego", "san diego county"),
            "ca-puma-059": ("orange county",),
            "ca-puma-085": ("santa clara", "santa clara county"),
            "ca-puma-001": ("alameda", "alameda county"),
            "ca-puma-013": ("contra costa", "contra costa county"),
            "ca-puma-067": ("sacramento", "sacramento county"),
            "ca-puma-041": ("marin", "marin county"),
            "ca-puma-081": ("san mateo", "san mateo county"),
            "ca-puma-083": ("santa barbara", "santa barbara county"),
            "ca-puma-019": ("fresno", "fresno county"),
            "ca-puma-065": ("riverside", "riverside county"),
            "ca-puma-097": ("sonoma", "sonoma county"),
        }
        lvl0_masks = reg_lvls.get(0, {})
        for puma_key, syns in ca_puma_synonyms.items():
            if puma_key in lvl0_masks:
                for syn in syns:
                    _add_alias(syn, 0, lvl0_masks[puma_key])
        for prefix, syns in ca_county_prefixes.items():
            union_mask: np.ndarray | None = None
            for p_k, p_mask in lvl0_masks.items():
                if p_k.startswith(prefix):
                    union_mask = p_mask.copy() if union_mask is None else (union_mask | p_mask)
            if union_mask is not None:
                for syn in syns:
                    _add_alias(syn, 0, union_mask)

        # Level 1 (province / GEO1_VN clusters / state)
        for key, mask in reg_lvls.get(1, {}).items():
            _add_alias(key, 1, mask)
            for sub in key.split(","):
                part = sub.strip()
                _add_alias(part, 1, mask)
                stripped = re.sub(r"^(?:thành phố|tỉnh)\s+", "", part).strip()
                if len(stripped) >= 3:
                    _add_alias(stripped, 1, mask)
            if "hà nội" in key:
                for syn in ("hà nội", "ha noi", "hanoi", "thành phố hà nội", "tp. hà nội", "tp hà nội"):
                    _add_alias(syn, 1, mask)
            if "hồ chí minh" in key:
                for syn in (
                    "hồ chí minh",
                    "tp. hồ chí minh",
                    "tp hồ chí minh",
                    "tp.hcm",
                    "tp hcm",
                    "hcm",
                    "ho chi minh",
                    "ho chi minh city",
                    "hcmc",
                    "saigon",
                    "sài gòn",
                ):
                    _add_alias(syn, 1, mask)
            if "đà nẵng" in key:
                for syn in ("đà nẵng", "da nang", "tp. đà nẵng", "tp đà nẵng"):
                    _add_alias(syn, 1, mask)

        # Level 2 (macro region)
        for key, mask in reg_lvls.get(2, {}).items():
            _add_alias(key, 2, mask)
            base = re.sub(r"\s*\((?:urban|rural)\)\s*$", "", key).strip()
            if base:
                _add_alias(base, 2, mask)
            if "red river delta" in key:
                _add_alias("đồng bằng sông hồng", 2, mask)
            elif "southeast" in key:
                _add_alias("đông nam bộ", 2, mask)
            elif "mekong river delta" in key:
                _add_alias("đồng bằng sông cửu long", 2, mask)
            elif "central highlands" in key:
                _add_alias("tây nguyên", 2, mask)
            elif "north central" in key:
                _add_alias("bắc trung bộ và duyên hải miền trung", 2, mask)
            elif "northern midlands" in key:
                _add_alias("trung du và miền núi phía bắc", 2, mask)
        return aliases

    def _resolve_attr_mask(self, attr: str, val_label: str) -> np.ndarray | None:
        """Resolve an auditor attribute value (EN or VI) onto population row masks."""
        attr_masks = self._value_masks.get(attr, {})
        key = re.sub(r"\s+", " ", str(val_label).strip().lower())
        if not key or key in ("unknown", "locked"):
            return None
        if key in attr_masks:
            return attr_masks[key]

        if attr == "region":
            if key in self._region_aliases:
                return self._region_aliases[key][1]
            # Parse composite labels like "Cầu Giấy, Hà Nội" or "Quận 1, TP. Hồ Chí Minh"
            raw_parts = [re.sub(r"^(?:thành phố|tỉnh)\s+", "", p.strip()) for p in re.split(r"[,()/]+", key)]
            matched_by_lvl: list[tuple[int, np.ndarray]] = []
            for part in raw_parts:
                if len(part) < 3:
                    continue
                if part in self._region_aliases:
                    matched_by_lvl.append(self._region_aliases[part])
                elif part in attr_masks:
                    matched_by_lvl.append((1, attr_masks[part]))
            if not matched_by_lvl:
                # Longest substring hit (e.g. "Ho Chi Minh City central districts")
                for alias_key in sorted(self._region_aliases, key=len, reverse=True):
                    if len(alias_key) >= 5 and alias_key in key:
                        matched_by_lvl.append(self._region_aliases[alias_key])
                        break
            if matched_by_lvl:
                matched_by_lvl.sort(key=lambda item: item[0])
                combined = matched_by_lvl[0][1].copy()
                for _, next_mask in matched_by_lvl[1:]:
                    inter = combined & next_mask
                    if np.any(inter):
                        combined = inter
                return combined
            return None

        if attr == "occupation_industry":
            occp_fine_map: tuple[tuple[str, tuple[str, ...]], ...] = (
                ("occp-1021", ("software", "developer", "programmer", "coder", "web dev", "data scientist")),
                ("occp-1305", ("architect", "architecture", "urban planner", "civil engineer", "mechanical engineer")),
                ("occp-2310", ("school principal", "principal", "teacher", "professor", "lecturer", "tutor")),
                ("occp-3065", ("doctor", "surgeon", "physician", "pharmacist", "therapist", "physiotherapist")),
                ("occp-3255", ("nurse",)),
                ("occp-2001", ("psychologist", "social worker", "counselor")),
                ("occp-4020", ("chef", "cook", "bakery", "barista", "waiter")),
                ("occp-4720", ("cashier", "retail", "shop owner")),
                ("occp-5240", ("receptionist", "secretary", "accountant", "librarian")),
                ("occp-6260", ("carpenter", "construction", "farmer", "fisherman")),
                ("occp-9130", ("driver", "mailman")),
                ("occp-3602", ("care aide",)),
            )
            for occp_code, kws in occp_fine_map:
                if occp_code in attr_masks and any(kw in key for kw in kws):
                    return attr_masks[occp_code]
            isco, ind, emp = classify_occupation_text(key)
            if any(k in key for k in ("công nghệ", "it ", "software", "tech", "phần mềm", "lập trình")):
                isco = "Professionals"
                ind = "Business services and real estate"
                emp = "employed"
            m_isco = attr_masks.get(isco.lower())
            m_ind = attr_masks.get(ind.lower())
            m_emp = attr_masks.get(emp.lower())
            if m_isco is not None and m_ind is not None:
                both = m_isco & m_ind
                if np.any(both):
                    return both
            if m_isco is not None and isco != "Other occupations, unspecified or n.e.c.":
                return m_isco
            if m_ind is not None:
                return m_ind
            if m_emp is not None:
                return m_emp
            return None

        if attr == "education":
            std = classify_education_text(key)
            if std != "unknown" and std in attr_masks:
                return attr_masks[std]
            if any(k in key for k in ("sau đại học", "cao học", "postgrad", "graduate")):
                return attr_masks.get("university_or_higher")
            return None

        if attr == "marital_status":
            c0 = coarsen("marital_status", key, 0).lower()
            if c0 in attr_masks:
                return attr_masks[c0]
            c1 = coarsen("marital_status", key, 1).lower()
            return attr_masks.get(c1)

        if attr == "sex":
            c0 = coarsen("sex", key, 0).lower()
            return attr_masks.get(c0)

        if attr == "age_band" and len(self._age_nums) == len(self.weights):
            m_rng = re.fullmatch(r"(\d{1,3})\s*-\s*(\d{1,3})", key)
            if m_rng:
                lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
                mask = (self._age_nums >= lo) & (self._age_nums <= hi)
                return mask if np.any(mask) else None
            m_dec = re.search(r"\b(\d)0s\b", key)
            if m_dec:
                lo = int(m_dec.group(1)) * 10
                mask = (self._age_nums >= lo) & (self._age_nums <= lo + 9)
                return mask if np.any(mask) else None
            if any(k in key for k in ("millennial", "gen y")):
                mask = (self._age_nums >= 25) & (self._age_nums <= 44)
                return mask if np.any(mask) else None
            if "gen z" in key:
                mask = (self._age_nums >= 18) & (self._age_nums <= 28)
                return mask if np.any(mask) else None
            if re.fullmatch(r"(?:19\d{2}|20[0-2]\d)", key):
                age_est = 2025 - int(key)
                mask = self._age_nums == age_est
                return mask if np.any(mask) else None
            # Numeric exact age absent from finite sample -> explicitly non-matching empty mask
            if re.fullmatch(r"\d{1,3}", key):
                return np.zeros(len(self.weights), dtype=bool)
        return None

    def metrics(self, posterior: np.ndarray) -> LedgerMetrics:
        """Compute posterior min-entropy support ``k_inf = 1/max(p)`` and Rényi-2 ``k_2 = 1/sum(p^2)``.

        By Rényi entropy monotonicity ($1/\\max p_i \\le 1/\\sum p_i^2 \\le N_{\\mathrm{raw}}$),
        ``effective_k`` equals the binding min-entropy bound ``1/max(p)`` while ``k_eff`` logs
        ``k_2 = 1/sum(p^2)`` as an inverse-Simpson diversity diagnostic.
        """
        p = np.asarray(posterior, dtype=np.float64)
        p_sum = float(p.sum())
        if p_sum <= 0:
            return LedgerMetrics(k_eff=0.0, max_indiv_prob=1.0, effective_k=0.0)
        p = p / p_sum
        pos = (p > 0) & (self.weights > 0)
        n_raw = int(np.sum(pos))
        if n_raw == 0:
            return LedgerMetrics(k_eff=0.0, max_indiv_prob=1.0, effective_k=0.0)
        p_pos = p[pos]
        p_pos = p_pos / float(np.sum(p_pos))
        sum_sq = float(np.sum(p_pos * p_pos))
        max_p = float(np.max(p_pos))
        k_2 = (1.0 / sum_sq) if sum_sq > 0 else 0.0
        k_inf = (1.0 / max_p) if max_p > 0 else 0.0
        eff_k = min(k_2, k_inf, float(n_raw))
        return LedgerMetrics(k_eff=k_2, max_indiv_prob=max_p, effective_k=eff_k)

    def compute_likelihood_and_raw(
        self,
        attribute_posteriors: Mapping[str, Mapping[str, float]],
        *,
        temperature: float = 1.0,
        epsilon: float = 0.02,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return ``(smoothed_likelihood, raw_score_product, matched_any_attr)``."""
        n = len(self.weights)
        likelihood = np.ones(n, dtype=np.float64)
        raw_prod = np.ones(n, dtype=np.float64)
        matched_any_attr = False
        temp = max(0.05, float(temperature))
        eps = max(0.0, min(0.99, float(epsilon)))
        # Scale Dirichlet smoothing floor on large census tables so background rows do not swamp rare groups
        eps_eff = min(eps, 0.25 / float(n)) if n > 200 else eps

        for raw_attr, dist in attribute_posteriors.items():
            if not dist:
                continue
            try:
                attr = normalize_attr_name(raw_attr)
            except ValueError:
                continue
            if attr not in self._value_masks:
                continue
            score = np.zeros(n, dtype=np.float64)
            matched_attr = False
            for val_label, prob in dist.items():
                p_val = max(0.0, float(prob))
                if p_val <= 0:
                    continue
                mask = self._resolve_attr_mask(attr, str(val_label))
                if mask is not None:
                    score[mask] += p_val
                    matched_attr = True
            if not matched_attr:
                # Unknown/unmatched label conveys no differential evidence on this population
                continue
            matched_any_attr = True
            max_score = float(np.max(score))
            if max_score > 0:
                norm_score = np.clip(score / max_score, 0.0, 1.0)
                raw_prod *= norm_score
                clipped = np.clip(norm_score, 1e-12, 1.0)
            else:
                # Known numeric/exact QI with zero sample rows in the table -> zero support
                raw_prod *= 0.0
                clipped = np.full(n, 1e-12, dtype=np.float64)
            calibrated = (1.0 - eps_eff) * np.power(clipped, 1.0 / temp) + eps_eff
            likelihood *= calibrated
        return likelihood, raw_prod, matched_any_attr

    def compute_likelihood(
        self,
        attribute_posteriors: Mapping[str, Mapping[str, float]],
        *,
        temperature: float = 1.0,
        epsilon: float = 0.02,
    ) -> np.ndarray:
        """Convert soft auditor attribute distributions into calibrated cell likelihoods."""
        like, _, _ = self.compute_likelihood_and_raw(
            attribute_posteriors,
            temperature=temperature,
            epsilon=epsilon,
        )
        return like


def _encode_array(arr: np.ndarray | None) -> bytes | None:
    if arr is None:
        return None
    return zlib.compress(np.asarray(arr, dtype=np.float64).tobytes(), level=3)


def _decode_array(blob: bytes | None) -> np.ndarray | None:
    if blob is None:
        return None
    raw = zlib.decompress(blob)
    return np.frombuffer(raw, dtype=np.float64).copy()


class BayesianSoftLedger:
    """Thread-safe SQLite-backed Bayesian soft ledger for cumulative privacy auditing."""

    def __init__(
        self,
        census_table: JointMicrodataTable,
        *,
        corpus_table: JointMicrodataTable | None = None,
        db_path: Path | str = ":memory:",
        temperature: float = 1.0,
        epsilon: float = 0.02,
        global_subject_budget: bool = False,
    ) -> None:
        self.census_index = PopulationIndex(census_table)
        self.corpus_index = PopulationIndex(corpus_table) if corpus_table is not None else None
        self.db_path = str(db_path)
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)
        self.global_subject_budget = bool(global_subject_budget)
        self._lock = threading.Lock()

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ledger_states (
                    user_key TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    turn_count INTEGER NOT NULL,
                    census_posterior BLOB NOT NULL,
                    corpus_posterior BLOB,
                    mono_k_eff REAL NOT NULL,
                    mono_max_prob REAL NOT NULL,
                    history_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_key, subject_id)
                )
                """
            )

    def _resolve_user_key(self, user_id: str) -> str:
        return "__global__" if self.global_subject_budget else str(user_id)

    def _initial_state(self, user_key: str, subject_id: str) -> LedgerState:
        census_p = self.census_index.prior.copy()
        corpus_p = self.corpus_index.prior.copy() if self.corpus_index is not None else None
        c_met = self.census_index.metrics(census_p)
        k_eff = c_met.effective_k
        max_p = c_met.max_indiv_prob
        if self.corpus_index is not None and corpus_p is not None:
            corp_met = self.corpus_index.metrics(corpus_p)
            k_eff = min(k_eff, corp_met.effective_k)
            max_p = max(max_p, corp_met.max_indiv_prob)
        return LedgerState(
            user_key=user_key,
            subject_id=str(subject_id),
            turn_count=0,
            census_posterior=census_p,
            corpus_posterior=corpus_p,
            mono_k_eff=k_eff,
            mono_max_prob=max_p,
            history=(),
        )

    def get_state(self, user_id: str, subject_id: str) -> LedgerState:
        """Load persisted ledger state or initialize uniform prior for ``(user_id, subject_id)``."""
        u_key = self._resolve_user_key(user_id)
        s_id = str(subject_id)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT turn_count, census_posterior, corpus_posterior, mono_k_eff, mono_max_prob, history_json
                FROM ledger_states
                WHERE user_key = ? AND subject_id = ?
                """,
                (u_key, s_id),
            ).fetchone()
        if row is None:
            return self._initial_state(u_key, s_id)
        census_p = _decode_array(row[1])
        assert census_p is not None
        corpus_p = _decode_array(row[2])
        history = tuple(json.loads(row[5]))
        return LedgerState(
            user_key=u_key,
            subject_id=s_id,
            turn_count=int(row[0]),
            census_posterior=census_p,
            corpus_posterior=corpus_p,
            mono_k_eff=float(row[3]),
            mono_max_prob=float(row[4]),
            history=history,
        )

    def _evaluate_step(
        self,
        state: LedgerState,
        attribute_posteriors: Mapping[str, Mapping[str, float]],
    ) -> tuple[
        np.ndarray,
        LedgerMetrics,
        np.ndarray | None,
        LedgerMetrics | None,
        float,
        float,
    ]:
        """Compute normalized next posteriors and monotonic effective-k bounds without persisting."""
        like_c, raw_c, matched_c = self.census_index.compute_likelihood_and_raw(
            attribute_posteriors,
            temperature=self.temperature,
            epsilon=self.epsilon,
        )
        next_c = state.census_posterior * like_c
        c_sum = float(next_c.sum())
        next_c = (next_c / c_sum) if c_sum > 0 else state.census_posterior.copy()
        c_met = self.census_index.metrics(next_c)
        if matched_c:
            c_strict_vec = state.census_posterior * raw_c
            if state.turn_count > 0:
                c_max_prior = float(np.max(state.census_posterior))
                c_active = state.census_posterior >= (c_max_prior * 0.05)
                if np.any(c_active):
                    c_strict_vec = c_strict_vec * c_active
            c_strict = self.census_index.metrics(c_strict_vec)
        else:
            c_strict = c_met
        c_eff_k = min(c_met.effective_k, c_strict.effective_k)
        c_max_p = max(c_met.max_indiv_prob, c_strict.max_indiv_prob)

        next_corp: np.ndarray | None = None
        corp_met: LedgerMetrics | None = None
        corp_eff_k = c_eff_k
        corp_max_p = c_max_p
        if self.corpus_index is not None and state.corpus_posterior is not None:
            like_k, raw_k, matched_k = self.corpus_index.compute_likelihood_and_raw(
                attribute_posteriors,
                temperature=self.temperature,
                epsilon=self.epsilon,
            )
            next_corp = state.corpus_posterior * like_k
            k_sum = float(next_corp.sum())
            next_corp = (next_corp / k_sum) if k_sum > 0 else state.corpus_posterior.copy()
            corp_met = self.corpus_index.metrics(next_corp)
            if matched_k:
                k_strict_vec = state.corpus_posterior * raw_k
                if state.turn_count > 0:
                    k_max_prior = float(np.max(state.corpus_posterior))
                    k_active = state.corpus_posterior >= (k_max_prior * 0.05)
                    if np.any(k_active):
                        k_strict_vec = k_strict_vec * k_active
                corp_strict = self.corpus_index.metrics(k_strict_vec)
            else:
                corp_strict = corp_met
            corp_eff_k = min(corp_met.effective_k, corp_strict.effective_k)
            corp_max_p = max(corp_met.max_indiv_prob, corp_strict.max_indiv_prob)

        mono_k = min(state.mono_k_eff, c_eff_k, corp_eff_k)
        mono_max = max(state.mono_max_prob, c_max_p, corp_max_p)
        return next_c, c_met, next_corp, corp_met, mono_k, mono_max

    def preview_update(
        self,
        user_id: str,
        subject_id: str,
        attribute_posteriors: Mapping[str, Mapping[str, float]],
    ) -> UpdatePreview:
        """Compute candidate posterior ``P'_{t+1}`` without persisting to SQLite."""
        state = self.get_state(user_id, subject_id)
        next_c, c_met, next_corp, corp_met, mono_k, mono_max = self._evaluate_step(state, attribute_posteriors)
        return UpdatePreview(
            next_census_posterior=next_c,
            next_corpus_posterior=next_corp,
            census_metrics=c_met,
            corpus_metrics=corp_met,
            mono_k_eff=mono_k,
            mono_max_prob=mono_max,
        )

    def commit_update(
        self,
        user_id: str,
        subject_id: str,
        attribute_posteriors: Mapping[str, Mapping[str, float]],
        *,
        turn_record: Mapping[str, Any] | None = None,
    ) -> LedgerState:
        """Atomically update and persist ``P_{t+1}`` in SQLite."""
        u_key = self._resolve_user_key(user_id)
        s_id = str(subject_id)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT turn_count, census_posterior, corpus_posterior, mono_k_eff, mono_max_prob, history_json
                FROM ledger_states
                WHERE user_key = ? AND subject_id = ?
                """,
                (u_key, s_id),
            ).fetchone()
            if row is None:
                state = self._initial_state(u_key, s_id)
            else:
                c_arr = _decode_array(row[1])
                assert c_arr is not None
                state = LedgerState(
                    user_key=u_key,
                    subject_id=s_id,
                    turn_count=int(row[0]),
                    census_posterior=c_arr,
                    corpus_posterior=_decode_array(row[2]),
                    mono_k_eff=float(row[3]),
                    mono_max_prob=float(row[4]),
                    history=tuple(json.loads(row[5])),
                )

            next_c, _c_met, next_corp, _corp_met, mono_k, mono_max = self._evaluate_step(state, attribute_posteriors)

            next_history = list(state.history)
            if turn_record is not None:
                next_history.append(dict(turn_record))

            next_turn = state.turn_count + 1
            now = datetime.now(UTC).isoformat(timespec="seconds")
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO ledger_states (
                        user_key, subject_id, turn_count, census_posterior, corpus_posterior,
                        mono_k_eff, mono_max_prob, history_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_key, subject_id) DO UPDATE SET
                        turn_count = excluded.turn_count,
                        census_posterior = excluded.census_posterior,
                        corpus_posterior = excluded.corpus_posterior,
                        mono_k_eff = excluded.mono_k_eff,
                        mono_max_prob = excluded.mono_max_prob,
                        history_json = excluded.history_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        u_key,
                        s_id,
                        next_turn,
                        _encode_array(next_c),
                        _encode_array(next_corp),
                        mono_k,
                        mono_max,
                        json.dumps(next_history, ensure_ascii=False),
                        now,
                    ),
                )

            return LedgerState(
                user_key=u_key,
                subject_id=s_id,
                turn_count=next_turn,
                census_posterior=next_c,
                corpus_posterior=next_corp,
                mono_k_eff=mono_k,
                mono_max_prob=mono_max,
                history=tuple(next_history),
            )

    def reset(self) -> None:
        """Clear all ledger states in SQLite."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM ledger_states")

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()
