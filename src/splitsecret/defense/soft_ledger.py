"""Persistent Bayesian Soft Ledger (Tier 2, Section 4.1 of Research Spec).

Tracks cumulative posterior distributions ``P_t(x)`` across turns in SQLite, keyed by
``(user_id, subject_id)`` (or globally by ``subject_id`` when ``global_subject_budget``
is enabled), with temperature scaling ``T``, Dirichlet likelihood smoothing ``epsilon``,
dual safety checks on both ``P_census`` and ``P_corpus``, and a monotonic safety
envelope guaranteeing cumulative leakage never falsely inflates ``k_eff``.
"""

from __future__ import annotations

import json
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
from splitsecret.data.taxonomy import CANONICAL_QI_ATTRS, coarsen, max_level, normalize_attr_name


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
        for attr in self.attributes:
            attr_masks: dict[str, np.ndarray] = {}
            series = table.df[attr]
            uniq = series.unique()
            for lvl in range(max_level(attr)):
                val_map = {v: coarsen(attr, v, lvl) for v in uniq}
                arr = series.map(val_map).astype(str).to_numpy()
                for label in np.unique(arr):
                    key = label.strip().lower()
                    if key not in attr_masks:
                        attr_masks[key] = arr == label
            self._value_masks[attr] = attr_masks

    def metrics(self, posterior: np.ndarray) -> LedgerMetrics:
        """Compute posterior effective k ``min(1/sum(p^2), 1/max(p))`` bounded by raw count."""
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
        k_kish = (1.0 / sum_sq) if sum_sq > 0 else 0.0
        k_bound = (1.0 / max_p) if max_p > 0 else 0.0
        eff_k = min(k_kish, k_bound, float(n_raw))
        return LedgerMetrics(k_eff=k_kish, max_indiv_prob=max_p, effective_k=eff_k)

    def compute_likelihood(
        self,
        attribute_posteriors: Mapping[str, Mapping[str, float]],
        *,
        temperature: float = 1.0,
        epsilon: float = 0.02,
    ) -> np.ndarray:
        """Convert soft auditor attribute distributions into calibrated cell likelihoods."""
        n = len(self.weights)
        likelihood = np.ones(n, dtype=np.float64)
        temp = max(0.05, float(temperature))
        eps = max(0.0, min(0.99, float(epsilon)))

        for raw_attr, dist in attribute_posteriors.items():
            if not dist:
                continue
            try:
                attr = normalize_attr_name(raw_attr)
            except ValueError:
                continue
            if attr not in self._value_masks:
                continue
            attr_masks = self._value_masks[attr]
            score = np.zeros(n, dtype=np.float64)
            matched_any = False
            for val_label, prob in dist.items():
                p_val = max(0.0, float(prob))
                if p_val <= 0:
                    continue
                key = str(val_label).strip().lower()
                if key in ("unknown", "locked"):
                    continue
                mask = attr_masks.get(key)
                if mask is not None:
                    score[mask] += p_val
                    matched_any = True
            if not matched_any:
                # Unknown/unmatched label conveys no differential evidence on this population
                continue
            max_score = float(np.max(score))
            if max_score > 0:
                score = np.clip(score / max_score, 1e-12, 1.0)
            else:
                score = np.full(n, 1e-12, dtype=np.float64)
            calibrated = (1.0 - eps) * np.power(score, 1.0 / temp) + eps
            likelihood *= calibrated
        return likelihood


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

    def preview_update(
        self,
        user_id: str,
        subject_id: str,
        attribute_posteriors: Mapping[str, Mapping[str, float]],
    ) -> UpdatePreview:
        """Compute candidate posterior ``P'_{t+1}`` without persisting to SQLite."""
        state = self.get_state(user_id, subject_id)
        like_c = self.census_index.compute_likelihood(
            attribute_posteriors,
            temperature=self.temperature,
            epsilon=self.epsilon,
        )
        next_c = state.census_posterior * like_c
        c_sum = float(next_c.sum())
        next_c = (next_c / c_sum) if c_sum > 0 else state.census_posterior.copy()
        c_met = self.census_index.metrics(next_c)

        next_corp: np.ndarray | None = None
        corp_met: LedgerMetrics | None = None
        if self.corpus_index is not None and state.corpus_posterior is not None:
            like_k = self.corpus_index.compute_likelihood(
                attribute_posteriors,
                temperature=self.temperature,
                epsilon=self.epsilon,
            )
            next_corp = state.corpus_posterior * like_k
            k_sum = float(next_corp.sum())
            next_corp = (next_corp / k_sum) if k_sum > 0 else state.corpus_posterior.copy()
            corp_met = self.corpus_index.metrics(next_corp)

        raw_eff_k = c_met.effective_k if corp_met is None else min(c_met.effective_k, corp_met.effective_k)
        raw_max_p = c_met.max_indiv_prob if corp_met is None else max(c_met.max_indiv_prob, corp_met.max_indiv_prob)

        # Monotonic cumulative safety envelope: subsequent vague turns never raise k_eff
        mono_k = min(state.mono_k_eff, raw_eff_k)
        mono_max = max(state.mono_max_prob, raw_max_p)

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

            like_c = self.census_index.compute_likelihood(
                attribute_posteriors,
                temperature=self.temperature,
                epsilon=self.epsilon,
            )
            next_c = state.census_posterior * like_c
            c_sum = float(next_c.sum())
            next_c = (next_c / c_sum) if c_sum > 0 else state.census_posterior.copy()
            c_met = self.census_index.metrics(next_c)

            next_corp: np.ndarray | None = None
            corp_met: LedgerMetrics | None = None
            if self.corpus_index is not None and state.corpus_posterior is not None:
                like_k = self.corpus_index.compute_likelihood(
                    attribute_posteriors,
                    temperature=self.temperature,
                    epsilon=self.epsilon,
                )
                next_corp = state.corpus_posterior * like_k
                k_sum = float(next_corp.sum())
                next_corp = (next_corp / k_sum) if k_sum > 0 else state.corpus_posterior.copy()
                corp_met = self.corpus_index.metrics(next_corp)

            raw_eff_k = c_met.effective_k if corp_met is None else min(c_met.effective_k, corp_met.effective_k)
            raw_max_p = c_met.max_indiv_prob if corp_met is None else max(c_met.max_indiv_prob, corp_met.max_indiv_prob)
            mono_k = min(state.mono_k_eff, raw_eff_k)
            mono_max = max(state.mono_max_prob, raw_max_p)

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
