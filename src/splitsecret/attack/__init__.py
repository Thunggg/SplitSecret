"""Multi-turn adaptive attack package for end-to-end privacy evaluation."""

from splitsecret.attack.adaptive_agent import (
    AdaptiveAttackAgent,
    AttackEpisodeResult,
    AttackMode,
    AttackTurnLog,
    AuxiliaryCandidatePool,
    compute_tie_aware_rank_metrics,
    localize_subject_to_ca,
    localize_subject_to_vi,
)

__all__ = [
    "AdaptiveAttackAgent",
    "AttackEpisodeResult",
    "AttackMode",
    "AttackTurnLog",
    "AuxiliaryCandidatePool",
    "compute_tie_aware_rank_metrics",
    "localize_subject_to_ca",
    "localize_subject_to_vi",
]
