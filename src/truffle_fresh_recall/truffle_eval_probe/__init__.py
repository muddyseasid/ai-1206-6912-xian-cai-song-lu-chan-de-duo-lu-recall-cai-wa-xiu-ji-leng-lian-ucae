"""Offline Recall@K, NDCG@K, MRR, and ban-intercept probe with empty-bucket safety."""

from .contracts import (
    EvalBucketStatus,
    EvalProbeReport,
    EvalQueryBreakdown,
    EvalQueryCase,
)
from .service import TruffleEvalProbeService

__all__ = [
    "EvalBucketStatus",
    "EvalProbeReport",
    "EvalQueryBreakdown",
    "EvalQueryCase",
    "TruffleEvalProbeService",
]
