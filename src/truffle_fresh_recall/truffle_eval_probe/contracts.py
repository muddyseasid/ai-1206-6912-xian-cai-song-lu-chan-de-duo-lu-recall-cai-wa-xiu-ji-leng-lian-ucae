"""Contracts for truffle recall and compliance intercept offline evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EvalBucketStatus(str, Enum):
    """Explicit classification of degenerate evaluation query buckets."""

    OK = "OK"
    EMPTY_PREDICTIONS = "EMPTY_PREDICTIONS"
    EMPTY_RELEVANT_SET = "EMPTY_RELEVANT_SET"
    ALL_NEGATIVE_BUCKET = "ALL_NEGATIVE_BUCKET"


@dataclass(frozen=True)
class EvalQueryCase:
    """Single offline evaluation query with ground-truth relevant and banned lot sets."""

    query_id: str
    predicted_lot_ids: tuple[str, ...]
    relevant_lot_ids: tuple[str, ...]
    banned_lot_ids: tuple[str, ...] = ()
    intercepted_lot_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalQueryBreakdown:
    """Per-query metric record with explicit zero-division safety status codes."""

    query_id: str
    status: EvalBucketStatus
    ban_status: str
    recall_at_k: float
    ndcg_at_k: float
    mrr: float
    ban_intercept_rate: float
    hit_count: int
    relevant_count: int
    banned_count: int


@dataclass(frozen=True)
class EvalProbeReport:
    """Aggregated offline evaluation metrics across all query cases."""

    top_k: int
    total_queries: int
    valid_retrieval_queries: int
    valid_ban_queries: int
    empty_predictions_count: int
    empty_relevant_count: int
    all_negative_count: int
    no_banned_lots_count: int
    macro_recall_at_k: float
    macro_ndcg_at_k: float
    macro_mrr: float
    macro_ban_intercept_rate: float
    micro_ban_intercept_rate: float
    breakdowns: tuple[EvalQueryBreakdown, ...] = field(default_factory=tuple)
