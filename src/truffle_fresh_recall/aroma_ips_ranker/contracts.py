"""Contracts for IPS-debiased and batch-invariant truffle lot ranking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RankCandidate:
    """Single compliant truffle lot candidate prepared for IPS-debiased ranking."""

    lot_id: str
    base_logit: float
    rrf_score: float
    propensity: float
    aroma_readings: tuple[float, ...] = ()
    reading_mask: tuple[bool, ...] = ()
    freshness_hours: float = 12.0


@dataclass(frozen=True)
class RankingBatchRequest:
    """Batch ranking parameters bound to an active policy config_hash."""

    request_id: str
    config_hash: str
    candidates: tuple[RankCandidate, ...]
    min_propensity: float = 0.05
    cap_weight: float = 10.0
    temperature: float = 1.0


@dataclass(frozen=True)
class RankedTruffleLot:
    """Ranked lot output with IPS weight, batch-invariant utility, and calibrated probability."""

    lot_id: str
    rank_position: int
    ips_weight: float
    raw_utility: float
    ips_weighted_utility: float
    calibrated_prob: float
    masked_aroma_mean: float
    from_cache: bool = False


@dataclass(frozen=True)
class RankingBatchResult:
    """Ranked batch response with LogSumExp partition value and cache metadata."""

    request_id: str
    config_hash: str
    log_partition: float
    ranked_lots: tuple[RankedTruffleLot, ...] = field(default_factory=tuple)
    empty_batch: bool = False
