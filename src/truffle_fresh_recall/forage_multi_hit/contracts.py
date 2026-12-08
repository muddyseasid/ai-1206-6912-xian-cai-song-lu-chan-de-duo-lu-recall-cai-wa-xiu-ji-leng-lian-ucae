"""Contracts for three-path heterogeneous truffle lot retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TruffleLotFeature:
    """Candidate direct-forage truffle lot indexed across lexical, aroma, and CF views."""

    lot_id: str
    species: str
    origin_region: str
    terroir_tags: tuple[str, ...]
    grade_tier: str
    available_grams: int
    box_grams: int
    harvest_utc: str
    transit_temp_c: float | None
    propensity: float
    base_logit: float
    aroma_vector: tuple[float, ...]
    chef_affinity: float = 0.5


@dataclass(frozen=True)
class MultiHitRecallRequest:
    """Query specification for three-path recall over candidate truffle lots."""

    request_id: str
    chef_id: str
    search_terms: tuple[str, ...]
    species_code: str = "any"
    origin_regions: tuple[str, ...] = ()
    desired_aroma: tuple[float, ...] = ()
    top_k: int = 10
    rrf_k: int = 60
    channel_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    channel_multipliers: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class ChannelContribution:
    """Per-channel raw score, standardized z-score, and rank position for a lot."""

    channel: str
    raw_score: float
    z_score: float
    rank: int
    rrf_contribution: float


@dataclass(frozen=True)
class RecallHit:
    """Single recalled lot fused across BM25, aroma cosine, and chef repeat-order CF."""

    lot_id: str
    species: str
    origin_region: str
    grade_tier: str
    rrf_score: float
    z_fusion_score: float
    final_rank: int
    contributions: tuple[ChannelContribution, ...]


@dataclass(frozen=True)
class MultiHitRecallResult:
    """Fused multi-path recall output with channel diagnostics."""

    request_id: str
    total_candidates: int
    rrf_k: int
    hits: tuple[RecallHit, ...] = field(default_factory=tuple)
    empty_corpus: bool = False
