"""Contracts for conservation-exact Decimal quota allocation across truffle lots."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LotSupplyBucket:
    """Single compliant lot supply capacity and ranking weight."""

    lot_id: str
    origin_region: str
    grade_tier: str
    available_grams: int
    box_grams: int
    score_weight: float
    priority_rank: int = 1


@dataclass(frozen=True)
class QuotaAllocationRequest:
    """Procurement quota request either in integer grams or insulated boxes."""

    request_id: str
    target_total_units: int
    unit_mode: str = "grams"  # "grams" or "boxes"
    buckets: tuple[LotSupplyBucket, ...] = ()


@dataclass(frozen=True)
class LotQuotaAllocation:
    """Allocated quota units and derived gram/box counts for a single lot."""

    lot_id: str
    origin_region: str
    grade_tier: str
    allocated_units: int
    allocated_grams: int
    allocated_boxes: int
    capacity_units: int
    exact_share: str
    remainder_applied: bool


@dataclass(frozen=True)
class QuotaDivisionReceipt:
    """Conservation-verified allocation receipt."""

    request_id: str
    unit_mode: str
    requested_units: int
    effective_target_units: int
    total_allocated_units: int
    total_allocated_grams: int
    total_allocated_boxes: int
    conservation_ok: bool
    shortfall_units: int
    allocations: tuple[LotQuotaAllocation, ...] = field(default_factory=tuple)
