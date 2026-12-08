"""Contracts for per-box truffle shipping orders (按箱发运单).

The box shipment subsystem sits on top of the existing procurement pipeline
(lexer -> multi-path recall -> compliance gate -> aroma IPS ranker) and turns
the aroma ranking together with each lot's physical box weights into a
box-level loading plan.  Every gram recorded on a shipping order is derived
from the boxes' actual weighed packing weights (never from nominal box sizes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Enumerations and stable reason/decision codes
# ---------------------------------------------------------------------------


class BoxPackingMode(str, Enum):
    """How a physical box is handled on the loading dock."""

    WHOLE_BOX = "WHOLE_BOX"  # 整箱装车：封箱原样发运，不拆包分装
    BROKEN_BOX = "BROKEN_BOX"  # 拆箱分装：打开一箱，只取部分克重凑单


class ShipmentDecision(str, Enum):
    """System decision for a shipment order."""

    WHOLE_MATCH = "WHOLE_MATCH"
    """A whole-box subset matches the kitchen target inside the tolerance."""

    BREAK_TO_FIT = "BREAK_TO_FIT"
    """Whole boxes cannot match closely enough; one box is broken to close the residual."""

    WHOLE_BEST_EFFORT = "WHOLE_BEST_EFFORT"
    """Breaking is disabled; ship the closest whole-box combination."""

    SHORTFALL = "SHORTFALL"
    """Even consuming every available box cannot reach the requested grams."""


class ShipmentFulfillment(str, Enum):
    """Fulfillment outcome of a box shipment order."""

    FULFILLED = "FULFILLED"
    BEST_EFFORT = "BEST_EFFORT"
    SHORTFALL = "SHORTFALL"


class ShipmentReasonCode(str, Enum):
    """Stable machine-readable reason codes attached to lines and slips."""

    WHOLE_SUBSET_MATCH = "WHOLE_SUBSET_MATCH"
    WHOLE_RANK_FILL = "WHOLE_RANK_FILL"
    BREAK_CROSSING_BOX = "BREAK_CROSSING_BOX"
    WHOLE_ONLY_BEST = "WHOLE_ONLY_BEST"
    INVENTORY_EXHAUSTED = "INVENTORY_EXHAUSTED"
    POST_RANK_OVER_TEMP = "COLD_CHAIN_OVER_TEMP"
    PRE_GATE_BLOCK = "PRE_GATE_BLOCK"


# ---------------------------------------------------------------------------
# Input value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoxUnit:
    """A physical truffle box described by its nominal spec and actual weight.

    ``actual_grams`` is the box's real weighed content (克) at packing time;
    mixed box specifications therefore never rely on ``nominal_grams`` for
    the grams recorded on the shipping order.
    """

    box_id: str
    lot_id: str
    nominal_grams: int
    actual_grams: int
    packed_utc: str = ""


@dataclass(frozen=True)
class LotRankRef:
    """A lot in aroma-rank order produced by ``aroma_ips_ranker``."""

    lot_id: str
    rank_position: int
    transit_temp_c: float | None = None
    species: str = ""
    origin_region: str = ""
    grade_tier: str = ""
    aroma_score: float = 0.0


@dataclass(frozen=True)
class PreBlockedLot:
    """A lot already blocked by the upstream compliance gate before ranking."""

    lot_id: str
    reason_code: str
    detail: str = ""


@dataclass(frozen=True)
class BoxPackingPolicy:
    """Packing decision parameters.

    - ``allow_break_box``: when False the dock may only load sealed whole
      boxes (整箱发), even if the target grams cannot be matched exactly.
    - ``whole_match_tolerance_grams``: an all-whole-box combination whose
      absolute deviation from the target is <= this value is accepted as a
      whole-box shipment; the system does not open a box.
    - ``max_whole_overfill_grams``: optional cap on how far a whole-box
      candidate may overshoot the target during subset search.
    """

    requested_grams: int
    allow_break_box: bool = True
    whole_match_tolerance_grams: int = 0
    max_whole_overfill_grams: int | None = None


@dataclass(frozen=True)
class BoxShipmentRequest:
    """Request to produce one per-box shipping order for a chef order."""

    request_id: str
    requested_grams: int
    ranked_lots: tuple[LotRankRef, ...]
    config_hash: str = ""
    chef_id: str = "CHEF-DEFAULT"
    max_temp_c: float = 4.0
    """Post-rank cold-chain re-check threshold (strictly greater blocks)."""

    temperatures: dict[str, float | None] = field(default_factory=dict)
    """Fresh post-rank probe readings keyed by lot_id; override catalog temps."""

    boxes: tuple[BoxUnit, ...] = ()
    """Optional per-request physical box manifest; registered into the store.

    Callers that own the inventory store normally seed it once and leave this
    empty; passing boxes here is a convenience for one-off/stateless callers.
    """

    allow_break_box: bool = True
    whole_match_tolerance_grams: int = 0
    max_whole_overfill_grams: int | None = None
    pre_blocked_lots: tuple[PreBlockedLot, ...] = ()
    record_ledger_slips: bool = True
    shipment_id: str | None = None


# ---------------------------------------------------------------------------
# Output value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShipmentBoxLine:
    """One box-level line on the shipping order.

    Gram accounting always uses actual weights:

    * whole box: ``shipped_grams == box_actual_grams`` and
      ``box_remaining_grams == 0``;
    * broken box: ``shipped_grams`` is the portion taken out for this order,
      ``box_remaining_grams == box_actual_grams - shipped_grams``.
    """

    box_id: str
    lot_id: str
    rank_position: int
    packing_mode: str
    reason_code: str
    nominal_grams: int
    box_actual_grams: int
    shipped_grams: int
    box_remaining_grams: int
    decision_reason: str = ""


@dataclass(frozen=True)
class ShipmentLotSummary:
    """Per-lot totals on the shipping order, recorded at actual packed grams."""

    lot_id: str
    rank_position: int
    whole_boxes: int
    broken_boxes: int
    shipped_grams: int
    deducted_grams: int
    box_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExcludedLot:
    """A ranked lot removed after ranking because of a fresh compliance failure."""

    lot_id: str
    rank_position: int | None
    reason_code: str
    observed_temp_c: float | None
    max_temp_c: float
    detail: str = ""


@dataclass(frozen=True)
class BoxShipmentOrder:
    """The per-box shipping order (按箱发运单) with box lines and gram totals."""

    shipment_id: str
    request_id: str
    chef_id: str
    config_hash: str
    recorded_utc: str
    requested_grams: int
    shipped_grams: int
    whole_box_count: int
    broken_box_count: int
    packing_decision: str
    fulfillment_status: str
    whole_match_tolerance_grams: int
    deviation_grams: int
    shortfall_grams: int
    overfill_grams: int
    lines: tuple[ShipmentBoxLine, ...]
    lot_summaries: tuple[ShipmentLotSummary, ...]
    excluded_lots: tuple[ExcludedLot, ...]
    pre_blocked_lots: tuple[PreBlockedLot, ...]
    dispatch_slip_ids: tuple[str, ...]
    chain_valid: bool
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PackingPlan:
    """Pure packing result produced by the planner before inventory commit."""

    decision: str
    fulfillment_status: str
    lines: tuple[ShipmentBoxLine, ...]
    requested_grams: int
    shipped_grams: int
    deviation_grams: int
    shortfall_grams: int
    overfill_grams: int
    tolerance_grams: int


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class BoxShipmentError(RuntimeError):
    """Base class for box shipment workflow failures."""

    code = "BOX_SHIPMENT_ERROR"


class BoxShipmentRequestError(BoxShipmentError):
    """Invalid shipment request (e.g. non-positive target grams)."""

    code = "BOX_SHIPMENT_REQUEST_INVALID"


class LedgerChainIntegrityError(BoxShipmentError):
    """Raised when the dispatch hash chain is out of order, forked, or tampered.

    The shipment workflow checks the chain before any inventory mutation, so
    when this error is raised no stock is deducted and no new order is placed.
    """

    code = "LEDGER_CHAIN_BROKEN"

    def __init__(self, detail: str, broken_slip_ids: tuple[str, ...] = ()) -> None:
        self.broken_slip_ids = tuple(broken_slip_ids)
        super().__init__(f"Ledger chain integrity check failed: {detail}")


class InventoryOverdraftError(BoxShipmentError):
    """Raised when a concurrent commit would drive a lot/box balance negative."""

    code = "INVENTORY_OVERDRAFT"
