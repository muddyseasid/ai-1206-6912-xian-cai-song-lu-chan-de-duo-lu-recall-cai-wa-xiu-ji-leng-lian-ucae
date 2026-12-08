"""Contracts for truffle direct-forage release and quarantine intercept audit ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DispatchSlip:
    """Immutable tamper-evident receipt for a lot release or compliance block."""

    slip_id: str
    request_id: str
    lot_id: str
    decision: str  # "RELEASE" or "INTERCEPT"
    reason_code: str
    allocated_grams: int
    allocated_boxes: int
    config_hash: str
    prev_digest: str
    entry_digest: str
    recorded_utc: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DispatchSummary:
    """Aggregated ledger summary bound to an active policy config_hash."""

    config_hash: str
    total_slips: int
    release_count: int
    intercept_count: int
    total_released_grams: int
    total_released_boxes: int
    reason_breakdown: dict[str, int]
    from_cache: bool = False


@dataclass(frozen=True)
class LedgerVerificationResult:
    """Result of full SHA-256 hash-chain integrity verification."""

    valid: bool
    checked_slips: int
    broken_slip_ids: tuple[str, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class DispatchExportReceipt:
    """Atomic JSON export confirmation."""

    output_path: str
    slip_count: int
    payload_sha256: str
    chain_valid: bool
    exported_utc: str
