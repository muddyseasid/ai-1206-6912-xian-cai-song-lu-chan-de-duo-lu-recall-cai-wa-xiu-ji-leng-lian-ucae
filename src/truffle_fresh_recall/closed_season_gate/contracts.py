"""Contracts for closed-season foraging and cold-chain thermal compliance arbitration."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class GateDecisionStatus(str, Enum):
    """Priority-ordered compliance arbitration outcomes."""

    CLOSED_SEASON_BAN = "CLOSED_SEASON_BAN"
    COLD_CHAIN_OVER_TEMP = "COLD_CHAIN_OVER_TEMP"
    SENSOR_TELEMETRY_MISSING = "SENSOR_TELEMETRY_MISSING"
    PASS_DIRECT_FORAGE = "PASS_DIRECT_FORAGE"


RULE_PRIORITY_MAP: dict[GateDecisionStatus, int] = {
    GateDecisionStatus.CLOSED_SEASON_BAN: 100,
    GateDecisionStatus.COLD_CHAIN_OVER_TEMP: 80,
    GateDecisionStatus.SENSOR_TELEMETRY_MISSING: 60,
    GateDecisionStatus.PASS_DIRECT_FORAGE: 0,
}


@dataclass(frozen=True)
class SeasonBanWindow:
    """Regional species harvest closure interval using half-open [ban_start_utc, ban_end_utc)."""

    rule_id: str
    region: str
    species: str
    ban_start_utc: str
    ban_end_utc: str
    authority: str = ""


@dataclass(frozen=True)
class ColdChainPolicy:
    """Active compliance ruleset bound to a specific policy edition and config_hash."""

    version: int
    config_hash: str
    max_cold_temp_c: float = 4.0
    require_telemetry: bool = True
    season_bans: tuple[SeasonBanWindow, ...] = ()


@dataclass(frozen=True)
class LotComplianceInput:
    """Single lot telemetry and origin payload evaluated against the active policy."""

    lot_id: str
    species: str
    origin_region: str
    check_utc: str
    transit_temp_c: float | None
    max_allowed_temp_c: float | None = None


@dataclass(frozen=True)
class RuleConflictDetail:
    """Individual rule match retained during deterministic priority arbitration."""

    rule_id: str
    status: GateDecisionStatus
    priority: int
    detail: str


@dataclass(frozen=True)
class GateVerdict:
    """Arbitrated compliance decision for a truffle lot."""

    lot_id: str
    allowed: bool
    primary_status: GateDecisionStatus
    primary_priority: int
    reason_code: str
    config_hash: str
    matched_rules: tuple[RuleConflictDetail, ...] = field(default_factory=tuple)
    from_cache: bool = False
