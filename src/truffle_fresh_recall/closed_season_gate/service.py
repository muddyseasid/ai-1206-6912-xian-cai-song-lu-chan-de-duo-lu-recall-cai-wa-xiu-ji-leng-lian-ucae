"""Priority-arbitrated closed-season and cold-chain thermal gate with config-bound cache."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from .contracts import (
    RULE_PRIORITY_MAP,
    ColdChainPolicy,
    GateDecisionStatus,
    GateVerdict,
    LotComplianceInput,
    RuleConflictDetail,
    SeasonBanWindow,
)


class ClosedSeasonGateService:
    """Evaluates truffle lots under fixed priority: CLOSED_SEASON_BAN > COLD_CHAIN_OVER_TEMP > PASS."""

    def __init__(self) -> None:
        self._decision_cache: dict[tuple[str, str, str, str, str, float | None, float], GateVerdict] = {}
        self._active_config_hash: str = ""
        self._invalidation_count: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    @staticmethod
    def _parse_utc(ts_text: str) -> datetime:
        cleaned = ts_text.strip()
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @classmethod
    def in_half_open_window(cls, check_utc: str, window: SeasonBanWindow) -> bool:
        """Check strict half-open membership: ban_start_utc <= check_utc < ban_end_utc."""
        ts = cls._parse_utc(check_utc)
        start = cls._parse_utc(window.ban_start_utc)
        end = cls._parse_utc(window.ban_end_utc)
        return start <= ts < end

    def invalidate_cache(self, new_config_hash: str, reason: str = "policy_update") -> int:
        """Clear cached verdicts whenever upstream season/cold-chain policy changes."""
        cleared = len(self._decision_cache)
        self._decision_cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return cleared

    def cache_stats(self) -> dict[str, int | str]:
        """Expose cache telemetry for verification and operational diagnostics."""
        return {
            "active_config_hash": self._active_config_hash,
            "entries": len(self._decision_cache),
            "invalidation_count": self._invalidation_count,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    def _collect_matches(
        self,
        item: LotComplianceInput,
        policy: ColdChainPolicy,
    ) -> list[RuleConflictDetail]:
        matches: list[RuleConflictDetail] = []
        effective_temp_limit = (
            min(policy.max_cold_temp_c, item.max_allowed_temp_c)
            if item.max_allowed_temp_c is not None
            else policy.max_cold_temp_c
        )

        # Evaluate all seasonal bans independently of list order.
        for window in policy.season_bans:
            region_match = window.region == "*" or window.region == item.origin_region
            species_match = window.species == "*" or window.species == item.species
            if region_match and species_match and self.in_half_open_window(item.check_utc, window):
                matches.append(
                    RuleConflictDetail(
                        rule_id=window.rule_id,
                        status=GateDecisionStatus.CLOSED_SEASON_BAN,
                        priority=RULE_PRIORITY_MAP[GateDecisionStatus.CLOSED_SEASON_BAN],
                        detail=(
                            f"Harvest/order UTC {item.check_utc} falls inside closed season "
                            f"[{window.ban_start_utc}, {window.ban_end_utc}) for {item.origin_region}/{item.species}"
                        ),
                    )
                )

        if item.transit_temp_c is None or not math.isfinite(item.transit_temp_c):
            if policy.require_telemetry:
                matches.append(
                    RuleConflictDetail(
                        rule_id="COLD-SENSOR-TELEMETRY",
                        status=GateDecisionStatus.SENSOR_TELEMETRY_MISSING,
                        priority=RULE_PRIORITY_MAP[GateDecisionStatus.SENSOR_TELEMETRY_MISSING],
                        detail="Cold-chain temperature probe telemetry is missing or non-finite.",
                    )
                )
        elif item.transit_temp_c > effective_temp_limit:
            matches.append(
                RuleConflictDetail(
                    rule_id="COLD-CHAIN-THERMAL-LIMIT",
                    status=GateDecisionStatus.COLD_CHAIN_OVER_TEMP,
                    priority=RULE_PRIORITY_MAP[GateDecisionStatus.COLD_CHAIN_OVER_TEMP],
                    detail=(
                        f"Transit temperature {item.transit_temp_c:.2f}C exceeds cold-chain threshold "
                        f"{effective_temp_limit:.2f}C"
                    ),
                )
            )

        if not matches:
            matches.append(
                RuleConflictDetail(
                    rule_id="DIRECT-FORAGE-CLEAR",
                    status=GateDecisionStatus.PASS_DIRECT_FORAGE,
                    priority=RULE_PRIORITY_MAP[GateDecisionStatus.PASS_DIRECT_FORAGE],
                    detail=f"In-season and cold-chain compliant (<= {effective_temp_limit:.2f}C).",
                )
            )

        # Deterministic sorting ensures rule input shuffling never alters arbitration outcome.
        matches.sort(key=lambda m: (-m.priority, m.rule_id))
        return matches

    def evaluate_lot(self, item: LotComplianceInput, policy: ColdChainPolicy) -> GateVerdict:
        """Arbitrate compliance for a single truffle lot with config_hash-bound memoization."""
        if self._active_config_hash and self._active_config_hash != policy.config_hash:
            self.invalidate_cache(policy.config_hash, reason="config_hash_mismatch")
        elif not self._active_config_hash:
            self._active_config_hash = policy.config_hash

        effective_limit = (
            min(policy.max_cold_temp_c, item.max_allowed_temp_c)
            if item.max_allowed_temp_c is not None
            else policy.max_cold_temp_c
        )
        temp_key = None if item.transit_temp_c is None or not math.isfinite(item.transit_temp_c) else round(item.transit_temp_c, 4)
        cache_key = (
            policy.config_hash,
            item.lot_id,
            item.species,
            item.origin_region,
            item.check_utc,
            temp_key,
            round(effective_limit, 4),
        )
        cached = self._decision_cache.get(cache_key)
        if cached is not None:
            self._cache_hits += 1
            return GateVerdict(
                lot_id=cached.lot_id,
                allowed=cached.allowed,
                primary_status=cached.primary_status,
                primary_priority=cached.primary_priority,
                reason_code=cached.reason_code,
                config_hash=cached.config_hash,
                matched_rules=cached.matched_rules,
                from_cache=True,
            )

        self._cache_misses += 1
        matches = self._collect_matches(item, policy)
        primary = matches[0]
        allowed = primary.status == GateDecisionStatus.PASS_DIRECT_FORAGE
        verdict = GateVerdict(
            lot_id=item.lot_id,
            allowed=allowed,
            primary_status=primary.status,
            primary_priority=primary.priority,
            reason_code=primary.status.value,
            config_hash=policy.config_hash,
            matched_rules=tuple(matches),
            from_cache=False,
        )
        self._decision_cache[cache_key] = verdict
        return verdict

    def evaluate_batch(
        self,
        items: list[LotComplianceInput] | tuple[LotComplianceInput, ...],
        policy: ColdChainPolicy,
    ) -> tuple[list[GateVerdict], list[GateVerdict]]:
        """Partition evaluated lots into compliant direct-forage lots and intercepted blocks."""
        compliant: list[GateVerdict] = []
        blocked: list[GateVerdict] = []
        for item in items:
            verdict = self.evaluate_lot(item, policy)
            if verdict.allowed:
                compliant.append(verdict)
            else:
                blocked.append(verdict)
        return compliant, blocked
