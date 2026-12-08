"""Unit tests for closed_season_gate priority arbitration and cache invalidation."""

from __future__ import annotations

import unittest

from truffle_fresh_recall.closed_season_gate import (
    ClosedSeasonGateService,
    ColdChainPolicy,
    GateDecisionStatus,
    LotComplianceInput,
    SeasonBanWindow,
)


def _base_bans() -> tuple[SeasonBanWindow, ...]:
    return (
        SeasonBanWindow(
            rule_id="BAN-ALBA-SPRING",
            region="piedmont_alba",
            species="tuber_magnatum",
            ban_start_utc="2026-02-01T00:00:00Z",
            ban_end_utc="2026-09-20T00:00:00Z",
        ),
        SeasonBanWindow(
            rule_id="BAN-PERIGORD-SPRING",
            region="perigord",
            species="tuber_melanosporum",
            ban_start_utc="2026-03-16T00:00:00Z",
            ban_end_utc="2026-11-15T00:00:00Z",
        ),
    )


class TestClosedSeasonGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = ClosedSeasonGateService()

    def test_rule_order_independent_priority_arbitration(self) -> None:
        bans = _base_bans()
        policy_forward = ColdChainPolicy(
            version=1,
            config_hash="hash-v1",
            max_cold_temp_c=4.0,
            require_telemetry=True,
            season_bans=bans,
        )
        policy_reversed = ColdChainPolicy(
            version=1,
            config_hash="hash-v1-rev",
            max_cold_temp_c=4.0,
            require_telemetry=True,
            season_bans=tuple(reversed(bans)),
        )
        # Dual collision: inside closed season AND cold-chain over-temp 6.8C > 4.0C
        lot = LotComplianceInput(
            lot_id="LOT-DUAL-COLLISION",
            species="tuber_magnatum",
            origin_region="piedmont_alba",
            check_utc="2026-05-18T08:00:00Z",
            transit_temp_c=6.8,
        )
        v1 = self.gate.evaluate_lot(lot, policy_forward)
        v2 = self.gate.evaluate_lot(lot, policy_reversed)

        self.assertFalse(v1.allowed)
        self.assertEqual(v1.primary_status, GateDecisionStatus.CLOSED_SEASON_BAN)
        self.assertEqual(v1.primary_priority, 100)
        self.assertEqual(v1.primary_status, v2.primary_status)
        self.assertEqual([m.rule_id for m in v1.matched_rules], [m.rule_id for m in v2.matched_rules])
        self.assertEqual(len(v1.matched_rules), 2)

    def test_half_open_season_boundaries(self) -> None:
        policy = ColdChainPolicy(
            version=1,
            config_hash="hash-boundary",
            max_cold_temp_c=4.0,
            season_bans=_base_bans(),
        )
        at_start = LotComplianceInput(
            lot_id="LOT-START",
            species="tuber_melanosporum",
            origin_region="perigord",
            check_utc="2026-03-16T00:00:00Z",
            transit_temp_c=2.5,
        )
        at_end = LotComplianceInput(
            lot_id="LOT-END",
            species="tuber_melanosporum",
            origin_region="perigord",
            check_utc="2026-11-15T00:00:00Z",
            transit_temp_c=4.0,
        )
        verdict_start = self.gate.evaluate_lot(at_start, policy)
        verdict_end = self.gate.evaluate_lot(at_end, policy)

        self.assertFalse(verdict_start.allowed)
        self.assertEqual(verdict_start.primary_status, GateDecisionStatus.CLOSED_SEASON_BAN)
        self.assertTrue(verdict_end.allowed)
        self.assertEqual(verdict_end.primary_status, GateDecisionStatus.PASS_DIRECT_FORAGE)

    def test_cold_chain_over_temp_blocked_in_open_season(self) -> None:
        policy = ColdChainPolicy(version=1, config_hash="hash-temp", max_cold_temp_c=4.0, season_bans=_base_bans())
        lot = LotComplianceInput(
            lot_id="LOT-HOT",
            species="tuber_magnatum",
            origin_region="piedmont_alba",
            check_utc="2026-12-05T09:00:00Z",
            transit_temp_c=4.15,
        )
        verdict = self.gate.evaluate_lot(lot, policy)
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.primary_status, GateDecisionStatus.COLD_CHAIN_OVER_TEMP)
        self.assertEqual(verdict.primary_priority, 80)

    def test_missing_or_nan_telemetry_intercepted(self) -> None:
        policy = ColdChainPolicy(version=1, config_hash="hash-sensor", max_cold_temp_c=4.0, require_telemetry=True)
        lot_none = LotComplianceInput(
            lot_id="LOT-NO-SENSOR",
            species="tuber_melanosporum",
            origin_region="perigord",
            check_utc="2026-12-05T09:00:00Z",
            transit_temp_c=None,
        )
        lot_nan = LotComplianceInput(
            lot_id="LOT-NAN-SENSOR",
            species="tuber_melanosporum",
            origin_region="perigord",
            check_utc="2026-12-05T09:00:00Z",
            transit_temp_c=float("nan"),
        )
        v_none = self.gate.evaluate_lot(lot_none, policy)
        v_nan = self.gate.evaluate_lot(lot_nan, policy)
        self.assertEqual(v_none.primary_status, GateDecisionStatus.SENSOR_TELEMETRY_MISSING)
        self.assertEqual(v_nan.primary_status, GateDecisionStatus.SENSOR_TELEMETRY_MISSING)

    def test_batch_partition_separates_compliant_and_blocked(self) -> None:
        policy = ColdChainPolicy(version=1, config_hash="hash-batch", max_cold_temp_c=4.0, season_bans=_base_bans())
        items = [
            LotComplianceInput("LOT-OK", "tuber_magnatum", "piedmont_alba", "2026-12-05T09:00:00Z", 2.8),
            LotComplianceInput("LOT-HOT", "tuber_magnatum", "piedmont_alba", "2026-12-05T09:00:00Z", 5.2),
        ]
        compliant, blocked = self.gate.evaluate_batch(items, policy)
        self.assertEqual([c.lot_id for c in compliant], ["LOT-OK"])
        self.assertEqual([b.lot_id for b in blocked], ["LOT-HOT"])

    def test_cache_hit_and_invalidation_on_config_hash_change(self) -> None:
        policy_v1 = ColdChainPolicy(version=1, config_hash="cfg-hash-1", max_cold_temp_c=4.0)
        lot = LotComplianceInput("LOT-C", "tuber_magnatum", "piedmont_alba", "2026-12-05T09:00:00Z", 3.5)
        first = self.gate.evaluate_lot(lot, policy_v1)
        second = self.gate.evaluate_lot(lot, policy_v1)
        self.assertFalse(first.from_cache)
        self.assertTrue(second.from_cache)

        cleared = self.gate.invalidate_cache("cfg-hash-2", reason="policy_publish")
        self.assertEqual(cleared, 1)
        self.assertEqual(self.gate.cache_stats()["entries"], 0)
        policy_v2 = ColdChainPolicy(version=2, config_hash="cfg-hash-2", max_cold_temp_c=3.0)
        third = self.gate.evaluate_lot(lot, policy_v2)
        self.assertFalse(third.from_cache)
        self.assertFalse(third.allowed)


if __name__ == "__main__":
    unittest.main()
