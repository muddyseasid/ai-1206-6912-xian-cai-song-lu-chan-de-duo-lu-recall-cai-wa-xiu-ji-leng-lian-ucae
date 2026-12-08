"""Unit tests for season_ban_registry SQLite WAL optimistic locking and invalidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from truffle_fresh_recall.aroma_ips_ranker import AromaIpsRankerService
from truffle_fresh_recall.closed_season_gate import ClosedSeasonGateService
from truffle_fresh_recall.season_ban_registry import (
    PublishPolicyRequest,
    RollbackPolicyRequest,
    SeasonBanRegistryService,
    StalePolicyVersionError,
)
from truffle_fresh_recall.sqlite_ledger import SqliteWalLedger
from truffle_fresh_recall.truffle_dispatch_log import TruffleDispatchLogService


class TestSeasonBanRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "registry.sqlite3"
        self.ledger = SqliteWalLedger(self.db_path)
        self.gate = ClosedSeasonGateService()
        self.ranker = AromaIpsRankerService()
        self.dispatch = TruffleDispatchLogService(self.ledger)
        self.registry = SeasonBanRegistryService(self.ledger)
        self.registry.attach_downstream_services(self.gate, self.ranker, self.dispatch)
        self.seed_payload = {
            "max_cold_temp_c": 4.0,
            "require_telemetry": True,
            "season_bans": [],
        }

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def test_wal_mode_enabled_for_disk_ledger(self) -> None:
        status = self.ledger.status()
        self.assertTrue(status.wal_enabled)
        self.assertFalse(status.degraded_memory)

    def test_optimistic_lock_rejects_stale_version(self) -> None:
        v1 = self.registry.ensure_seeded(self.seed_payload, edition_code="2026-V1")
        self.assertEqual(v1.version, 1)

        pub = self.registry.publish_policy(
            PublishPolicyRequest(
                expected_version=1,
                edition_code="2026-V2",
                payload={"max_cold_temp_c": 3.5, "require_telemetry": True, "season_bans": []},
                notes="tighten cold limit",
            )
        )
        self.assertEqual(pub.edition.version, 2)

        with self.assertRaises(StalePolicyVersionError) as ctx:
            self.registry.publish_policy(
                PublishPolicyRequest(
                    expected_version=1,
                    edition_code="2026-STALE",
                    payload={"max_cold_temp_c": 5.0, "season_bans": []},
                )
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.registry.get_active_policy().version, 2)

    def test_publish_broadcasts_config_hash_invalidation_to_three_modules(self) -> None:
        self.registry.ensure_seeded(self.seed_payload)
        res = self.registry.publish_policy(
            PublishPolicyRequest(
                expected_version=1,
                edition_code="2026-V2",
                payload={"max_cold_temp_c": 3.2, "season_bans": []},
            )
        )
        self.assertEqual(
            set(res.cleared_by_module.keys()),
            {"closed_season_gate", "aroma_ips_ranker", "truffle_dispatch_log"},
        )
        events = self.ledger.list_invalidation_events()
        modules_recorded = {ev["target_module"] for ev in events if ev["version"] == 2}
        self.assertEqual(
            modules_recorded,
            {"closed_season_gate", "aroma_ips_ranker", "truffle_dispatch_log"},
        )

    def test_rollback_creates_monotonic_version_with_target_payload(self) -> None:
        self.registry.ensure_seeded(self.seed_payload, edition_code="2026-BASE")
        self.registry.publish_policy(
            PublishPolicyRequest(
                expected_version=1,
                edition_code="2026-STRICT",
                payload={"max_cold_temp_c": 2.0, "require_telemetry": True, "season_bans": []},
            )
        )
        rb = self.registry.rollback_policy(
            RollbackPolicyRequest(expected_version=2, target_version=1, notes="revert to 4.0C")
        )
        self.assertEqual(rb.action, "rollback")
        self.assertEqual(rb.edition.version, 3)
        self.assertEqual(rb.edition.parent_version, 1)
        self.assertEqual(rb.edition.payload["max_cold_temp_c"], 4.0)

    def test_rollback_rejects_stale_expected_version_and_missing_target(self) -> None:
        self.registry.ensure_seeded(self.seed_payload)
        with self.assertRaises(StalePolicyVersionError):
            self.registry.rollback_policy(RollbackPolicyRequest(expected_version=0, target_version=1))
        with self.assertRaises(ValueError):
            self.registry.rollback_policy(RollbackPolicyRequest(expected_version=1, target_version=99))

    def test_unwritable_parent_file_falls_back_to_memory_ledger(self) -> None:
        blocker_file = Path(self.tmpdir.name) / "not_a_directory"
        blocker_file.write_text("file-blocker", encoding="utf-8")
        degraded_ledger = SqliteWalLedger(blocker_file / "nested.sqlite3")
        try:
            status = degraded_ledger.status()
            self.assertTrue(status.degraded_memory)
            self.assertEqual(status.db_path, ":memory:")
            reg = SeasonBanRegistryService(degraded_ledger)
            seeded = reg.ensure_seeded(self.seed_payload)
            self.assertEqual(seeded.version, 1)
        finally:
            degraded_ledger.close()


if __name__ == "__main__":
    unittest.main()
