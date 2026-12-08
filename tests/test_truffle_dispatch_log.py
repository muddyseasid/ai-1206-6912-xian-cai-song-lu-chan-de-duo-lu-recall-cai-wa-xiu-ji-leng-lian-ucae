"""Unit tests for truffle_dispatch_log hash chain, caching, and atomic os.replace export."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from truffle_fresh_recall.sqlite_ledger import SqliteWalLedger
from truffle_fresh_recall.truffle_dispatch_log import TruffleDispatchLogService


class TestTruffleDispatchLog(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "dispatch.sqlite3"
        self.ledger = SqliteWalLedger(self.db_path)
        self.log = TruffleDispatchLogService(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def test_record_slips_and_verify_intact_sha256_chain(self) -> None:
        s1 = self.log.record_slip(
            request_id="REQ-1",
            lot_id="LOT-ALBA-01",
            decision="RELEASE",
            reason_code="PASS_DIRECT_FORAGE",
            allocated_grams=300,
            allocated_boxes=2,
            config_hash="cfg-v1",
        )
        s2 = self.log.record_slip(
            request_id="REQ-1",
            lot_id="LOT-ALBA-02",
            decision="INTERCEPT",
            reason_code="COLD_CHAIN_OVER_TEMP",
            allocated_grams=0,
            allocated_boxes=0,
            config_hash="cfg-v1",
        )
        self.assertEqual(s2.prev_digest, s1.entry_digest)
        verification = self.log.verify_chain()
        self.assertTrue(verification.valid)
        self.assertEqual(verification.checked_slips, 2)

    def test_tampered_slip_detected_by_verify_chain(self) -> None:
        self.log.record_slip(
            request_id="REQ-T",
            lot_id="LOT-1",
            decision="RELEASE",
            reason_code="PASS_DIRECT_FORAGE",
            allocated_grams=250,
            allocated_boxes=1,
            config_hash="cfg-v1",
            slip_id="SLIP-TAMPER-1",
        )
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute("UPDATE dispatch_slips SET allocated_grams = 999 WHERE slip_id = 'SLIP-TAMPER-1';")
            conn.commit()
        finally:
            conn.close()

        verification = self.log.verify_chain()
        self.assertFalse(verification.valid)
        self.assertEqual(verification.broken_slip_ids, ("SLIP-TAMPER-1",))

    def test_atomic_os_replace_export_writes_clean_json_without_leftover_tmp(self) -> None:
        self.log.record_slip(
            request_id="REQ-EXP",
            lot_id="LOT-PERIGORD-03",
            decision="RELEASE",
            reason_code="PASS_DIRECT_FORAGE",
            allocated_grams=400,
            allocated_boxes=2,
            config_hash="cfg-exp",
        )
        export_path = Path(self.tmpdir.name) / "exports" / "ledger.json"
        receipt = self.log.export_atomic_json(export_path, config_hash="cfg-exp")
        self.assertTrue(export_path.is_file())
        self.assertTrue(receipt.chain_valid)
        self.assertEqual(receipt.slip_count, 1)
        data = json.loads(export_path.read_text(encoding="utf-8"))
        self.assertEqual(data["slip_count"], 1)
        leftover_tmps = list(export_path.parent.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

    def test_failed_atomic_export_preserves_prior_file_and_cleans_temp(self) -> None:
        export_path = Path(self.tmpdir.name) / "exports" / "ledger_preserve.json"
        self.log.record_slip("R1", "L1", "RELEASE", "PASS_DIRECT_FORAGE", 100, 1, "cfg-1")
        self.log.export_atomic_json(export_path, config_hash="cfg-1")
        before_content = export_path.read_text(encoding="utf-8")

        self.log.record_slip("R2", "L2", "INTERCEPT", "CLOSED_SEASON_BAN", 0, 0, "cfg-1")
        with patch("truffle_fresh_recall.truffle_dispatch_log.service.os.replace", side_effect=OSError("simulated failure")):
            with self.assertRaises(OSError):
                self.log.export_atomic_json(export_path, config_hash="cfg-1")

        self.assertEqual(export_path.read_text(encoding="utf-8"), before_content)
        self.assertEqual(list(export_path.parent.glob("*.tmp")), [])

    def test_summary_cache_hit_and_invalidation(self) -> None:
        self.log.record_slip("R1", "L1", "RELEASE", "PASS_DIRECT_FORAGE", 200, 1, "cfg-a")
        self.log.record_slip("R1", "L2", "INTERCEPT", "CLOSED_SEASON_BAN", 0, 0, "cfg-a")
        s1 = self.log.summarize("cfg-a")
        s2 = self.log.summarize("cfg-a")
        self.assertFalse(s1.from_cache)
        self.assertTrue(s2.from_cache)
        self.assertEqual(s1.total_released_grams, 200)
        self.assertEqual(s1.intercept_count, 1)

        cleared = self.log.invalidate_cache("cfg-b", reason="policy_change")
        self.assertEqual(cleared, 1)
        self.assertEqual(self.log.cache_stats()["entries"], 0)

    def test_empty_ledger_verification_and_summary(self) -> None:
        ver = self.log.verify_chain()
        summary = self.log.summarize("cfg-empty")
        self.assertTrue(ver.valid)
        self.assertEqual(ver.checked_slips, 0)
        self.assertEqual(summary.total_slips, 0)
        self.assertEqual(summary.release_count, 0)


if __name__ == "__main__":
    unittest.main()
