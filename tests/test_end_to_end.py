"""End-to-end integration tests across all 8 subpackages, CLI, and HTTP API."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from truffle_fresh_recall.cli import main as cli_main
from truffle_fresh_recall.coordinator import TruffleRecallCoordinator
from truffle_fresh_recall.http_service import create_server


class TestEndToEndTrufflePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "e2e.sqlite3"
        self.export_dir = Path(self.tmpdir.name) / "exports"
        self.coord = TruffleRecallCoordinator(
            db_path=self.db_path,
            export_dir=self.export_dir,
        )

    def tearDown(self) -> None:
        self.coord.ledger.close()
        self.tmpdir.cleanup()

    def test_policy_publish_and_rollback_invalidates_three_modules(self) -> None:
        # Warm caches in closed_season_gate, aroma_ips_ranker, and truffle_dispatch_log
        self.coord.run_procurement_flow(
            {
                "request_id": "REQ-WARM",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 Extra 250g <=4.0℃",
                "order_utc": "2026-12-05T10:00:00Z",
            }
        )
        v1_hash = self.coord.active_policy().config_hash
        self.coord.dispatch_log.summarize(v1_hash)

        self.assertGreater(self.coord.gate.cache_stats()["entries"], 0)
        self.assertGreater(self.coord.ranker.cache_stats()["entries"], 0)
        self.assertGreater(self.coord.dispatch_log.cache_stats()["entries"], 0)

        # Publish stricter thermal policy (v2): caches across all 3 downstream modules must clear
        strict_payload = dict(self.coord.active_policy().payload)
        strict_payload["max_cold_temp_c"] = 2.6
        pub_res = self.coord.publish_policy(
            expected_version=1,
            edition_code="2026-STRICT-COLD",
            payload=strict_payload,
            notes="tighten cold limit",
        )
        self.assertEqual(pub_res["edition"]["version"], 2)
        self.assertGreater(pub_res["cleared_by_module"]["closed_season_gate"], 0)
        self.assertGreater(pub_res["cleared_by_module"]["aroma_ips_ranker"], 0)
        self.assertGreater(pub_res["cleared_by_module"]["truffle_dispatch_log"], 0)
        self.assertEqual(self.coord.gate.cache_stats()["entries"], 0)
        self.assertEqual(self.coord.ranker.cache_stats()["entries"], 0)
        self.assertEqual(self.coord.dispatch_log.cache_stats()["entries"], 0)

        # Re-run procurement under v2, then rollback to v1 and verify invalidation again
        flow_v2 = self.coord.run_procurement_flow(
            {
                "request_id": "REQ-V2",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 Extra 250g",
                "order_utc": "2026-12-05T10:00:00Z",
            }
        )
        # Under 2.6C cap, LOT-PERIGORD-2612-03 (3.1C) is blocked as over-temp
        blocked_ids = {b["lot_id"] for b in flow_v2["blocked_intercepts"]}
        self.assertIn("LOT-PERIGORD-2612-03", blocked_ids)

        rb_res = self.coord.rollback_policy(expected_version=2, target_version=1)
        self.assertEqual(rb_res["edition"]["version"], 3)
        self.assertEqual(self.coord.gate.cache_stats()["entries"], 0)
        self.assertEqual(self.coord.ranker.cache_stats()["entries"], 0)
        self.assertEqual(self.coord.dispatch_log.cache_stats()["entries"], 0)

    def test_demo_suite_processes_dirty_sample_data_with_conservation(self) -> None:
        summary = self.coord.run_demo_suite()
        self.assertEqual(summary["processed_requests"], 4)
        self.assertTrue(summary["first_request_summary"]["conservation_ok"])
        self.assertTrue(summary["chain_verification"]["valid"])
        self.assertTrue(Path(summary["export_receipt"]["output_path"]).is_file())
        self.assertEqual(summary["eval_report"]["empty_relevant_count"], 1)
        self.assertEqual(summary["eval_report"]["empty_predictions_count"], 1)

    def test_degraded_suite_verifies_all_boundary_invariants(self) -> None:
        degraded = self.coord.run_degraded_suite()
        self.assertTrue(degraded["scale_invariance_ok"])
        self.assertEqual(degraded["dual_collision_primary"], "CLOSED_SEASON_BAN")
        self.assertEqual(degraded["dual_collision_matched_count"], 2)
        self.assertLess(degraded["extreme_lse_abs_diff"], 1e-6)
        self.assertTrue(degraded["stale_version_rejected"])
        self.assertEqual(degraded["eval_empty_relevant_count"], 1)

    def test_closed_season_order_blocks_piedmont_alba_in_may(self) -> None:
        flow = self.coord.run_procurement_flow(
            {
                "request_id": "REQ-MAY-BAN",
                "chef_id": "CHEF-MILAN-03",
                "raw_query": "Alba 白松露 300g",
                "order_utc": "2026-05-18T08:00:00Z",
            }
        )
        alba_blocks = [
            b for b in flow["blocked_intercepts"] if b["lot_id"] in {"LOT-ALBA-2612-01", "LOT-ALBA-2612-02"}
        ]
        self.assertEqual(len(alba_blocks), 2)
        for blk in alba_blocks:
            self.assertEqual(blk["primary_status"], "CLOSED_SEASON_BAN")

    def test_http_server_routes_and_stale_policy_conflict(self) -> None:
        server = create_server(host="127.0.0.1", port=0, coordinator=self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["policy_version"], 1)

            req_body = json.dumps({"raw_query": "Alba 白松露 500g", "order_utc": "2026-12-05T10:00:00Z"}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/intent/parse",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(parsed["requested_grams"], 500)

            stale_body = json.dumps(
                {
                    "expected_version": 0,
                    "edition_code": "CONFLICT",
                    "payload": {"max_cold_temp_c": 4.0, "season_bans": []},
                }
            ).encode("utf-8")
            stale_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/policy/publish",
                data=stale_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(stale_req, timeout=3)
            self.assertEqual(http_err.exception.code, 409)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_and_degraded_subcommands(self) -> None:
        rc_demo = cli_main(
            ["--db-path", str(self.db_path), "--export-dir", str(self.export_dir), "demo"]
        )
        rc_deg = cli_main(
            ["--db-path", str(self.db_path), "--export-dir", str(self.export_dir), "degraded"]
        )
        self.assertEqual(rc_demo, 0)
        self.assertEqual(rc_deg, 0)


if __name__ == "__main__":
    unittest.main()
