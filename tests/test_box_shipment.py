"""Tests for the per-box shipping order subsystem (box_shipment).

Covers the acceptance criteria from the box-shipment requirement:

* aroma rank order combined with actual per-box weights drives allocation;
* deterministic whole-box vs break-box decisions and tolerance handling;
* shipping order grams are recorded from actual packed weights;
* concurrent orders never overdraw lot/box inventory;
* out-of-order / forked hash chains block new orders without stock movement;
* post-rank over-temperature lots are excluded from shipping and deduction.
"""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from truffle_fresh_recall.box_shipment import (
    BoxPackingPolicy,
    BoxShipmentRequest,
    BoxShipmentRequestError,
    BoxShipmentService,
    BoxUnit,
    InMemoryBoxInventoryStore,
    InventoryOverdraftError,
    LedgerChainIntegrityError,
    LotRankRef,
    ShipmentBoxLine,
    SqliteBoxInventoryStore,
    plan_box_packing,
)
from truffle_fresh_recall.cli import main as cli_main
from truffle_fresh_recall.coordinator import TruffleRecallCoordinator
from truffle_fresh_recall.http_service import create_server
from truffle_fresh_recall.sqlite_ledger import SqliteWalLedger
from truffle_fresh_recall.truffle_dispatch_log import TruffleDispatchLogService


def make_box(box_id: str, lot_id: str, actual: int, nominal: int | None = None) -> BoxUnit:
    return BoxUnit(
        box_id=box_id,
        lot_id=lot_id,
        nominal_grams=nominal if nominal is not None else actual,
        actual_grams=actual,
    )


class TestPackingDecision(unittest.TestCase):
    """Pure planner semantics: whole vs break and actual-weight accounting."""

    def test_exact_whole_subset_uses_actual_weights(self) -> None:
        boxes = [make_box("B1", "L1", 118, nominal=120), make_box("B2", "L1", 122, nominal=120)]
        refs = (LotRankRef("L1", 1, transit_temp_c=2.0),)
        plan = plan_box_packing(240, refs, boxes, BoxPackingPolicy(requested_grams=240))
        self.assertEqual(plan.decision, "WHOLE_MATCH")
        self.assertEqual(plan.fulfillment_status, "FULFILLED")
        self.assertEqual(plan.shipped_grams, 240)
        self.assertEqual([line.packing_mode for line in plan.lines], ["WHOLE_BOX", "WHOLE_BOX"])
        self.assertEqual(sum(line.shipped_grams for line in plan.lines), 240)
        # Gram basis is the weighed actual weight, not nominal 120+120=240 here
        # but the line fields carry the actuals explicitly.
        self.assertEqual([line.box_actual_grams for line in plan.lines], [118, 122])

    def test_break_one_box_when_mixed_specs_cannot_match(self) -> None:
        boxes = [make_box("B1", "L1", 120), make_box("B2", "L1", 120), make_box("B3", "L2", 150)]
        refs = (LotRankRef("L1", 1), LotRankRef("L2", 2))
        plan = plan_box_packing(250, refs, boxes, BoxPackingPolicy(requested_grams=250))
        self.assertEqual(plan.decision, "BREAK_TO_FIT")
        self.assertEqual(plan.fulfillment_status, "FULFILLED")
        self.assertEqual(plan.shipped_grams, 250)
        broken = [line for line in plan.lines if line.packing_mode == "BROKEN_BOX"]
        whole = [line for line in plan.lines if line.packing_mode == "WHOLE_BOX"]
        self.assertEqual(len(broken), 1)
        self.assertEqual(len(whole), 2)
        self.assertEqual(broken[0].box_id, "B3")
        self.assertEqual(broken[0].shipped_grams, 10)
        self.assertEqual(broken[0].box_actual_grams, 150)
        self.assertEqual(broken[0].box_remaining_grams, 140)
        self.assertEqual(sum(line.shipped_grams for line in plan.lines), 250)

    def test_tolerance_accepts_near_whole_combo_without_breaking(self) -> None:
        boxes = [make_box("B1", "L1", 120), make_box("B2", "L1", 120), make_box("B3", "L2", 150)]
        refs = (LotRankRef("L1", 1), LotRankRef("L2", 2))
        plan = plan_box_packing(
            250, refs, boxes,
            BoxPackingPolicy(requested_grams=250, whole_match_tolerance_grams=10),
        )
        self.assertEqual(plan.decision, "WHOLE_MATCH")
        self.assertEqual(plan.shipped_grams, 240)
        self.assertEqual(plan.deviation_grams, 10)
        self.assertTrue(all(line.packing_mode == "WHOLE_BOX" for line in plan.lines))

    def test_whole_only_policy_ships_closest_combination(self) -> None:
        boxes = [make_box("B1", "L1", 120), make_box("B2", "L1", 120), make_box("B3", "L2", 150)]
        refs = (LotRankRef("L1", 1), LotRankRef("L2", 2))
        plan = plan_box_packing(
            250, refs, boxes,
            BoxPackingPolicy(requested_grams=250, allow_break_box=False),
        )
        self.assertEqual(plan.decision, "WHOLE_BEST_EFFORT")
        self.assertTrue(all(line.packing_mode == "WHOLE_BOX" for line in plan.lines))
        self.assertEqual(plan.shipped_grams, 240)
        self.assertEqual(plan.shortfall_grams, 10)

    def test_shortfall_loads_every_available_box(self) -> None:
        boxes = [make_box("B1", "L1", 120), make_box("B2", "L1", 120), make_box("B3", "L2", 150)]
        refs = (LotRankRef("L1", 1), LotRankRef("L2", 2))
        plan = plan_box_packing(1000, refs, boxes, BoxPackingPolicy(requested_grams=1000))
        self.assertEqual(plan.decision, "SHORTFALL")
        self.assertEqual(plan.fulfillment_status, "SHORTFALL")
        self.assertEqual(plan.shipped_grams, 390)
        self.assertEqual(plan.shortfall_grams, 610)
        self.assertEqual(len(plan.lines), 3)

    def test_aroma_rank_order_drives_priority(self) -> None:
        # Rank-1 lot owns a 200g box (consumed whole first); rank-2 lot's 60g
        # box crosses the 50g residual and is the one broken.
        boxes = [make_box("H1", "L-HOT-RANK1", 200), make_box("C1", "L-COLD-RANK2", 60)]
        refs = (LotRankRef("L-HOT-RANK1", 1), LotRankRef("L-COLD-RANK2", 2))
        plan = plan_box_packing(250, refs, boxes, BoxPackingPolicy(requested_grams=250))
        self.assertEqual(plan.decision, "BREAK_TO_FIT")
        whole_lots = {line.lot_id for line in plan.lines if line.packing_mode == "WHOLE_BOX"}
        broken_lines = [line for line in plan.lines if line.packing_mode == "BROKEN_BOX"]
        self.assertEqual(whole_lots, {"L-HOT-RANK1"})
        self.assertEqual(broken_lines[0].lot_id, "L-COLD-RANK2")
        self.assertEqual(broken_lines[0].shipped_grams, 50)

    def test_invalid_target_returns_empty_shortfall_plan(self) -> None:
        plan = plan_box_packing(0, (LotRankRef("L1", 1),), [make_box("B1", "L1", 100)])
        self.assertEqual(plan.decision, "SHORTFALL")
        self.assertEqual(plan.lines, ())


class TestBoxShipmentService(unittest.TestCase):
    """Service-level order creation, gram ledger linkage, and stock accounting."""

    def test_order_records_actual_grams_and_matching_release_slips(self) -> None:
        svc = BoxShipmentService(inventory=InMemoryBoxInventoryStore())
        boxes = [
            make_box("B1", "L1", 118, nominal=120),
            make_box("B2", "L1", 122, nominal=120),
            make_box("B3", "L2", 150),
        ]
        svc.seed_boxes(boxes)
        refs = (LotRankRef("L1", 1, transit_temp_c=2.2), LotRankRef("L2", 2, transit_temp_c=2.8))
        order = svc.create_shipment(
            BoxShipmentRequest(request_id="REQ-GRAMS", requested_grams=250, ranked_lots=refs, config_hash="cfg-x")
        )
        self.assertEqual(order.shipped_grams, 250)
        self.assertEqual(sum(line.shipped_grams for line in order.lines), order.shipped_grams)
        # Per-lot summaries sum to the order total and equal deducted grams.
        self.assertEqual(sum(s.shipped_grams for s in order.lot_summaries), 250)
        self.assertEqual(
            {s.lot_id: s.deducted_grams for s in order.lot_summaries},
            {"L1": 240, "L2": 10},
        )
        # The ledger RELEASE slips carry the same actual-weight grams.
        slips = svc.dispatch_log.list_slips(limit=1000)
        releases = {s.lot_id: s for s in slips if s.decision == "RELEASE"}
        self.assertEqual(releases["L1"].allocated_grams, 240)
        self.assertEqual(releases["L2"].allocated_grams, 10)
        self.assertTrue(svc.dispatch_log.verify_chain().valid)
        self.assertTrue(order.chain_valid)
        # Stock balances reflect only what was shipped.
        self.assertEqual(svc.lot_remaining_grams("L1"), 0)
        self.assertEqual(svc.lot_remaining_grams("L2"), 140)

    def test_concurrent_orders_in_memory_never_overdraw(self) -> None:
        svc = BoxShipmentService(inventory=InMemoryBoxInventoryStore())
        box_count = 24
        svc.seed_boxes([make_box(f"BX-{i:02d}", "LOT-CONC", 100) for i in range(box_count)])
        refs = (LotRankRef("LOT-CONC", 1),)
        errors: list[BaseException] = []

        def worker(worker_id: int) -> None:
            try:
                for i in range(2):
                    svc.create_shipment(
                        BoxShipmentRequest(
                            request_id=f"REQ-CONC-{worker_id}-{i}",
                            requested_grams=100,
                            ranked_lots=refs,
                            config_hash="cfg-conc",
                        )
                    )
            except BaseException as exc:  # noqa: BLE001 - collect across threads
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(32)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        self.assertEqual(errors, [])
        orders = svc.list_orders()
        self.assertEqual(len(orders), 64)
        fulfilled = [o for o in orders if o.shipped_grams == 100]
        self.assertEqual(len(fulfilled), box_count)
        self.assertEqual(sum(o.shipped_grams for o in orders), box_count * 100)
        self.assertEqual(svc.lot_remaining_grams("LOT-CONC"), 0)
        # Every box balance is non-negative and all 24 boxes were consumed.
        snapshot = svc.inventory.snapshot()
        self.assertEqual(len(snapshot), box_count)
        self.assertTrue(all(stock.remaining_grams >= 0 for stock in snapshot))
        self.assertEqual(sum(stock.remaining_grams for stock in snapshot), 0)

    def test_sqlite_conditional_commit_blocks_second_concurrent_deduction(self) -> None:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        ledger = SqliteWalLedger(Path(tmpdir.name) / "conc.sqlite3")
        self.addCleanup(ledger.close)
        store = SqliteBoxInventoryStore(ledger)
        store.seed_boxes([make_box("BX-1", "LOT-DB", 100)])

        line = ShipmentBoxLine(
            box_id="BX-1", lot_id="LOT-DB", rank_position=1,
            packing_mode="WHOLE_BOX", reason_code="WHOLE_SUBSET_MATCH",
            nominal_grams=100, box_actual_grams=100, shipped_grams=60,
            box_remaining_grams=40, decision_reason="concurrent deduction probe",
        )
        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        outcome_lock = threading.Lock()

        def commit(name: str) -> None:
            barrier.wait()
            try:
                store.commit_plan(name, [line], {"LOT-DB": 60})
                with outcome_lock:
                    outcomes.append("ok")
            except InventoryOverdraftError:
                with outcome_lock:
                    outcomes.append("overdraft")

        threads = [threading.Thread(target=commit, args=(f"SHIP-{i}",)) for i in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        self.assertEqual(sorted(outcomes), ["ok", "overdraft"])
        self.assertEqual(store.lot_remaining_grams("LOT-DB"), 40)
        stock = next(s for s in store.snapshot() if s.box_id == "BX-1")
        self.assertEqual(stock.remaining_grams, 40)

    def test_invalid_request_rejected(self) -> None:
        svc = BoxShipmentService(inventory=InMemoryBoxInventoryStore())
        with self.assertRaises(BoxShipmentRequestError):
            svc.create_shipment(
                BoxShipmentRequest(request_id="R", requested_grams=0, ranked_lots=(LotRankRef("L1", 1),))
            )
        with self.assertRaises(BoxShipmentRequestError):
            svc.create_shipment(
                BoxShipmentRequest(request_id="R", requested_grams=10, ranked_lots=())
            )


class TestChainGate(unittest.TestCase):
    """Broken/out-of-order/forked ledger chains must block orders with no stock move."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "chain.sqlite3"
        self.ledger = SqliteWalLedger(self.db_path)
        self.log = TruffleDispatchLogService(self.ledger)
        self.store = SqliteBoxInventoryStore(self.ledger)
        self.svc = BoxShipmentService(ledger=self.ledger, dispatch_log=self.log, inventory=self.store)
        self.store.seed_boxes([make_box(f"B{i}", "LOT-CHAIN", 100) for i in range(4)])
        self.request = BoxShipmentRequest(
            request_id="REQ-CHAIN-ORDER",
            requested_grams=100,
            ranked_lots=(LotRankRef("LOT-CHAIN", 1),),
            config_hash="cfg-chain",
        )

    def tearDown(self) -> None:
        self.ledger.close()
        self.tmpdir.cleanup()

    def _raw_connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def test_tampered_chain_blocks_order_and_keeps_inventory(self) -> None:
        slip = self.log.record_slip(
            request_id="REQ-SEED", lot_id="LOT-CHAIN", decision="RELEASE",
            reason_code="PASS_DIRECT_FORAGE", allocated_grams=100, allocated_boxes=1,
            config_hash="cfg-chain", slip_id="SLIP-SEED-1",
        )
        conn = self._raw_connect()
        try:
            conn.execute("UPDATE dispatch_slips SET allocated_grams = 999 WHERE slip_id = 'SLIP-SEED-1';")
            conn.commit()
        finally:
            conn.close()

        with self.assertRaises(LedgerChainIntegrityError) as ctx:
            self.svc.create_shipment(self.request)
        self.assertIn("SLIP-SEED-1", ctx.exception.broken_slip_ids)
        # Inventory untouched: 400g still available.
        self.assertEqual(self.store.lot_remaining_grams("LOT-CHAIN"), 400)
        # No new ledger entries were appended by the blocked order.
        self.assertEqual(len(self.log.list_slips(limit=100000)), 1)
        # The original slip's own chain verification still reports the tamper.
        self.assertFalse(self.log.verify_chain().valid)
        self.assertEqual(slip.entry_digest, slip.entry_digest)  # sanity: object unchanged

    def test_forked_chain_blocks_order_and_keeps_inventory(self) -> None:
        self.log.record_slip(
            request_id="REQ-SEED-1", lot_id="LOT-CHAIN", decision="RELEASE",
            reason_code="PASS_DIRECT_FORAGE", allocated_grams=100, allocated_boxes=1,
            config_hash="cfg-chain", slip_id="SLIP-SEED-A",
        )
        self.log.record_slip(
            request_id="REQ-SEED-2", lot_id="LOT-CHAIN", decision="INTERCEPT",
            reason_code="COLD_CHAIN_OVER_TEMP", allocated_grams=0, allocated_boxes=0,
            config_hash="cfg-chain", slip_id="SLIP-SEED-B",
        )
        rogue = {
            "slip_id": "SLIP-FORK-ROGUE",
            "request_id": "REQ-FORK",
            "lot_id": "LOT-CHAIN",
            "decision": "RELEASE",
            "reason_code": "PASS_DIRECT_FORAGE",
            "allocated_grams": 100,
            "allocated_boxes": 1,
            "config_hash": "cfg-chain",
            "prev_digest": "0" * 64,  # branch anchored at genesis after a valid tail
            "entry_digest": "a" * 64,
            "payload_json": json.dumps({"fork": True}),
            "recorded_utc": "2026-12-08T00:00:00Z",
        }
        conn = self._raw_connect()
        try:
            conn.execute(
                """
                INSERT INTO dispatch_slips
                    (slip_id, request_id, lot_id, decision, reason_code, allocated_grams,
                     allocated_boxes, config_hash, prev_digest, entry_digest, payload_json, recorded_utc)
                VALUES (:slip_id, :request_id, :lot_id, :decision, :reason_code, :allocated_grams,
                        :allocated_boxes, :config_hash, :prev_digest, :entry_digest, :payload_json, :recorded_utc);
                """,
                rogue,
            )
            conn.commit()
        finally:
            conn.close()

        with self.assertRaises(LedgerChainIntegrityError):
            self.svc.create_shipment(self.request)
        self.assertEqual(self.store.lot_remaining_grams("LOT-CHAIN"), 400)
        self.assertEqual(len(self.log.list_slips(limit=100000)), 3)

    def test_intact_chain_allows_order_and_appends_valid_link(self) -> None:
        order = self.svc.create_shipment(self.request)
        self.assertTrue(order.chain_valid)
        verification = self.log.verify_chain()
        self.assertTrue(verification.valid)
        self.assertEqual(verification.checked_slips, 1)
        self.assertEqual(self.store.lot_remaining_grams("LOT-CHAIN"), 300)


class TestPostRankThermalExclusion(unittest.TestCase):
    def test_hot_ranked_lot_excluded_from_lines_deduction_and_ledger(self) -> None:
        svc = BoxShipmentService(inventory=InMemoryBoxInventoryStore())
        svc.seed_boxes([
            make_box("H1", "LOT-HOT", 100),
            make_box("H2", "LOT-HOT", 100),
            make_box("C1", "LOT-COLD", 120),
            make_box("C2", "LOT-COLD", 130),
        ])
        refs = (
            LotRankRef("LOT-HOT", 1, transit_temp_c=2.0),   # catalog says fine...
            LotRankRef("LOT-COLD", 2, transit_temp_c=2.5),
        )
        order = svc.create_shipment(
            BoxShipmentRequest(
                request_id="REQ-HOT",
                requested_grams=250,
                ranked_lots=refs,
                config_hash="cfg-temp",
                max_temp_c=4.0,
                temperatures={"LOT-HOT": 4.8},  # ...but fresh post-rank probe is over
            )
        )
        # Only the cold lot supplies the exact 120+130 whole combination.
        self.assertEqual({line.lot_id for line in order.lines}, {"LOT-COLD"})
        self.assertEqual(order.shipped_grams, 250)
        self.assertEqual(len(order.excluded_lots), 1)
        excluded = order.excluded_lots[0]
        self.assertEqual(excluded.lot_id, "LOT-HOT")
        self.assertEqual(excluded.reason_code, "COLD_CHAIN_OVER_TEMP")
        self.assertAlmostEqual(excluded.observed_temp_c, 4.8)
        # Hot lot stock is fully untouched.
        self.assertEqual(svc.lot_remaining_grams("LOT-HOT"), 200)
        self.assertEqual(svc.lot_remaining_grams("LOT-COLD"), 0)
        # An INTERCEPT slip with zero grams was written for the hot lot.
        slips = svc.dispatch_log.list_slips(limit=1000)
        hot_intercepts = [s for s in slips if s.lot_id == "LOT-HOT" and s.decision == "INTERCEPT"]
        self.assertEqual(len(hot_intercepts), 1)
        self.assertEqual(hot_intercepts[0].allocated_grams, 0)
        cold_releases = [s for s in slips if s.lot_id == "LOT-COLD" and s.decision == "RELEASE"]
        self.assertEqual(len(cold_releases), 1)
        self.assertEqual(cold_releases[0].allocated_grams, 250)
        self.assertTrue(svc.dispatch_log.verify_chain().valid)

    def test_at_threshold_temperature_is_not_over_temp(self) -> None:
        svc = BoxShipmentService(inventory=InMemoryBoxInventoryStore())
        svc.seed_boxes([make_box("C1", "LOT-EDGE", 100)])
        order = svc.create_shipment(
            BoxShipmentRequest(
                request_id="REQ-EDGE",
                requested_grams=100,
                ranked_lots=(LotRankRef("LOT-EDGE", 1, transit_temp_c=4.0),),
                max_temp_c=4.0,
                temperatures={"LOT-EDGE": 4.0},
            )
        )
        self.assertEqual(order.excluded_lots, ())
        self.assertEqual(order.shipped_grams, 100)


class TestCoordinatorIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "e2e_box.sqlite3"
        self.export_dir = Path(self.tmpdir.name) / "exports"
        self.coord = TruffleRecallCoordinator(db_path=self.db_path, export_dir=self.export_dir)

    def tearDown(self) -> None:
        self.coord.ledger.close()
        self.tmpdir.cleanup()

    def test_coordinator_box_shipment_uses_existing_pipeline_and_actual_weights(self) -> None:
        result = self.coord.create_box_shipment(
            {
                "request_id": "REQ-COORD-BOX",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 250g <=4.0℃",
                "order_utc": "2026-12-05T10:00:00Z",
            }
        )
        self.assertEqual(result["request_id"], "REQ-COORD-BOX")
        self.assertGreater(result["shipped_grams"], 0)
        self.assertEqual(
            sum(line["shipped_grams"] for line in result["lines"]),
            result["shipped_grams"],
        )
        self.assertTrue(all(line["shipped_grams"] > 0 for line in result["lines"]))
        self.assertTrue(result["chain_valid"])
        self.assertTrue(self.coord.dispatch_log.verify_chain().valid)
        # Every release slip's grams match a per-lot summary recorded by the order.
        summary_grams = {s["lot_id"]: s["shipped_grams"] for s in result["lot_summaries"]}
        for slip in self.coord.dispatch_log.list_slips(limit=1000):
            if slip.decision == "RELEASE" and slip.payload.get("stage") == "box_shipment":
                self.assertEqual(slip.allocated_grams, summary_grams[slip.lot_id])
                self.assertEqual(slip.payload["grams_basis"], "actual_box_packed_grams")
        # The pipeline produced an aroma rank order from the existing ranker.
        self.assertIn("aroma_rank_order", result["procurement"])
        self.assertGreaterEqual(len(result["procurement"]["aroma_rank_order"]), 1)

    def test_coordinator_post_rank_hot_lot_excluded_from_deduction(self) -> None:
        before = self.coord.box_shipment.lot_remaining_grams("LOT-ALBA-2612-01")
        self.assertEqual(before, 478)  # 118+121+120+119 actual box weights
        result = self.coord.create_box_shipment(
            {
                "request_id": "REQ-COORD-HOT",
                "raw_query": "Alba 白松露 250g <=4.0℃",
                "order_utc": "2026-12-05T10:10:00Z",
                "packing_telemetry": {"LOT-ALBA-2612-01": 5.2},
            }
        )
        excluded_ids = {e["lot_id"] for e in result["excluded_lots"]}
        self.assertIn("LOT-ALBA-2612-01", excluded_ids)
        self.assertNotIn("LOT-ALBA-2612-01", {line["lot_id"] for line in result["lines"]})
        self.assertEqual(
            self.coord.box_shipment.lot_remaining_grams("LOT-ALBA-2612-01"), before,
        )
        hot_slips = [
            s for s in self.coord.dispatch_log.list_slips(limit=1000)
            if s.lot_id == "LOT-ALBA-2612-01" and s.decision == "INTERCEPT"
            and s.payload.get("stage") == "post_rank_thermal_recheck"
        ]
        self.assertEqual(len(hot_slips), 1)
        self.assertTrue(self.coord.dispatch_log.verify_chain().valid)

    def test_demo_suite_includes_box_shipment_drill(self) -> None:
        summary = self.coord.run_demo_suite()
        demo = summary["box_shipment_demo"]
        self.assertGreater(demo["box_order"]["shipped_grams"], 0)
        self.assertTrue(demo["box_order"]["chain_valid"])
        self.assertIn("LOT-ALBA-2612-01", {e["lot_id"] for e in demo["post_rank_hot_exclusion"]["excluded_lots"]})
        self.assertNotIn("LOT-ALBA-2612-01", demo["post_rank_hot_exclusion"]["used_lot_ids"])
        self.assertTrue(summary["chain_verification"]["valid"])


class TestApiCompatibility(unittest.TestCase):
    """Dict payloads and wording aliases stay usable for external callers."""

    def test_dict_request_with_inline_boxes(self) -> None:
        svc = BoxShipmentService()  # default in-memory ledger + SQLite memory store
        order = svc.create_shipment({
            "request_id": "REQ-DICT",
            "requested_grams": 200,
            "config_hash": "cfg-dict",
            "max_temp_c": 4.0,
            "ranked_lots": [{"lot_id": "L1", "rank_position": 1, "transit_temp_c": 2.0}],
            "boxes": [
                {"box_id": "D1", "lot_id": "L1", "nominal_grams": 100, "actual_grams": 100},
                {"box_id": "D2", "lot_id": "L1", "nominal_grams": 100, "actual_grams": 100},
            ],
        })
        self.assertEqual(order.packing_decision, "WHOLE_MATCH")
        self.assertEqual(order.shipped_grams, 200)
        self.assertEqual(svc.lot_remaining_grams("L1"), 0)
        self.assertTrue(svc.dispatch_log.verify_chain().valid)

    def test_service_and_package_aliases_are_same_implementation(self) -> None:
        import truffle_fresh_recall as root_pkg
        from truffle_fresh_recall.box_shipping import BoxShippingService
        from truffle_fresh_recall.box_shipping.service import BoxShipmentService as AliasService

        self.assertIs(root_pkg.BoxShipmentService, BoxShipmentService)
        self.assertIs(BoxShippingService, BoxShipmentService)
        self.assertIs(AliasService, BoxShipmentService)
        svc = BoxShipmentService(inventory=InMemoryBoxInventoryStore())
        self.assertTrue(callable(svc.create_box_order))
        self.assertTrue(callable(svc.create_order))
        self.assertTrue(callable(svc.generate_shipment))

    def test_coordinator_alias_method_exists(self) -> None:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        coord = TruffleRecallCoordinator(
            db_path=Path(tmpdir.name) / "alias.sqlite3",
            export_dir=Path(tmpdir.name) / "exp",
        )
        self.addCleanup(coord.ledger.close)
        self.assertIs(
            TruffleRecallCoordinator.create_box_shipping_order,
            TruffleRecallCoordinator.create_box_shipment,
        )
        result = coord.create_box_shipping_order(
            {"request_id": "REQ-ALIAS", "raw_query": "Alba 白松露 150g", "order_utc": "2026-12-05T10:00:00Z"}
        )
        self.assertGreater(result["shipped_grams"], 0)


class TestBoxShipmentHttpAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "http_box.sqlite3"
        self.export_dir = Path(self.tmpdir.name) / "exports"
        self.coord = TruffleRecallCoordinator(db_path=self.db_path, export_dir=self.export_dir)
        self.server = create_server(host="127.0.0.1", port=0, coordinator=self.coord)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.coord.ledger.close()
        self.tmpdir.cleanup()

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_http_create_and_list_orders(self) -> None:
        status, body = self._post(
            "/api/shipment/box-order",
            {"request_id": "REQ-HTTP-BOX", "raw_query": "Alba 白松露 250g", "order_utc": "2026-12-05T10:00:00Z"},
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(body["request_id"], "REQ-HTTP-BOX")
        self.assertGreater(body["shipped_grams"], 0)
        self.assertTrue(body["lines"])

        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/shipment/orders", timeout=5) as resp:
            listing = json.loads(resp.read().decode("utf-8"))
        self.assertGreaterEqual(listing["count"], 1)

    def test_http_broken_chain_returns_409_and_blocks_order(self) -> None:
        status, body = self._post(
            "/api/shipment/box-order",
            {"request_id": "REQ-HTTP-OK", "raw_query": "Alba 白松露 200g", "order_utc": "2026-12-05T10:00:00Z"},
        )
        self.assertEqual(status, 200, body)
        remaining_before = self.coord.box_shipment.lot_remaining_grams("LOT-PERIGORD-2612-04")

        # Tamper with the ledger chain directly.
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute("UPDATE dispatch_slips SET allocated_grams = 1 WHERE slip_id = (SELECT slip_id FROM dispatch_slips LIMIT 1);")
            conn.commit()
        finally:
            conn.close()

        status, body = self._post(
            "/api/shipment/box-order",
            {"request_id": "REQ-HTTP-BLOCKED", "raw_query": "Alba 白松露 200g", "order_utc": "2026-12-05T10:01:00Z"},
        )
        self.assertEqual(status, 409)
        self.assertEqual(body["error"], "LEDGER_CHAIN_BROKEN")
        # Inventory did not move for the blocked request.
        self.assertEqual(
            self.coord.box_shipment.lot_remaining_grams("LOT-PERIGORD-2612-04"),
            remaining_before,
        )

    def test_cli_ship_subcommand_emits_order_json(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli_main([
                "--db-path", str(self.db_path),
                "--export-dir", str(self.export_dir),
                "ship",
                "--query", "Alba 白松露 200g <=4.0℃",
                "--order-utc", "2026-12-05T10:00:00Z",
            ])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertIn("packing_decision", payload)
        self.assertGreater(payload["shipped_grams"], 0)
        self.assertTrue(payload["chain_valid"])


if __name__ == "__main__":
    unittest.main()
