"""Unit tests for lot_quota_divider Decimal Hamilton quota conservation."""

from __future__ import annotations

import unittest

from truffle_fresh_recall.lot_quota_divider import (
    LotQuotaDividerService,
    LotSupplyBucket,
    QuotaAllocationRequest,
)


class TestLotQuotaDivider(unittest.TestCase):
    def setUp(self) -> None:
        self.divider = LotQuotaDividerService()

    def test_conservation_with_awkward_ratios_and_caps(self) -> None:
        buckets = (
            LotSupplyBucket("LOT-1", "piedmont_alba", "Extra", available_grams=100, box_grams=50, score_weight=0.71, priority_rank=1),
            LotSupplyBucket("LOT-2", "perigord", "First", available_grams=500, box_grams=100, score_weight=0.17, priority_rank=2),
            LotSupplyBucket("LOT-3", "umbria", "First", available_grams=500, box_grams=100, score_weight=0.12, priority_rank=3),
        )
        receipt = self.divider.allocate(
            QuotaAllocationRequest(
                request_id="QUOTA-CAP-1",
                target_total_units=333,
                unit_mode="grams",
                buckets=buckets,
            )
        )
        self.assertTrue(receipt.conservation_ok)
        self.assertEqual(receipt.total_allocated_units, 333)
        self.assertEqual(sum(a.allocated_grams for a in receipt.allocations), 333)
        alloc_map = {a.lot_id: a.allocated_grams for a in receipt.allocations}
        self.assertEqual(alloc_map["LOT-1"], 100)
        self.assertLessEqual(alloc_map["LOT-2"], 500)
        self.assertLessEqual(alloc_map["LOT-3"], 500)

    def test_exact_thirds_without_rounding_loss(self) -> None:
        buckets = (
            LotSupplyBucket("LOT-A", "alba", "Extra", available_grams=500, box_grams=100, score_weight=1.0, priority_rank=1),
            LotSupplyBucket("LOT-B", "perigord", "First", available_grams=500, box_grams=100, score_weight=1.0, priority_rank=2),
            LotSupplyBucket("LOT-C", "umbria", "First", available_grams=500, box_grams=100, score_weight=1.0, priority_rank=3),
        )
        receipt = self.divider.allocate(
            QuotaAllocationRequest(
                request_id="QUOTA-100",
                target_total_units=100,
                unit_mode="grams",
                buckets=buckets,
            )
        )
        self.assertTrue(receipt.conservation_ok)
        self.assertEqual(receipt.total_allocated_grams, 100)
        grams = [a.allocated_grams for a in receipt.allocations]
        self.assertEqual(grams, [34, 33, 33])

    def test_box_mode_allocates_integer_boxes_and_derives_grams(self) -> None:
        buckets = (
            LotSupplyBucket("LOT-BOX-1", "alba", "Extra", available_grams=480, box_grams=120, score_weight=0.6, priority_rank=1),
            LotSupplyBucket("LOT-BOX-2", "perigord", "First", available_grams=600, box_grams=150, score_weight=0.4, priority_rank=2),
        )
        receipt = self.divider.allocate(
            QuotaAllocationRequest(
                request_id="QUOTA-BOX",
                target_total_units=5,
                unit_mode="boxes",
                buckets=buckets,
            )
        )
        self.assertTrue(receipt.conservation_ok)
        self.assertEqual(receipt.total_allocated_units, 5)
        self.assertEqual(receipt.total_allocated_boxes, 5)
        self.assertEqual(sum(a.allocated_boxes for a in receipt.allocations), 5)

    def test_excess_demand_caps_at_total_supply_and_reports_shortfall(self) -> None:
        buckets = (
            LotSupplyBucket("LOT-S1", "alba", "Extra", available_grams=120, box_grams=60, score_weight=0.5, priority_rank=1),
            LotSupplyBucket("LOT-S2", "perigord", "First", available_grams=80, box_grams=40, score_weight=0.5, priority_rank=2),
        )
        receipt = self.divider.allocate(
            QuotaAllocationRequest(
                request_id="QUOTA-SHORTFALL",
                target_total_units=500,
                unit_mode="grams",
                buckets=buckets,
            )
        )
        self.assertTrue(receipt.conservation_ok)
        self.assertEqual(receipt.effective_target_units, 200)
        self.assertEqual(receipt.total_allocated_grams, 200)
        self.assertEqual(receipt.shortfall_units, 300)

    def test_zero_weights_fall_back_to_uniform_split(self) -> None:
        buckets = (
            LotSupplyBucket("LOT-Z1", "alba", "Extra", available_grams=300, box_grams=100, score_weight=0.0, priority_rank=1),
            LotSupplyBucket("LOT-Z2", "perigord", "First", available_grams=300, box_grams=100, score_weight=0.0, priority_rank=2),
        )
        receipt = self.divider.allocate(
            QuotaAllocationRequest(
                request_id="QUOTA-ZERO-W",
                target_total_units=101,
                unit_mode="grams",
                buckets=buckets,
            )
        )
        self.assertTrue(receipt.conservation_ok)
        self.assertEqual(receipt.total_allocated_grams, 101)
        self.assertEqual([a.allocated_grams for a in receipt.allocations], [51, 50])

    def test_zero_demand_or_empty_buckets_safe(self) -> None:
        empty_res = self.divider.allocate(
            QuotaAllocationRequest(request_id="QUOTA-EMPTY", target_total_units=100, buckets=())
        )
        self.assertEqual(empty_res.total_allocated_units, 0)
        self.assertEqual(empty_res.shortfall_units, 100)
        self.assertTrue(empty_res.conservation_ok)


if __name__ == "__main__":
    unittest.main()
