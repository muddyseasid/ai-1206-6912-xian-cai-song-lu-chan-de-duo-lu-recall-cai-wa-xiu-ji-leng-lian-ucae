"""Unit tests for truffle_eval_probe Recall@K, NDCG@K, MRR, and empty-bucket safety."""

from __future__ import annotations

import math
import unittest

from truffle_fresh_recall.truffle_eval_probe import (
    EvalBucketStatus,
    EvalQueryCase,
    TruffleEvalProbeService,
)


class TestTruffleEvalProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = TruffleEvalProbeService()

    def test_zero_relevant_and_empty_predictions_safe(self) -> None:
        cases = (
            EvalQueryCase(
                query_id="Q-EMPTY-REL",
                predicted_lot_ids=("LOT-1", "LOT-2"),
                relevant_lot_ids=(),
                banned_lot_ids=(),
                intercepted_lot_ids=(),
            ),
            EvalQueryCase(
                query_id="Q-EMPTY-PRED",
                predicted_lot_ids=(),
                relevant_lot_ids=("LOT-1",),
                banned_lot_ids=("LOT-BAN-1",),
                intercepted_lot_ids=(),
            ),
        )
        report = self.probe.evaluate_suite(cases, top_k=3)
        self.assertEqual(report.empty_relevant_count, 1)
        self.assertEqual(report.empty_predictions_count, 1)
        self.assertEqual(report.no_banned_lots_count, 1)
        self.assertEqual(report.valid_retrieval_queries, 1)
        self.assertEqual(report.macro_recall_at_k, 0.0)
        self.assertEqual(report.macro_ndcg_at_k, 0.0)
        self.assertEqual(report.breakdowns[0].status, EvalBucketStatus.EMPTY_RELEVANT_SET)
        self.assertEqual(report.breakdowns[0].ban_status, "NO_BANNED_LOTS")
        self.assertEqual(report.breakdowns[1].status, EvalBucketStatus.EMPTY_PREDICTIONS)

    def test_all_negative_bucket_distinguished_from_valid_hits(self) -> None:
        case = EvalQueryCase(
            query_id="Q-ALL-NEG",
            predicted_lot_ids=("LOT-X", "LOT-Y", "LOT-Z"),
            relevant_lot_ids=("LOT-GOLD",),
            banned_lot_ids=("LOT-B1", "LOT-B2"),
            intercepted_lot_ids=("LOT-B1",),
        )
        bd = self.probe.evaluate_case(case, top_k=3)
        self.assertEqual(bd.status, EvalBucketStatus.ALL_NEGATIVE_BUCKET)
        self.assertEqual(bd.recall_at_k, 0.0)
        self.assertEqual(bd.ndcg_at_k, 0.0)
        self.assertEqual(bd.mrr, 0.0)
        self.assertAlmostEqual(bd.ban_intercept_rate, 0.5, places=6)

    def test_perfect_ranking_yields_unit_metrics(self) -> None:
        case = EvalQueryCase(
            query_id="Q-PERFECT",
            predicted_lot_ids=("LOT-1", "LOT-2", "LOT-3"),
            relevant_lot_ids=("LOT-1", "LOT-2"),
            banned_lot_ids=("LOT-BAN",),
            intercepted_lot_ids=("LOT-BAN",),
        )
        bd = self.probe.evaluate_case(case, top_k=3)
        self.assertEqual(bd.status, EvalBucketStatus.OK)
        self.assertAlmostEqual(bd.recall_at_k, 1.0, places=9)
        self.assertAlmostEqual(bd.ndcg_at_k, 1.0, places=9)
        self.assertAlmostEqual(bd.mrr, 1.0, places=9)
        self.assertAlmostEqual(bd.ban_intercept_rate, 1.0, places=9)

    def test_partial_hit_ndcg_and_mrr_calculation(self) -> None:
        case = EvalQueryCase(
            query_id="Q-PARTIAL",
            predicted_lot_ids=("LOT-MISS", "LOT-HIT-2", "LOT-MISS-2"),
            relevant_lot_ids=("LOT-HIT-2", "LOT-UNSEEN"),
        )
        bd = self.probe.evaluate_case(case, top_k=3)
        expected_dcg = 1.0 / math.log2(3.0)
        expected_idcg = (1.0 / math.log2(2.0)) + (1.0 / math.log2(3.0))
        self.assertAlmostEqual(bd.recall_at_k, 0.5, places=9)
        self.assertAlmostEqual(bd.ndcg_at_k, expected_dcg / expected_idcg, places=9)
        self.assertAlmostEqual(bd.mrr, 0.5, places=9)

    def test_duplicate_predictions_deduplicated_before_cutoff(self) -> None:
        case = EvalQueryCase(
            query_id="Q-DEDUP",
            predicted_lot_ids=("LOT-1", "LOT-1", "LOT-2"),
            relevant_lot_ids=("LOT-1", "LOT-2"),
        )
        bd = self.probe.evaluate_case(case, top_k=2)
        self.assertEqual(bd.hit_count, 2)
        self.assertAlmostEqual(bd.recall_at_k, 1.0, places=9)

    def test_empty_suite_returns_clean_zeros(self) -> None:
        report = self.probe.evaluate_suite((), top_k=5)
        self.assertEqual(report.total_queries, 0)
        self.assertEqual(report.macro_recall_at_k, 0.0)
        self.assertEqual(report.macro_ndcg_at_k, 0.0)
        self.assertEqual(report.micro_ban_intercept_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
