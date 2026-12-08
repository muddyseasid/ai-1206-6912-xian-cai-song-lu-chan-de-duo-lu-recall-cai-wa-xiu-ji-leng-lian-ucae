"""Unit tests for aroma_ips_ranker IPS debiasing, LogSumExp stability, and batch invariance."""

from __future__ import annotations

import math
import unittest

from truffle_fresh_recall.aroma_ips_ranker import (
    AromaIpsRankerService,
    RankCandidate,
    RankingBatchRequest,
)


class TestAromaIpsRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.ranker = AromaIpsRankerService()

    def test_extreme_logits_shifted_logsumexp_matches_decimal_oracle(self) -> None:
        extreme_logits = [500.0, 498.5, -500.0, 0.0]
        lse = self.ranker.stable_logsumexp(extreme_logits)
        oracle = self.ranker.decimal_logsumexp_oracle(extreme_logits)
        probs = self.ranker.stable_softmax(extreme_logits)

        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - oracle), 1e-6)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertTrue(all(math.isfinite(p) for p in probs))

    def test_negative_extreme_logits_avoid_zero_division(self) -> None:
        neg_logits = [-500.0, -502.0, -499.0]
        probs = self.ranker.stable_softmax(neg_logits)
        lse = self.ranker.stable_logsumexp(neg_logits)
        oracle = self.ranker.decimal_logsumexp_oracle(neg_logits)

        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - oracle), 1e-6)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertGreater(probs[2], probs[0])

    def test_batch_invariance_single_vs_mixed_batch(self) -> None:
        target = RankCandidate(
            lot_id="LOT-TARGET",
            base_logit=4.0,
            rrf_score=0.048,
            propensity=0.25,
            aroma_readings=(0.9, 0.8, 0.7, 0.0, 0.0, 0.0),
            reading_mask=(True, True, True, False, False, False),
            freshness_hours=6.0,
        )
        distractors = [
            RankCandidate(
                lot_id=f"LOT-PAD-{i}",
                base_logit=float(i * 100 - 200),
                rrf_score=0.02,
                propensity=0.8,
                aroma_readings=(0.5,) * (i + 2),
                reading_mask=(True,) * (i + 2),
                freshness_hours=24.0,
            )
            for i in range(7)
        ]

        single_res = self.ranker.rank_batch(
            RankingBatchRequest(
                request_id="SINGLE",
                config_hash="cfg-inv",
                candidates=(target,),
            )
        )
        self.ranker.invalidate_cache("cfg-inv", reason="fresh_pass")
        mixed_res = self.ranker.rank_batch(
            RankingBatchRequest(
                request_id="MIXED-8",
                config_hash="cfg-inv",
                candidates=tuple([target] + distractors),
            )
        )
        single_item = single_res.ranked_lots[0]
        mixed_item = next(r for r in mixed_res.ranked_lots if r.lot_id == "LOT-TARGET")

        self.assertLess(abs(single_item.raw_utility - mixed_item.raw_utility), 1e-9)
        self.assertLess(abs(single_item.ips_weighted_utility - mixed_item.ips_weighted_utility), 1e-9)
        self.assertLess(abs(single_item.masked_aroma_mean - mixed_item.masked_aroma_mean), 1e-9)

    def test_ips_propensity_clamping_bounds_tail_weights(self) -> None:
        w_zero = self.ranker.compute_ips_weight(0.0, min_propensity=0.05, cap_weight=10.0)
        w_tiny = self.ranker.compute_ips_weight(0.01, min_propensity=0.05, cap_weight=10.0)
        w_high = self.ranker.compute_ips_weight(0.80, min_propensity=0.05, cap_weight=10.0)
        self.assertEqual(w_zero, 10.0)
        self.assertEqual(w_tiny, 10.0)
        self.assertAlmostEqual(w_high, 1.25, places=6)

    def test_ips_debiasing_lifts_underexposed_high_quality_lot(self) -> None:
        popular_mid = RankCandidate(
            lot_id="LOT-POPULAR",
            base_logit=3.5,
            rrf_score=0.04,
            propensity=0.90,
            aroma_readings=(0.8, 0.8),
            reading_mask=(True, True),
        )
        tail_gem = RankCandidate(
            lot_id="LOT-TAIL-GEM",
            base_logit=3.4,
            rrf_score=0.04,
            propensity=0.10,
            aroma_readings=(0.8, 0.8),
            reading_mask=(True, True),
        )
        res = self.ranker.rank_batch(
            RankingBatchRequest(
                request_id="IPS-LIFT",
                config_hash="cfg-ips",
                candidates=(popular_mid, tail_gem),
            )
        )
        self.assertEqual(res.ranked_lots[0].lot_id, "LOT-TAIL-GEM")

    def test_empty_batch_and_cache_invalidation(self) -> None:
        empty_res = self.ranker.rank_batch(
            RankingBatchRequest(request_id="EMPTY", config_hash="cfg-e", candidates=())
        )
        self.assertTrue(empty_res.empty_batch)
        self.assertEqual(empty_res.ranked_lots, ())

        cand = RankCandidate("LOT-1", 2.0, 0.03, 0.5, (0.8,), (True,))
        r1 = self.ranker.rank_batch(RankingBatchRequest("C1", "cfg-1", (cand,)))
        r2 = self.ranker.rank_batch(RankingBatchRequest("C2", "cfg-1", (cand,)))
        self.assertFalse(r1.ranked_lots[0].from_cache)
        self.assertTrue(r2.ranked_lots[0].from_cache)
        cleared = self.ranker.invalidate_cache("cfg-2", reason="policy_change")
        self.assertEqual(cleared, 1)


if __name__ == "__main__":
    unittest.main()
