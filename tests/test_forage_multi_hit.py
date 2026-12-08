"""Unit tests for forage_multi_hit three-path retrieval and RRF fusion."""

from __future__ import annotations

import unittest

from truffle_fresh_recall.forage_multi_hit import (
    ForageMultiHitService,
    MultiHitRecallRequest,
    TruffleLotFeature,
)


def _sample_lots() -> list[TruffleLotFeature]:
    return [
        TruffleLotFeature(
            lot_id="LOT-A",
            species="tuber_magnatum",
            origin_region="piedmont_alba",
            terroir_tags=("alba", "piedmont", "white_truffle", "oak", "extra"),
            grade_tier="Extra",
            available_grams=500,
            box_grams=100,
            harvest_utc="2026-12-05T05:00:00Z",
            transit_temp_c=2.5,
            propensity=0.6,
            base_logit=4.0,
            aroma_vector=(0.95, 0.90, 0.80, 0.65, 0.96, 0.85, 0.95, 0.72),
            chef_affinity=0.92,
        ),
        TruffleLotFeature(
            lot_id="LOT-B",
            species="tuber_melanosporum",
            origin_region="perigord",
            terroir_tags=("perigord", "sarlat", "black_truffle", "oak", "first"),
            grade_tier="First",
            available_grams=700,
            box_grams=140,
            harvest_utc="2026-12-05T06:00:00Z",
            transit_temp_c=3.0,
            propensity=0.4,
            base_logit=3.6,
            aroma_vector=(0.82, 0.40, 0.88, 0.82, 0.85, 0.80, 0.88, 0.79),
            chef_affinity=0.80,
        ),
        TruffleLotFeature(
            lot_id="LOT-C",
            species="tuber_indicum",
            origin_region="yunnan_chuxiong",
            terroir_tags=("yunnan", "chuxiong", "pine", "second"),
            grade_tier="Second",
            available_grams=900,
            box_grams=150,
            harvest_utc="2026-12-05T04:00:00Z",
            transit_temp_c=3.6,
            propensity=0.7,
            base_logit=2.1,
            aroma_vector=(0.60, 0.25, 0.52, 0.60, 0.58, 0.70, 0.80, 0.60),
            chef_affinity=0.50,
        ),
    ]


class TestForageMultiHit(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ForageMultiHitService()
        self.lots = _sample_lots()

    def test_three_path_recall_combines_bm25_aroma_and_cf(self) -> None:
        req = MultiHitRecallRequest(
            request_id="REQ-R1",
            chef_id="CHEF-PARIS-09",
            search_terms=("alba", "white_truffle", "oak"),
            species_code="tuber_magnatum",
            origin_regions=("piedmont_alba",),
            desired_aroma=(0.95, 0.88, 0.78, 0.62, 0.95, 0.84, 0.94, 0.70),
            top_k=3,
        )
        result = self.service.search(self.lots, req)
        self.assertFalse(result.empty_corpus)
        self.assertEqual(len(result.hits), 3)
        self.assertEqual(result.hits[0].lot_id, "LOT-A")
        channels = {c.channel for c in result.hits[0].contributions}
        self.assertEqual(channels, {"bm25_origin", "aroma_cosine", "chef_cf"})

    def test_rrf_invariant_to_channel_scaling(self) -> None:
        base_req = MultiHitRecallRequest(
            request_id="REQ-SCALE-1",
            chef_id="CHEF-PARIS-09",
            search_terms=("alba", "perigord", "oak"),
            species_code="any",
            origin_regions=(),
            desired_aroma=(0.95, 0.88, 0.78, 0.62, 0.95, 0.84, 0.94, 0.70),
            top_k=3,
            channel_multipliers=(1.0, 1.0, 1.0),
        )
        scaled_bm25_req = MultiHitRecallRequest(
            request_id="REQ-SCALE-1000X",
            chef_id="CHEF-PARIS-09",
            search_terms=("alba", "perigord", "oak"),
            species_code="any",
            origin_regions=(),
            desired_aroma=(0.95, 0.88, 0.78, 0.62, 0.95, 0.84, 0.94, 0.70),
            top_k=3,
            channel_multipliers=(1000.0, 1.0, 1.0),
        )
        scaled_aroma_req = MultiHitRecallRequest(
            request_id="REQ-SCALE-AROMA",
            chef_id="CHEF-PARIS-09",
            search_terms=("alba", "perigord", "oak"),
            species_code="any",
            origin_regions=(),
            desired_aroma=(0.95, 0.88, 0.78, 0.62, 0.95, 0.84, 0.94, 0.70),
            top_k=3,
            channel_multipliers=(1.0, 5000.0, 1.0),
        )
        res_base = self.service.search(self.lots, base_req)
        res_bm25 = self.service.search(self.lots, scaled_bm25_req)
        res_aroma = self.service.search(self.lots, scaled_aroma_req)

        self.assertEqual([h.lot_id for h in res_base.hits], [h.lot_id for h in res_bm25.hits])
        self.assertEqual([h.lot_id for h in res_base.hits], [h.lot_id for h in res_aroma.hits])
        for h1, h2 in zip(res_base.hits, res_bm25.hits):
            self.assertAlmostEqual(h1.rrf_score, h2.rrf_score, places=12)

    def test_zero_aroma_vector_and_zero_query_norm_safe(self) -> None:
        lots_with_zero = self.lots + [
            TruffleLotFeature(
                lot_id="LOT-ZERO",
                species="tuber_magnatum",
                origin_region="umbria",
                terroir_tags=("umbria",),
                grade_tier="First",
                available_grams=200,
                box_grams=100,
                harvest_utc="2026-12-05T07:00:00Z",
                transit_temp_c=2.9,
                propensity=0.2,
                base_logit=1.5,
                aroma_vector=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                chef_affinity=0.4,
            )
        ]
        req = MultiHitRecallRequest(
            request_id="REQ-ZERO-NORM",
            chef_id="CHEF-MILAN-03",
            search_terms=("umbria",),
            desired_aroma=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            top_k=4,
        )
        res = self.service.search(lots_with_zero, req)
        self.assertEqual(len(res.hits), 4)
        for hit in res.hits:
            for contrib in hit.contributions:
                if contrib.channel == "aroma_cosine":
                    self.assertEqual(contrib.raw_score, 0.0)

    def test_empty_corpus_returns_structured_empty_flag(self) -> None:
        req = MultiHitRecallRequest(
            request_id="REQ-EMPTY",
            chef_id="CHEF-01",
            search_terms=("alba",),
        )
        res = self.service.search([], req)
        self.assertTrue(res.empty_corpus)
        self.assertEqual(res.total_candidates, 0)
        self.assertEqual(res.hits, ())

    def test_chef_cf_differentiates_regional_preference(self) -> None:
        req_shanghai = MultiHitRecallRequest(
            request_id="REQ-CF-SH",
            chef_id="CHEF-SHANGHAI-21",
            search_terms=(),
            origin_regions=("yunnan_chuxiong",),
            top_k=3,
        )
        res = self.service.search(self.lots, req_shanghai)
        cf_scores = {
            hit.lot_id: next(c.raw_score for c in hit.contributions if c.channel == "chef_cf")
            for hit in res.hits
        }
        self.assertGreater(cf_scores["LOT-C"], 0.7)

    def test_top_k_truncation_respected(self) -> None:
        req = MultiHitRecallRequest(
            request_id="REQ-TOPK",
            chef_id="CHEF-PARIS-09",
            search_terms=("oak",),
            top_k=2,
        )
        res = self.service.search(self.lots, req)
        self.assertEqual(len(res.hits), 2)
        self.assertEqual(res.hits[0].final_rank, 1)
        self.assertEqual(res.hits[1].final_rank, 2)


if __name__ == "__main__":
    unittest.main()
