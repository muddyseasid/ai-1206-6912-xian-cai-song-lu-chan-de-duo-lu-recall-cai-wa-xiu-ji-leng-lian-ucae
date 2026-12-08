"""Unit tests for truffle_intent_lexer subpackage."""

from __future__ import annotations

import unittest

from truffle_fresh_recall.truffle_intent_lexer import (
    ChefQueryRequest,
    TruffleIntentLexerService,
)


class TestTruffleIntentLexer(unittest.TestCase):
    def setUp(self) -> None:
        self.lexer = TruffleIntentLexerService()

    def test_nfkc_and_zero_width_span_alignment(self) -> None:
        raw = "\ufeff　Alba 阿尔巴白松露\u200b Extra ０.５ｋｇ "
        intent = self.lexer.parse(
            ChefQueryRequest(
                request_id="Q-LEX-1",
                chef_id="CHEF-PARIS-09",
                raw_query=raw,
                order_utc="2026-12-05T10:00:00Z",
            )
        )
        raw_utf8 = raw.encode("utf-8")
        self.assertGreater(len(intent.token_spans), 0)
        for span in intent.token_spans:
            self.assertEqual(raw[span.char_start : span.char_end], span.token)
            self.assertEqual(
                raw_utf8[span.byte_start : span.byte_end].decode("utf-8"),
                span.token,
            )
        self.assertEqual(intent.species_code, "tuber_magnatum")
        self.assertIn("piedmont_alba", intent.origin_regions)
        self.assertEqual(intent.requested_grams, 500)
        self.assertEqual(intent.grade_tier, "Extra")

    def test_ounce_and_pound_unit_conversion(self) -> None:
        oz_intent = self.lexer.parse(
            ChefQueryRequest(
                request_id="Q-LEX-2",
                chef_id="CHEF-LYON-14",
                raw_query="Perigord Melanosporum 10oz First",
                order_utc="2026-12-05T10:00:00Z",
            )
        )
        lb_intent = self.lexer.parse(
            ChefQueryRequest(
                request_id="Q-LEX-3",
                chef_id="CHEF-LYON-14",
                raw_query="Perigord black truffle 1lb",
                order_utc="2026-12-05T10:00:00Z",
            )
        )
        self.assertEqual(oz_intent.requested_grams, 283)
        self.assertEqual(lb_intent.requested_grams, 454)
        self.assertEqual(oz_intent.species_code, "tuber_melanosporum")

    def test_safe_fallback_defaults_for_sparse_dirty_query(self) -> None:
        intent = self.lexer.parse(
            ChefQueryRequest(
                request_id="Q-LEX-4",
                chef_id="",
                raw_query="  ？？？   ",
                order_utc="not-a-timestamp",
            )
        )
        self.assertTrue(intent.used_fallback_defaults)
        self.assertEqual(intent.species_code, "any")
        self.assertEqual(intent.requested_grams, 250)
        self.assertEqual(intent.grade_tier, "First")
        self.assertEqual(intent.max_temp_c, 4.0)
        self.assertTrue(intent.order_utc.endswith("Z"))
        diag_codes = {d.code for d in intent.diagnostics}
        self.assertIn("FALLBACK_SPECIES_ANY", diag_codes)
        self.assertIn("FALLBACK_WEIGHT_GRAMS", diag_codes)
        self.assertIn("FALLBACK_COLD_TEMP", diag_codes)

    def test_out_of_range_temperature_clamped_to_safe_default(self) -> None:
        intent = self.lexer.parse(
            ChefQueryRequest(
                request_id="Q-LEX-5",
                chef_id="CHEF-01",
                raw_query="Umbria 白松露 300g <=25C",
                order_utc="2026-12-05T12:00:00Z",
            )
        )
        self.assertEqual(intent.max_temp_c, 4.0)
        self.assertIn("CLAMPED_COLD_TEMP", {d.code for d in intent.diagnostics})

    def test_timezone_offset_normalized_to_utc(self) -> None:
        intent = self.lexer.parse(
            ChefQueryRequest(
                request_id="Q-LEX-6",
                chef_id="CHEF-02",
                raw_query="Burgundy 秋松露 400g <=3.0℃",
                order_utc="2026-12-05T18:30:00+08:00",
            )
        )
        self.assertEqual(intent.order_utc, "2026-12-05T10:30:00Z")
        self.assertEqual(intent.max_temp_c, 3.0)
        self.assertEqual(intent.species_code, "tuber_uncinatum")

    def test_overrides_take_precedence_over_text_values(self) -> None:
        intent = self.lexer.parse(
            ChefQueryRequest(
                request_id="Q-LEX-7",
                chef_id="CHEF-03",
                raw_query="Alba 白松露 200g <=3.5℃",
                order_utc="2026-12-05T09:00:00Z",
                requested_grams_override=750,
                max_temp_c_override=2.5,
            )
        )
        self.assertEqual(intent.requested_grams, 750)
        self.assertEqual(intent.max_temp_c, 2.5)


if __name__ == "__main__":
    unittest.main()
