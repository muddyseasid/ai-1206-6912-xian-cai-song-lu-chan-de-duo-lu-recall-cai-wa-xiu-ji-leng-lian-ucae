"""Lexical parser for fresh truffle chef queries with NFKC span mapping and safe fallbacks."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone

from .contracts import (
    ChefQueryRequest,
    LexerDiagnostic,
    ParsedTruffleIntent,
    TruffleTokenSpan,
)

ZERO_WIDTH_CHARS = {"\ufeff", "\u200b", "\u200c", "\u200d", "\u2060"}

SPECIES_ALIASES: dict[str, str] = {
    "白松露": "tuber_magnatum",
    "阿尔巴白松露": "tuber_magnatum",
    "magnatum": "tuber_magnatum",
    "white_truffle": "tuber_magnatum",
    "tartufo_bianco": "tuber_magnatum",
    "黑松露": "tuber_melanosporum",
    "佩里戈尔黑松露": "tuber_melanosporum",
    "melanosporum": "tuber_melanosporum",
    "black_truffle": "tuber_melanosporum",
    "truffe_noire": "tuber_melanosporum",
    "秋松露": "tuber_uncinatum",
    "勃艮第松露": "tuber_uncinatum",
    "uncinatum": "tuber_uncinatum",
    "autumn_truffle": "tuber_uncinatum",
    "夏松露": "tuber_aestivum",
    "aestivum": "tuber_aestivum",
    "summer_truffle": "tuber_aestivum",
    "云南黑松露": "tuber_indicum",
    "楚雄黑松露": "tuber_indicum",
    "indicum": "tuber_indicum",
}

ORIGIN_ALIASES: dict[str, str] = {
    "alba": "piedmont_alba",
    "阿尔巴": "piedmont_alba",
    "piedmont": "piedmont_alba",
    "皮埃蒙特": "piedmont_alba",
    "langhe": "piedmont_alba",
    "perigord": "perigord",
    "佩里戈尔": "perigord",
    "sarlat": "perigord",
    "quercy": "perigord",
    "umbria": "umbria",
    "翁布里亚": "umbria",
    "norcia": "umbria",
    "诺尔恰": "umbria",
    "burgundy": "burgundy",
    "勃艮第": "burgundy",
    "yunnan": "yunnan_chuxiong",
    "chuxiong": "yunnan_chuxiong",
    "楚雄": "yunnan_chuxiong",
    "云南": "yunnan_chuxiong",
}

GRADE_ALIASES: dict[str, str] = {
    "extra": "Extra",
    "特级": "Extra",
    "first": "First",
    "一级": "First",
    "second": "Second",
    "二级": "Second",
    "pieces": "Pieces",
    "碎块": "Pieces",
}

WEIGHT_PATTERN = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*(kg|g|oz|lb|克|千克|公斤)")
TEMP_PATTERN = re.compile(r"(?i)(?:<=|<|max|temp|冷链|温度)?\s*(-?\d+(?:\.\d+)?)\s*(?:℃|°c|c\b)")
DEFAULT_AROMA_PROFILE = (0.85, 0.55, 0.75, 0.70, 0.85, 0.80, 0.88, 0.72)


class TruffleIntentLexerService:
    """Parses raw culinary queries into normalized truffle retrieval constraints."""

    DEFAULT_GRAMS = 250
    DEFAULT_GRADE = "First"
    DEFAULT_MAX_TEMP_C = 4.0

    def clean_with_char_map(self, raw_query: str) -> tuple[str, list[tuple[int, int]]]:
        """Apply NFKC normalization and strip zero-width chars while tracking raw char ranges."""
        normalized_chars: list[str] = []
        raw_ranges: list[tuple[int, int]] = []
        for idx, ch in enumerate(raw_query):
            if ch in ZERO_WIDTH_CHARS:
                continue
            folded = unicodedata.normalize("NFKC", ch)
            if not folded:
                continue
            for out_ch in folded:
                normalized_chars.append(out_ch)
                raw_ranges.append((idx, idx + 1))
        return "".join(normalized_chars), raw_ranges

    @staticmethod
    def _utf8_byte_offsets(raw_query: str) -> list[int]:
        offsets = [0]
        acc = 0
        for ch in raw_query:
            acc += len(ch.encode("utf-8"))
            offsets.append(acc)
        return offsets

    def _tokenize_with_spans(
        self,
        raw_query: str,
        normalized: str,
        raw_ranges: list[tuple[int, int]],
    ) -> tuple[TruffleTokenSpan, ...]:
        byte_offsets = self._utf8_byte_offsets(raw_query)
        spans: list[TruffleTokenSpan] = []
        token_re = re.compile(r"[A-Za-z0-9_.\-]+|[\u4e00-\u9fff]+")
        for match in token_re.finditer(normalized):
            n_start, n_end = match.span()
            if n_start >= len(raw_ranges) or n_end - 1 >= len(raw_ranges):
                continue
            char_start = raw_ranges[n_start][0]
            char_end = raw_ranges[n_end - 1][1]
            raw_slice = raw_query[char_start:char_end]
            norm_tok = match.group(0).lower()
            category = self._classify_token(norm_tok)
            spans.append(
                TruffleTokenSpan(
                    token=raw_slice,
                    normalized=norm_tok,
                    char_start=char_start,
                    char_end=char_end,
                    byte_start=byte_offsets[char_start],
                    byte_end=byte_offsets[char_end],
                    category=category,
                )
            )
        return tuple(spans)

    @staticmethod
    def _classify_token(norm_tok: str) -> str:
        if any(alias in norm_tok for alias in SPECIES_ALIASES):
            return "species"
        if any(alias in norm_tok for alias in ORIGIN_ALIASES):
            return "origin"
        if norm_tok in GRADE_ALIASES:
            return "grade"
        if WEIGHT_PATTERN.fullmatch(norm_tok):
            return "weight"
        return "term"

    @staticmethod
    def _extract_species(tokens: tuple[TruffleTokenSpan, ...], normalized_lower: str) -> str:
        for alias in sorted(SPECIES_ALIASES, key=len, reverse=True):
            if alias in normalized_lower:
                return SPECIES_ALIASES[alias]
        for span in tokens:
            if span.normalized in SPECIES_ALIASES:
                return SPECIES_ALIASES[span.normalized]
        return "any"

    @staticmethod
    def _extract_origins(tokens: tuple[TruffleTokenSpan, ...], normalized_lower: str) -> tuple[str, ...]:
        found: list[str] = []
        for alias in sorted(ORIGIN_ALIASES, key=len, reverse=True):
            if alias in normalized_lower:
                canonical = ORIGIN_ALIASES[alias]
                if canonical not in found:
                    found.append(canonical)
        for span in tokens:
            if span.normalized in ORIGIN_ALIASES:
                canonical = ORIGIN_ALIASES[span.normalized]
                if canonical not in found:
                    found.append(canonical)
        return tuple(found)

    def _extract_grams(
        self,
        normalized_lower: str,
        override: int | None,
        diagnostics: list[LexerDiagnostic],
    ) -> int:
        if override is not None and override > 0:
            return int(override)
        match = WEIGHT_PATTERN.search(normalized_lower)
        if match:
            value = float(match.group(1))
            unit = match.group(2).lower()
            multiplier = {
                "g": 1.0,
                "克": 1.0,
                "kg": 1000.0,
                "千克": 1000.0,
                "公斤": 1000.0,
                "oz": 28.3495,
                "lb": 453.592,
            }.get(unit, 1.0)
            grams = max(1, int(round(value * multiplier)))
            return grams
        diagnostics.append(
            LexerDiagnostic(
                code="FALLBACK_WEIGHT_GRAMS",
                message="No explicit truffle weight unit found; applied safe default.",
                applied_default=f"{self.DEFAULT_GRAMS}g",
            )
        )
        return self.DEFAULT_GRAMS

    def _extract_grade(
        self,
        tokens: tuple[TruffleTokenSpan, ...],
        normalized_lower: str,
        diagnostics: list[LexerDiagnostic],
    ) -> str:
        for span in tokens:
            if span.normalized in GRADE_ALIASES:
                return GRADE_ALIASES[span.normalized]
        for alias, grade in GRADE_ALIASES.items():
            if alias in normalized_lower:
                return grade
        diagnostics.append(
            LexerDiagnostic(
                code="FALLBACK_GRADE_TIER",
                message="No explicit grade tier specified; defaulted to First grade.",
                applied_default=self.DEFAULT_GRADE,
            )
        )
        return self.DEFAULT_GRADE

    def _extract_max_temp(
        self,
        normalized_lower: str,
        override: float | None,
        diagnostics: list[LexerDiagnostic],
    ) -> float:
        if override is not None:
            return max(-2.0, min(10.0, float(override)))
        match = TEMP_PATTERN.search(normalized_lower)
        if match:
            parsed = float(match.group(1))
            if -2.0 <= parsed <= 10.0:
                return parsed
            diagnostics.append(
                LexerDiagnostic(
                    code="CLAMPED_COLD_TEMP",
                    message=f"Requested thermal limit {parsed}C outside safe bounds; restored default.",
                    applied_default=f"{self.DEFAULT_MAX_TEMP_C}C",
                )
            )
            return self.DEFAULT_MAX_TEMP_C
        diagnostics.append(
            LexerDiagnostic(
                code="FALLBACK_COLD_TEMP",
                message="No explicit thermal threshold found; enforced cold-chain limit 4.0C.",
                applied_default=f"{self.DEFAULT_MAX_TEMP_C}C",
            )
        )
        return self.DEFAULT_MAX_TEMP_C

    @staticmethod
    def _normalize_order_utc(order_utc: str, diagnostics: list[LexerDiagnostic]) -> str:
        text = (order_utc or "").strip()
        if text:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                pass
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        diagnostics.append(
            LexerDiagnostic(
                code="FALLBACK_ORDER_UTC",
                message="Missing or invalid order timestamp; defaulted to current UTC time.",
                applied_default=now_str,
            )
        )
        return now_str

    def parse(self, request: ChefQueryRequest) -> ParsedTruffleIntent:
        """Parse a chef's raw query with full/half-width cleaning and safe fallback defaults."""
        raw_query = request.raw_query or ""
        normalized, raw_ranges = self.clean_with_char_map(raw_query)
        normalized_lower = normalized.lower()
        spans = self._tokenize_with_spans(raw_query, normalized, raw_ranges)
        diagnostics: list[LexerDiagnostic] = []

        species_code = self._extract_species(spans, normalized_lower)
        if species_code == "any":
            diagnostics.append(
                LexerDiagnostic(
                    code="FALLBACK_SPECIES_ANY",
                    message="Species alias not recognized; broadened species filter to any.",
                    applied_default="any",
                )
            )
        origin_regions = self._extract_origins(spans, normalized_lower)
        requested_grams = self._extract_grams(normalized_lower, request.requested_grams_override, diagnostics)
        grade_tier = self._extract_grade(spans, normalized_lower, diagnostics)
        max_temp_c = self._extract_max_temp(normalized_lower, request.max_temp_c_override, diagnostics)
        order_utc = self._normalize_order_utc(request.order_utc, diagnostics)

        search_terms: list[str] = []
        for span in spans:
            if span.normalized and span.normalized not in search_terms:
                search_terms.append(span.normalized)
        for origin in origin_regions:
            for part in origin.split("_"):
                if part not in search_terms:
                    search_terms.append(part)
        if species_code != "any" and species_code not in search_terms:
            search_terms.append(species_code)
        if grade_tier.lower() not in search_terms:
            search_terms.append(grade_tier.lower())

        aroma = tuple(float(v) for v in request.desired_aroma) if request.desired_aroma else DEFAULT_AROMA_PROFILE

        return ParsedTruffleIntent(
            request_id=request.request_id,
            chef_id=request.chef_id or "CHEF-UNKNOWN",
            raw_query=raw_query,
            normalized_query=" ".join(normalized.split()),
            token_spans=spans,
            species_code=species_code,
            origin_regions=origin_regions,
            search_terms=tuple(search_terms),
            requested_grams=requested_grams,
            grade_tier=grade_tier,
            max_temp_c=max_temp_c,
            order_utc=order_utc,
            desired_aroma=aroma,
            diagnostics=tuple(diagnostics),
            used_fallback_defaults=bool(diagnostics),
        )
