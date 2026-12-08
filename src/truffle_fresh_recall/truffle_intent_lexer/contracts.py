"""Contracts for chef fresh truffle search intent parsing."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TruffleTokenSpan:
    """Single lexical token mapped cleanly to original character and UTF-8 byte offsets."""

    token: str
    normalized: str
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int
    category: str


@dataclass(frozen=True)
class LexerDiagnostic:
    """Non-fatal normalization or fallback notice emitted by the lexer."""

    code: str
    message: str
    applied_default: str


@dataclass(frozen=True)
class ChefQueryRequest:
    """Incoming executive chef procurement query payload."""

    request_id: str
    chef_id: str
    raw_query: str
    order_utc: str = ""
    desired_aroma: tuple[float, ...] = ()
    requested_grams_override: int | None = None
    max_temp_c_override: float | None = None


@dataclass(frozen=True)
class ParsedTruffleIntent:
    """Structured procurement intent with safe fallback defaults and exact spans."""

    request_id: str
    chef_id: str
    raw_query: str
    normalized_query: str
    token_spans: tuple[TruffleTokenSpan, ...]
    species_code: str
    origin_regions: tuple[str, ...]
    search_terms: tuple[str, ...]
    requested_grams: int
    grade_tier: str
    max_temp_c: float
    order_utc: str
    desired_aroma: tuple[float, ...]
    diagnostics: tuple[LexerDiagnostic, ...] = field(default_factory=tuple)
    used_fallback_defaults: bool = False
