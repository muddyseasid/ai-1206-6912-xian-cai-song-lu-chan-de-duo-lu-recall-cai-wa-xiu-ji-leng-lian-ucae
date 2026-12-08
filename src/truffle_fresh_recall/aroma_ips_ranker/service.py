"""IPS-debiased ranking with shifted LogSumExp stability and strict batch invariance."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext

from .contracts import (
    RankCandidate,
    RankedTruffleLot,
    RankingBatchRequest,
    RankingBatchResult,
)


class AromaIpsRankerService:
    """Computes IPS-debiased, extreme-logit-safe, and batch-invariant scores for truffle lots."""

    def __init__(self) -> None:
        self._utility_cache: dict[tuple[str, str, float, float, float, tuple[float, ...], tuple[bool, ...]], tuple[float, float, float, float]] = {}
        self._active_config_hash: str = ""
        self._invalidation_count: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    def invalidate_cache(self, new_config_hash: str, reason: str = "policy_update") -> int:
        """Purge cached candidate utility records when upstream policy config_hash changes."""
        cleared = len(self._utility_cache)
        self._utility_cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return cleared

    def cache_stats(self) -> dict[str, int | str]:
        """Return ranker cache metrics for invalidation verification."""
        return {
            "active_config_hash": self._active_config_hash,
            "entries": len(self._utility_cache),
            "invalidation_count": self._invalidation_count,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    @staticmethod
    def compute_ips_weight(propensity: float, min_propensity: float = 0.05, cap_weight: float = 10.0) -> float:
        """Compute bounded Inverse Propensity Scoring weight."""
        safe_floor = max(1e-6, float(min_propensity))
        p = float(propensity) if math.isfinite(propensity) else safe_floor
        bounded_p = max(safe_floor, p)
        return min(float(cap_weight), 1.0 / bounded_p)

    @staticmethod
    def stable_logsumexp(logits: list[float] | tuple[float, ...]) -> float:
        """Compute log(sum(exp(x))) via max-shift to avoid overflow/underflow on +/-500 logits."""
        if not logits:
            return 0.0
        finite_logits = [float(x) if math.isfinite(x) else -1e9 for x in logits]
        max_x = max(finite_logits)
        sum_exp = sum(math.exp(x - max_x) for x in finite_logits)
        return max_x + math.log(sum_exp)

    @staticmethod
    def stable_softmax(logits: list[float] | tuple[float, ...], temperature: float = 1.0) -> list[float]:
        """Compute numerically stable softmax probabilities for arbitrary logit magnitudes."""
        if not logits:
            return []
        temp = max(1e-4, float(temperature))
        scaled = [(float(x) if math.isfinite(x) else -1e9) / temp for x in logits]
        max_x = max(scaled)
        exps = [math.exp(x - max_x) for x in scaled]
        denom = sum(exps)
        if denom <= 0.0 or not math.isfinite(denom):
            return [1.0 / len(logits)] * len(logits)
        return [val / denom for val in exps]

    @staticmethod
    def decimal_logsumexp_oracle(logits: list[float] | tuple[float, ...], precision: int = 80) -> float:
        """High-precision Decimal reference LogSumExp for numerical parity checks."""
        if not logits:
            return 0.0
        getcontext().prec = precision
        dec_vals = [Decimal(str(float(x))) for x in logits]
        max_d = max(dec_vals)
        acc = Decimal(0)
        for val in dec_vals:
            acc += (val - max_d).exp()
        res = max_d + acc.ln()
        return float(res)

    @staticmethod
    def _masked_aroma_mean(readings: tuple[float, ...], mask: tuple[bool, ...]) -> float:
        if not readings:
            return 0.0
        if not mask:
            valid = [float(x) for x in readings if math.isfinite(x)]
            return sum(valid) / len(valid) if valid else 0.0
        limit = min(len(readings), len(mask))
        valid = [float(readings[i]) for i in range(limit) if mask[i] and math.isfinite(readings[i])]
        if not valid:
            return 0.0
        return sum(valid) / len(valid)

    def _score_single_invariant(
        self,
        candidate: RankCandidate,
        config_hash: str,
        min_propensity: float,
        cap_weight: float,
    ) -> tuple[float, float, float, float, bool]:
        """Score a candidate using strictly self-contained per-lot features (batch-invariant)."""
        cache_key = (
            config_hash,
            candidate.lot_id,
            round(candidate.base_logit, 8),
            round(candidate.rrf_score, 8),
            round(candidate.propensity, 8),
            tuple(round(v, 6) for v in candidate.aroma_readings),
            tuple(bool(m) for m in candidate.reading_mask),
        )
        cached = self._utility_cache.get(cache_key)
        if cached is not None:
            self._cache_hits += 1
            ips_w, raw_u, ips_u, masked_mean = cached
            return ips_w, raw_u, ips_u, masked_mean, True

        self._cache_misses += 1
        masked_mean = self._masked_aroma_mean(candidate.aroma_readings, candidate.reading_mask)
        freshness_bonus = max(-1.0, min(1.0, 1.0 - max(0.0, candidate.freshness_hours) / 72.0))
        raw_utility = (
            float(candidate.base_logit)
            + 2.5 * float(candidate.rrf_score)
            + 0.45 * masked_mean
            + 0.25 * freshness_bonus
        )
        ips_weight = self.compute_ips_weight(candidate.propensity, min_propensity, cap_weight)
        # Apply bounded IPS multiplier gently around log-utility so extreme logits keep relative separation.
        ips_weighted_utility = raw_utility + math.log(ips_weight)
        self._utility_cache[cache_key] = (ips_weight, raw_utility, ips_weighted_utility, masked_mean)
        return ips_weight, raw_utility, ips_weighted_utility, masked_mean, False

    def rank_batch(self, request: RankingBatchRequest) -> RankingBatchResult:
        """Rank compliant truffle lots with IPS debiasing and stable probability calibration."""
        if self._active_config_hash and self._active_config_hash != request.config_hash:
            self.invalidate_cache(request.config_hash, reason="config_hash_mismatch")
        elif not self._active_config_hash:
            self._active_config_hash = request.config_hash

        if not request.candidates:
            return RankingBatchResult(
                request_id=request.request_id,
                config_hash=request.config_hash,
                log_partition=0.0,
                ranked_lots=(),
                empty_batch=True,
            )

        scored: list[tuple[RankCandidate, float, float, float, float, bool]] = []
        for cand in request.candidates:
            ips_w, raw_u, ips_u, masked_mean, hit = self._score_single_invariant(
                cand,
                request.config_hash,
                request.min_propensity,
                request.cap_weight,
            )
            scored.append((cand, ips_w, raw_u, ips_u, masked_mean, hit))

        utilities = [row[3] for row in scored]
        log_z = self.stable_logsumexp(utilities)
        probs = self.stable_softmax(utilities, temperature=request.temperature)

        combined = [
            (cand, ips_w, raw_u, ips_u, prob, masked_mean, hit)
            for (cand, ips_w, raw_u, ips_u, masked_mean, hit), prob in zip(scored, probs)
        ]
        combined.sort(key=lambda item: (-item[3], item[0].lot_id))

        ranked: list[RankedTruffleLot] = []
        for idx, (cand, ips_w, raw_u, ips_u, prob, masked_mean, hit) in enumerate(combined, 1):
            ranked.append(
                RankedTruffleLot(
                    lot_id=cand.lot_id,
                    rank_position=idx,
                    ips_weight=ips_w,
                    raw_utility=raw_u,
                    ips_weighted_utility=ips_u,
                    calibrated_prob=prob,
                    masked_aroma_mean=masked_mean,
                    from_cache=hit,
                )
            )

        return RankingBatchResult(
            request_id=request.request_id,
            config_hash=request.config_hash,
            log_partition=log_z,
            ranked_lots=tuple(ranked),
            empty_batch=False,
        )
