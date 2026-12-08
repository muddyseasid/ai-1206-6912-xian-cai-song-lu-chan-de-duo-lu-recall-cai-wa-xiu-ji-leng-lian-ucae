"""Three-path heterogeneous recall (Origin BM25 + Aroma Cosine + Chef CF) with RRF fusion."""

from __future__ import annotations

import math
from collections import Counter

from .contracts import (
    ChannelContribution,
    MultiHitRecallRequest,
    MultiHitRecallResult,
    RecallHit,
    TruffleLotFeature,
)


class ForageMultiHitService:
    """Fuses origin lexical BM25, 8-D freshness aroma cosine, and chef repeat-order CF."""

    BM25_K1 = 1.5
    BM25_B = 0.75
    EPS = 1e-12

    def __init__(self, chef_history: dict[str, dict[str, float]] | None = None) -> None:
        self._chef_history = chef_history or {
            "CHEF-PARIS-09": {"piedmont_alba": 0.96, "perigord": 0.85, "umbria": 0.72},
            "CHEF-LYON-14": {"perigord": 0.95, "burgundy": 0.82, "piedmont_alba": 0.65},
            "CHEF-MILAN-03": {"piedmont_alba": 0.92, "umbria": 0.88},
            "CHEF-SHANGHAI-21": {"yunnan_chuxiong": 0.91, "perigord": 0.70},
        }

    @staticmethod
    def _lot_tokens(lot: TruffleLotFeature) -> list[str]:
        tokens: list[str] = []
        tokens.extend(t.lower() for t in lot.terroir_tags if t)
        tokens.extend(lot.origin_region.lower().split("_"))
        tokens.append(lot.species.lower())
        tokens.append(lot.grade_tier.lower())
        return [tok for tok in tokens if tok]

    def _score_bm25(
        self,
        lots: list[TruffleLotFeature],
        query_terms: tuple[str, ...],
        species_code: str,
        origin_regions: tuple[str, ...],
    ) -> dict[str, float]:
        if not lots:
            return {}
        docs = {lot.lot_id: self._lot_tokens(lot) for lot in lots}
        n_docs = len(lots)
        avgdl = sum(len(toks) for toks in docs.values()) / max(1, n_docs)

        expanded_terms = [t.lower() for t in query_terms if t]
        if species_code and species_code != "any":
            expanded_terms.append(species_code.lower())
        for reg in origin_regions:
            expanded_terms.extend(part.lower() for part in reg.split("_") if part)
        unique_terms = list(dict.fromkeys(expanded_terms))
        if not unique_terms:
            return {lot.lot_id: 0.0 for lot in lots}

        df_counts: Counter[str] = Counter()
        for toks in docs.values():
            unique_doc_toks = set(toks)
            for term in unique_terms:
                if term in unique_doc_toks:
                    df_counts[term] += 1

        scores: dict[str, float] = {}
        for lot in lots:
            toks = docs[lot.lot_id]
            tf = Counter(toks)
            dl = len(toks)
            doc_score = 0.0
            for term in unique_terms:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                df = df_counts.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.BM25_K1 * (1.0 - self.BM25_B + self.BM25_B * (dl / max(avgdl, self.EPS)))
                doc_score += idf * ((freq * (self.BM25_K1 + 1.0)) / max(denom, self.EPS))
            if species_code != "any" and lot.species == species_code:
                doc_score += 0.35
            if origin_regions and lot.origin_region in origin_regions:
                doc_score += 0.30
            scores[lot.lot_id] = doc_score
        return scores

    def _score_aroma_cosine(
        self,
        lots: list[TruffleLotFeature],
        desired_aroma: tuple[float, ...],
    ) -> dict[str, float]:
        if not lots:
            return {}
        if not desired_aroma:
            return {lot.lot_id: 0.0 for lot in lots}
        q_norm = math.sqrt(sum(v * v for v in desired_aroma))
        if q_norm <= self.EPS:
            return {lot.lot_id: 0.0 for lot in lots}

        scores: dict[str, float] = {}
        for lot in lots:
            vec = lot.aroma_vector
            if not vec:
                scores[lot.lot_id] = 0.0
                continue
            dim = min(len(desired_aroma), len(vec))
            dot = sum(desired_aroma[i] * vec[i] for i in range(dim))
            d_norm = math.sqrt(sum(vec[i] * vec[i] for i in range(dim)))
            if d_norm <= self.EPS:
                scores[lot.lot_id] = 0.0
            else:
                scores[lot.lot_id] = max(-1.0, min(1.0, dot / (q_norm * d_norm)))
        return scores

    def _score_chef_cf(
        self,
        lots: list[TruffleLotFeature],
        chef_id: str,
        origin_regions: tuple[str, ...],
    ) -> dict[str, float]:
        profile = self._chef_history.get(chef_id, {})
        scores: dict[str, float] = {}
        for lot in lots:
            region_prior = profile.get(lot.origin_region, 0.45)
            origin_boost = 0.12 if origin_regions and lot.origin_region in origin_regions else 0.0
            raw = 0.55 * lot.chef_affinity + 0.45 * region_prior + origin_boost
            scores[lot.lot_id] = max(0.0, min(1.5, raw))
        return scores

    @staticmethod
    def _z_normalize(scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}
        vals = list(scores.values())
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var)
        if std <= 1e-12:
            return {k: 0.0 for k in scores}
        return {k: (v - mean) / std for k, v in scores.items()}

    @staticmethod
    def _rank_desc(scores: dict[str, float]) -> dict[str, int]:
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return {lot_id: idx + 1 for idx, (lot_id, _) in enumerate(ordered)}

    def search(
        self,
        lots: list[TruffleLotFeature] | tuple[TruffleLotFeature, ...],
        request: MultiHitRecallRequest,
    ) -> MultiHitRecallResult:
        """Execute three-path retrieval and fuse via scale-invariant Reciprocal Rank Fusion."""
        lot_list = list(lots)
        if not lot_list:
            return MultiHitRecallResult(
                request_id=request.request_id,
                total_candidates=0,
                rrf_k=max(1, request.rrf_k),
                hits=(),
                empty_corpus=True,
            )

        rrf_k = max(1, int(request.rrf_k))
        m_bm25, m_aroma, m_cf = request.channel_multipliers
        w_bm25, w_aroma, w_cf = request.channel_weights

        bm25_raw = {
            k: v * m_bm25
            for k, v in self._score_bm25(
                lot_list, request.search_terms, request.species_code, request.origin_regions
            ).items()
        }
        aroma_raw = {
            k: v * m_aroma
            for k, v in self._score_aroma_cosine(lot_list, request.desired_aroma).items()
        }
        cf_raw = {
            k: v * m_cf
            for k, v in self._score_chef_cf(lot_list, request.chef_id, request.origin_regions).items()
        }

        channel_maps = [
            ("bm25_origin", bm25_raw, w_bm25, self._z_normalize(bm25_raw), self._rank_desc(bm25_raw)),
            ("aroma_cosine", aroma_raw, w_aroma, self._z_normalize(aroma_raw), self._rank_desc(aroma_raw)),
            ("chef_cf", cf_raw, w_cf, self._z_normalize(cf_raw), self._rank_desc(cf_raw)),
        ]

        lot_by_id = {lot.lot_id: lot for lot in lot_list}
        fused_records: list[tuple[float, float, str, tuple[ChannelContribution, ...]]] = []
        for lot_id in lot_by_id:
            rrf_total = 0.0
            z_total = 0.0
            contribs: list[ChannelContribution] = []
            for ch_name, raw_map, weight, z_map, rank_map in channel_maps:
                rank_val = rank_map[lot_id]
                rrf_part = float(weight) / float(rrf_k + rank_val)
                rrf_total += rrf_part
                z_part = z_map[lot_id] * float(weight)
                z_total += z_part
                contribs.append(
                    ChannelContribution(
                        channel=ch_name,
                        raw_score=raw_map[lot_id],
                        z_score=z_map[lot_id],
                        rank=rank_val,
                        rrf_contribution=rrf_part,
                    )
                )
            fused_records.append((rrf_total, z_total, lot_id, tuple(contribs)))

        fused_records.sort(key=lambda row: (-row[0], row[2]))
        top_n = max(1, int(request.top_k))
        hits: list[RecallHit] = []
        for idx, (rrf_total, z_total, lot_id, contribs) in enumerate(fused_records[:top_n], 1):
            lot = lot_by_id[lot_id]
            hits.append(
                RecallHit(
                    lot_id=lot.lot_id,
                    species=lot.species,
                    origin_region=lot.origin_region,
                    grade_tier=lot.grade_tier,
                    rrf_score=rrf_total,
                    z_fusion_score=z_total,
                    final_rank=idx,
                    contributions=contribs,
                )
            )

        return MultiHitRecallResult(
            request_id=request.request_id,
            total_candidates=len(lot_list),
            rrf_k=rrf_k,
            hits=tuple(hits),
            empty_corpus=False,
        )
