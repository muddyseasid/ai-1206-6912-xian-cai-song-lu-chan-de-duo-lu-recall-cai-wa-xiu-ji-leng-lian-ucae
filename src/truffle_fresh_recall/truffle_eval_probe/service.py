"""Offline evaluation metrics (Recall@K, NDCG@K, MRR, BanInterceptRate) with zero-division safety."""

from __future__ import annotations

import math

from .contracts import (
    EvalBucketStatus,
    EvalProbeReport,
    EvalQueryBreakdown,
    EvalQueryCase,
)


class TruffleEvalProbeService:
    """Computes retrieval and compliance intercept quality metrics safely across empty buckets."""

    @staticmethod
    def _dcg(relevances: list[int]) -> float:
        score = 0.0
        for idx, rel in enumerate(relevances, 1):
            if rel > 0:
                score += float(rel) / math.log2(idx + 1.0)
        return score

    def evaluate_case(self, case: EvalQueryCase, top_k: int = 5) -> EvalQueryBreakdown:
        """Compute Recall@K, NDCG@K, MRR, and BanInterceptRate for one query case."""
        k = max(1, int(top_k))
        preds = list(dict.fromkeys(case.predicted_lot_ids))[:k]
        rel_set = set(case.relevant_lot_ids)
        banned_set = set(case.banned_lot_ids)
        intercepted_set = set(case.intercepted_lot_ids)

        if banned_set:
            ban_rate = len(banned_set & intercepted_set) / float(len(banned_set))
            ban_status = "OK"
        else:
            ban_rate = 0.0
            ban_status = "NO_BANNED_LOTS"

        if not rel_set:
            return EvalQueryBreakdown(
                query_id=case.query_id,
                status=EvalBucketStatus.EMPTY_RELEVANT_SET,
                ban_status=ban_status,
                recall_at_k=0.0,
                ndcg_at_k=0.0,
                mrr=0.0,
                ban_intercept_rate=ban_rate,
                hit_count=0,
                relevant_count=0,
                banned_count=len(banned_set),
            )

        if not preds:
            return EvalQueryBreakdown(
                query_id=case.query_id,
                status=EvalBucketStatus.EMPTY_PREDICTIONS,
                ban_status=ban_status,
                recall_at_k=0.0,
                ndcg_at_k=0.0,
                mrr=0.0,
                ban_intercept_rate=ban_rate,
                hit_count=0,
                relevant_count=len(rel_set),
                banned_count=len(banned_set),
            )

        hits = [1 if lid in rel_set else 0 for lid in preds]
        hit_count = sum(hits)
        if hit_count == 0:
            return EvalQueryBreakdown(
                query_id=case.query_id,
                status=EvalBucketStatus.ALL_NEGATIVE_BUCKET,
                ban_status=ban_status,
                recall_at_k=0.0,
                ndcg_at_k=0.0,
                mrr=0.0,
                ban_intercept_rate=ban_rate,
                hit_count=0,
                relevant_count=len(rel_set),
                banned_count=len(banned_set),
            )

        recall_k = hit_count / float(len(rel_set))
        dcg_val = self._dcg(hits)
        ideal_len = min(k, len(rel_set))
        idcg_val = self._dcg([1] * ideal_len)
        ndcg_k = dcg_val / idcg_val if idcg_val > 0.0 else 0.0

        mrr_val = 0.0
        for rank_idx, rel in enumerate(hits, 1):
            if rel > 0:
                mrr_val = 1.0 / float(rank_idx)
                break

        return EvalQueryBreakdown(
            query_id=case.query_id,
            status=EvalBucketStatus.OK,
            ban_status=ban_status,
            recall_at_k=recall_k,
            ndcg_at_k=ndcg_k,
            mrr=mrr_val,
            ban_intercept_rate=ban_rate,
            hit_count=hit_count,
            relevant_count=len(rel_set),
            banned_count=len(banned_set),
        )

    def evaluate_suite(
        self,
        cases: list[EvalQueryCase] | tuple[EvalQueryCase, ...],
        top_k: int = 5,
    ) -> EvalProbeReport:
        """Aggregate Recall@K, NDCG@K, MRR, and BanInterceptRate across a benchmark suite."""
        k = max(1, int(top_k))
        case_list = list(cases)
        if not case_list:
            return EvalProbeReport(
                top_k=k,
                total_queries=0,
                valid_retrieval_queries=0,
                valid_ban_queries=0,
                empty_predictions_count=0,
                empty_relevant_count=0,
                all_negative_count=0,
                no_banned_lots_count=0,
                macro_recall_at_k=0.0,
                macro_ndcg_at_k=0.0,
                macro_mrr=0.0,
                macro_ban_intercept_rate=0.0,
                micro_ban_intercept_rate=0.0,
                breakdowns=(),
            )

        breakdowns = [self.evaluate_case(case, top_k=k) for case in case_list]
        retrieval_valid = [b for b in breakdowns if b.status != EvalBucketStatus.EMPTY_RELEVANT_SET]
        ban_valid = [b for b in breakdowns if b.ban_status == "OK"]

        empty_pred_cnt = sum(1 for b in breakdowns if b.status == EvalBucketStatus.EMPTY_PREDICTIONS)
        empty_rel_cnt = sum(1 for b in breakdowns if b.status == EvalBucketStatus.EMPTY_RELEVANT_SET)
        all_neg_cnt = sum(1 for b in breakdowns if b.status == EvalBucketStatus.ALL_NEGATIVE_BUCKET)
        no_ban_cnt = sum(1 for b in breakdowns if b.ban_status == "NO_BANNED_LOTS")

        n_ret = len(retrieval_valid)
        macro_recall = sum(b.recall_at_k for b in retrieval_valid) / n_ret if n_ret > 0 else 0.0
        macro_ndcg = sum(b.ndcg_at_k for b in retrieval_valid) / n_ret if n_ret > 0 else 0.0
        macro_mrr = sum(b.mrr for b in retrieval_valid) / n_ret if n_ret > 0 else 0.0

        n_ban = len(ban_valid)
        macro_ban = sum(b.ban_intercept_rate for b in ban_valid) / n_ban if n_ban > 0 else 0.0

        total_banned = 0
        total_intercepted = 0
        for case in case_list:
            b_set = set(case.banned_lot_ids)
            i_set = set(case.intercepted_lot_ids)
            total_banned += len(b_set)
            total_intercepted += len(b_set & i_set)
        micro_ban = total_intercepted / float(total_banned) if total_banned > 0 else 0.0

        return EvalProbeReport(
            top_k=k,
            total_queries=len(case_list),
            valid_retrieval_queries=n_ret,
            valid_ban_queries=n_ban,
            empty_predictions_count=empty_pred_cnt,
            empty_relevant_count=empty_rel_cnt,
            all_negative_count=all_neg_cnt,
            no_banned_lots_count=no_ban_cnt,
            macro_recall_at_k=macro_recall,
            macro_ndcg_at_k=macro_ndcg,
            macro_mrr=macro_mrr,
            macro_ban_intercept_rate=macro_ban,
            micro_ban_intercept_rate=micro_ban,
            breakdowns=tuple(breakdowns),
        )
