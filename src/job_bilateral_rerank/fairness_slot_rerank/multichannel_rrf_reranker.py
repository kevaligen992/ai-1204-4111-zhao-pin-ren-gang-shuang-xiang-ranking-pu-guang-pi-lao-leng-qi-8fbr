"""Scale-invariant multi-channel RRF reranker and zero-positive safe metric evaluator."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from job_bilateral_rerank.fairness_slot_rerank.contracts import (
    ChannelCandidateItem,
    RankedJobSlot,
    RerankPolicy,
    RerankSlateResult,
    SlateEvaluationMetrics,
)


def compute_competition_ranks(score_by_id: Mapping[str, float]) -> dict[str, int]:
    """Convert raw channel scores into 1-based competition ranks with deterministic tie-breaks (TRAP-50)."""
    if not score_by_id:
        return {}
    ordered = sorted(score_by_id.items(), key=lambda pair: (-float(pair[1]), pair[0]))
    ranks: dict[str, int] = {}
    prev_score: float | None = None
    current_rank = 0
    for idx, (item_id, score) in enumerate(ordered, start=1):
        val = float(score)
        if prev_score is None or not math.isclose(val, prev_score, rel_tol=1e-9, abs_tol=1e-12):
            current_rank = idx
            prev_score = val
        ranks[item_id] = current_rank
    return ranks


def evaluate_slate_metrics(
    slots: Sequence[RankedJobSlot],
    relevance_by_job: Mapping[str, int],
    total_eligible: int,
) -> SlateEvaluationMetrics:
    """Compute NDCG@K, MRR, Recall@K safely on empty slates or zero-positive ground truth (TRAP-43)."""
    if not slots or total_eligible <= 0:
        return SlateEvaluationMetrics(
            status="empty_slate",
            ndcg_at_k=0.0,
            mrr=0.0,
            recall_at_k=0.0,
            cold_start_share=0.0,
            unique_employers=0,
            positive_label_count=0,
        )

    k = len(slots)
    cold_start_hits = sum(1 for slot in slots if slot.quota_boosted)
    unique_emps = len({slot.employer_id for slot in slots})
    cold_share = cold_start_hits / k

    all_positives = [max(0, int(rel)) for rel in relevance_by_job.values() if int(rel) > 0]
    positive_count = len(all_positives)
    if positive_count == 0:
        return SlateEvaluationMetrics(
            status="zero_positive_ground_truth",
            ndcg_at_k=0.0,
            mrr=0.0,
            recall_at_k=0.0,
            cold_start_share=cold_share,
            unique_employers=unique_emps,
            positive_label_count=0,
        )

    dcg = 0.0
    mrr = 0.0
    hits_in_slate = 0
    for rank_idx, slot in enumerate(slots, start=1):
        rel = max(0, int(relevance_by_job.get(slot.job_id, 0)))
        if rel > 0:
            dcg += ((2.0 ** rel) - 1.0) / math.log2(rank_idx + 1.0)
            hits_in_slate += 1
            if mrr == 0.0:
                mrr = 1.0 / rank_idx

    ideal_rels = sorted(all_positives, reverse=True)[:k]
    idcg = sum(((2.0 ** rel) - 1.0) / math.log2(idx + 1.0) for idx, rel in enumerate(ideal_rels, start=1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    recall = hits_in_slate / positive_count

    return SlateEvaluationMetrics(
        status="ok",
        ndcg_at_k=min(1.0, max(0.0, ndcg)),
        mrr=min(1.0, max(0.0, mrr)),
        recall_at_k=min(1.0, max(0.0, recall)),
        cold_start_share=cold_share,
        unique_employers=unique_emps,
        positive_label_count=positive_count,
    )


class MultichannelRrfReranker:
    """Fuses bilateral relevance, skill alignment, fatigue decay, and quota urgency via RRF."""

    def __init__(self, policy: RerankPolicy) -> None:
        self.policy = policy

    def rerank(
        self,
        candidate_id: str,
        items: Sequence[ChannelCandidateItem],
        top_k: int | None = None,
    ) -> RerankSlateResult:
        """Produce top-K slate using scale-invariant weighted RRF and employer diversity caps."""
        requested_k = self.policy.default_top_k if top_k is None else max(1, int(top_k))
        if not items:
            empty_metrics = evaluate_slate_metrics((), {}, total_eligible=0)
            return RerankSlateResult(
                candidate_id=candidate_id,
                requested_k=requested_k,
                eligible_count=0,
                slots=(),
                deferred_by_diversity=(),
                metrics=empty_metrics,
            )

        # Build independent channel score maps; scale differences cannot hijack RRF (TRAP-50)
        bilateral_scores = {item.job_id: item.bilateral_prob for item in items}
        skill_scores = {item.job_id: item.skill_alignment for item in items}
        fatigue_effective_scores = {
            item.job_id: item.bilateral_prob * item.fatigue_multiplier for item in items
        }
        quota_scores = {
            item.job_id: (item.quota_urgency if (item.is_cold_start and not item.in_cooldown) else 0.0)
            for item in items
        }

        r_bilateral = compute_competition_ranks(bilateral_scores)
        r_skill = compute_competition_ranks(skill_scores)
        r_fatigue = compute_competition_ranks(fatigue_effective_scores)
        r_quota = compute_competition_ranks(quota_scores)

        k_smooth = float(self.policy.rrf_k)
        scored_rows: list[tuple[float, float, str, ChannelCandidateItem, dict[str, int]]] = []

        for item in items:
            rb = r_bilateral[item.job_id]
            rs = r_skill[item.job_id]
            rf = r_fatigue[item.job_id]
            rq = r_quota[item.job_id]

            # All items participate in r_quota (non-cold-start tie at bottom) so cold-start
            # gives a smooth rank-bounded lift rather than an unbounded step jump (TRAP-50)
            quota_term = self.policy.quota_urgency_weight / (k_smooth + rq)
            base_rrf = (
                self.policy.bilateral_weight / (k_smooth + rb)
                + self.policy.skill_weight / (k_smooth + rs)
                + self.policy.fatigue_effective_weight / (k_smooth + rf)
                + quota_term
            )

            # Multiplicative suppression for fatigued or OOD items so repeated impressions shift rank
            effective_multiplier = 0.55 + 0.45 * max(0.0, min(1.0, item.fatigue_multiplier))
            if item.in_cooldown:
                effective_multiplier *= 0.35
            if item.is_ood:
                effective_multiplier *= 0.65

            final_rrf = base_rrf * effective_multiplier
            eff_bilateral = item.bilateral_prob * item.fatigue_multiplier
            channel_ranks = {
                "bilateral": rb,
                "skill": rs,
                "fatigue_effective": rf,
                "quota_urgency": rq,
            }
            scored_rows.append((final_rrf, eff_bilateral, item.job_id, item, channel_ranks))

        scored_rows.sort(key=lambda row: (-row[0], -row[1], row[2]))

        selected: list[RankedJobSlot] = []
        deferred: list[str] = []
        employer_counts: dict[str, int] = {}

        for final_rrf, eff_bilateral, _, item, ch_ranks in scored_rows:
            if len(selected) >= requested_k:
                break
            emp_used = employer_counts.get(item.employer_id, 0)
            if emp_used >= self.policy.max_slots_per_employer:
                deferred.append(item.job_id)
                continue
            employer_counts[item.employer_id] = emp_used + 1
            selected.append(
                RankedJobSlot(
                    rank_position=len(selected) + 1,
                    job_id=item.job_id,
                    employer_id=item.employer_id,
                    rrf_score=final_rrf,
                    bilateral_prob=item.bilateral_prob,
                    skill_alignment=item.skill_alignment,
                    fatigue_multiplier=item.fatigue_multiplier,
                    effective_bilateral=eff_bilateral,
                    quota_boosted=bool(item.is_cold_start and item.quota_urgency > 0.0 and not item.in_cooldown),
                    is_ood=item.is_ood,
                    channel_ranks=ch_ranks,
                )
            )

        rel_map = {item.job_id: item.relevance_label for item in items}
        metrics = evaluate_slate_metrics(selected, rel_map, total_eligible=len(items))
        return RerankSlateResult(
            candidate_id=candidate_id,
            requested_k=requested_k,
            eligible_count=len(items),
            slots=tuple(selected),
            deferred_by_diversity=tuple(deferred),
            metrics=metrics,
        )
