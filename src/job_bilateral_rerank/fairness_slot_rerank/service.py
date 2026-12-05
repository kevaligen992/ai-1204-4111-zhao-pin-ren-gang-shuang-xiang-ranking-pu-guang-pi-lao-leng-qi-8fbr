"""Public service facade for M6 fairness-aware multi-channel slot reranking."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from job_bilateral_rerank.employer_quota_booster.contracts import QuotaBoostSignal
from job_bilateral_rerank.exposure_fatigue_decay.contracts import JobFatigueAdjustment
from job_bilateral_rerank.fairness_slot_rerank.contracts import (
    ChannelCandidateItem,
    RerankPolicy,
    RerankSlateResult,
    SlateEvaluationMetrics,
)
from job_bilateral_rerank.fairness_slot_rerank.multichannel_rrf_reranker import (
    MultichannelRrfReranker,
    evaluate_slate_metrics,
)
from job_bilateral_rerank.mutual_interest_scorer.contracts import BilateralScoreResult
from job_bilateral_rerank.skill_graph_aligner.contracts import SkillAlignmentScore


class FairnessSlotRerankService:
    """Assembles upstream module contracts and performs multi-channel RRF reranking."""

    def __init__(self, policy: RerankPolicy) -> None:
        self.policy = policy
        self._reranker = MultichannelRrfReranker(policy)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FairnessSlotRerankService":
        rerank_cfg = config.get("rerank", config)
        return cls(RerankPolicy.from_dict(rerank_cfg))

    def rerank_items(
        self,
        candidate_id: str,
        items: Sequence[ChannelCandidateItem],
        top_k: int | None = None,
    ) -> RerankSlateResult:
        """Rank pre-assembled multi-channel items directly."""
        return self._reranker.rerank(candidate_id=candidate_id, items=items, top_k=top_k)

    def rerank_from_signals(
        self,
        candidate_id: str,
        eligible_job_employers: Sequence[tuple[str, str]],
        skill_scores: Mapping[str, SkillAlignmentScore],
        bilateral_scores: Mapping[str, BilateralScoreResult],
        fatigue_map: Mapping[str, JobFatigueAdjustment],
        quota_signals: Mapping[str, QuotaBoostSignal],
        relevance_labels: Mapping[str, int] | None = None,
        top_k: int | None = None,
    ) -> RerankSlateResult:
        """Assemble channel inputs strictly from public module contracts and rank."""
        labels = relevance_labels or {}
        items: list[ChannelCandidateItem] = []
        for job_id, employer_id in eligible_job_employers:
            b_score = bilateral_scores.get(job_id)
            s_score = skill_scores.get(job_id)
            f_adj = fatigue_map.get(job_id)
            q_sig = quota_signals.get(job_id)
            items.append(
                ChannelCandidateItem(
                    job_id=job_id,
                    employer_id=employer_id,
                    bilateral_prob=b_score.bilateral_prob if b_score else 0.0,
                    skill_alignment=s_score.alignment_score if s_score else 0.0,
                    fatigue_multiplier=f_adj.fatigue_multiplier if f_adj else 1.0,
                    in_cooldown=f_adj.in_cooldown if f_adj else False,
                    is_cold_start=q_sig.is_cold_start if q_sig else False,
                    quota_urgency=q_sig.urgency_score if q_sig else 0.0,
                    is_ood=b_score.is_ood if b_score else False,
                    relevance_label=int(labels.get(job_id, 0)),
                )
            )
        return self._reranker.rerank(candidate_id=candidate_id, items=items, top_k=top_k)

    def evaluate_offline(
        self,
        slate: RerankSlateResult,
        relevance_labels: Mapping[str, int],
    ) -> SlateEvaluationMetrics:
        """Re-evaluate an existing slate against ground-truth relevance labels safely."""
        return evaluate_slate_metrics(
            slots=slate.slots,
            relevance_by_job=relevance_labels,
            total_eligible=slate.eligible_count,
        )
