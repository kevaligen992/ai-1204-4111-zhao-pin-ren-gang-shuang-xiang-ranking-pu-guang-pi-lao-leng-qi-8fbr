"""Public contracts for multi-channel rank fusion reranking and slate metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RerankPolicy:
    """RRF smoothing constant, channel weights, diversity cap, and default slate size."""

    rrf_k: int = 18
    bilateral_weight: float = 0.45
    skill_weight: float = 0.20
    fatigue_effective_weight: float = 0.20
    quota_urgency_weight: float = 0.15
    max_slots_per_employer: int = 2
    default_top_k: int = 5

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RerankPolicy":
        cw = raw.get("channel_weights") or {}
        return cls(
            rrf_k=max(1, int(raw.get("rrf_k", 18))),
            bilateral_weight=max(0.0, float(cw.get("bilateral", 0.45))),
            skill_weight=max(0.0, float(cw.get("skill", 0.20))),
            fatigue_effective_weight=max(0.0, float(cw.get("fatigue_effective", 0.20))),
            quota_urgency_weight=max(0.0, float(cw.get("quota_urgency", 0.15))),
            max_slots_per_employer=max(1, int(raw.get("max_slots_per_employer", 2))),
            default_top_k=max(1, int(raw.get("default_top_k", 5))),
        )


@dataclass(frozen=True)
class ChannelCandidateItem:
    """Unified multi-channel signals assembled for one eligible candidate job."""

    job_id: str
    employer_id: str
    bilateral_prob: float
    skill_alignment: float
    fatigue_multiplier: float
    in_cooldown: bool
    is_cold_start: bool
    quota_urgency: float
    is_ood: bool = False
    relevance_label: int = 0


@dataclass(frozen=True)
class RankedJobSlot:
    """Single slot in the final emitted recommendation slate."""

    rank_position: int
    job_id: str
    employer_id: str
    rrf_score: float
    bilateral_prob: float
    skill_alignment: float
    fatigue_multiplier: float
    effective_bilateral: float
    quota_boosted: bool
    is_ood: bool
    channel_ranks: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_position": self.rank_position,
            "job_id": self.job_id,
            "employer_id": self.employer_id,
            "rrf_score": round(self.rrf_score, 6),
            "bilateral_prob": round(self.bilateral_prob, 6),
            "skill_alignment": round(self.skill_alignment, 6),
            "fatigue_multiplier": round(self.fatigue_multiplier, 6),
            "effective_bilateral": round(self.effective_bilateral, 6),
            "quota_boosted": self.quota_boosted,
            "is_ood": self.is_ood,
            "channel_ranks": dict(self.channel_ranks),
        }


@dataclass(frozen=True)
class SlateEvaluationMetrics:
    """Offline ranking quality metrics safe against empty slates and zero-positive labels."""

    status: str
    ndcg_at_k: float
    mrr: float
    recall_at_k: float
    cold_start_share: float
    unique_employers: int
    positive_label_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "mrr": round(self.mrr, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "cold_start_share": round(self.cold_start_share, 6),
            "unique_employers": self.unique_employers,
            "positive_label_count": self.positive_label_count,
        }


@dataclass(frozen=True)
class RerankSlateResult:
    """Complete ranked slate, suppressed overflow items, and safe evaluation metrics."""

    candidate_id: str
    requested_k: int
    eligible_count: int
    slots: tuple[RankedJobSlot, ...]
    deferred_by_diversity: tuple[str, ...]
    metrics: SlateEvaluationMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "requested_k": self.requested_k,
            "eligible_count": self.eligible_count,
            "returned_k": len(self.slots),
            "slots": [slot.to_dict() for slot in self.slots],
            "deferred_by_diversity": list(self.deferred_by_diversity),
            "metrics": self.metrics.to_dict(),
        }
