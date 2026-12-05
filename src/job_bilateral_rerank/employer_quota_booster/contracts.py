"""Public contracts for cold-start employer exposure quota allocation and boosting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QuotaPolicy:
    """Parameters governing cold-start urgency boosting and batch slot budgeting."""

    default_batch_budget: int = 12
    urgency_horizon_hours: float = 48.0
    max_urgency_boost: float = 2.5
    min_active_remaining: int = 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "QuotaPolicy":
        return cls(
            default_batch_budget=max(1, int(raw.get("default_batch_budget", 12))),
            urgency_horizon_hours=max(1.0, float(raw.get("urgency_horizon_hours", 48.0))),
            max_urgency_boost=max(0.1, float(raw.get("max_urgency_boost", 2.5))),
            min_active_remaining=max(1, int(raw.get("min_active_remaining", 1))),
        )


@dataclass(frozen=True)
class ColdStartJobQuota:
    """Persistent cold-start guaranteed exposure target for one job posting."""

    job_id: str
    employer_id: str
    target_slots: int
    delivered_slots: int
    priority_weight: str
    deadline_ts: float
    active: bool = True

    @property
    def remaining_slots(self) -> int:
        return max(0, self.target_slots - self.delivered_slots)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "employer_id": self.employer_id,
            "target_slots": self.target_slots,
            "delivered_slots": self.delivered_slots,
            "remaining_slots": self.remaining_slots,
            "priority_weight": self.priority_weight,
            "deadline_ts": self.deadline_ts,
            "active": self.active,
        }


@dataclass(frozen=True)
class QuotaAllocationPlan:
    """Conserved integer slot allocation plan generated via largest-remainder rounding."""

    run_id: str
    total_budget: int
    allocated_sum: int
    allocations: dict[str, int]
    created_ts: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "total_budget": self.total_budget,
            "allocated_sum": self.allocated_sum,
            "allocations": dict(self.allocations),
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class QuotaBoostSignal:
    """Cold-start urgency signal supplied to multi-channel reranker for one job."""

    job_id: str
    employer_id: str
    is_cold_start: bool
    remaining_slots: int
    urgency_score: float
    hours_to_deadline: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "employer_id": self.employer_id,
            "is_cold_start": self.is_cold_start,
            "remaining_slots": self.remaining_slots,
            "urgency_score": round(self.urgency_score, 6),
            "hours_to_deadline": round(self.hours_to_deadline, 4),
        }


@dataclass(frozen=True)
class QuotaLedgerStatus:
    """Aggregate view of cold-start guaranteed quota fulfillment across all jobs."""

    total_jobs: int
    active_jobs: int
    total_target_slots: int
    total_delivered_slots: int
    total_remaining_slots: int
    fulfillment_ratio: float
    quotas: tuple[ColdStartJobQuota, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_jobs": self.total_jobs,
            "active_jobs": self.active_jobs,
            "total_target_slots": self.total_target_slots,
            "total_delivered_slots": self.total_delivered_slots,
            "total_remaining_slots": self.total_remaining_slots,
            "fulfillment_ratio": round(self.fulfillment_ratio, 6),
            "quotas": [q.to_dict() for q in self.quotas],
        }
