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
    """Persistent cold-start guaranteed exposure target for one job posting.

    ``delivered_slots`` is the immutable lifetime delivery count: once a slot is
    exposed it can never be undone. ``target_slots`` is the *current* committed
    target. When a rebatch lowers the target below lifetime delivery the job is
    over-delivered; the excess is surfaced via :attr:`over_delivered_slots` and
    never silently folded back into the target.
    """

    job_id: str
    employer_id: str
    target_slots: int
    delivered_slots: int
    priority_weight: str
    deadline_ts: float
    active: bool = True

    @property
    def charged_delivered_slots(self) -> int:
        """Lifetime deliveries that can be charged against the current target."""
        return min(max(0, self.delivered_slots), max(0, self.target_slots))

    @property
    def over_delivered_slots(self) -> int:
        """Exposures already served beyond the current target (cannot be undone)."""
        return max(0, self.delivered_slots - self.target_slots)

    @property
    def remaining_slots(self) -> int:
        return max(0, self.target_slots - self.delivered_slots)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "employer_id": self.employer_id,
            "target_slots": self.target_slots,
            "delivered_slots": self.delivered_slots,
            "charged_delivered_slots": self.charged_delivered_slots,
            "over_delivered_slots": self.over_delivered_slots,
            "remaining_slots": self.remaining_slots,
            "priority_weight": self.priority_weight,
            "deadline_ts": self.deadline_ts,
            "active": self.active,
        }


@dataclass(frozen=True)
class QuotaLinkageDecision:
    """System adjudication of how a rebatch is linked to the prior quota epoch."""

    mode: str
    basis: str
    rejected_alternatives: tuple[dict[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "basis": self.basis,
            "rejected_alternatives": [dict(alt) for alt in self.rejected_alternatives],
        }


@dataclass(frozen=True)
class QuotaEpochBridge:
    """Per-job linkage row bridging lifetime delivery into a new quota epoch.

    ``prior_delivered_slots`` is charged (in-target) delivery before the rebatch,
    ``prior_over_delivered_slots`` is excess delivery carried over from earlier
    epochs. ``lifetime_delivered = prior_delivered + prior_over`` can never be
    undone. ``over_delivered_delta`` may be negative when a target raise
    legitimately re-absorbs previously over-delivered slots.
    """

    epoch_id: str
    parent_epoch_id: str | None
    job_id: str
    prior_target_slots: int
    prior_delivered_slots: int
    prior_over_delivered_slots: int
    new_target_slots: int
    booked_delivered_slots: int
    over_delivered_delta: int
    over_delivered_after: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "parent_epoch_id": self.parent_epoch_id,
            "job_id": self.job_id,
            "prior_target_slots": self.prior_target_slots,
            "prior_delivered_slots": self.prior_delivered_slots,
            "prior_over_delivered_slots": self.prior_over_delivered_slots,
            "lifetime_delivered_slots": self.prior_delivered_slots + self.prior_over_delivered_slots,
            "new_target_slots": self.new_target_slots,
            "booked_delivered_slots": self.booked_delivered_slots,
            "over_delivered_delta": self.over_delivered_delta,
            "over_delivered_after": self.over_delivered_after,
        }


@dataclass(frozen=True)
class QuotaEpochRecord:
    """Immutable record of one allocated batch epoch for traceable history."""

    epoch_id: str
    parent_epoch_id: str | None
    run_id: str
    total_budget: int
    created_ts: float
    allocations: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "parent_epoch_id": self.parent_epoch_id,
            "run_id": self.run_id,
            "total_budget": self.total_budget,
            "allocated_sum": sum(self.allocations.values()),
            "created_ts": self.created_ts,
            "allocations": dict(self.allocations),
        }


@dataclass(frozen=True)
class QuotaEpochReconciliationReport:
    """Cross-epoch reconciliation proving the bridge preserves continuous accounting."""

    consistent: bool
    checked_epochs: int
    checked_bridges: int
    lineage_roots: tuple[str, ...] = ()
    over_delivered_total: int = 0
    discrepancies: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "consistent": self.consistent,
            "checked_epochs": self.checked_epochs,
            "checked_bridges": self.checked_bridges,
            "lineage_roots": list(self.lineage_roots),
            "over_delivered_total": self.over_delivered_total,
            "discrepancies": list(self.discrepancies),
        }


@dataclass(frozen=True)
class QuotaRebatchReceipt:
    """Idempotent receipt returned for every rebatch allocation attempt."""

    receipt_id: str
    request_fingerprint: str
    run_id: str
    epoch_id: str
    parent_epoch_id: str | None
    linkage_mode: str
    applied: bool
    idempotent_replay: bool
    total_budget: int
    allocated_sum: int
    allocations: dict[str, int]
    over_delivered_total: int
    bridges: tuple[QuotaEpochBridge, ...]
    linkage_decision: QuotaLinkageDecision
    reconciliation: QuotaEpochReconciliationReport
    created_ts: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "request_fingerprint": self.request_fingerprint,
            "run_id": self.run_id,
            "epoch_id": self.epoch_id,
            "parent_epoch_id": self.parent_epoch_id,
            "linkage_mode": self.linkage_mode,
            "applied": self.applied,
            "idempotent_replay": self.idempotent_replay,
            "total_budget": self.total_budget,
            "allocated_sum": self.allocated_sum,
            "allocations": dict(self.allocations),
            "over_delivered_total": self.over_delivered_total,
            "bridges": [bridge.to_dict() for bridge in self.bridges],
            "linkage_decision": self.linkage_decision.to_dict(),
            "reconciliation": self.reconciliation.to_dict(),
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class QuotaAllocationPlan:
    """Conserved integer slot allocation plan generated via largest-remainder rounding.

    When produced by :meth:`plan_conserved_budget` the plan also carries the
    epoch linkage, cross-epoch reconciliation, and the idempotency receipt for
    the same operation, so planning and reconciliation are delivered together.
    """

    run_id: str
    total_budget: int
    allocated_sum: int
    allocations: dict[str, int]
    created_ts: float
    epoch_id: str = ""
    parent_epoch_id: str | None = None
    linkage_mode: str = "epoch_bridge"
    over_delivered_total: int = 0
    idempotent_replay: bool = False
    linkage_decision: QuotaLinkageDecision | None = None
    reconciliation: QuotaEpochReconciliationReport | None = None
    receipt: QuotaRebatchReceipt | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "total_budget": self.total_budget,
            "allocated_sum": self.allocated_sum,
            "allocations": dict(self.allocations),
            "created_ts": self.created_ts,
            "epoch_id": self.epoch_id,
            "parent_epoch_id": self.parent_epoch_id,
            "linkage_mode": self.linkage_mode,
            "over_delivered_total": self.over_delivered_total,
            "idempotent_replay": self.idempotent_replay,
        }
        if self.linkage_decision is not None:
            payload["linkage_decision"] = self.linkage_decision.to_dict()
        if self.reconciliation is not None:
            payload["reconciliation"] = self.reconciliation.to_dict()
        if self.receipt is not None:
            payload["receipt"] = self.receipt.to_dict()
        return payload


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
    """Aggregate view of cold-start guaranteed quota fulfillment across all jobs.

    ``total_delivered_slots`` is lifetime delivery (never decreases). The
    bookkeeping invariant is preserved on *charged* delivery:
    ``total_charged_delivered_slots + total_remaining_slots == total_target_slots``.
    Any lifetime delivery past the current target is reported separately as
    ``total_over_delivered_slots`` rather than hidden by inflating the target.
    """

    total_jobs: int
    active_jobs: int
    total_target_slots: int
    total_delivered_slots: int
    total_remaining_slots: int
    fulfillment_ratio: float
    total_charged_delivered_slots: int = 0
    total_over_delivered_slots: int = 0
    quotas: tuple[ColdStartJobQuota, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_jobs": self.total_jobs,
            "active_jobs": self.active_jobs,
            "total_target_slots": self.total_target_slots,
            "total_delivered_slots": self.total_delivered_slots,
            "total_charged_delivered_slots": self.total_charged_delivered_slots,
            "total_over_delivered_slots": self.total_over_delivered_slots,
            "total_remaining_slots": self.total_remaining_slots,
            "fulfillment_ratio": round(self.fulfillment_ratio, 6),
            "quotas": [q.to_dict() for q in self.quotas],
        }
