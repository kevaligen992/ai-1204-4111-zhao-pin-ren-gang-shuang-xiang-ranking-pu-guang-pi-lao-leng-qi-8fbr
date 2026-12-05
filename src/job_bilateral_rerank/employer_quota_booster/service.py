"""Public service facade for M5 cold-start employer quota boosting and conservation."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Iterable, Mapping

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase
from job_bilateral_rerank.employer_quota_booster.contracts import (
    ColdStartJobQuota,
    QuotaAllocationPlan,
    QuotaBoostSignal,
    QuotaEpochRecord,
    QuotaEpochReconciliationReport,
    QuotaLedgerStatus,
    QuotaLinkageDecision,
    QuotaPolicy,
    QuotaRebatchReceipt,
)
from job_bilateral_rerank.employer_quota_booster.quota_conservation_ledger import (
    QuotaConservationLedger,
    allocate_largest_remainder,
)


class EmployerQuotaBoosterService:
    """Manages cold-start job guaranteed exposure quotas with exact integer conservation."""

    def __init__(self, db: BilateralDatabase, policy: QuotaPolicy) -> None:
        self.db = db
        self.policy = policy
        self._ledger = QuotaConservationLedger(db, policy)

    @classmethod
    def from_config(cls, db: BilateralDatabase, config: dict[str, Any]) -> "EmployerQuotaBoosterService":
        quota_cfg = config.get("quota", config)
        return cls(db=db, policy=QuotaPolicy.from_dict(quota_cfg))

    def register_quotas(self, quotas: Iterable[ColdStartJobQuota], now_ts: float) -> int:
        """Seed or update cold-start job exposure quota records."""
        return self._ledger.upsert_quotas(quotas, now_ts=now_ts)

    def plan_conserved_budget(
        self,
        run_id: str,
        job_employers: Mapping[str, str],
        weights: Mapping[str, str | int | float | Decimal],
        total_budget: int | None,
        deadline_ts: float,
        now_ts: float,
    ) -> QuotaAllocationPlan:
        """Allocate a conserved batch epoch, bridge prior delivery, and issue a receipt.

        The returned plan carries the epoch linkage, cross-epoch reconciliation,
        and the idempotent receipt so planning and reconciliation ship together.
        """
        budget = self.policy.default_batch_budget if total_budget is None else int(total_budget)
        return self._ledger.allocate_and_seed_batch(
            run_id=run_id,
            job_employers=job_employers,
            weights=weights,
            total_budget=budget,
            deadline_ts=deadline_ts,
            now_ts=now_ts,
        )

    def resolve_linkage_decision(self) -> QuotaLinkageDecision:
        """Return the adjudicated ledger-linkage mechanism and its rationale."""
        return self._ledger.resolve_linkage_decision()

    def fetch_epochs(self) -> list[QuotaEpochRecord]:
        """Return the traceable batch-epoch chain for history lookup."""
        return self._ledger.fetch_epochs()

    def get_rebatch_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent rebatch receipts for audit re-query."""
        return self._ledger.list_rebatch_history(limit=limit)

    def find_receipt(self, request_fingerprint: str) -> QuotaRebatchReceipt | None:
        """Look up a previously issued rebatch receipt by request fingerprint."""
        return self._ledger.fetch_receipt(request_fingerprint)

    def reconcile_epochs(self) -> QuotaEpochReconciliationReport:
        """Verify batch conservation and cross-epoch delivery continuity."""
        return self._ledger.reconcile_epochs()

    def preview_allocation(
        self,
        weights: Mapping[str, str | int | float | Decimal],
        total_budget: int,
    ) -> dict[str, int]:
        """Compute largest-remainder integer slot allocation without mutating SQLite."""
        return allocate_largest_remainder(weights=weights, total_budget=total_budget)

    def get_boost_signals(
        self,
        job_employers: Iterable[tuple[str, str]],
        now_ts: float,
    ) -> dict[str, QuotaBoostSignal]:
        """Compute current cold-start urgency boost signals for candidate jobs."""
        return self._ledger.compute_boost_signals(job_employers=job_employers, now_ts=now_ts)

    def record_delivered_impressions(self, job_ids: Iterable[str], now_ts: float) -> dict[str, int]:
        """Consume remaining guaranteed slots for cold-start jobs included in an issued slate."""
        return self._ledger.consume_delivered_slots(job_ids=job_ids, now_ts=now_ts)

    def get_ledger_status(self) -> QuotaLedgerStatus:
        """Inspect global quota target, delivered, and remaining exposure counts."""
        return self._ledger.ledger_status()
