"""SQLite WAL cold-start quota ledger with exact largest-remainder slot conservation."""

from __future__ import annotations

import json
import math
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from typing import Iterable, Mapping

from job_bilateral_rerank.core.bilateral_db import (
    BilateralDatabase,
    QuotaConservationError,
)
from job_bilateral_rerank.employer_quota_booster.contracts import (
    ColdStartJobQuota,
    QuotaAllocationPlan,
    QuotaBoostSignal,
    QuotaLedgerStatus,
    QuotaPolicy,
)


def allocate_largest_remainder(
    weights: Mapping[str, str | int | float | Decimal],
    total_budget: int,
) -> dict[str, int]:
    """Allocate integer slot budget with exact Decimal largest-remainder conservation (TRAP-24)."""
    if total_budget < 0:
        raise QuotaConservationError(f"total_budget must be non-negative, got {total_budget}")
    if not weights:
        if total_budget == 0:
            return {}
        raise QuotaConservationError("Cannot allocate positive budget across empty weight map")

    parsed: dict[str, Decimal] = {}
    for job_id, raw_weight in weights.items():
        try:
            dec = Decimal(str(raw_weight))
        except (InvalidOperation, ValueError) as exc:
            raise QuotaConservationError(f"Invalid quota weight for {job_id}: {raw_weight}") from exc
        if dec < Decimal("0"):
            raise QuotaConservationError(f"Negative quota weight for {job_id}: {dec}")
        parsed[str(job_id)] = dec

    if total_budget == 0:
        return {job_id: 0 for job_id in sorted(parsed)}

    weight_sum = sum(parsed.values(), Decimal("0"))
    if weight_sum <= Decimal("0"):
        # Uniform fallback when all weights are zero
        parsed = {job_id: Decimal("1") for job_id in parsed}
        weight_sum = Decimal(len(parsed))

    budget_dec = Decimal(total_budget)
    floors: dict[str, int] = {}
    remainders: list[tuple[Decimal, str]] = []

    for job_id in sorted(parsed):
        exact_share = (parsed[job_id] * budget_dec) / weight_sum
        floored = int(exact_share.to_integral_value(rounding=ROUND_FLOOR))
        floors[job_id] = floored
        remainders.append((exact_share - Decimal(floored), job_id))

    assigned = sum(floors.values())
    leftover = total_budget - assigned

    # Deterministic tie-breaking: highest fractional remainder first, then lexicographical job_id
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for idx in range(leftover):
        _, target_job = remainders[idx]
        floors[target_job] += 1

    final_sum = sum(floors.values())
    if final_sum != total_budget:
        raise QuotaConservationError(
            f"Largest-remainder conservation violated: allocated {final_sum} != budget {total_budget}"
        )
    return floors


class QuotaConservationLedger:
    """Manages SQLite WAL cold-start employer exposure quotas and urgency boosts."""

    def __init__(self, db: BilateralDatabase, policy: QuotaPolicy) -> None:
        self.db = db
        self.policy = policy

    def upsert_quotas(self, quotas: Iterable[ColdStartJobQuota], now_ts: float) -> int:
        """Insert or update cold-start job posting exposure quotas atomically."""
        rows = [
            (
                q.job_id,
                q.employer_id,
                max(0, int(q.target_slots)),
                max(0, int(q.delivered_slots)),
                str(q.priority_weight),
                float(q.deadline_ts),
                1 if q.active else 0,
                float(now_ts),
            )
            for q in quotas
        ]
        if not rows:
            return 0
        with self.db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO employer_coldstart_quotas
                    (job_id, employer_id, target_slots, delivered_slots, priority_weight, deadline_ts, active, updated_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    employer_id = excluded.employer_id,
                    target_slots = excluded.target_slots,
                    priority_weight = excluded.priority_weight,
                    deadline_ts = excluded.deadline_ts,
                    active = excluded.active,
                    updated_ts = excluded.updated_ts
                """,
                rows,
            )
        return len(rows)

    def allocate_and_seed_batch(
        self,
        run_id: str,
        job_employers: Mapping[str, str],
        weights: Mapping[str, str | int | float | Decimal],
        total_budget: int,
        deadline_ts: float,
        now_ts: float,
    ) -> QuotaAllocationPlan:
        """Allocate conserved batch budget via Hamilton method and persist into SQLite WAL (TRAP-24)."""
        allocations = allocate_largest_remainder(weights=weights, total_budget=total_budget)
        allocated_sum = sum(allocations.values())
        if allocated_sum != total_budget:
            raise QuotaConservationError(f"Allocated sum {allocated_sum} != total_budget {total_budget}")

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO quota_allocation_runs
                    (run_id, total_budget, allocated_sum, created_ts, allocations_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    total_budget,
                    allocated_sum,
                    float(now_ts),
                    json.dumps(allocations, sort_keys=True),
                ),
            )
            for job_id, slots in allocations.items():
                employer_id = job_employers.get(job_id, "emp_unknown")
                weight_str = str(weights.get(job_id, "1.0"))
                conn.execute(
                    """
                    INSERT INTO employer_coldstart_quotas
                        (job_id, employer_id, target_slots, delivered_slots, priority_weight, deadline_ts, active, updated_ts)
                    VALUES (?, ?, ?, 0, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        employer_id = excluded.employer_id,
                        target_slots = excluded.target_slots,
                        priority_weight = excluded.priority_weight,
                        deadline_ts = excluded.deadline_ts,
                        active = excluded.active,
                        updated_ts = excluded.updated_ts
                    """,
                    (
                        job_id,
                        employer_id,
                        int(slots),
                        weight_str,
                        float(deadline_ts),
                        1 if slots > 0 else 0,
                        float(now_ts),
                    ),
                )

        return QuotaAllocationPlan(
            run_id=run_id,
            total_budget=total_budget,
            allocated_sum=allocated_sum,
            allocations=allocations,
            created_ts=now_ts,
        )

    def fetch_all_quotas(self) -> list[ColdStartJobQuota]:
        """Return all persisted cold-start quotas sorted deterministically by job_id."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT job_id, employer_id, target_slots, delivered_slots, priority_weight, deadline_ts, active
                FROM employer_coldstart_quotas
                ORDER BY job_id ASC
                """
            ).fetchall()
        return [
            ColdStartJobQuota(
                job_id=str(row["job_id"]),
                employer_id=str(row["employer_id"]),
                target_slots=int(row["target_slots"]),
                delivered_slots=int(row["delivered_slots"]),
                priority_weight=str(row["priority_weight"]),
                deadline_ts=float(row["deadline_ts"]),
                active=bool(row["active"]),
            )
            for row in rows
        ]

    def compute_boost_signals(
        self,
        job_employers: Iterable[tuple[str, str]],
        now_ts: float,
    ) -> dict[str, QuotaBoostSignal]:
        """Compute cold-start urgency score from remaining quota and time until deadline."""
        quota_map = {q.job_id: q for q in self.fetch_all_quotas()}
        signals: dict[str, QuotaBoostSignal] = {}
        for job_id, employer_id in job_employers:
            quota = quota_map.get(job_id)
            if quota is None or not quota.active or quota.remaining_slots < self.policy.min_active_remaining:
                signals[job_id] = QuotaBoostSignal(
                    job_id=job_id,
                    employer_id=employer_id,
                    is_cold_start=False,
                    remaining_slots=quota.remaining_slots if quota else 0,
                    urgency_score=0.0,
                    hours_to_deadline=0.0,
                )
                continue

            hours_left = max(1.0, (quota.deadline_ts - now_ts) / 3600.0)
            remaining_ratio = quota.remaining_slots / max(1, quota.target_slots)
            time_pressure = min(2.0, self.policy.urgency_horizon_hours / hours_left)
            raw_urgency = remaining_ratio * math.log1p(quota.remaining_slots) * (0.6 + 0.4 * time_pressure)
            capped_urgency = min(self.policy.max_urgency_boost, max(0.0, raw_urgency))
            signals[job_id] = QuotaBoostSignal(
                job_id=job_id,
                employer_id=quota.employer_id,
                is_cold_start=True,
                remaining_slots=quota.remaining_slots,
                urgency_score=capped_urgency,
                hours_to_deadline=hours_left,
            )
        return signals

    def consume_delivered_slots(self, job_ids: Iterable[str], now_ts: float) -> dict[str, int]:
        """Atomically increment delivered_slots (decrement remaining) for active cold-start jobs."""
        consumed: dict[str, int] = {}
        target_ids = [str(jid) for jid in job_ids]
        if not target_ids:
            return consumed
        with self.db.transaction() as conn:
            for job_id in target_ids:
                row = conn.execute(
                    """
                    SELECT target_slots, delivered_slots, active
                    FROM employer_coldstart_quotas
                    WHERE job_id = ?
                    """,
                    (job_id,),
                ).fetchone()
                if row is None:
                    continue
                target = int(row["target_slots"])
                delivered = int(row["delivered_slots"])
                active = bool(row["active"])
                if not active or delivered >= target:
                    continue
                new_delivered = delivered + 1
                new_active = 1 if new_delivered < target else 0
                conn.execute(
                    """
                    UPDATE employer_coldstart_quotas
                    SET delivered_slots = ?, active = ?, updated_ts = ?
                    WHERE job_id = ?
                    """,
                    (new_delivered, new_active, float(now_ts), job_id),
                )
                consumed[job_id] = consumed.get(job_id, 0) + 1
        return consumed

    def ledger_status(self) -> QuotaLedgerStatus:
        """Build aggregate quota ledger status snapshot."""
        quotas = self.fetch_all_quotas()
        total_target = sum(q.target_slots for q in quotas)
        total_delivered = sum(q.delivered_slots for q in quotas)
        total_remaining = sum(q.remaining_slots for q in quotas)
        active_count = sum(1 for q in quotas if q.active and q.remaining_slots > 0)
        ratio = (total_delivered / total_target) if total_target > 0 else 1.0
        return QuotaLedgerStatus(
            total_jobs=len(quotas),
            active_jobs=active_count,
            total_target_slots=total_target,
            total_delivered_slots=total_delivered,
            total_remaining_slots=total_remaining,
            fulfillment_ratio=ratio,
            quotas=tuple(quotas),
        )
