"""SQLite WAL cold-start quota ledger with exact largest-remainder slot conservation."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from typing import Any, Iterable, Mapping

from job_bilateral_rerank.core.bilateral_db import (
    BilateralDatabase,
    QuotaConservationError,
)
from job_bilateral_rerank.employer_quota_booster.contracts import (
    ColdStartJobQuota,
    QuotaAllocationPlan,
    QuotaBoostSignal,
    QuotaEpochBridge,
    QuotaEpochRecord,
    QuotaEpochReconciliationReport,
    QuotaLedgerStatus,
    QuotaLinkageDecision,
    QuotaPolicy,
    QuotaRebatchReceipt,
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
        """Insert or update cold-start job posting exposure quotas atomically.

        Rejects direct target-below-delivered inversion; a lowered target must go
        through :meth:`allocate_and_seed_batch` so the excess is booked as
        over-delivery instead of silently inverting the row.
        """
        quota_list = list(quotas)
        for q in quota_list:
            if int(q.target_slots) < int(q.delivered_slots):
                raise QuotaConservationError(
                    f"Quota {q.job_id}: delivered_slots({q.delivered_slots}) > target_slots({q.target_slots}) "
                    "would invert the ledger; use batch rebatch to book over-delivery"
                )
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
            for q in quota_list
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
        """Allocate a conserved new batch epoch and bridge prior delivery into it.

        The batch target of every job is set to its exact Hamilton allocation so
        the new batch's proportional weight split is preserved (no sibling
        crowding). Prior lifetime delivery is bridged into the new epoch: the
        charged portion is ``min(lifetime, new_target)`` and any excess is
        recorded as over-delivery rather than folded back into the target. This
        makes ``charged_delivered <= target_slots`` hold by construction and
        keeps cross-epoch delivery continuity for reconciliation. The whole
        operation is idempotent on a request fingerprint and yields a receipt.
        """
        run_id = str(run_id)
        weights_raw = {str(job_id): str(raw) for job_id, raw in weights.items()}
        employers_raw = {str(job_id): str(emp) for job_id, emp in job_employers.items()}
        allocations = allocate_largest_remainder(weights=weights_raw, total_budget=total_budget)
        allocated_sum = sum(allocations.values())
        if allocated_sum != total_budget:
            raise QuotaConservationError(f"Allocated sum {allocated_sum} != total_budget {total_budget}")

        fingerprint = self._request_fingerprint(
            run_id=run_id,
            weights=weights_raw,
            job_employers=employers_raw,
            total_budget=total_budget,
            deadline_ts=float(deadline_ts),
        )

        replay = self._load_receipt(fingerprint)
        if replay is not None:
            return self._plan_from_receipt(replay)

        with self.db.transaction() as conn:
            collision = conn.execute(
                "SELECT request_fingerprint FROM quota_rebatch_receipts WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            if collision and any(str(row["request_fingerprint"]) != fingerprint for row in collision):
                raise QuotaConservationError(
                    f"run_id {run_id} already used by a different rebatch payload; retries are idempotent "
                    "only for an identical request"
                )

        linkage_decision = self.resolve_linkage_decision()
        parent_epoch_id = self._latest_epoch_id()
        epoch_id = self._derive_epoch_id(run_id=run_id, fingerprint=fingerprint)

        # Build bridge rows from the current ledger head before mutating it.
        bridges: list[QuotaEpochBridge] = []
        apply_rows: list[tuple[str, str, int, int, str, float, int, float]] = []
        with self.db.transaction() as conn:
            prior_rows = {
                str(row["job_id"]): row
                for row in conn.execute(
                    "SELECT job_id, employer_id, target_slots, delivered_slots FROM employer_coldstart_quotas"
                ).fetchall()
            }
            for job_id, new_target in allocations.items():
                employer_id = employers_raw.get(job_id, "emp_unknown")
                prior = prior_rows.get(job_id)
                prior_target = int(prior["target_slots"]) if prior is not None else 0
                prior_delivered_charged = int(prior["delivered_slots"]) if prior is not None else 0
                prior_over = self._current_over_delivered(conn, job_id)
                prior_lifetime = prior_delivered_charged + prior_over
                booked = min(prior_lifetime, max(0, new_target))
                over_after = max(0, prior_lifetime - max(0, new_target))
                bridge = QuotaEpochBridge(
                    epoch_id=epoch_id,
                    parent_epoch_id=parent_epoch_id,
                    job_id=job_id,
                    prior_target_slots=prior_target,
                    prior_delivered_slots=prior_delivered_charged,
                    prior_over_delivered_slots=prior_over,
                    new_target_slots=int(new_target),
                    booked_delivered_slots=int(booked),
                    over_delivered_delta=int(over_after - prior_over),
                    over_delivered_after=int(over_after),
                )
                bridges.append(bridge)
                apply_rows.append(
                    (
                        job_id,
                        employer_id,
                        int(new_target),
                        int(booked),
                        weights_raw.get(job_id, "1.0"),
                        float(deadline_ts),
                        1 if booked < int(new_target) else 0,
                        float(now_ts),
                    )
                )

            conn.execute(
                """
                INSERT OR REPLACE INTO quota_allocation_runs
                    (run_id, total_budget, allocated_sum, created_ts, allocations_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, total_budget, allocated_sum, float(now_ts), json.dumps(allocations, sort_keys=True)),
            )
            conn.execute(
                """
                INSERT INTO quota_epochs
                    (epoch_id, parent_epoch_id, run_id, total_budget, created_ts, allocations_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    epoch_id,
                    parent_epoch_id,
                    run_id,
                    total_budget,
                    float(now_ts),
                    json.dumps(allocations, sort_keys=True),
                ),
            )
            for bridge in bridges:
                conn.execute(
                    """
                    INSERT INTO quota_epoch_bridges
                        (epoch_id, parent_epoch_id, job_id, prior_target_slots, prior_delivered_slots,
                         prior_over_delivered_slots, new_target_slots, booked_delivered_slots,
                         over_delivered_delta, over_delivered_after, created_ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bridge.epoch_id,
                        bridge.parent_epoch_id,
                        bridge.job_id,
                        bridge.prior_target_slots,
                        bridge.prior_delivered_slots,
                        bridge.prior_over_delivered_slots,
                        bridge.new_target_slots,
                        bridge.booked_delivered_slots,
                        bridge.over_delivered_delta,
                        bridge.over_delivered_after,
                        float(now_ts),
                    ),
                )
            conn.executemany(
                """
                INSERT INTO employer_coldstart_quotas
                    (job_id, employer_id, target_slots, delivered_slots, priority_weight, deadline_ts, active, updated_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    employer_id = excluded.employer_id,
                    target_slots = excluded.target_slots,
                    delivered_slots = excluded.delivered_slots,
                    priority_weight = excluded.priority_weight,
                    deadline_ts = excluded.deadline_ts,
                    active = excluded.active,
                    updated_ts = excluded.updated_ts
                """,
                apply_rows,
            )
            snapshot_rows = [
                (
                    epoch_id,
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                    row[5],
                    row[6],
                )
                for row in apply_rows
            ]
            conn.executemany(
                """
                INSERT INTO quota_epoch_snapshots
                    (epoch_id, job_id, employer_id, target_slots, delivered_slots,
                     priority_weight, deadline_ts, active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                snapshot_rows,
            )

            # Reconcile within the same transaction so an inconsistent epoch chain
            # is rolled back rather than persisted, and the receipt is stored
            # atomically with the mutation for exact-once idempotent retries.
            reconciliation = self._reconcile_epochs_conn(conn)
            over_total = sum(bridge.over_delivered_after for bridge in bridges)
            receipt = QuotaRebatchReceipt(
                receipt_id=self._derive_receipt_id(fingerprint),
                request_fingerprint=fingerprint,
                run_id=run_id,
                epoch_id=epoch_id,
                parent_epoch_id=parent_epoch_id,
                linkage_mode=linkage_decision.mode,
                applied=True,
                idempotent_replay=False,
                total_budget=int(total_budget),
                allocated_sum=allocated_sum,
                allocations=dict(allocations),
                over_delivered_total=over_total,
                bridges=tuple(bridges),
                linkage_decision=linkage_decision,
                reconciliation=reconciliation,
                created_ts=float(now_ts),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO quota_rebatch_receipts
                    (request_fingerprint, receipt_id, run_id, epoch_id, linkage_mode, applied,
                     request_json, receipt_json, created_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fingerprint,
                    receipt.receipt_id,
                    receipt.run_id,
                    receipt.epoch_id,
                    receipt.linkage_mode,
                    1 if receipt.applied else 0,
                    json.dumps({"request_fingerprint": fingerprint}, sort_keys=True),
                    json.dumps(receipt.to_dict(), sort_keys=True),
                    float(receipt.created_ts),
                ),
            )

        return self._plan_from_receipt(receipt)

    # ------------------------------------------------------------------
    # Epoch linkage, receipts, and cross-epoch reconciliation
    # ------------------------------------------------------------------

    def resolve_linkage_decision(self) -> QuotaLinkageDecision:
        """Adjudicate how a new batch epoch is linked to the prior ledger head.

        Two naive options are rejected: raising the target floor to lifetime
        delivery keeps a single table balanced but consumes budget the Hamilton
        split never granted to that job, distorting sibling proportions; a fully
        isolated epoch preserves proportions but severs prior-delivery
        continuity, making cross-epoch reconciliation impossible. The adopted
        mechanism keeps the exact allocation as the new target (proportion-
        preserving) and bridges prior lifetime delivery with a booked/over
        split so charged delivery never exceeds the target while over-delivery
        stays visible and continuous.
        """
        return QuotaLinkageDecision(
            mode="epoch_bridge",
            basis=(
                "New epoch target equals the exact Hamilton allocation, preserving batch proportions; "
                "prior lifetime delivery is inherited through a parent-linked bridge where "
                "booked_delivered=min(lifetime,new_target) and over_delivered=max(0,lifetime-new_target). "
                "This guarantees charged_delivered<=target_slots (no inversion) while keeping cross-epoch "
                "delivery continuity, so a single reconciliation spans the whole epoch chain."
            ),
            rejected_alternatives=(
                {
                    "mode": "floor_target_to_delivered",
                    "reason": "Raising the target to lifetime delivery keeps one table balanced but grants "
                    "the job budget the proportional allocation withheld, crowding sibling jobs.",
                },
                {
                    "mode": "isolated_epoch_ledger",
                    "reason": "A detached epoch preserves the new split but drops inherited delivery, "
                    "severing cross-epoch reconciliation.",
                },
            ),
        )

    def _request_fingerprint(
        self,
        run_id: str,
        weights: Mapping[str, str],
        job_employers: Mapping[str, str],
        total_budget: int,
        deadline_ts: float,
    ) -> str:
        canonical = json.dumps(
            {
                "run_id": run_id,
                "weights": dict(sorted(weights.items())),
                "job_employers": dict(sorted(job_employers.items())),
                "total_budget": int(total_budget),
                "deadline_ts": round(float(deadline_ts), 6),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _derive_epoch_id(run_id: str, fingerprint: str) -> str:
        digest = hashlib.sha256(f"{run_id}|{fingerprint}".encode("utf-8")).hexdigest()[:12]
        return f"epoch_{digest}"

    @staticmethod
    def _derive_receipt_id(fingerprint: str) -> str:
        return f"receipt_{fingerprint[:16]}"

    def _latest_epoch_id(self) -> str | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT epoch_id FROM quota_epochs ORDER BY created_ts DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return str(row["epoch_id"]) if row is not None else None

    @staticmethod
    def _current_over_delivered(conn: Any, job_id: str) -> int:
        row = conn.execute(
            """
            SELECT over_delivered_after FROM quota_epoch_bridges
            WHERE job_id = ?
            ORDER BY bridge_id DESC
            LIMIT 1
            """,
            (str(job_id),),
        ).fetchone()
        return int(row["over_delivered_after"]) if row is not None else 0

    def _load_receipt(self, fingerprint: str) -> QuotaRebatchReceipt | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT receipt_json FROM quota_rebatch_receipts WHERE request_fingerprint = ?",
                (fingerprint,),
            ).fetchone()
        if row is None:
            return None
        return self._receipt_from_json(str(row["receipt_json"]), replay=True)

    def _receipt_from_json(self, raw: str, replay: bool) -> QuotaRebatchReceipt:
        data = json.loads(raw)
        decision_raw = data.get("linkage_decision") or {}
        reconciliation_raw = data.get("reconciliation") or {}
        bridges = tuple(
            QuotaEpochBridge(
                epoch_id=str(b["epoch_id"]),
                parent_epoch_id=b.get("parent_epoch_id"),
                job_id=str(b["job_id"]),
                prior_target_slots=int(b["prior_target_slots"]),
                prior_delivered_slots=int(b["prior_delivered_slots"]),
                prior_over_delivered_slots=int(b.get("prior_over_delivered_slots", 0)),
                new_target_slots=int(b["new_target_slots"]),
                booked_delivered_slots=int(b["booked_delivered_slots"]),
                over_delivered_delta=int(b["over_delivered_delta"]),
                over_delivered_after=int(b["over_delivered_after"]),
            )
            for b in (data.get("bridges") or ())
        )
        return QuotaRebatchReceipt(
            receipt_id=str(data["receipt_id"]),
            request_fingerprint=str(data["request_fingerprint"]),
            run_id=str(data["run_id"]),
            epoch_id=str(data["epoch_id"]),
            parent_epoch_id=data.get("parent_epoch_id"),
            linkage_mode=str(data["linkage_mode"]),
            applied=bool(data["applied"]),
            idempotent_replay=bool(replay),
            total_budget=int(data["total_budget"]),
            allocated_sum=int(data["allocated_sum"]),
            allocations={str(k): int(v) for k, v in (data.get("allocations") or {}).items()},
            over_delivered_total=int(data.get("over_delivered_total", 0)),
            bridges=bridges,
            linkage_decision=QuotaLinkageDecision(
                mode=str(decision_raw.get("mode", str(data["linkage_mode"]))),
                basis=str(decision_raw.get("basis", "")),
                rejected_alternatives=tuple(
                    dict(alt) for alt in (decision_raw.get("rejected_alternatives") or ())
                ),
            ),
            reconciliation=QuotaEpochReconciliationReport(
                consistent=bool(reconciliation_raw.get("consistent", True)),
                checked_epochs=int(reconciliation_raw.get("checked_epochs", 0)),
                checked_bridges=int(reconciliation_raw.get("checked_bridges", 0)),
                lineage_roots=tuple(str(r) for r in (reconciliation_raw.get("lineage_roots") or ())),
                over_delivered_total=int(reconciliation_raw.get("over_delivered_total", 0)),
                discrepancies=tuple(str(d) for d in (reconciliation_raw.get("discrepancies") or ())),
            ),
            created_ts=float(data["created_ts"]),
        )

    @staticmethod
    def _plan_from_receipt(receipt: QuotaRebatchReceipt) -> QuotaAllocationPlan:
        return QuotaAllocationPlan(
            run_id=receipt.run_id,
            total_budget=receipt.total_budget,
            allocated_sum=receipt.allocated_sum,
            allocations=dict(receipt.allocations),
            created_ts=receipt.created_ts,
            epoch_id=receipt.epoch_id,
            parent_epoch_id=receipt.parent_epoch_id,
            linkage_mode=receipt.linkage_mode,
            over_delivered_total=receipt.over_delivered_total,
            idempotent_replay=receipt.idempotent_replay,
            linkage_decision=receipt.linkage_decision,
            reconciliation=receipt.reconciliation,
            receipt=receipt,
        )

    def fetch_epochs(self) -> list[QuotaEpochRecord]:
        """Return all persisted batch epochs newest-first for traceable history lookup."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT epoch_id, parent_epoch_id, run_id, total_budget, created_ts, allocations_json
                FROM quota_epochs
                ORDER BY created_ts DESC, rowid DESC
                """
            ).fetchall()
        records: list[QuotaEpochRecord] = []
        for row in rows:
            records.append(
                QuotaEpochRecord(
                    epoch_id=str(row["epoch_id"]),
                    parent_epoch_id=row["parent_epoch_id"],
                    run_id=str(row["run_id"]),
                    total_budget=int(row["total_budget"]),
                    created_ts=float(row["created_ts"]),
                    allocations={str(k): int(v) for k, v in json.loads(str(row["allocations_json"])).items()},
                )
            )
        return records

    def fetch_receipt(self, request_fingerprint: str) -> QuotaRebatchReceipt | None:
        """Look up a stored rebatch receipt by the canonical request fingerprint."""
        return self._load_receipt(str(request_fingerprint))

    def list_rebatch_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent rebatch receipts newest-first for audit re-query."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT receipt_json, created_ts FROM quota_rebatch_receipts
                ORDER BY created_ts DESC, rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [json.loads(str(row["receipt_json"])) for row in rows]

    def reconcile_epochs(self) -> QuotaEpochReconciliationReport:
        """Verify batch conservation and cross-epoch bridge continuity."""
        with self.db.transaction() as conn:
            return self._reconcile_epochs_conn(conn)

    def _reconcile_epochs_conn(self, conn: Any) -> QuotaEpochReconciliationReport:
        discrepancies: list[str] = []
        epoch_rows = conn.execute(
            "SELECT epoch_id, parent_epoch_id, total_budget, allocations_json FROM quota_epochs"
        ).fetchall()
        bridge_rows = conn.execute(
            """
            SELECT epoch_id, parent_epoch_id, job_id, prior_target_slots, prior_delivered_slots,
                   prior_over_delivered_slots, new_target_slots, booked_delivered_slots,
                   over_delivered_delta, over_delivered_after
            FROM quota_epoch_bridges
            ORDER BY bridge_id ASC
            """
        ).fetchall()
        snapshot_rows = conn.execute(
            """
            SELECT epoch_id, job_id, target_slots, delivered_slots
            FROM quota_epoch_snapshots
            """
        ).fetchall()

        epoch_ids = {str(row["epoch_id"]) for row in epoch_rows}
        roots: list[str] = []
        for row in epoch_rows:
            epoch_id = str(row["epoch_id"])
            parent = row["parent_epoch_id"]
            total_budget = int(row["total_budget"])
            allocations = json.loads(str(row["allocations_json"]))
            allocated_sum = sum(int(v) for v in allocations.values())
            if allocated_sum != total_budget:
                discrepancies.append(
                    f"epoch {epoch_id}: allocated_sum({allocated_sum})!=total_budget({total_budget})"
                )
            if parent is None:
                roots.append(epoch_id)
            elif str(parent) not in epoch_ids and str(parent) != epoch_id:
                discrepancies.append(f"epoch {epoch_id}: missing parent epoch {parent}")

        snapshot_map: dict[tuple[str, str], tuple[int, int]] = {
            (str(row["epoch_id"]), str(row["job_id"])): (int(row["target_slots"]), int(row["delivered_slots"]))
            for row in snapshot_rows
        }
        over_total = 0
        for row in bridge_rows:
            epoch_id = str(row["epoch_id"])
            job_id = str(row["job_id"])
            prior_lifetime = int(row["prior_delivered_slots"]) + int(row["prior_over_delivered_slots"])
            new_target = int(row["new_target_slots"])
            booked = int(row["booked_delivered_slots"])
            over_after = int(row["over_delivered_after"])
            delta = int(row["over_delivered_delta"])
            over_total += over_after
            if booked > new_target:
                discrepancies.append(
                    f"bridge {epoch_id}/{job_id}: booked_delivered({booked})>target({new_target}) delivered-over-target inversion"
                )
            if booked + over_after != prior_lifetime:
                discrepancies.append(
                    f"bridge {epoch_id}/{job_id}: booked+over({booked + over_after})!=prior_lifetime({prior_lifetime})"
                )
            if over_after != max(0, prior_lifetime - new_target):
                discrepancies.append(f"bridge {epoch_id}/{job_id}: over_delivered_after mismatch")
            if delta != over_after - int(row["prior_over_delivered_slots"]):
                discrepancies.append(f"bridge {epoch_id}/{job_id}: over_delivered_delta mismatch")
            snap = snapshot_map.get((epoch_id, job_id))
            if snap is not None and (snap[0] != new_target or snap[1] != booked):
                discrepancies.append(f"bridge {epoch_id}/{job_id}: snapshot does not match target/booked")
            allocation = json.loads(
                str(next((r["allocations_json"] for r in epoch_rows if str(r["epoch_id"]) == epoch_id), "{}"))
            )
            if int(allocation.get(job_id, 0)) != new_target:
                discrepancies.append(f"bridge {epoch_id}/{job_id}: new_target != epoch allocation")

        return QuotaEpochReconciliationReport(
            consistent=not discrepancies,
            checked_epochs=len(epoch_rows),
            checked_bridges=len(bridge_rows),
            lineage_roots=tuple(sorted(roots)),
            over_delivered_total=over_total,
            discrepancies=tuple(discrepancies),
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
        """Build aggregate quota ledger status snapshot with charged/over delivery split."""
        quotas = self.fetch_all_quotas()
        with self.db.transaction() as conn:
            over_by_job = {
                str(row["job_id"]): int(row["over_delivered_after"])
                for row in conn.execute(
                    """
                    SELECT job_id, over_delivered_after FROM quota_epoch_bridges b
                    WHERE bridge_id = (
                        SELECT MAX(bridge_id) FROM quota_epoch_bridges b2 WHERE b2.job_id = b.job_id
                    )
                    """
                ).fetchall()
            }

        total_target = sum(q.target_slots for q in quotas)
        # Stored delivered_slots is delivery charged against the current target;
        # lifetime delivery additionally includes the over-delivered excess per job.
        total_charged = sum(min(q.delivered_slots, q.target_slots) for q in quotas)
        total_over = sum(over_by_job.get(q.job_id, 0) for q in quotas)
        total_delivered = total_charged + total_over
        total_remaining = sum(q.remaining_slots for q in quotas)
        active_count = sum(1 for q in quotas if q.active and q.remaining_slots > 0)
        ratio = (total_charged / total_target) if total_target > 0 else 1.0
        return QuotaLedgerStatus(
            total_jobs=len(quotas),
            active_jobs=active_count,
            total_target_slots=total_target,
            total_delivered_slots=total_delivered,
            total_remaining_slots=total_remaining,
            fulfillment_ratio=ratio,
            total_charged_delivered_slots=total_charged,
            total_over_delivered_slots=total_over,
            quotas=tuple(quotas),
        )
