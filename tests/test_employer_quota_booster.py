"""Unit tests for M5 employer_quota_booster covering TRAP-24 largest-remainder conservation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from job_bilateral_rerank.core.bilateral_db import (
    BilateralDatabase,
    QuotaConservationError,
    load_policy_config,
)
from job_bilateral_rerank.employer_quota_booster.contracts import ColdStartJobQuota
from job_bilateral_rerank.employer_quota_booster.service import EmployerQuotaBoosterService


class TestEmployerQuotaBooster(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db = BilateralDatabase(Path(self._tmpdir.name) / "quota.sqlite3")
        self.service = EmployerQuotaBoosterService.from_config(self.db, load_policy_config())

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_trap24_largest_remainder_exact_slot_conservation(self) -> None:
        """TRAP-24: Hamilton largest-remainder preserves exact integer slot sum with zero drift."""
        weights = {"job_a": "1", "job_b": "1", "job_c": "1"}
        alloc = self.service.preview_allocation(weights=weights, total_budget=10)
        self.assertEqual(sum(alloc.values()), 10)
        # Equal remainders (1/3 each) break ties deterministically by lexicographical job_id
        self.assertEqual(alloc, {"job_a": 4, "job_b": 3, "job_c": 3})

        skewed = {"job_x": "3.5", "job_y": "2.5", "job_z": "1.5"}
        alloc_skewed = self.service.preview_allocation(weights=skewed, total_budget=10)
        self.assertEqual(sum(alloc_skewed.values()), 10)
        # Exact shares: 4.666..., 3.333..., 2.0 -> floors 4,3,2 sum=9, largest remainder job_x gets +1
        self.assertEqual(alloc_skewed, {"job_x": 5, "job_y": 3, "job_z": 2})

    def test_trap24_plan_and_persist_conserved_budget_in_wal(self) -> None:
        """TRAP-24: Persisted SQLite quota targets sum exactly to requested batch budget."""
        now_ts = 1_764_820_800.0
        plan = self.service.plan_conserved_budget(
            run_id="run_conserve_01",
            job_employers={"j1": "e1", "j2": "e2", "j3": "e3", "j4": "e4"},
            weights={"j1": "0.17", "j2": "0.29", "j3": "0.31", "j4": "0.23"},
            total_budget=17,
            deadline_ts=now_ts + 24.0 * 3600.0,
            now_ts=now_ts,
        )
        self.assertEqual(plan.allocated_sum, 17)
        status = self.service.get_ledger_status()
        self.assertEqual(status.total_target_slots, 17)
        self.assertEqual(status.total_remaining_slots, 17)
        self.assertEqual(status.total_delivered_slots, 0)

    def test_urgency_increases_as_deadline_approaches(self) -> None:
        now_ts = 1_764_820_800.0
        self.service.register_quotas(
            [
                ColdStartJobQuota("j_urgent", "e1", 5, 0, "1.0", now_ts + 6.0 * 3600.0, True),
                ColdStartJobQuota("j_relaxed", "e2", 5, 0, "1.0", now_ts + 96.0 * 3600.0, True),
            ],
            now_ts=now_ts,
        )
        signals = self.service.get_boost_signals([("j_urgent", "e1"), ("j_relaxed", "e2")], now_ts=now_ts)
        self.assertTrue(signals["j_urgent"].is_cold_start)
        self.assertGreater(signals["j_urgent"].urgency_score, signals["j_relaxed"].urgency_score)

    def test_consuming_delivered_slots_deactivates_fulfilled_job(self) -> None:
        now_ts = 1_764_820_800.0
        self.service.register_quotas(
            [ColdStartJobQuota("j_two", "e1", 2, 0, "1.0", now_ts + 24.0 * 3600.0, True)],
            now_ts=now_ts,
        )
        c1 = self.service.record_delivered_impressions(["j_two"], now_ts=now_ts + 10.0)
        self.assertEqual(c1, {"j_two": 1})
        c2 = self.service.record_delivered_impressions(["j_two"], now_ts=now_ts + 20.0)
        self.assertEqual(c2, {"j_two": 1})
        # Third consumption must be a no-op once target_slots is reached
        c3 = self.service.record_delivered_impressions(["j_two"], now_ts=now_ts + 30.0)
        self.assertEqual(c3, {})

        signals = self.service.get_boost_signals([("j_two", "e1")], now_ts=now_ts + 40.0)
        self.assertFalse(signals["j_two"].is_cold_start)
        self.assertEqual(signals["j_two"].remaining_slots, 0)
        self.assertEqual(signals["j_two"].urgency_score, 0.0)

    def test_invalid_negative_budget_or_weight_raises_conservation_error(self) -> None:
        with self.assertRaises(QuotaConservationError):
            self.service.preview_allocation({"j1": "1.0"}, total_budget=-5)
        with self.assertRaises(QuotaConservationError):
            self.service.preview_allocation({"j1": "-2.0"}, total_budget=5)
        with self.assertRaises(QuotaConservationError):
            self.service.preview_allocation({}, total_budget=3)

    def test_zero_budget_allocates_zero_for_all_jobs_cleanly(self) -> None:
        alloc = self.service.preview_allocation({"j1": "2.0", "j2": "3.0"}, total_budget=0)
        self.assertEqual(alloc, {"j1": 0, "j2": 0})
        self.assertEqual(sum(alloc.values()), 0)

    def test_rebatch_below_delivered_books_over_delivery_without_inversion(self) -> None:
        """Lowering a target below lifetime delivery must not invert the ledger.

        Instead the excess is booked as over-delivery, charged delivery stays
        within the new target, and the new batch's proportional split is kept.
        """
        now_ts = 1_764_820_800.0
        epoch0 = self.service.plan_conserved_budget(
            run_id="rebatch_e0",
            job_employers={"j_heat": "e1", "j_a": "e2", "j_b": "e3"},
            weights={"j_heat": "5", "j_a": "3", "j_b": "2"},
            total_budget=10,
            deadline_ts=now_ts + 24.0 * 3600.0,
            now_ts=now_ts,
        )
        self.assertEqual(epoch0.allocations["j_heat"], 5)
        for step in range(5):
            self.service.record_delivered_impressions(["j_heat"], now_ts=now_ts + 10.0 + step)

        epoch1 = self.service.plan_conserved_budget(
            run_id="rebatch_e1",
            job_employers={"j_heat": "e1", "j_c": "e4", "j_d": "e5"},
            weights={"j_heat": "1", "j_c": "1", "j_d": "1"},
            total_budget=9,
            deadline_ts=now_ts + 48.0 * 3600.0,
            now_ts=now_ts + 100.0,
        )
        # New epoch keeps the exact Hamilton split: each job gets 3 slots.
        self.assertEqual(epoch1.allocations, {"j_c": 3, "j_d": 3, "j_heat": 3})
        self.assertEqual(epoch1.over_delivered_total, 2)
        self.assertEqual(epoch1.parent_epoch_id, epoch0.epoch_id)
        self.assertEqual(epoch1.linkage_mode, "epoch_bridge")

        heat = next(q for q in self.service.get_ledger_status().quotas if q.job_id == "j_heat")
        self.assertEqual(heat.target_slots, 3)
        self.assertEqual(heat.delivered_slots, 3)
        self.assertEqual(heat.charged_delivered_slots, 3)
        self.assertEqual(heat.over_delivered_slots, 0)
        self.assertEqual(heat.remaining_slots, 0)
        self.assertFalse(heat.active)

        status = self.service.get_ledger_status()
        self.assertEqual(
            status.total_charged_delivered_slots + status.total_remaining_slots,
            status.total_target_slots,
        )
        self.assertEqual(status.total_over_delivered_slots, 2)

        bridge = next(b for b in epoch1.receipt.bridges if b.job_id == "j_heat")
        self.assertEqual(bridge.prior_target_slots, 5)
        self.assertEqual(bridge.prior_delivered_slots, 5)
        self.assertEqual(bridge.prior_over_delivered_slots, 0)
        self.assertEqual(bridge.new_target_slots, 3)
        self.assertEqual(bridge.booked_delivered_slots, 3)
        self.assertEqual(bridge.over_delivered_after, 2)
        self.assertEqual(bridge.over_delivered_delta, 2)
        # Lifetime delivery is preserved across the epoch boundary.
        self.assertEqual(
            bridge.prior_delivered_slots + bridge.prior_over_delivered_slots,
            5,
        )

        report = self.service.reconcile_epochs()
        self.assertTrue(report.consistent)
        self.assertEqual(report.lineage_roots, (epoch0.epoch_id,))
        self.assertEqual(report.over_delivered_total, 2)

    def test_epoch_chain_preserves_delivery_continuity_for_under_target(self) -> None:
        """When new target exceeds prior delivery, booked delivery carries over and tops up."""
        now_ts = 1_764_820_800.0
        self.service.plan_conserved_budget(
            run_id="cont_e0",
            job_employers={"j_cont": "e1", "j_fill": "e2"},
            weights={"j_cont": "3", "j_fill": "2"},
            total_budget=10,
            deadline_ts=now_ts + 24.0 * 3600.0,
            now_ts=now_ts,
        )
        # j_cont is allocated 6 (weight 3/5 x 10); deliver only 2.
        self.service.record_delivered_impressions(["j_cont"], now_ts=now_ts + 1.0)
        self.service.record_delivered_impressions(["j_cont"], now_ts=now_ts + 2.0)

        epoch1 = self.service.plan_conserved_budget(
            run_id="cont_e1",
            job_employers={"j_cont": "e1", "j_other": "e3"},
            weights={"j_cont": "6", "j_other": "4"},
            total_budget=10,
            deadline_ts=now_ts + 48.0 * 3600.0,
            now_ts=now_ts + 10.0,
        )
        self.assertEqual(epoch1.allocations["j_cont"], 6)
        cont = next(q for q in self.service.get_ledger_status().quotas if q.job_id == "j_cont")
        self.assertEqual(cont.delivered_slots, 2)
        self.assertEqual(cont.remaining_slots, 4)
        self.assertTrue(cont.active)
        self.assertEqual(cont.over_delivered_slots, 0)

        consumed = self.service.record_delivered_impressions(
            ["j_cont"] * 4, now_ts=now_ts + 20.0
        )
        self.assertEqual(consumed, {"j_cont": 4})
        cont = next(q for q in self.service.get_ledger_status().quotas if q.job_id == "j_cont")
        self.assertEqual(cont.delivered_slots, 6)
        self.assertFalse(cont.active)
        self.assertTrue(self.service.reconcile_epochs().consistent)

    def test_rebatch_is_idempotent_on_identical_request(self) -> None:
        now_ts = 1_764_820_800.0
        first = self.service.plan_conserved_budget(
            run_id="idem_run",
            job_employers={"j1": "e1", "j2": "e2"},
            weights={"j1": "1", "j2": "1"},
            total_budget=10,
            deadline_ts=now_ts + 24.0 * 3600.0,
            now_ts=now_ts,
        )
        self.assertFalse(first.idempotent_replay)
        replay = self.service.plan_conserved_budget(
            run_id="idem_run",
            job_employers={"j1": "e1", "j2": "e2"},
            weights={"j1": "1", "j2": "1"},
            total_budget=10,
            deadline_ts=now_ts + 24.0 * 3600.0,
            now_ts=now_ts + 5.0,
        )
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.receipt.receipt_id, first.receipt.receipt_id)
        self.assertEqual(replay.epoch_id, first.epoch_id)
        self.assertEqual(replay.allocations, first.allocations)
        # Idempotent replay must not create a second epoch or deliver more state.
        self.assertEqual(len(self.service.fetch_epochs()), 1)
        status = self.service.get_ledger_status()
        self.assertEqual(status.total_target_slots, 10)
        self.assertEqual(status.total_delivered_slots, 0)

    def test_rebatch_history_and_epoch_lookup_are_traceable(self) -> None:
        now_ts = 1_764_820_800.0
        for idx in range(3):
            self.service.plan_conserved_budget(
                run_id=f"hist_run_{idx}",
                job_employers={"j1": "e1", "j2": "e2"},
                weights={"j1": str(idx + 1), "j2": "1"},
                total_budget=6 + idx,
                deadline_ts=now_ts + (idx + 1) * 3600.0,
                now_ts=now_ts + idx * 10.0,
            )
        epochs = self.service.fetch_epochs()
        self.assertEqual(len(epochs), 3)
        # Each successive epoch links to the previous head, forming one lineage.
        parents = {epoch.epoch_id: epoch.parent_epoch_id for epoch in epochs}
        roots = [eid for eid, parent in parents.items() if parent is None]
        self.assertEqual(len(roots), 1)
        history = self.service.get_rebatch_history(limit=5)
        self.assertEqual(len(history), 3)
        self.assertTrue(all("linkage_decision" in item for item in history))
        self.assertTrue(all("reconciliation" in item for item in history))

        # A receipt is retrievable by the request fingerprint that produced it.
        receipt = self.service.find_receipt(history[0]["request_fingerprint"])
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt.epoch_id, history[0]["epoch_id"])

    def test_direct_target_below_delivered_upsert_is_rejected(self) -> None:
        now_ts = 1_764_820_800.0
        self.service.register_quotas(
            [ColdStartJobQuota("j_guard", "e1", 5, 0, "1.0", now_ts + 3600.0, True)],
            now_ts=now_ts,
        )
        for step in range(5):
            self.service.record_delivered_impressions(["j_guard"], now_ts=now_ts + step)
        with self.assertRaises(QuotaConservationError):
            self.service.register_quotas(
                [ColdStartJobQuota("j_guard", "e1", 3, 5, "1.0", now_ts + 3600.0, True)],
                now_ts=now_ts + 10.0,
            )

    def test_rebatch_rejects_run_id_reuse_with_different_payload(self) -> None:
        now_ts = 1_764_820_800.0
        self.service.plan_conserved_budget(
            run_id="shared_run",
            job_employers={"j1": "e1", "j2": "e2"},
            weights={"j1": "1", "j2": "1"},
            total_budget=10,
            deadline_ts=now_ts + 3600.0,
            now_ts=now_ts,
        )
        with self.assertRaises(QuotaConservationError):
            self.service.plan_conserved_budget(
                run_id="shared_run",
                job_employers={"j1": "e1", "j3": "e3"},
                weights={"j1": "1", "j3": "2"},
                total_budget=10,
                deadline_ts=now_ts + 7200.0,
                now_ts=now_ts + 5.0,
            )

    def test_linkage_decision_documents_both_rejected_alternatives(self) -> None:
        decision = self.service.resolve_linkage_decision()
        self.assertEqual(decision.mode, "epoch_bridge")
        rejected_modes = {alt["mode"] for alt in decision.rejected_alternatives}
        self.assertEqual(rejected_modes, {"floor_target_to_delivered", "isolated_epoch_ledger"})
        self.assertTrue(decision.basis)

    def test_epoch_reconciliation_flags_a_planted_inversion_bridge(self) -> None:
        """A corrupted bridge row with booked>target is detected as an inversion."""
        now_ts = 1_764_820_800.0
        self.service.plan_conserved_budget(
            run_id="detect_e0",
            job_employers={"j1": "e1", "j2": "e2"},
            weights={"j1": "3", "j2": "2"},
            total_budget=10,
            deadline_ts=now_ts + 3600.0,
            now_ts=now_ts,
        )
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT bridge_id FROM quota_epoch_bridges ORDER BY bridge_id LIMIT 1"
            ).fetchone()
            conn.execute(
                "UPDATE quota_epoch_bridges SET booked_delivered_slots = new_target_slots + 1 "
                "WHERE bridge_id = ?",
                (int(row["bridge_id"]),),
            )
        report = self.service.reconcile_epochs()
        self.assertFalse(report.consistent)
        self.assertTrue(any("inversion" in d for d in report.discrepancies))


if __name__ == "__main__":
    unittest.main()
