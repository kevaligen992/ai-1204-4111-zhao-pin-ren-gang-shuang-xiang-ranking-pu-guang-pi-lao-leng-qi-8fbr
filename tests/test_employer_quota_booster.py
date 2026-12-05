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


if __name__ == "__main__":
    unittest.main()
