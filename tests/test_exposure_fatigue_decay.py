"""Unit tests for M4 exposure_fatigue_decay SQLite WAL tracker and cooldown windows."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase, BilateralDomainError, load_policy_config
from job_bilateral_rerank.exposure_fatigue_decay.contracts import ExposureEventRecord
from job_bilateral_rerank.exposure_fatigue_decay.service import ExposureFatigueDecayService


class TestExposureFatigueDecay(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db = BilateralDatabase(Path(self._tmpdir.name) / "fatigue.sqlite3")
        self.service = ExposureFatigueDecayService.from_config(self.db, load_policy_config())

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_repeated_impressions_monotonically_reduce_multiplier(self) -> None:
        base_ts = 1_764_820_800.0
        fresh = self.service.evaluate_candidates_jobs("cand_1", [("job_1", "emp_1")], base_ts)["job_1"]
        self.assertAlmostEqual(fresh.fatigue_multiplier, 1.0, places=6)

        self.service.record_event(ExposureEventRecord("cand_1", "job_1", "emp_1", "impression", base_ts))
        after_one = self.service.evaluate_candidates_jobs("cand_1", [("job_1", "emp_1")], base_ts + 60.0)["job_1"]

        self.service.record_event(ExposureEventRecord("cand_1", "job_1", "emp_1", "impression", base_ts + 120.0))
        after_two = self.service.evaluate_candidates_jobs("cand_1", [("job_1", "emp_1")], base_ts + 180.0)["job_1"]

        self.assertLess(after_one.fatigue_multiplier, fresh.fatigue_multiplier)
        self.assertLess(after_two.fatigue_multiplier, after_one.fatigue_multiplier)
        self.assertFalse(after_two.in_cooldown)

    def test_cooldown_triggers_after_max_unclicked_and_expires_after_window(self) -> None:
        base_ts = 1_764_820_800.0
        events = [
            ExposureEventRecord("cand_cd", "job_cd", "emp_1", "impression", base_ts),
            ExposureEventRecord("cand_cd", "job_cd", "emp_1", "skip", base_ts + 600.0),
            ExposureEventRecord("cand_cd", "job_cd", "emp_1", "skip", base_ts + 1200.0),
        ]
        self.service.record_batch(events)

        during = self.service.evaluate_candidates_jobs("cand_cd", [("job_cd", "emp_1")], base_ts + 3600.0)["job_cd"]
        self.assertTrue(during.in_cooldown)
        self.assertAlmostEqual(during.fatigue_multiplier, self.service.policy.min_multiplier, places=6)
        self.assertGreater(during.cooldown_remaining_hours, 10.0)

        after_window = self.service.evaluate_candidates_jobs(
            "cand_cd", [("job_cd", "emp_1")], base_ts + 15.0 * 3600.0
        )["job_cd"]
        self.assertFalse(after_window.in_cooldown)
        self.assertGreater(after_window.fatigue_multiplier, during.fatigue_multiplier)

    def test_click_event_resets_unclicked_streak_and_recovers_multiplier(self) -> None:
        base_ts = 1_764_820_800.0
        self.service.record_batch(
            [
                ExposureEventRecord("cand_rec", "job_a", "emp_1", "impression", base_ts),
                ExposureEventRecord("cand_rec", "job_a", "emp_1", "skip", base_ts + 300.0),
                ExposureEventRecord("cand_rec", "job_a", "emp_1", "skip", base_ts + 600.0),
            ]
        )
        before_click = self.service.evaluate_candidates_jobs("cand_rec", [("job_a", "emp_1")], base_ts + 900.0)["job_a"]
        self.assertTrue(before_click.in_cooldown)

        self.service.record_event(ExposureEventRecord("cand_rec", "job_a", "emp_1", "click", base_ts + 1000.0))
        after_click = self.service.evaluate_candidates_jobs("cand_rec", [("job_a", "emp_1")], base_ts + 1100.0)["job_a"]
        self.assertFalse(after_click.in_cooldown)
        self.assertGreater(after_click.fatigue_multiplier, before_click.fatigue_multiplier)

    def test_employer_level_spillover_reduces_sibling_job_score(self) -> None:
        base_ts = 1_764_820_800.0
        self.service.record_batch(
            [
                ExposureEventRecord("cand_emp", "job_e1", "emp_shared", "impression", base_ts),
                ExposureEventRecord("cand_emp", "job_e2", "emp_shared", "impression", base_ts + 100.0),
            ]
        )
        adj = self.service.evaluate_candidates_jobs(
            "cand_emp", [("job_e3", "emp_shared"), ("job_other", "emp_fresh")], base_ts + 200.0
        )
        self.assertEqual(adj["job_e3"].recent_employer_impressions, 2)
        self.assertLess(adj["job_e3"].fatigue_multiplier, adj["job_other"].fatigue_multiplier)

    def test_invalid_event_type_rejected_and_summary_counts_accurate(self) -> None:
        base_ts = 1_764_820_800.0
        with self.assertRaises(BilateralDomainError):
            self.service.record_event(ExposureEventRecord("c1", "j1", "e1", "invalid_op", base_ts))

        self.service.record_batch(
            [
                ExposureEventRecord("c_sum", "j1", "e1", "impression", base_ts, slate_id="sl_1"),
                ExposureEventRecord("c_sum", "j2", "e2", "apply", base_ts + 10.0, slate_id="sl_1"),
            ]
        )
        summary = self.service.get_candidate_summary("c_sum", base_ts + 20.0)
        self.assertEqual(summary.total_events, 2)
        self.assertEqual(summary.total_impressions, 1)
        self.assertEqual(summary.total_clicks_or_applies, 1)
        self.assertEqual(self.service.count_slate_impressions("sl_1"), 1)


if __name__ == "__main__":
    unittest.main()
