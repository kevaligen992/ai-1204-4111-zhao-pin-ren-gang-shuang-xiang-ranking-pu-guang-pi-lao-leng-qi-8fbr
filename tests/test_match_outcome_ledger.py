"""Unit and integration tests for M7 match_outcome_ledger WAL propagation and reconciliation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from job_bilateral_rerank.exposure_fatigue_decay.contracts import ExposureEventRecord
from job_bilateral_rerank.match_outcome_ledger.contracts import (
    CandidateRequestSpec,
    JobCandidateListing,
    RerankWorkflowRequest,
)
from job_bilateral_rerank.match_outcome_ledger.service import MatchOutcomeLedgerService
from job_bilateral_rerank.skill_graph_aligner.contracts import HistoricalApplicationRecord


def _sample_normal_data() -> dict:
    root = Path(__file__).resolve().parents[1]
    return json.loads((root / "sample_data" / "candidates_jobs_normal.json").read_text(encoding="utf-8"))


class TestMatchOutcomeLedger(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "ledger.sqlite3")
        self.service = MatchOutcomeLedgerService.from_paths(self.db_path)
        self.data = _sample_normal_data()
        self.ref_ts = float(self.data["reference_ts"])
        self.jobs = tuple(JobCandidateListing.from_dict(item) for item in self.data["jobs"])
        self.history = [
            HistoricalApplicationRecord(
                application_id=h["application_id"],
                candidate_id=h["candidate_id"],
                job_id=h["job_id"],
                skills_observed=tuple(h["skills_observed"]),
                event_ts=float(h["event_ts"]),
                outcome_positive=bool(h["outcome_positive"]),
            )
            for h in self.data["application_history"]
        ]
        self.candidate = CandidateRequestSpec.from_dict(self.data["candidates"][0])
        self.service.quota_service.plan_conserved_budget(
            run_id="test_run_01",
            job_employers={j.job_id: j.employer_id for j in self.jobs},
            weights=self.data["cold_start_weights"],
            total_budget=int(self.data["cold_start_batch_budget"]),
            deadline_ts=float(self.data["quota_deadline_ts"]),
            now_ts=self.ref_ts,
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_issuing_slate_propagates_impressions_to_m4_and_decrements_m5_quota(self) -> None:
        quota_before = self.service.quota_service.get_ledger_status()
        self.assertEqual(quota_before.total_remaining_slots, 10)

        outcome = self.service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=self.candidate,
                jobs=self.jobs,
                reference_ts=self.ref_ts,
                top_k=5,
                commit_state=True,
                slate_id="sl_prop_1",
            ),
            application_history=self.history,
        )
        self.assertEqual(outcome.impressions_written, outcome.slate["returned_k"])
        self.assertGreater(sum(outcome.quota_slots_consumed.values()), 0)
        self.assertEqual(outcome.leaked_history_filtered, 2)

        quota_after = self.service.quota_service.get_ledger_status()
        self.assertEqual(
            quota_after.total_remaining_slots,
            quota_before.total_remaining_slots - sum(outcome.quota_slots_consumed.values()),
        )
        self.assertEqual(
            self.service.fatigue_service.count_slate_impressions("sl_prop_1"),
            outcome.slate["returned_k"],
        )

    def test_state_propagation_shifts_rank_across_consecutive_slates(self) -> None:
        r1 = self.service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=self.candidate,
                jobs=self.jobs,
                reference_ts=self.ref_ts,
                top_k=5,
                commit_state=True,
                slate_id="sl_shift_1",
            ),
            application_history=self.history,
        )
        first_top = r1.slate["slots"][0]
        # Two unclicked skips push first_top into cooldown window in M4
        self.service.fatigue_service.record_batch(
            [
                ExposureEventRecord(self.candidate.candidate_id, first_top["job_id"], first_top["employer_id"], "skip", self.ref_ts + 120.0),
                ExposureEventRecord(self.candidate.candidate_id, first_top["job_id"], first_top["employer_id"], "skip", self.ref_ts + 240.0),
            ]
        )

        r2 = self.service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=self.candidate,
                jobs=self.jobs,
                reference_ts=self.ref_ts + 360.0,
                top_k=5,
                commit_state=True,
                slate_id="sl_shift_2",
            ),
            application_history=self.history,
        )
        second_top = r2.slate["slots"][0]
        self.assertNotEqual(first_top["job_id"], second_top["job_id"])

    def test_reconcile_ledger_verifies_exact_cross_module_conservation(self) -> None:
        self.service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=self.candidate,
                jobs=self.jobs,
                reference_ts=self.ref_ts,
                top_k=4,
                commit_state=True,
                slate_id="sl_rec_1",
            ),
            application_history=self.history,
        )
        report = self.service.reconcile_ledger()
        self.assertTrue(report.consistent)
        self.assertEqual(report.discrepancies, ())
        self.assertEqual(report.total_slates, 1)
        self.assertEqual(report.total_slot_audits, report.slate_linked_impressions)
        self.assertEqual(
            report.quota_total_delivered + report.quota_total_remaining,
            report.quota_total_target,
        )

    def test_reconcile_survives_rebatch_over_delivery_without_inversion(self) -> None:
        """A rebatch that lowers a fully-delivered target keeps the slate reconcile green.

        The over-delivered excess must not inflate the target nor break the
        charged-delivery invariant used by cross-module reconciliation.
        """
        now_ts = self.ref_ts
        heat_job = self.jobs[1].job_id  # job_cs_feed_01
        # Deliver the heat job's full initial allocation through the ledger.
        initial = self.service.quota_service.preview_allocation(
            self.data["cold_start_weights"], int(self.data["cold_start_batch_budget"])
        )
        for _ in range(initial[heat_job]):
            self.service.quota_service.record_delivered_impressions([heat_job], now_ts=now_ts)

        rebatch = self.service.quota_service.plan_conserved_budget(
            run_id="ledger_rebatch_lowered",
            job_employers={j.job_id: j.employer_id for j in self.jobs[:3]},
            weights={job.job_id: "1" for job in self.jobs[:3]},
            total_budget=9,
            deadline_ts=now_ts + 48.0 * 3600.0,
            now_ts=now_ts + 100.0,
        )
        self.assertEqual(rebatch.allocations, {j.job_id: 3 for j in self.jobs[:3]})
        self.assertEqual(rebatch.over_delivered_total, initial[heat_job] - 3)
        self.assertTrue(rebatch.reconciliation.consistent)

        status = self.service.quota_service.get_ledger_status()
        self.assertEqual(
            status.total_charged_delivered_slots + status.total_remaining_slots,
            status.total_target_slots,
        )

        outcome = self.service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=self.candidate,
                jobs=self.jobs,
                reference_ts=now_ts + 200.0,
                top_k=4,
                commit_state=True,
                slate_id="sl_rebatch_reconcile",
            ),
            application_history=self.history,
        )
        self.assertTrue(outcome.committed)

        report = self.service.reconcile_ledger()
        self.assertTrue(report.consistent)
        self.assertEqual(report.discrepancies, ())
        self.assertEqual(
            self.service.quota_service.reconcile_epochs().over_delivered_total,
            rebatch.over_delivered_total,
        )
        before_counts = self.service.db.table_counts()
        outcome = self.service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=self.candidate,
                jobs=self.jobs,
                reference_ts=self.ref_ts,
                top_k=5,
                commit_state=False,
            ),
            application_history=self.history,
        )
        after_counts = self.service.db.table_counts()
        self.assertFalse(outcome.committed)
        self.assertEqual(outcome.impressions_written, 0)
        self.assertEqual(outcome.quota_slots_consumed, {})
        self.assertEqual(before_counts, after_counts)

    def test_list_slate_history_and_sqlite_wal_mode(self) -> None:
        self.assertEqual(self.service.db.journal_mode(), "wal")
        self.service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=self.candidate,
                jobs=self.jobs,
                reference_ts=self.ref_ts,
                top_k=3,
                commit_state=True,
                slate_id="sl_hist_1",
            ),
            application_history=self.history,
        )
        history = self.service.list_slate_history(limit=10)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["slate_id"], "sl_hist_1")
        self.assertEqual(history[0]["returned_k"], 3)


if __name__ == "__main__":
    unittest.main()
