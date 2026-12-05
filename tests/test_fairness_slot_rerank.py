"""Unit tests for M6 fairness_slot_rerank covering TRAP-50 RRF scale invariance and TRAP-43 safe metrics."""

from __future__ import annotations

import math
import unittest

from job_bilateral_rerank.core.bilateral_db import load_policy_config
from job_bilateral_rerank.fairness_slot_rerank.contracts import ChannelCandidateItem
from job_bilateral_rerank.fairness_slot_rerank.service import FairnessSlotRerankService


class TestFairnessSlotRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FairnessSlotRerankService.from_config(load_policy_config())

    def test_trap50_multichannel_rrf_invariant_to_raw_quota_scale_inflation(self) -> None:
        """TRAP-50: Weighted RRF rank fusion prevents huge raw quota urgency scales from hijacking top-1."""
        base_items = [
            ChannelCandidateItem("job_top_rel", "emp_1", 0.92, 0.90, 1.0, False, False, 0.0, False, 2),
            ChannelCandidateItem("job_mid_cs", "emp_2", 0.55, 0.50, 1.0, False, True, 2.0, False, 1),
            ChannelCandidateItem("job_low_cs", "emp_3", 0.30, 0.35, 1.0, False, True, 1.0, False, 0),
        ]
        # Inflate raw quota_urgency by 10,000x while keeping relative ordering identical
        inflated_items = [
            ChannelCandidateItem("job_top_rel", "emp_1", 0.92, 0.90, 1.0, False, False, 0.0, False, 2),
            ChannelCandidateItem("job_mid_cs", "emp_2", 0.55, 0.50, 1.0, False, True, 20000.0, False, 1),
            ChannelCandidateItem("job_low_cs", "emp_3", 0.30, 0.35, 1.0, False, True, 10000.0, False, 0),
        ]

        slate_base = self.service.rerank_items("cand_rrf", base_items, top_k=3)
        slate_inflated = self.service.rerank_items("cand_rrf", inflated_items, top_k=3)

        self.assertEqual([s.job_id for s in slate_base.slots], [s.job_id for s in slate_inflated.slots])
        self.assertEqual(slate_inflated.slots[0].job_id, "job_top_rel")
        for s1, s2 in zip(slate_base.slots, slate_inflated.slots):
            self.assertAlmostEqual(s1.rrf_score, s2.rrf_score, places=8)

    def test_trap43_empty_eligible_pool_returns_safe_zero_metrics(self) -> None:
        """TRAP-43: Empty eligible set must return status=empty_slate and finite 0.0 metrics."""
        slate = self.service.rerank_items("cand_empty", [], top_k=5)
        self.assertEqual(slate.eligible_count, 0)
        self.assertEqual(slate.slots, ())
        self.assertEqual(slate.metrics.status, "empty_slate")
        self.assertEqual(slate.metrics.ndcg_at_k, 0.0)
        self.assertEqual(slate.metrics.mrr, 0.0)
        self.assertEqual(slate.metrics.recall_at_k, 0.0)
        self.assertTrue(math.isfinite(slate.metrics.ndcg_at_k))

    def test_trap43_zero_positive_ground_truth_returns_safe_metrics(self) -> None:
        """TRAP-43: Zero-positive relevance labels must not trigger ZeroDivisionError or NaN."""
        items = [
            ChannelCandidateItem("j1", "e1", 0.80, 0.75, 1.0, False, True, 1.2, False, 0),
            ChannelCandidateItem("j2", "e2", 0.65, 0.70, 1.0, False, False, 0.0, False, 0),
        ]
        slate = self.service.rerank_items("cand_zeropos", items, top_k=2)
        self.assertEqual(len(slate.slots), 2)
        self.assertEqual(slate.metrics.status, "zero_positive_ground_truth")
        self.assertEqual(slate.metrics.positive_label_count, 0)
        self.assertEqual(slate.metrics.ndcg_at_k, 0.0)
        self.assertEqual(slate.metrics.recall_at_k, 0.0)
        self.assertAlmostEqual(slate.metrics.cold_start_share, 0.5, places=6)

    def test_employer_diversity_cap_defers_excess_slots_from_same_employer(self) -> None:
        items = [
            ChannelCandidateItem("j1", "emp_same", 0.95, 0.95, 1.0, False, False, 0.0, False, 2),
            ChannelCandidateItem("j2", "emp_same", 0.90, 0.90, 1.0, False, False, 0.0, False, 2),
            ChannelCandidateItem("j3", "emp_same", 0.85, 0.85, 1.0, False, False, 0.0, False, 1),
            ChannelCandidateItem("j4", "emp_other", 0.60, 0.60, 1.0, False, False, 0.0, False, 1),
        ]
        slate = self.service.rerank_items("cand_div", items, top_k=3)
        self.assertEqual([s.job_id for s in slate.slots], ["j1", "j2", "j4"])
        self.assertEqual(slate.deferred_by_diversity, ("j3",))

    def test_cooldown_demotes_previously_top_job_below_fresh_competitor(self) -> None:
        fresh_items = [
            ChannelCandidateItem("j_hot", "e1", 0.88, 0.85, 1.0, False, False, 0.0, False, 2),
            ChannelCandidateItem("j_alt", "e2", 0.80, 0.80, 1.0, False, True, 1.5, False, 2),
        ]
        fatigued_items = [
            ChannelCandidateItem("j_hot", "e1", 0.88, 0.85, 0.12, True, False, 0.0, False, 2),
            ChannelCandidateItem("j_alt", "e2", 0.80, 0.80, 1.0, False, True, 1.5, False, 2),
        ]
        r_fresh = self.service.rerank_items("c1", fresh_items, top_k=2)
        r_fatigued = self.service.rerank_items("c1", fatigued_items, top_k=2)
        self.assertEqual(r_fresh.slots[0].job_id, "j_hot")
        self.assertEqual(r_fatigued.slots[0].job_id, "j_alt")

    def test_offline_metrics_ndcg_mrr_recall_when_positives_present(self) -> None:
        items = [
            ChannelCandidateItem("j_best", "e1", 0.92, 0.90, 1.0, False, False, 0.0, False, 2),
            ChannelCandidateItem("j_good", "e2", 0.78, 0.80, 1.0, False, True, 1.2, False, 1),
            ChannelCandidateItem("j_irrel", "e3", 0.40, 0.40, 1.0, False, False, 0.0, False, 0),
        ]
        slate = self.service.rerank_items("c_eval", items, top_k=2)
        self.assertEqual(slate.metrics.status, "ok")
        self.assertAlmostEqual(slate.metrics.ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(slate.metrics.mrr, 1.0, places=6)
        self.assertAlmostEqual(slate.metrics.recall_at_k, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
