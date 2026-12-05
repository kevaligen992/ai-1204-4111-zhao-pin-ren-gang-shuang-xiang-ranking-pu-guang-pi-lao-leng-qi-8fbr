"""Unit tests for M2 mutual_interest_scorer covering TRAP-31 numerical stability and TRAP-44 OOD guard."""

from __future__ import annotations

import math
import unittest

from job_bilateral_rerank.core.bilateral_db import load_policy_config
from job_bilateral_rerank.mutual_interest_scorer.contracts import BilateralFeatureInput
from job_bilateral_rerank.mutual_interest_scorer.service import MutualInterestScorerService
from job_bilateral_rerank.skill_graph_aligner.contracts import SkillAlignmentScore


class TestMutualInterestScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.service = MutualInterestScorerService.from_config(load_policy_config())

    def test_bilateral_mutual_consent_penalizes_one_sided_interest(self) -> None:
        balanced = BilateralFeatureInput(
            candidate_id="c1",
            job_id="j_bal",
            industry="internet_rec",
            role_family="rec_algorithm",
            apply_logit=1.2,
            reply_logit=1.2,
            skill_alignment=0.8,
            career_fit=0.8,
            recruiter_responsiveness=0.8,
            salary_attractiveness=0.8,
        )
        one_sided = BilateralFeatureInput(
            candidate_id="c1",
            job_id="j_one",
            industry="internet_rec",
            role_family="rec_algorithm",
            apply_logit=3.0,
            reply_logit=-3.5,
            skill_alignment=0.8,
            career_fit=0.8,
            recruiter_responsiveness=0.3,
            salary_attractiveness=0.8,
        )
        r_bal = self.service.score_one(balanced)
        r_one = self.service.score_one(one_sided)
        self.assertGreater(r_bal.bilateral_prob, r_one.bilateral_prob)
        self.assertFalse(r_bal.is_ood)

    def test_trap31_extreme_logits_plus_minus_400_no_overflow_or_nan(self) -> None:
        """TRAP-31: Extreme raw logits (+/-400, +/-900) must not raise OverflowError or yield NaN."""
        extreme_pos = BilateralFeatureInput(
            candidate_id="c1",
            job_id="j_pos_400",
            industry="internet_rec",
            role_family="rec_algorithm",
            apply_logit=450.0,
            reply_logit=900.0,
            skill_alignment=0.7,
            career_fit=0.7,
            recruiter_responsiveness=0.7,
            salary_attractiveness=0.7,
        )
        extreme_neg = BilateralFeatureInput(
            candidate_id="c1",
            job_id="j_neg_400",
            industry="internet_rec",
            role_family="rec_algorithm",
            apply_logit=-450.0,
            reply_logit=-900.0,
            skill_alignment=0.5,
            career_fit=0.5,
            recruiter_responsiveness=0.5,
            salary_attractiveness=0.5,
        )
        res_pos = self.service.score_one(extreme_pos)
        res_neg = self.service.score_one(extreme_neg)

        for res in (res_pos, res_neg):
            self.assertTrue(res.logit_clamped_safe)
            self.assertTrue(math.isfinite(res.p_candidate_apply))
            self.assertTrue(math.isfinite(res.p_recruiter_reply))
            self.assertTrue(math.isfinite(res.bilateral_prob))
            self.assertGreaterEqual(res.bilateral_prob, 0.0)
            self.assertLessEqual(res.bilateral_prob, 1.0)

        self.assertGreater(res_pos.bilateral_prob, 0.99)
        self.assertLess(res_neg.bilateral_prob, 0.01)

        dist = self.service.compute_choice_distribution([res_pos, res_neg])
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=5)

    def test_trap44_ood_unknown_industry_and_role_rejected_with_fallback(self) -> None:
        """TRAP-44: Unknown industry/role must be flagged as OOD and capped at conservative fallback."""
        ood_item = BilateralFeatureInput(
            candidate_id="c1",
            job_id="j_ood_role",
            industry="deep_sea_fusion_mining",
            role_family="quantum_archaeologist",
            apply_logit=6.0,
            reply_logit=6.0,
            skill_alignment=0.95,
            career_fit=0.95,
            recruiter_responsiveness=0.95,
            salary_attractiveness=0.95,
        )
        res = self.service.score_one(ood_item)
        self.assertTrue(res.is_ood)
        self.assertTrue(any("unknown_industry" in r for r in res.ood_reasons))
        self.assertTrue(any("unknown_role_family" in r for r in res.ood_reasons))
        self.assertLessEqual(res.bilateral_prob, self.service.policy.ood_fallback_probability)

    def test_trap44_extreme_feature_vector_triggers_z_distance_ood(self) -> None:
        """TRAP-44: Out-of-range feature vector triggers Mahalanobis/z-distance OOD abstention."""
        drift_item = BilateralFeatureInput(
            candidate_id="c1",
            job_id="j_feat_drift",
            industry="internet_rec",
            role_family="rec_algorithm",
            apply_logit=4.0,
            reply_logit=4.0,
            skill_alignment=0.5,
            career_fit=9.5,
            recruiter_responsiveness=-4.0,
            salary_attractiveness=0.5,
        )
        res = self.service.score_one(drift_item)
        self.assertTrue(res.is_ood)
        self.assertGreater(res.ood_distance, self.service.policy.ood_distance_threshold)
        self.assertLessEqual(res.bilateral_prob, self.service.policy.ood_fallback_probability)

    def test_fusing_m1_skill_alignment_updates_score(self) -> None:
        base = BilateralFeatureInput(
            candidate_id="c1",
            job_id="j1",
            industry="ecommerce",
            role_family="search_ranking",
            apply_logit=0.5,
            reply_logit=0.5,
            skill_alignment=0.2,
        )
        high_skill = SkillAlignmentScore("c1", "j1", 0.95, 1.0, 0.9)
        low_skill = SkillAlignmentScore("c1", "j1", 0.10, 0.1, 0.1)
        r_hi = self.service.score_one(base, skill_score=high_skill)
        r_lo = self.service.score_one(base, skill_score=low_skill)
        self.assertGreater(r_hi.bilateral_prob, r_lo.bilateral_prob)

    def test_expected_calibration_error_computation(self) -> None:
        perfect_ece = self.service.evaluate_calibration_ece([0.0, 1.0, 0.0, 1.0], [0, 1, 0, 1], num_bins=5)
        poor_ece = self.service.evaluate_calibration_ece([0.95, 0.95, 0.05, 0.05], [0, 0, 1, 1], num_bins=5)
        self.assertAlmostEqual(perfect_ece, 0.0, places=6)
        self.assertGreater(poor_ece, 0.8)


if __name__ == "__main__":
    unittest.main()
