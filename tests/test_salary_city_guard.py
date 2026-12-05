"""Unit tests for M3 salary_city_guard covering TRAP-23 half-open [low, high) interval boundaries."""

from __future__ import annotations

import unittest

from job_bilateral_rerank.core.bilateral_db import load_policy_config
from job_bilateral_rerank.salary_city_guard.contracts import (
    CandidateEligibilityProfile,
    JobEligibilityListing,
)
from job_bilateral_rerank.salary_city_guard.service import SalaryCityGuardService


class TestSalaryCityGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SalaryCityGuardService.from_config(load_policy_config())

    def test_trap23_half_open_salary_and_experience_exact_boundary(self) -> None:
        """TRAP-23: Half-open [low, high) prevents double-bucket or boundary leakage at exact endpoints."""
        cand = CandidateEligibilityProfile(
            candidate_id="cand_bound",
            expected_salary_min_k=20.0,
            expected_salary_max_k=35.0,
            experience_years=3.0,
            city="beijing",
            lat=39.98,
            lon=116.31,
            max_commute_km=20.0,
        )
        # Disjoint at exact upper endpoint 20.0 and experience 3.0 under [low, high)
        job_lower_adj = JobEligibilityListing(
            job_id="job_10_20_exp_1_3",
            employer_id="emp_a",
            salary_min_k=10.0,
            salary_max_k=20.0,
            exp_min_years=1.0,
            exp_max_years=3.0,
            city="beijing",
            lat=39.98,
            lon=116.31,
        )
        # Included at exact lower endpoint 20.0 and experience 3.0 under [low, high)
        job_upper_adj = JobEligibilityListing(
            job_id="job_20_35_exp_3_5",
            employer_id="emp_b",
            salary_min_k=20.0,
            salary_max_k=35.0,
            exp_min_years=3.0,
            exp_max_years=5.0,
            city="beijing",
            lat=39.98,
            lon=116.31,
        )
        dec_lower = self.service.check_one(cand, job_lower_adj)
        dec_upper = self.service.check_one(cand, job_upper_adj)

        self.assertFalse(dec_lower.eligible)
        self.assertTrue(any("salary_disjoint" in r for r in dec_lower.rejection_reasons))
        self.assertTrue(any("experience_out_of_range" in r for r in dec_lower.rejection_reasons))
        self.assertEqual(dec_lower.salary_overlap_ratio, 0.0)

        self.assertTrue(dec_upper.eligible)
        self.assertEqual(dec_upper.salary_bucket, "[20,35)")
        self.assertEqual(dec_upper.experience_bucket, "[3,5)")
        self.assertAlmostEqual(dec_upper.salary_overlap_ratio, 1.0, places=4)

    def test_remote_job_bypasses_city_and_commute_distance(self) -> None:
        cand = CandidateEligibilityProfile(
            candidate_id="c_bj",
            expected_salary_min_k=35.0,
            expected_salary_max_k=50.0,
            experience_years=4.0,
            city="beijing",
            lat=39.98,
            lon=116.31,
            max_commute_km=15.0,
            accepts_relocation=False,
        )
        remote_sh = JobEligibilityListing(
            job_id="job_remote_sh",
            employer_id="emp_r",
            salary_min_k=40.0,
            salary_max_k=60.0,
            exp_min_years=3.0,
            exp_max_years=8.0,
            city="shanghai",
            lat=31.23,
            lon=121.47,
            work_mode="remote",
        )
        dec = self.service.check_one(cand, remote_sh)
        self.assertTrue(dec.eligible)
        self.assertEqual(dec.commute_km, 0.0)

    def test_hybrid_commute_multiplier_allows_wider_radius_than_onsite(self) -> None:
        cand = CandidateEligibilityProfile(
            candidate_id="c_commute",
            expected_salary_min_k=30.0,
            expected_salary_max_k=45.0,
            experience_years=4.0,
            city="beijing",
            lat=39.90,
            lon=116.30,
            max_commute_km=15.0,
        )
        # ~18km north of candidate: exceeds 15km onsite limit, within 15*1.35=20.25km hybrid limit
        onsite_far = JobEligibilityListing(
            job_id="job_onsite",
            employer_id="emp_o",
            salary_min_k=30.0,
            salary_max_k=45.0,
            exp_min_years=2.0,
            exp_max_years=6.0,
            city="beijing",
            lat=40.06,
            lon=116.30,
            work_mode="onsite",
        )
        hybrid_far = JobEligibilityListing(
            job_id="job_hybrid",
            employer_id="emp_h",
            salary_min_k=30.0,
            salary_max_k=45.0,
            exp_min_years=2.0,
            exp_max_years=6.0,
            city="beijing",
            lat=40.06,
            lon=116.30,
            work_mode="hybrid",
        )
        dec_onsite = self.service.check_one(cand, onsite_far)
        dec_hybrid = self.service.check_one(cand, hybrid_far)
        self.assertFalse(dec_onsite.eligible)
        self.assertTrue(any("commute_exceeded" in r for r in dec_onsite.rejection_reasons))
        self.assertTrue(dec_hybrid.eligible)

    def test_city_mismatch_rejected_unless_relocation_or_preferred(self) -> None:
        cand_stay = CandidateEligibilityProfile("c1", 30.0, 50.0, 4.0, "beijing", 39.98, 116.31, accepts_relocation=False)
        cand_move = CandidateEligibilityProfile("c2", 30.0, 50.0, 4.0, "beijing", 39.98, 116.31, accepts_relocation=True)
        sh_job = JobEligibilityListing("j_sh", "emp_sh", 35.0, 55.0, 3.0, 6.0, "shanghai", 31.23, 121.47, "onsite")

        self.assertFalse(self.service.check_one(cand_stay, sh_job).eligible)
        self.assertTrue(self.service.check_one(cand_move, sh_job).eligible)

    def test_filter_jobs_partitions_and_summarizes_rejections(self) -> None:
        cand = CandidateEligibilityProfile("c1", 35.0, 55.0, 4.0, "beijing", 39.98, 116.31, max_commute_km=20.0)
        jobs = [
            JobEligibilityListing("j_ok", "e1", 40.0, 60.0, 3.0, 6.0, "beijing", 39.99, 116.32, "onsite"),
            JobEligibilityListing("j_sal", "e2", 15.0, 25.0, 3.0, 6.0, "beijing", 39.99, 116.32, "onsite"),
            JobEligibilityListing("j_city", "e3", 40.0, 60.0, 3.0, 6.0, "shenzhen", 22.54, 114.05, "onsite"),
        ]
        eligible, rejected = self.service.filter_jobs(cand, jobs)
        self.assertEqual([d.job_id for d in eligible], ["j_ok"])
        self.assertEqual(len(rejected), 2)
        summary = self.service.summarize_rejections(rejected)
        self.assertEqual(summary["salary_disjoint"], 1)
        self.assertEqual(summary["city_mismatch"], 1)

    def test_candidate_bracket_classification_partition_uniqueness(self) -> None:
        cand = CandidateEligibilityProfile("c_cls", 35.0, 55.0, 5.0, "beijing", 39.98, 116.31)
        buckets = self.service.classify_candidate_brackets(cand)
        self.assertEqual(buckets["salary_bucket"], "[35,55)")
        self.assertEqual(buckets["experience_bucket"], "[5,8)")


if __name__ == "__main__":
    unittest.main()
