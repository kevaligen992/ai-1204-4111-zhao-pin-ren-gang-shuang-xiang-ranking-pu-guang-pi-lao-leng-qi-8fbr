"""Unit tests for M1 skill_graph_aligner including TRAP-42 leakage-free temporal IDF."""

from __future__ import annotations

import unittest

from job_bilateral_rerank.core.bilateral_db import load_policy_config
from job_bilateral_rerank.skill_graph_aligner.contracts import (
    HistoricalApplicationRecord,
    SkillAlignmentQuery,
)
from job_bilateral_rerank.skill_graph_aligner.service import SkillGraphAlignerService


class TestSkillGraphAligner(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SkillGraphAlignerService.from_config(load_policy_config())

    def test_exact_match_scores_higher_than_missing_core_skill(self) -> None:
        query_full = SkillAlignmentQuery(
            candidate_id="cand_1",
            job_id="job_full",
            candidate_skills={"python": 1.1, "recommendation": 1.1, "pytorch": 1.0},
            required_skills=("python", "recommendation", "pytorch"),
            preferred_skills=("ab_testing",),
            reference_ts=1_700_000_000.0,
        )
        query_partial = SkillAlignmentQuery(
            candidate_id="cand_1",
            job_id="job_partial",
            candidate_skills={"python": 1.0},
            required_skills=("python", "recommendation", "pytorch"),
            preferred_skills=("ab_testing",),
            reference_ts=1_700_000_000.0,
        )
        full_res = self.service.align_pair(query_full)
        partial_res = self.service.align_pair(query_partial)
        self.assertGreater(full_res.alignment_score, partial_res.alignment_score)
        self.assertEqual(full_res.missing_required, ())
        self.assertIn("recommendation", partial_res.missing_required)

    def test_taxonomy_parent_and_sibling_partial_credit(self) -> None:
        # pytorch and tensorflow share parent ml_framework; python is child of backend_lang
        sibling_rel = self.service.explain_skill_relation("pytorch", "tensorflow")
        self.assertEqual(sibling_rel["relation"], "sibling")
        self.assertAlmostEqual(sibling_rel["similarity"], 0.55, places=4)

        spec_rel = self.service.explain_skill_relation("python", "backend_lang")
        self.assertEqual(spec_rel["relation"], "specialization")
        self.assertAlmostEqual(spec_rel["similarity"], 0.72, places=4)

    def test_trap42_future_applications_excluded_from_idf(self) -> None:
        """TRAP-42: Historical IDF must strictly exclude records with event_ts >= reference_ts."""
        cutoff = 1_764_820_800.0
        past_history = [
            HistoricalApplicationRecord("a1", "c1", "j1", ("python", "recommendation"), cutoff - 7200.0, True),
            HistoricalApplicationRecord("a2", "c2", "j2", ("python", "sql"), cutoff - 3600.0, False),
        ]
        leaked_future = [
            HistoricalApplicationRecord("f1", "c3", "j3", ("causal_inference", "ltr"), cutoff, True),
            HistoricalApplicationRecord("f2", "c4", "j4", ("causal_inference", "ltr"), cutoff + 3600.0, True),
            HistoricalApplicationRecord("f3", "c5", "j5", ("causal_inference", "ltr"), cutoff + 7200.0, True),
        ]

        query = SkillAlignmentQuery(
            candidate_id="cand_eval",
            job_id="job_eval",
            candidate_skills={"python": 1.0, "causal_inference": 1.0},
            required_skills=("python", "causal_inference"),
            preferred_skills=("ltr",),
            reference_ts=cutoff,
        )
        res_clean = self.service.align_pair(query, history=past_history)
        res_with_future = self.service.align_pair(query, history=past_history + leaked_future)

        self.assertEqual(res_with_future.leaked_records_filtered, 3)
        self.assertEqual(res_clean.idf_corpus_size, 2)
        self.assertEqual(res_with_future.idf_corpus_size, 2)
        self.assertAlmostEqual(res_clean.alignment_score, res_with_future.alignment_score, places=8)

        snap_clean = self.service.build_idf_snapshot(past_history, cutoff)
        snap_mixed = self.service.build_idf_snapshot(past_history + leaked_future, cutoff)
        self.assertEqual(snap_clean["idf_table"], snap_mixed["idf_table"])
        self.assertNotIn("causal_inference", snap_mixed["idf_table"])

    def test_batch_alignment_caches_per_reference_timestamp(self) -> None:
        t1 = 1_764_800_000.0
        t2 = 1_764_900_000.0
        history = [
            HistoricalApplicationRecord("h1", "c1", "j1", ("python",), t1 - 100.0),
            HistoricalApplicationRecord("h2", "c2", "j2", ("ranking",), t1 + 500.0),
        ]
        queries = [
            SkillAlignmentQuery("cand", "job_early", {"python": 1.0}, ("python", "ranking"), (), t1),
            SkillAlignmentQuery("cand", "job_late", {"python": 1.0}, ("python", "ranking"), (), t2),
        ]
        results = self.service.align_batch(queries, history=history)
        self.assertEqual(results["job_early"].idf_corpus_size, 1)
        self.assertEqual(results["job_early"].leaked_records_filtered, 1)
        self.assertEqual(results["job_late"].idf_corpus_size, 2)
        self.assertEqual(results["job_late"].leaked_records_filtered, 0)

    def test_empty_required_skills_gracefully_defaults_to_full_coverage(self) -> None:
        query = SkillAlignmentQuery(
            candidate_id="cand_empty",
            job_id="job_open",
            candidate_skills={"python": 1.0},
            required_skills=(),
            preferred_skills=("python",),
            reference_ts=1_700_000_000.0,
        )
        score = self.service.align_pair(query)
        self.assertEqual(score.required_coverage, 1.0)
        self.assertGreater(score.alignment_score, 0.9)

    def test_normalization_handles_hyphens_spaces_and_case(self) -> None:
        query = SkillAlignmentQuery(
            candidate_id="cand_norm",
            job_id="job_norm",
            candidate_skills={"Feature-Engineering": 1.1, " AB Testing ": 1.0},
            required_skills=("feature_engineering", "ab_testing"),
            reference_ts=1_700_000_000.0,
        )
        res = self.service.align_pair(query)
        self.assertEqual(set(res.matched_exact), {"feature_engineering", "ab_testing"})
        self.assertEqual(res.missing_required, ())


if __name__ == "__main__":
    unittest.main()
