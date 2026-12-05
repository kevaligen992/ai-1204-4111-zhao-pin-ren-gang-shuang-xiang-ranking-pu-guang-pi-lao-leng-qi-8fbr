"""Public service facade for M2 calibrated bilateral interest scoring."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from job_bilateral_rerank.mutual_interest_scorer.calibrated_bilateral_model import (
    CalibratedBilateralModel,
    stable_softmax,
)
from job_bilateral_rerank.mutual_interest_scorer.contracts import (
    BilateralFeatureInput,
    BilateralScoreResult,
    CalibrationPolicy,
)
from job_bilateral_rerank.skill_graph_aligner.contracts import SkillAlignmentScore


class MutualInterestScorerService:
    """Scores candidate-job bilateral conversion probabilities with temperature calibration."""

    def __init__(self, policy: CalibrationPolicy) -> None:
        self.policy = policy
        self._model = CalibratedBilateralModel(policy)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MutualInterestScorerService":
        cal_cfg = config.get("calibration", config)
        return cls(CalibrationPolicy.from_dict(cal_cfg))

    def score_one(
        self,
        feature: BilateralFeatureInput,
        skill_score: SkillAlignmentScore | None = None,
    ) -> BilateralScoreResult:
        """Score a single candidate-job pair, optionally fusing M1 skill alignment."""
        effective = feature
        if skill_score is not None:
            effective = BilateralFeatureInput(
                candidate_id=feature.candidate_id,
                job_id=feature.job_id,
                industry=feature.industry,
                role_family=feature.role_family,
                apply_logit=feature.apply_logit,
                reply_logit=feature.reply_logit,
                skill_alignment=skill_score.alignment_score,
                career_fit=feature.career_fit,
                recruiter_responsiveness=feature.recruiter_responsiveness,
                salary_attractiveness=feature.salary_attractiveness,
            )
        return self._model.score_pair(effective)

    def score_batch(
        self,
        features: Iterable[BilateralFeatureInput],
        skill_scores: dict[str, SkillAlignmentScore] | None = None,
    ) -> dict[str, BilateralScoreResult]:
        """Score a batch of candidate-job features keyed by job_id."""
        results: dict[str, BilateralScoreResult] = {}
        lookup = skill_scores or {}
        for item in features:
            results[item.job_id] = self.score_one(item, skill_score=lookup.get(item.job_id))
        return results

    def compute_choice_distribution(self, results: Sequence[BilateralScoreResult]) -> dict[str, float]:
        """Compute stable softmax choice probabilities over scored jobs."""
        logits = [res.bilateral_log_odds for res in results]
        probs = stable_softmax(logits)
        return {res.job_id: round(prob, 6) for res, prob in zip(results, probs)}

    def evaluate_calibration_ece(
        self,
        predictions: Sequence[float],
        labels: Sequence[int],
        num_bins: int = 10,
    ) -> float:
        """Evaluate Expected Calibration Error on historical predicted probabilities."""
        return self._model.expected_calibration_error(predictions, labels, num_bins=num_bins)
