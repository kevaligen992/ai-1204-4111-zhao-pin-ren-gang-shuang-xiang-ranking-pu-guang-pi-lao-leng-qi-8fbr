"""Public service facade for M3 hard salary, experience, and city/commute filtering."""

from __future__ import annotations

from typing import Any, Iterable

from job_bilateral_rerank.salary_city_guard.contracts import (
    CandidateEligibilityProfile,
    EligibilityDecision,
    EligibilityPolicy,
    JobEligibilityListing,
)
from job_bilateral_rerank.salary_city_guard.interval_eligibility_filter import (
    IntervalEligibilityFilter,
    classify_half_open_bucket,
)


class SalaryCityGuardService:
    """Evaluates hard eligibility constraints across candidate-job pools."""

    def __init__(self, policy: EligibilityPolicy) -> None:
        self.policy = policy
        self._filter = IntervalEligibilityFilter(policy)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SalaryCityGuardService":
        elig_cfg = config.get("eligibility", config)
        return cls(EligibilityPolicy.from_dict(elig_cfg))

    def check_one(
        self,
        candidate: CandidateEligibilityProfile,
        job: JobEligibilityListing,
    ) -> EligibilityDecision:
        """Return structured eligibility decision for one candidate-job pair."""
        return self._filter.evaluate(candidate, job)

    def filter_jobs(
        self,
        candidate: CandidateEligibilityProfile,
        jobs: Iterable[JobEligibilityListing],
    ) -> tuple[list[EligibilityDecision], list[EligibilityDecision]]:
        """Partition jobs into (eligible_decisions, rejected_decisions)."""
        eligible: list[EligibilityDecision] = []
        rejected: list[EligibilityDecision] = []
        for job in jobs:
            decision = self._filter.evaluate(candidate, job)
            if decision.eligible:
                eligible.append(decision)
            else:
                rejected.append(decision)
        return eligible, rejected

    def classify_candidate_brackets(self, candidate: CandidateEligibilityProfile) -> dict[str, str]:
        """Classify candidate into exact half-open salary and experience buckets."""
        return {
            "salary_bucket": classify_half_open_bucket(
                candidate.expected_salary_min_k, self.policy.salary_brackets
            ),
            "experience_bucket": classify_half_open_bucket(
                candidate.experience_years, self.policy.experience_brackets
            ),
        }

    def summarize_rejections(self, rejected: Iterable[EligibilityDecision]) -> dict[str, int]:
        """Aggregate rejection counts by primary reason prefix."""
        counts: dict[str, int] = {}
        for item in rejected:
            for reason in item.rejection_reasons:
                tag = reason.split(":", 1)[0]
                counts[tag] = counts.get(tag, 0) + 1
        return counts
