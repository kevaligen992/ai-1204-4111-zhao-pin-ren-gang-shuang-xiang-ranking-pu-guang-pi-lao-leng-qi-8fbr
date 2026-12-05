"""Public contracts for half-open salary/experience intervals and commute eligibility."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class HalfOpenInterval:
    """Half-open numeric interval [low, high) enforcing exact boundary partitioning."""

    low: float
    high: float

    def contains(self, value: float) -> bool:
        return self.low <= value < self.high

    def overlaps(self, other: "HalfOpenInterval") -> bool:
        return self.low < other.high and other.low < self.high

    def label(self) -> str:
        return f"[{self.low:g},{self.high:g})"


@dataclass(frozen=True)
class EligibilityPolicy:
    """Policy brackets for salary, years of experience, and commute tolerance."""

    salary_brackets: tuple[HalfOpenInterval, ...]
    experience_brackets: tuple[HalfOpenInterval, ...]
    hybrid_commute_multiplier: float = 1.35
    max_default_commute_km: float = 28.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EligibilityPolicy":
        sal = tuple(
            HalfOpenInterval(float(pair[0]), float(pair[1]))
            for pair in (raw.get("salary_brackets_k") or ((10.0, 20.0), (20.0, 35.0), (35.0, 55.0), (55.0, 90.0)))
        )
        exp = tuple(
            HalfOpenInterval(float(pair[0]), float(pair[1]))
            for pair in (raw.get("experience_brackets_yr") or ((0.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 20.0)))
        )
        return cls(
            salary_brackets=sal,
            experience_brackets=exp,
            hybrid_commute_multiplier=float(raw.get("hybrid_commute_multiplier", 1.35)),
            max_default_commute_km=float(raw.get("max_default_commute_km", 28.0)),
        )


@dataclass(frozen=True)
class CandidateEligibilityProfile:
    """Candidate hard constraints for compensation, seniority, city, and commute."""

    candidate_id: str
    expected_salary_min_k: float
    expected_salary_max_k: float
    experience_years: float
    city: str
    lat: float
    lon: float
    max_commute_km: float = 25.0
    accepts_relocation: bool = False
    preferred_cities: tuple[str, ...] = ()


@dataclass(frozen=True)
class JobEligibilityListing:
    """Job posting hard eligibility constraints."""

    job_id: str
    employer_id: str
    salary_min_k: float
    salary_max_k: float
    exp_min_years: float
    exp_max_years: float
    city: str
    lat: float
    lon: float
    work_mode: str = "onsite"  # onsite | hybrid | remote


@dataclass(frozen=True)
class EligibilityDecision:
    """Structured eligibility verdict with half-open bracket tags and rejection codes."""

    candidate_id: str
    job_id: str
    eligible: bool
    salary_bucket: str
    experience_bucket: str
    commute_km: float
    salary_overlap_ratio: float
    rejection_reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "job_id": self.job_id,
            "eligible": self.eligible,
            "salary_bucket": self.salary_bucket,
            "experience_bucket": self.experience_bucket,
            "commute_km": round(self.commute_km, 3),
            "salary_overlap_ratio": round(self.salary_overlap_ratio, 4),
            "rejection_reasons": list(self.rejection_reasons),
        }
