"""Half-open interval salary/experience eligibility filter and Haversine commute guard."""

from __future__ import annotations

import math
from typing import Sequence

from job_bilateral_rerank.salary_city_guard.contracts import (
    CandidateEligibilityProfile,
    EligibilityDecision,
    EligibilityPolicy,
    HalfOpenInterval,
    JobEligibilityListing,
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS-84 points."""
    earth_radius_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return earth_radius_km * c


def classify_half_open_bucket(value: float, brackets: Sequence[HalfOpenInterval]) -> str:
    """Assign numeric value to at most one half-open interval [low, high) (TRAP-23)."""
    matches = [interval.label() for interval in brackets if interval.contains(value)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return matches[0]
    if brackets and value < brackets[0].low:
        return f"below:{brackets[0].low:g}"
    if brackets and value >= brackets[-1].high:
        return f"above:{brackets[-1].high:g}"
    return "unbucketed"


def half_open_overlap_ratio(first: HalfOpenInterval, second: HalfOpenInterval) -> float:
    """Compute overlap ratio relative to candidate interval width using [low, high) semantics (TRAP-23)."""
    if first.high <= first.low or second.high <= second.low:
        return 0.0
    if not first.overlaps(second):
        return 0.0
    inter_low = max(first.low, second.low)
    inter_high = min(first.high, second.high)
    inter_width = max(0.0, inter_high - inter_low)
    first_width = first.high - first.low
    return min(1.0, inter_width / first_width)


class IntervalEligibilityFilter:
    """Evaluates hard salary, experience, city, and commute constraints."""

    def __init__(self, policy: EligibilityPolicy) -> None:
        self.policy = policy

    def evaluate(
        self,
        candidate: CandidateEligibilityProfile,
        job: JobEligibilityListing,
    ) -> EligibilityDecision:
        """Apply half-open interval checks for salary & experience plus geo-commute check."""
        reasons: list[str] = []

        cand_salary = HalfOpenInterval(candidate.expected_salary_min_k, candidate.expected_salary_max_k)
        job_salary = HalfOpenInterval(job.salary_min_k, job.salary_max_k)
        job_exp = HalfOpenInterval(job.exp_min_years, job.exp_max_years)

        salary_bucket = classify_half_open_bucket(candidate.expected_salary_min_k, self.policy.salary_brackets)
        experience_bucket = classify_half_open_bucket(candidate.experience_years, self.policy.experience_brackets)

        # Half-open salary overlap check: [c_low, c_high) intersect [j_low, j_high) non-empty (TRAP-23)
        overlap_ratio = half_open_overlap_ratio(cand_salary, job_salary)
        if cand_salary.high <= cand_salary.low or job_salary.high <= job_salary.low:
            reasons.append("invalid_salary_interval")
        elif not cand_salary.overlaps(job_salary):
            reasons.append(f"salary_disjoint:{cand_salary.label()}vs{job_salary.label()}")

        # Half-open experience check: exp_min <= candidate_exp < exp_max (TRAP-23)
        if job_exp.high <= job_exp.low:
            reasons.append("invalid_experience_interval")
        elif not job_exp.contains(candidate.experience_years):
            reasons.append(f"experience_out_of_range:{candidate.experience_years:g}not_in{job_exp.label()}")

        work_mode = job.work_mode.strip().lower()
        cand_city = candidate.city.strip().lower()
        job_city = job.city.strip().lower()
        allowed_cities = {cand_city} | {c.strip().lower() for c in candidate.preferred_cities if c.strip()}

        commute_km = 0.0
        if work_mode == "remote":
            commute_km = 0.0
        else:
            same_city = job_city == cand_city
            if not same_city:
                if not candidate.accepts_relocation and job_city not in allowed_cities:
                    reasons.append(f"city_mismatch:{cand_city}!={job_city}")
                commute_km = haversine_km(candidate.lat, candidate.lon, job.lat, job.lon)
            else:
                commute_km = haversine_km(candidate.lat, candidate.lon, job.lat, job.lon)
                base_limit = (
                    candidate.max_commute_km
                    if candidate.max_commute_km > 0.0
                    else self.policy.max_default_commute_km
                )
                effective_limit = (
                    base_limit * self.policy.hybrid_commute_multiplier
                    if work_mode == "hybrid"
                    else base_limit
                )
                if commute_km > effective_limit:
                    reasons.append(f"commute_exceeded:{commute_km:.1f}km>{effective_limit:.1f}km")

        return EligibilityDecision(
            candidate_id=candidate.candidate_id,
            job_id=job.job_id,
            eligible=not reasons,
            salary_bucket=salary_bucket,
            experience_bucket=experience_bucket,
            commute_km=commute_km,
            salary_overlap_ratio=overlap_ratio,
            rejection_reasons=tuple(reasons),
        )
