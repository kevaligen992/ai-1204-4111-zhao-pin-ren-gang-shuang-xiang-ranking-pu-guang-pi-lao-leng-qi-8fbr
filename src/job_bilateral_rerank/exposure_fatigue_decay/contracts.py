"""Public contracts for candidate impression fatigue decay and cooldown windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FatiguePolicy:
    """Decay rates, employer spillover weights, and unclicked cooldown rules."""

    decay_lambda_per_hour: float = 0.085
    per_impression_penalty: float = 0.22
    employer_spillover_penalty: float = 0.09
    max_unclicked_before_cooldown: int = 3
    cooldown_hours: float = 12.0
    min_multiplier: float = 0.12
    click_recovery_bonus: float = 0.25

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FatiguePolicy":
        return cls(
            decay_lambda_per_hour=max(0.001, float(raw.get("decay_lambda_per_hour", 0.085))),
            per_impression_penalty=max(0.01, float(raw.get("per_impression_penalty", 0.22))),
            employer_spillover_penalty=max(0.0, float(raw.get("employer_spillover_penalty", 0.09))),
            max_unclicked_before_cooldown=max(1, int(raw.get("max_unclicked_before_cooldown", 3))),
            cooldown_hours=max(0.5, float(raw.get("cooldown_hours", 12.0))),
            min_multiplier=max(0.01, min(1.0, float(raw.get("min_multiplier", 0.12)))),
            click_recovery_bonus=max(0.0, float(raw.get("click_recovery_bonus", 0.25))),
        )


@dataclass(frozen=True)
class ExposureEventRecord:
    """Single impression, skip, click, or apply interaction persisted in SQLite."""

    candidate_id: str
    job_id: str
    employer_id: str
    event_type: str  # impression | skip | click | apply
    event_ts: float
    slate_id: str = ""


@dataclass(frozen=True)
class JobFatigueAdjustment:
    """Computed fatigue suppression multiplier and cooldown status for one job."""

    candidate_id: str
    job_id: str
    employer_id: str
    fatigue_multiplier: float
    in_cooldown: bool
    cooldown_remaining_hours: float
    recent_job_impressions: int
    recent_employer_impressions: int
    effective_exposure_load: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "job_id": self.job_id,
            "employer_id": self.employer_id,
            "fatigue_multiplier": round(self.fatigue_multiplier, 6),
            "in_cooldown": self.in_cooldown,
            "cooldown_remaining_hours": round(self.cooldown_remaining_hours, 4),
            "recent_job_impressions": self.recent_job_impressions,
            "recent_employer_impressions": self.recent_employer_impressions,
            "effective_exposure_load": round(self.effective_exposure_load, 6),
        }


@dataclass(frozen=True)
class CandidateFatigueSummary:
    """Summary of impression exposure load and cooldown count for a candidate."""

    candidate_id: str
    total_events: int
    total_impressions: int
    total_clicks_or_applies: int
    distinct_jobs_seen: int
    jobs_in_cooldown: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "total_events": self.total_events,
            "total_impressions": self.total_impressions,
            "total_clicks_or_applies": self.total_clicks_or_applies,
            "distinct_jobs_seen": self.distinct_jobs_seen,
            "jobs_in_cooldown": self.jobs_in_cooldown,
        }
