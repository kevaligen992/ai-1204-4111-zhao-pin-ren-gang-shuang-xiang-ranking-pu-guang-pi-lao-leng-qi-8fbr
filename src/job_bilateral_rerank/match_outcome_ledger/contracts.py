"""Public contracts for end-to-end bilateral reranking and ledger reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CandidateRequestSpec:
    """Normalized candidate profile submitted to the bilateral reranking pipeline."""

    candidate_id: str
    skills: dict[str, float]
    expected_salary_min_k: float
    expected_salary_max_k: float
    experience_years: float
    city: str
    lat: float
    lon: float
    max_commute_km: float = 25.0
    accepts_relocation: bool = False
    preferred_cities: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CandidateRequestSpec":
        skills_raw = raw.get("skills") or {}
        return cls(
            candidate_id=str(raw["candidate_id"]),
            skills={str(k): float(v) for k, v in skills_raw.items()},
            expected_salary_min_k=float(raw["expected_salary_min_k"]),
            expected_salary_max_k=float(raw["expected_salary_max_k"]),
            experience_years=float(raw["experience_years"]),
            city=str(raw["city"]),
            lat=float(raw.get("lat", 0.0)),
            lon=float(raw.get("lon", 0.0)),
            max_commute_km=float(raw.get("max_commute_km", 25.0)),
            accepts_relocation=bool(raw.get("accepts_relocation", False)),
            preferred_cities=tuple(str(c) for c in (raw.get("preferred_cities") or ())),
        )


@dataclass(frozen=True)
class JobCandidateListing:
    """Candidate job posting combining skill, bilateral logit, and eligibility attributes."""

    job_id: str
    employer_id: str
    industry: str
    role_family: str
    required_skills: tuple[str, ...]
    preferred_skills: tuple[str, ...]
    salary_min_k: float
    salary_max_k: float
    exp_min_years: float
    exp_max_years: float
    city: str
    lat: float
    lon: float
    work_mode: str = "onsite"
    apply_logit: float = 0.0
    reply_logit: float = 0.0
    career_fit: float = 0.5
    recruiter_responsiveness: float = 0.5
    salary_attractiveness: float = 0.5
    relevance_label: int = 0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "JobCandidateListing":
        return cls(
            job_id=str(raw["job_id"]),
            employer_id=str(raw["employer_id"]),
            industry=str(raw.get("industry", "internet_rec")),
            role_family=str(raw.get("role_family", "rec_algorithm")),
            required_skills=tuple(str(s) for s in (raw.get("required_skills") or ())),
            preferred_skills=tuple(str(s) for s in (raw.get("preferred_skills") or ())),
            salary_min_k=float(raw["salary_min_k"]),
            salary_max_k=float(raw["salary_max_k"]),
            exp_min_years=float(raw.get("exp_min_years", 0.0)),
            exp_max_years=float(raw.get("exp_max_years", 20.0)),
            city=str(raw["city"]),
            lat=float(raw.get("lat", 0.0)),
            lon=float(raw.get("lon", 0.0)),
            work_mode=str(raw.get("work_mode", "onsite")),
            apply_logit=float(raw.get("apply_logit", 0.0)),
            reply_logit=float(raw.get("reply_logit", 0.0)),
            career_fit=float(raw.get("career_fit", 0.5)),
            recruiter_responsiveness=float(raw.get("recruiter_responsiveness", 0.5)),
            salary_attractiveness=float(raw.get("salary_attractiveness", 0.5)),
            relevance_label=int(raw.get("relevance_label", 0)),
        )


@dataclass(frozen=True)
class RerankWorkflowRequest:
    """Full end-to-end request payload for ranking and optional WAL state commit."""

    candidate: CandidateRequestSpec
    jobs: tuple[JobCandidateListing, ...]
    reference_ts: float
    top_k: int = 5
    commit_state: bool = True
    slate_id: str | None = None


@dataclass(frozen=True)
class SlateIssuanceOutcome:
    """Structured pipeline response including slate, rejections, and mutated state deltas."""

    slate_id: str
    candidate_id: str
    issued_ts: float
    slate: dict[str, Any]
    rejected_jobs: tuple[dict[str, Any], ...]
    ood_flagged_jobs: tuple[str, ...]
    leaked_history_filtered: int
    impressions_written: int
    quota_slots_consumed: dict[str, int]
    committed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_id": self.slate_id,
            "candidate_id": self.candidate_id,
            "issued_ts": self.issued_ts,
            "slate": self.slate,
            "rejected_jobs": list(self.rejected_jobs),
            "ood_flagged_jobs": list(self.ood_flagged_jobs),
            "leaked_history_filtered": self.leaked_history_filtered,
            "impressions_written": self.impressions_written,
            "quota_slots_consumed": dict(self.quota_slots_consumed),
            "committed": self.committed,
        }


@dataclass(frozen=True)
class ReconciliationAuditReport:
    """Cross-module audit verifying slate ledger, fatigue impressions, and quota balances."""

    consistent: bool
    total_slates: int
    total_slot_audits: int
    slate_linked_impressions: int
    coldstart_slots_audited: int
    quota_total_target: int
    quota_total_delivered: int
    quota_total_remaining: int
    discrepancies: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "consistent": self.consistent,
            "total_slates": self.total_slates,
            "total_slot_audits": self.total_slot_audits,
            "slate_linked_impressions": self.slate_linked_impressions,
            "coldstart_slots_audited": self.coldstart_slots_audited,
            "quota_total_target": self.quota_total_target,
            "quota_total_delivered": self.quota_total_delivered,
            "quota_total_remaining": self.quota_total_remaining,
            "discrepancies": list(self.discrepancies),
        }
