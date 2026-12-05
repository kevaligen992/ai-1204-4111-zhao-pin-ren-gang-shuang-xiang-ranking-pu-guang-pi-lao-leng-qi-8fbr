"""Public contracts for bilateral mutual-interest probability scoring and OOD checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CalibrationPolicy:
    """Parameters governing temperature scaling, bilateral fusion, and OOD thresholds."""

    apply_temperature: float = 1.25
    reply_temperature: float = 1.18
    apply_bias: float = -0.08
    reply_bias: float = -0.14
    bilateral_apply_weight: float = 0.48
    bilateral_reply_weight: float = 0.52
    ood_distance_threshold: float = 3.5
    ood_fallback_probability: float = 0.15
    known_industries: tuple[str, ...] = ()
    known_role_families: tuple[str, ...] = ()
    feature_means: tuple[float, ...] = (0.55, 0.50, 0.45, 0.40)
    feature_stds: tuple[float, ...] = (0.22, 0.25, 0.24, 0.25)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CalibrationPolicy":
        return cls(
            apply_temperature=max(0.05, float(raw.get("apply_temperature", 1.25))),
            reply_temperature=max(0.05, float(raw.get("reply_temperature", 1.18))),
            apply_bias=float(raw.get("apply_bias", -0.08)),
            reply_bias=float(raw.get("reply_bias", -0.14)),
            bilateral_apply_weight=float(raw.get("bilateral_apply_weight", 0.48)),
            bilateral_reply_weight=float(raw.get("bilateral_reply_weight", 0.52)),
            ood_distance_threshold=float(raw.get("ood_distance_threshold", 3.5)),
            ood_fallback_probability=float(raw.get("ood_fallback_probability", 0.15)),
            known_industries=tuple(str(x).strip().lower() for x in (raw.get("known_industries") or ())),
            known_role_families=tuple(
                str(x).strip().lower() for x in (raw.get("known_role_families") or ())
            ),
            feature_means=tuple(float(x) for x in (raw.get("feature_means") or (0.55, 0.50, 0.45, 0.40))),
            feature_stds=tuple(
                max(1e-4, float(x)) for x in (raw.get("feature_stds") or (0.22, 0.25, 0.24, 0.25))
            ),
        )


@dataclass(frozen=True)
class BilateralFeatureInput:
    """Two-tower raw logit and feature vector for one candidate-job pair."""

    candidate_id: str
    job_id: str
    industry: str
    role_family: str
    apply_logit: float
    reply_logit: float
    skill_alignment: float = 0.5
    career_fit: float = 0.5
    recruiter_responsiveness: float = 0.5
    salary_attractiveness: float = 0.5


@dataclass(frozen=True)
class OodInspectionVerdict:
    """Diagnostic result of out-of-distribution industry, role, and feature inspection."""

    is_ood: bool
    z_distance: float
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BilateralScoreResult:
    """Calibrated bilateral probability output and stability/OOD audit flags."""

    candidate_id: str
    job_id: str
    p_candidate_apply: float
    p_recruiter_reply: float
    bilateral_prob: float
    bilateral_log_odds: float
    is_ood: bool
    ood_reasons: tuple[str, ...] = field(default_factory=tuple)
    ood_distance: float = 0.0
    logit_clamped_safe: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "job_id": self.job_id,
            "p_candidate_apply": round(self.p_candidate_apply, 6),
            "p_recruiter_reply": round(self.p_recruiter_reply, 6),
            "bilateral_prob": round(self.bilateral_prob, 6),
            "bilateral_log_odds": round(self.bilateral_log_odds, 6),
            "is_ood": self.is_ood,
            "ood_reasons": list(self.ood_reasons),
            "ood_distance": round(self.ood_distance, 4),
            "logit_clamped_safe": self.logit_clamped_safe,
        }
