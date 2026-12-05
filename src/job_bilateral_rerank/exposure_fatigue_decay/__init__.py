"""M4: SQLite WAL per-candidate repeated impression fatigue decay and cooldown tracker."""

from job_bilateral_rerank.exposure_fatigue_decay.contracts import (
    CandidateFatigueSummary,
    ExposureEventRecord,
    FatiguePolicy,
    JobFatigueAdjustment,
)
from job_bilateral_rerank.exposure_fatigue_decay.service import ExposureFatigueDecayService

__all__ = [
    "CandidateFatigueSummary",
    "ExposureEventRecord",
    "ExposureFatigueDecayService",
    "FatiguePolicy",
    "JobFatigueAdjustment",
]
