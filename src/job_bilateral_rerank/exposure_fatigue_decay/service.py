"""Public service facade for M4 exposure fatigue decay and cooldown windows."""

from __future__ import annotations

from typing import Any, Iterable

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase
from job_bilateral_rerank.exposure_fatigue_decay.contracts import (
    CandidateFatigueSummary,
    ExposureEventRecord,
    FatiguePolicy,
    JobFatigueAdjustment,
)
from job_bilateral_rerank.exposure_fatigue_decay.cooldown_decay_tracker import CooldownDecayTracker


class ExposureFatigueDecayService:
    """Records exposure events into SQLite WAL and returns per-job fatigue multipliers."""

    def __init__(self, db: BilateralDatabase, policy: FatiguePolicy) -> None:
        self.db = db
        self.policy = policy
        self._tracker = CooldownDecayTracker(db, policy)

    @classmethod
    def from_config(cls, db: BilateralDatabase, config: dict[str, Any]) -> "ExposureFatigueDecayService":
        fatigue_cfg = config.get("fatigue", config)
        return cls(db=db, policy=FatiguePolicy.from_dict(fatigue_cfg))

    def record_event(self, event: ExposureEventRecord) -> int:
        """Persist a single exposure interaction."""
        return self._tracker.record_events((event,))

    def record_batch(self, events: Iterable[ExposureEventRecord]) -> int:
        """Persist a batch of exposure interactions atomically."""
        return self._tracker.record_events(events)

    def evaluate_candidates_jobs(
        self,
        candidate_id: str,
        job_employers: Iterable[tuple[str, str]],
        now_ts: float,
    ) -> dict[str, JobFatigueAdjustment]:
        """Compute fatigue adjustments for a list of (job_id, employer_id) pairs."""
        history = self._tracker.fetch_candidate_events(candidate_id, now_ts)
        results: dict[str, JobFatigueAdjustment] = {}
        for job_id, employer_id in job_employers:
            results[job_id] = self._tracker.evaluate_job_fatigue(
                candidate_id=candidate_id,
                job_id=job_id,
                employer_id=employer_id,
                now_ts=now_ts,
                candidate_events=history,
            )
        return results

    def get_candidate_summary(self, candidate_id: str, now_ts: float) -> CandidateFatigueSummary:
        """Return aggregate impression and cooldown counts for one candidate."""
        return self._tracker.summarize_candidate(candidate_id, now_ts)

    def count_slate_impressions(self, slate_id: str) -> int:
        """Count recorded impression events tied to a specific issued slate."""
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM exposure_impressions
                WHERE slate_id = ? AND event_type = 'impression'
                """,
                (slate_id,),
            ).fetchone()
            return int(row["cnt"]) if row else 0
