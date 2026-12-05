"""SQLite WAL exposure fatigue decay engine with recency weights and cooldown windows."""

from __future__ import annotations

import math
from typing import Iterable

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase, BilateralDomainError
from job_bilateral_rerank.exposure_fatigue_decay.contracts import (
    CandidateFatigueSummary,
    ExposureEventRecord,
    FatiguePolicy,
    JobFatigueAdjustment,
)

VALID_EVENT_TYPES = frozenset({"impression", "skip", "click", "apply"})


class CooldownDecayTracker:
    """Persists candidate exposure events and evaluates exponential fatigue suppression."""

    def __init__(self, db: BilateralDatabase, policy: FatiguePolicy) -> None:
        self.db = db
        self.policy = policy

    def record_events(self, events: Iterable[ExposureEventRecord]) -> int:
        """Insert one or more validated exposure events atomically into SQLite WAL."""
        rows: list[tuple[str, str, str, str, float, str]] = []
        for event in events:
            ev_type = event.event_type.strip().lower()
            if ev_type not in VALID_EVENT_TYPES:
                raise BilateralDomainError(f"Unsupported exposure event_type: {event.event_type}")
            rows.append(
                (
                    event.candidate_id,
                    event.job_id,
                    event.employer_id,
                    ev_type,
                    float(event.event_ts),
                    event.slate_id,
                )
            )
        if not rows:
            return 0
        with self.db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO exposure_impressions
                    (candidate_id, job_id, employer_id, event_type, event_ts, slate_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def fetch_candidate_events(self, candidate_id: str, up_to_ts: float) -> list[ExposureEventRecord]:
        """Load historical exposure events for candidate strictly at or before up_to_ts."""
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                SELECT candidate_id, job_id, employer_id, event_type, event_ts, slate_id
                FROM exposure_impressions
                WHERE candidate_id = ? AND event_ts <= ?
                ORDER BY event_ts ASC, event_id ASC
                """,
                (candidate_id, float(up_to_ts)),
            )
            return [
                ExposureEventRecord(
                    candidate_id=str(row["candidate_id"]),
                    job_id=str(row["job_id"]),
                    employer_id=str(row["employer_id"]),
                    event_type=str(row["event_type"]),
                    event_ts=float(row["event_ts"]),
                    slate_id=str(row["slate_id"]),
                )
                for row in cursor.fetchall()
            ]

    def evaluate_job_fatigue(
        self,
        candidate_id: str,
        job_id: str,
        employer_id: str,
        now_ts: float,
        candidate_events: list[ExposureEventRecord],
    ) -> JobFatigueAdjustment:
        """Compute recency-decayed exposure load, employer spillover, and cooldown lock."""
        job_events = [ev for ev in candidate_events if ev.job_id == job_id]
        emp_other_events = [
            ev
            for ev in candidate_events
            if ev.employer_id == employer_id and ev.job_id != job_id and ev.event_type in {"impression", "skip"}
        ]

        last_positive_ts = max(
            (ev.event_ts for ev in job_events if ev.event_type in {"click", "apply"}),
            default=-1.0,
        )

        unclicked_events = [
            ev
            for ev in job_events
            if ev.event_type in {"impression", "skip"} and ev.event_ts > last_positive_ts
        ]

        job_load = 0.0
        for ev in unclicked_events:
            age_hours = max(0.0, (now_ts - ev.event_ts) / 3600.0)
            weight = 1.35 if ev.event_type == "skip" else 1.0
            job_load += weight * math.exp(-self.policy.decay_lambda_per_hour * age_hours)

        employer_load = 0.0
        for ev in emp_other_events:
            age_hours = max(0.0, (now_ts - ev.event_ts) / 3600.0)
            employer_load += math.exp(-self.policy.decay_lambda_per_hour * age_hours)

        in_cooldown = False
        cooldown_remaining = 0.0
        if len(unclicked_events) >= self.policy.max_unclicked_before_cooldown:
            latest_unclicked_ts = max(ev.event_ts for ev in unclicked_events)
            elapsed_hours = max(0.0, (now_ts - latest_unclicked_ts) / 3600.0)
            if elapsed_hours < self.policy.cooldown_hours:
                in_cooldown = True
                cooldown_remaining = self.policy.cooldown_hours - elapsed_hours

        combined_penalty = (
            self.policy.per_impression_penalty * job_load
            + self.policy.employer_spillover_penalty * employer_load
        )

        recovery_credit = 0.0
        if last_positive_ts >= 0.0:
            pos_age_hours = max(0.0, (now_ts - last_positive_ts) / 3600.0)
            recovery_credit = self.policy.click_recovery_bonus * math.exp(
                -self.policy.decay_lambda_per_hour * 0.5 * pos_age_hours
            )

        raw_multiplier = math.exp(-max(0.0, combined_penalty - recovery_credit))
        if in_cooldown:
            multiplier = self.policy.min_multiplier
        else:
            multiplier = max(self.policy.min_multiplier, min(1.0, raw_multiplier))

        return JobFatigueAdjustment(
            candidate_id=candidate_id,
            job_id=job_id,
            employer_id=employer_id,
            fatigue_multiplier=multiplier,
            in_cooldown=in_cooldown,
            cooldown_remaining_hours=cooldown_remaining,
            recent_job_impressions=len(unclicked_events),
            recent_employer_impressions=len(emp_other_events),
            effective_exposure_load=job_load + 0.5 * employer_load,
        )

    def summarize_candidate(self, candidate_id: str, now_ts: float) -> CandidateFatigueSummary:
        """Compute aggregate fatigue statistics for a candidate across all seen jobs."""
        events = self.fetch_candidate_events(candidate_id, now_ts)
        seen_jobs: dict[str, str] = {}
        impressions = 0
        positives = 0
        for ev in events:
            seen_jobs[ev.job_id] = ev.employer_id
            if ev.event_type in {"impression", "skip"}:
                impressions += 1
            elif ev.event_type in {"click", "apply"}:
                positives += 1

        cooldown_count = 0
        for job_id, emp_id in seen_jobs.items():
            adj = self.evaluate_job_fatigue(candidate_id, job_id, emp_id, now_ts, events)
            if adj.in_cooldown:
                cooldown_count += 1

        return CandidateFatigueSummary(
            candidate_id=candidate_id,
            total_events=len(events),
            total_impressions=impressions,
            total_clicks_or_applies=positives,
            distinct_jobs_seen=len(seen_jobs),
            jobs_in_cooldown=cooldown_count,
        )
