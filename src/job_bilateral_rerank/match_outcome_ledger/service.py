"""Public service facade for M7 slate issuance ledger and cross-module reconciliation."""

from __future__ import annotations

import json
from typing import Any, Iterable

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase, load_policy_config
from job_bilateral_rerank.employer_quota_booster.service import EmployerQuotaBoosterService
from job_bilateral_rerank.exposure_fatigue_decay.contracts import ExposureEventRecord
from job_bilateral_rerank.exposure_fatigue_decay.service import ExposureFatigueDecayService
from job_bilateral_rerank.fairness_slot_rerank.service import FairnessSlotRerankService
from job_bilateral_rerank.match_outcome_ledger.contracts import (
    ReconciliationAuditReport,
    RerankWorkflowRequest,
    SlateIssuanceOutcome,
)
from job_bilateral_rerank.match_outcome_ledger.reconciliation_orchestrator import (
    ReconciliationOrchestrator,
)
from job_bilateral_rerank.mutual_interest_scorer.service import MutualInterestScorerService
from job_bilateral_rerank.salary_city_guard.service import SalaryCityGuardService
from job_bilateral_rerank.skill_graph_aligner.contracts import HistoricalApplicationRecord
from job_bilateral_rerank.skill_graph_aligner.service import SkillGraphAlignerService


class MatchOutcomeLedgerService:
    """Coordinates end-to-end bilateral reranking, exposure state updates, and reconciliation."""

    def __init__(
        self,
        db: BilateralDatabase,
        policy_config: dict[str, Any],
    ) -> None:
        self.db = db
        self.policy_config = policy_config
        self.skill_service = SkillGraphAlignerService.from_config(policy_config)
        self.bilateral_service = MutualInterestScorerService.from_config(policy_config)
        self.guard_service = SalaryCityGuardService.from_config(policy_config)
        self.fatigue_service = ExposureFatigueDecayService.from_config(db, policy_config)
        self.quota_service = EmployerQuotaBoosterService.from_config(db, policy_config)
        self.rerank_service = FairnessSlotRerankService.from_config(policy_config)
        self._orchestrator = ReconciliationOrchestrator(
            db=db,
            skill_service=self.skill_service,
            bilateral_service=self.bilateral_service,
            guard_service=self.guard_service,
            fatigue_service=self.fatigue_service,
            quota_service=self.quota_service,
            rerank_service=self.rerank_service,
        )

    @classmethod
    def from_paths(
        cls,
        db_path: str,
        policy_path: str | None = None,
    ) -> "MatchOutcomeLedgerService":
        db = BilateralDatabase(db_path)
        config = load_policy_config(policy_path)
        return cls(db=db, policy_config=config)

    def recommend_and_commit(
        self,
        request: RerankWorkflowRequest,
        application_history: Iterable[HistoricalApplicationRecord] = (),
    ) -> SlateIssuanceOutcome:
        """Run full 6-module reranking pipeline and optionally persist WAL state transitions."""
        return self._orchestrator.execute_and_record(
            request=request,
            application_history=application_history,
        )

    def record_feedback_event(self, event: ExposureEventRecord) -> int:
        """Record candidate click, apply, or skip feedback into M4 fatigue tracker."""
        return self.fatigue_service.record_event(event)

    def reconcile_ledger(self) -> ReconciliationAuditReport:
        """Run conservation and integrity reconciliation across M4, M5, and M7."""
        return self._orchestrator.reconcile()

    def list_slate_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """Retrieve recent committed slate issuance records from SQLite WAL."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT slate_id, candidate_id, issued_ts, requested_k, returned_k,
                       eligible_count, coldstart_slots_used, ood_flagged_count, metrics_json
                FROM slate_issuances
                ORDER BY issued_ts DESC, slate_id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            result.append(
                {
                    "slate_id": str(row["slate_id"]),
                    "candidate_id": str(row["candidate_id"]),
                    "issued_ts": float(row["issued_ts"]),
                    "requested_k": int(row["requested_k"]),
                    "returned_k": int(row["returned_k"]),
                    "eligible_count": int(row["eligible_count"]),
                    "coldstart_slots_used": int(row["coldstart_slots_used"]),
                    "ood_flagged_count": int(row["ood_flagged_count"]),
                    "metrics": json.loads(str(row["metrics_json"])),
                }
            )
        return result
