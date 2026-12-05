"""Command-line interface for bilateral job reranking, fatigue tracking, and quota reconciliation."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from job_bilateral_rerank.core.bilateral_db import BilateralDatabase, load_policy_config
from job_bilateral_rerank.exposure_fatigue_decay.contracts import ExposureEventRecord
from job_bilateral_rerank.match_outcome_ledger.contracts import (
    CandidateRequestSpec,
    JobCandidateListing,
    RerankWorkflowRequest,
)
from job_bilateral_rerank.match_outcome_ledger.service import MatchOutcomeLedgerService
from job_bilateral_rerank.skill_graph_aligner.contracts import HistoricalApplicationRecord


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_db_path() -> str:
    return os.environ.get("BILATERAL_DB_PATH") or str(Path(tempfile.gettempdir()) / "job_bilateral_rerank.sqlite3")


def _load_json_file(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _parse_history(raw_items: list[dict[str, Any]]) -> list[HistoricalApplicationRecord]:
    return [
        HistoricalApplicationRecord(
            application_id=str(item["application_id"]),
            candidate_id=str(item["candidate_id"]),
            job_id=str(item["job_id"]),
            skills_observed=tuple(str(s) for s in (item.get("skills_observed") or ())),
            event_ts=float(item["event_ts"]),
            outcome_positive=bool(item.get("outcome_positive", False)),
        )
        for item in raw_items
    ]


def run_demo_scenario(db_path: str | None = None, policy_path: str | None = None) -> dict[str, Any]:
    """Execute multi-round normal reranking demonstrating fatigue decay, quota consumption, and reconciliation."""
    sample_path = _project_root() / "sample_data" / "candidates_jobs_normal.json"
    data = _load_json_file(sample_path)
    owns_temp = db_path is None
    if owns_temp:
        tmp = tempfile.NamedTemporaryFile(prefix="bilateral_demo_", suffix=".sqlite3", delete=False)
        tmp.close()
        resolved_db = tmp.name
    else:
        resolved_db = db_path

    try:
        service = MatchOutcomeLedgerService.from_paths(resolved_db, policy_path)
        ref_ts = float(data["reference_ts"])
        jobs = tuple(JobCandidateListing.from_dict(item) for item in data["jobs"])
        history = _parse_history(data.get("application_history") or [])
        job_employers = {j.job_id: j.employer_id for j in jobs}

        plan = service.quota_service.plan_conserved_budget(
            run_id="demo_budget_run_01",
            job_employers=job_employers,
            weights=data["cold_start_weights"],
            total_budget=int(data["cold_start_batch_budget"]),
            deadline_ts=float(data["quota_deadline_ts"]),
            now_ts=ref_ts,
        )

        cand = CandidateRequestSpec.from_dict(data["candidates"][0])
        round_one = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand,
                jobs=jobs,
                reference_ts=ref_ts,
                top_k=5,
                commit_state=True,
                slate_id="demo_slate_round_1",
            ),
            application_history=history,
        )

        # Simulate repeated unclicked exposures on top job so fatigue visibly shifts round 2
        if round_one.slate["slots"]:
            top_slot = round_one.slate["slots"][0]
            service.fatigue_service.record_batch(
                (
                    ExposureEventRecord(
                        candidate_id=cand.candidate_id,
                        job_id=top_slot["job_id"],
                        employer_id=top_slot["employer_id"],
                        event_type="skip",
                        event_ts=ref_ts + 300.0,
                    ),
                    ExposureEventRecord(
                        candidate_id=cand.candidate_id,
                        job_id=top_slot["job_id"],
                        employer_id=top_slot["employer_id"],
                        event_type="skip",
                        event_ts=ref_ts + 600.0,
                    ),
                )
            )

        round_two = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand,
                jobs=jobs,
                reference_ts=ref_ts + 900.0,
                top_k=5,
                commit_state=True,
                slate_id="demo_slate_round_2",
            ),
            application_history=history,
        )

        reconciliation = service.reconcile_ledger()
        quota_after = service.quota_service.get_ledger_status()
        return {
            "mode": "demo",
            "journal_mode": service.db.journal_mode(),
            "quota_plan": plan.to_dict(),
            "round_one": round_one.to_dict(),
            "round_two": round_two.to_dict(),
            "quota_status_after": quota_after.to_dict(),
            "reconciliation": reconciliation.to_dict(),
        }
    finally:
        if owns_temp:
            for suffix in ("", "-wal", "-shm"):
                candidate_file = Path(f"{resolved_db}{suffix}")
                if candidate_file.exists():
                    candidate_file.unlink()


def run_degraded_scenario(db_path: str | None = None, policy_path: str | None = None) -> dict[str, Any]:
    """Execute degraded edge cases covering extreme logits, OOD roles, half-open boundaries, and zero-eligible."""
    sample_path = _project_root() / "sample_data" / "degraded_edge_cases.json"
    data = _load_json_file(sample_path)
    owns_temp = db_path is None
    if owns_temp:
        tmp = tempfile.NamedTemporaryFile(prefix="bilateral_degraded_", suffix=".sqlite3", delete=False)
        tmp.close()
        resolved_db = tmp.name
    else:
        resolved_db = db_path

    try:
        service = MatchOutcomeLedgerService.from_paths(resolved_db, policy_path)
        ref_ts = float(data["reference_ts"])
        jobs = tuple(JobCandidateListing.from_dict(item) for item in data["jobs"])

        cand_edge = CandidateRequestSpec.from_dict(data["candidate_degraded"])
        edge_outcome = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand_edge,
                jobs=jobs,
                reference_ts=ref_ts,
                top_k=5,
                commit_state=True,
                slate_id="degraded_edge_slate",
            )
        )

        cand_empty = CandidateRequestSpec.from_dict(data["candidate_zero_eligible"])
        empty_outcome = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand_empty,
                jobs=jobs,
                reference_ts=ref_ts,
                top_k=5,
                commit_state=True,
                slate_id="degraded_empty_slate",
            )
        )

        reconciliation = service.reconcile_ledger()
        return {
            "mode": "degraded",
            "edge_outcome": edge_outcome.to_dict(),
            "empty_eligible_outcome": empty_outcome.to_dict(),
            "reconciliation": reconciliation.to_dict(),
        }
    finally:
        if owns_temp:
            for suffix in ("", "-wal", "-shm"):
                candidate_file = Path(f"{resolved_db}{suffix}")
                if candidate_file.exists():
                    candidate_file.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="job-bilateral-rerank",
        description="Bilateral candidate-job reranking, fatigue suppression, and quota ledger CLI.",
    )
    parser.add_argument("--db", default=None, help="Path to SQLite WAL database file.")
    parser.add_argument("--policy", default=None, help="Path to bilateral policy JSON config.")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run normal multi-round bilateral rerank and reconciliation demo.")
    sub.add_parser("degraded", help="Run degraded edge-case suite (extreme logits, OOD, boundary, empty).")

    p_rerank = sub.add_parser("rerank", help="Rerank candidate-job JSON payload file.")
    p_rerank.add_argument("--input", required=True, help="JSON file with candidate, jobs, and optional history.")
    p_rerank.add_argument("--top-k", type=int, default=5)
    p_rerank.add_argument("--no-commit", action="store_true")

    p_exp = sub.add_parser("record-exposure", help="Record an exposure or feedback event into M4.")
    p_exp.add_argument("--candidate-id", required=True)
    p_exp.add_argument("--job-id", required=True)
    p_exp.add_argument("--employer-id", required=True)
    p_exp.add_argument("--event-type", required=True, choices=("impression", "skip", "click", "apply"))
    p_exp.add_argument("--event-ts", type=float, default=None)

    p_quota = sub.add_parser("quota-plan", help="Rebatch cold-start budget into a bridged epoch and print receipt.")
    p_quota.add_argument("--input", required=True, help="JSON file with weights, job_employers, total_budget, run_id.")
    p_quota.add_argument("--deadline-ts", type=float, default=None)
    p_quota.add_argument("--now-ts", type=float, default=None)

    sub.add_parser("quota-status", help="Inspect current cold-start employer quota ledger.")
    sub.add_parser("quota-epochs", help="List the traceable cold-start batch epoch chain.")
    p_hist = sub.add_parser("quota-history", help="List recent rebatch receipts for audit re-query.")
    p_hist.add_argument("--limit", type=int, default=20)
    sub.add_parser("reconcile-epochs", help="Reconcile batch conservation and cross-epoch delivery continuity.")
    sub.add_parser("reconcile", help="Reconcile slate ledger, fatigue impressions, and quota balances.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo_scenario(db_path=args.db, policy_path=args.policy)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        payload = run_degraded_scenario(db_path=args.db, policy_path=args.policy)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    db_path = args.db or _default_db_path()
    service = MatchOutcomeLedgerService.from_paths(db_path, args.policy)

    if args.command == "rerank":
        raw = _load_json_file(args.input)
        cand_raw = raw.get("candidate") or (raw.get("candidates") or [{}])[0]
        cand = CandidateRequestSpec.from_dict(cand_raw)
        jobs = tuple(JobCandidateListing.from_dict(item) for item in (raw.get("jobs") or ()))
        history = _parse_history(raw.get("application_history") or [])
        ref_ts = float(raw.get("reference_ts", time.time()))
        outcome = service.recommend_and_commit(
            RerankWorkflowRequest(
                candidate=cand,
                jobs=jobs,
                reference_ts=ref_ts,
                top_k=args.top_k,
                commit_state=not args.no_commit,
            ),
            application_history=history,
        )
        print(json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "record-exposure":
        event = ExposureEventRecord(
            candidate_id=args.candidate_id,
            job_id=args.job_id,
            employer_id=args.employer_id,
            event_type=args.event_type,
            event_ts=float(args.event_ts if args.event_ts is not None else time.time()),
        )
        written = service.record_feedback_event(event)
        print(json.dumps({"written": written, "candidate_id": event.candidate_id, "job_id": event.job_id}))
        return 0

    if args.command == "quota-plan":
        raw = _load_json_file(args.input)
        weights = raw["weights"]
        job_employers = raw.get("job_employers") or {jid: f"emp_{jid}" for jid in weights}
        now_ts = float(args.now_ts if args.now_ts is not None else raw.get("now_ts", time.time()))
        deadline_ts = float(
            args.deadline_ts
            if args.deadline_ts is not None
            else raw.get("deadline_ts", now_ts + 48.0 * 3600.0)
        )
        run_id = str(raw.get("run_id") or f"run_{int(now_ts)}")
        plan = service.quota_service.plan_conserved_budget(
            run_id=run_id,
            job_employers=job_employers,
            weights=weights,
            total_budget=int(raw["total_budget"]),
            deadline_ts=deadline_ts,
            now_ts=now_ts,
        )
        print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "quota-status":
        status = service.quota_service.get_ledger_status()
        payload = status.to_dict()
        payload["linkage_decision"] = service.quota_service.resolve_linkage_decision().to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "quota-epochs":
        epochs = service.quota_service.fetch_epochs()
        print(json.dumps({"epochs": [epoch.to_dict() for epoch in epochs]}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "quota-history":
        receipts = service.quota_service.get_rebatch_history(limit=args.limit)
        print(json.dumps({"receipts": receipts}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "reconcile-epochs":
        report = service.quota_service.reconcile_epochs()
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "reconcile":
        report = service.reconcile_ledger()
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
