"""Stdlib ThreadingHTTPServer REST API and pure handle_request router for bilateral reranking."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from job_bilateral_rerank import __version__
from job_bilateral_rerank.core.bilateral_db import BilateralDomainError
from job_bilateral_rerank.exposure_fatigue_decay.contracts import ExposureEventRecord
from job_bilateral_rerank.match_outcome_ledger.contracts import (
    CandidateRequestSpec,
    JobCandidateListing,
    RerankWorkflowRequest,
)
from job_bilateral_rerank.match_outcome_ledger.service import MatchOutcomeLedgerService
from job_bilateral_rerank.skill_graph_aligner.contracts import HistoricalApplicationRecord

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL status check"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API routes"},
    {"method": "POST", "path": "/api/rerank", "summary": "Run bilateral rerank, fatigue decay, and quota commit"},
    {"method": "POST", "path": "/api/exposure/record", "summary": "Record candidate impression/skip/click/apply event"},
    {"method": "GET", "path": "/api/quota", "summary": "Inspect cold-start guaranteed quota ledger status"},
    {"method": "POST", "path": "/api/quota", "summary": "Rebatch cold-start budget into a bridged epoch, return receipt"},
    {"method": "GET", "path": "/api/quota/epochs", "summary": "List the traceable cold-start batch epoch chain"},
    {"method": "GET", "path": "/api/quota/history", "summary": "List recent rebatch receipts for audit re-query"},
    {"method": "GET", "path": "/api/quota/reconcile-epochs", "summary": "Reconcile batch conservation and cross-epoch delivery continuity"},
    {"method": "GET", "path": "/api/reconcile", "summary": "Reconcile slate ledger, fatigue impressions, and quota balances"},
)


def handle_request(
    service: MatchOutcomeLedgerService,
    method: str,
    raw_path: str,
    body_bytes: bytes = b"",
) -> tuple[int, dict[str, Any]]:
    """Pure HTTP request dispatcher testable without opening sockets."""
    verb = method.upper()
    path = urlparse(raw_path).path.rstrip("/") or "/"

    if verb == "GET" and path == "/healthz":
        return (
            HTTPStatus.OK,
            {
                "status": "ok",
                "service": "job_bilateral_rerank",
                "version": __version__,
                "journal_mode": service.db.journal_mode(),
                "tables": service.db.table_counts(),
            },
        )

    if verb == "GET" and path == "/routes":
        return (HTTPStatus.OK, {"routes": list(API_ROUTES)})

    if verb == "GET" and path == "/api/quota":
        status = service.quota_service.get_ledger_status()
        payload = status.to_dict()
        payload["linkage_decision"] = service.quota_service.resolve_linkage_decision().to_dict()
        return (HTTPStatus.OK, payload)

    if verb == "GET" and path == "/api/quota/epochs":
        epochs = service.quota_service.fetch_epochs()
        return (HTTPStatus.OK, {"epochs": [epoch.to_dict() for epoch in epochs]})

    if verb == "GET" and path == "/api/quota/history":
        limit = 20
        query = urlparse(raw_path).query
        if query:
            parsed = parse_qs(query)
            if "limit" in parsed:
                try:
                    limit = max(1, int(parsed["limit"][0]))
                except (TypeError, ValueError):
                    limit = 20
        return (HTTPStatus.OK, {"receipts": service.quota_service.get_rebatch_history(limit=limit)})

    if verb == "GET" and path == "/api/quota/reconcile-epochs":
        report = service.quota_service.reconcile_epochs()
        return (HTTPStatus.OK, report.to_dict())

    if verb == "GET" and path == "/api/reconcile":
        report = service.reconcile_ledger()
        return (HTTPStatus.OK, report.to_dict())

    if verb == "POST" and path in {"/api/rerank", "/api/exposure/record", "/api/quota"}:
        try:
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return (HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
        if not isinstance(payload, dict):
            return (HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "detail": "JSON body must be an object"})

        try:
            if path == "/api/rerank":
                return _handle_rerank(service, payload)
            if path == "/api/exposure/record":
                return _handle_exposure_record(service, payload)
            if path == "/api/quota":
                return _handle_quota_plan(service, payload)
        except (KeyError, TypeError, ValueError, BilateralDomainError) as exc:
            return (HTTPStatus.BAD_REQUEST, {"error": "domain_validation_error", "detail": str(exc)})

    return (HTTPStatus.NOT_FOUND, {"error": "not_found", "method": verb, "path": path})


def _handle_rerank(service: MatchOutcomeLedgerService, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    if "candidate" not in payload or "jobs" not in payload:
        raise ValueError("Request body requires 'candidate' and 'jobs' fields")
    candidate = CandidateRequestSpec.from_dict(payload["candidate"])
    jobs = tuple(JobCandidateListing.from_dict(item) for item in payload["jobs"])
    ref_ts = float(payload.get("reference_ts", time.time()))
    top_k = int(payload.get("top_k", 5))
    commit_state = bool(payload.get("commit_state", True))
    slate_id = payload.get("slate_id")

    history = [
        HistoricalApplicationRecord(
            application_id=str(h["application_id"]),
            candidate_id=str(h["candidate_id"]),
            job_id=str(h["job_id"]),
            skills_observed=tuple(str(s) for s in (h.get("skills_observed") or ())),
            event_ts=float(h["event_ts"]),
            outcome_positive=bool(h.get("outcome_positive", False)),
        )
        for h in (payload.get("application_history") or ())
    ]

    outcome = service.recommend_and_commit(
        RerankWorkflowRequest(
            candidate=candidate,
            jobs=jobs,
            reference_ts=ref_ts,
            top_k=top_k,
            commit_state=commit_state,
            slate_id=str(slate_id) if slate_id else None,
        ),
        application_history=history,
    )
    return (HTTPStatus.OK, outcome.to_dict())


def _handle_exposure_record(
    service: MatchOutcomeLedgerService,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    events_raw = payload.get("events")
    if isinstance(events_raw, list):
        records = [
            ExposureEventRecord(
                candidate_id=str(ev["candidate_id"]),
                job_id=str(ev["job_id"]),
                employer_id=str(ev["employer_id"]),
                event_type=str(ev["event_type"]),
                event_ts=float(ev.get("event_ts", time.time())),
                slate_id=str(ev.get("slate_id", "")),
            )
            for ev in events_raw
        ]
        written = service.fatigue_service.record_batch(records)
        return (HTTPStatus.OK, {"written": written})

    event = ExposureEventRecord(
        candidate_id=str(payload["candidate_id"]),
        job_id=str(payload["job_id"]),
        employer_id=str(payload["employer_id"]),
        event_type=str(payload["event_type"]),
        event_ts=float(payload.get("event_ts", time.time())),
        slate_id=str(payload.get("slate_id", "")),
    )
    written = service.record_feedback_event(event)
    summary = service.fatigue_service.get_candidate_summary(event.candidate_id, event.event_ts)
    return (HTTPStatus.OK, {"written": written, "candidate_summary": summary.to_dict()})


def _handle_quota_plan(service: MatchOutcomeLedgerService, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    run_id = str(payload.get("run_id") or f"run_{int(time.time())}")
    weights = payload["weights"]
    job_employers = payload.get("job_employers") or {jid: f"emp_{jid}" for jid in weights}
    total_budget = int(payload["total_budget"])
    now_ts = float(payload.get("now_ts", time.time()))
    deadline_ts = float(payload.get("deadline_ts", now_ts + 48.0 * 3600.0))
    plan = service.quota_service.plan_conserved_budget(
        run_id=run_id,
        job_employers=job_employers,
        weights=weights,
        total_budget=total_budget,
        deadline_ts=deadline_ts,
        now_ts=now_ts,
    )
    return (HTTPStatus.OK, plan.to_dict())


def create_server(
    host: str,
    port: int,
    service: MatchOutcomeLedgerService,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer bound to the given MatchOutcomeLedgerService."""

    class BilateralApiHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, body = handle_request(service, "GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b""
            status, body = handle_request(service, "POST", self.path, raw_body)
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), BilateralApiHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start bilateral job reranking HTTP API server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--db",
        default=os.environ.get("BILATERAL_DB_PATH")
        or str(Path(tempfile.gettempdir()) / "job_bilateral_rerank.sqlite3"),
    )
    parser.add_argument("--policy", default=os.environ.get("BILATERAL_POLICY_PATH"))
    args = parser.parse_args()

    service = MatchOutcomeLedgerService.from_paths(args.db, args.policy)
    server = create_server(args.host, args.port, service)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
