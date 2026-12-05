"""End-to-end tests for CLI subcommands and ThreadingHTTPServer JSON API."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from job_bilateral_rerank.api import create_server, handle_request
from job_bilateral_rerank.cli import main as cli_main
from job_bilateral_rerank.match_outcome_ledger.service import MatchOutcomeLedgerService


def _load_sample(name: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    return json.loads((root / "sample_data" / name).read_text(encoding="utf-8"))


class TestEndToEndBilateral(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "e2e.sqlite3")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_cli_demo_exits_zero_and_reconciles_cleanly(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["journal_mode"], "wal")
        self.assertTrue(payload["reconciliation"]["consistent"])
        self.assertEqual(payload["quota_plan"]["allocated_sum"], 10)
        top_r1 = payload["round_one"]["slate"]["slots"][0]["job_id"]
        top_r2 = payload["round_two"]["slate"]["slots"][0]["job_id"]
        self.assertNotEqual(top_r1, top_r2)

    def test_cli_degraded_handles_extreme_logits_ood_and_empty_eligible(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["degraded"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "degraded")
        self.assertIn("job_ood_unknown_domain", payload["edge_outcome"]["ood_flagged_jobs"])
        self.assertEqual(
            payload["edge_outcome"]["slate"]["metrics"]["status"],
            "zero_positive_ground_truth",
        )
        self.assertEqual(
            payload["empty_eligible_outcome"]["slate"]["metrics"]["status"],
            "empty_slate",
        )
        self.assertTrue(payload["reconciliation"]["consistent"])

    def test_pure_handle_request_full_workflow(self) -> None:
        service = MatchOutcomeLedgerService.from_paths(self.db_path)
        sample = _load_sample("candidates_jobs_normal.json")

        st, health = handle_request(service, "GET", "/healthz")
        self.assertEqual(st, 200)
        self.assertEqual(health["status"], "ok")

        st, routes = handle_request(service, "GET", "/routes")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(len(routes["routes"]), 6)

        quota_body = json.dumps(
            {
                "run_id": "api_run_1",
                "total_budget": 10,
                "weights": sample["cold_start_weights"],
                "job_employers": {j["job_id"]: j["employer_id"] for j in sample["jobs"]},
                "now_ts": sample["reference_ts"],
                "deadline_ts": sample["quota_deadline_ts"],
            }
        ).encode("utf-8")
        st, plan = handle_request(service, "POST", "/api/quota", quota_body)
        self.assertEqual(st, 200)
        self.assertEqual(plan["allocated_sum"], 10)

        rerank_body = json.dumps(
            {
                "candidate": sample["candidates"][0],
                "jobs": sample["jobs"],
                "application_history": sample["application_history"],
                "reference_ts": sample["reference_ts"],
                "top_k": 5,
                "commit_state": True,
            }
        ).encode("utf-8")
        st, outcome = handle_request(service, "POST", "/api/rerank", rerank_body)
        self.assertEqual(st, 200)
        self.assertGreater(outcome["impressions_written"], 0)

        exp_body = json.dumps(
            {
                "candidate_id": sample["candidates"][0]["candidate_id"],
                "job_id": outcome["slate"]["slots"][0]["job_id"],
                "employer_id": outcome["slate"]["slots"][0]["employer_id"],
                "event_type": "click",
                "event_ts": sample["reference_ts"] + 60.0,
            }
        ).encode("utf-8")
        st, exp_res = handle_request(service, "POST", "/api/exposure/record", exp_body)
        self.assertEqual(st, 200)
        self.assertEqual(exp_res["written"], 1)

        st, rec = handle_request(service, "GET", "/api/reconcile")
        self.assertEqual(st, 200)
        self.assertTrue(rec["consistent"])

    def test_handle_request_rejects_malformed_json_and_unknown_routes(self) -> None:
        service = MatchOutcomeLedgerService.from_paths(self.db_path)
        st, err = handle_request(service, "POST", "/api/rerank", b"{bad json")
        self.assertEqual(st, 400)
        self.assertEqual(err["error"], "invalid_json")

        st, nf = handle_request(service, "GET", "/api/does-not-exist")
        self.assertEqual(st, 404)
        self.assertEqual(nf["error"], "not_found")

    def test_live_threading_http_server_healthz_and_quota_endpoints(self) -> None:
        service = MatchOutcomeLedgerService.from_paths(self.db_path)
        server = create_server("127.0.0.1", 0, service)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/reconcile", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                rec = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rec["consistent"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
