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

    def test_quota_rebatch_via_handle_request_returns_bridged_epoch_and_receipt(self) -> None:
        service = MatchOutcomeLedgerService.from_paths(self.db_path)
        sample = _load_sample("cold_start_rebatch.json")
        initial = sample["initial_batch"]
        ref_ts = float(sample["reference_ts"])

        st, plan0 = handle_request(
            service,
            "POST",
            "/api/quota",
            json.dumps(
                {
                    "run_id": initial["run_id"],
                    "total_budget": initial["total_budget"],
                    "weights": initial["weights"],
                    "job_employers": initial["job_employers"],
                    "now_ts": ref_ts,
                    "deadline_ts": initial["deadline_ts"],
                }
            ).encode("utf-8"),
        )
        self.assertEqual(st, 200)
        self.assertEqual(plan0["allocated_sum"], 10)
        self.assertEqual(plan0["linkage_mode"], "epoch_bridge")
        self.assertFalse(plan0["idempotent_replay"])
        self.assertIsNone(plan0["parent_epoch_id"])

        # Simulate the heat job already delivering its full quota.
        for step in range(initial["deliver_count"]["job_cs_feed_01"]):
            service.quota_service.record_delivered_impressions(
                ["job_cs_feed_01"], now_ts=ref_ts + 10.0 + step
            )

        rebatch = sample["rebatch_request"]
        st, plan1 = handle_request(
            service,
            "POST",
            "/api/quota",
            json.dumps(
                {
                    "run_id": rebatch["run_id"],
                    "total_budget": rebatch["total_budget"],
                    "weights": rebatch["weights"],
                    "job_employers": rebatch["job_employers"],
                    "now_ts": ref_ts + 200.0,
                    "deadline_ts": rebatch["deadline_ts"],
                }
            ).encode("utf-8"),
        )
        self.assertEqual(st, 200)
        self.assertEqual(plan1["allocations"], {"job_cs_feed_01": 3, "job_cs_ltr_02": 3, "job_new_search_05": 3})
        self.assertEqual(plan1["over_delivered_total"], 2)
        self.assertEqual(plan1["parent_epoch_id"], plan0["epoch_id"])
        self.assertEqual(plan1["receipt"]["epoch_id"], plan1["epoch_id"])
        self.assertEqual(plan1["receipt"]["linkage_decision"]["mode"], "epoch_bridge")
        self.assertTrue(plan1["reconciliation"]["consistent"])

        st, epochs = handle_request(service, "GET", "/api/quota/epochs")
        self.assertEqual(st, 200)
        self.assertEqual(len(epochs["epochs"]), 2)

        st, hist = handle_request(service, "GET", "/api/quota/history")
        self.assertEqual(st, 200)
        self.assertEqual(len(hist["receipts"]), 2)

        # Replaying the identical rebatch is idempotent and creates no third epoch.
        st, replay = handle_request(
            service,
            "POST",
            "/api/quota",
            json.dumps(
                {
                    "run_id": rebatch["run_id"],
                    "total_budget": rebatch["total_budget"],
                    "weights": rebatch["weights"],
                    "job_employers": rebatch["job_employers"],
                    "now_ts": ref_ts + 300.0,
                    "deadline_ts": rebatch["deadline_ts"],
                }
            ).encode("utf-8"),
        )
        self.assertEqual(st, 200)
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["epoch_id"], plan1["epoch_id"])
        st, epochs = handle_request(service, "GET", "/api/quota/epochs")
        self.assertEqual(len(epochs["epochs"]), 2)

        st, epoch_rec = handle_request(service, "GET", "/api/quota/reconcile-epochs")
        self.assertEqual(st, 200)
        self.assertTrue(epoch_rec["consistent"])
        self.assertEqual(epoch_rec["over_delivered_total"], 2)

        st, status = handle_request(service, "GET", "/api/quota")
        self.assertEqual(st, 200)
        self.assertEqual(status["total_over_delivered_slots"], 2)
        self.assertEqual(
            status["total_charged_delivered_slots"] + status["total_remaining_slots"],
            status["total_target_slots"],
        )
        self.assertEqual(status["linkage_decision"]["mode"], "epoch_bridge")

        st, rec = handle_request(service, "GET", "/api/reconcile")
        self.assertEqual(st, 200)
        self.assertTrue(rec["consistent"])

    def test_cli_quota_plan_and_epoch_subcommands(self) -> None:
        sample = _load_sample("cold_start_rebatch.json")
        initial = sample["initial_batch"]
        rebatch = sample["rebatch_request"]
        ref_ts = float(sample["reference_ts"])

        plan_input = Path(self._tmpdir.name) / "quota_plan.json"
        plan_input.write_text(
            json.dumps(
                {
                    "run_id": initial["run_id"],
                    "total_budget": initial["total_budget"],
                    "weights": initial["weights"],
                    "job_employers": initial["job_employers"],
                    "now_ts": ref_ts,
                    "deadline_ts": initial["deadline_ts"],
                }
            ),
            encoding="utf-8",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--db", self.db_path, "quota-plan", "--input", str(plan_input)])
        self.assertEqual(code, 0)
        plan0 = json.loads(buf.getvalue())
        self.assertEqual(plan0["allocated_sum"], 10)

        # Seed the initial batch's quota delivery through the ledger directly,
        # then rebatch through the CLI. (record-exposure targets M4 fatigue, not M5 quota.)
        service = MatchOutcomeLedgerService.from_paths(self.db_path)
        for step in range(initial["deliver_count"]["job_cs_feed_01"]):
            service.quota_service.record_delivered_impressions(
                ["job_cs_feed_01"], now_ts=ref_ts + 10.0 + step
            )

        rebatch_input = Path(self._tmpdir.name) / "rebatch.json"
        rebatch_input.write_text(
            json.dumps(
                {
                    "run_id": rebatch["run_id"],
                    "total_budget": rebatch["total_budget"],
                    "weights": rebatch["weights"],
                    "job_employers": rebatch["job_employers"],
                    "now_ts": ref_ts + 200.0,
                    "deadline_ts": rebatch["deadline_ts"],
                }
            ),
            encoding="utf-8",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--db", self.db_path, "quota-plan", "--input", str(rebatch_input)])
        self.assertEqual(code, 0)
        plan1 = json.loads(buf.getvalue())
        self.assertEqual(plan1["over_delivered_total"], 2)
        self.assertEqual(plan1["linkage_mode"], "epoch_bridge")

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--db", self.db_path, "quota-epochs"])
        self.assertEqual(code, 0)
        epochs = json.loads(buf.getvalue())
        self.assertEqual(len(epochs["epochs"]), 2)
        self.assertIn(plan0["epoch_id"], [e["epoch_id"] for e in epochs["epochs"]])

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--db", self.db_path, "quota-history", "--limit", "5"])
        self.assertEqual(code, 0)
        history = json.loads(buf.getvalue())
        self.assertEqual(len(history["receipts"]), 2)

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--db", self.db_path, "reconcile-epochs"])
        self.assertEqual(code, 0)
        epoch_rec = json.loads(buf.getvalue())
        self.assertTrue(epoch_rec["consistent"])
        self.assertEqual(epoch_rec["over_delivered_total"], 2)

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--db", self.db_path, "quota-status"])
        self.assertEqual(code, 0)
        status = json.loads(buf.getvalue())
        self.assertEqual(status["total_over_delivered_slots"], 2)
        self.assertEqual(status["linkage_decision"]["mode"], "epoch_bridge")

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
