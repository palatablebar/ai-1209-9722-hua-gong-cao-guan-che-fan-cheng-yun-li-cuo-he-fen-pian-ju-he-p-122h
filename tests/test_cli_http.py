"""Integration tests for CLI subcommands and pure stdlib HTTP API."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from tanker_backhaul import cli
from tanker_backhaul.coordinator import TankerBackhaulCoordinator
from tanker_backhaul.corridor_parity_bench import CorridorParityBenchService
from tanker_backhaul.http_api import TankerHTTPApp, create_server


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = TankerBackhaulCoordinator(":memory:", default_micro_batch_size=4)
        self.app = TankerHTTPApp(self.coord)
        self.bench = CorridorParityBenchService()

    def tearDown(self) -> None:
        self.coord.close()

    def test_direct_http_healthz_routes_and_state(self) -> None:
        s1, p1 = self.app.dispatch("GET", "/healthz")
        self.assertEqual(s1, 200)
        self.assertEqual(p1["status"], "ok")
        self.assertEqual(p1["service"], "tanker_backhaul")

        s2, p2 = self.app.dispatch("GET", "/routes")
        self.assertEqual(s2, 200)
        paths = {r["path"] for r in p2["routes"]}
        self.assertIn("/api/v1/tanker/batches", paths)
        self.assertIn("/api/v1/tanker/policies/rollback", paths)

        s3, p3 = self.app.dispatch("GET", "/api/v1/tanker/state")
        self.assertEqual(s3, 200)
        self.assertEqual(p3["policy"]["policy_version"], 1)

    def test_direct_http_batch_commit_idempotent_replay_and_rollback(self) -> None:
        slots = [s.to_dict() for s in self.bench.generate_sample_bids(count=12, seed=7)]
        body = json.dumps({"batch_id": "http-b1", "policy_version": 1, "expected_revision": 0, "slots": slots}).encode("utf-8")
        st1, r1 = self.app.dispatch("POST", "/api/v1/tanker/batches", body)
        self.assertEqual(st1, 200)
        self.assertTrue(r1["committed"])
        self.assertEqual(r1["revision"], 1)

        st2, r2 = self.app.dispatch("POST", "/api/v1/tanker/batches", body)
        self.assertEqual(st2, 200)
        self.assertTrue(r2["deduplicated"])
        self.assertEqual(r2["revision"], 1)

        self.coord.publish_policy({"rule_name": "http-v2"})
        slots_v2 = [s.to_dict() for s in self.bench.generate_sample_bids(count=8, seed=8, policy_version=2)]
        body_v2 = json.dumps({"batch_id": "http-b2", "policy_version": 2, "expected_revision": 1, "slots": slots_v2}).encode("utf-8")
        st3, r3 = self.app.dispatch("POST", "/api/v1/tanker/batches", body_v2)
        self.assertEqual(st3, 200)
        self.assertTrue(r3["committed"])

        rb_body = json.dumps({"target_version": 1, "reason": "test_http_rollback"}).encode("utf-8")
        st_rb, r_rb = self.app.dispatch("POST", "/api/v1/tanker/policies/rollback", rb_body)
        self.assertEqual(st_rb, 200)
        self.assertIn("http-b2", r_rb["frozen_batches"])

        st_aud, r_aud = self.app.dispatch("GET", "/api/v1/tanker/audit?limit=10")
        self.assertEqual(st_aud, 200)
        self.assertGreaterEqual(len(r_aud["audit_entries"]), 3)

    def test_direct_http_unknown_route_returns_404(self) -> None:
        status, payload = self.app.dispatch("GET", "/api/v1/unknown/endpoint")
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"], "not_found")

    def test_direct_http_stale_revision_returns_409_and_bad_json_returns_400(self) -> None:
        slots = [s.to_dict() for s in self.bench.generate_sample_bids(count=6, seed=9)]
        bad_rev_body = json.dumps({"batch_id": "bad-rev", "expected_revision": 42, "slots": slots}).encode("utf-8")
        st_409, p_409 = self.app.dispatch("POST", "/api/v1/tanker/batches", bad_rev_body)
        self.assertEqual(st_409, 409)
        self.assertEqual(p_409["error"], "ledger_conflict")

        st_400, p_400 = self.app.dispatch("POST", "/api/v1/tanker/batches", b"{not-json")
        self.assertEqual(st_400, 400)
        self.assertEqual(p_400["error"], "bad_request")

    def test_ephemeral_port_zero_server_smoke(self) -> None:
        server = create_server("127.0.0.1", 0, self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "tanker_backhaul")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay_exit_zero(self) -> None:
        for argv in (["demo"], ["bench", "--items", "120", "--batch-size", "30"], ["fault-replay"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
