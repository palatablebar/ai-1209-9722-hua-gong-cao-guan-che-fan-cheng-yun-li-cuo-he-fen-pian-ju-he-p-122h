"""Pure stdlib HTTP server and dispatch layer for tanker backhaul matching."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from tanker_backhaul.coordinator import TankerBackhaulCoordinator
from tanker_backhaul.match_grad_accum.contracts import VersionMismatchError
from tanker_backhaul.segment_settlement.contracts import (
    SettlementSessionNotFoundError,
    SettlementSessionStateError,
)
from tanker_backhaul.tanker_ledger_wal.contracts import (
    IdempotencyConflictError,
    StalePolicyError,
    VersionConflictError,
)


ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active policy revision"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP endpoint catalog"},
    {"method": "GET", "path": "/api/v1/tanker/state", "summary": "Active policy, weights, and frozen count"},
    {"method": "POST", "path": "/api/v1/tanker/batches", "summary": "Ingest, align, and commit a tanker bid batch"},
    {"method": "POST", "path": "/api/v1/tanker/segments", "summary": "Submit one out-of-order bid segment into a settlement session (idempotent)"},
    {"method": "POST", "path": "/api/v1/tanker/settlements/settle", "summary": "Request system-decided HOLD/PARTIAL/FINAL settlement for a session"},
    {"method": "GET", "path": "/api/v1/tanker/settlements", "summary": "List settlement sessions or fetch one via ?session_id="},
    {"method": "POST", "path": "/api/v1/tanker/policies/rollback", "summary": "Rollback policy version and freeze stale batches"},
    {"method": "GET", "path": "/api/v1/tanker/audit", "summary": "Batch commit history and WAL audit trail"},
)


class TankerHTTPApp:
    """Testable HTTP JSON request dispatcher decoupled from socket lifecycle."""

    def __init__(self, coordinator: TankerBackhaulCoordinator) -> None:
        self._coordinator = coordinator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            state = self._coordinator.get_state()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "tanker_backhaul",
                "policy_version": state["policy"]["policy_version"],
                "revision": state["revision"],
            }

        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTES_CATALOG)}

        if upper_method == "GET" and path == "/api/v1/tanker/state":
            return HTTPStatus.OK, self._coordinator.get_state()

        if upper_method == "GET" and path == "/api/v1/tanker/audit":
            limit = 50
            if "limit" in query and query["limit"]:
                try:
                    limit = max(1, min(500, int(query["limit"][0])))
                except ValueError:
                    return HTTPStatus.BAD_REQUEST, {"error": "invalid_limit"}
            return HTTPStatus.OK, self._coordinator.get_audit(limit=limit)

        if upper_method == "POST" and path == "/api/v1/tanker/batches":
            try:
                payload = self._parse_json_object(body)
                result = self._coordinator.process_batch(payload)
                return HTTPStatus.OK, result
            except (VersionConflictError, StalePolicyError, IdempotencyConflictError, VersionMismatchError) as exc:
                return HTTPStatus.CONFLICT, {"error": "ledger_conflict", "message": str(exc)}
            except (ValueError, KeyError, TypeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}

        if upper_method == "POST" and path == "/api/v1/tanker/segments":
            try:
                payload = self._parse_json_object(body)
                result = self._coordinator.submit_segment(payload)
                return HTTPStatus.OK, result
            except SettlementSessionStateError as exc:
                return HTTPStatus.CONFLICT, {"error": "session_state_conflict", "message": str(exc)}
            except (StalePolicyError, IdempotencyConflictError, VersionConflictError) as exc:
                return HTTPStatus.CONFLICT, {"error": "ledger_conflict", "message": str(exc)}
            except (ValueError, KeyError, TypeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}

        if upper_method == "POST" and path == "/api/v1/tanker/settlements/settle":
            try:
                payload = self._parse_json_object(body)
                if "session_id" not in payload:
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_session_id"}
                now_ms = int(payload["now_ms"]) if "now_ms" in payload else None
                result = self._coordinator.settle_session(str(payload["session_id"]), now_ms=now_ms)
                return HTTPStatus.OK, result
            except SettlementSessionNotFoundError as exc:
                return HTTPStatus.NOT_FOUND, {"error": "session_not_found", "message": str(exc)}
            except SettlementSessionStateError as exc:
                return HTTPStatus.CONFLICT, {"error": "session_state_conflict", "message": str(exc)}
            except (StalePolicyError, IdempotencyConflictError, VersionConflictError) as exc:
                return HTTPStatus.CONFLICT, {"error": "ledger_conflict", "message": str(exc)}
            except (ValueError, KeyError, TypeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}

        if upper_method == "GET" and path == "/api/v1/tanker/settlements":
            if "session_id" in query and query["session_id"]:
                try:
                    return HTTPStatus.OK, self._coordinator.get_settlement(query["session_id"][0])
                except SettlementSessionNotFoundError as exc:
                    return HTTPStatus.NOT_FOUND, {"error": "session_not_found", "message": str(exc)}
            limit = 100
            if "limit" in query and query["limit"]:
                try:
                    limit = max(1, min(500, int(query["limit"][0])))
                except ValueError:
                    return HTTPStatus.BAD_REQUEST, {"error": "invalid_limit"}
            return HTTPStatus.OK, self._coordinator.list_settlements(limit=limit)

        if upper_method == "POST" and path == "/api/v1/tanker/policies/rollback":
            try:
                payload = self._parse_json_object(body)
                if "target_version" not in payload:
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_target_version"}
                target_version = int(payload["target_version"])
                reason = str(payload.get("reason", "http_rollback"))
                result = self._coordinator.rollback_policy(target_version, reason=reason)
                return HTTPStatus.OK, result
            except StalePolicyError as exc:
                return HTTPStatus.CONFLICT, {"error": "invalid_policy_version", "message": str(exc)}
            except (ValueError, TypeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "method": upper_method, "path": path}

    @staticmethod
    def _parse_json_object(body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON body must be an object")
        return decoded


def create_server(
    host: str,
    port: int,
    coordinator: TankerBackhaulCoordinator,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given host and port."""
    app = TankerHTTPApp(coordinator)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = app.dispatch(method, self.path, body)
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)
