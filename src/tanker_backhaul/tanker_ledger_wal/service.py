"""SQLite WAL ledger storing versioned hazmat compatibility policies and checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from tanker_backhaul.tanker_ledger_wal.contracts import (
    BatchCommitRecord, CommitOutcome, CompatibilityPolicy, DEFAULT_COMPAT_PAIRS,
    IdempotencyConflictError, LedgerAuditEntry, PolicyCheckpoint, PolicyRollbackReceipt,
    SettlementScoreRecord, SettlementSegmentRecord, SettlementSessionRecord,
    StalePolicyError, VersionConflictError,
)


class TankerLedgerStore:
    """Thread-safe SQLite WAL persistence store for policies, checkpoints, and batch commits."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(
                "CREATE TABLE IF NOT EXISTS policy_versions (policy_version INTEGER PRIMARY KEY, rule_name TEXT NOT NULL, compat_pairs_json TEXT NOT NULL, feature_anchors_json TEXT NOT NULL, min_scale_floor REAL NOT NULL, max_spike_ratio REAL NOT NULL, l2_clip_norm REAL NOT NULL, lr_base REAL NOT NULL, lr_decay REAL NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
                "CREATE TABLE IF NOT EXISTS checkpoints (checkpoint_id TEXT PRIMARY KEY, policy_version INTEGER NOT NULL, revision INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL, cumulative_loss TEXT NOT NULL, active_slots_total INTEGER NOT NULL, status TEXT NOT NULL, payload_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
                "CREATE TABLE IF NOT EXISTS batch_commits (batch_id TEXT PRIMARY KEY, policy_version INTEGER NOT NULL, revision INTEGER NOT NULL, checkpoint_id TEXT NOT NULL, payload_digest TEXT NOT NULL, status TEXT NOT NULL, slot_count INTEGER NOT NULL, valid_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, corridor_summary_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL);"
                "CREATE TABLE IF NOT EXISTS audit_log (seq INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, policy_version INTEGER NOT NULL, batch_id TEXT NOT NULL, revision INTEGER NOT NULL, detail_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
                "CREATE TABLE IF NOT EXISTS ledger_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS settlement_sessions (session_id TEXT PRIMARY KEY, policy_version INTEGER NOT NULL, window_start_ms INTEGER NOT NULL, window_end_ms INTEGER NOT NULL, late_grace_ms INTEGER NOT NULL, expected_segments INTEGER NOT NULL, arrived_segments INTEGER NOT NULL, accepted_slots INTEGER NOT NULL, duplicate_slots INTEGER NOT NULL, rejected_slots INTEGER NOT NULL, quorum_ratio REAL NOT NULL, state TEXT NOT NULL, settled_revision INTEGER NOT NULL, created_at_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL);"
                "CREATE TABLE IF NOT EXISTS settlement_segments (session_id TEXT NOT NULL, segment_id TEXT NOT NULL, segment_digest TEXT NOT NULL, slot_count INTEGER NOT NULL, accepted_count INTEGER NOT NULL, duplicate_count INTEGER NOT NULL, rejected_count INTEGER NOT NULL, created_at_ms INTEGER NOT NULL, PRIMARY KEY (session_id, segment_id));"
                "CREATE TABLE IF NOT EXISTS settlement_slots (session_id TEXT NOT NULL, slot_id TEXT NOT NULL, corridor_id TEXT NOT NULL, event_epoch_ms INTEGER NOT NULL, segment_id TEXT NOT NULL, slot_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, PRIMARY KEY (session_id, slot_id));"
                "CREATE TABLE IF NOT EXISTS settlement_scores (seq INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, slot_id TEXT NOT NULL, score REAL NOT NULL, status TEXT NOT NULL, revision INTEGER NOT NULL, created_at_ms INTEGER NOT NULL);"
            )
        self._seed_initial_state()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _seed_initial_state(self) -> None:
        now_ms = int(time.time() * 1000)
        with self._tx():
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM policy_versions").fetchone()
            if row and int(row["cnt"]) > 0:
                return
            pairs_json = json.dumps({k: list(v) for k, v in DEFAULT_COMPAT_PAIRS.items()}, sort_keys=True)
            self._conn.execute("INSERT INTO policy_versions VALUES (1, ?, ?, '[0.0,0.0,0.0,0.0]', 0.0001, 12.0, 5.0, 0.08, 0.02, 'ACTIVE', ?)", ("hazmat-compat-baseline-v1", pairs_json, now_ms))
            self._conn.execute("INSERT INTO checkpoints VALUES ('ckpt-v1-r0', 1, 0, '[0.0,0.0,0.0,0.0]', 0.0, 0, '0', 0, 'ACTIVE', 'genesis', ?)", (now_ms,))
            self._conn.execute("INSERT INTO ledger_meta VALUES ('active_policy_version', '1')")
            self._conn.execute("INSERT INTO ledger_meta VALUES ('current_revision', '0')")
            self._record_audit("POLICY_SEEDED", 1, "", 0, {"rule_name": "hazmat-compat-baseline-v1"}, now_ms)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_active_policy(self) -> CompatibilityPolicy:
        return self.get_policy(self._get_meta_int("active_policy_version", 1))

    def get_current_revision(self) -> int:
        return self._get_meta_int("current_revision", 0)

    def _get_meta_int(self, key: str, default: int) -> int:
        with self._lock:
            row = self._conn.execute("SELECT meta_value FROM ledger_meta WHERE meta_key = ?", (key,)).fetchone()
            return int(row["meta_value"]) if row else default

    def get_policy(self, policy_version: int) -> CompatibilityPolicy:
        with self._lock:
            row = self._conn.execute("SELECT * FROM policy_versions WHERE policy_version = ?", (policy_version,)).fetchone()
            if not row:
                raise StalePolicyError(f"Policy version {policy_version} not found")
            return self._row_to_policy(row)

    def get_latest_active_checkpoint(self, max_policy_version: int | None = None) -> PolicyCheckpoint:
        with self._lock:
            q = "SELECT * FROM checkpoints WHERE status = 'ACTIVE' ORDER BY revision DESC LIMIT 1" if max_policy_version is None else "SELECT * FROM checkpoints WHERE status = 'ACTIVE' AND policy_version <= ? ORDER BY revision DESC LIMIT 1"
            row = self._conn.execute(q, () if max_policy_version is None else (max_policy_version,)).fetchone()
            if not row:
                raise StalePolicyError("No active checkpoint available")
            return self._row_to_checkpoint(row)

    def publish_policy(
        self, rule_name: str, compat_pairs: dict[str, tuple[str, ...]] | None = None,
        feature_anchors: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        min_scale_floor: float = 1e-4, max_spike_ratio: float = 12.0, l2_clip_norm: float = 5.0,
        lr_base: float = 0.08, lr_decay: float = 0.02,
    ) -> CompatibilityPolicy:
        now_ms = int(time.time() * 1000)
        pairs = compat_pairs if compat_pairs is not None else DEFAULT_COMPAT_PAIRS
        with self._tx():
            max_row = self._conn.execute("SELECT MAX(policy_version) AS mv FROM policy_versions").fetchone()
            new_ver = int(max_row["mv"] or 0) + 1
            old_ver, rev = self.get_active_policy().policy_version, self.get_current_revision()
            self._conn.execute("UPDATE policy_versions SET status = 'SUPERSEDED' WHERE policy_version = ? AND status = 'ACTIVE'", (old_ver,))
            self._conn.execute(
                "INSERT INTO policy_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
                (new_ver, rule_name, json.dumps({k: list(v) for k, v in pairs.items()}, sort_keys=True), json.dumps(list(feature_anchors)), float(min_scale_floor), float(max_spike_ratio), float(l2_clip_norm), float(lr_base), float(lr_decay), now_ms),
            )
            self._conn.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'active_policy_version'", (str(new_ver),))
            self._record_audit("POLICY_PUBLISHED", new_ver, "", rev, {"rule_name": rule_name}, now_ms)
        return self.get_policy(new_ver)

    def commit_batch_checkpoint(
        self, batch_id: str, policy_version: int, expected_revision: int, payload_digest: str,
        weights: tuple[float, float, float, float], bias: float, step_count: int, cumulative_loss: str,
        active_slots_total: int, slot_count: int, valid_count: int, masked_count: int,
        corridor_summary: dict[str, Any], commit_status: str = "COMMITTED",
    ) -> CommitOutcome:
        now_ms = int(time.time() * 1000)
        with self._tx():
            existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing:
                if existing["payload_digest"] == payload_digest and int(existing["policy_version"]) == policy_version:
                    ckpt_row = self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?", (existing["checkpoint_id"],)).fetchone()
                    ckpt = self._row_to_checkpoint(ckpt_row) if ckpt_row else self.get_latest_active_checkpoint()
                    return CommitOutcome("DEDUPLICATED", batch_id, policy_version, int(existing["revision"]), ckpt, deduplicated=True)
                raise IdempotencyConflictError(f"Batch '{batch_id}' already committed with different digest or policy_version")

            active_policy = self.get_active_policy()
            if policy_version != active_policy.policy_version or active_policy.status != "ACTIVE":
                raise StalePolicyError(f"Batch '{batch_id}' targets policy v{policy_version}, active is v{active_policy.policy_version}")
            current_rev = self.get_current_revision()
            if expected_revision != current_rev:
                raise VersionConflictError(f"Expected revision {expected_revision}, current ledger revision is {current_rev}")

            new_rev = current_rev + 1
            ckpt_id = f"ckpt-v{policy_version}-r{new_rev}"
            ckpt_status = "ACTIVE" if commit_status == "COMMITTED" else commit_status
            self._conn.execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (ckpt_id, policy_version, new_rev, json.dumps([float(w) for w in weights]), float(bias), int(step_count), str(cumulative_loss), int(active_slots_total), ckpt_status, payload_digest, now_ms))
            self._conn.execute("INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (batch_id, policy_version, new_rev, ckpt_id, payload_digest, commit_status, int(slot_count), int(valid_count), int(masked_count), json.dumps(corridor_summary, sort_keys=True), now_ms))
            self._conn.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'current_revision'", (str(new_rev),))
            self._record_audit(f"BATCH_{commit_status}", policy_version, batch_id, new_rev, {"checkpoint_id": ckpt_id, "valid_count": valid_count, "masked_count": masked_count}, now_ms)
            ckpt = self._row_to_checkpoint(self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?", (ckpt_id,)).fetchone())
            return CommitOutcome(commit_status, batch_id, policy_version, new_rev, ckpt, deduplicated=False)

    def rollback_policy(self, target_version: int, reason: str = "manual_rollback") -> PolicyRollbackReceipt:
        now_ms = int(time.time() * 1000)
        with self._tx():
            if not self._conn.execute("SELECT 1 FROM policy_versions WHERE policy_version = ?", (target_version,)).fetchone():
                raise StalePolicyError(f"Target policy version {target_version} does not exist")
            rolled_back = tuple(int(r["policy_version"]) for r in self._conn.execute("SELECT policy_version FROM policy_versions WHERE policy_version > ?", (target_version,)).fetchall())
            self._conn.execute("UPDATE policy_versions SET status = 'ROLLED_BACK' WHERE policy_version > ?", (target_version,))
            self._conn.execute("UPDATE policy_versions SET status = 'ACTIVE' WHERE policy_version = ?", (target_version,))
            frozen_batches = tuple(str(r["batch_id"]) for r in self._conn.execute("SELECT batch_id FROM batch_commits WHERE policy_version > ? AND status != 'FROZEN'", (target_version,)).fetchall())
            self._conn.execute("UPDATE batch_commits SET status = 'FROZEN' WHERE policy_version > ?", (target_version,))
            frozen_ckpts = tuple(str(r["checkpoint_id"]) for r in self._conn.execute("SELECT checkpoint_id FROM checkpoints WHERE policy_version > ? AND status != 'FROZEN'", (target_version,)).fetchall())
            self._conn.execute("UPDATE checkpoints SET status = 'FROZEN' WHERE policy_version > ?", (target_version,))
            voided_sessions = tuple(
                str(r["session_id"]) for r in self._conn.execute(
                    "SELECT session_id FROM settlement_sessions WHERE policy_version > ? AND state = 'OPEN'", (target_version,)
                ).fetchall()
            )
            self._conn.execute("UPDATE settlement_sessions SET state = 'VOIDED', updated_at_ms = ? WHERE policy_version > ? AND state = 'OPEN'", (now_ms, target_version))
            withdraw_cur = self._conn.execute(
                "UPDATE settlement_scores SET status = 'WITHDRAWN' WHERE status IN ('PROVISIONAL', 'FINAL') AND session_id IN (SELECT session_id FROM settlement_sessions WHERE policy_version > ?)",
                (target_version,),
            )
            withdrawn_scores = int(withdraw_cur.rowcount) if withdraw_cur.rowcount is not None else 0
            self._conn.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'active_policy_version'", (str(target_version),))
            restored = self.get_latest_active_checkpoint(max_policy_version=target_version)
            self._record_audit("POLICY_ROLLBACK", target_version, "", self.get_current_revision(), {"reason": reason, "rolled_back_versions": list(rolled_back), "frozen_batches": list(frozen_batches), "restored_checkpoint": restored.checkpoint_id, "voided_sessions": list(voided_sessions), "withdrawn_scores": withdrawn_scores}, now_ms)
            return PolicyRollbackReceipt(target_version, rolled_back, frozen_batches, frozen_ckpts, restored, voided_sessions, withdrawn_scores)

    def retract_late_batch(self, batch_id: str, reason: str = "late_retraction") -> PolicyRollbackReceipt:
        now_ms = int(time.time() * 1000)
        with self._tx():
            row = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if not row:
                raise StalePolicyError(f"Batch '{batch_id}' not found for retraction")
            target_rev, policy_ver = int(row["revision"]), int(row["policy_version"])
            frozen_batches = tuple(str(r["batch_id"]) for r in self._conn.execute("SELECT batch_id FROM batch_commits WHERE revision >= ? AND batch_id != ? AND status != 'FROZEN'", (target_rev, batch_id)).fetchall())
            frozen_ckpts = tuple(str(r["checkpoint_id"]) for r in self._conn.execute("SELECT checkpoint_id FROM checkpoints WHERE revision >= ? AND status != 'FROZEN'", (target_rev,)).fetchall())
            self._conn.execute("UPDATE batch_commits SET status = 'RETRACTED' WHERE batch_id = ?", (batch_id,))
            self._conn.execute("UPDATE batch_commits SET status = 'FROZEN' WHERE revision > ?", (target_rev,))
            self._conn.execute("UPDATE checkpoints SET status = 'FROZEN' WHERE revision >= ?", (target_rev,))
            restored = self.get_latest_active_checkpoint()
            self._record_audit("BATCH_RETRACTED", policy_ver, batch_id, self.get_current_revision(), {"reason": reason, "retracted_revision": target_rev, "frozen_batches": list(frozen_batches), "restored_checkpoint": restored.checkpoint_id}, now_ms)
            return PolicyRollbackReceipt(policy_ver, (), frozen_batches, frozen_ckpts, restored)

    def get_checkpoint_at_revision(self, revision: int) -> PolicyCheckpoint | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM checkpoints WHERE revision = ? ORDER BY created_at_ms DESC LIMIT 1", (int(revision),)).fetchone()
            return self._row_to_checkpoint(row) if row else None

    def open_settlement_session(
        self, session_id: str, policy_version: int, window_start_ms: int, window_end_ms: int,
        late_grace_ms: int, expected_segments: int, quorum_ratio: float, now_ms: int,
    ) -> tuple[SettlementSessionRecord, bool]:
        """Get-or-create a settlement session; conflicting reopen raises IdempotencyConflictError."""
        with self._tx():
            existing = self._conn.execute("SELECT * FROM settlement_sessions WHERE session_id = ?", (session_id,)).fetchone()
            if existing:
                record = self._row_to_session(existing)
                mismatched = []
                if record.policy_version != int(policy_version):
                    mismatched.append("policy_version")
                if record.window_start_ms != int(window_start_ms):
                    mismatched.append("window_start_ms")
                if record.window_end_ms != int(window_end_ms):
                    mismatched.append("window_end_ms")
                if record.expected_segments != int(expected_segments):
                    mismatched.append("expected_segments")
                if mismatched:
                    raise IdempotencyConflictError(
                        f"Settlement session '{session_id}' already exists with different {', '.join(mismatched)}"
                    )
                return record, False
            self._conn.execute(
                "INSERT INTO settlement_sessions VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0, 0, ?, 'OPEN', 0, ?, ?)",
                (session_id, int(policy_version), int(window_start_ms), int(window_end_ms), max(0, int(late_grace_ms)),
                 int(expected_segments), float(quorum_ratio), int(now_ms), int(now_ms)),
            )
            self._record_audit("SESSION_OPENED", int(policy_version), session_id, self.get_current_revision(), {"expected_segments": int(expected_segments), "window_start_ms": int(window_start_ms), "window_end_ms": int(window_end_ms)}, int(now_ms))
            row = self._conn.execute("SELECT * FROM settlement_sessions WHERE session_id = ?", (session_id,)).fetchone()
            return self._row_to_session(row), True

    def get_settlement_session(self, session_id: str) -> SettlementSessionRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM settlement_sessions WHERE session_id = ?", (session_id,)).fetchone()
            return self._row_to_session(row) if row else None

    def list_settlement_sessions(self, limit: int = 100) -> list[SettlementSessionRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM settlement_sessions ORDER BY created_at_ms DESC, session_id ASC LIMIT ?", (max(1, int(limit)),)).fetchall()
            return [self._row_to_session(r) for r in rows]

    def get_settlement_segment(self, session_id: str, segment_id: str) -> SettlementSegmentRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM settlement_segments WHERE session_id = ? AND segment_id = ?", (session_id, segment_id)).fetchone()
            return self._row_to_segment(row) if row else None

    def list_settlement_segments(self, session_id: str) -> list[SettlementSegmentRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM settlement_segments WHERE session_id = ? ORDER BY created_at_ms ASC, segment_id ASC", (session_id,)).fetchall()
            return [self._row_to_segment(r) for r in rows]

    def list_settlement_slot_ids(self, session_id: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT slot_id FROM settlement_slots WHERE session_id = ?", (session_id,)).fetchall()
            return {str(r["slot_id"]) for r in rows}

    def list_settlement_slots(self, session_id: str) -> list[dict[str, Any]]:
        """Return admitted slot payloads in deterministic canonical order."""
        return list(self.iter_settlement_slots(session_id))

    def iter_settlement_slots(self, session_id: str) -> Iterator[dict[str, Any]]:
        """Stream admitted slot payloads one row at a time in canonical order."""
        with self._lock:
            cursor = self._conn.execute("SELECT slot_json FROM settlement_slots WHERE session_id = ? ORDER BY corridor_id ASC, slot_id ASC, event_epoch_ms ASC", (session_id,))
            for row in cursor:
                yield json.loads(row["slot_json"])

    def record_settlement_segment(
        self, session_id: str, segment_id: str, segment_digest: str, accepted_slots: list[dict[str, Any]],
        slot_count: int, duplicate_count: int, rejected_count: int, now_ms: int,
    ) -> SettlementSegmentRecord:
        """Atomically persist one segment, its deduplicated slots, and session counters."""
        with self._tx():
            existing = self._conn.execute("SELECT * FROM settlement_segments WHERE session_id = ? AND segment_id = ?", (session_id, segment_id)).fetchone()
            if existing:
                record = self._row_to_segment(existing)
                if record.segment_digest != segment_digest:
                    raise IdempotencyConflictError(
                        f"Segment '{segment_id}' of session '{session_id}' already recorded with a different payload digest"
                    )
                return record
            self._conn.execute(
                "INSERT INTO settlement_segments VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, segment_id, segment_digest, int(slot_count), len(accepted_slots), int(duplicate_count), int(rejected_count), int(now_ms)),
            )
            for slot in accepted_slots:
                self._conn.execute(
                    "INSERT INTO settlement_slots VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (session_id, str(slot["slot_id"]), str(slot["corridor_id"]), int(slot["event_epoch_ms"]), segment_id, json.dumps(slot, sort_keys=True), int(now_ms)),
                )
            self._conn.execute(
                "UPDATE settlement_sessions SET arrived_segments = arrived_segments + 1, accepted_slots = accepted_slots + ?, duplicate_slots = duplicate_slots + ?, rejected_slots = rejected_slots + ?, updated_at_ms = ? WHERE session_id = ?",
                (len(accepted_slots), int(duplicate_count), int(rejected_count), int(now_ms), session_id),
            )
            session = self._conn.execute("SELECT * FROM settlement_sessions WHERE session_id = ?", (session_id,)).fetchone()
            self._record_audit("SEGMENT_ACCEPTED", int(session["policy_version"]), session_id, self.get_current_revision(), {"segment_id": segment_id, "accepted_count": len(accepted_slots), "duplicate_count": int(duplicate_count), "rejected_count": int(rejected_count), "arrived_segments": int(session["arrived_segments"])}, int(now_ms))
            row = self._conn.execute("SELECT * FROM settlement_segments WHERE session_id = ? AND segment_id = ?", (session_id, segment_id)).fetchone()
            return self._row_to_segment(row)

    def finalize_settlement_session(self, session_id: str, settled_revision: int, now_ms: int) -> SettlementSessionRecord:
        """Transition an OPEN session to SETTLED_FINAL; idempotent on repeated finalization."""
        with self._tx():
            self._conn.execute(
                "UPDATE settlement_sessions SET state = 'SETTLED_FINAL', settled_revision = ?, updated_at_ms = ? WHERE session_id = ? AND state = 'OPEN'",
                (int(settled_revision), int(now_ms), session_id),
            )
            row = self._conn.execute("SELECT * FROM settlement_sessions WHERE session_id = ?", (session_id,)).fetchone()
            if not row:
                raise StalePolicyError(f"Settlement session '{session_id}' not found")
            record = self._row_to_session(row)
            if record.state != "SETTLED_FINAL":
                raise StalePolicyError(f"Settlement session '{session_id}' is {record.state}, cannot finalize")
            self._record_audit("SESSION_SETTLED_FINAL", record.policy_version, session_id, int(settled_revision), {"accepted_slots": record.accepted_slots}, int(now_ms))
            return record

    def emit_settlement_scores(
        self, session_id: str, scores: list[tuple[str, float]], status: str, revision: int, now_ms: int,
    ) -> int:
        """Insert emitted scores, superseding any live provisional scores of the session."""
        with self._tx():
            if status in ("PROVISIONAL", "FINAL"):
                self._conn.execute("UPDATE settlement_scores SET status = 'SUPERSEDED' WHERE session_id = ? AND status = 'PROVISIONAL'", (session_id,))
            for slot_id, score in scores:
                self._conn.execute(
                    "INSERT INTO settlement_scores (session_id, slot_id, score, status, revision, created_at_ms) VALUES (?, ?, ?, ?, ?, ?)",
                    (session_id, str(slot_id), float(score), status, int(revision), int(now_ms)),
                )
            session = self._conn.execute("SELECT policy_version FROM settlement_sessions WHERE session_id = ?", (session_id,)).fetchone()
            self._record_audit("SCORES_EMITTED", int(session["policy_version"]) if session else 0, session_id, int(revision), {"status": status, "emitted": len(scores)}, int(now_ms))
            return len(scores)

    def list_settlement_scores(self, session_id: str, statuses: tuple[str, ...] | None = None) -> list[SettlementScoreRecord]:
        with self._lock:
            if statuses:
                marks = ",".join("?" for _ in statuses)
                rows = self._conn.execute(f"SELECT * FROM settlement_scores WHERE session_id = ? AND status IN ({marks}) ORDER BY slot_id ASC, seq ASC", (session_id, *statuses)).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM settlement_scores WHERE session_id = ? ORDER BY slot_id ASC, seq ASC", (session_id,)).fetchall()
            return [SettlementScoreRecord(str(r["session_id"]), str(r["slot_id"]), float(r["score"]), str(r["status"]), int(r["revision"]), int(r["created_at_ms"])) for r in rows]

    def count_settlement_scores(self, session_id: str) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS cnt FROM settlement_scores WHERE session_id = ? GROUP BY status", (session_id,)).fetchall()
            return {str(r["status"]): int(r["cnt"]) for r in rows}

    def record_settlement_audit(self, event_type: str, session_id: str, policy_version: int, detail: dict[str, Any]) -> None:
        with self._tx():
            self._record_audit(event_type, int(policy_version), session_id, self.get_current_revision(), detail, int(time.time() * 1000))

    def list_batch_commits(self) -> list[BatchCommitRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM batch_commits ORDER BY revision ASC").fetchall()
            return [BatchCommitRecord(str(r["batch_id"]), int(r["policy_version"]), int(r["revision"]), str(r["checkpoint_id"]), str(r["payload_digest"]), str(r["status"]), int(r["slot_count"]), int(r["valid_count"]), int(r["masked_count"]), json.loads(r["corridor_summary_json"]), int(r["committed_at_ms"])) for r in rows]

    def list_audit_entries(self, limit: int = 50) -> list[LedgerAuditEntry]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM audit_log ORDER BY seq DESC LIMIT ?", (max(1, int(limit)),)).fetchall()
            return [LedgerAuditEntry(int(r["seq"]), str(r["event_type"]), int(r["policy_version"]), str(r["batch_id"]), int(r["revision"]), json.loads(r["detail_json"]), int(r["created_at_ms"])) for r in rows]

    def count_frozen_batches(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM batch_commits WHERE status IN ('FROZEN', 'RETRACTED', 'QUARANTINED')").fetchone()
            return int(row["cnt"]) if row else 0

    def _record_audit(self, event_type: str, policy_version: int, batch_id: str, revision: int, detail: dict[str, Any], created_at_ms: int) -> None:
        self._conn.execute("INSERT INTO audit_log (event_type, policy_version, batch_id, revision, detail_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?)", (event_type, policy_version, batch_id, revision, json.dumps(detail, sort_keys=True), created_at_ms))

    @staticmethod
    def _row_to_policy(row: sqlite3.Row) -> CompatibilityPolicy:
        compat_pairs = {str(k): tuple(str(x) for x in v) for k, v in json.loads(row["compat_pairs_json"]).items()}
        anc = [float(x) for x in json.loads(row["feature_anchors_json"])]
        return CompatibilityPolicy(int(row["policy_version"]), str(row["rule_name"]), compat_pairs, (anc[0], anc[1], anc[2], anc[3]), float(row["min_scale_floor"]), float(row["max_spike_ratio"]), float(row["l2_clip_norm"]), float(row["lr_base"]), float(row["lr_decay"]), str(row["status"]))

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> PolicyCheckpoint:
        w = [float(x) for x in json.loads(row["weights_json"])]
        return PolicyCheckpoint(str(row["checkpoint_id"]), int(row["policy_version"]), int(row["revision"]), (w[0], w[1], w[2], w[3]), float(row["bias"]), int(row["step_count"]), str(row["cumulative_loss"]), int(row["active_slots_total"]), str(row["status"]), str(row["payload_digest"]), int(row["created_at_ms"]))

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SettlementSessionRecord:
        return SettlementSessionRecord(
            str(row["session_id"]), int(row["policy_version"]), int(row["window_start_ms"]), int(row["window_end_ms"]),
            int(row["late_grace_ms"]), int(row["expected_segments"]), int(row["arrived_segments"]), int(row["accepted_slots"]),
            int(row["duplicate_slots"]), int(row["rejected_slots"]), float(row["quorum_ratio"]), str(row["state"]),
            int(row["settled_revision"]), int(row["created_at_ms"]), int(row["updated_at_ms"]),
        )

    @staticmethod
    def _row_to_segment(row: sqlite3.Row) -> SettlementSegmentRecord:
        return SettlementSegmentRecord(
            str(row["session_id"]), str(row["segment_id"]), str(row["segment_digest"]), int(row["slot_count"]),
            int(row["accepted_count"]), int(row["duplicate_count"]), int(row["rejected_count"]), int(row["created_at_ms"]),
        )
