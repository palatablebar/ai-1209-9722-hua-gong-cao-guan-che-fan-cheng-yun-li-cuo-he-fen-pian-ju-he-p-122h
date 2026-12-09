"""Unit tests for tanker_ledger_wal."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from tanker_backhaul.tanker_ledger_wal import (
    IdempotencyConflictError,
    TankerLedgerStore,
    VersionConflictError,
)


class TestTankerLedgerWal(unittest.TestCase):
    def test_wal_persists_policy_and_checkpoints_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "tanker.sqlite3"
            store1 = TankerLedgerStore(db_path)
            store1.commit_batch_checkpoint(
                batch_id="b-persist",
                policy_version=1,
                expected_revision=0,
                payload_digest="dig-1",
                weights=(0.1, 0.2, 0.3, 0.4),
                bias=0.05,
                step_count=1,
                cumulative_loss="1.25",
                active_slots_total=10,
                slot_count=12,
                valid_count=10,
                masked_count=2,
                corridor_summary={"east": 10},
            )
            store1.close()

            store2 = TankerLedgerStore(db_path)
            try:
                self.assertEqual(store2.get_current_revision(), 1)
                ckpt = store2.get_latest_active_checkpoint()
                self.assertEqual(ckpt.weights, (0.1, 0.2, 0.3, 0.4))
                self.assertEqual(ckpt.step_count, 1)
            finally:
                store2.close()

    def test_idempotent_replay_returns_deduplicated_without_advancing_revision(self) -> None:
        store = TankerLedgerStore(":memory:")
        try:
            first = store.commit_batch_checkpoint(
                batch_id="b-idem",
                policy_version=1,
                expected_revision=0,
                payload_digest="same-digest",
                weights=(0.2, 0.0, 0.0, 0.0),
                bias=0.0,
                step_count=1,
                cumulative_loss="0.5",
                active_slots_total=4,
                slot_count=4,
                valid_count=4,
                masked_count=0,
                corridor_summary={},
            )
            replay = store.commit_batch_checkpoint(
                batch_id="b-idem",
                policy_version=1,
                expected_revision=999,
                payload_digest="same-digest",
                weights=(0.9, 0.9, 0.9, 0.9),
                bias=0.9,
                step_count=9,
                cumulative_loss="9.9",
                active_slots_total=99,
                slot_count=4,
                valid_count=4,
                masked_count=0,
                corridor_summary={},
            )
            self.assertFalse(first.deduplicated)
            self.assertTrue(replay.deduplicated)
            self.assertEqual(replay.revision, first.revision)
            self.assertEqual(store.get_current_revision(), 1)
        finally:
            store.close()

    def test_idempotency_conflict_raises_on_different_digest(self) -> None:
        store = TankerLedgerStore(":memory:")
        try:
            store.commit_batch_checkpoint(
                batch_id="b-dup",
                policy_version=1,
                expected_revision=0,
                payload_digest="dig-a",
                weights=(0.1, 0.0, 0.0, 0.0),
                bias=0.0,
                step_count=1,
                cumulative_loss="0.4",
                active_slots_total=2,
                slot_count=2,
                valid_count=2,
                masked_count=0,
                corridor_summary={},
            )
            with self.assertRaises(IdempotencyConflictError):
                store.commit_batch_checkpoint(
                    batch_id="b-dup",
                    policy_version=1,
                    expected_revision=1,
                    payload_digest="dig-b",
                    weights=(0.2, 0.0, 0.0, 0.0),
                    bias=0.0,
                    step_count=2,
                    cumulative_loss="0.8",
                    active_slots_total=4,
                    slot_count=2,
                    valid_count=2,
                    masked_count=0,
                    corridor_summary={},
                )
        finally:
            store.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        store = TankerLedgerStore(":memory:")
        try:
            with self.assertRaises(VersionConflictError):
                store.commit_batch_checkpoint(
                    batch_id="b-lock",
                    policy_version=1,
                    expected_revision=5,
                    payload_digest="dig-lock",
                    weights=(0.1, 0.0, 0.0, 0.0),
                    bias=0.0,
                    step_count=1,
                    cumulative_loss="0.1",
                    active_slots_total=1,
                    slot_count=1,
                    valid_count=1,
                    masked_count=0,
                    corridor_summary={},
                )
        finally:
            store.close()

    def test_policy_rollback_freezes_superseded_batches_and_restores_checkpoint(self) -> None:
        store = TankerLedgerStore(":memory:")
        try:
            store.commit_batch_checkpoint(
                batch_id="b-v1",
                policy_version=1,
                expected_revision=0,
                payload_digest="dig-v1",
                weights=(0.11, 0.22, 0.0, 0.0),
                bias=0.01,
                step_count=1,
                cumulative_loss="0.7",
                active_slots_total=5,
                slot_count=5,
                valid_count=5,
                masked_count=0,
                corridor_summary={},
            )
            v2 = store.publish_policy("compat-v2")
            store.commit_batch_checkpoint(
                batch_id="b-v2",
                policy_version=v2.policy_version,
                expected_revision=1,
                payload_digest="dig-v2",
                weights=(0.99, 0.88, 0.77, 0.66),
                bias=0.5,
                step_count=2,
                cumulative_loss="2.1",
                active_slots_total=10,
                slot_count=5,
                valid_count=5,
                masked_count=0,
                corridor_summary={},
            )
            receipt = store.rollback_policy(1, reason="verify_freeze")
            self.assertEqual(receipt.target_version, 1)
            self.assertEqual(receipt.rolled_back_versions, (2,))
            self.assertEqual(receipt.frozen_batches, ("b-v2",))
            self.assertEqual(receipt.restored_checkpoint.weights, (0.11, 0.22, 0.0, 0.0))
            self.assertEqual(store.get_active_policy().policy_version, 1)
        finally:
            store.close()

    def test_late_batch_retraction_freezes_dependent_checkpoints(self) -> None:
        store = TankerLedgerStore(":memory:")
        try:
            store.commit_batch_checkpoint(
                "b-r1", 1, 0, "d1", (0.1, 0.0, 0.0, 0.0), 0.0, 1, "0.2", 3, 3, 3, 0, {}
            )
            store.commit_batch_checkpoint(
                "b-r2", 1, 1, "d2", (0.2, 0.0, 0.0, 0.0), 0.0, 2, "0.4", 6, 3, 3, 0, {}
            )
            store.commit_batch_checkpoint(
                "b-r3", 1, 2, "d3", (0.3, 0.0, 0.0, 0.0), 0.0, 3, "0.6", 9, 3, 3, 0, {}
            )
            receipt = store.retract_late_batch("b-r2", reason="tank_wash_audit_fail")
            self.assertEqual(receipt.frozen_batches, ("b-r3",))
            self.assertEqual(receipt.restored_checkpoint.checkpoint_id, "ckpt-v1-r1")
            self.assertEqual(receipt.restored_checkpoint.weights, (0.1, 0.0, 0.0, 0.0))
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
