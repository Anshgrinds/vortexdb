"""Comprehensive live end-to-end FFI test suite against the native vortexdb_c library."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from vortexdb import (
    ConcurrencyMode,
    DatabaseOptions,
    HybridQuery,
    HybridScoreMode,
    HybridStrategy,
    IsolationLevel,
    Metric,
    RollupOptions,
    ScanOptions,
    TransactionOptions,
    VortexConflictError,
    VortexDB,
    VortexInvalidArgumentError,
    VortexLibraryNotFoundError,
    VortexNotFoundError,
    abi_version,
    version,
    version_tuple,
)
from vortexdb._ffi import load_library


def _require_native_lib_or_skip() -> None:
    try:
        load_library()
    except VortexLibraryNotFoundError as exc:
        if os.environ.get("VORTEXDB_LIB_PATH") or os.environ.get("CI"):
            raise
        raise unittest.SkipTest(f"Native vortexdb_c library not built locally: {exc}") from exc


class TestVortexDbPythonFfi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_native_lib_or_skip()

    def test_01_version_abi_and_error_diagnostics(self) -> None:
        self.assertEqual(abi_version(), 1)
        self.assertEqual(version(), "0.29.0")
        self.assertEqual(version_tuple(), (0, 29, 0))

        with VortexDB.open_in_memory() as db:
            with self.assertRaises(VortexNotFoundError):
                db.get(999, 12345)
            self.assertEqual(db.get(999, 12345, default=b"fallback"), b"fallback")
            self.assertFalse(db.exists(999, 12345))

    def test_02_binary_safe_crud_and_float64(self) -> None:
        with VortexDB.open_in_memory() as db:
            payload = b"\x00binary\x00payload\xff\xfe\x01"
            seq1 = db.put(10, 1000, payload)
            self.assertGreater(seq1, 0)
            self.assertTrue(db.exists(10, 1000))
            self.assertEqual(db.get(10, 1000), payload)

            seq2 = db.put(10, 1001, "utf8-telemetry-αβ")
            self.assertGreater(seq2, seq1)
            self.assertEqual(db.get(10, 1001).decode("utf-8"), "utf8-telemetry-αβ")

            db.put_f64(10, 2000, -123.456789)
            self.assertAlmostEqual(db.get_f64(10, 2000), -123.456789, places=9)

            db.delete(10, 1000)
            self.assertFalse(db.exists(10, 1000))
            with self.assertRaises(VortexNotFoundError):
                db.get(10, 1000)

    def test_03_bulk_ingest_and_streaming_scans(self) -> None:
        with VortexDB.open_in_memory() as db:
            points = [(1000 + i * 100, float(i * 2.5)) for i in range(20)]
            seq = db.ingest_points(42, points)
            self.assertGreater(seq, 0)

            with db.scan_series(42, 1000, 3000) as cursor:
                rows = list(cursor)
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows[0].timestamp, 1000)
            self.assertAlmostEqual(rows[0].as_float64(), 0.0)
            self.assertEqual(rows[-1].timestamp, 2900)
            self.assertAlmostEqual(rows[-1].as_float64(), 47.5)

            # Pagination: offset + limit
            paged = list(db.scan_series(42, 1000, 3000, ScanOptions(offset=5, limit=4)))
            self.assertEqual([r.timestamp for r in paged], [1500, 1600, 1700, 1800])

            # Cross-series scan
            db.put_f64(43, 1200, 99.0)
            all_rows = list(db.scan(42, 2800, 43, 1500))
            self.assertEqual([(r.series_id, r.timestamp) for r in all_rows], [(42, 2800), (42, 2900), (43, 1200)])

    def test_04_atomic_write_batch_lifecycle(self) -> None:
        with VortexDB.open_in_memory() as db:
            with db.write_batch() as batch:
                batch.put(1, 100, b"a").put_f64(1, 200, 7.5).put(2, 300, "c")
                self.assertEqual(len(batch), 3)
            self.assertEqual(db.get(1, 100), b"a")
            self.assertAlmostEqual(db.get_f64(1, 200), 7.5)
            self.assertEqual(db.get(2, 300), b"c")

            # Uncommitted batch on exception must not mutate database
            try:
                with db.write_batch() as batch:
                    batch.put(1, 999, b"should_not_exist")
                    raise ValueError("simulated failure")
            except ValueError:
                pass
            self.assertFalse(db.exists(1, 999))

    def test_05_tumbling_sliding_and_multi_series_rollups(self) -> None:
        with VortexDB.open_in_memory() as db:
            db.ingest_points(100, [(0, 10.0), (500, 20.0), (1000, 30.0), (1500, 50.0)])
            db.ingest_points(200, [(0, 100.0), (1000, 200.0)])

            tumbling = db.rollup_series(100, 0, 2000, RollupOptions(window_size=1000))
            self.assertEqual(len(tumbling), 2)
            self.assertEqual(tumbling[0].count, 2)
            self.assertAlmostEqual(tumbling[0].sum, 30.0)
            self.assertAlmostEqual(tumbling[0].avg, 15.0)
            self.assertAlmostEqual(tumbling[0].min, 10.0)
            self.assertAlmostEqual(tumbling[0].max, 20.0)

            self.assertEqual(tumbling[1].count, 2)
            self.assertAlmostEqual(tumbling[1].sum, 80.0)
            self.assertAlmostEqual(tumbling[1].avg, 40.0)

            # Multi-series rollup
            multi = db.rollup_multi_series([100, 200], 0, 2000, RollupOptions(window_size=1000))
            series_seen = {b.series_id for b in multi}
            self.assertEqual(series_seen, {100, 200})

    def test_06_hnsw_vectors_hybrid_search_and_explain(self) -> None:
        with VortexDB.open_in_memory(vector_dimensions=4, vector_metric=Metric.COSINE) as db:
            db.put_f64(7, 1000, 20.0)
            db.put_f64(7, 2000, 85.0)
            db.put_f64(7, 3000, 95.0)

            db.vector_insert(1, [1.0, 0.0, 0.0, 0.0], series_id=7, timestamp=1000, tag_bits=0b001)
            db.vector_insert(2, [0.98, 0.2, 0.0, 0.0], series_id=7, timestamp=2000, tag_bits=0b011)
            db.vector_upsert(3, [0.0, 1.0, 0.0, 0.0], series_id=7, timestamp=3000, tag_bits=0b011)

            fetched = db.vector_get(1)
            self.assertEqual(len(fetched), 4)
            self.assertAlmostEqual(fetched[0], 1.0, places=5)

            # Dimension mismatch error
            with self.assertRaises(VortexInvalidArgumentError):
                db.vector_insert(99, [1.0, 2.0], series_id=7, timestamp=4000)

            # Time-windowed + tag-filtered + metric-enriched hybrid search
            query = HybridQuery(
                query_vector=[1.0, 0.0, 0.0, 0.0],
                top_k=5,
                start_ts=1500,
                end_ts=3500,
                series_ids=[7],
                required_tag_mask=0b010,
                attach_metric_value=True,
                min_metric_value=50.0,
                strategy=HybridStrategy.AUTO,
                score_mode=HybridScoreMode.VECTOR_ONLY,
            )
            plan = db.hybrid_explain(query)
            self.assertGreater(len(plan), 10)

            res = db.hybrid_search(query)
            self.assertEqual(len(res.hits), 2)
            self.assertEqual(res.hits[0].vector_id, 2)
            self.assertAlmostEqual(res.hits[0].metric_value, 85.0, places=6)
            self.assertEqual(res.hits[1].vector_id, 3)

            db.vector_delete(3)
            res_after = db.hybrid_search(query)
            self.assertEqual([h.vector_id for h in res_after.hits], [2])

    def test_07_acid_mvcc_transactions_savepoints_conflicts_and_snapshots(self) -> None:
        with VortexDB.open_in_memory() as db:
            db.put_f64(5, 100, 10.0)

            # Snapshot pinned before concurrent update
            with db.snapshot() as snap:
                snap_seq = snap.sequence
                self.assertGreater(snap_seq, 0)

                # RYOW + nested savepoint rollback
                with db.transaction(TransactionOptions(isolation=IsolationLevel.SNAPSHOT)) as txn:
                    self.assertGreater(txn.txn_id, 0)
                    txn.put_f64(5, 100, 20.0)
                    self.assertAlmostEqual(txn.get_f64(5, 100), 20.0)

                    try:
                        with txn.savepoint("sp_bad"):
                            txn.put_f64(5, 100, 999.0)
                            self.assertAlmostEqual(txn.get_f64(5, 100), 999.0)
                            raise RuntimeError("trigger savepoint rollback")
                    except RuntimeError:
                        pass

                    # Value restored to pre-savepoint RYOW state
                    self.assertAlmostEqual(txn.get_f64(5, 100), 20.0)

                # Main DB sees committed 20.0; pinned snapshot still sees 10.0
                self.assertAlmostEqual(db.get_f64(5, 100), 20.0)
                self.assertAlmostEqual(snap.get_f64(5, 100), 10.0)

            # First-Committer-Wins write-write conflict under Snapshot Isolation
            t1 = db.transaction(TransactionOptions(isolation=IsolationLevel.SNAPSHOT))
            t2 = db.transaction(TransactionOptions(isolation=IsolationLevel.SNAPSHOT))
            try:
                t1.put_f64(5, 100, 30.0)
                t2.put_f64(5, 100, 40.0)
                t1.commit()
                with self.assertRaises(VortexConflictError):
                    t2.commit()
            finally:
                t1.close()
                t2.close()
            self.assertAlmostEqual(db.get_f64(5, 100), 30.0)

            # Pessimistic get_for_update
            with db.transaction(
                TransactionOptions(
                    isolation=IsolationLevel.SNAPSHOT,
                    concurrency=ConcurrencyMode.PESSIMISTIC,
                )
            ) as ptxn:
                raw = ptxn.get_for_update(5, 100)
                self.assertEqual(len(raw), 8)
                ptxn.put_f64(5, 100, 35.0)
            self.assertAlmostEqual(db.get_f64(5, 100), 35.0)

    def test_08_disk_persistence_reopen_maintenance_and_stats(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vortex_py_disk_") as tmpdir:
            db_dir = Path(tmpdir) / "store"
            with VortexDB.open_disk(
                db_dir,
                vector_dimensions=3,
                vector_metric=Metric.L2,
                sync_wal_on_commit=True,
            ) as db:
                db.ingest_points(1, [(10, 1.25), (20, 2.50), (30, 3.75)])
                db.vector_upsert(101, [0.1, 0.2, 0.3], series_id=1, timestamp=10)
                db.flush(wait=True)
                db.compact()
                db.checkpoint()

                st = db.stats()
                self.assertTrue(st.is_open)
                self.assertFalse(st.in_memory)
                self.assertTrue(st.vector_index_enabled)
                self.assertEqual(st.vector_count, 1)
                self.assertEqual(st.vector_dimensions, 3)

            # Reopen cleanly from disk and verify WAL/SSTable/HNSW durability
            with VortexDB(
                DatabaseOptions(
                    data_dir=str(db_dir),
                    in_memory=False,
                    create_if_missing=False,
                    enable_vector_index=True,
                    vector_dimensions=3,
                    vector_metric=Metric.L2,
                )
            ) as reopened:
                self.assertAlmostEqual(reopened.get_f64(1, 10), 1.25)
                self.assertAlmostEqual(reopened.get_f64(1, 30), 3.75)
                vec = reopened.vector_get(101)
                self.assertAlmostEqual(vec[0], 0.1, places=5)
                self.assertAlmostEqual(vec[2], 0.3, places=5)


if __name__ == "__main__":
    unittest.main()
