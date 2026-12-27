"""High-level Pythonic client, RAII context managers, and streaming cursors for VortexDB."""

from __future__ import annotations

import ctypes
from ctypes import (
    CDLL,
    POINTER,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
import os
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

from ._ffi import (
    VortexBytes,
    VortexDatapoint,
    VortexDbStats,
    VortexHybridQuery,
    VortexHybridResult,
    VortexOptions,
    VortexRollupOptions,
    VortexRollupResult,
    VortexScanEntryView,
    VortexScanOptions,
    VortexTxnOptions,
    check_status,
    extract_and_free_bytes,
    load_library,
    to_byte_buffer,
)
from .exceptions import StatusCode, VortexError, VortexNotFoundError
from .types import (
    DatabaseOptions,
    DatabaseStats,
    HybridHit,
    HybridQuery,
    HybridResult,
    HybridStrategy,
    Metric,
    RollupBucket,
    RollupOptions,
    ScanEntry,
    ScanOptions,
    TransactionOptions,
    VectorPrecision,
)


def _as_bool_byte(value: bool) -> int:
    return 1 if value else 0


def _ensure_handle(handle: Optional[int], kind: str) -> c_void_p:
    if not handle:
        raise RuntimeError(f"VortexDB {kind} handle is already closed or destroyed")
    return c_void_p(handle)


def _build_c_scan_options(lib: CDLL, options: Optional[ScanOptions]) -> VortexScanOptions:
    c_opts = VortexScanOptions()
    lib.vortex_scan_options_default(byref(c_opts))
    if options is not None:
        c_opts.snapshot_sequence = int(options.snapshot_sequence)
        c_opts.offset = int(options.offset)
        c_opts.limit = int(options.limit)
        c_opts.start_inclusive = _as_bool_byte(options.start_inclusive)
        c_opts.end_inclusive = _as_bool_byte(options.end_inclusive)
        c_opts.fill_cache = _as_bool_byte(options.fill_cache)
        c_opts.include_tombstones = _as_bool_byte(options.include_tombstones)
        c_opts.verify_checksums = _as_bool_byte(options.verify_checksums)
    return c_opts


def _build_c_rollup_options(lib: CDLL, options: RollupOptions) -> VortexRollupOptions:
    c_opts = VortexRollupOptions()
    lib.vortex_rollup_options_default(byref(c_opts))
    c_opts.window_size = int(options.window_size)
    c_opts.slide_interval = int(options.slide_interval)
    c_opts.alignment_offset = int(options.alignment_offset)
    c_opts.rate_unit_ns = float(options.rate_unit_ns)
    c_opts.rate_mode = int(options.rate_mode)
    c_opts.fill_policy = int(options.fill_policy)
    c_opts.value_encoding = int(options.value_encoding)
    c_opts.snapshot_sequence = int(options.snapshot_sequence)
    c_opts.max_buckets = int(options.max_buckets)
    c_opts.align_to_range_start = _as_bool_byte(options.align_to_range_start)
    c_opts.require_full_window = _as_bool_byte(options.require_full_window)
    c_opts.start_inclusive = _as_bool_byte(options.start_inclusive)
    c_opts.end_inclusive = _as_bool_byte(options.end_inclusive)
    return c_opts


def _build_c_hybrid_query(
    lib: CDLL,
    query: HybridQuery,
) -> tuple[VortexHybridQuery, ctypes.Array, Optional[ctypes.Array]]:
    """Populate a ``VortexHybridQuery`` and return backing arrays to keep alive during call."""
    c_query = VortexHybridQuery()
    lib.vortex_hybrid_query_default(byref(c_query))

    vec_list = [float(v) for v in query.query_vector]
    dims = len(vec_list)
    vec_arr = (c_float * max(dims, 1))(*vec_list) if dims > 0 else (c_float * 1)(0.0)

    c_query.dimensions = dims
    c_query.query_vector = ctypes.cast(vec_arr, POINTER(c_float)) if dims > 0 else None
    c_query.top_k = int(query.top_k)

    if query.metric is not None:
        c_query.override_metric = 1
        c_query.metric = int(query.metric)

    if query.max_distance is not None:
        c_query.has_max_distance = 1
        c_query.max_distance = float(query.max_distance)

    if query.start_ts is not None or query.end_ts is not None:
        c_query.has_time_window = 1
        c_query.start_ts = int(query.start_ts if query.start_ts is not None else 0)
        c_query.end_ts = int(query.end_ts if query.end_ts is not None else ((1 << 64) - 1))
        c_query.start_inclusive = _as_bool_byte(query.start_inclusive)
        c_query.end_inclusive = _as_bool_byte(query.end_inclusive)

    series_arr: Optional[ctypes.Array] = None
    if query.series_ids:
        s_list = [int(s) for s in query.series_ids]
        series_arr = (c_uint64 * len(s_list))(*s_list)
        c_query.series_ids = ctypes.cast(series_arr, POINTER(c_uint64))
        c_query.series_id_count = len(s_list)

    c_query.required_tag_mask = int(query.required_tag_mask)
    c_query.excluded_tag_mask = int(query.excluded_tag_mask)

    c_query.enable_metric_filter = _as_bool_byte(
        query.enable_metric_filter
        or query.min_metric_value is not None
        or query.max_metric_value is not None
    )
    c_query.attach_metric_value = _as_bool_byte(query.attach_metric_value)
    c_query.metric_encoding = int(query.metric_encoding)
    if query.min_metric_value is not None:
        c_query.has_min_metric = 1
        c_query.min_metric_value = float(query.min_metric_value)
    if query.max_metric_value is not None:
        c_query.has_max_metric = 1
        c_query.max_metric_value = float(query.max_metric_value)

    c_query.strategy = int(query.strategy)
    c_query.score_mode = int(query.score_mode)
    c_query.ef_search = int(query.ef_search)
    c_query.ef_upper = int(query.ef_upper)
    c_query.temporal_weight = float(query.temporal_weight)
    c_query.decay_half_life = float(query.decay_half_life)
    c_query.metric_weight = float(query.metric_weight)
    c_query.rrf_k = float(query.rrf_k)
    c_query.prefer_higher_metric = _as_bool_byte(query.prefer_higher_metric)
    c_query.allow_exact_fallback = _as_bool_byte(query.allow_exact_fallback)
    c_query.snapshot_sequence = int(query.snapshot_sequence)

    return c_query, vec_arr, series_arr


def _convert_rollup_result(lib: CDLL, raw: VortexRollupResult) -> list[RollupBucket]:
    try:
        buckets: list[RollupBucket] = []
        for idx in range(raw.count):
            b = raw.buckets[idx]
            buckets.append(
                RollupBucket(
                    series_id=int(b.series_id),
                    window_start=int(b.window_start),
                    window_end=int(b.window_end),
                    count=int(b.count),
                    sum=float(b.sum),
                    avg=float(b.avg),
                    min=float(b.min),
                    max=float(b.max),
                    rate=float(b.rate),
                    first_timestamp=int(b.first_timestamp),
                    last_timestamp=int(b.last_timestamp),
                    first_value=float(b.first_value),
                    last_value=float(b.last_value),
                    has_rate=bool(b.has_rate),
                    is_filled=bool(b.is_filled),
                )
            )
        return buckets
    finally:
        lib.vortex_rollup_result_free(byref(raw))


# ============================================================================
# Streaming Range Scan Cursor
# ============================================================================


class ScanIterator:
    """Streaming Python iterator backed by a native ``vortex_scan_iter_t`` cursor."""

    def __init__(self, lib: CDLL, handle: int) -> None:
        self._lib = lib
        self._handle: Optional[int] = handle

    def __enter__(self) -> ScanIterator:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def __iter__(self) -> Iterator[ScanEntry]:
        return self

    def __next__(self) -> ScanEntry:
        if not self._handle:
            raise StopIteration
        ptr = c_void_p(self._handle)
        if not self._lib.vortex_scan_iter_valid(ptr):
            status = int(self._lib.vortex_scan_iter_status(ptr))
            self.close()
            if status not in (StatusCode.OK, StatusCode.END_OF_ITERATION):
                check_status(self._lib, status)
            raise StopIteration

        view = VortexScanEntryView()
        st = int(self._lib.vortex_scan_iter_entry(ptr, byref(view)))
        check_status(self._lib, st)

        payload = (
            ctypes.string_at(view.value, view.value_length)
            if (view.value and view.value_length > 0)
            else b""
        )
        entry = ScanEntry(
            series_id=int(view.series_id),
            timestamp=int(view.timestamp),
            sequence=int(view.sequence),
            value=payload,
            is_tombstone=bool(view.is_tombstone),
        )
        self._lib.vortex_scan_iter_next(ptr)
        return entry

    def close(self) -> None:
        handle = self._handle
        if handle:
            self._handle = None
            self._lib.vortex_scan_iter_destroy(c_void_p(handle))


# ============================================================================
# Atomic Write Batch
# ============================================================================


class WriteBatch:
    """Atomic multi-key write batch supporting context-manager auto-commit."""

    def __init__(
        self,
        db: VortexDB,
        *,
        auto_commit: bool = False,
        sync_wal: bool = False,
    ) -> None:
        self._db = db
        self._lib = db._lib
        raw_ptr = self._lib.vortex_write_batch_create()
        if not raw_ptr:
            raise MemoryError("Failed to allocate native vortex_write_batch_t")
        self._handle: Optional[int] = int(raw_ptr)
        self._auto_commit = auto_commit
        self._sync_wal = sync_wal
        self.commit_sequence: Optional[int] = None

    def __enter__(self) -> WriteBatch:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None and self._auto_commit and self._handle and len(self) > 0:
                self.commit(sync_wal=self._sync_wal)
        finally:
            self.close()

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.vortex_write_batch_count(c_void_p(self._handle)))

    def put(
        self,
        series_id: int,
        timestamp: int,
        value: bytes | bytearray | memoryview | str,
    ) -> WriteBatch:
        ptr = _ensure_handle(self._handle, "WriteBatch")
        buf, length = to_byte_buffer(value)
        st = int(
            self._lib.vortex_write_batch_put(
                ptr,
                int(series_id),
                int(timestamp),
                ctypes.cast(buf, POINTER(c_uint8)),
                length,
            )
        )
        check_status(self._lib, st)
        return self

    def put_f64(self, series_id: int, timestamp: int, value: float) -> WriteBatch:
        ptr = _ensure_handle(self._handle, "WriteBatch")
        st = int(
            self._lib.vortex_write_batch_put_f64(
                ptr, int(series_id), int(timestamp), float(value)
            )
        )
        check_status(self._lib, st)
        return self

    def delete(self, series_id: int, timestamp: int) -> WriteBatch:
        ptr = _ensure_handle(self._handle, "WriteBatch")
        st = int(self._lib.vortex_write_batch_delete(ptr, int(series_id), int(timestamp)))
        check_status(self._lib, st)
        return self

    def clear(self) -> None:
        ptr = _ensure_handle(self._handle, "WriteBatch")
        self._lib.vortex_write_batch_clear(ptr)

    def commit(self, *, sync_wal: Optional[bool] = None) -> int:
        batch_ptr = _ensure_handle(self._handle, "WriteBatch")
        db_ptr = _ensure_handle(self._db._handle, "VortexDB")
        effective_sync = self._sync_wal if sync_wal is None else sync_wal
        out_seq = c_uint64(0)
        st = int(
            self._lib.vortex_write_batch_commit(
                db_ptr, batch_ptr, _as_bool_byte(effective_sync), byref(out_seq)
            )
        )
        check_status(self._lib, st)
        self.commit_sequence = int(out_seq.value)
        return self.commit_sequence

    def close(self) -> None:
        handle = self._handle
        if handle:
            self._handle = None
            self._lib.vortex_write_batch_destroy(c_void_p(handle))


# ============================================================================
# ACID MVCC Transactions, Nested Savepoints & Snapshots
# ============================================================================


class Savepoint:
    """Scoped MVCC savepoint context manager (auto-releases on success, rolls back on error)."""

    def __init__(self, txn: Transaction, name: str) -> None:
        self._txn = txn
        self.name = name
        self._active = False

    def __enter__(self) -> Savepoint:
        self._txn.set_savepoint(self.name)
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._active:
            return
        self._active = False
        if exc_type is None:
            self._txn.release_savepoint(self.name)
        else:
            self._txn.rollback_to_savepoint(self.name)


class Transaction:
    """ACID MVCC transaction handle with RYOW reads, savepoints, and RAII auto-rollback."""

    def __init__(self, lib: CDLL, handle: int) -> None:
        self._lib = lib
        self._handle: Optional[int] = handle
        self._finalized = False
        self.commit_sequence: Optional[int] = None

    def __enter__(self) -> Transaction:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if not self._finalized and self._handle:
                if exc_type is None:
                    self.commit()
                else:
                    try:
                        self.rollback()
                    except VortexError:
                        pass
        finally:
            self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def txn_id(self) -> int:
        ptr = _ensure_handle(self._handle, "Transaction")
        return int(self._lib.vortex_txn_id(ptr))

    @property
    def start_sequence(self) -> int:
        ptr = _ensure_handle(self._handle, "Transaction")
        return int(self._lib.vortex_txn_start_sequence(ptr))

    def put(
        self,
        series_id: int,
        timestamp: int,
        value: bytes | bytearray | memoryview | str,
    ) -> None:
        ptr = _ensure_handle(self._handle, "Transaction")
        buf, length = to_byte_buffer(value)
        st = int(
            self._lib.vortex_txn_put(
                ptr,
                int(series_id),
                int(timestamp),
                ctypes.cast(buf, POINTER(c_uint8)),
                length,
            )
        )
        check_status(self._lib, st)

    def put_f64(self, series_id: int, timestamp: int, value: float) -> None:
        ptr = _ensure_handle(self._handle, "Transaction")
        st = int(self._lib.vortex_txn_put_f64(ptr, int(series_id), int(timestamp), float(value)))
        check_status(self._lib, st)

    def delete(self, series_id: int, timestamp: int) -> None:
        ptr = _ensure_handle(self._handle, "Transaction")
        st = int(self._lib.vortex_txn_delete(ptr, int(series_id), int(timestamp)))
        check_status(self._lib, st)

    def get(self, series_id: int, timestamp: int, *, default: Optional[bytes] = None) -> Optional[bytes]:
        ptr = _ensure_handle(self._handle, "Transaction")
        raw = VortexBytes()
        st = int(self._lib.vortex_txn_get(ptr, int(series_id), int(timestamp), byref(raw)))
        if st == StatusCode.NOT_FOUND:
            if default is not None:
                return default
            raise VortexNotFoundError(st, f"Key ({series_id}, {timestamp}) not found")
        check_status(self._lib, st)
        return extract_and_free_bytes(self._lib, raw)

    def get_f64(self, series_id: int, timestamp: int) -> float:
        ptr = _ensure_handle(self._handle, "Transaction")
        out = c_double(0.0)
        st = int(self._lib.vortex_txn_get_f64(ptr, int(series_id), int(timestamp), byref(out)))
        check_status(self._lib, st)
        return float(out.value)

    def get_for_update(self, series_id: int, timestamp: int) -> bytes:
        """Acquire a pessimistic exclusive write lock on ``(series_id, timestamp)`` and read."""
        ptr = _ensure_handle(self._handle, "Transaction")
        raw = VortexBytes()
        st = int(
            self._lib.vortex_txn_get_for_update(ptr, int(series_id), int(timestamp), byref(raw))
        )
        check_status(self._lib, st)
        return extract_and_free_bytes(self._lib, raw)

    def set_savepoint(self, name: str) -> None:
        ptr = _ensure_handle(self._handle, "Transaction")
        st = int(self._lib.vortex_txn_savepoint(ptr, name.encode("utf-8")))
        check_status(self._lib, st)

    def rollback_to_savepoint(self, name: str) -> None:
        ptr = _ensure_handle(self._handle, "Transaction")
        st = int(self._lib.vortex_txn_rollback_to_savepoint(ptr, name.encode("utf-8")))
        check_status(self._lib, st)

    def release_savepoint(self, name: str) -> None:
        ptr = _ensure_handle(self._handle, "Transaction")
        st = int(self._lib.vortex_txn_release_savepoint(ptr, name.encode("utf-8")))
        check_status(self._lib, st)

    def savepoint(self, name: str) -> Savepoint:
        """Return a context manager for a named nested savepoint."""
        return Savepoint(self, name)

    def commit(self) -> int:
        ptr = _ensure_handle(self._handle, "Transaction")
        out_seq = c_uint64(0)
        st = int(self._lib.vortex_txn_commit(ptr, byref(out_seq)))
        self._finalized = True
        check_status(self._lib, st)
        self.commit_sequence = int(out_seq.value)
        return self.commit_sequence

    def rollback(self) -> None:
        ptr = _ensure_handle(self._handle, "Transaction")
        st = int(self._lib.vortex_txn_rollback(ptr))
        self._finalized = True
        check_status(self._lib, st)

    def close(self) -> None:
        handle = self._handle
        if handle:
            self._handle = None
            self._lib.vortex_txn_destroy(c_void_p(handle))


class Snapshot:
    """Pinned read-only MVCC snapshot protecting historical versions from compaction GC."""

    def __init__(self, lib: CDLL, handle: int) -> None:
        self._lib = lib
        self._handle: Optional[int] = handle

    def __enter__(self) -> Snapshot:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def sequence(self) -> int:
        ptr = _ensure_handle(self._handle, "Snapshot")
        return int(self._lib.vortex_snapshot_sequence(ptr))

    def get(self, series_id: int, timestamp: int) -> bytes:
        ptr = _ensure_handle(self._handle, "Snapshot")
        raw = VortexBytes()
        st = int(self._lib.vortex_snapshot_get(ptr, int(series_id), int(timestamp), byref(raw)))
        check_status(self._lib, st)
        return extract_and_free_bytes(self._lib, raw)

    def get_f64(self, series_id: int, timestamp: int) -> float:
        ptr = _ensure_handle(self._handle, "Snapshot")
        out = c_double(0.0)
        st = int(
            self._lib.vortex_snapshot_get_f64(ptr, int(series_id), int(timestamp), byref(out))
        )
        check_status(self._lib, st)
        return float(out.value)

    def close(self) -> None:
        handle = self._handle
        if handle:
            self._handle = None
            self._lib.vortex_snapshot_destroy(c_void_p(handle))


# ============================================================================
# Embedded VortexDB Facade
# ============================================================================


class VortexDB:
    """Embedded Time-Series & High-Dimensional Vector Search Engine (Python C-FFI)."""

    def __init__(
        self,
        options: Optional[DatabaseOptions] = None,
        *,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        self._lib = load_library(lib_path)
        opts = options or DatabaseOptions()

        c_opts = VortexOptions()
        self._lib.vortex_options_default(byref(c_opts))

        dir_bytes: Optional[bytes] = None
        if opts.data_dir is not None:
            dir_bytes = str(Path(opts.data_dir)).encode("utf-8")
            c_opts.data_dir = dir_bytes
        c_opts.in_memory = _as_bool_byte(opts.in_memory)

        if opts.create_if_missing is not None:
            c_opts.create_if_missing = _as_bool_byte(opts.create_if_missing)
        if opts.error_if_exists is not None:
            c_opts.error_if_exists = _as_bool_byte(opts.error_if_exists)
        if opts.flush_on_close is not None:
            c_opts.flush_on_close = _as_bool_byte(opts.flush_on_close)
        if opts.save_vectors_on_close is not None:
            c_opts.save_vectors_on_close = _as_bool_byte(opts.save_vectors_on_close)
        if opts.enable_wal is not None:
            c_opts.enable_wal = _as_bool_byte(opts.enable_wal)
        if opts.sync_wal_on_commit is not None:
            c_opts.sync_wal_on_commit = _as_bool_byte(opts.sync_wal_on_commit)
        if opts.enable_background_compaction is not None:
            c_opts.enable_background_compaction = _as_bool_byte(opts.enable_background_compaction)

        if opts.memtable_bytes is not None:
            c_opts.memtable_bytes = int(opts.memtable_bytes)
        if opts.block_cache_bytes is not None:
            c_opts.block_cache_bytes = int(opts.block_cache_bytes)
        if opts.block_cache_shards is not None:
            c_opts.block_cache_shards = int(opts.block_cache_shards)
        if opts.block_cache_policy is not None:
            c_opts.block_cache_policy = int(opts.block_cache_policy)
        if opts.compaction_strategy is not None:
            c_opts.compaction_strategy = int(opts.compaction_strategy)
        if opts.l0_compaction_trigger is not None:
            c_opts.l0_compaction_trigger = int(opts.l0_compaction_trigger)
        if opts.compaction_rate_limit_bps is not None:
            c_opts.compaction_rate_limit_bps = int(opts.compaction_rate_limit_bps)

        if opts.default_isolation is not None:
            c_opts.default_isolation = int(opts.default_isolation)
        if opts.default_concurrency is not None:
            c_opts.default_concurrency = int(opts.default_concurrency)
        if opts.lock_timeout_ms is not None:
            c_opts.lock_timeout_ms = int(opts.lock_timeout_ms)
        if opts.enable_deadlock_detection is not None:
            c_opts.enable_deadlock_detection = _as_bool_byte(opts.enable_deadlock_detection)

        enable_vec = opts.enable_vector_index or opts.vector_dimensions > 0
        c_opts.enable_vector_index = _as_bool_byte(enable_vec)
        if enable_vec:
            c_opts.vector_dimensions = int(opts.vector_dimensions)
            c_opts.vector_metric = int(opts.vector_metric)
            c_opts.vector_precision = int(opts.vector_precision)
        if opts.hnsw_max_m is not None:
            c_opts.hnsw_max_m = int(opts.hnsw_max_m)
        if opts.hnsw_ef_construction is not None:
            c_opts.hnsw_ef_construction = int(opts.hnsw_ef_construction)
        if opts.hnsw_default_ef_search is not None:
            c_opts.hnsw_default_ef_search = int(opts.hnsw_default_ef_search)
        if opts.hnsw_seed is not None:
            c_opts.hnsw_seed = int(opts.hnsw_seed)

        out_db = c_void_p(None)
        st = int(self._lib.vortex_open(byref(c_opts), byref(out_db)))
        # Keep dir_bytes alive across vortex_open
        _ = dir_bytes
        check_status(self._lib, st)
        self._handle: Optional[int] = int(out_db.value) if out_db.value else None

    @classmethod
    def open_in_memory(
        cls,
        *,
        vector_dimensions: int = 0,
        vector_metric: Metric = Metric.L2,
        vector_precision: VectorPrecision = VectorPrecision.FP32,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> VortexDB:
        return cls(
            DatabaseOptions(
                in_memory=True,
                enable_vector_index=vector_dimensions > 0,
                vector_dimensions=vector_dimensions,
                vector_metric=vector_metric,
                vector_precision=vector_precision,
            ),
            lib_path=lib_path,
        )

    @classmethod
    def open_disk(
        cls,
        data_dir: str | os.PathLike[str],
        *,
        vector_dimensions: int = 0,
        vector_metric: Metric = Metric.L2,
        vector_precision: VectorPrecision = VectorPrecision.FP32,
        sync_wal_on_commit: bool = False,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> VortexDB:
        return cls(
            DatabaseOptions(
                data_dir=str(data_dir),
                in_memory=False,
                create_if_missing=True,
                enable_wal=True,
                sync_wal_on_commit=sync_wal_on_commit,
                enable_vector_index=vector_dimensions > 0,
                vector_dimensions=vector_dimensions,
                vector_metric=vector_metric,
                vector_precision=vector_precision,
            ),
            lib_path=lib_path,
        )

    def __enter__(self) -> VortexDB:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def is_open(self) -> bool:
        return self._handle is not None

    def close(self) -> None:
        handle = self._handle
        if handle:
            self._handle = None
            st = int(self._lib.vortex_close(c_void_p(handle)))
            check_status(self._lib, st)

    # ---- Maintenance & Telemetry ----

    def flush(self, *, wait: bool = True) -> None:
        ptr = _ensure_handle(self._handle, "VortexDB")
        st = int(self._lib.vortex_flush(ptr, _as_bool_byte(wait)))
        check_status(self._lib, st)

    def compact(self) -> None:
        ptr = _ensure_handle(self._handle, "VortexDB")
        st = int(self._lib.vortex_compact(ptr))
        check_status(self._lib, st)

    def checkpoint(self) -> None:
        ptr = _ensure_handle(self._handle, "VortexDB")
        st = int(self._lib.vortex_checkpoint(ptr))
        check_status(self._lib, st)

    @property
    def published_sequence(self) -> int:
        ptr = _ensure_handle(self._handle, "VortexDB")
        return int(self._lib.vortex_published_sequence(ptr))

    def stats(self) -> DatabaseStats:
        ptr = _ensure_handle(self._handle, "VortexDB")
        c_stats = VortexDbStats()
        c_stats.struct_size = ctypes.sizeof(VortexDbStats)
        st = int(self._lib.vortex_get_stats(ptr, byref(c_stats)))
        check_status(self._lib, st)
        return DatabaseStats(
            is_open=bool(c_stats.is_open),
            in_memory=bool(c_stats.in_memory),
            vector_index_enabled=bool(c_stats.vector_index_enabled),
            published_sequence=int(c_stats.published_sequence),
            active_memtable_entries=int(c_stats.active_memtable_entries),
            active_memtable_bytes=int(c_stats.active_memtable_bytes),
            lsm_total_sstables=int(c_stats.lsm_total_sstables),
            lsm_total_bytes=int(c_stats.lsm_total_bytes),
            vector_count=int(c_stats.vector_count),
            vector_dimensions=int(c_stats.vector_dimensions),
            block_cache_hits=int(c_stats.block_cache_hits),
            block_cache_misses=int(c_stats.block_cache_misses),
            block_cache_usage_bytes=int(c_stats.block_cache_usage_bytes),
            compactions_completed=int(c_stats.compactions_completed),
            point_queries=int(c_stats.point_queries),
            range_scans=int(c_stats.range_scans),
            rollup_queries=int(c_stats.rollup_queries),
            hybrid_queries=int(c_stats.hybrid_queries),
            txns_committed=int(c_stats.txns_committed),
            txns_rolled_back=int(c_stats.txns_rolled_back),
            txns_aborted=int(c_stats.txns_aborted),
            active_transactions=int(c_stats.active_transactions),
            active_snapshots=int(c_stats.active_snapshots),
        )

    # ---- KV & Time-Series CRUD ----

    def put(
        self,
        series_id: int,
        timestamp: int,
        value: bytes | bytearray | memoryview | str,
        *,
        sync_wal: bool = False,
    ) -> int:
        ptr = _ensure_handle(self._handle, "VortexDB")
        buf, length = to_byte_buffer(value)
        out_seq = c_uint64(0)
        st = int(
            self._lib.vortex_put(
                ptr,
                int(series_id),
                int(timestamp),
                ctypes.cast(buf, POINTER(c_uint8)),
                length,
                _as_bool_byte(sync_wal),
                byref(out_seq),
            )
        )
        check_status(self._lib, st)
        return int(out_seq.value)

    def put_f64(
        self,
        series_id: int,
        timestamp: int,
        value: float,
        *,
        sync_wal: bool = False,
    ) -> int:
        ptr = _ensure_handle(self._handle, "VortexDB")
        out_seq = c_uint64(0)
        st = int(
            self._lib.vortex_put_f64(
                ptr,
                int(series_id),
                int(timestamp),
                float(value),
                _as_bool_byte(sync_wal),
                byref(out_seq),
            )
        )
        check_status(self._lib, st)
        return int(out_seq.value)

    def get(
        self,
        series_id: int,
        timestamp: int,
        *,
        default: Optional[bytes] = None,
    ) -> Optional[bytes]:
        ptr = _ensure_handle(self._handle, "VortexDB")
        raw = VortexBytes()
        st = int(self._lib.vortex_get(ptr, int(series_id), int(timestamp), byref(raw)))
        if st == StatusCode.NOT_FOUND:
            if default is not None:
                return default
            raise VortexNotFoundError(st, f"Key ({series_id}, {timestamp}) not found")
        check_status(self._lib, st)
        return extract_and_free_bytes(self._lib, raw)

    def get_f64(self, series_id: int, timestamp: int) -> float:
        ptr = _ensure_handle(self._handle, "VortexDB")
        out = c_double(0.0)
        st = int(self._lib.vortex_get_f64(ptr, int(series_id), int(timestamp), byref(out)))
        check_status(self._lib, st)
        return float(out.value)

    def exists(self, series_id: int, timestamp: int) -> bool:
        ptr = _ensure_handle(self._handle, "VortexDB")
        flag = c_uint8(0)
        st = int(self._lib.vortex_exists(ptr, int(series_id), int(timestamp), byref(flag)))
        check_status(self._lib, st)
        return bool(flag.value)

    def delete(
        self,
        series_id: int,
        timestamp: int,
        *,
        sync_wal: bool = False,
    ) -> int:
        ptr = _ensure_handle(self._handle, "VortexDB")
        out_seq = c_uint64(0)
        st = int(
            self._lib.vortex_delete(
                ptr,
                int(series_id),
                int(timestamp),
                _as_bool_byte(sync_wal),
                byref(out_seq),
            )
        )
        check_status(self._lib, st)
        return int(out_seq.value)

    def ingest_points(
        self,
        series_id: int,
        points: Iterable[tuple[int, float]],
        *,
        sync_wal: bool = False,
    ) -> int:
        """Bulk-ingest ``(timestamp, float64_value)`` datapoints atomically."""
        ptr = _ensure_handle(self._handle, "VortexDB")
        pts = [(int(ts), float(val)) for ts, val in points]
        if not pts:
            return self.published_sequence
        arr = (VortexDatapoint * len(pts))(*(VortexDatapoint(ts, val) for ts, val in pts))
        out_seq = c_uint64(0)
        st = int(
            self._lib.vortex_ingest_points(
                ptr,
                int(series_id),
                arr,
                len(pts),
                _as_bool_byte(sync_wal),
                byref(out_seq),
            )
        )
        check_status(self._lib, st)
        return int(out_seq.value)

    def write_batch(self, *, auto_commit: bool = True, sync_wal: bool = False) -> WriteBatch:
        """Create an atomic ``WriteBatch`` (auto-commits when used in a ``with`` block)."""
        return WriteBatch(self, auto_commit=auto_commit, sync_wal=sync_wal)

    # ---- Range Scans ----

    def scan(
        self,
        start_series: int,
        start_ts: int,
        end_series: int,
        end_ts: int,
        options: Optional[ScanOptions] = None,
    ) -> ScanIterator:
        ptr = _ensure_handle(self._handle, "VortexDB")
        c_opts = _build_c_scan_options(self._lib, options)
        out_iter = c_void_p(None)
        st = int(
            self._lib.vortex_scan_open(
                ptr,
                int(start_series),
                int(start_ts),
                int(end_series),
                int(end_ts),
                byref(c_opts),
                byref(out_iter),
            )
        )
        check_status(self._lib, st)
        return ScanIterator(self._lib, int(out_iter.value))

    def scan_series(
        self,
        series_id: int,
        start_ts: int,
        end_ts: int,
        options: Optional[ScanOptions] = None,
    ) -> ScanIterator:
        ptr = _ensure_handle(self._handle, "VortexDB")
        c_opts = _build_c_scan_options(self._lib, options)
        out_iter = c_void_p(None)
        st = int(
            self._lib.vortex_scan_series_open(
                ptr,
                int(series_id),
                int(start_ts),
                int(end_ts),
                byref(c_opts),
                byref(out_iter),
            )
        )
        check_status(self._lib, st)
        return ScanIterator(self._lib, int(out_iter.value))

    # ---- Rollup Aggregations ----

    def rollup_series(
        self,
        series_id: int,
        start_ts: int,
        end_ts: int,
        options: RollupOptions,
    ) -> list[RollupBucket]:
        ptr = _ensure_handle(self._handle, "VortexDB")
        c_opts = _build_c_rollup_options(self._lib, options)
        raw = VortexRollupResult()
        st = int(
            self._lib.vortex_rollup_series(
                ptr,
                int(series_id),
                int(start_ts),
                int(end_ts),
                byref(c_opts),
                byref(raw),
            )
        )
        check_status(self._lib, st)
        return _convert_rollup_result(self._lib, raw)

    def rollup_multi_series(
        self,
        series_ids: Sequence[int],
        start_ts: int,
        end_ts: int,
        options: RollupOptions,
    ) -> list[RollupBucket]:
        ptr = _ensure_handle(self._handle, "VortexDB")
        s_list = [int(s) for s in series_ids]
        if not s_list:
            return []
        s_arr = (c_uint64 * len(s_list))(*s_list)
        c_opts = _build_c_rollup_options(self._lib, options)
        raw = VortexRollupResult()
        st = int(
            self._lib.vortex_rollup_multi_series(
                ptr,
                s_arr,
                len(s_list),
                int(start_ts),
                int(end_ts),
                byref(c_opts),
                byref(raw),
            )
        )
        check_status(self._lib, st)
        return _convert_rollup_result(self._lib, raw)

    # ---- Vector Index & Hybrid Search ----

    def vector_insert(
        self,
        vector_id: int,
        values: Sequence[float],
        *,
        series_id: int = 0,
        timestamp: int = 0,
        tag_bits: int = 0,
    ) -> None:
        ptr = _ensure_handle(self._handle, "VortexDB")
        v_list = [float(v) for v in values]
        dims = len(v_list)
        arr = (c_float * max(dims, 1))(*v_list) if dims > 0 else (c_float * 1)(0.0)
        st = int(
            self._lib.vortex_vector_insert(
                ptr,
                int(vector_id),
                int(series_id),
                int(timestamp),
                int(tag_bits),
                ctypes.cast(arr, POINTER(c_float)) if dims > 0 else None,
                dims,
            )
        )
        check_status(self._lib, st)

    def vector_upsert(
        self,
        vector_id: int,
        values: Sequence[float],
        *,
        series_id: int = 0,
        timestamp: int = 0,
        tag_bits: int = 0,
    ) -> None:
        ptr = _ensure_handle(self._handle, "VortexDB")
        v_list = [float(v) for v in values]
        dims = len(v_list)
        arr = (c_float * max(dims, 1))(*v_list) if dims > 0 else (c_float * 1)(0.0)
        st = int(
            self._lib.vortex_vector_upsert(
                ptr,
                int(vector_id),
                int(series_id),
                int(timestamp),
                int(tag_bits),
                ctypes.cast(arr, POINTER(c_float)) if dims > 0 else None,
                dims,
            )
        )
        check_status(self._lib, st)

    def vector_delete(self, vector_id: int) -> None:
        ptr = _ensure_handle(self._handle, "VortexDB")
        st = int(self._lib.vortex_vector_delete(ptr, int(vector_id)))
        check_status(self._lib, st)

    def vector_get(self, vector_id: int) -> list[float]:
        ptr = _ensure_handle(self._handle, "VortexDB")
        dims_hint = self.stats().vector_dimensions
        cap = max(dims_hint, 1)
        out_buf = (c_float * cap)()
        out_dims = c_uint32(0)
        st = int(self._lib.vortex_vector_get(ptr, int(vector_id), out_buf, cap, byref(out_dims)))
        if st == StatusCode.INVALID_ARGUMENT and out_dims.value > cap:
            cap = int(out_dims.value)
            out_buf = (c_float * cap)()
            st = int(
                self._lib.vortex_vector_get(ptr, int(vector_id), out_buf, cap, byref(out_dims))
            )
        check_status(self._lib, st)
        return [float(out_buf[i]) for i in range(out_dims.value)]

    def hybrid_search(self, query: HybridQuery) -> HybridResult:
        ptr = _ensure_handle(self._handle, "VortexDB")
        c_query, vec_arr, series_arr = _build_c_hybrid_query(self._lib, query)
        raw = VortexHybridResult()
        st = int(self._lib.vortex_hybrid_search(ptr, byref(c_query), byref(raw)))
        _ = (vec_arr, series_arr)
        check_status(self._lib, st)
        try:
            hits: list[HybridHit] = []
            for idx in range(raw.count):
                h = raw.hits[idx]
                hits.append(
                    HybridHit(
                        vector_id=int(h.vector_id),
                        series_id=int(h.series_id),
                        timestamp=int(h.timestamp),
                        tag_bits=int(h.tag_bits),
                        vector_distance=float(h.vector_distance),
                        hybrid_score=float(h.hybrid_score),
                        metric_value=float(h.metric_value) if h.has_metric_value else None,
                        rollup_value=float(h.rollup_value) if h.has_rollup_value else None,
                    )
                )
            return HybridResult(
                hits=tuple(hits),
                strategy_used=HybridStrategy(int(raw.strategy_used)),
                latency_us=float(raw.latency_us),
            )
        finally:
            self._lib.vortex_hybrid_result_free(byref(raw))

    def hybrid_explain(self, query: HybridQuery) -> str:
        ptr = _ensure_handle(self._handle, "VortexDB")
        c_query, vec_arr, series_arr = _build_c_hybrid_query(self._lib, query)
        out_str = c_void_p(None)
        st = int(self._lib.vortex_hybrid_explain(ptr, byref(c_query), byref(out_str)))
        _ = (vec_arr, series_arr)
        check_status(self._lib, st)
        try:
            if not out_str.value:
                return ""
            raw_bytes = ctypes.cast(out_str, c_char_p).value
            return raw_bytes.decode("utf-8", errors="replace") if raw_bytes else ""
        finally:
            if out_str.value:
                self._lib.vortex_string_free(out_str)

    # ---- ACID MVCC Transactions & Snapshots ----

    def transaction(self, options: Optional[TransactionOptions] = None) -> Transaction:
        ptr = _ensure_handle(self._handle, "VortexDB")
        c_opts = VortexTxnOptions()
        self._lib.vortex_txn_options_default(byref(c_opts))
        if options is not None:
            c_opts.isolation = int(options.isolation)
            c_opts.concurrency = int(options.concurrency)
            c_opts.read_only = _as_bool_byte(options.read_only)
            if options.sync_wal is not None:
                c_opts.has_sync_wal_override = 1
                c_opts.sync_wal = _as_bool_byte(options.sync_wal)
            c_opts.lock_timeout_ms = int(options.lock_timeout_ms)

        out_txn = c_void_p(None)
        st = int(self._lib.vortex_txn_begin(ptr, byref(c_opts), byref(out_txn)))
        check_status(self._lib, st)
        return Transaction(self._lib, int(out_txn.value))

    def snapshot(self) -> Snapshot:
        ptr = _ensure_handle(self._handle, "VortexDB")
        out_snap = c_void_p(None)
        st = int(self._lib.vortex_snapshot_acquire(ptr, byref(out_snap)))
        check_status(self._lib, st)
        return Snapshot(self._lib, int(out_snap.value))


# ============================================================================
# Library Introspection Helpers
# ============================================================================


def version(lib_path: Optional[str | os.PathLike[str]] = None) -> str:
    """Return the semantic version string of the loaded native VortexDB library."""
    lib = load_library(lib_path)
    raw = lib.vortex_version_string()
    return raw.decode("utf-8") if raw else ""


def version_tuple(lib_path: Optional[str | os.PathLike[str]] = None) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` of the loaded native VortexDB library."""
    lib = load_library(lib_path)
    major = c_int32(0)
    minor = c_int32(0)
    patch = c_int32(0)
    lib.vortex_version_numbers(byref(major), byref(minor), byref(patch))
    return (int(major.value), int(minor.value), int(patch.value))


def abi_version(lib_path: Optional[str | os.PathLike[str]] = None) -> int:
    """Return the binary C ABI compatibility version of the loaded native library."""
    lib = load_library(lib_path)
    return int(lib.vortex_abi_version())
