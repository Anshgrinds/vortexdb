"""Low-level zero-dependency ctypes bindings matching ``include/vortex/vortexdb.h``."""

from __future__ import annotations

import ctypes
from ctypes import (
    CDLL,
    POINTER,
    Structure,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
import os
from pathlib import Path
import sys
import threading
from typing import Optional

from .exceptions import StatusCode, VortexLibraryNotFoundError, exception_for_status

VORTEX_C_ABI_VERSION = 1

# ============================================================================
# C Struct Definitions (1:1 ABI Layout Match with include/vortex/vortexdb.h)
# ============================================================================


class VortexBytes(Structure):
    _fields_ = [
        ("data", POINTER(c_uint8)),
        ("length", c_size_t),
    ]


class VortexDatapoint(Structure):
    _fields_ = [
        ("timestamp", c_uint64),
        ("value", c_double),
    ]


class VortexScanEntryView(Structure):
    _fields_ = [
        ("series_id", c_uint64),
        ("timestamp", c_uint64),
        ("sequence", c_uint64),
        ("value", POINTER(c_uint8)),
        ("value_length", c_size_t),
        ("is_tombstone", c_uint8),
        ("reserved", c_uint8 * 7),
    ]


class VortexRollupBucket(Structure):
    _fields_ = [
        ("series_id", c_uint64),
        ("window_start", c_uint64),
        ("window_end", c_uint64),
        ("count", c_uint64),
        ("sum", c_double),
        ("avg", c_double),
        ("min", c_double),
        ("max", c_double),
        ("rate", c_double),
        ("first_timestamp", c_uint64),
        ("last_timestamp", c_uint64),
        ("first_value", c_double),
        ("last_value", c_double),
        ("has_rate", c_uint8),
        ("is_filled", c_uint8),
        ("reserved", c_uint8 * 6),
    ]


class VortexRollupResult(Structure):
    _fields_ = [
        ("buckets", POINTER(VortexRollupBucket)),
        ("count", c_size_t),
    ]


class VortexHybridHit(Structure):
    _fields_ = [
        ("vector_id", c_uint64),
        ("series_id", c_uint64),
        ("timestamp", c_uint64),
        ("tag_bits", c_uint64),
        ("vector_distance", c_float),
        ("reserved0", c_uint32),
        ("hybrid_score", c_double),
        ("metric_value", c_double),
        ("rollup_value", c_double),
        ("has_metric_value", c_uint8),
        ("has_rollup_value", c_uint8),
        ("reserved1", c_uint8 * 6),
    ]


class VortexHybridResult(Structure):
    _fields_ = [
        ("hits", POINTER(VortexHybridHit)),
        ("count", c_size_t),
        ("strategy_used", c_uint32),
        ("reserved", c_uint32),
        ("latency_us", c_double),
    ]


class VortexOptions(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("reserved0", c_uint32),
        ("data_dir", c_char_p),
        ("in_memory", c_uint8),
        ("create_if_missing", c_uint8),
        ("error_if_exists", c_uint8),
        ("flush_on_close", c_uint8),
        ("save_vectors_on_close", c_uint8),
        ("enable_wal", c_uint8),
        ("sync_wal_on_commit", c_uint8),
        ("enable_background_compaction", c_uint8),
        ("memtable_bytes", c_size_t),
        ("block_cache_bytes", c_size_t),
        ("block_cache_shards", c_size_t),
        ("block_cache_policy", c_uint32),
        ("compaction_strategy", c_uint32),
        ("l0_compaction_trigger", c_size_t),
        ("compaction_rate_limit_bps", c_uint64),
        ("default_isolation", c_uint32),
        ("default_concurrency", c_uint32),
        ("lock_timeout_ms", c_uint64),
        ("enable_deadlock_detection", c_uint8),
        ("enable_vector_index", c_uint8),
        ("reserved1", c_uint8 * 6),
        ("vector_dimensions", c_uint32),
        ("vector_metric", c_uint32),
        ("vector_precision", c_uint32),
        ("hnsw_max_m", c_uint32),
        ("hnsw_ef_construction", c_uint32),
        ("hnsw_default_ef_search", c_uint32),
        ("hnsw_seed", c_uint64),
    ]


class VortexScanOptions(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("reserved0", c_uint32),
        ("snapshot_sequence", c_uint64),
        ("offset", c_size_t),
        ("limit", c_size_t),
        ("start_inclusive", c_uint8),
        ("end_inclusive", c_uint8),
        ("fill_cache", c_uint8),
        ("include_tombstones", c_uint8),
        ("verify_checksums", c_uint8),
        ("reserved1", c_uint8 * 3),
    ]


class VortexRollupOptions(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("reserved0", c_uint32),
        ("window_size", c_uint64),
        ("slide_interval", c_uint64),
        ("alignment_offset", c_uint64),
        ("rate_unit_ns", c_double),
        ("rate_mode", c_uint32),
        ("fill_policy", c_uint32),
        ("value_encoding", c_uint32),
        ("reserved1", c_uint32),
        ("snapshot_sequence", c_uint64),
        ("max_buckets", c_size_t),
        ("align_to_range_start", c_uint8),
        ("require_full_window", c_uint8),
        ("start_inclusive", c_uint8),
        ("end_inclusive", c_uint8),
        ("reserved2", c_uint8 * 4),
    ]


class VortexTxnOptions(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("isolation", c_uint32),
        ("concurrency", c_uint32),
        ("read_only", c_uint8),
        ("sync_wal", c_uint8),
        ("has_sync_wal_override", c_uint8),
        ("reserved0", c_uint8),
        ("lock_timeout_ms", c_uint64),
    ]


class VortexHybridQuery(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("dimensions", c_uint32),
        ("query_vector", POINTER(c_float)),
        ("top_k", c_size_t),
        ("override_metric", c_uint8),
        ("reserved0", c_uint8 * 3),
        ("metric", c_uint32),
        ("max_distance", c_float),
        ("has_max_distance", c_uint8),
        ("has_time_window", c_uint8),
        ("start_inclusive", c_uint8),
        ("end_inclusive", c_uint8),
        ("start_ts", c_uint64),
        ("end_ts", c_uint64),
        ("series_ids", POINTER(c_uint64)),
        ("series_id_count", c_size_t),
        ("required_tag_mask", c_uint64),
        ("excluded_tag_mask", c_uint64),
        ("enable_metric_filter", c_uint8),
        ("attach_metric_value", c_uint8),
        ("has_min_metric", c_uint8),
        ("has_max_metric", c_uint8),
        ("metric_encoding", c_uint32),
        ("min_metric_value", c_double),
        ("max_metric_value", c_double),
        ("strategy", c_uint32),
        ("score_mode", c_uint32),
        ("ef_search", c_uint32),
        ("ef_upper", c_uint32),
        ("temporal_weight", c_double),
        ("decay_half_life", c_double),
        ("metric_weight", c_double),
        ("rrf_k", c_double),
        ("prefer_higher_metric", c_uint8),
        ("allow_exact_fallback", c_uint8),
        ("reserved1", c_uint8 * 6),
        ("snapshot_sequence", c_uint64),
    ]


class VortexDbStats(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("is_open", c_uint8),
        ("in_memory", c_uint8),
        ("vector_index_enabled", c_uint8),
        ("reserved0", c_uint8),
        ("published_sequence", c_uint64),
        ("active_memtable_entries", c_uint64),
        ("active_memtable_bytes", c_uint64),
        ("lsm_total_sstables", c_uint64),
        ("lsm_total_bytes", c_uint64),
        ("vector_count", c_uint64),
        ("vector_dimensions", c_uint32),
        ("reserved1", c_uint32),
        ("block_cache_hits", c_uint64),
        ("block_cache_misses", c_uint64),
        ("block_cache_usage_bytes", c_uint64),
        ("compactions_completed", c_uint64),
        ("point_queries", c_uint64),
        ("range_scans", c_uint64),
        ("rollup_queries", c_uint64),
        ("hybrid_queries", c_uint64),
        ("txns_committed", c_uint64),
        ("txns_rolled_back", c_uint64),
        ("txns_aborted", c_uint64),
        ("active_transactions", c_uint64),
        ("active_snapshots", c_uint64),
    ]


# ============================================================================
# Shared Library Resolution & Signature Binding
# ============================================================================

_LIB_LOCK = threading.Lock()
_CACHED_LIB: Optional[CDLL] = None
_CACHED_LIB_PATH: Optional[str] = None


def _platform_library_names() -> tuple[str, ...]:
    if sys.platform.startswith("win"):
        return ("vortexdb_c.dll", "libvortexdb_c.dll", "vortexdb.dll")
    if sys.platform == "darwin":
        return ("libvortexdb_c.dylib", "libvortexdb.dylib")
    return ("libvortexdb_c.so", "libvortexdb_c.so.1", "libvortexdb.so")


def discover_library_candidates(explicit_path: Optional[str | os.PathLike[str]] = None) -> list[Path]:
    """Return ordered candidate filesystem paths for the native VortexDB C shared library."""
    candidates: list[Path] = []

    if explicit_path is not None:
        candidates.append(Path(explicit_path))

    env_path = os.environ.get("VORTEXDB_LIB_PATH")
    if env_path:
        candidates.append(Path(env_path))

    names = _platform_library_names()
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent

    search_dirs = [
        pkg_dir,
        pkg_dir / "lib",
        repo_root / "build" / "Release",
        repo_root / "build" / "Debug",
        repo_root / "build",
        repo_root / "bin",
        Path.cwd() / "build" / "Release",
        Path.cwd() / "build" / "Debug",
        Path.cwd() / "build",
        Path.cwd() / "bin",
    ]

    for directory in search_dirs:
        for name in names:
            candidates.append(directory / name)

    # Preserve order while deduplicating
    unique: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _bind_signatures(lib: CDLL) -> None:
    """Attach strict ``argtypes`` and ``restype`` to every exported C11 symbol."""

    def bind(name: str, argtypes: list, restype) -> None:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype

    # 1. Version, diagnostics & memory
    bind("vortex_version_string", [], c_char_p)
    bind("vortex_version_numbers", [POINTER(c_int32), POINTER(c_int32), POINTER(c_int32)], None)
    bind("vortex_abi_version", [], c_uint32)
    bind("vortex_status_name", [c_int32], c_char_p)
    bind("vortex_last_error_message", [], c_char_p)
    bind("vortex_clear_last_error", [], None)
    bind("vortex_bytes_free", [POINTER(VortexBytes)], None)
    bind("vortex_string_free", [c_void_p], None)
    bind("vortex_rollup_result_free", [POINTER(VortexRollupResult)], None)
    bind("vortex_hybrid_result_free", [POINTER(VortexHybridResult)], None)

    # 2. Lifecycle & maintenance
    bind("vortex_options_default", [POINTER(VortexOptions)], None)
    bind("vortex_open", [POINTER(VortexOptions), POINTER(c_void_p)], c_int32)
    bind("vortex_close", [c_void_p], c_int32)
    bind("vortex_flush", [c_void_p, c_uint8], c_int32)
    bind("vortex_compact", [c_void_p], c_int32)
    bind("vortex_checkpoint", [c_void_p], c_int32)
    bind("vortex_published_sequence", [c_void_p], c_uint64)
    bind("vortex_get_stats", [c_void_p, POINTER(VortexDbStats)], c_int32)

    # 3. Time-series KV CRUD & bulk ingest
    bind("vortex_put", [c_void_p, c_uint64, c_uint64, POINTER(c_uint8), c_size_t, c_uint8, POINTER(c_uint64)], c_int32)
    bind("vortex_put_f64", [c_void_p, c_uint64, c_uint64, c_double, c_uint8, POINTER(c_uint64)], c_int32)
    bind("vortex_get", [c_void_p, c_uint64, c_uint64, POINTER(VortexBytes)], c_int32)
    bind("vortex_get_f64", [c_void_p, c_uint64, c_uint64, POINTER(c_double)], c_int32)
    bind("vortex_exists", [c_void_p, c_uint64, c_uint64, POINTER(c_uint8)], c_int32)
    bind("vortex_delete", [c_void_p, c_uint64, c_uint64, c_uint8, POINTER(c_uint64)], c_int32)
    bind("vortex_ingest_points", [c_void_p, c_uint64, POINTER(VortexDatapoint), c_size_t, c_uint8, POINTER(c_uint64)], c_int32)

    # 4. Write batches
    bind("vortex_write_batch_create", [], c_void_p)
    bind("vortex_write_batch_destroy", [c_void_p], None)
    bind("vortex_write_batch_clear", [c_void_p], None)
    bind("vortex_write_batch_count", [c_void_p], c_size_t)
    bind("vortex_write_batch_put", [c_void_p, c_uint64, c_uint64, POINTER(c_uint8), c_size_t], c_int32)
    bind("vortex_write_batch_put_f64", [c_void_p, c_uint64, c_uint64, c_double], c_int32)
    bind("vortex_write_batch_delete", [c_void_p, c_uint64, c_uint64], c_int32)
    bind("vortex_write_batch_commit", [c_void_p, c_void_p, c_uint8, POINTER(c_uint64)], c_int32)

    # 5. Streaming range scan cursors
    bind("vortex_scan_options_default", [POINTER(VortexScanOptions)], None)
    bind("vortex_scan_open", [c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, POINTER(VortexScanOptions), POINTER(c_void_p)], c_int32)
    bind("vortex_scan_series_open", [c_void_p, c_uint64, c_uint64, c_uint64, POINTER(VortexScanOptions), POINTER(c_void_p)], c_int32)
    bind("vortex_scan_iter_valid", [c_void_p], c_uint8)
    bind("vortex_scan_iter_next", [c_void_p], None)
    bind("vortex_scan_iter_status", [c_void_p], c_int32)
    bind("vortex_scan_iter_entry", [c_void_p, POINTER(VortexScanEntryView)], c_int32)
    bind("vortex_scan_iter_destroy", [c_void_p], None)

    # 6. Rollup aggregations
    bind("vortex_rollup_options_default", [POINTER(VortexRollupOptions)], None)
    bind("vortex_rollup_series", [c_void_p, c_uint64, c_uint64, c_uint64, POINTER(VortexRollupOptions), POINTER(VortexRollupResult)], c_int32)
    bind("vortex_rollup_multi_series", [c_void_p, POINTER(c_uint64), c_size_t, c_uint64, c_uint64, POINTER(VortexRollupOptions), POINTER(VortexRollupResult)], c_int32)

    # 7. Vector index & hybrid search
    bind("vortex_vector_insert", [c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, POINTER(c_float), c_uint32], c_int32)
    bind("vortex_vector_upsert", [c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, POINTER(c_float), c_uint32], c_int32)
    bind("vortex_vector_delete", [c_void_p, c_uint64], c_int32)
    bind("vortex_vector_get", [c_void_p, c_uint64, POINTER(c_float), c_uint32, POINTER(c_uint32)], c_int32)
    bind("vortex_hybrid_query_default", [POINTER(VortexHybridQuery)], None)
    bind("vortex_hybrid_search", [c_void_p, POINTER(VortexHybridQuery), POINTER(VortexHybridResult)], c_int32)
    bind("vortex_hybrid_explain", [c_void_p, POINTER(VortexHybridQuery), POINTER(c_void_p)], c_int32)

    # 8. ACID MVCC transactions & snapshots
    bind("vortex_txn_options_default", [POINTER(VortexTxnOptions)], None)
    bind("vortex_txn_begin", [c_void_p, POINTER(VortexTxnOptions), POINTER(c_void_p)], c_int32)
    bind("vortex_txn_put", [c_void_p, c_uint64, c_uint64, POINTER(c_uint8), c_size_t], c_int32)
    bind("vortex_txn_put_f64", [c_void_p, c_uint64, c_uint64, c_double], c_int32)
    bind("vortex_txn_delete", [c_void_p, c_uint64, c_uint64], c_int32)
    bind("vortex_txn_get", [c_void_p, c_uint64, c_uint64, POINTER(VortexBytes)], c_int32)
    bind("vortex_txn_get_f64", [c_void_p, c_uint64, c_uint64, POINTER(c_double)], c_int32)
    bind("vortex_txn_get_for_update", [c_void_p, c_uint64, c_uint64, POINTER(VortexBytes)], c_int32)
    bind("vortex_txn_savepoint", [c_void_p, c_char_p], c_int32)
    bind("vortex_txn_rollback_to_savepoint", [c_void_p, c_char_p], c_int32)
    bind("vortex_txn_release_savepoint", [c_void_p, c_char_p], c_int32)
    bind("vortex_txn_commit", [c_void_p, POINTER(c_uint64)], c_int32)
    bind("vortex_txn_rollback", [c_void_p], c_int32)
    bind("vortex_txn_id", [c_void_p], c_uint64)
    bind("vortex_txn_start_sequence", [c_void_p], c_uint64)
    bind("vortex_txn_destroy", [c_void_p], None)
    bind("vortex_snapshot_acquire", [c_void_p, POINTER(c_void_p)], c_int32)
    bind("vortex_snapshot_sequence", [c_void_p], c_uint64)
    bind("vortex_snapshot_get", [c_void_p, c_uint64, c_uint64, POINTER(VortexBytes)], c_int32)
    bind("vortex_snapshot_get_f64", [c_void_p, c_uint64, c_uint64, POINTER(c_double)], c_int32)
    bind("vortex_snapshot_destroy", [c_void_p], None)


def load_library(explicit_path: Optional[str | os.PathLike[str]] = None) -> CDLL:
    """Load and cache the native VortexDB C shared library with ABI verification."""
    global _CACHED_LIB, _CACHED_LIB_PATH

    requested = str(Path(explicit_path)) if explicit_path is not None else None
    with _LIB_LOCK:
        if _CACHED_LIB is not None and (requested is None or requested == _CACHED_LIB_PATH):
            return _CACHED_LIB

        errors: list[str] = []
        loaded: Optional[CDLL] = None
        loaded_path: Optional[str] = None

        for candidate in discover_library_candidates(explicit_path):
            if candidate.is_file():
                try:
                    loaded = ctypes.CDLL(str(candidate))
                    loaded_path = str(candidate)
                    break
                except OSError as exc:
                    errors.append(f"{candidate}: {exc}")

        if loaded is None and explicit_path is None:
            for name in _platform_library_names():
                try:
                    loaded = ctypes.CDLL(name)
                    loaded_path = name
                    break
                except OSError as exc:
                    errors.append(f"{name}: {exc}")

        if loaded is None:
            hint = (
                "Could not locate the VortexDB native shared library (vortexdb_c). "
                "Build target 'vortexdb_shared' via CMake or set VORTEXDB_LIB_PATH. "
                f"Tried: {'; '.join(errors[:6])}"
            )
            raise VortexLibraryNotFoundError(hint)

        _bind_signatures(loaded)
        abi = int(loaded.vortex_abi_version())
        if abi != VORTEX_C_ABI_VERSION:
            raise VortexLibraryNotFoundError(
                f"Incompatible VortexDB C ABI version: expected {VORTEX_C_ABI_VERSION}, got {abi}"
            )

        _CACHED_LIB = loaded
        _CACHED_LIB_PATH = loaded_path
        return loaded


def check_status(lib: CDLL, status: int) -> None:
    """Raise a typed ``VortexError`` if ``status != VORTEX_OK``."""
    if status == StatusCode.OK:
        return
    raw_msg = lib.vortex_last_error_message()
    msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else ""
    raise exception_for_status(status, msg)


def to_byte_buffer(payload: bytes | bytearray | memoryview | str) -> tuple[ctypes.Array, int]:
    """Convert Python bytes/str into a contiguous ``c_uint8`` array and exact byte length."""
    if isinstance(payload, str):
        raw = payload.encode("utf-8")
    elif isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
    elif isinstance(payload, memoryview):
        raw = payload.tobytes()
    else:
        raise TypeError(f"Expected bytes or str payload, got {type(payload).__name__}")

    length = len(raw)
    if length == 0:
        return (c_uint8 * 1)(0), 0
    buf = (c_uint8 * length).from_buffer_copy(raw)
    return buf, length


def extract_and_free_bytes(lib: CDLL, raw_bytes: VortexBytes) -> bytes:
    """Copy a C-owned ``vortex_bytes_t`` into Python ``bytes`` and release C heap memory."""
    try:
        if raw_bytes.length == 0 or not raw_bytes.data:
            return b""
        return ctypes.string_at(raw_bytes.data, raw_bytes.length)
    finally:
        lib.vortex_bytes_free(ctypes.byref(raw_bytes))
