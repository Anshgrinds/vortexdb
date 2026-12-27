# VortexDB Python C-FFI API Reference (`vortexdb-py`)

> **Package:** `vortexdb-py` (`v0.29.0`) · **Runtime Dependencies:** `0` (Python 3.9+ stdlib `ctypes` only) · **C ABI:** `VORTEX_C_ABI_VERSION = 1`

`vortexdb-py` binds directly to the VortexDB shared C11 library (`vortexdb_c.dll` / `libvortexdb_c.so` / `libvortexdb_c.dylib`) with zero external dependencies, deterministic RAII cleanup via Python context managers, and typed exceptions mapped 1:1 from `vortex_status_t`.

---

## 1. Library Resolution & Introspection

`vortexdb` resolves the native shared library in the following precedence order:

1. Explicit `lib_path` argument passed to `VortexDB(...)`, `VortexDB.open_in_memory(...)`, or `VortexDB.open_disk(...)`.
2. Environment variable `VORTEXDB_LIB_PATH`.
3. Package-local directory (`vortexdb/`, `vortexdb/lib/`).
4. Repository / working-directory build outputs (`build/Release/`, `build/Debug/`, `build/`, `bin/`).
5. OS dynamic linker search path (`PATH` / `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`).

### Module Helpers

| Function | Signature | Description |
| :--- | :--- | :--- |
| `version` | `version(lib_path=None) -> str` | Semantic version string of loaded native library (e.g., `"0.29.0"`). |
| `version_tuple` | `version_tuple(lib_path=None) -> tuple[int, int, int]` | Numeric `(major, minor, patch)` version tuple. |
| `abi_version` | `abi_version(lib_path=None) -> int` | Binary C ABI version (`1`). Verified automatically on load. |

---

## 2. Database Lifecycle (`VortexDB`)

### Constructors

- `VortexDB(options: DatabaseOptions | None = None, *, lib_path=None)`
- `VortexDB.open_in_memory(*, vector_dimensions=0, vector_metric=Metric.L2, vector_precision=VectorPrecision.FP32, lib_path=None) -> VortexDB`
- `VortexDB.open_disk(data_dir, *, vector_dimensions=0, vector_metric=Metric.L2, vector_precision=VectorPrecision.FP32, sync_wal_on_commit=False, lib_path=None) -> VortexDB`

`VortexDB` implements `__enter__` / `__exit__` and guarantees native handle cleanup via `close()`.

### Key `DatabaseOptions` Fields

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `data_dir` | `str \| None` | `None` | UTF-8 directory path for WAL, SSTables, and HNSW persistence. |
| `in_memory` | `bool` | `True` | Ephemeral in-memory mode when `True`; persistent storage when `False`. |
| `enable_wal` | `bool \| None` | Engine default | Enables CRC32-C Write-Ahead-Log durability. |
| `sync_wal_on_commit` | `bool \| None` | Engine default | Calls `FlushFileBuffers` / `fsync` on commit. |
| `memtable_bytes` | `int \| None` | Engine default | SkipList MemTable flush threshold in bytes. |
| `block_cache_bytes` | `int \| None` | Engine default | SSTable LRU/2Q block cache memory budget. |
| `block_cache_policy` | `EvictionPolicy \| None` | `TWO_Q` | `EvictionPolicy.LRU` or `EvictionPolicy.TWO_Q`. |
| `compaction_strategy` | `CompactionStrategy \| None` | `LEVELLED` | `LEVELLED` or `SIZE_TIERED`. |
| `default_isolation` | `IsolationLevel \| None` | `SNAPSHOT` | `READ_COMMITTED`, `SNAPSHOT`, or `SERIALIZABLE`. |
| `enable_vector_index` | `bool` | `False` | Enables HNSW + TemporalIndex hybrid vector engine (auto-enabled when `vector_dimensions > 0`). |
| `vector_dimensions` | `int` | `0` | Fixed embedding vector dimension $D$. |
| `vector_metric` | `Metric` | `Metric.L2` | `Metric.L2`, `Metric.COSINE`, or `Metric.DOT_PRODUCT`. |
| `vector_precision` | `VectorPrecision` | `VectorPrecision.FP32` | `FP32` or half-precision `FP16`. |

### Maintenance & Telemetry

- `db.flush(wait: bool = True) -> None` — Freezes active MemTable and flushes to L0 SSTable.
- `db.compact() -> None` — Runs full LSM compaction across SSTable levels.
- `db.checkpoint() -> None` — Flushes LSM tables and atomically checkpoints HNSW vector indexes and metadata manifests.
- `db.published_sequence -> int` — Latest globally visible MVCC commit sequence number.
- `db.stats() -> DatabaseStats` — Returns an immutable snapshot of MemTable, LSM, block cache, vector index, query, and transaction counters.

---

## 3. Time-Series KV CRUD & Bulk Telemetry

| Method | Signature | Behavior |
| :--- | :--- | :--- |
| `put` | `put(series_id, timestamp, value: bytes \| str, *, sync_wal=False) -> int` | Binary-safe insert (preserves embedded NUL bytes). Returns commit sequence. |
| `put_f64` | `put_f64(series_id, timestamp, value: float, *, sync_wal=False) -> int` | Stores IEEE-754 little-endian `float64`. Returns commit sequence. |
| `get` | `get(series_id, timestamp, *, default=None) -> bytes \| None` | Returns raw bytes; raises `VortexNotFoundError` unless `default` is supplied. |
| `get_f64` | `get_f64(series_id, timestamp) -> float` | Decodes 8-byte `float64` value. |
| `exists` | `exists(series_id, timestamp) -> bool` | Point existence check without copying payload bytes. |
| `delete` | `delete(series_id, timestamp, *, sync_wal=False) -> int` | Writes an MVCC tombstone marker. Returns commit sequence. |
| `ingest_points` | `ingest_points(series_id, points: Iterable[tuple[int, float]], *, sync_wal=False) -> int` | Atomically ingests a batch of `(timestamp, value)` datapoints. |

### Atomic `WriteBatch`

```python
with db.write_batch(sync_wal=True) as batch:
    batch.put(1, 1000, b"payload").put_f64(1, 2000, 42.5).delete(1, 500)
```

If an exception escapes the `with` block, the native batch handle is destroyed without committing.

---

## 4. Streaming Range Scans (`ScanIterator`)

- `db.scan(start_series, start_ts, end_series, end_ts, options: ScanOptions | None = None) -> ScanIterator`
- `db.scan_series(series_id, start_ts, end_ts, options: ScanOptions | None = None) -> ScanIterator`

Each yielded `ScanEntry` contains `series_id`, `timestamp`, `sequence`, `value: bytes`, `is_tombstone: bool`, and a helper `entry.as_float64() -> float`. Always prefer `with db.scan_series(...) as cursor:` to release the native cursor immediately on early break.

---

## 5. Time-Series Rollups & Downsampling

- `db.rollup_series(series_id, start_ts, end_ts, options: RollupOptions) -> list[RollupBucket]`
- `db.rollup_multi_series(series_ids, start_ts, end_ts, options: RollupOptions) -> list[RollupBucket]`

Configure tumbling windows (`slide_interval=0`) or sliding windows (`0 < slide_interval < window_size`), fill policies (`FillPolicy.SKIP`, `ZERO`, `NAN`, `CARRY_FORWARD`), and rate calculation modes (`RateMode.LINEAR_SLOPE`, `COUNTER_RESET_AWARE`). Every `RollupBucket` exposes `count`, `sum`, `avg`, `min`, `max`, `rate`, `has_rate`, `first_timestamp`, `last_timestamp`, `first_value`, `last_value`, and `is_filled`.

---

## 6. Vector Indexing & Hybrid Time-Series + Vector Search

- `db.vector_insert(vector_id, values, *, series_id=0, timestamp=0, tag_bits=0)`
- `db.vector_upsert(vector_id, values, *, series_id=0, timestamp=0, tag_bits=0)`
- `db.vector_delete(vector_id)`
- `db.vector_get(vector_id) -> list[float]`
- `db.hybrid_search(query: HybridQuery) -> HybridResult`
- `db.hybrid_explain(query: HybridQuery) -> str`

`HybridQuery` combines k-NN similarity (`query_vector`, `top_k`, `metric`, `max_distance`) with temporal windows (`start_ts`, `end_ts`), series allowlists (`series_ids`), 64-bit tag bitmasks (`required_tag_mask`, `excluded_tag_mask`), LSM metric value filtering/enrichment (`attach_metric_value`, `min_metric_value`, `max_metric_value`), Cost-Based Optimizer strategy overrides (`HybridStrategy.AUTO`, `PRE_FILTER_EXACT`, `FILTERED_HNSW`, `POST_FILTER_HNSW`, `FILTERED_IVF_PQ`, `TS_DRIVEN_JOIN`), and multi-signal score fusion (`HybridScoreMode.VECTOR_ONLY`, `TEMPORAL_DECAY`, `METRIC_WEIGHT`, `RRF`).

---

## 7. ACID MVCC Transactions, Nested Savepoints & Snapshots

### `Transaction`

```python
with db.transaction(TransactionOptions(isolation=IsolationLevel.SNAPSHOT)) as txn:
    txn.put_f64(1, 100, 25.0)
    with txn.savepoint("step_2"):
        txn.put_f64(1, 200, 30.0)
```

- **Auto-commit / Auto-rollback:** Commits automatically on clean exit from `with`; rolls back automatically on exception.
- **Methods:** `put`, `put_f64`, `delete`, `get`, `get_f64`, `get_for_update`, `set_savepoint`, `rollback_to_savepoint`, `release_savepoint`, `savepoint(name)`, `commit`, `rollback`, `close`.
- **Conflict Semantics:** First-Committer-Wins and Serializable Snapshot Isolation write-skew conflicts raise `VortexConflictError`; lock acquisition timeouts raise `VortexTimeoutError`; deadlock victims raise `VortexAbortedError`.

### `Snapshot`

```python
with db.snapshot() as snap:
    val = snap.get_f64(1, 100)
```

Acquires an explicit read-only MVCC sequence watermark that prevents background compaction from garbage-collecting older versions until `snap.close()`.

---

## 8. Exception Hierarchy

Every non-zero `vortex_status_t` is translated into a specific exception carrying `.status` (`StatusCode`) and `.detail` (from thread-local `vortex_last_error_message()`):

- `VortexError` (base)
  - `VortexNotFoundError` (also inherits `KeyError`)
  - `VortexAlreadyExistsError`
  - `VortexInvalidArgumentError` (also inherits `ValueError`)
  - `VortexCorruptionError`
  - `VortexIOError` (also inherits `OSError`)
  - `VortexOutOfMemoryError` (also inherits `MemoryError`)
  - `VortexNotSupportedError` (also inherits `NotImplementedError`)
  - `VortexConflictError`
  - `VortexAbortedError`
  - `VortexTimeoutError` (also inherits `TimeoutError`)
- `VortexLibraryNotFoundError` (raised when `vortexdb_c` cannot be located or ABI mismatches)
