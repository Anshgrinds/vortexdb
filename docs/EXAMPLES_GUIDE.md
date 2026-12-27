# VortexDB Examples & Architecture Guide

Practical end-to-end recipes for deploying VortexDB across **Python (`vortexdb-py`)**, **C++20 embedded**, **remote `vortexd` daemons**, and **disaster-recovery workflows**.

---

## 1. Runnable Python Examples (`python/examples/`)

Build the shared C-ABI library once from the repo root:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target vortexdb_shared --parallel
```

Then run any example directly:

```bash
# Linux / macOS
PYTHONPATH=python python python/examples/01_telemetry_and_rollups.py
PYTHONPATH=python python python/examples/02_hybrid_vector_search.py
PYTHONPATH=python python python/examples/03_acid_mvcc_transactions.py

# Windows PowerShell
$env:PYTHONPATH="python"
python python\examples\01_telemetry_and_rollups.py
python python\examples\02_hybrid_vector_search.py
python python\examples\03_acid_mvcc_transactions.py
```

---

## 2. Cookbook 1: Edge Robotics Telemetry & Sub-Second Rollups

Use `ingest_points()` for batched sensor bursts (IMU, LiDAR health, motor current) and `rollup_series()` to compute downsampled tumbling or sliding windows without loading raw samples into Python lists:

- **Storage footprint:** Monotonic timestamps and slowly varying IEEE-754 floats compress 90%+ in Gorilla blocks.
- **Streaming scans:** Use `with db.scan_series(series_id, start, end, ScanOptions(limit=100)) as cursor:` so memory usage stays $O(1)$ regardless of series length.
- **Durability:** Set `sync_wal_on_commit=True` for critical state transitions, or batch-commit high-frequency telemetry and invoke `db.checkpoint()` periodically.

See [python/examples/01_telemetry_and_rollups.py](../python/examples/01_telemetry_and_rollups.py).

---

## 3. Cookbook 2: Temporal-Window + Metric-Filtered HNSW Semantic Search

VortexDB pairs every embedding vector (`vector_id`, `values`) with `(series_id, timestamp, tag_bits)`. The Cost-Based Optimizer (`HybridQueryPlanner`) inspects window cardinality via `TemporalIndex` and chooses the fastest execution plan automatically:

- **Tight time windows (< 5% selectivity):** Routes to `PRE_FILTER_EXACT` (zero graph traversal overhead, exact SIMD distance).
- **Moderate selectivity:** Routes to `FILTERED_HNSW` with warm in-window entry seeding.
- **Broad windows:** Routes to `POST_FILTER_HNSW` with adaptive oversampling and automatic starvation fallback.
- **Inspecting plans:** Call `db.hybrid_explain(query)` in Python (or `EXPLAIN` in `vortex-cli`) to inspect estimated selectivity, cost breakdown, and chosen strategy before executing.

See [python/examples/02_hybrid_vector_search.py](../python/examples/02_hybrid_vector_search.py).

---

## 4. Cookbook 3: ACID MVCC Transactions & Pinned Snapshots

- **Snapshot Isolation (Default):** Optimistic First-Committer-Wins prevents lost updates with zero reader blocking. Wrap writes in `with db.transaction() as txn:` and catch `VortexConflictError` for clean retry loops.
- **Nested Savepoints:** Use `with txn.savepoint("step_name"):` for speculative multi-step calibration or validation logic that rolls back cleanly without aborting outer work.
- **Consistent Reporting:** Acquire `with db.snapshot() as snap:` before running multi-series reads so concurrent writers and background compactions never skew point-in-time reads.
- **Pessimistic Row Locks:** Set `ConcurrencyMode.PESSIMISTIC` and call `txn.get_for_update(series_id, ts)` when contention is high and serialized updates are preferred over optimistic retries.

See [python/examples/03_acid_mvcc_transactions.py](../python/examples/03_acid_mvcc_transactions.py).

---

## 5. Cookbook 4: Embedded vs. Network Daemon (`vortexd` + `vortex-cli`)

| Deployment Mode | Best For | Entry Point |
| :--- | :--- | :--- |
| **Embedded C++20 / C11** | Ultra-low-latency robotics, edge devices, zero network hops | `VortexDBBuilder` / `vortex_open()` |
| **Embedded Python (`vortexdb-py`)** | ML pipelines, notebooks, offline data science, edge Python agents | `VortexDB.open_disk()` |
| **Async Server (`vortexd`)** | Multi-process microservices, shared telemetry hub over TCP / IPC | `./build/vortexd --data-dir ./db --port 7420` |
| **Interactive CLI (`vortex-cli`)** | Live inspection, CSV/NDJSON bulk ingestion, ad-hoc `EXPLAIN` | `./build/vortex-cli --connect 127.0.0.1:7420` |

---

## 6. Cookbook 5: Post-Crash Verification & Recovery

Before opening a database directory after an unclean shutdown or suspected disk bitrot, run the C++20 `IntegrityVerifier` and `DisasterRecoveryManager` (`include/vortex/fault_injection.hpp`):

1. **Read-only scrub:** `IntegrityVerifier::verify_directory(db_dir)` validates every WAL frame, SSTable footer/index/Bloom/data-block CRC32-C, and vector manifest.
2. **Automated recovery:** `DisasterRecoveryManager::recover(db_dir, RecoveryPolicy::SalvageAndQuarantine)` removes orphan `.tmp` files, truncates torn WAL tails, salvages intact CRC-verified SSTable data blocks, performs lossless WAL backfill, and isolates corrupted vector files without blocking LSM recovery.
