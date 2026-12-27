# 🗺️ VortexDB 30-Day Master Roadmap

This document outlines the daily milestones for the **30-Day VortexDB Engineering Challenge**. Each day delivers an atomic, well-tested, production-ready module.

---

### Phase 1: Storage Foundations, WAL & MemTable (Days 1–7)
- [x] **Day 1: Project Scaffolding & 64-Byte Aligned Arena Allocator**
  - Architecture blueprint, CMake / CI configuration, turnkey Windows harness.
  - Zero-dependency `ArenaAllocator` with 64-byte cache-line alignment, chunk growth, and $O(1)$ reset.
  - Comprehensive unit test suite (`test_arena.cpp`).
- [x] **Day 2: Cross-Platform Memory-Mapped File I/O (`MMapFile`)**
  - Win32 `CreateFileMapping` / `MapViewOfFile` and POSIX `mmap` unified interface.
  - Sequential read-ahead flags, dirty page flush controls, and pre-allocation padding.
- [x] **Day 3: Append-Only Write-Ahead-Log (WAL) with CRC32-C**
  - Binary record framing: `[Length (4B) | CRC32C (4B) | RecordType (1B) | Payload (NB)]`.
  - Castagnoli CRC32-C with 8-slice table engine and masking/unmasking bit-swizzling.
  - Buffered sequential `WalWriter` with synchronous hardware disk flushing (`FlushFileBuffers` / `fsync`).
  - Crash-recovery `WalReader` scanner with torn-write detection, checksum verification, and tail truncation recovery.
  - Key-value time-series entry serialization (`WalEntry`).
  - Comprehensive unit test suite (`tests/test_wal.cpp`) verifying normal writes, torn headers, torn payloads, and bitflip repairs.
- [x] **Day 4: Concurrent Lock-Free SkipList MemTable**
  - Multi-level probabilistic skip-list optimized for concurrent readers and single-writer bump allocation (`SkipListMemTable`).
  - Custom key comparator supporting composite `(SeriesID, Timestamp, Sequence)` keys with newest-version-first ordering, tombstones, and ordered `Iterator`.
- [x] **Day 5: MemTable Snapshotting & Flush Coordinator**
  - Immutable MemTable freezing mechanism with non-blocking swap (`FlushCoordinator::freeze_active`).
  - Background thread queue (`std::thread` + condition-variable backpressure) for flushing active snapshots to persistent storage.
- [x] **Day 6: SSTable (Sorted String Table) Format v1**
  - Binary block builder with restart-point prefix compression.
  - Block footer format containing CRC32-C checksum and metadata indexes.
- [x] **Day 7: Two-Level Block Index & Bloom Filter Generator**
  - MurmurHash3 / XXH3 bit-vector Bloom filter calculation.
  - False positive rate optimization (target: $\le 1\%$) for $O(1)$ negative lookup pruning.

---

### Phase 2: Gorilla Compression & Compaction Engine (Days 8–14)
- [x] **Day 8: BitStream Writer/Reader & Gorilla Timestamp Compression**
  - Bit-level I/O streams (`BitWriter`, `BitReader`).
  - Gorilla delta-of-deltas variable-length integer encoding for monotonic timestamps.
- [x] **Day 9: Gorilla IEEE-754 XOR Floating-Point Value Compression**
  - XOR floating-point delta encoding with leading/trailing zero bit-packing.
  - Benchmark 90%+ telemetry compression on real-world metric streams.
- [x] **Day 10: SSTable Block Cache**
  - High-performance thread-safe LRU / 2Q Block Cache with lock striping.
  - Memory budget enforcement with cache-miss telemetry counters.
- [x] **Day 11: Multi-Way SSTable Merge Iterator**
  - $k$-way min-heap merge iterator over active MemTable and immutable SSTables.
  - Tombstone deletion filtering and duplicate key resolution.
- [x] **Day 12: Levelled Compaction Engine**
  - Size-tiered and levelled compaction scheduler (L0 $\rightarrow$ L1 $\rightarrow$ L2).
  - Background compaction thread with rate-limited disk I/O pacing.
- [x] **Day 13: Point Query & Range Scan Pipeline**
  - Unified `Get(key)` and `Scan(start_key, end_key)` executor.
  - Short-circuit retrieval order: MemTable $\rightarrow$ Immutable MemTable $\rightarrow$ Block Cache $\rightarrow$ SSTables.
- [x] **Day 14: Time-Series Rollup & Downsampling Aggregators**
  - Tumbling and sliding window aggregators: `SUM`, `AVG`, `MIN`, `MAX`, `COUNT`, `RATE`.
  - Sub-second downsampling over millions of time-series datapoints.

---

### Phase 3: High-Dimensional Vector Search & SIMD (Days 15–21)
- [x] **Day 15: Vector Embedding Storage Format**
  - Fixed-dimension float tensor structures (`VectorSpan`, `MutableVectorSpan`, `EmbeddingVector`, `VectorTable`, `MMapVectorTable`) with 64-byte SIMD alignment and zero-padded strides.
  - Exact IEEE-754 binary16 (FP16) round-to-nearest-even conversion routines for 50% RAM conservation, CRC32-C binary payloads, and zero-copy memory-mapped `.vtxvec` persistence.
- [x] **Day 16: SIMD-Accelerated Distance Metrics**
  - Runtime CPUID + OS XSAVE dispatched AVX2+FMA / AVX2 / SSE2 / ARM64 NEON / Scalar kernels (`l2_squared_distance`, `l2_distance`, `dot_product`, `inner_product_distance`, single-pass fused `cosine_similarity` / `cosine_distance`, `normalize_l2`).
  - Hardware F16C FP16 $\times$ FP16 and mixed FP32 $\times$ FP16 kernels, 1-to-N batch distance scanning, and exact $O(N \log k)$ brute-force `exact_knn_search` over `VectorTable` and zero-copy `MMapVectorTable`.
- [x] **Day 17: Product Quantization (PQ) & Scalar Quantization**
  - 8-bit scalar quantization (`ScalarQuantizer`, `ScalarQuantizedTable`) with symmetric zero-centered and asymmetric affine range scaling, outlier-resistant quantile clipping, SIMD-dispatched ADC (`AVX2+FMA`/`AVX2`/`SSE2`/`NEON`/`Scalar`), and 4x memory compression.
  - Sub-vector Product Quantization (`ProductQuantizer`, `ProductQuantizedTable`) with deterministic K-Means++ codebook training, 8-bit (`Ks=256`) and nibble-packed 4-bit (`Ks=16`) codes for 4x–32x+ compression, $O(M)$ precomputed LUT ADC / SDC search, exact SIMD re-ranking, IVF-PQ residual codecs, and CRC32-C binary persistence (`.vtxsq8`, `.vtxpq`).
- [x] **Day 18: Inverted File Index (IVF-PQ)**
  - Deterministic K-Means++ Voronoi cell partitioner (`CoarseQuantizer`) with spherical K-Means support for Cosine embeddings, Faiss-style empty-cluster splitting, imbalance telemetry, and SIMD top-`nprobe` cell selection.
  - Two-level `IvfPqIndex` pairing Voronoi coarse routing (pruning 90%+ of candidate vectors) with contiguous per-cell residual/raw 4-bit & 8-bit `ProductQuantizer` lists, $O(M)$ zero-decode ADC across L2/DotProduct/Cosine, $O(1)$ swap-and-pop deletion, two-stage `VectorTable`/`MMapVectorTable` exact re-ranking, and atomic CRC32-C `.vtxivfpq` persistence.
- [x] **Day 19: HNSW (Hierarchical Navigable Small World) Graph v1**
  - Multi-layer proximity graph (`HnswIndex`) with deterministic SplitMix64 exponential level assignment ($l = \lfloor -\ln(U) \cdot m_L \rfloor$), flat cache-aligned Layer-0 adjacency (`max_m0 = 2*M`), sparse upper layers, and 64-byte SIMD-aligned FP32/FP16 vector storage (`VectorTable`).
  - Relative Neighborhood Graph (RNG) diversity heuristic (`SELECT-NEIGHBORS-HEURISTIC`, optional candidate extension & pruned-edge backfill) maintaining small-world Watts-Strogatz clustering coefficients & logarithmic path lengths, thread-safe concurrent search via generation-stamped `VisitedListPool`, soft-delete/update lifecycle, and atomic CRC32-C `.vtxhnsw` persistence.
- [x] **Day 20: HNSW Greedy Beam Search**
  - Multi-layer top-$k$ query routing engine (`HnswBeamSearcher`) with per-layer hop-by-hop telemetry (`HnswBeamTrace` / `HnswLayerRouteStep`), `ef_upper` multi-beam upper routing, L1/L2 software prefetching, patience/budget SLO early-termination, radius range search (`search_radius`), adaptive predicate-filtered beam search (`search_filtered`, `TimestampRangeFilter`), FP16 $\rightarrow$ FP32 two-stage re-ranking (`search_and_rerank`), and parallel multi-threaded `search_batch`.
  - Standard TexMex `.fvecs`/`.ivecs` & Stanford GloVe `.txt` dataset loaders/writers, deterministic SIFT-128D (L2) and GloVe-100D (Cosine) benchmark generators, and multi-`efSearch` Recall@1/Recall@k/QPS/p99 latency Pareto benchmark suite (`run_hnsw_recall_benchmark`).
- [x] **Day 21: Hybrid Query Planner**
  - Secondary sorted temporal & series-time index (`TemporalIndex`) providing $O(\log N)$ exact window cardinality estimation, multi-series range slicing, warm in-window HNSW entry seeding, and `(series_id, timestamp)` sort-merge joins.
  - Analytical Cost-Based Optimizer (`HybridQueryPlanner::explain` / `execute`) dynamically routing combined temporal-window, series, tag bitmask, MVCC LSM metric (`QueryEngine`), and sliding/tumbling rollup anomaly-window (`RollupEngine`) + vector similarity queries across 5 physical execution plans (`PreFilterExactScan`, `FilteredHnswBeam`, `PostFilterHnsw`, `FilteredIvfPq`, `TimeSeriesDrivenJoin`), with automatic starvation fallback, two-stage exact SIMD re-ranking, multi-signal score fusion (`TemporalDecayFusion`, `MetricWeightFusion`, `ReciprocalRankFusion`), parallel `execute_batch`, and selectivity sweep benchmarks.

---

### Phase 4: ACID MVCC, Client Protocols, CLI & Release (Days 22–30)
- [x] **Day 22: ACID Transaction Manager (MVCC)**
  - Multi-Version Concurrency Control (`TransactionManager`, `Transaction`, `ManagedSnapshot`) with monotonically increasing commit sequence numbers, atomic multi-key batch visibility (`FlushCoordinator::apply_batch`), Read-Your-Own-Writes (RYOW) point lookups & merged scans, and nested savepoints (`set_savepoint`, `rollback_to_savepoint`, `release_savepoint`).
  - Lock-free Snapshot Isolation (First-Committer-Wins), Serializable Snapshot Isolation (SSI write-skew & range phantom defense), Read Committed, pessimistic 2PL key locking (`get_for_update`) with wait-for-graph deadlock detection, CRC32-C atomic WAL batch durability & torn-tail crash recovery, and compaction MVCC snapshot GC watermark protection (`min_preserved_snapshot`).
- [x] **Day 23: Vortex Wire Protocol (VWP)**
  - Fixed 32-byte little-endian binary frame header (`VWP1` magic, version, message type, opcode, flags, compression, `StatusCode`, 64-bit pipelined `request_id`, wire/raw lengths, masked Castagnoli CRC32-C) with zero-copy `VwpFrameView`, `VwpBufferReader`, and `VwpPutRequestView` wire views.
  - Built-in zero-dependency LZ4-style hash-table **LZ77** block compressor (with incompressible fallback & zip-bomb bounds validation), native **Gorilla** time-series wire telemetry compression, incremental TCP/IPC stream reassembler (`VwpStreamDecoder`), middleware-capable `VwpRouter`, and full `VwpEngineDispatcher` wiring CRUD, Scan, Rollup, Gorilla Ingest, Hybrid Vector Search, and stateful ACID MVCC sessions.
- [x] **Day 24: Embedded C API & Fluent C++20 Client Builder**
  - Stable ISO C11 ABI header (`include/vortex/vortexdb.h` + top-level `include/vortexdb.h`) with fixed-width ABI enums, `struct_size`-versioned option/query/stats structs, zero-exception `extern "C"` boundary (`src/c_api.cpp`), thread-local error diagnostics, binary-safe buffers, streaming scan cursors, rollups, hybrid vector search, and ACID MVCC transactions/snapshots.
  - Modern C++20 embedded database facade (`VortexDB`) with monadic `Result<T>` and fluent builders (`VortexDBBuilder`, `WriteBatchBuilder`, `TelemetryIngestBuilder`, `ScanQueryBuilder`, `RollupQueryBuilder`, `VectorUpsertBuilder`, `HybridQueryBuilder`, `TransactionBuilder`), SSTable + WAL + HNSW/metadata persistence recovery, and on-demand `VwpEngineDispatcher` bridge (`include/vortex/client.hpp`, `src/client.cpp`).
- [x] **Day 25: Async TCP / IPC Server Daemon**
  - Native platform asynchronous event loop (`AsyncServer`) utilizing **Win32 IOCP** (overlapped `AcceptEx` / `WSARecv` / `WSASend` + overlapped Named Pipes `\\.\pipe\...` on the same completion port), **Linux `epoll`** (`epoll_create1` + `eventfd` + non-blocking TCP / `AF_UNIX`), and **macOS `kqueue`** (`EVFILT_READ`/`EVFILT_WRITE` + `EVFILT_USER` + non-blocking TCP / `AF_UNIX`).
  - Per-connection serialized execution strands scheduled onto a bounded-backpressure `WorkerThreadPool` preserving FIFO pipelined VWP & stateful MVCC transaction ordering while scaling independent connections across worker cores, with automatic disconnect/idle-reaper session rollback, standalone `vortexd` daemon binary, persistent TCP/IPC `VwpTransportClient`, and thread-safe `ConnectionPool` (`PooledConnection` RAII leases, warm-up, health checks, TTL eviction).
- [x] **Day 26: Interactive REPL CLI (`vortex-cli`)**
  - Dual-mode interactive REPL engine (`CliReplEngine`, `include/vortex/cli.hpp`, `src/cli.cpp`) and standalone `vortex-cli` executable (`src/vortex_cli_main.cpp`) supporting embedded in-memory/disk databases and remote TCP/IPC `vortexd` daemons, with full CRUD, paginated `SCAN`, tumbling/sliding `ROLLUP`, HNSW `VECTOR` + Hybrid `EXPLAIN`, stateful ACID MVCC `BEGIN`/`SAVEPOINT`/`COMMIT`/`ROLLBACK`, `SOURCE` scripts, `WATCH STATS` live telemetry, and 4 output formats (`Table`, `Compact`, `CSV`, `JSON`).
  - Constant-memory streaming `TelemetryStreamIngestor` supporting RFC 4180 CSV/TSV (quoted fields, custom delimiters, headerless mode, vector columns) and zero-dependency streaming RFC 8259 JSON arrays, wrapped JSON documents, and NDJSON / JSON Lines with batched Gorilla wire ingestion, live progress telemetry, and `SKIP_ERRORS` fault tolerance.
- [x] **Day 27: Fault-Injection & Disaster Recovery Testing**
  - Deterministic storage fault injector (`FaultInjector`, `ChaosRng`, `include/vortex/fault_injection.hpp`, `src/fault_injection.cpp`) covering 10 WAL crash/corruption modes (torn headers/payloads, zero-filled/garbage tails, header/checksum/type/payload bitflips, mid-log corruption, torn multi-key `TxnWalBatch` tails), 12 structural SSTable corruption modes (footer magic/version/CRC, meta-index, top/L2 sub-index, Bloom filter, middle data-block payload/trailer, sector zero-out), orphan `.tmp` artifacts, and live sudden power-loss snapshot capture (`PowerLossSimulator`).
  - Block-by-block deep integrity scrubber (`IntegrityVerifier`), automated disaster recovery engine (`DisasterRecoveryManager`) with WAL repair, orphan temp cleanup, block-level SSTable salvage + lossless WAL backfill, corrupted vector quarantine, and multi-generation seeded stateful `ChaosFuzzer` verified against an exact reference oracle (0 mismatches, 0 uncommitted leaks).
- [x] **Day 28: 1,000,000 Writes/Sec Benchmark Suite**
  - Multi-threaded stress & benchmark harness (`BenchmarkSuite`, `LatencyHistogram`, `include/vortex/benchmark.hpp`, `src/benchmark.cpp`, standalone `vortex-bench` binary) measuring sharded lock-free SkipList write throughput, end-to-end `VortexDB` MVCC batched writes, concurrent point-query & range-scan p50/p95/p99/p99.9 latencies, Gorilla compression throughput, concurrent HNSW hybrid search, and mixed RW+MVCC stress.
  - Built-in zero-dependency hierarchical `FlamegraphProfiler` exporting Brendan Gregg `.folded` stacks and standalone `.svg` flamegraphs, `scripts/profile_flamegraph.sh` (`perf`/Valgrind/ASan), and automated `asan-ubsan-leak-check` CI verification (30th CTest target `BenchmarkSuiteTest`).
- [x] **Day 29: Python C-FFI Bindings (`vortexdb-py`) & Documentation**
  - Built shared C11 ABI library target (`vortexdb_shared` → `vortexdb_c.dll` / `libvortexdb_c.so` / `libvortexdb_c.dylib`) backed by PIC `vortexdb_core` with clean symbol visibility (`VORTEX_BUILD_SHARED`).
  - Zero-dependency PEP 621 `vortexdb-py` package (`python/vortexdb/`) built strictly on stdlib `ctypes` covering all 61 C11 ABI functions, 13 byte-aligned C structs, typed `VortexError` exception hierarchy, RAII context managers (`VortexDB`, `WriteBatch`, `ScanIterator`, `Transaction`, `Savepoint`, `Snapshot`), and 29th CTest target (`PythonCffiBindingsTest`).
  - Comprehensive reference manuals (`docs/API_REFERENCE_PYTHON.md`, `docs/API_REFERENCE_C_CPP.md`, `docs/EXAMPLES_GUIDE.md`) and runnable Python examples (`python/examples/`).
- [x] **Day 30: Production v1.0.0 Release**
  - Bumped all CMake, C++20, C11 ABI, and `vortexdb-py` version metadata to `1.0.0`.
  - Added automated cross-platform binary release workflow (`.github/workflows/release.yml`) packaging `vortexd`, `vortex-cli`, `vortex-bench`, `vortexdb_c`, headers, `vortexdb-py`, and `SHA256SUMS.txt` for Windows, Linux, and macOS.
  - Published tagged `v1.0.0` GitHub Release and comprehensive 30-day retrospective report (`docs/RETROSPECTIVE_30_DAYS.md`).
