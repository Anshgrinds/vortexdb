# 📝 VortexDB 30-Day Engineering Challenge Log

Daily verified log of engineering commits, technical milestones, and test outputs.

---

### 🟢 Day 1: 2026-11-27 — Foundation, Architecture & Arena Allocator
- **Status:** Completed ✅
- **Milestone:** Storage Core Foundation & Cache-Line Aligned Bump Arena Allocator.
- **Architectural Deliverables:**
  - Designed zero-dependency `ArenaAllocator` in Modern C++20 (`include/vortex/arena.hpp`, `src/arena.cpp`).
  - Configurable chunk size (default 64 KB) with 64-byte CPU cache-line alignment to eliminate false sharing.
  - Direct pointer bump allocation with chunk chaining for large payloads exceeding default chunk boundaries.
  - $O(1)$ batch memory reclamation (`reset()`) reusing OS-allocated pages without heap fragmentation.
  - Unified Vortex error handling via `vortex::Status` (`include/vortex/types.hpp`).
  - Automated build harness (`build.bat`), modern `CMakeLists.txt`, and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
- **Test Suite Verification (`tests/test_arena.cpp`):**
  - `test_basic_allocation`: PASSED
  - `test_alignment_variations` (8B, 16B, 32B, 64B, 128B, 256B): PASSED
  - `test_object_and_array_allocation`: PASSED
  - `test_huge_allocation_and_chunk_growth`: PASSED
  - `test_reset_and_reuse`: PASSED
  - `test_stress_allocations` (50,000 allocations): PASSED
- **Artifacts:**
  - Files created: 11
  - Total Lines of Code: ~800+ lines

---

### 🟢 Day 2: 2026-11-28 — Cross-Platform Memory-Mapped File I/O (`MMapFile`)
- **Status:** Completed ✅
- **Milestone:** High-Performance Zero-Copy Memory-Mapped File Engine.
- **Architectural Deliverables:**
  - Designed cross-platform `MMapFile` wrapper (`include/vortex/mmap.hpp`, `src/mmap.cpp`) in Modern C++20.
  - Implemented unified virtual memory mapping layer targeting:
    - **Windows:** Native Win32 `CreateFileW`, `CreateFileMappingW`, `MapViewOfFile`, `FlushViewOfFile`, and `FlushFileBuffers`.
    - **POSIX (Linux & macOS):** `open`, `mmap`, `msync`, `madvise`, and `ftruncate`.
  - Added support for 3 access modes: `ReadOnly`, `ReadWrite`, and `CreateOrTruncate`.
  - Implemented fine-grained page synchronization (`flush()` with offset, length, and synchronous / asynchronous modes).
  - Implemented dynamic file resizing (`resize()`) with automatic dirty-page flushing, unmapping, file pointer truncation / extension, and re-mapping into virtual address space.
  - Added kernel paging optimization hints (`advise()` with `Sequential`, `Random`, `WillNeed`, `DontNeed`).
  - Strict RAII memory management with move semantics (`noexcept` move constructor and assignment operator) and automatic handle release.
  - Typed helper templates (`data_as<T>()`) for zero-copy header and struct deserialization.
  - Fixed CMake cross-platform generator expression flags across Windows MSVC, Ubuntu GCC 14/15, and macOS Apple Silicon Clang.
- **Test Suite Verification (`tests/test_mmap.cpp`):**
  - `test_create_and_write`: Validates file creation, initial sizing, magic header writing, uint64_t payload serialization, and synchronous disk flushing.
  - `test_read_existing`: Validates reopening existing files in ReadOnly mode, binary integrity checks, and sequential read-ahead hints.
  - `test_resize_grow_and_shrink`: Validates extending file from 2 KB to 16 KB with data retention across reallocation boundaries, followed by truncation down to 8 KB.
  - `test_error_handling`: Validates proper error statuses (`NotFound`, `InvalidArgument`) for non-existent files, 0-byte mappings, read-only resizing attempts, and out-of-bounds flush requests.
  - `test_move_semantics`: Validates resource transfer and handle nullification.
  - `test_typed_access`: Validates zero-copy struct pointer casting (`TestHeader`).
- **Artifacts:**
  - Files created/updated: 6 (`mmap.hpp`, `mmap.cpp`, `test_mmap.cpp`, `vortex.hpp`, `CMakeLists.txt`, `build.bat`)
  - Total Lines of Code: ~1,400+ lines


---

### 🟢 Day 3: 2026-11-29 — Append-Only Write-Ahead-Log (WAL) with CRC32-C & Crash Recovery
- **Status:** Completed ✅
- **Milestone:** Append-Only Write-Ahead-Log (WAL) with CRC32-C & Tail-Truncation Crash Recovery.
- **Architectural Deliverables:**
  - Implemented high-performance Castagnoli CRC32-C engine (`include/vortex/crc32c.hpp`, `src/crc32c.cpp`) using the reflected polynomial `0x82F63B78` with a precomputed 8-slice (Slicing-by-8) algorithm processing 8 bytes per iteration for multi-GB/s checksumming throughput.
  - Added LevelDB/RocksDB-compatible bit-swizzled CRC masking (`mask()`) and unmasking (`unmask()`) to prevent stored checksum collisions.
  - Implemented exact 9-byte binary record framing (`WalRecordHeader` packed to 9 bytes):
    `[Length (4B) | CRC32C (4B) | RecordType (1B) | Payload (NB)]`.
  - Designed `WalRecordType` enum (`Zero`, `Put`, `Delete`, `Batch`, `Checkpoint`, `Custom`).
  - Implemented high-level time-series key-value serialization structure (`WalEntry`) with variable-length key/value packing and 64-bit nanosecond timestamp framing.
  - Implemented thread-safe `WalWriter` with configurable in-memory user-space buffer (default 64 KB), synchronous flush (`flush()`), and hardware-enforced disk durability (`sync()` via Win32 `FlushFileBuffers` / POSIX `fdatasync`).
  - Implemented `WalReader` crash-recovery scanner with configurable recovery modes:
    - `FailOnCorruption`: Immediately aborts and returns `Status::Corruption`.
    - `TruncateCorrupted`: Detects torn writes from sudden power failure (partial 9-byte header, incomplete payload, or corrupted CRC32-C) and automatically truncates the physical log at the last known valid offset (`last_valid_offset`), restoring full log consistency with zero data corruption.
    - `SkipCorrupted`: Skips corrupt byte sequences and continues scanning.
  - Implemented `WalRecoveryReport` tracking valid records read, corrupted records repaired, last valid byte offset, and truncated byte count.
  - Updated CMake build system (`CMakeLists.txt`), umbrella header (`vortex.hpp`), and Windows build harness (`build.bat`) to version `0.3.0`.
- **Test Suite Verification (`tests/test_wal.cpp`):**
  - `test_crc32c_accuracy`: Validates Castagnoli polynomial against standard test vectors (`"123456789"` -> `0xE3069283`, known phrases, streaming chunks, and masking roundtrip).
  - `test_wal_basic_append_and_read`: Validates sequential appends across multiple record types, linear log offsets, and binary payload retrieval.
  - `test_wal_structured_entry`: Validates time-series `WalEntry` serialization and deserialization (Put, Delete tombstone, timestamps).
  - `test_wal_buffering_and_sync`: Validates high-volume buffered writing (500 records) through buffer flushes and physical disk syncs.
  - `test_wal_crash_recovery_torn_header`: Simulates torn header crash (4 trailing garbage bytes); verifies `FailOnCorruption` detection and `TruncateCorrupted` atomic tail truncation.
  - `test_wal_crash_recovery_torn_payload`: Simulates premature EOF crash during payload write (header claims 100 bytes, only 20 bytes written); verifies automatic repair and truncation.
  - `test_wal_crash_recovery_bitflip_checksum`: Simulates physical disk sector bitflip corruption; validates CRC32-C error detection and recovery.
  - `test_wal_append_to_existing`: Validates reopening an existing log file with `append_existing = true` and preserving contiguous record numbering.
- **Artifacts:**
  - Files created/updated: 7 (`crc32c.hpp`, `crc32c.cpp`, `wal.hpp`, `wal.cpp`, `test_wal.cpp`, `vortex.hpp`, `CMakeLists.txt`, `build.bat`, `ROADMAP.md`, `CHALLENGE_LOG.md`)
  - Total Lines of Code: ~2,200+ lines


---

### 🟢 Day 4: 2026-12-02 — Concurrent Lock-Free SkipList MemTable
- **Status:** Completed ✅
- **Milestone:** Arena-Backed Lock-Free Reader SkipList MemTable with Composite Time-Series Keys.
- **Architectural Deliverables:**
  - Implemented `SkipListMemTable` (`include/vortex/memtable.hpp`, `src/memtable.cpp`) backed by `ArenaAllocator` for zero-fragmentation bump allocation.
  - Designed `MemTableKey` composite key `(series_id, timestamp, sequence)` with ascending series/timestamp and descending sequence ordering so point lookups hit the newest version first.
  - Implemented acquire/release atomic forward pointers (`std::atomic<Node*>`) supporting lock-free concurrent readers alongside single-writer bump allocation.
  - Added tombstone deletion support (`EntryType::Delete`), sequence range tracking (`min_sequence`, `max_sequence`), and ordered `SkipListMemTable::Iterator` (`seek_to_first`, `seek`, `next`).
- **Test Suite (`tests/test_memtable.cpp`):**
  - `test_memtable_basic_crud`
  - `test_memtable_versioning_and_tombstones`
  - `test_memtable_ordered_iterator`
  - `test_memtable_concurrent_readers_single_writer`

---

### 🟢 Day 5: 2026-12-02 — MemTable Snapshotting & Flush Coordinator
- **Status:** Completed ✅
- **Milestone:** Non-Blocking MemTable Freezing & Background Flush Worker Queue.
- **Architectural Deliverables:**
  - Implemented `MemTableSnapshot` and `FlushCoordinator` (`include/vortex/flush_coordinator.hpp`, `src/flush_coordinator.cpp`).
  - Added non-blocking active MemTable swap (`freeze_active()`) and automatic memory-threshold freezing (`max_memtable_bytes`).
  - Implemented dedicated background worker thread with `std::condition_variable` queue scheduling, queue backpressure (`max_immutable_queue`), and graceful `shutdown()`.
  - Added unified `get()` short-circuiting across the active MemTable and pending immutable snapshots (newest to oldest), plus `wait_for_flush()` and `FlushStats` telemetry.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, and `build.bat` to version `0.5.0`.
- **Test Suite (`tests/test_flush_coordinator.cpp`):**
  - `test_manual_freeze_and_background_flush`
  - `test_auto_freeze_on_memory_threshold`
  - `test_tombstone_and_read_across_snapshots`
  - `test_flush_error_propagation`

---

### 🟢 Day 6: 2026-12-05 — SSTable (Sorted String Table) Format v1
- **Status:** Completed ✅
- **Milestone:** Prefix-Compressed Block Format, Meta-Index/Index Blocks, CRC32-C Block Trailers & Memory-Mapped Reader.
- **Architectural Deliverables:**
  - Implemented `BlockBuilder` and `BlockReader` (`include/vortex/sstable.hpp`, `src/sstable.cpp`) with restart-point prefix compression (`shared_bytes`, `unshared_bytes`, `value_length`, `entry_type`) and binary-search restart seeking.
  - Implemented `encode_memtable_key` / `decode_memtable_key` using 24-byte big-endian `(series_id, timestamp, ~sequence)` encoding so lexicographical byte order matches `MemTableKey::compare` (newest version first).
  - Implemented `SSTableBuilder` supporting sequential sorted writes, `write_from_memtable(const SkipListMemTable&)`, 5-byte CRC32-C block trailers, Meta-Index property block, Index block, and a 48-byte CRC32-C protected footer (`"VTXSST01"`).
  - Implemented zero-copy `SSTableReader` backed by `MMapFile` with full checksum verification, two-level `Iterator`, and point lookups (`get`, `get_raw`).
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, and `build.bat` to version `0.6.0`.
- **Test Suite (`tests/test_sstable.cpp`):**
  - `test_block_builder_and_prefix_compression`
  - `test_sstable_write_read_and_point_lookup`
  - `test_sstable_memtable_flush_and_tombstones`
  - `test_sstable_corruption_detection`
  - `test_sstable_empty_table`

---

### 🟢 Day 7: 2026-12-05 — Two-Level Block Index & Bloom Filter Generator
- **Status:** Completed ✅
- **Milestone:** MurmurHash3-x64-128 Bloom Filter ($\le 1\%$ FPR) & Partitioned Two-Level SSTable Block Index.
- **Architectural Deliverables:**
  - Implemented `BloomFilter` (`include/vortex/bloom_filter.hpp`, `src/bloom_filter.cpp`) using MurmurHash3-x64-128 with Kirsch-Mitzenmacher double hashing, automatic optimal bit-per-key / probe calculation for target FPR $\le 1\%$, and serialization/validation.
  - Integrated Bloom filter generation (`vortex.filter.bloom`) and $O(1)$ negative lookup pruning (`bloom_pruned_lookups()`) into `SSTableBuilder` and `SSTableReader` using 16-byte `(series_id, timestamp)` lookup prefixes.
  - Implemented Two-Level Block Index partitioning (`index_block_size`, `top_level_index_block_`, Level-2 index partition blocks) with seamless `SSTableReader::Iterator` traversal and `seek()` across index partitions.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, and `build.bat` to version `0.7.0`.
- **Test Suite (`tests/test_bloom_and_two_level_index.cpp`):**
  - `test_murmurhash3_determinism_and_lengths`
  - `test_bloom_filter_false_positive_rate`
  - `test_bloom_filter_serialization_and_corruption`
  - `test_sstable_two_level_index_and_bloom_pruning`

---

### 🟢 Day 8: 2026-12-06 — BitStream Writer/Reader & Gorilla Timestamp Compression
- **Status:** Completed ✅
- **Milestone:** MSB-First Bit-Level I/O Streams & Gorilla Delta-of-Deltas Timestamp Compression.
- **Architectural Deliverables:**
  - Implemented `BitWriter` and `BitReader` (`include/vortex/bitstream.hpp`, `src/bitstream.cpp`) supporting arbitrary 1..64-bit unsigned and two's-complement signed reads/writes with bounds-checked truncation detection.
  - Implemented `GorillaTimestampEncoder` and `GorillaTimestampDecoder` (`include/vortex/gorilla_timestamp.hpp`, `src/gorilla_timestamp.cpp`) using Gorilla variable-length delta-of-deltas encoding (`D == 0` in 1 bit, `[-63, 63]` in 9 bits, `[-255, 255]` in 12 bits, `[-2047, 2047]` in 16 bits, and 64-bit fallback).
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.8.0`.
- **Test Suite (`tests/test_gorilla_timestamp.cpp`):**
  - `test_bitstream_roundtrip`
  - `test_gorilla_empty_and_single`
  - `test_gorilla_constant_interval_compression`
  - `test_gorilla_jittered_intervals_and_all_buckets`
  - `test_gorilla_corruption_detection`


---

### 🟢 Day 9: 2026-12-07 — Gorilla IEEE-754 XOR Floating-Point Value Compression
- **Status:** Completed ✅
- **Milestone:** Gorilla IEEE-754 Double-Precision XOR Delta Encoding with Leading/Trailing Zero Bit-Packing.
- **Architectural Deliverables:**
  - Implemented `GorillaValueEncoder` and `GorillaValueDecoder` (`include/vortex/gorilla_value.hpp`, `src/gorilla_value.cpp`) using C++20 `std::bit_cast`, `std::countl_zero`, and `std::countr_zero` for bit-exact IEEE-754 XOR compression (`'0'` for zero XOR, `'10'` to reuse previous meaningful-bits window, `'11'` + 5-bit leading zeros + 6-bit meaningful length for new window).
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.9.0`.
- **Test Suite (`tests/test_gorilla_value.cpp`):**
  - `test_gorilla_value_empty_and_single`
  - `test_gorilla_value_telemetry_compression_90_plus`
  - `test_gorilla_value_varying_precision_and_blocks`
  - `test_gorilla_value_ieee754_specials`
  - `test_gorilla_value_corruption_detection`


---

### 🟢 Day 10: 2026-12-08 — SSTable Block Cache (Sharded LRU / 2Q)
- **Status:** Completed ✅
- **Milestone:** Thread-Safe Lock-Striped SSTable Block Cache (LRU & Scan-Resistant 2Q) with Memory Budget Enforcement & Telemetry.
- **Architectural Deliverables:**
  - Implemented `BlockCache`, `CachedBlock`, `BlockCacheKey`, `BlockCacheOptions`, and `BlockCacheStats` (`include/vortex/block_cache.hpp`, `src/block_cache.cpp`) with power-of-two lock striping (`alignas(64)` per shard to prevent false sharing) and `MurmurHash3 fmix64` upper-bit shard routing.
  - Implemented both **LRU** and scan-resistant **2Q** (`A1in` probation FIFO + `Am` protected LRU + `A1out` ghost history queue) eviction policies with strict per-shard memory budget enforcement (`usage_bytes <= capacity_bytes`), immutable `std::shared_ptr<const CachedBlock>` handle pinning, and detailed hit/miss/eviction/promotion/ghost telemetry counters.
  - Integrated shared `BlockCache` support into `SSTableReader` (`include/vortex/sstable.hpp`, `src/sstable.cpp`) with unique per-reader `cache_id()`, caching for both data blocks and Level-2 sub-index partition blocks, and safe eviction pinning during iteration.
  - Fixed pre-existing cross-platform `WalWriter` move constructor/assignment and POSIX `SEEK_SET` compilation bugs in `src/wal.cpp` to restore full multi-OS CI verification.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.10.0`.
- **Test Suite (`tests/test_block_cache.cpp`):**
  - `test_lru_eviction_and_recency`
  - `test_twoq_scan_resistance_and_ghost_promotion`
  - `test_memory_budget_and_management`
  - `test_sstable_reader_block_cache_integration`
  - `test_concurrent_striped_stress`

---

### 🟢 Day 11: 2026-12-09 — Multi-Way SSTable Merge Iterator
- **Status:** Completed ✅
- **Milestone:** $k$-Way In-Place Min-Heap Merge Iterator Across Active MemTable, Immutable Snapshots & SSTables with Tombstone Filtering and Duplicate Key Resolution.
- **Architectural Deliverables:**
  - Designed unified `InternalIterator` interface (`include/vortex/merge_iterator.hpp`, `src/merge_iterator.cpp`) with zero-copy `MemTableIteratorAdapter` and eagerly-decoded `SSTableIteratorAdapter` supporting both raw and `std::shared_ptr` ownership.
  - Implemented `MergeIterator` backed by a zero-allocation in-place binary min-heap ($O(k)$ heap build, $O(\log k)$ in-place `sift_down(0)` replacement on `next()`, zero heap comparisons for single-source scans) with deterministic `source_index` tie-breaking on identical `(series_id, timestamp, sequence)` keys.
  - Implemented configurable duplicate-version collapsing (`deduplicate_versions`), tombstone shadowing and optional filtering (`drop_tombstones` for user reads / bottommost compaction vs tombstone preservation for non-bottommost compaction), MVCC `snapshot_sequence` visibility boundaries, optional range upper bounds (inclusive/exclusive), strict child error propagation (`Corruption` / `IOError`), and `MergeStats` telemetry counters.
  - Implemented fluent `MergeIteratorBuilder`, `FlushCoordinator::active_and_immutable_memtables()` (`include/vortex/flush_coordinator.hpp`, `src/flush_coordinator.cpp`), and `merge_into_sstable()` compaction helper.
  - Fixed a pre-existing `SSTableReader::Iterator` seek-after-EOF bug in `src/sstable.cpp` where `init_data_block()` / `init_sub_index_block()` could return early without rebinding `data_iter_` / `sub_index_iter_` after reaching end-of-table.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.11.0`.
- **Test Suite (`tests/test_merge_iterator.cpp`):**
  - `test_empty_and_single_source`
  - `test_memtable_and_sstables_dedup_and_tombstones`
  - `test_compaction_modes_and_merge_into_sstable`
  - `test_snapshot_isolation_and_range_bounds`
  - `test_flush_coordinator_integration_and_error_propagation`
  - `test_kway_scale_merge_16_sstables`

---

### 🟢 Day 12: 2026-12-10 — Levelled & Size-Tiered Compaction Engine
- **Status:** Completed ✅
- **Milestone:** Multi-Level LSM Compaction Scheduler (`L0 -> L1 -> L2+`) with Levelled & Size-Tiered Strategies, Background Worker Thread & Token-Bucket Disk I/O Pacing.
- **Architectural Deliverables:**
  - Implemented `CompactionEngine`, `LevelSnapshot`, `TableFileMeta`, `UserKey`, `CompactionPlan`, `CompactionResult`, and `CompactionStats` (`include/vortex/compaction.hpp`, `src/compaction.cpp`) with atomic version swaps and zero-copy immutable reader snapshots.
  - Implemented **Levelled Compaction** scheduler (`L0 -> L1 -> L2+`) featuring transitive L0 overlap expansion, minimum-overlap L1+ victim selection, user-key-aligned output SSTable splitting (`target_file_size_base`), zero-I/O trivial move promotions (`enable_trivial_move`), and strict non-overlapping L1+ invariant verification (`verify_level_invariants()`).
  - Implemented **Size-Tiered Compaction (STCS)** scheduler grouping similarly-sized SSTables by ratio buckets (`size_tiered_bucket_low` / `size_tiered_bucket_high` + small-file threshold) and promoting merged tiers across levels.
  - Implemented bottommost overlap checks (`is_bottommost_locked`) to preserve tombstones above deeper overlapping levels (preventing zombie key resurrection) and safely purge obsolete versions and tombstones at the bottommost level.
  - Implemented interruptible token-bucket `IoRateLimiter` with continuous steady-clock refill, dynamic rate updates (`set_io_rate_limit`), and instant wake-on-cancel during `shutdown()`.
  - Integrated `FlushCoordinator` (`make_flush_callback()`), `BlockCache::evict_table()` on retired SSTables, atomic `.tmp` write-and-rename with rollback cleanup on CRC32-C corruption, and Windows-safe `std::weak_ptr` deferred obsolete SSTable deletion (`reclaim_obsolete_files()`).
  - Added $O(1)$ `BlockReader::Iterator::seek_to_last()` and `SSTableReader::key_bounds()` (`include/vortex/sstable.hpp`, `src/sstable.cpp`).
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.12.0`.
- **Test Suite (`tests/test_compaction.cpp`):**
  - `test_io_rate_limiter_pacing_and_cancel`
  - `test_levelled_l0_to_l1_to_l2_cascade`
  - `test_tombstone_preservation_and_bottommost_purge`
  - `test_trivial_move_optimization`
  - `test_size_tiered_compaction_scheduler`
  - `test_background_compaction_flush_coordinator_and_rate_limit`
  - `test_corruption_handling_and_atomic_abort`

---

### 🟢 Day 13: 2026-12-11 — Point Query & Range Scan Pipeline
- **Status:** Completed ✅
- **Milestone:** Unified `Get(key)`, `MultiGet`, and `Scan(start_key, end_key)` Read Executor with Strict Short-Circuit Retrieval Order, $O(\log F)$ Levelled Binary Search, Lazy $O(1)$-per-Level Range Fan-In & MVCC Snapshot Isolation.
- **Architectural Deliverables:**
  - Implemented `QueryEngine`, `ScanIterator`, `ConcatenatingLevelIterator`, `ReadSnapshot`, `ReadOptions`, `ScanOptions`, `QueryResult`, `ReadSource`, `PointQueryTrace`, `ScanTrace`, and `QueryEngineStats` (`include/vortex/query_engine.hpp`, `src/query_engine.cpp`).
  - Implemented strict short-circuit point retrieval precedence (`ActiveMemTable -> ImmutableMemTable -> BlockCache -> SSTableL0 -> SSTableLevelled`) with instant tombstone termination, per-file key-range and MVCC sequence pruning, Bloom filter negative pruning, and $O(\log F)$ `std::lower_bound` binary search across non-overlapping Levelled L1+ tables.
  - Implemented `ConcatenatingLevelIterator` to collapse non-overlapping Levelled L1+ SSTables into a single lazy $O(1)$ merge source per level, avoiding upfront I/O beyond scan bounds or pagination limits.
  - Implemented linearizable `capture_snapshot()` ordering (`FlushCoordinator` active + immutable MemTables first, `CompactionEngine` `LevelSnapshot` second) so concurrent background flushes and compactions never introduce read gaps or drop live SSTable readers.
  - Added unified range scan APIs (`new_scan_iterator`, `scan`, `scan_series`, `scan_all`, `scan_each`) supporting inclusive/exclusive boundary rollover (`UINT64_MAX` / `0`), `offset`/`limit` pagination, zero-copy streaming callbacks, and `fill_cache = false` scan-pollution bypass.
  - Added MVCC `get_at()` lookups on `SkipListMemTable` and `SSTableReader`, thread-exact per-iterator `BlockCache` hit/miss telemetry, `fill_cache` control on `SSTableReader::Iterator` and `SSTableIteratorAdapter`, `FlushCoordinator::latest_sequence()`, and fixed `SSTableBuilder::add()` `min_sequence` tracking when `sequence == 0`.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.13.0`.
- **Test Suite (`tests/test_query_engine.cpp`):**
  - `test_short_circuit_retrieval_order`
  - `test_levelled_binary_search_bloom_and_range_pruning`
  - `test_range_scan_bounds_pagination_and_pruning`
  - `test_mvcc_snapshot_isolation_and_historical_reads`
  - `test_size_tiered_and_multi_get_batch`
  - `test_corruption_propagation_in_get_and_scan`
  - `test_concurrent_reads_during_live_flush_and_compaction`

---

### 🟢 Day 14: 2026-12-12 — Time-Series Rollup & Downsampling Aggregators
- **Status:** Completed ✅ *(Phase 2 Complete!)*
- **Milestone:** High-Throughput Tumbling & Sliding Window Aggregators (`SUM`, `AVG`, `MIN`, `MAX`, `COUNT`, `RATE`) with $O(1)$-Amortized Two-Stack SWAG, Neumaier Summation, Gap-Fill Policies, Gorilla Stream Integration & LSM `RollupEngine`.
- **Architectural Deliverables:**
  - Implemented `WindowAccumulator`, `RollupBucket`, `RollupOptions`, `RollupTrace`, `RollupEngineStats`, `RollupAggregator`, `RollupQueryOptions`, and `RollupEngine` (`include/vortex/rollup.hpp`, `src/rollup.cpp`).
  - Implemented single-pass associative monoid `WindowAccumulator` computing `SUM`, `AVG`, `MIN`, `MAX`, `COUNT`, and `RATE` (`LinearSlope` gauge derivative and Prometheus-style `CounterResetAware` monotonic counter rate) using **Neumaier compensated summation** to eliminate floating-point drift across millions of samples.
  - Implemented zero-division tumbling window hot path (`(ts - open_bucket_start) < W`) capable of downsampling millions of datapoints in tens of milliseconds, plus overflow-safe `UINT64_MAX` saturation arithmetic.
  - Implemented sparse pane-based sliding window aggregation (`pane_size = std::gcd(window_size, slide_interval)`) paired with an **$O(1)$-amortized Two-Stack Sliding Window Aggregation (`TwoStackSwag`)** queue and $O(1)$ empty-gap jumping across arbitrary divisible, non-divisible, and coprime `(window_size, slide_interval)` ratios.
  - Added gap-filling policies (`FillPolicy::Skip`, `Zero`, `NaN`, `CarryForward` / LOCF), `require_full_window` range filtering, configurable `NaNPolicy` (`Ignore`, `Propagate`, `Fail`), and endian-safe numeric codecs (`Float64LE`, `Float32LE`, `AsciiDecimal`, `Custom`).
  - Integrated `RollupEngine` directly with `QueryEngine` (`rollup_series`, `rollup_series_each`, `rollup_multi_series` under a single consistent MVCC `ReadSnapshot`, single-pass `rollup_range`, `downsample_to_memtable` materialization, and `fill_cache = false` cold-scan protection) plus direct Gorilla stream helpers (`downsample_gorilla`, `encode_rollup_gorilla`).
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.14.0`.
- **Test Suite (`tests/test_rollup.cpp`):**
  - `test_codecs_and_window_accumulator_monoid`
  - `test_tumbling_windows_and_fill_policies`
  - `test_sliding_windows_and_brute_force_oracle`
  - `test_lsm_rollup_engine_and_mvcc_isolation`
  - `test_gorilla_compression_rollup_roundtrip`
  - `test_error_handling_and_edge_cases`
  - `test_subsecond_millions_datapoints_benchmark`

---

### 🟢 Day 15: 2026-12-15 — Vector Embedding Storage Format & IEEE-754 FP16
- **Status:** Completed ✅ *(Phase 3 Kickoff!)*
- **Milestone:** 64-Byte SIMD-Aligned Fixed-Dimension Tensor Containers (`VectorSpan`, `MutableVectorSpan`, `EmbeddingVector`), Exact IEEE-754 Binary16 (FP16) Conversion Engine (50% RAM Conservation), LSM Binary Vector Codecs & Zero-Copy `MMapVectorTable` Persistence.
- **Architectural Deliverables:**
  - Implemented `VectorSpan`, `MutableVectorSpan`, `EmbeddingVector`, `VectorRecordHeader`, `VectorStorageStats`, `VectorTable`, and `MMapVectorTable` (`include/vortex/vector_storage.hpp`, `src/vector_storage.cpp`).
  - Implemented exact IEEE-754-2008 round-to-nearest-ties-to-even `float32_to_float16()` and `float16_to_float32()` using C++20 `std::bit_cast` and `std::countl_zero`, accurately handling `±0.0`, subnormals, normal values, subnormal-to-normal rounding carry, `±Inf` overflow boundaries (`65504` / `65520`), and quiet NaN preservation, plus bulk `convert_fp32_to_fp16` / `convert_fp16_to_fp32` routines.
  - Engineered `EmbeddingVector` and `VectorTable` with strict 64-byte SIMD cache-line alignment (`std::align_val_t{64}`) and zero-initialized tail padding per row so upcoming Day 16 AVX2/AVX-512/NEON kernels can perform safe aligned full-width loads without boundary hazards.
  - Added direct `ArenaAllocator` zero-copy placement (`EmbeddingVector::allocate_in_arena`, `store_in_arena`) and canonical endian-safe, CRC32-C protected binary record serialization (`encode_vector_payload`, `inspect_vector_payload`, `decode_vector_payload`, magic `"VTXV"`) for storing embeddings directly inside `SkipListMemTable` and `SSTable`.
  - Built contiguous dense `VectorTable` supporting O(1) `VectorId` / slot access, transparent FP32 $\leftrightarrow$ FP16 table conversion (`convert_precision`) with verified 50% payload RAM reduction telemetry, atomic `.tmp` + rename persistence (`.vtxvec` magic `"VTXVEC01"` with 64-byte header and full CRC32-C), and zero-copy 64-byte aligned `MMapVectorTable` reader backed by `MMapFile`.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.15.0`.
- **Test Suite (`tests/test_vector_storage.cpp`):**
  - `test_fp16_exhaustive_roundtrip_and_ieee754_edges` *(exhaustively validates all 65,536 possible FP16 bit patterns + tie-to-even boundaries)*
  - `test_vector_span_and_embedding_vector_alignment`
  - `test_arena_allocator_vector_placement`
  - `test_binary_payload_and_lsm_integration`
  - `test_vector_table_fp16_ram_savings_and_mmap_persistence`
  - `test_high_dimensional_fp16_conversion_throughput`

---

### 🟢 Day 16: 2026-12-16 — SIMD-Accelerated Distance Metrics
- **Status:** Completed ✅
- **Milestone:** Runtime CPUID-Dispatched Multi-ISA SIMD Distance Kernels (AVX2+FMA, AVX2, SSE2, ARM64 NEON, Scalar), Hardware F16C FP16/Mixed-Precision Math, and Zero-Copy Exact Top-$k$ k-NN Search Oracle.
- **Architectural Deliverables:**
  - Implemented `SimdBackend`, `CpuSimdFeatures`, runtime CPUID + OS XSAVE (`XCR0`) feature detection (`detect_cpu_simd_features`, `active_simd_backend`, `is_backend_supported`, `resolve_simd_backend`), and zero-warning per-function target-attribute dispatch (`include/vortex/simd_distance.hpp`, `src/simd_distance.cpp`).
  - Built 4-way unrolled multi-accumulator vectorized kernels (32 floats/iter on AVX2+FMA / AVX2; 16 floats/iter on SSE2 & ARM64 NEON) with clean arbitrary-dimension tail handling for Euclidean ($L2^2$ / $L2$), Inner/Dot Product, L2 Norm, in-place SIMD `normalize_l2`, and **single-pass fused Cosine Similarity / Cosine Distance** (computing `dot`, `||a||²`, and `||b||²` in one cache sweep).
  - Engineered hardware **F16C + FMA3** vectorized `FP16 × FP16` and mixed `FP32 × FP16` distance kernels (`_mm256_cvtph_ps` + `_mm256_fmadd_ps`) alongside ARM64 NEON and portable scalar fallbacks, integrated seamlessly with Day 15's `VectorSpan`.
  - Built unified `compute_distance` / `compute_distance_checked` metric routing, 1-to-$N$ `compute_distances_batch`, and exact $O(N \log k)$ bounded max-heap `exact_knn_search` (with deterministic `VectorId` tie-breaking) operating over both in-memory `VectorTable` and zero-copy `MMapVectorTable` files.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.16.0`.
- **Test Suite (`tests/test_simd_distance.cpp`):**
  - `test_cpu_feature_detection_and_backend_dispatch`
  - `test_fp32_cross_backend_parity_and_arbitrary_dimensions` *(validates 23 dimensions including non-multiples + unaligned offsets across every supported ISA against a `double` oracle)*
  - `test_fp16_and_mixed_precision_simd_kernels`
  - `test_l2_normalization_and_metric_equivalence`
  - `test_vector_table_and_mmap_exact_knn_search`
  - `test_error_handling_and_edge_cases`
  - `test_simd_throughput_benchmark`

---

### 🟢 Day 17: 2026-12-17 — Product Quantization (PQ) & 8-Bit Scalar Quantization (SQ8)
- **Status:** Completed ✅
- **Milestone:** SIMD-Accelerated 8-Bit Scalar Quantization (4x Compression), Sub-Vector K-Means++ Product Quantization (4x–32x+ Compression), $O(M)$ Lookup-Table ADC / SDC Search, Two-Stage Exact Re-Ranking & CRC32-C Persistence.
- **Architectural Deliverables:**
  - Implemented `ScalarQuantizer`, `ScalarQuantizerConfig`, `ScalarQuantizedTable`, `ProductQuantizer`, `ProductQuantizerConfig`, `ProductQuantizerTrainingStats`, `PqDistanceTable`, `ProductQuantizedTable`, and `QuantizationStats` (`include/vortex/quantization.hpp`, `src/quantization.cpp`).
  - Engineered 8-bit Scalar Quantization (**SQ8**) supporting both **Symmetric** zero-centered scaling (`code 128 == exact 0.0f`, `[-M, +M] -> [1, 255]`) and **Asymmetric** min-max affine scaling (`[min, max] -> [0, 255]`), per-dimension or global range tracking, outlier-resistant `std::nth_element` quantile clipping, and exact **4.0x** payload compression over FP32.
  - Built runtime CPUID-dispatched SIMD SQ8 Asymmetric Distance Computation (ADC) kernels (**AVX2+FMA**, **AVX2**, pure **SSE2**, **ARM64 NEON**, and **Scalar**) unpacking `uint8_t` codes on the fly for `L2Distance`, `DotProduct`, and single-pass `CosineSimilarity`, plus code-to-code Symmetric Distance Computation (SDC).
  - Engineered Product Quantization (**PQ**) partitioning $D$-dimensional vectors into $M$ orthogonal subspaces trained via deterministic SplitMix64 **K-Means++** seeding, Lloyd's iterative refinement, double-precision centroid accumulation, and Faiss-style empty-cluster splitting. Supports both **8-bit** (`Ks = 256`, 1 byte/subspace) and nibble-packed **4-bit** (`Ks = 16`, 2 subspaces/byte) codes achieving **4x–32x+** memory compression.
  - Built precomputed $M \times K_s$ `PqDistanceTable` LUTs for 4-way unrolled $O(M)$ ADC search across all three metrics (including exact zero-decode Cosine ADC via precomputed orthogonal centroid squared norms), optional $M \times K_s \times K_s$ SDC tables, Day 18 IVF-PQ ready residual codecs (`encode_residual` / `decode_residual`), and two-stage `search_and_rerank()` over `VectorTable` and zero-copy `MMapVectorTable`.
  - Implemented endian-safe, atomically written, CRC32-C checksummed binary serialization for standalone quantizers and dense compressed tables (`.vtxsq8` / `.vtxpq`).
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, and `ROADMAP.md` to version `0.17.0`.
- **Test Suite (`tests/test_quantization.cpp`):**
  - `test_sq8_symmetric_and_asymmetric_accuracy`
  - `test_sq8_simd_adc_cross_backend_parity`
  - `test_pq_kmeans_compression_and_adc_oracle`
  - `test_sq8_and_pq_recall_and_reranking`
  - `test_binary_persistence_and_corruption_detection`
  - `test_error_handling_and_edge_cases`
  - `test_quantization_throughput_and_memory_summary`

---

### 🟢 Day 18: 2026-12-18 — Inverted File Index (IVF-PQ)
- **Status:** Completed ✅
- **Milestone:** Deterministic K-Means++ Voronoi Cell Partitioner (`CoarseQuantizer`), Residual & Raw Inverted File Product Quantization (`IvfPqIndex`) Pruning 90%+ of Candidate Vectors, Exact Zero-Decode Residual ADC Across All Metrics & Atomic `.vtxivfpq` Persistence.
- **Architectural Deliverables:**
  - Implemented `CoarseQuantizer`, `CoarseQuantizerConfig`, `CoarseQuantizerTrainingStats`, `CoarseCellHit`, `IvfPqConfig`, `IvfPqTrainingStats`, `IvfPqSearchParams`, `IvfPqSearchTrace`, `IvfPqStats`, and `IvfPqIndex` (`include/vortex/ivf_pq.hpp`, `src/ivf_pq.cpp`).
  - Built deterministic SplitMix64 **K-Means++** Voronoi clustering with Algorithm R training subsampling, double-precision Lloyd accumulation, **spherical K-Means** centroid normalization for `CosineSimilarity`, Faiss-style highest-inertia empty-cluster splitting, imbalance factor diagnostics, and SIMD-dispatched `find_nearest_cells(nprobe)`.
  - Engineered two-level `IvfPqIndex` combining coarse Voronoi cell partitioning with contiguous per-cell inverted lists storing 8-bit (`Ks = 256`) or nibble-packed 4-bit (`Ks = 16`) residual (`x - c_l`) or raw Product Quantization codes from Day 17's `ProductQuantizer`.
  - Derived and implemented exact zero-decode $O(M)$ Asymmetric Distance Computation (ADC) across all three metrics: per-cell residual L2 LUT (`||(q - c_l) - r_hat||^2`), query-invariant DotProduct LUT (`-(q . c_l) + sum_m -(q^(m) . C_m[k_m])`), and exact non-negative residual Cosine ADC (`||c_l^(m) + C_m[k]||^2` per-cell norm tables with zero catastrophic cancellation).
  - Added $O(1)$ swap-and-pop `remove(VectorId)`, atomic cross-cell `update(VectorId, vec)`, per-query `IvfPqSearchTrace` proving 90%+ candidate-space pruning, two-stage `search_and_rerank()` against both `VectorTable` and zero-copy `MMapVectorTable`, and atomic CRC32-C checksummed `.vtxivfpq` binary persistence.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, `README.md`, and `ROADMAP.md` to version `0.18.0`.
- **Test Suite (`tests/test_ivf_pq.cpp`):**
  - `test_coarse_quantizer_voronoi_clustering_and_pruning`
  - `test_ivf_pq_adc_oracle_all_metrics_and_modes`
  - `test_ivf_pq_90_percent_pruning_and_recall_tradeoff`
  - `test_ivf_pq_mutations_remove_update_and_reconstruct`
  - `test_ivf_pq_binary_persistence_and_corruption_detection`
  - `test_ivf_pq_error_handling_and_edge_cases`
  - `test_ivf_pq_throughput_pruning_and_compression_summary`

---

### 🟢 Day 19: 2026-12-18 — HNSW (Hierarchical Navigable Small World) Graph v1
- **Status:** Completed ✅
- **Milestone:** Multi-Layer Proximity Graph Construction (`HnswIndex`) with Probabilistic Layer Assignment, RNG Diversity Heuristic Edge Selection, Small-World Clustering & Path-Length Diagnostics, Thread-Safe Concurrent Search & Atomic `.vtxhnsw` Persistence.
- **Architectural Deliverables:**
  - Implemented `HnswIndex`, `HnswConfig`, `HnswSearchParams`, `HnswSearchTrace`, and `HnswGraphMetrics` (`include/vortex/hnsw.hpp`, `src/hnsw.cpp`).
  - Engineered Malkov & Yashunin (2018) multi-layer HNSW graph construction with deterministic SplitMix64 probabilistic layer sampling ($l = \lfloor -\ln(U) \cdot m_L \rfloor$, $m_L = 1 / \ln(M)$, capped at `HNSW_MAX_LEVEL_CAP = 32`), greedy top-down upper-layer descent, and `ef_construction` beam candidate discovery.
  - Implemented both **Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC`)** — Relative Neighborhood Graph (RNG) angular diversity pruning with optional 1-hop `extend_candidates` and `keep_pruned_connections` backfill — and **Algorithm 3 (`SELECT-NEIGHBORS-SIMPLE`)**, alongside bidirectional reverse linking with degree-capped heuristic shrinking (`max_m0 = 2 * max_m` on Layer 0, `max_m` on upper layers).
  - Designed cache-friendly flat contiguous Layer-0 adjacency (`level0_links_`), sparse upper-layer storage allocated exclusively for promoted nodes, 64-byte SIMD-aligned internal `VectorTable` storage supporting both **FP32** and **FP16** (50% RAM reduction via F16C/NEON), and a mutex-guarded generation-stamped `VisitedListPool` providing $O(1)$ reset and lock-free concurrent reader scalability.
  - Added full graph lifecycle mutations (`mark_deleted`, `unmark_deleted`, geometric re-insertion `update`, deleted-bridge traversal preserving connectivity even when `entry_point` is soft-deleted), `compute_graph_metrics()` computing exact Watts-Strogatz Layer-0 local clustering coefficient, sampled BFS shortest-path length, reachability, and strict degree/deduplication invariant checks, plus atomic CRC32-C checksummed `.vtxhnsw` persistence with deterministic RNG continuation.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, `README.md`, and `ROADMAP.md` to version `0.19.0`.
- **Test Suite (`tests/test_hnsw.cpp`):**
  - `test_probabilistic_layer_distribution_and_invariants`
  - `test_heuristic_vs_simple_edge_selection_and_small_world_metrics`
  - `test_hnsw_multi_metric_and_fp16_storage_recall`
  - `test_hnsw_soft_delete_undelete_and_geometric_update`
  - `test_hnsw_concurrent_reader_thread_safety`
  - `test_hnsw_binary_persistence_and_corruption_detection`
  - `test_hnsw_error_handling_edges_and_construction_benchmark`

---

### 🟢 Day 20: 2026-12-19 — HNSW Greedy Beam Search & SIFT/GloVe Recall@k Benchmarks
- **Status:** Completed ✅
- **Milestone:** Instrumented Multi-Layer Greedy Beam Query Router (`HnswBeamSearcher`), L1/L2 Software Prefetching, Adaptive SLO & Filtered Beam Search, TexMex `.fvecs`/`.ivecs` & GloVe Dataset I/O, and SIFT-128D / GloVe-100D Recall@k Benchmark Suite.
- **Architectural Deliverables:**
  - Implemented `HnswBeamSearcher`, `HnswBeamSearchOptions`, `HnswBeamTrace`, `HnswLayerRouteStep`, `HnswBatchSearchStats`, `HnswFilterPredicate`, and `TimestampRangeFilter` (`include/vortex/hnsw_search.hpp`, `src/hnsw_search.cpp`).
  - Built multi-layer entry-point query routing supporting canonical 1-beam greedy hill-climbing (`ef_upper = 1`), multi-beam upper-layer routing (`ef_upper > 1`), explicit custom entry seeds, and per-layer hop/distance monotonicity telemetry from `max_level` down to Layer 0.
  - Added portable L1/L2 software prefetching (`_mm_prefetch` on MSVC x86-64, `__builtin_prefetch` on GCC/Clang/ARM64) on hot neighbor adjacency and vector payloads, generation-stamped `VisitedPool` reuse, patience-based convergence early-exit (`patience_hops`), hard distance-evaluation SLO caps (`max_distance_computations`), radius range search (`search_radius`), adaptive selectivity-widening predicate search (`search_filtered`), two-stage FP16 $\rightarrow$ FP32 exact SIMD re-ranking (`search_and_rerank` over `VectorTable` and zero-copy `MMapVectorTable`), and lock-free multi-threaded `search_batch` with `p50`/`p95`/`p99` latency & QPS telemetry.
  - Implemented standard TexMex `.fvecs` / `.ivecs` and Stanford NLP GloVe `.txt` dataset loaders/writers with corruption validation, deterministic SIFT-128D (L2) and GloVe-100D (Cosine) benchmark manifold generators, exact SIMD ground-truth evaluation (`compute_exact_ground_truth`, `evaluate_recall_at_k`, `evaluate_distance_ratio`), and multi-`efSearch` Pareto sweep reporting (`run_hnsw_recall_benchmark`, `format_hnsw_benchmark_report`).
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, `README.md`, and `ROADMAP.md` to version `0.20.0`.
- **Test Suite (`tests/test_hnsw_beam_search.cpp`):**
  - `test_multilayer_routing_trace_and_greedy_descent`
  - `test_adaptive_beam_patience_budget_and_radius_search`
  - `test_filtered_beam_search_and_fp16_reranking`
  - `test_fvecs_ivecs_and_glove_dataset_io`
  - `test_sift128_l2_recall_at_k_benchmark_sweep`
  - `test_glove100_cosine_recall_at_k_benchmark_sweep`
  - `test_parallel_batch_search_consistency_and_edge_cases`

---

### 🟢 Day 21: 2026-12-21 — Hybrid Query Planner (Cost-Based Time-Series + Vector Engine)
- **Status:** Completed ✅
- **Milestone:** Phase 3 Finale — Cost-Based Hybrid Query Planner (`HybridQueryPlanner`) Uniting LSM Time-Series / Rollup Analytics (`QueryEngine`, `RollupEngine`) with High-Dimensional Vector Search (`VectorTable`, `MMapVectorTable`, `IvfPqIndex`, `HnswIndex`, `HnswBeamSearcher`) via 5 Adaptive Execution Plans & Multi-Signal Score Fusion.
- **Architectural Deliverables:**
  - Implemented `TemporalIndex`, `TemporalWindow`, `HybridQuery`, `MetricValuePredicate`, `RollupWindowPredicate`, `HybridScoringConfig`, `HybridCostModel`, `HybridQueryPlan`, `HybridSearchResult`, `HybridQueryTrace`, `HybridPlannerStats`, and `HybridQueryPlanner` (`include/vortex/hybrid_planner.hpp`, `src/hybrid_planner.cpp`).
  - Built dual-sorted secondary `TemporalIndex` (`by_time_` and `by_series_time_` with thread-safe lazy compaction) supporting $O(\log N)$ exact window cardinality estimation, inclusive/exclusive boundary normalization, multi-series slicing, warm in-window HNSW entry seeding, and `(series_id, timestamp)` lookup.
  - Engineered an analytical Cost-Based Optimizer (`explain()` + `format_hybrid_plan()` / `format_hybrid_trace()`) estimating selectivity and choosing among 5 physical plans: (1) `PreFilterExactScan` for selective windows with 100% exact SIMD recall, (2) `FilteredHnswBeam` with predicate pushdown & warm temporal seeds in mid-selectivity bands, (3) `PostFilterHnsw` for broad windows ($\ge 85\%$ selectivity) with automatic exact fallback on starvation, (4) `FilteredIvfPq` via new `IvfPqIndex::search_filtered()` with lazy per-cell LUT construction & zero-copy `MMapVectorTable` re-ranking, and (5) `TimeSeriesDrivenJoin` executing MVCC-pinned LSM range scans and sliding/tumbling `RollupEngine` anomaly-window filtering joined to correlated vectors.
  - Added multi-signal hybrid ranking (`VectorDistanceOnly`, `TemporalDecayFusion`, `MetricWeightFusion`, `ReciprocalRankFusion`), parallel multi-threaded `execute_batch()`, and `run_hybrid_selectivity_benchmark()` sweeping `2% -> 100%` temporal selectivities.
  - Extended `IvfPqIndex` (`include/vortex/ivf_pq.hpp`, `src/ivf_pq.cpp`) with `search_filtered()` and `list_timestamps()` for zero-decode filtered Voronoi cell probing.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, `README.md`, and `ROADMAP.md` to version `0.21.0`.
- **Test Suite (`tests/test_hybrid_planner.cpp`):**
  - `test_temporal_index_and_anomaly_window_exact_oracle`
  - `test_cost_based_optimizer_plan_transitions_and_explain`
  - `test_filtered_hnsw_postfilter_starvation_and_exact_fallback`
  - `test_filtered_ivf_pq_and_mmap_exact_reranking`
  - `test_lsm_query_engine_join_mvcc_and_rollup_anomaly_windows`
  - `test_hybrid_score_fusion_modes_and_parallel_batch`
  - `test_hybrid_selectivity_benchmark_and_error_handling`

---

### 🟢 Day 22: 2026-12-22 — ACID Transaction Manager (MVCC)
- **Status:** Completed ✅ *(Phase 4 Kickoff!)*
- **Milestone:** Multi-Version Concurrency Control (`TransactionManager`, `Transaction`, `ManagedSnapshot`) with Monotonic Commit Sequencing, Lock-Free Snapshot Isolation, Serializable Snapshot Isolation (SSI), Pessimistic WFG Deadlock Detection, Atomic WAL Batch Durability & MVCC Compaction GC Watermarks.
- **Architectural Deliverables:**
  - Implemented `TransactionManager`, `Transaction`, `ManagedSnapshot`, `TransactionOptions`, `TransactionManagerOptions`, `TransactionManagerStats`, `TxnWalBatch`, `IsolationLevel`, `ConcurrencyMode`, `TransactionState`, `KeyRange`, and `UserKeyHash` (`include/vortex/transaction.hpp`, `src/transaction.cpp`).
  - Engineered lock-free MVCC snapshot isolation where readers never block writers and writers never block readers: `begin()` / `acquire_snapshot()` capture `published_sequence_` atomically without acquiring `commit_mutex_` or key locks, and multi-key commits install all mutations via `FlushCoordinator::apply_batch()` before advancing `published_sequence_` with `memory_order_release` (preventing partial/torn commits).
  - Implemented all three isolation levels: **ReadCommitted**, **SnapshotIsolation** (First-Committer-Wins write-write conflict detection with bounded auto-pruning commit history), and **Serializable (SSI)** (point read-set write-skew prevention + normalized range-scan phantom insertion defense), plus automatic retry execution via `TransactionManager::execute()`.
  - Added Read-Your-Own-Writes (RYOW) point lookups, two-way linear merged range scans over uncommitted `write_set_` + pinned `ScanIterator` (preserving `offset`/`limit` pagination), RAII auto-rollback on scope exit, and SQL-standard nested savepoints (`set_savepoint`, `rollback_to_savepoint`, `release_savepoint`).
  - Built optional **Pessimistic 2PL** exclusive key locking (`put`, `remove`, `get_for_update`) backed by an $O(|V|)$ Wait-For-Graph (WFG) cycle detector for immediate multi-way deadlock abortion (`StatusCode::Aborted`) and configurable timeouts (`StatusCode::TimedOut`).
  - Implemented canonical little-endian `TxnWalBatch` (`"VTXB"`) binary framing inside Day 3's CRC32-C `WalRecordType::Batch` records, optional hardware `sync()` durability, and idempotent `recover_from_wal()` replay with `WalRecoveryMode::TruncateCorrupted` torn-tail repair.
  - Extended `types.hpp` (`Conflict`, `Aborted`, `TimedOut`), `FlushCoordinator` (`WriteBatchOp`, `apply_batch`, `advance_sequence_to`), `MergeIterator` (`min_preserved_snapshot`), and `CompactionEngine` (`set_snapshot_watermark_callback`) so active MVCC snapshots survive live L0 $\rightarrow$ L1 $\rightarrow$ L2 compactions and obsolete versions are automatically garbage-collected once snapshots release.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, `README.md`, and `ROADMAP.md` to version `0.22.0`.
- **Test Suite (`tests/test_transaction.cpp`):**
  - `test_acid_atomicity_ryow_and_savepoints`
  - `test_mvcc_snapshot_isolation_and_read_committed`
  - `test_serializable_ssi_write_skew_and_phantoms`
  - `test_pessimistic_locking_deadlock_detection_and_timeout`
  - `test_wal_batch_codec_durability_and_crash_recovery`
  - `test_compaction_mvcc_snapshot_gc_watermark`
  - `test_concurrent_mvcc_readers_never_block_writers_stress`

---

### 🟢 Day 23: 2026-12-22 — Vortex Wire Protocol (VWP)
- **Status:** Completed ✅
- **Milestone:** Zero-Copy Binary Framing, Built-In LZ77 & Gorilla Payload Compression, Incremental TCP/IPC Stream Reassembly & Full VortexDB Opcode Request Routing (`VwpRouter` + `VwpEngineDispatcher`).
- **Architectural Deliverables:**
  - Designed fixed 32-byte endian-safe binary frame header (`VwpFrameHeader`, magic `"VWP1"`, protocol v1, message role, opcode, flags, compression codec, `StatusCode`, 64-bit multiplexed `request_id`, wire & raw payload sizes, and masked Castagnoli CRC32-C over header + wire payload) (`include/vortex/wire_protocol.hpp`, `src/wire_protocol.cpp`).
  - Engineered zero-copy wire readers (`VwpFrameView`, `VwpBufferReader`, `VwpPutRequestView`) returning direct `std::string_view` / `std::span` slices into incoming socket/IPC buffers without heap copies, alongside reusable single-buffer `VwpBufferWriter`.
  - Implemented built-in zero-dependency **LZ4-style LZ77** hash-table block compression (`vwp_compress_lz77` / `vwp_decompress_lz77`) with >99% overlapping RLE compression, automatic uncompressed fallback for incompressible payloads, and strict DoS/zip-bomb bounds checks, plus native **Gorilla** time-series wire telemetry compression (`vwp_compress_gorilla_points` / `vwp_decompress_gorilla_points`) achieving >80% telemetry wire reduction.
  - Built incremental `VwpStreamDecoder` reassembling arbitrary TCP/IPC fragmentation (1-byte trickles, split headers, coalesced pipelined batches) with amortized $O(1)$ cursor compaction, zero-copy `drain_views()`, and configurable receive buffer limits.
  - Built typed wire codecs for all core VortexDB operations (`Ping`, `Handshake`, `Stats`, `Put`, `Get`, `Delete`, `BatchWrite`, `Scan`, `Rollup`, `TelemetryIngest`, `VectorSearch`, `TxnBegin`, `TxnCommit`, `TxnRollback`, `Error`).
  - Implemented thread-safe `VwpRouter` (opcode dispatch table, pre-dispatch middleware hooks, pipelined `process_stream_chunk()`, automatic `VwpMessageType::Error` envelopes, compression & latency telemetry) and `VwpEngineDispatcher` bridging VWP directly to `TransactionManager` (including connection-owned stateful ACID MVCC sessions with per-transaction locking and `close_connection_sessions()` disconnect rollback), `QueryEngine`, `RollupEngine`, and `HybridQueryPlanner`.
  - Updated `CMakeLists.txt`, `include/vortex/vortex.hpp`, `build.bat`, `README.md`, and `ROADMAP.md` to version `0.23.0`.
- **Test Suite (`tests/test_wire_protocol.cpp`):**
  - `test_header_framing_zero_copy_views_and_checksums`
  - `test_lz77_and_gorilla_wire_compression`
  - `test_stream_decoder_fragmentation_and_pipelining`
  - `test_router_middleware_unknown_opcodes_and_error_envelopes`
  - `test_engine_dispatcher_end_to_end_mvcc_sessions_and_disconnect_cleanup`
  - `test_engine_dispatcher_gorilla_telemetry_rollup_and_hybrid_vector_rpc`
  - `test_concurrent_multiclient_wire_pipeline_stress`


---

### 🟢 Day 24: 2026-12-24 — Embedded C API & Fluent C++20 Client Builder
- **Status:** Completed ✅
- **Milestone:** Stable ISO C11 ABI (`vortexdb.h`) for Foreign-Language FFI & Modern C++20 Embedded `VortexDB` Facade with Monadic `Result<T>` and Fluent Query/Write/Vector/Transaction Builders.
- **Architectural Deliverables:**
  - Implemented unified embedded database facade `VortexDB` (`include/vortex/client.hpp`, `src/client.cpp`) coordinating `BlockCache`, `CompactionEngine`, `FlushCoordinator`, `QueryEngine`, `RollupEngine`, `TransactionManager`, optional `HnswIndex` + `HybridQueryPlanner` (guarded by `std::shared_mutex` for concurrent vector reads alongside serialized vector mutations), and on-demand `VwpEngineDispatcher` wiring in strict reverse-dependency teardown order.
  - Designed exception-free C++20 `Result<T>` supporting move-only handles (`std::unique_ptr<VortexDB>`, `Transaction`, `ManagedSnapshot`, `ScanIterator`) with monadic `.transform()`, `.and_then()`, and `.value_or()` combinators.
  - Engineered 8 idiomatic fluent builders: `VortexDBBuilder`, `WriteBatchBuilder` (KV + Float64LE/Float32LE + LSM vector payloads), `TelemetryIngestBuilder` (raw points + Gorilla block ingestion), `ScanQueryBuilder` (bounds, exclusive endpoints, pagination, streaming `for_each`, zero-copy `cursor`), `RollupQueryBuilder` (tumbling/sliding, multi-series, Gorilla stream export), `VectorUpsertBuilder` (with optional correlated LSM metric writes), `HybridQueryBuilder` (temporal windows, tag bitmasks, LSM metric/rollup joins, score fusion, `EXPLAIN`), and `TransactionBuilder` (Isolation/Concurrency overrides + automatic conflict-retry `run()`).
  - Added full durable directory persistence & restart recovery: extended `CompactionEngine::recover_from_data_dir()` (`include/vortex/compaction.hpp`, `src/compaction.cpp`) to recover persisted `L<level>_<filenum>.sst` files without filename collisions, paired with WAL batch replay and atomic CRC32-C checksummed `vectors.vtxhnsw` + `vectors.vtxmeta` manifests.
  - Engineered stable ISO C99/C11 ABI (`include/vortex/vortexdb.h`, top-level `include/vortexdb.h`, `src/c_api.cpp`) ready for Python `ctypes`/`cffi` (Day 29), Rust, Go, and pure C callers: `VORTEX_API` export macros, fixed-width ABI enums, `struct_size`-versioned structs initialized by `vortex_*_default()`, zero-exception `extern "C"` boundary, thread-local `vortex_last_error_message()`, binary-safe `vortex_bytes_t`, opaque handles (`vortex_db_t`, `vortex_write_batch_t`, `vortex_scan_iter_t`, `vortex_txn_t`, `vortex_snapshot_t`), and full CRUD/Batch/Scan/Rollup/Vector/Hybrid/MVCC API coverage.
  - Enabled C11 + C++20 builds in `CMakeLists.txt`, updated `include/vortex/vortex.hpp`, `build.bat`, `README.md`, and `ROADMAP.md` to version `0.24.0`.
- **Test Suites (`tests/test_client_builder.cpp` & pure C11 `tests/test_c_api.c`):**
  - C++20 (`ClientBuilderTest`):
    - `test_fluent_builder_lifecycle_crud_and_monadic_result`
    - `test_write_batch_scan_builder_and_gorilla_telemetry`
    - `test_rollup_builder_tumbling_sliding_and_gorilla_stream`
    - `test_acid_mvcc_transactions_savepoints_snapshots_and_retries`
    - `test_vector_and_hybrid_query_builder_with_lsm_and_rollup_joins`
    - `test_persistence_checkpoint_reopen_wal_and_wire_dispatcher`
    - `test_concurrent_embedded_workload_stress`
  - Pure C11 (`CApiTest`):
    - `test_c_version_abi_and_error_diagnostics`
    - `test_c_crud_binary_payloads_and_write_batches`
    - `test_c_scan_cursor_and_rollup_analytics`
    - `test_c_acid_mvcc_transactions_savepoints_and_snapshots`
    - `test_c_vector_hybrid_search_explain_and_persistence`


---

### 🟢 Day 25: 2026-12-25 — Async TCP / IPC Server Daemon
- **Status:** Completed ✅
- **Milestone:** Native Cross-Platform Asynchronous I/O Reactor (**Win32 IOCP** / **Linux `epoll`** / **macOS `kqueue`**), Dual TCP & Local IPC Multiplexing, Bounded `WorkerThreadPool` Per-Connection Strand Execution, Persistent `VwpTransportClient`, Thread-Safe `ConnectionPool`, and Standalone `vortexd` Server Daemon.
- **Architectural Deliverables:**
  - Implemented `AsyncServer`, `AsyncServerConfig`, `AsyncServerStats`, `WorkerThreadPool`, `ThreadPoolStats`, `VwpEndpoint`, `VwpTransportClient`, `ConnectionPool`, `ConnectionPoolConfig`, `ConnectionPoolStats`, and RAII `PooledConnection` (`include/vortex/server.hpp`, `src/server.cpp`).
  - Engineered three native zero-dependency platform event loops cleanly encapsulated behind PIMPL with zero OS header leakage in public headers:
    - **Windows (`Win32-IOCP`):** `CreateIoCompletionPort` + `GetQueuedCompletionStatus` + `PostQueuedCompletionStatus` multiplexing Winsock2 overlapped `AcceptEx`/`WSARecv`/`WSASend` TCP sockets AND overlapped Win32 Named Pipes (`\\.\pipe\...` with multi-instance accept backlog) on the same completion port, with safe shutdown drain of all pending `OVERLAPPED` contexts.
    - **Linux (`Linux-epoll`):** `epoll_create1(EPOLL_CLOEXEC)` + `eventfd` wakeup + non-blocking `AF_INET` TCP and `AF_UNIX` stream sockets with `MSG_NOSIGNAL` and dynamic `EPOLLOUT` arming.
    - **macOS/BSD (`macOS-kqueue`):** `kqueue`/`kevent` with `EVFILT_USER` (`NOTE_TRIGGER`) wakeup, `SO_NOSIGPIPE`, and dynamic `EVFILT_WRITE` arming across TCP and `AF_UNIX` IPC sockets.
  - Built bounded-backpressure `WorkerThreadPool` paired with **per-connection serialized execution strands** (fair batch quantum), guaranteeing strict FIFO execution for pipelined VWP batches and stateful ACID MVCC transactions on each connection while executing independent connections in parallel across worker threads.
  - Implemented automatic disconnect & idle-reaper session cleanup invoking `VwpEngineDispatcher::close_connection_sessions()` strictly after in-flight strands exit (preventing leaked MVCC transactions or pessimistic locks), connection limit enforcement (`max_connections`), slow-consumer outbound caps, and structured `VwpMessageType::Error` framing + stream isolation on wire corruption.
  - Built persistent TCP/IPC `VwpTransportClient` (timed non-blocking connect, coalesced `call_pipelined()`, LZ77 wire compression, and full typed VortexDB RPC helpers) and thread-safe `ConnectionPool` supporting `warm_up()`, LIFO socket reuse, timed blocking `acquire()`, VWP `Ping` health checks, idle TTL eviction, and RAII `PooledConnection::invalidate()`.
  - Shipped standalone `vortexd` server daemon binary (`src/vortexd_main.cpp`) with CLI options for persistent/in-memory storage, TCP/IPC dual-binding, HNSW vector indexing, LZ77 wire compression, and clean `SIGINT`/`SIGTERM`/Win32 console-ctrl checkpoint shutdown.
  - Linked `ws2_32` on Windows and added `vortexd` + `AsyncServerTest` in `CMakeLists.txt`, updated `build.bat`, `include/vortex/vortex.hpp`, `include/vortex/vortexdb.h`, `src/client.cpp`, `src/c_api.cpp`, `tests/test_c_api.c`, `README.md`, and `ROADMAP.md` to version `0.25.0`.
- **Test Suite (`tests/test_server.cpp` — 26th CTest target):**
  - `test_worker_thread_pool_distribution_and_backpressure`
  - `test_async_tcp_server_full_vwp_rpc_and_pipelining`
  - `test_async_ipc_transport_named_pipe_or_unix_socket`
  - `test_stateful_mvcc_transactions_and_disconnect_cleanup`
  - `test_connection_pool_reuse_limits_health_checks_and_recovery`
  - `test_connection_limits_idle_timeout_and_protocol_corruption`
  - `test_high_concurrency_async_server_stress_and_throughput`


---

### 🟢 Day 26: 2026-12-25 — Interactive REPL CLI (`vortex-cli`)
- **Status:** Completed ✅
- **Milestone:** Dual-Mode Interactive REPL Engine (`CliReplEngine`), Multi-Format Tabular Renderer (`Table`/`Compact`/`CSV`/`JSON`), Real-Time Engine & Daemon Statistics (`STATS`/`WATCH STATS`), Constant-Memory Streaming CSV/JSON/NDJSON Telemetry File Ingestor (`TelemetryStreamIngestor`), and Standalone `vortex-cli` Binary.
- **Architectural Deliverables:**
  - Implemented `CliReplEngine`, `TableFormatter`, `TelemetryStreamIngestor`, `tokenize_cli_line`, `CliConfig`, `CliCommandResult`, `TelemetryIngestOptions`, and `IngestReport` (`include/vortex/cli.hpp`, `src/cli.cpp`).
  - Built shell-grade command tokenizer supporting raw single-quoted strings `'...'`, escape-aware double-quoted strings `"..."`, bracketed vector literals `[v1, v2, ...]`, SQL `--` and `#` comments, and optional statement semicolons.
  - Engineered zero-dependency `TableFormatter` rendering aligned box-bordered ASCII tables (with optional ANSI color headers & column truncation), borderless compact views, RFC 4180 escaped CSV, and RFC 8259 escaped JSON arrays.
  - Built dual-mode interactive REPL operating seamlessly over embedded in-memory / persistent disk `VortexDB` instances AND live remote TCP / local OS IPC `vortexd` daemons (`OPEN`, `CONNECT`, `CONNECT IPC`, `DISCONNECT`), supporting `PUT`/`PUT_F64`/`GET`/`DEL`, paginated `SCAN`, tumbling & sliding `ROLLUP`, `VECTOR INIT|PUT|GET|DEL|SEARCH` with Cost-Based Hybrid `EXPLAIN`, stateful ACID MVCC `BEGIN`/`SAVEPOINT`/`ROLLBACK TO`/`RELEASE`/`COMMIT`/`ROLLBACK` with live `(txn#N)>` prompt indication, `STATS`/`WATCH STATS`, `PING`, `FLUSH`/`COMPACT`/`CHECKPOINT`, `HISTORY`, and `SOURCE` script files.
  - Engineered constant-memory streaming `TelemetryStreamIngestor` featuring an RFC 4180 CSV/TSV parser (header auto-mapping, quoted fields, custom delimiters, headerless mode, vector columns) and a hand-written zero-dependency streaming RFC 8259 JSON parser supporting NDJSON / JSON Lines, streaming JSON arrays `[ {...}, ... ]`, and wrapped `{"points": [...]}` payloads with batched Gorilla wire compression, live progress callbacks, and `SKIP_ERRORS` fault tolerance.
  - Shipped standalone `vortex-cli` executable (`src/vortex_cli_main.cpp`) with automatic TTY detection, interactive REPL loop, one-shot `-e`/`--exec`, `--script`, and direct `--ingest` command-line automation flags.
  - Added `src/cli.cpp`, `vortex-cli`, and `CliReplTest` (27th CTest target) to `CMakeLists.txt`, updated `build.bat`, `include/vortex/vortex.hpp`, `include/vortex/vortexdb.h`, `src/client.cpp`, `src/c_api.cpp`, `tests/test_c_api.c`, `README.md`, and `ROADMAP.md` to version `0.26.0`.
- **Test Suite (`tests/test_cli.cpp` — 27th CTest target):**
  - `test_tokenizer_and_table_formatters`
  - `test_embedded_repl_crud_scan_rollup_and_stats`
  - `test_embedded_repl_acid_mvcc_transactions_and_savepoints`
  - `test_embedded_repl_vector_and_hybrid_explain_search`
  - `test_streaming_csv_telemetry_ingest_and_error_recovery`
  - `test_streaming_json_and_ndjson_telemetry_ingest`
  - `test_remote_repl_and_streaming_ingest_over_live_async_server`


---

### 🟢 Day 27: 2026-12-26 — Fault-Injection & Disaster Recovery Testing
- **Status:** Completed ✅
- **Milestone:** Deterministic Storage Fault Injector (`FaultInjector`), Sudden Power-Loss Simulator (`PowerLossSimulator`), Deep Block-by-Block Integrity Scrubber (`IntegrityVerifier`), Automated Disaster Recovery & Block-Level SSTable Salvage Engine (`DisasterRecoveryManager`), and Multi-Generation Seeded Stateful `ChaosFuzzer`.
- **Architectural Deliverables:**
  - Implemented `ChaosRng`, `FaultInjector`, `PowerLossSimulator`, `IntegrityVerifier`, `DisasterRecoveryManager`, and `ChaosFuzzer` (`include/vortex/fault_injection.hpp`, `src/fault_injection.cpp`) with human-readable diagnostic report formatters (`format_integrity_report`, `format_recovery_report`, `format_chaos_report`).
  - Engineered 10 deterministic WAL crash/corruption injectors (`TruncateMidHeader`, `TruncateMidPayload`, `ZeroFillTail`, `BitFlipHeaderLength`, `BitFlipHeaderChecksum`, `BitFlipRecordType`, `BitFlipPayload`, `PhantomGarbageTail`, `CorruptMidLogRecord`, `TornMultiRecordTail`), 12 structural SSTable corruption injectors guided by physical block-layout parsing (`inspect_sstable_layout`: footer magic/version/CRC, meta-index, top-level index, Level-2 sub-index partitions, Bloom filter, targeted data-block payload/trailer, mid-block truncation, and 512B sector zeroing), plus orphan `.tmp` artifact injection.
  - Built live `PowerLossSimulator::capture_crash_snapshot()` cloning raw on-disk database images while `VortexDB` and open uncommitted MVCC transactions remain active (authentically dropping unflushed MemTable RAM without invoking `close()`).
  - Engineered read-only `IntegrityVerifier` scrubbing every WAL frame and inner `TxnWalBatch`, every SSTable footer/meta/index/sub-index/Bloom/data-block CRC32-C + restart array + monotonic key sort order, Levelled non-overlapping invariants, orphan `.tmp` files, and persisted HNSW/vector metadata manifests.
  - Built automated `DisasterRecoveryManager` supporting stale `.tmp` cleanup, WAL torn-tail & malformed inner-batch truncation, three SSTable recovery policies (`FailFast`, `QuarantineOnly`, `SalvageAndQuarantine` extracting all intact CRC-verified data blocks into verified replacement SSTables), sequence-exact **lossless WAL backfill** restoring keys lost to damaged SSTable blocks/files, corrupted vector quarantine isolating LSM data from vector bitrot, and verified post-recovery `VortexDB::open()` replay.
  - Built multi-generation stateful `ChaosFuzzer` executing randomized CRUD, multi-key `WriteBatch`, ACID MVCC transactions with savepoints/rollbacks, Gorilla telemetry ingest, flushes, compactions, vector checkpoints, sudden power losses, and fault injections verified exhaustively (point + full scan + deleted + uncommitted sentinel checks) against an exact reference oracle.
  - Hardened core engine corruption propagation in `src/sstable.cpp` (`SSTableReader::Iterator::seek_to_first`, `seek`, and `skip_empty_data_blocks_forward` now strictly propagate child `BlockReader::Iterator` corruption statuses) and `src/wal.cpp` (`WalReader::next_record` now checks and propagates `truncate_at()` I/O statuses).
  - Added `src/fault_injection.cpp` and `FaultInjectionTest` (28th CTest target) to `CMakeLists.txt`, updated `build.bat`, `include/vortex/vortex.hpp`, `include/vortex/vortexdb.h`, `src/client.cpp`, `src/c_api.cpp`, `src/cli.cpp`, `tests/test_c_api.c`, `README.md`, and `ROADMAP.md` to version `0.27.0`.
- **Test Suite (`tests/test_fault_injection.cpp` — 28th CTest target):**
  - `test_wal_fault_matrix_and_automated_repair`
  - `test_sstable_layout_deep_scrub_and_all_12_fault_modes`
  - `test_block_level_sstable_salvage_and_lossless_wal_backfill`
  - `test_sudden_power_loss_unflushed_memtable_and_acid_atomicity`
  - `test_corrupted_vector_index_and_metadata_disaster_recovery`
  - `test_seeded_chaos_fuzzer_multi_generation_wal_and_power_loss`
  - `test_seeded_chaos_fuzzer_combined_sstable_wal_and_vector_disasters`


---

### 🟢 Day 28: 2026-12-27 — 1,000,000 Writes/Sec Benchmark Suite & Sanitizer Verification
- **Status:** Completed ✅
- **Milestone:** Multi-Threaded Stress & Latency Benchmark Harness (`BenchmarkSuite`, `LatencyHistogram`, `vortex-bench`), Built-In Zero-Dependency Folded & SVG `FlamegraphProfiler`, and Automated ASan + UBSan + LeakSanitizer CI Verification.
- **Architectural Deliverables:**
  - Implemented `LatencyHistogram` (lock-free thread-private nanosecond recording with `merge()` and exact min/mean/stddev/p50/p95/p99/p99.9/max quantile calculation), `FlamegraphProfiler` + `ScopedProfileFrame` (thread-local stack capture exporting standard Brendan Gregg `.folded` stacks and standalone self-contained `.svg` flamegraphs), and `BenchmarkSuite` (`include/vortex/benchmark.hpp`, `src/benchmark.cpp`).
  - Built 6 multi-threaded benchmark & stress engines: sharded lock-free `SkipListMemTable` + `ArenaAllocator` write stress (`--full` 1,000,000 writes preset), end-to-end `VortexDB` MVCC batched write throughput, concurrent `get_f64` point-query and 64-point range-scan latency harnesses, Gorilla TS+Float64 encode/decode codec benchmark, concurrent HNSW + temporal-window hybrid vector search benchmark, and mixed RW + MVCC transactions + savepoints + pinned snapshots stress test.
  - Shipped standalone `vortex-bench` CLI binary (`src/vortex_bench_main.cpp`) with `--full`, `--quick`, `--suite`, `--threads`, `--writes`, `--batch-size`, `--disk`, `--sync-wal`, `--json`, `--flamegraph`, and `--flamegraph-svg` flags, plus structured ASCII table and JSON formatters.
  - Added `VORTEX_ENABLE_SANITIZERS` CMake option (`-fsanitize=address,undefined -fno-omit-frame-pointer`), `scripts/profile_flamegraph.sh` (`builtin`/`asan`/`valgrind`/`perf` modes), `BenchmarkSuiteTest` (30th CTest target), and dedicated `asan-ubsan-leak-check` + Linux Release `vortex-bench --full` CI verification in `.github/workflows/ci.yml`.
- **Test Suite (`tests/test_benchmark.cpp` — 30th CTest target):**
  - `test_latency_histogram_exact_percentiles_and_thread_merge`
  - `test_flamegraph_profiler_folded_and_svg_export`
  - `test_multithreaded_sharded_memtable_write_throughput`
  - `test_multithreaded_vortexdb_batched_writes_and_query_latencies`
  - `test_gorilla_and_hybrid_vector_benchmark_runners`
  - `test_mixed_rw_mvcc_stress_leak_and_race_safety`
  - `test_report_formatters_table_and_json`


---

### 🟢 Day 29: 2026-12-27 — Python C-FFI Bindings (`vortexdb-py`) & Documentation
- **Status:** Completed ✅
- **Milestone:** Cross-Platform Shared C11 ABI Library (`vortexdb_shared`), Zero-Dependency PEP 621 Python `ctypes` Package (`vortexdb-py`), Comprehensive API Reference Manuals & Runnable Examples, and Cross-Platform CTest CI Integration.
- **Architectural Deliverables:**
  - Refactored `CMakeLists.txt` to split engine objects into a position-independent `vortexdb_core` static target reused by both static `vortexdb` and shared `vortexdb_shared` (`OUTPUT_NAME "vortexdb_c"` → `vortexdb_c.dll` / `libvortexdb_c.so` / `libvortexdb_c.dylib`) with `VORTEX_BUILD_SHARED` exports and hidden C++ symbol visibility.
  - Built zero-dependency PEP 621 Python package `vortexdb-py` (`python/pyproject.toml`, `python/README.md`, `python/vortexdb/`):
    - `python/vortexdb/_ffi.py`: Exact 1:1 `ctypes.Structure` definitions for all 13 C11 ABI structs (`VortexOptions`, `VortexScanOptions`, `VortexRollupOptions`, `VortexTxnOptions`, `VortexHybridQuery`, `VortexDbStats`, `VortexBytes`, `VortexDatapoint`, `VortexScanEntryView`, `VortexRollupBucket`, `VortexRollupResult`, `VortexHybridHit`, `VortexHybridResult`), strict `argtypes`/`restype` binding for all 61 exported C functions, ABI version check (`VORTEX_C_ABI_VERSION == 1`), and automatic cross-platform library discovery (`VORTEXDB_LIB_PATH`, repo `build/`, package paths, OS loader).
    - `python/vortexdb/exceptions.py`: Typed exception hierarchy (`VortexError`, `VortexNotFoundError`, `VortexAlreadyExistsError`, `VortexInvalidArgumentError`, `VortexCorruptionError`, `VortexIOError`, `VortexOutOfMemoryError`, `VortexNotSupportedError`, `VortexConflictError`, `VortexAbortedError`, `VortexTimeoutError`, `VortexLibraryNotFoundError`) pulling thread-local diagnostics from `vortex_last_error_message()`.
    - `python/vortexdb/types.py`: Pythonic `IntEnum`s and frozen dataclasses (`DatabaseOptions`, `ScanOptions`, `ScanEntry`, `RollupOptions`, `RollupBucket`, `TransactionOptions`, `HybridQuery`, `HybridHit`, `HybridResult`, `DatabaseStats`).
    - `python/vortexdb/client.py`: High-level `VortexDB`, `WriteBatch`, `ScanIterator`, `Transaction`, `Savepoint`, and `Snapshot` classes with deterministic RAII context managers, binary-safe buffers (preserving embedded NUL bytes), streaming range scans, tumbling/sliding rollups, HNSW + Hybrid `EXPLAIN`/search, and ACID MVCC transactions with nested savepoints.
  - Authored three comprehensive documentation manuals (`docs/API_REFERENCE_PYTHON.md`, `docs/API_REFERENCE_C_CPP.md`, `docs/EXAMPLES_GUIDE.md`) and three runnable Python example programs (`python/examples/01_telemetry_and_rollups.py`, `02_hybrid_vector_search.py`, `03_acid_mvcc_transactions.py`).
  - Added `PythonCffiBindingsTest` (29th CTest target) to `CMakeLists.txt`, wired `actions/setup-python@v5` in `.github/workflows/ci.yml`, updated `build.bat`, version constants (`0.29.0`), `README.md`, and `ROADMAP.md`.
- **Test Suite (`python/tests/test_abi_layout.py` & `python/tests/test_vortexdb_ffi.py` — 29th CTest target):**
  - Offline ABI layout, 64-bit struct-size & offset-0 `struct_size` checks, exception mapping, and NUL-safe buffer round-trip verification.
  - Live end-to-end FFI tests: version/ABI checks, binary-safe CRUD & `float64`, bulk ingest & paginated streaming scans, atomic `WriteBatch`, tumbling/multi-series rollups, HNSW vector CRUD + hybrid search + `EXPLAIN`, ACID MVCC transactions/savepoints/First-Committer-Wins conflicts/pessimistic `get_for_update`/pinned snapshots, and persistent disk reopen durability.


---

### 🟢 Day 30: 2026-12-27 — Production `v1.0.0` Release & 30-Day Retrospective
- **Status:** Completed ✅ — **30 / 30 Challenge Complete!**
- **Milestone:** Production `v1.0.0` Release, Cross-Platform Binary Distribution Workflow (`.github/workflows/release.yml`), and Comprehensive 30-Day Systems Engineering Retrospective (`docs/RETROSPECTIVE_30_DAYS.md`).
- **Architectural Deliverables:**
  - Promoted all version constants and ABI checks (`CMakeLists.txt`, `include/vortex/vortex.hpp`, `include/vortex/vortexdb.h`, `src/c_api.cpp`, `src/client.cpp`, `src/cli.cpp`, `tests/test_c_api.c`, `python/pyproject.toml`, `python/vortexdb/__init__.py`, `python/tests/test_vortexdb_ffi.py`) to production **`1.0.0`**.
  - Authored automated cross-platform release pipeline (`.github/workflows/release.yml`) packaging `vortexd`, `vortex-cli`, `vortex-bench`, `vortexdb_c` shared library, C11/C++20 headers, `vortexdb-py`, and `SHA256SUMS.txt` for Windows `x64`, Linux `x86_64`, and macOS `x86_64` on every `v*` tag.
  - Authored `docs/RETROSPECTIVE_30_DAYS.md` summarizing all 30 milestones, live CI performance numbers (`13.24M` sharded / `5.39M` MVCC writes/sec, `3.71M` point queries/sec), `30/30` cross-platform CTest verification, and `12/12` ASan/UBSan/LSan zero-leak verification.
  - Tagged and published GitHub Release **`v1.0.0`**.
