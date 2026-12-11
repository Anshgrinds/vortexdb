#pragma once

#include "block_cache.hpp"
#include "compaction.hpp"
#include "flush_coordinator.hpp"
#include "memtable.hpp"
#include "merge_iterator.hpp"
#include "sstable.hpp"
#include "types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

/**
 * @brief Storage tier that resolved a point query in short-circuit retrieval order.
 *
 * Retrieval precedence:
 *   ActiveMemTable -> ImmutableMemTable -> BlockCache -> SSTableL0 -> SSTableLevelled
 */
enum class ReadSource : uint8_t {
    None = 0,              ///< Key not found across any storage tier.
    ActiveMemTable = 1,    ///< Resolved directly from the lock-free active MemTable.
    ImmutableMemTable = 2, ///< Resolved from a frozen immutable MemTable pending flush.
    BlockCache = 3,        ///< Resolved from an SSTable purely via BlockCache hits (zero disk loads).
    SSTableL0 = 4,         ///< Resolved from an L0 SSTable after loading uncached block(s).
    SSTableLevelled = 5    ///< Resolved from an L1+ SSTable after loading uncached block(s).
};

/**
 * @brief Return a human-readable static string name for a ReadSource tier.
 */
[[nodiscard]] const char* read_source_name(ReadSource source) noexcept;

/**
 * @brief Options controlling point query and range scan visibility and caching behavior.
 */
struct ReadOptions {
    /// Maximum visible MVCC sequence number (UINT64_MAX = latest committed state).
    uint64_t snapshot_sequence{std::numeric_limits<uint64_t>::max()};

    /// When true and snapshot_sequence == UINT64_MAX with an attached FlushCoordinator,
    /// automatically pin the snapshot to FlushCoordinator::latest_sequence() for strict
    /// point-in-time isolation against concurrent writers.
    bool pin_snapshot_sequence{false};

    /// Verify block CRC32-C checksums on uncached SSTable reads.
    bool verify_checksums{true};

    /// Populate the shared BlockCache when SSTable reads miss in cache.
    /// Set false on large cold scans to prevent evicting hot point-query working sets.
    bool fill_cache{true};

    /// Include visible tombstone (EntryType::Delete) markers in range scans.
    /// Point queries always treat visible tombstones as Status::NotFound().
    bool include_tombstones{false};
};

/**
 * @brief Options controlling bounded range scans over (series_id, timestamp).
 */
struct ScanOptions {
    ReadOptions read_options{};  ///< Inherited MVCC snapshot and BlockCache policy.
    bool start_inclusive{true};  ///< Include start_key when true; strictly greater when false.
    bool end_inclusive{true};    ///< Include end_key when true; strictly less when false.
    size_t limit{0};             ///< Maximum entries to emit (0 = unlimited).
    size_t offset{0};            ///< Number of matching visible entries to skip before emitting.
};

/**
 * @brief Materialized key-value entry returned by QueryEngine point lookups and scans.
 */
struct QueryResult {
    UserKey key{};
    uint64_t sequence{0};
    std::string value;
    EntryType entry_type{EntryType::Put};
};

/**
 * @brief Detailed per-query execution trace for Get() diagnostics and verification.
 */
struct PointQueryTrace {
    ReadSource resolved_from{ReadSource::None};
    bool found{false};
    bool hit_tombstone{false};
    uint64_t resolved_sequence{0};
    uint64_t resolved_file_number{0};
    size_t resolved_level{0};

    size_t active_memtable_checked{0};
    size_t immutable_memtables_checked{0};
    size_t sstables_range_pruned{0};
    size_t sstables_sequence_pruned{0};
    size_t sstables_bloom_pruned{0};
    size_t sstables_searched{0};

    uint64_t block_cache_hits{0};
    uint64_t block_cache_misses{0};
    uint64_t latency_ns{0};
};

/**
 * @brief Detailed per-scan execution trace for Scan() diagnostics and pruning verification.
 */
struct ScanTrace {
    size_t active_memtable_sources{0};
    size_t immutable_memtable_sources{0};
    size_t l0_sstables_included{0};
    size_t l0_sstables_pruned{0};
    size_t levelled_sstables_included{0};
    size_t levelled_sstables_pruned{0};
    size_t total_merge_sources{0};

    uint64_t entries_returned{0};
    uint64_t duplicates_skipped{0};
    uint64_t tombstones_filtered{0};
    uint64_t invisible_versions_skipped{0};
    uint64_t block_cache_hits{0};
    uint64_t block_cache_misses{0};
    uint64_t latency_ns{0};
};

/**
 * @brief Cumulative thread-safe telemetry snapshot across all QueryEngine operations.
 */
struct QueryEngineStats {
    uint64_t point_queries{0};
    uint64_t point_hits{0};
    uint64_t point_misses{0};
    uint64_t point_tombstone_hits{0};

    uint64_t active_memtable_hits{0};
    uint64_t immutable_memtable_hits{0};
    uint64_t block_cache_resolved_hits{0};
    uint64_t sstable_l0_hits{0};
    uint64_t sstable_levelled_hits{0};

    uint64_t sstables_range_pruned{0};
    uint64_t sstables_sequence_pruned{0};
    uint64_t sstables_bloom_pruned{0};
    uint64_t sstables_searched{0};
    uint64_t multi_get_batches{0};

    uint64_t range_scans{0};
    uint64_t range_entries_scanned{0};
    uint64_t range_sstables_included{0};
    uint64_t range_sstables_pruned{0};

    uint64_t total_point_latency_ns{0};
    uint64_t total_scan_latency_ns{0};

    [[nodiscard]] double point_hit_rate() const noexcept {
        return point_queries == 0
                   ? 0.0
                   : static_cast<double>(point_hits) / static_cast<double>(point_queries);
    }

    [[nodiscard]] double memtable_short_circuit_rate() const noexcept {
        return point_queries == 0
                   ? 0.0
                   : static_cast<double>(active_memtable_hits + immutable_memtable_hits) /
                         static_cast<double>(point_queries);
    }

    [[nodiscard]] double avg_point_latency_us() const noexcept {
        return point_queries == 0
                   ? 0.0
                   : (static_cast<double>(total_point_latency_ns) / 1000.0) /
                         static_cast<double>(point_queries);
    }

    [[nodiscard]] double avg_scan_latency_us() const noexcept {
        return range_scans == 0
                   ? 0.0
                   : (static_cast<double>(total_scan_latency_ns) / 1000.0) /
                         static_cast<double>(range_scans);
    }
};

/**
 * @brief Shared per-scan BlockCache hit/miss accumulator for child SSTable iterators.
 */
struct ScanCacheCounters {
    uint64_t hits{0};
    uint64_t misses{0};
};

/**
 * @brief Lazy concatenating iterator over sorted, strictly non-overlapping SSTables
 *        within a single Levelled LSM level (L1, L2, ...).
 *
 * Reduces k-way MergeIterator heap fan-in from O(total L1+ SSTables) to O(1) per level
 * and avoids opening or reading SSTables beyond the scan limit or range.
 */
class ConcatenatingLevelIterator final : public InternalIterator {
public:
    explicit ConcatenatingLevelIterator(
        std::vector<TableFileMeta> sorted_files,
        bool fill_cache = true,
        std::shared_ptr<ScanCacheCounters> cache_counters = nullptr) noexcept;

    [[nodiscard]] bool valid() const noexcept override { return valid_ && status_.ok(); }
    [[nodiscard]] Status status() const noexcept override { return status_; }

    void seek_to_first() override;
    void seek(const MemTableKey& target) override;
    void next() override;

    [[nodiscard]] const MemTableKey& key() const noexcept override { return current_key_; }
    [[nodiscard]] std::string_view value() const noexcept override { return current_iter_->value(); }
    [[nodiscard]] EntryType entry_type() const noexcept override {
        return current_iter_->entry_type();
    }

    [[nodiscard]] size_t file_count() const noexcept { return files_.size(); }

private:
    void sync_cache_delta() noexcept;
    bool open_file_at(size_t index);
    void sync_current_or_advance();

    std::vector<TableFileMeta> files_;
    bool fill_cache_{true};
    std::shared_ptr<ScanCacheCounters> cache_counters_;

    size_t file_index_{0};
    std::unique_ptr<SSTableReader::Iterator> current_iter_;
    uint64_t last_iter_hits_{0};
    uint64_t last_iter_misses_{0};

    MemTableKey current_key_{};
    bool valid_{false};
    Status status_{Status::OK()};
};

/**
 * @brief Point-in-time pinned read view across Active MemTable, Immutable MemTables,
 *        and all LSM SSTable levels.
 *
 * Captured in linearizable order (FlushCoordinator MemTables first, CompactionEngine
 * LevelSnapshot second) so concurrent background flushes and compactions can never create
 * a visibility gap or delete an in-use SSTable.
 */
struct ReadSnapshot {
    uint64_t snapshot_sequence{std::numeric_limits<uint64_t>::max()};
    CompactionStrategy strategy{CompactionStrategy::Levelled};
    std::shared_ptr<const SkipListMemTable> active_memtable;
    std::vector<std::shared_ptr<const SkipListMemTable>> immutable_memtables;
    LevelSnapshot level_snapshot;
    std::vector<TableFileMeta> extra_sstables;
};

/**
 * @brief Streaming range scan cursor pinned to a point-in-time ReadSnapshot.
 *
 * Yields deduplicated, MVCC-visible entries in strictly ascending (series_id, timestamp)
 * order with zero-copy string_view payload access and optional offset/limit pagination.
 */
class ScanIterator {
public:
    ScanIterator() noexcept = default;
    ~ScanIterator() = default;

    ScanIterator(const ScanIterator&) = delete;
    ScanIterator& operator=(const ScanIterator&) = delete;
    ScanIterator(ScanIterator&&) noexcept = default;
    ScanIterator& operator=(ScanIterator&&) noexcept = default;

    [[nodiscard]] bool valid() const noexcept {
        return !limit_reached_ && merge_iter_ != nullptr && merge_iter_->valid() && status_.ok();
    }

    [[nodiscard]] Status status() const noexcept {
        if (!status_.ok()) {
            return status_;
        }
        return merge_iter_ != nullptr ? merge_iter_->status() : Status::OK();
    }

    /**
     * @brief Advance cursor to the next visible entry within the scan range and limit.
     */
    void next();

    [[nodiscard]] UserKey key() const noexcept {
        const MemTableKey& k = merge_iter_->key();
        return UserKey{k.series_id, k.timestamp};
    }

    [[nodiscard]] const MemTableKey& internal_key() const noexcept { return merge_iter_->key(); }
    [[nodiscard]] uint64_t sequence() const noexcept { return merge_iter_->key().sequence; }
    [[nodiscard]] std::string_view value() const noexcept { return merge_iter_->value(); }
    [[nodiscard]] EntryType entry_type() const noexcept { return merge_iter_->entry_type(); }

    /**
     * @brief Materialize the current entry into a QueryResult value object.
     */
    [[nodiscard]] QueryResult current_result() const;

    /**
     * @brief Collect current trace metrics (pruning counts, MergeStats, BlockCache hits/misses).
     */
    [[nodiscard]] ScanTrace trace() const noexcept;

    [[nodiscard]] uint64_t entries_advanced() const noexcept { return entries_advanced_; }

private:
    friend class QueryEngine;

    ScanIterator(ReadSnapshot snapshot,
                 std::unique_ptr<MergeIterator> merge_iter,
                 std::shared_ptr<ScanCacheCounters> cache_counters,
                 ScanTrace base_trace,
                 size_t limit,
                 Status initial_status = Status::OK()) noexcept;

    // Declared before merge_iter_ so merge_iter_ is always destroyed while snapshot_ is alive.
    ReadSnapshot snapshot_{};
    std::shared_ptr<ScanCacheCounters> cache_counters_;
    std::unique_ptr<MergeIterator> merge_iter_;
    ScanTrace base_trace_{};
    size_t limit_{0};
    uint64_t entries_advanced_{0};
    bool limit_reached_{false};
    Status status_{Status::OK()};
};

/**
 * @brief Flexible source wiring descriptor for QueryEngine.
 *
 * Supports live LSM wiring (FlushCoordinator + CompactionEngine + BlockCache) as well as
 * standalone MemTable/SSTable testing and read-only snapshots.
 */
struct QueryEngineSources {
    const FlushCoordinator* flush_coordinator{nullptr};
    const CompactionEngine* compaction_engine{nullptr};
    std::shared_ptr<BlockCache> block_cache{nullptr};

    /// Optional standalone sources (checked in precedence order when flush_coordinator /
    /// compaction_engine are absent or augmented).
    std::shared_ptr<const SkipListMemTable> active_memtable{nullptr};
    std::vector<std::shared_ptr<const SkipListMemTable>> immutable_memtables;
    std::vector<std::shared_ptr<const SSTableReader>> extra_sstables;
};

/**
 * @brief Unified Point Query & Range Scan Execution Pipeline for VortexDB.
 *
 * Coordinates lock-free active MemTable reads, immutable MemTable snapshots,
 * shared LRU/2Q BlockCache hits, Bloom-filter negative pruning, O(log F) Levelled
 * binary search, and k-way streaming range scans with O(1)-per-level L1+ fan-in.
 *
 * Point Query Short-Circuit Order:
 *   1. Active SkipListMemTable (O(log N) lock-free)
 *   2. Immutable MemTable Snapshots (newest -> oldest)
 *   3. Shared BlockCache + L0 SSTables (newest -> oldest, range + sequence + Bloom pruned)
 *   4. Shared BlockCache + L1..LN SSTables (O(log F) binary search in Levelled mode,
 *      newest -> oldest in SizeTiered mode, range + sequence + Bloom pruned)
 */
class QueryEngine {
public:
    QueryEngine(const FlushCoordinator* flush_coordinator,
                const CompactionEngine* compaction_engine,
                std::shared_ptr<BlockCache> block_cache = nullptr);

    explicit QueryEngine(QueryEngineSources sources);
    ~QueryEngine() = default;

    QueryEngine(const QueryEngine&) = delete;
    QueryEngine& operator=(const QueryEngine&) = delete;
    QueryEngine(QueryEngine&&) = delete;
    QueryEngine& operator=(QueryEngine&&) = delete;

    /**
     * @brief Capture a consistent, pinned point-in-time ReadSnapshot across all LSM tiers.
     *
     * If `snapshot_sequence == UINT64_MAX` and a FlushCoordinator is attached, the snapshot
     * pins `flush_coordinator->latest_sequence()` when `pin_latest_sequence` is true, or keeps
     * `UINT64_MAX` for unbounded latest reads.
     */
    [[nodiscard]] ReadSnapshot capture_snapshot(
        uint64_t snapshot_sequence = std::numeric_limits<uint64_t>::max(),
        bool pin_latest_sequence = false) const;

    // -------------------------------------------------------------------------
    // Point Query API (Get / Exists / MultiGet)
    // -------------------------------------------------------------------------

    [[nodiscard]] Status get(const UserKey& key,
                             std::string& out_value,
                             ReadOptions options = {},
                             PointQueryTrace* out_trace = nullptr) const;

    [[nodiscard]] Status get(uint64_t series_id,
                             Timestamp ts,
                             std::string& out_value,
                             ReadOptions options = {},
                             PointQueryTrace* out_trace = nullptr) const;

    [[nodiscard]] Status get(const UserKey& key,
                             QueryResult& out_result,
                             ReadOptions options = {},
                             PointQueryTrace* out_trace = nullptr) const;

    [[nodiscard]] Status get_with_snapshot(const ReadSnapshot& snapshot,
                                           const UserKey& key,
                                           std::string& out_value,
                                           ReadOptions options = {},
                                           PointQueryTrace* out_trace = nullptr) const;

    [[nodiscard]] bool exists(uint64_t series_id,
                              Timestamp ts,
                              ReadOptions options = {}) const;

    /**
     * @brief Execute a batch of point lookups against a single consistent ReadSnapshot.
     */
    [[nodiscard]] std::vector<Status> multi_get(
        const std::vector<UserKey>& keys,
        std::vector<std::string>& out_values,
        ReadOptions options = {},
        std::vector<PointQueryTrace>* out_traces = nullptr) const;

    // -------------------------------------------------------------------------
    // Range Scan API (Streaming Cursor, Materialized Vector & Visitor Callback)
    // -------------------------------------------------------------------------

    /**
     * @brief Create a streaming ScanIterator over [start_key, end_key] (respecting
     *        start_inclusive, end_inclusive, offset, limit, and MVCC snapshot_sequence).
     */
    [[nodiscard]] ScanIterator new_scan_iterator(const UserKey& start_key,
                                                 const UserKey& end_key,
                                                 ScanOptions options = {}) const;

    [[nodiscard]] ScanIterator new_scan_iterator_with_snapshot(const ReadSnapshot& snapshot,
                                                               const UserKey& start_key,
                                                               const UserKey& end_key,
                                                               ScanOptions options = {}) const;

    /**
     * @brief Execute a bounded range scan and materialize matching entries into `out_results`.
     */
    [[nodiscard]] Status scan(const UserKey& start_key,
                              const UserKey& end_key,
                              std::vector<QueryResult>& out_results,
                              ScanOptions options = {},
                              ScanTrace* out_trace = nullptr) const;

    /**
     * @brief Convenience time-series range scan for a single series_id across [start_ts, end_ts].
     */
    [[nodiscard]] Status scan_series(uint64_t series_id,
                                     Timestamp start_ts,
                                     Timestamp end_ts,
                                     std::vector<QueryResult>& out_results,
                                     ScanOptions options = {},
                                     ScanTrace* out_trace = nullptr) const;

    /**
     * @brief Full-database ordered scan across all series and timestamps.
     */
    [[nodiscard]] Status scan_all(std::vector<QueryResult>& out_results,
                                  ScanOptions options = {},
                                  ScanTrace* out_trace = nullptr) const;

    /**
     * @brief Stream matching entries to `visitor` without materializing a result vector.
     *        Returning false from `visitor` stops the scan cleanly.
     */
    [[nodiscard]] Status scan_each(const UserKey& start_key,
                                   const UserKey& end_key,
                                   const std::function<bool(const QueryResult&)>& visitor,
                                   ScanOptions options = {},
                                   ScanTrace* out_trace = nullptr) const;

    // -------------------------------------------------------------------------
    // Introspection & Telemetry
    // -------------------------------------------------------------------------

    [[nodiscard]] std::shared_ptr<BlockCache> block_cache() const noexcept {
        return sources_.block_cache;
    }

    [[nodiscard]] QueryEngineStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct AtomicStats {
        std::atomic<uint64_t> point_queries{0};
        std::atomic<uint64_t> point_hits{0};
        std::atomic<uint64_t> point_misses{0};
        std::atomic<uint64_t> point_tombstone_hits{0};

        std::atomic<uint64_t> active_memtable_hits{0};
        std::atomic<uint64_t> immutable_memtable_hits{0};
        std::atomic<uint64_t> block_cache_resolved_hits{0};
        std::atomic<uint64_t> sstable_l0_hits{0};
        std::atomic<uint64_t> sstable_levelled_hits{0};

        std::atomic<uint64_t> sstables_range_pruned{0};
        std::atomic<uint64_t> sstables_sequence_pruned{0};
        std::atomic<uint64_t> sstables_bloom_pruned{0};
        std::atomic<uint64_t> sstables_searched{0};
        std::atomic<uint64_t> multi_get_batches{0};

        std::atomic<uint64_t> range_scans{0};
        std::atomic<uint64_t> range_entries_scanned{0};
        std::atomic<uint64_t> range_sstables_included{0};
        std::atomic<uint64_t> range_sstables_pruned{0};

        std::atomic<uint64_t> total_point_latency_ns{0};
        std::atomic<uint64_t> total_scan_latency_ns{0};
    };

    void record_point_stats(const PointQueryTrace& trace) const noexcept;
    void build_extra_sstable_metas();

    QueryEngineSources sources_;
    std::vector<TableFileMeta> extra_sstable_metas_;
    mutable AtomicStats stats_;
};

} // namespace vortex
