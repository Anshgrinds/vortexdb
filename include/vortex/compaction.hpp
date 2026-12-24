#pragma once

#include "flush_coordinator.hpp"
#include "memtable.hpp"
#include "merge_iterator.hpp"
#include "sstable.hpp"
#include "types.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace vortex {

/**
 * @brief Compaction scheduling strategy supported by CompactionEngine.
 */
enum class CompactionStrategy : uint8_t {
    Levelled = 0,   ///< Non-overlapping L1+ key ranges with exponential level capacity fanout (L0 -> L1 -> L2+).
    SizeTiered = 1  ///< Groups similarly-sized SSTables into size buckets and promotes merged tiers.
};

/**
 * @brief Composite user key (series_id, timestamp) without MVCC sequence number.
 */
struct UserKey {
    uint64_t series_id{0};
    Timestamp timestamp{0};

    constexpr UserKey() noexcept = default;
    constexpr UserKey(uint64_t sid, Timestamp ts) noexcept
        : series_id(sid), timestamp(ts) {}

    [[nodiscard]] static constexpr int compare(const UserKey& a, const UserKey& b) noexcept {
        if (a.series_id < b.series_id) return -1;
        if (a.series_id > b.series_id) return 1;
        if (a.timestamp < b.timestamp) return -1;
        if (a.timestamp > b.timestamp) return 1;
        return 0;
    }

    [[nodiscard]] constexpr bool operator==(const UserKey& o) const noexcept {
        return series_id == o.series_id && timestamp == o.timestamp;
    }
    [[nodiscard]] constexpr bool operator!=(const UserKey& o) const noexcept {
        return !(*this == o);
    }
    [[nodiscard]] constexpr bool operator<(const UserKey& o) const noexcept {
        return compare(*this, o) < 0;
    }
    [[nodiscard]] constexpr bool operator<=(const UserKey& o) const noexcept {
        return compare(*this, o) <= 0;
    }
    [[nodiscard]] constexpr bool operator>(const UserKey& o) const noexcept {
        return compare(*this, o) > 0;
    }
    [[nodiscard]] constexpr bool operator>=(const UserKey& o) const noexcept {
        return compare(*this, o) >= 0;
    }
};

/**
 * @brief Immutable metadata descriptor for a live SSTable tracked inside an LSM level.
 */
struct TableFileMeta {
    uint64_t file_number{0};                      ///< Monotonically increasing SSTable identifier (newer = larger).
    size_t level{0};                              ///< LSM level index (0 = L0, 1 = L1, 2 = L2, ...).
    std::filesystem::path path;                   ///< Physical path to the SSTable on disk.
    uint64_t file_size{0};                        ///< On-disk file size in bytes.
    uint64_t entry_count{0};                      ///< Total internal entries in the SSTable.
    uint64_t min_sequence{0};                     ///< Minimum sequence number present.
    uint64_t max_sequence{0};                     ///< Maximum sequence number present.
    UserKey smallest_key{};                       ///< Inclusive minimum user key.
    UserKey largest_key{};                        ///< Inclusive maximum user key.
    bool has_keys{false};                         ///< True when entry_count > 0.
    std::shared_ptr<const SSTableReader> reader;  ///< Shared mmap reader pinning this SSTable.

    [[nodiscard]] bool overlaps(const UserKey& min_k, const UserKey& max_k) const noexcept {
        if (!has_keys) {
            return false;
        }
        return !(largest_key < min_k || max_k < smallest_key);
    }

    [[nodiscard]] bool overlaps(const TableFileMeta& other) const noexcept {
        if (!has_keys || !other.has_keys) {
            return false;
        }
        return overlaps(other.smallest_key, other.largest_key);
    }
};

/**
 * @brief Immutable, point-in-time snapshot of all LSM levels and their pinned SSTable readers.
 *
 * Holding a LevelSnapshot keeps all referenced SSTable files alive and readable even while
 * background compactions replace and schedule old SSTables for deferred deletion.
 */
struct LevelSnapshot {
    uint64_t version{0};
    std::vector<std::vector<TableFileMeta>> levels;

    [[nodiscard]] size_t num_levels() const noexcept { return levels.size(); }

    [[nodiscard]] size_t total_files() const noexcept {
        size_t total = 0;
        for (const auto& lvl : levels) {
            total += lvl.size();
        }
        return total;
    }

    [[nodiscard]] uint64_t total_bytes() const noexcept {
        uint64_t total = 0;
        for (const auto& lvl : levels) {
            for (const auto& f : lvl) {
                total += f.file_size;
            }
        }
        return total;
    }

    /**
     * @brief Return all live SSTables ordered from highest to lowest read precedence
     *        (L0 newest -> oldest, then L1, L2, ...).
     */
    [[nodiscard]] std::vector<TableFileMeta> all_files_in_read_order() const;

    /**
     * @brief Build a k-way MergeIterator across all SSTables in this snapshot.
     */
    [[nodiscard]] MergeIterator new_merge_iterator(MergeIteratorOptions options = {}) const;
};

/**
 * @brief Interruptible token-bucket I/O rate limiter for background compaction disk pacing.
 */
class IoRateLimiter {
public:
    explicit IoRateLimiter(uint64_t bytes_per_sec = 0, uint64_t burst_bytes = 0);

    IoRateLimiter(const IoRateLimiter&) = delete;
    IoRateLimiter& operator=(const IoRateLimiter&) = delete;

    /**
     * @brief Request permission to perform `bytes` of disk I/O, sleeping if tokens are exhausted.
     * @return true if granted, false if cancelled before completion.
     */
    [[nodiscard]] bool request(uint64_t bytes);

    /**
     * @brief Dynamically update the target rate limit (0 = unlimited).
     */
    void set_bytes_per_sec(uint64_t bytes_per_sec, uint64_t burst_bytes = 0);

    /**
     * @brief Wake any blocked callers immediately and reject future requests until reset().
     */
    void cancel();

    /**
     * @brief Clear cancelled state and refill token bucket to burst capacity.
     */
    void reset();

    [[nodiscard]] uint64_t bytes_per_sec() const noexcept;
    [[nodiscard]] uint64_t burst_bytes() const noexcept;
    [[nodiscard]] uint64_t total_bytes_granted() const noexcept;
    [[nodiscard]] uint64_t total_requests() const noexcept;
    [[nodiscard]] uint64_t total_throttled_requests() const noexcept;
    [[nodiscard]] uint64_t total_sleep_micros() const noexcept;

private:
    static uint64_t compute_default_burst(uint64_t bytes_per_sec) noexcept;
    void refill_locked(std::chrono::steady_clock::time_point now) noexcept;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    uint64_t bytes_per_sec_{0};
    uint64_t burst_bytes_{0};
    double available_tokens_{0.0};
    std::chrono::steady_clock::time_point last_refill_;
    bool cancelled_{false};

    uint64_t total_bytes_granted_{0};
    uint64_t total_requests_{0};
    uint64_t total_throttled_requests_{0};
    uint64_t total_sleep_micros_{0};
};

/**
 * @brief Configuration options for CompactionEngine.
 */
struct CompactionOptions {
    std::filesystem::path data_dir;                              ///< Storage directory for flushed & compacted SSTables.
    CompactionStrategy strategy{CompactionStrategy::Levelled};   ///< Levelled or SizeTiered compaction scheduler.
    size_t num_levels{4};                                        ///< Number of LSM levels (clamped to minimum 3: L0..L2).

    // Levelled compaction configuration
    size_t l0_compaction_trigger{4};                             ///< L0 file count threshold to trigger L0 -> L1.
    uint64_t l1_max_bytes{64ULL * 1024ULL * 1024ULL};            ///< Maximum total byte budget for L1 (default 64 MB).
    double level_size_multiplier{10.0};                          ///< Exponential capacity fanout per level (L2 = 10x L1).
    uint64_t target_file_size_base{16ULL * 1024ULL * 1024ULL};   ///< Target output SSTable size at L1 (default 16 MB).
    double target_file_size_multiplier{1.0};                     ///< Output file size multiplier per level.
    bool enable_trivial_move{true};                              ///< Allow zero-I/O L>=1 -> L+1 move when 0 overlaps exist.

    // Size-tiered compaction configuration
    size_t size_tiered_min_threshold{4};                         ///< Minimum files in a size bucket to trigger compaction.
    size_t size_tiered_max_threshold{32};                        ///< Maximum files merged in a single size-tiered job.
    double size_tiered_bucket_low{0.5};                          ///< Lower size ratio bound relative to bucket average.
    double size_tiered_bucket_high{1.5};                         ///< Upper size ratio bound relative to bucket average.
    uint64_t size_tiered_min_sstable_bytes{512ULL * 1024ULL};    ///< Small files below this threshold group together.

    // Background worker & rate-limited I/O pacing
    bool enable_background_compaction{true};                     ///< Automatically run background compaction thread.
    uint64_t io_rate_limit_bytes_per_sec{0};                     ///< Max compaction disk write rate (0 = unlimited).
    uint64_t io_rate_limit_burst_bytes{0};                       ///< Token bucket burst size (0 = auto 100ms window).
    uint64_t io_pacing_chunk_bytes{4096};                        ///< Byte chunk granularity for pacing requests.

    // File lifecycle & SSTable formatting
    bool delete_obsolete_files{true};                            ///< Delete replaced SSTables once all readers drop them.
    SSTableOptions sstable_options{};                            ///< Options applied to SSTableBuilder & SSTableReader.
};

/**
 * @brief Describes a planned compaction job selected by the scheduler.
 */
struct CompactionPlan {
    size_t input_level{0};
    size_t output_level{1};
    double score{0.0};
    bool is_bottommost{false};
    bool trivial_move{false};
    std::vector<TableFileMeta> primary_inputs;
    std::vector<TableFileMeta> secondary_inputs;
    UserKey smallest_key{};
    UserKey largest_key{};
};

/**
 * @brief Detailed outcome telemetry for a single compaction job.
 */
struct CompactionResult {
    bool executed{false};
    bool trivial_move{false};
    bool is_bottommost{false};
    size_t input_level{0};
    size_t output_level{0};
    size_t input_files_primary{0};
    size_t input_files_secondary{0};
    size_t output_files{0};
    uint64_t input_bytes{0};
    uint64_t output_bytes{0};
    uint64_t entries_written{0};
    uint64_t duplicates_dropped{0};
    uint64_t tombstones_dropped{0};
    uint64_t duration_us{0};
};

/**
 * @brief Cumulative statistics across all compactions executed by CompactionEngine.
 */
struct CompactionStats {
    uint64_t compactions_completed{0};
    uint64_t compactions_failed{0};
    uint64_t trivial_moves{0};
    uint64_t total_input_files{0};
    uint64_t total_output_files{0};
    uint64_t total_input_bytes{0};
    uint64_t total_output_bytes{0};
    uint64_t total_entries_written{0};
    uint64_t total_duplicates_dropped{0};
    uint64_t total_tombstones_dropped{0};
    uint64_t total_compaction_time_us{0};
    uint64_t obsolete_files_deleted{0};
    uint64_t io_rate_limited_bytes{0};
    uint64_t io_throttled_requests{0};
    uint64_t io_sleep_micros{0};
    uint64_t current_version{0};
    std::vector<uint64_t> level_compactions;

    [[nodiscard]] double write_amplification() const noexcept {
        return total_input_bytes == 0
                   ? 0.0
                   : static_cast<double>(total_output_bytes) /
                         static_cast<double>(total_input_bytes);
    }
};

/**
 * @brief Multi-level LSM Compaction Engine supporting Levelled (L0 -> L1 -> L2+)
 *        and Size-Tiered scheduling, background worker execution, token-bucket I/O
 *        rate limiting, atomic version swaps, and safe deferred obsolete file cleanup.
 */
class CompactionEngine {
public:
    explicit CompactionEngine(CompactionOptions options);
    ~CompactionEngine();

    CompactionEngine(const CompactionEngine&) = delete;
    CompactionEngine& operator=(const CompactionEngine&) = delete;
    CompactionEngine(CompactionEngine&&) = delete;
    CompactionEngine& operator=(CompactionEngine&&) = delete;

    /**
     * @brief Flush a SkipListMemTable directly into a new L0 SSTable and notify the scheduler.
     */
    [[nodiscard]] Status ingest_memtable(const SkipListMemTable& memtable,
                                         TableFileMeta* out_meta = nullptr);

    /**
     * @brief Create a FlushCallback that routes FlushCoordinator snapshots straight into L0.
     */
    [[nodiscard]] FlushCallback make_flush_callback();

    /**
     * @brief Register an existing on-disk SSTable into the specified LSM level.
     */
    [[nodiscard]] Status register_sstable(const std::filesystem::path& path,
                                          size_t level = 0,
                                          TableFileMeta* out_meta = nullptr);

    /**
     * @brief Recover persisted `L<level>_<file_number>.sst` files from `options().data_dir`,
     *        cleaning stale `.tmp` artifacts and advancing `next_file_number_` beyond all
     *        recovered file numbers so subsequent flushes/compactions never collide.
     */
    [[nodiscard]] Status recover_from_data_dir(size_t* out_loaded_files = nullptr);

    /**
     * @brief Inspect the highest-priority scheduled compaction plan, if any level needs compaction.
     */
    [[nodiscard]] std::optional<CompactionPlan> pick_compaction() const;

    /**
     * @brief Returns true if at least one level currently exceeds its compaction trigger.
     */
    [[nodiscard]] bool needs_compaction() const;

    /**
     * @brief Synchronously claim and execute a single scheduled compaction job.
     * @param out_result Optional output receiving execution metrics (executed=false if idle).
     */
    [[nodiscard]] Status run_one_compaction(CompactionResult* out_result = nullptr);

    /**
     * @brief Synchronously force a compaction starting from `level` (even if score < 1.0).
     */
    [[nodiscard]] Status compact_level(size_t level,
                                       CompactionResult* out_result = nullptr,
                                       bool force_rewrite = false);

    /**
     * @brief Repeatedly run scheduled compactions until all levels are below their thresholds.
     */
    [[nodiscard]] Status compact_until_idle();

    /**
     * @brief Force full major compaction cascading all data to the bottommost level and
     *        purging all obsolete versions and tombstones.
     */
    [[nodiscard]] Status compact_all();

    /**
     * @brief Start the background compaction worker thread if not already running.
     */
    void start_background();

    /**
     * @brief Wake the background compaction thread immediately to evaluate pending work.
     */
    void trigger_compaction();

    /**
     * @brief Block until no compactions are running and no scheduled work remains (or paused on error).
     */
    [[nodiscard]] Status wait_for_idle();

    /**
     * @brief Clear any sticky background error state and resume background scheduling.
     */
    void clear_error();

    /**
     * @brief Gracefully stop the background worker, cancel rate-limiter sleeps, and reclaim files.
     */
    void shutdown();

    /**
     * @brief Callback supplying the earliest active MVCC snapshot sequence that
     *        compaction must preserve (return UINT64_MAX when no snapshots are active).
     */
    using SnapshotWatermarkCallback = std::function<uint64_t()>;

    /**
     * @brief Register or clear (nullptr) the MVCC snapshot GC watermark callback.
     */
    void set_snapshot_watermark_callback(SnapshotWatermarkCallback callback);

    /**
     * @brief Query the current MVCC snapshot GC watermark (UINT64_MAX if none registered).
     */
    [[nodiscard]] uint64_t current_snapshot_watermark() const;

    /**
     * @brief Dynamically update the compaction disk I/O rate limit (0 = unlimited).
     */
    void set_io_rate_limit(uint64_t bytes_per_sec, uint64_t burst_bytes = 0);

    /**
     * @brief Attempt to delete obsolete SSTable files whose reader references have all expired.
     * @return Number of physical files deleted in this call.
     */
    size_t reclaim_obsolete_files();

    /**
     * @brief Capture an immutable snapshot of all LSM levels and their pinned SSTables.
     */
    [[nodiscard]] LevelSnapshot snapshot() const;

    /**
     * @brief Validate LSM structural invariants (e.g., strict non-overlapping L1+ ranges in Levelled mode).
     */
    [[nodiscard]] bool verify_level_invariants(std::string* out_error = nullptr) const;

    [[nodiscard]] size_t num_levels() const noexcept { return options_.num_levels; }
    [[nodiscard]] size_t level_file_count(size_t level) const;
    [[nodiscard]] uint64_t level_bytes(size_t level) const;
    [[nodiscard]] uint64_t max_bytes_for_level(size_t level) const noexcept;
    [[nodiscard]] uint64_t target_file_size_for_level(size_t level) const noexcept;
    [[nodiscard]] double level_score(size_t level) const;
    [[nodiscard]] size_t pending_obsolete_file_count() const;
    [[nodiscard]] CompactionStats stats() const;
    [[nodiscard]] Status last_error() const;
    [[nodiscard]] const CompactionOptions& options() const noexcept { return options_; }

private:
    struct PendingDeletion {
        std::weak_ptr<const SSTableReader> reader;
        std::filesystem::path path;
    };

    [[nodiscard]] std::filesystem::path make_sstable_path(size_t level,
                                                          uint64_t file_number,
                                                          bool temp) const;

    [[nodiscard]] double compute_level_score_locked(size_t level) const;
    [[nodiscard]] std::optional<CompactionPlan> pick_levelled_locked(
        std::optional<size_t> forced_level,
        bool force_rewrite) const;
    [[nodiscard]] std::optional<CompactionPlan> pick_size_tiered_locked(
        std::optional<size_t> forced_level) const;
    [[nodiscard]] std::optional<CompactionPlan> pick_plan_locked(
        std::optional<size_t> forced_level,
        bool force_rewrite) const;
    [[nodiscard]] bool is_bottommost_locked(size_t input_level,
                                            size_t output_level,
                                            const std::unordered_set<uint64_t>& selected_ids,
                                            const UserKey& min_k,
                                            const UserKey& max_k) const;
    [[nodiscard]] bool has_scheduled_work_locked() const;

    [[nodiscard]] std::optional<CompactionPlan> claim_plan_locked(
        std::optional<size_t> forced_level,
        bool force_rewrite);
    void release_claimed_locked(const CompactionPlan& plan);

    [[nodiscard]] Status execute_claimed_plan(CompactionPlan plan,
                                              CompactionResult* out_result,
                                              bool from_background);
    [[nodiscard]] Status execute_trivial_move(CompactionPlan& plan,
                                              CompactionResult& result,
                                              bool from_background);

    void worker_loop();

    CompactionOptions options_;
    IoRateLimiter rate_limiter_;

    mutable std::mutex state_mutex_;
    std::condition_variable state_cv_;
    std::condition_variable idle_cv_;

    std::vector<std::vector<TableFileMeta>> levels_;
    std::unordered_set<uint64_t> compacting_files_;
    std::vector<PendingDeletion> pending_deletions_;

    uint64_t next_file_number_{1};
    uint64_t version_{0};
    size_t active_compactions_{0};
    bool background_running_{false};
    bool background_paused_on_error_{false};
    bool stopping_{false};
    bool shutdown_done_{false};

    CompactionStats stats_{};
    Status last_error_{Status::OK()};
    SnapshotWatermarkCallback snapshot_watermark_cb_;

    std::thread worker_;
};

} // namespace vortex
