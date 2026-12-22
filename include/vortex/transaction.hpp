#pragma once

#include "compaction.hpp"
#include "flush_coordinator.hpp"
#include "memtable.hpp"
#include "query_engine.hpp"
#include "types.hpp"
#include "wal.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vortex {

class TransactionManager;
class Transaction;

// ============================================================================
// MVCC Transaction Enums & Diagnostics
// ============================================================================

/**
 * @brief Supported ACID MVCC isolation levels.
 */
enum class IsolationLevel : uint8_t {
    /// Each read refreshes against the latest committed sequence (no dirty reads).
    ReadCommitted = 0,
    /// Repeatable reads pinned to start_sequence with First-Committer-Wins
    /// write-write conflict detection (default). Readers never block writers.
    SnapshotIsolation = 1,
    /// Serializable Snapshot Isolation (SSI): detects write-write conflicts,
    /// read-write anti-dependencies (write skew), and range phantom insertions.
    Serializable = 2
};

/**
 * @brief Write-write concurrency control strategy.
 *
 * In both modes, regular MVCC reads (get/scan/exists) are completely lock-free
 * with respect to writers: readers never block writers and writers never block readers.
 */
enum class ConcurrencyMode : uint8_t {
    /// Lock-free execution; validates conflicts atomically at commit time (OCC).
    Optimistic = 0,
    /// Acquires exclusive per-key writer locks on put()/remove()/get_for_update()
    /// with wait-for-graph deadlock detection and configurable timeout (2PL).
    Pessimistic = 1
};

/**
 * @brief Lifecycle state of a Transaction.
 */
enum class TransactionState : uint8_t {
    Active = 0,
    Committed = 1,
    Aborted = 2
};

[[nodiscard]] const char* isolation_level_name(IsolationLevel level) noexcept;
[[nodiscard]] const char* concurrency_mode_name(ConcurrencyMode mode) noexcept;
[[nodiscard]] const char* transaction_state_name(TransactionState state) noexcept;

// ============================================================================
// Key Hashing & Normalized Range Descriptors
// ============================================================================

/**
 * @brief High-avalanche hash functor for composite UserKey(series_id, timestamp).
 */
struct UserKeyHash {
    [[nodiscard]] size_t operator()(const UserKey& k) const noexcept {
        uint64_t h1 = k.series_id ^ 0x9E3779B97F4A7C15ULL;
        h1 ^= (h1 >> 30);
        h1 *= 0xBF58476D1CE4E5B9ULL;
        h1 ^= (h1 >> 27);
        h1 *= 0x94D049BB133111EBULL;
        h1 ^= (h1 >> 31);

        uint64_t h2 = k.timestamp ^ 0x517CC1B727220A95ULL;
        h2 ^= (h2 >> 30);
        h2 *= 0xBF58476D1CE4E5B9ULL;
        h2 ^= (h2 >> 27);
        h2 *= 0x94D049BB133111EBULL;
        h2 ^= (h2 >> 31);

        const uint64_t combined = h1 ^ (h2 + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2));
        return static_cast<size_t>(combined);
    }
};

/**
 * @brief Closed inclusive UserKey interval [start, end] tracked for SSI phantom detection.
 */
struct KeyRange {
    UserKey start{};
    UserKey end{};

    [[nodiscard]] constexpr bool contains(const UserKey& key) const noexcept {
        return !(key < start) && !(end < key);
    }
};

// ============================================================================
// Atomic WAL Transaction Batch Codec (WalRecordType::Batch)
// ============================================================================

inline constexpr uint8_t TXN_WAL_BATCH_MAGIC[4] = {'V', 'T', 'X', 'B'};
inline constexpr uint8_t TXN_WAL_BATCH_VERSION = 1;

/**
 * @brief Canonical binary payload for atomic multi-key commits inside WalRecordType::Batch.
 *
 * Binary layout (little-endian):
 *   [Magic "VTXB" (4B) | Version (1B) | Flags (1B) | Reserved (2B) |
 *    TxnID (8B) | CommitSeq (8B) | OpCount (4B)]
 *   followed by OpCount records:
 *   [EntryType (1B) | SeriesID (8B) | Timestamp (8B) | ValueLen (4B) | ValueBytes]
 */
struct TxnWalBatch {
    uint64_t txn_id{0};
    uint64_t commit_sequence{0};
    std::vector<WriteBatchOp> ops;
};

[[nodiscard]] std::vector<uint8_t> encode_txn_wal_batch(const TxnWalBatch& batch);
[[nodiscard]] Status decode_txn_wal_batch(const void* data, size_t length, TxnWalBatch& out_batch);
[[nodiscard]] inline Status decode_txn_wal_batch(std::span<const uint8_t> bytes,
                                                 TxnWalBatch& out_batch) {
    return decode_txn_wal_batch(bytes.data(), bytes.size(), out_batch);
}

// ============================================================================
// Transaction & Manager Configuration Options + Telemetry
// ============================================================================

/**
 * @brief Per-transaction configuration overrides.
 */
struct TransactionOptions {
    IsolationLevel isolation{IsolationLevel::SnapshotIsolation};
    ConcurrencyMode concurrency{ConcurrencyMode::Optimistic};
    bool read_only{false};
    /// Optional per-transaction WAL fsync override (nullopt inherits manager setting).
    std::optional<bool> sync_wal{std::nullopt};
    /// Lock wait timeout in milliseconds for pessimistic mode (0 inherits manager setting).
    uint64_t lock_timeout_ms{0};
};

/**
 * @brief Configuration for TransactionManager.
 */
struct TransactionManagerOptions {
    IsolationLevel default_isolation{IsolationLevel::SnapshotIsolation};
    ConcurrencyMode default_concurrency{ConcurrencyMode::Optimistic};
    bool sync_wal_on_commit{false};           ///< Issue hardware WAL sync on every commit.
    uint64_t lock_timeout_ms{5000};           ///< Default pessimistic key lock timeout (ms).
    bool enable_deadlock_detection{true};     ///< Wait-for-graph cycle detection for 2PL locks.
    bool register_compaction_watermark{true}; ///< Wire MVCC GC watermark into CompactionEngine.
    std::filesystem::path wal_path{};         ///< Optional managed WAL path for durable commits.
    WalWriterOptions wal_options{};           ///< Options applied when opening wal_path.
    bool auto_recover_wal{true};              ///< Automatically replay wal_path on startup if present.
};

/**
 * @brief Point-in-time telemetry snapshot across TransactionManager operations.
 */
struct TransactionManagerStats {
    uint64_t total_begun{0};
    uint64_t total_committed{0};
    uint64_t total_rolled_back{0};
    uint64_t total_aborted{0};
    uint64_t read_only_begun{0};

    uint64_t write_write_conflicts{0};
    uint64_t read_write_conflicts{0};
    uint64_t phantom_conflicts{0};
    uint64_t deadlocks_detected{0};
    uint64_t lock_timeouts{0};

    uint64_t total_writes_committed{0};
    uint64_t wal_batches_written{0};
    uint64_t wal_batches_recovered{0};
    uint64_t commit_history_pruned{0};

    size_t active_transactions{0};
    size_t active_read_only_transactions{0};
    size_t active_snapshots{0};
    size_t active_key_locks{0};
    size_t commit_history_size{0};

    uint64_t published_sequence{0};
    uint64_t earliest_active_snapshot_sequence{std::numeric_limits<uint64_t>::max()};
};

// ============================================================================
// ManagedSnapshot (Standalone RAII MVCC Snapshot Handle)
// ============================================================================

/**
 * @brief Lightweight, move-only RAII MVCC snapshot handle ensuring lock-free
 *        repeatable reads and compaction garbage-collection protection.
 */
class ManagedSnapshot {
public:
    ManagedSnapshot() noexcept = default;
    ~ManagedSnapshot();

    ManagedSnapshot(const ManagedSnapshot&) = delete;
    ManagedSnapshot& operator=(const ManagedSnapshot&) = delete;
    ManagedSnapshot(ManagedSnapshot&& other) noexcept;
    ManagedSnapshot& operator=(ManagedSnapshot&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept { return manager_ != nullptr && active_; }
    [[nodiscard]] uint64_t sequence() const noexcept { return sequence_; }

    /**
     * @brief Explicitly release this snapshot handle so compaction may reclaim older versions.
     */
    void release() noexcept;

    [[nodiscard]] Status get(const UserKey& key,
                             std::string& out_value,
                             ReadOptions options = {},
                             PointQueryTrace* out_trace = nullptr) const;

    [[nodiscard]] Status get(uint64_t series_id,
                             Timestamp ts,
                             std::string& out_value,
                             ReadOptions options = {},
                             PointQueryTrace* out_trace = nullptr) const {
        return get(UserKey{series_id, ts}, out_value, options, out_trace);
    }

    [[nodiscard]] bool exists(uint64_t series_id, Timestamp ts, ReadOptions options = {}) const;

    [[nodiscard]] Status scan(const UserKey& start_key,
                              const UserKey& end_key,
                              std::vector<QueryResult>& out_results,
                              ScanOptions options = {},
                              ScanTrace* out_trace = nullptr) const;

    [[nodiscard]] Status scan_series(uint64_t series_id,
                                     Timestamp start_ts,
                                     Timestamp end_ts,
                                     std::vector<QueryResult>& out_results,
                                     ScanOptions options = {},
                                     ScanTrace* out_trace = nullptr) const;

    [[nodiscard]] ScanIterator new_scan_iterator(const UserKey& start_key,
                                                 const UserKey& end_key,
                                                 ScanOptions options = {}) const;

private:
    friend class TransactionManager;

    ManagedSnapshot(TransactionManager* manager,
                    uint64_t sequence,
                    ReadSnapshot read_snapshot) noexcept;

    TransactionManager* manager_{nullptr};
    uint64_t sequence_{0};
    ReadSnapshot read_snapshot_{};
    bool active_{false};
};

// ============================================================================
// Transaction (Move-Only RAII ACID MVCC Transaction Handle)
// ============================================================================

/**
 * @brief ACID MVCC Transaction handle supporting Snapshot Isolation, Serializable
 *        Snapshot Isolation (SSI), Read Committed, Read-Your-Own-Writes (RYOW),
 *        savepoints, pessimistic key locking, and atomic WAL durability.
 *
 * Automatically rolls back on destruction if still Active.
 */
class Transaction {
public:
    Transaction() noexcept = default;
    ~Transaction();

    Transaction(const Transaction&) = delete;
    Transaction& operator=(const Transaction&) = delete;
    Transaction(Transaction&& other) noexcept;
    Transaction& operator=(Transaction&& other) noexcept;

    // -------------------------------------------------------------------------
    // Lifecycle Control & Savepoints
    // -------------------------------------------------------------------------

    /**
     * @brief Validate isolation constraints, durably log to WAL (if enabled),
     *        apply writes atomically to LSM storage, and publish new MVCC sequence.
     */
    [[nodiscard]] Status commit();

    /**
     * @brief Discard all buffered writes, release held locks, and release snapshot.
     */
    Status rollback();

    /**
     * @brief Record a named savepoint for partial rollback within this transaction.
     */
    [[nodiscard]] Status set_savepoint(std::string name);

    /**
     * @brief Undo all buffered writes performed after the named savepoint.
     */
    [[nodiscard]] Status rollback_to_savepoint(std::string_view name);

    /**
     * @brief Remove the named savepoint (and any newer nested savepoints) while keeping writes.
     */
    [[nodiscard]] Status release_savepoint(std::string_view name);

    // -------------------------------------------------------------------------
    // Buffered Mutations (Private Until Commit)
    // -------------------------------------------------------------------------

    [[nodiscard]] Status put(const UserKey& key, std::string_view value);
    [[nodiscard]] Status put(uint64_t series_id, Timestamp ts, std::string_view value) {
        return put(UserKey{series_id, ts}, value);
    }

    [[nodiscard]] Status remove(const UserKey& key);
    [[nodiscard]] Status remove(uint64_t series_id, Timestamp ts) {
        return remove(UserKey{series_id, ts});
    }

    // -------------------------------------------------------------------------
    // Lock-Free MVCC Reads & Merged Read-Your-Own-Writes Scans
    // -------------------------------------------------------------------------

    [[nodiscard]] Status get(const UserKey& key,
                             std::string& out_value,
                             ReadOptions options = {},
                             PointQueryTrace* out_trace = nullptr);

    [[nodiscard]] Status get(uint64_t series_id,
                             Timestamp ts,
                             std::string& out_value,
                             ReadOptions options = {},
                             PointQueryTrace* out_trace = nullptr) {
        return get(UserKey{series_id, ts}, out_value, options, out_trace);
    }

    /**
     * @brief Acquire an exclusive writer lock on `key` (detecting deadlocks and
     *        validating snapshot freshness in SI/Serializable) and read its value.
     */
    [[nodiscard]] Status get_for_update(const UserKey& key,
                                        std::string& out_value,
                                        ReadOptions options = {},
                                        PointQueryTrace* out_trace = nullptr);

    [[nodiscard]] Status get_for_update(uint64_t series_id,
                                        Timestamp ts,
                                        std::string& out_value,
                                        ReadOptions options = {},
                                        PointQueryTrace* out_trace = nullptr) {
        return get_for_update(UserKey{series_id, ts}, out_value, options, out_trace);
    }

    [[nodiscard]] bool exists(uint64_t series_id, Timestamp ts, ReadOptions options = {});

    /**
     * @brief Range scan merging this transaction's uncommitted write-set on top of
     *        its MVCC storage snapshot in strictly ascending UserKey order.
     */
    [[nodiscard]] Status scan(const UserKey& start_key,
                              const UserKey& end_key,
                              std::vector<QueryResult>& out_results,
                              ScanOptions options = {});

    [[nodiscard]] Status scan_series(uint64_t series_id,
                                     Timestamp start_ts,
                                     Timestamp end_ts,
                                     std::vector<QueryResult>& out_results,
                                     ScanOptions options = {});

    // -------------------------------------------------------------------------
    // Introspection
    // -------------------------------------------------------------------------

    [[nodiscard]] uint64_t txn_id() const noexcept { return txn_id_; }
    [[nodiscard]] uint64_t start_sequence() const noexcept { return start_sequence_; }
    [[nodiscard]] uint64_t commit_sequence() const noexcept { return commit_sequence_; }
    [[nodiscard]] TransactionState state() const noexcept { return state_; }
    [[nodiscard]] bool is_active() const noexcept {
        return manager_ != nullptr && state_ == TransactionState::Active;
    }
    [[nodiscard]] bool is_read_only() const noexcept { return options_.read_only; }
    [[nodiscard]] IsolationLevel isolation_level() const noexcept { return options_.isolation; }
    [[nodiscard]] ConcurrencyMode concurrency_mode() const noexcept { return options_.concurrency; }

    [[nodiscard]] size_t write_set_size() const noexcept { return write_set_.size(); }
    [[nodiscard]] size_t read_set_size() const noexcept { return read_keys_.size(); }
    [[nodiscard]] size_t read_range_count() const noexcept { return read_ranges_.size(); }
    [[nodiscard]] size_t savepoint_count() const noexcept { return savepoints_.size(); }
    [[nodiscard]] size_t held_lock_count() const noexcept { return held_locks_.size(); }

private:
    friend class TransactionManager;

    struct WriteIntent {
        EntryType entry_type{EntryType::Put};
        std::string value;
    };

    struct UndoEntry {
        UserKey key{};
        bool had_previous{false};
        WriteIntent previous{};
    };

    struct Savepoint {
        std::string name;
        size_t undo_position{0};
    };

    Transaction(TransactionManager* manager,
                uint64_t txn_id,
                uint64_t start_sequence,
                ReadSnapshot pinned_snapshot,
                bool has_snapshot_registration,
                bool has_rw_registration,
                TransactionOptions options) noexcept;

    [[nodiscard]] Status ensure_active() const;
    [[nodiscard]] Status ensure_writable() const;
    [[nodiscard]] Status acquire_write_lock_if_needed(const UserKey& key, bool force_lock);
    void release_resources() noexcept;

    TransactionManager* manager_{nullptr};
    uint64_t txn_id_{0};
    uint64_t start_sequence_{0};
    uint64_t commit_sequence_{0};
    TransactionState state_{TransactionState::Aborted};
    TransactionOptions options_{};

    ReadSnapshot pinned_snapshot_{};
    bool has_snapshot_registration_{false};
    bool has_rw_registration_{false};

    // Ordered write buffer enabling O(log W) RYOW point lookups and linear merged scans.
    std::map<UserKey, WriteIntent> write_set_;
    std::vector<UndoEntry> undo_log_;
    std::vector<Savepoint> savepoints_;

    // Read tracking for Serializable Snapshot Isolation (SSI).
    std::set<UserKey> read_keys_;
    std::vector<KeyRange> read_ranges_;

    // Keys exclusively locked by this transaction (Pessimistic mode or get_for_update).
    std::unordered_set<UserKey, UserKeyHash> held_locks_;
};

// ============================================================================
// TransactionManager (ACID MVCC Coordinator)
// ============================================================================

/**
 * @brief Coordinates Multi-Version Concurrency Control (MVCC), atomic commit
 *        sequencing, First-Committer-Wins / SSI conflict detection, pessimistic
 *        deadlock-detecting key locking, WAL batch durability & recovery, and
 *        compaction snapshot garbage-collection watermarks across VortexDB.
 *
 * Lock Ordering Invariant (prevents internal mutex deadlocks):
 *   commit_mutex_ -> snapshot_mutex_ -> key_lock_mutex_
 * Readers calling begin() / acquire_snapshot() / get() / scan() NEVER acquire
 * commit_mutex_ or key_lock_mutex_.
 */
class TransactionManager {
public:
    TransactionManager(FlushCoordinator* flush_coordinator,
                       CompactionEngine* compaction_engine = nullptr,
                       QueryEngine* query_engine = nullptr,
                       TransactionManagerOptions options = {});
    ~TransactionManager();

    TransactionManager(const TransactionManager&) = delete;
    TransactionManager& operator=(const TransactionManager&) = delete;
    TransactionManager(TransactionManager&&) = delete;
    TransactionManager& operator=(TransactionManager&&) = delete;

    // -------------------------------------------------------------------------
    // Initialization, WAL Durability & Crash Recovery
    // -------------------------------------------------------------------------

    /**
     * @brief Status from constructor WAL open / auto-recovery (OK when healthy).
     */
    [[nodiscard]] Status init_status() const noexcept { return init_status_; }

    /**
     * @brief Open or switch the managed WAL file used for atomic transaction commits.
     */
    [[nodiscard]] Status open_wal(const std::filesystem::path& path,
                                  const WalWriterOptions& options = {});

    /**
     * @brief Flush and close the managed WAL file (if open).
     */
    void close_wal() noexcept;

    /**
     * @brief Recover committed atomic WalRecordType::Batch transactions from `wal_path`.
     *
     * Uses WalReader::TruncateCorrupted to repair torn headers, torn payloads, or
     * bitflipped tail records before atomically replaying committed batches with
     * commit_sequence > published_sequence().
     */
    [[nodiscard]] Status recover_from_wal(const std::filesystem::path& wal_path,
                                          WalRecoveryReport* out_report = nullptr);

    // -------------------------------------------------------------------------
    // Transaction & Snapshot Factories
    // -------------------------------------------------------------------------

    [[nodiscard]] Transaction begin();
    [[nodiscard]] Transaction begin(TransactionOptions options);

    [[nodiscard]] Transaction begin_read_only();
    [[nodiscard]] Transaction begin_serializable(
        ConcurrencyMode concurrency = ConcurrencyMode::Optimistic);
    [[nodiscard]] Transaction begin_pessimistic(
        IsolationLevel isolation = IsolationLevel::SnapshotIsolation);

    /**
     * @brief Acquire a standalone RAII MVCC snapshot handle pinned to published_sequence().
     */
    [[nodiscard]] ManagedSnapshot acquire_snapshot();

    /**
     * @brief Execute a callable `Status(Transaction&)` inside an ACID transaction with
     *        automatic rollback on failure and bounded retries on Conflict / Deadlock.
     */
    template <typename Fn>
    [[nodiscard]] Status execute(Fn&& fn,
                                 TransactionOptions options = {},
                                 size_t max_retries = 3) {
        for (size_t attempt = 0; attempt <= max_retries; ++attempt) {
            Transaction txn = begin(options);
            Status body_st = fn(txn);
            if (!body_st.ok()) {
                (void)txn.rollback();
                if ((body_st.code() == StatusCode::Conflict ||
                     body_st.code() == StatusCode::Aborted) &&
                    attempt < max_retries) {
                    continue;
                }
                return body_st;
            }
            Status commit_st = txn.commit();
            if (commit_st.ok()) {
                return Status::OK();
            }
            if ((commit_st.code() == StatusCode::Conflict ||
                 commit_st.code() == StatusCode::Aborted) &&
                attempt < max_retries) {
                continue;
            }
            return commit_st;
        }
        return Status::Conflict("Transaction exceeded maximum retry attempts");
    }

    // -------------------------------------------------------------------------
    // Sequence Watermarks & Introspection
    // -------------------------------------------------------------------------

    /**
     * @brief Highest MVCC commit sequence atomically published to readers.
     */
    [[nodiscard]] uint64_t published_sequence() const noexcept {
        return published_sequence_.load(std::memory_order_acquire);
    }

    /**
     * @brief Earliest active reader/transaction snapshot sequence, or UINT64_MAX if none.
     */
    [[nodiscard]] uint64_t min_active_snapshot_sequence() const noexcept;

    /**
     * @brief Safe compaction garbage-collection watermark protecting all active snapshots
     *        and any in-flight commits (UINT64_MAX when idle with no active snapshots).
     */
    [[nodiscard]] uint64_t compaction_watermark_sequence() const noexcept;

    [[nodiscard]] TransactionManagerStats stats() const noexcept;
    [[nodiscard]] const QueryEngine* query_engine() const noexcept { return query_engine_; }
    [[nodiscard]] const TransactionManagerOptions& options() const noexcept { return options_; }

private:
    friend class Transaction;
    friend class ManagedSnapshot;

    struct CommitHistoryEntry {
        uint64_t commit_sequence{0};
        uint64_t txn_id{0};
        std::vector<UserKey> write_keys;
    };

    // Internal hooks invoked by Transaction and ManagedSnapshot.
    void unregister_snapshot(uint64_t seq) noexcept;
    void unregister_rw_start(uint64_t seq) noexcept;
    void unregister_active_txn(bool read_only, TransactionState final_state) noexcept;

    [[nodiscard]] Status acquire_key_lock(uint64_t txn_id,
                                          const UserKey& key,
                                          uint64_t timeout_ms);
    void release_key_locks(uint64_t txn_id,
                           const std::unordered_set<UserKey, UserKeyHash>& keys) noexcept;
    [[nodiscard]] bool has_deadlock_cycle_locked(uint64_t waiter_txn,
                                                 uint64_t holder_txn) const;

    [[nodiscard]] Status check_key_conflict_since(uint64_t start_sequence,
                                                  const UserKey& key) const;
    [[nodiscard]] Status commit_transaction(Transaction& txn);
    void prune_commit_history_locked();

    FlushCoordinator* flush_coordinator_{nullptr};
    CompactionEngine* compaction_engine_{nullptr};
    std::unique_ptr<QueryEngine> owned_query_engine_;
    const QueryEngine* query_engine_{nullptr};
    TransactionManagerOptions options_{};
    Status init_status_{Status::OK()};

    std::unique_ptr<WalWriter> wal_writer_;

    // Monotonic MVCC sequence numbers & transaction IDs.
    std::atomic<uint64_t> published_sequence_{0};
    std::atomic<uint64_t> next_sequence_{1};
    std::atomic<uint64_t> next_txn_id_{1};
    std::atomic<size_t> in_flight_commits_{0};

    // Commit serialization + bounded conflict history.
    mutable std::mutex commit_mutex_;
    std::deque<CommitHistoryEntry> commit_history_;

    // Snapshot & active transaction registry (lock-free read path uses tiny critical section).
    mutable std::mutex snapshot_mutex_;
    std::map<uint64_t, size_t> active_snapshots_;      ///< seq -> active snapshot refcount
    std::map<uint64_t, size_t> active_rw_start_seqs_;  ///< start_seq -> active conflict-checked RW txn refcount
    size_t active_txn_count_{0};
    size_t active_ro_txn_count_{0};
    size_t active_snapshot_count_{0};

    // Pessimistic per-key lock table + Wait-For Graph (WFG) deadlock detector.
    mutable std::mutex key_lock_mutex_;
    std::condition_variable key_lock_cv_;
    std::unordered_map<UserKey, uint64_t, UserKeyHash> key_locks_; ///< key -> holder_txn_id
    std::unordered_map<uint64_t, uint64_t> wait_for_edge_;         ///< waiter_txn_id -> holder_txn_id

    // Thread-safe atomic telemetry counters.
    struct AtomicStats {
        std::atomic<uint64_t> total_begun{0};
        std::atomic<uint64_t> total_committed{0};
        std::atomic<uint64_t> total_rolled_back{0};
        std::atomic<uint64_t> total_aborted{0};
        std::atomic<uint64_t> read_only_begun{0};
        std::atomic<uint64_t> write_write_conflicts{0};
        std::atomic<uint64_t> read_write_conflicts{0};
        std::atomic<uint64_t> phantom_conflicts{0};
        std::atomic<uint64_t> deadlocks_detected{0};
        std::atomic<uint64_t> lock_timeouts{0};
        std::atomic<uint64_t> total_writes_committed{0};
        std::atomic<uint64_t> wal_batches_written{0};
        std::atomic<uint64_t> wal_batches_recovered{0};
        std::atomic<uint64_t> commit_history_pruned{0};
    };
    mutable AtomicStats stats_{};
};

} // namespace vortex
