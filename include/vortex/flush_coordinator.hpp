#pragma once

#include "types.hpp"
#include "memtable.hpp"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace vortex {

/**
 * @brief Single mutation operation inside an atomic MemTable write batch.
 */
struct WriteBatchOp {
    uint64_t series_id{0};
    Timestamp timestamp{0};
    EntryType entry_type{EntryType::Put};
    std::string value;
};

/**
 * @brief Immutable frozen MemTable snapshot queued for background persistence.
 */
struct MemTableSnapshot {
    uint64_t snapshot_id{0};
    uint64_t min_sequence{0};
    uint64_t max_sequence{0};
    size_t entry_count{0};
    size_t memory_bytes{0};
    std::shared_ptr<const SkipListMemTable> memtable;
};

/**
 * @brief Callback invoked by the background flush worker for each frozen snapshot.
 */
using FlushCallback = std::function<Status(const MemTableSnapshot& snapshot)>;

/**
 * @brief Configuration options for FlushCoordinator.
 */
struct FlushCoordinatorOptions {
    size_t max_memtable_bytes{4 * 1024 * 1024}; // 4 MB default auto-freeze threshold
    size_t arena_chunk_size{DEFAULT_ARENA_CHUNK_SIZE};
    size_t max_immutable_queue{8};
};

/**
 * @brief Thread-safe telemetry counters for MemTable flushing.
 */
struct FlushStats {
    uint64_t total_flushes_requested{0};
    uint64_t total_flushes_completed{0};
    uint64_t total_flushes_failed{0};
    uint64_t total_entries_flushed{0};
    uint64_t total_bytes_flushed{0};
    size_t pending_snapshots{0};
};

/**
 * @brief Manages the active MemTable, non-blocking snapshot freezing,
 *        and a background worker thread that flushes immutable snapshots.
 */
class FlushCoordinator {
public:
    explicit FlushCoordinator(FlushCoordinatorOptions options = {},
                              FlushCallback flush_callback = nullptr);
    ~FlushCoordinator();

    FlushCoordinator(const FlushCoordinator&) = delete;
    FlushCoordinator& operator=(const FlushCoordinator&) = delete;
    FlushCoordinator(FlushCoordinator&&) = delete;
    FlushCoordinator& operator=(FlushCoordinator&&) = delete;

    /**
     * @brief Insert a time-series key-value pair into the active MemTable.
     *        Automatically freezes and enqueues the active MemTable if it
     *        reaches max_memtable_bytes.
     */
    Status put(uint64_t series_id, Timestamp ts, std::string_view value);

    /**
     * @brief Insert a tombstone deletion marker into the active MemTable.
     */
    Status remove(uint64_t series_id, Timestamp ts);

    /**
     * @brief Atomically apply a batch of unique-key mutations to the active MemTable
     *        under a caller-supplied MVCC commit sequence number.
     *
     * Used by TransactionManager to publish multi-key ACID transactions into the LSM
     * MemTable before advancing the global MVCC visibility watermark.
     */
    Status apply_batch(const std::vector<WriteBatchOp>& ops, uint64_t commit_sequence);

    /**
     * @brief Advance the internal sequence generator so future standalone put()/remove()
     *        calls assign sequence numbers >= min_next_sequence.
     */
    void advance_sequence_to(uint64_t min_next_sequence) noexcept;

    /**
     * @brief Point lookup across active MemTable and pending immutable snapshots
     *        (ordered newest to oldest).
     */
    [[nodiscard]] bool get(uint64_t series_id, Timestamp ts, std::string& out_value,
                           bool* is_deleted = nullptr) const;

    /**
     * @brief Non-blocking swap of the active MemTable into an immutable snapshot
     *        queued for background flushing.
     * @param out_snapshot_id Optional output receiving the assigned snapshot ID.
     * @return Status::OK() (even if active MemTable was empty, no-op with snapshot_id = 0).
     */
    Status freeze_active(uint64_t* out_snapshot_id = nullptr);

    /**
     * @brief Block until the specified snapshot (or all pending snapshots if 0) finishes flushing.
     */
    Status wait_for_flush(uint64_t snapshot_id = 0);

    /**
     * @brief Gracefully drain pending flushes and stop the background worker thread.
     */
    void shutdown();

    [[nodiscard]] FlushStats stats() const;
    [[nodiscard]] Status last_error() const;
    [[nodiscard]] size_t active_entry_count() const;
    [[nodiscard]] size_t active_memory_usage() const;
    [[nodiscard]] size_t pending_snapshot_count() const;

    /**
     * @brief Return the highest sequence number assigned so far (0 if no writes yet).
     */
    [[nodiscard]] uint64_t latest_sequence() const noexcept {
        const uint64_t next = next_sequence_.load(std::memory_order_acquire);
        return next > 0 ? (next - 1) : 0;
    }

    /**
     * @brief Capture a consistent list of the active MemTable followed by pending
     *        immutable snapshots (ordered newest to oldest) for k-way merge iteration.
     */
    [[nodiscard]] std::vector<std::shared_ptr<const SkipListMemTable>>
    active_and_immutable_memtables() const;

private:
    Status wait_for_queue_capacity();
    Status freeze_active_locked(uint64_t* out_snapshot_id);
    void worker_loop();

    FlushCoordinatorOptions options_;
    FlushCallback flush_callback_;

    mutable std::mutex state_mutex_;
    std::shared_ptr<SkipListMemTable> active_;
    // Ordered oldest -> newest; readers scan in reverse (newest -> oldest).
    std::vector<MemTableSnapshot> immutable_snapshots_;

    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::condition_variable done_cv_;
    std::deque<MemTableSnapshot> flush_queue_;
    bool stopping_{false};
    bool stopped_{false};

    std::atomic<uint64_t> next_sequence_{1};
    std::atomic<uint64_t> next_snapshot_id_{1};
    uint64_t last_completed_snapshot_id_{0};

    mutable std::mutex stats_mutex_;
    FlushStats stats_{};
    Status last_error_{Status::OK()};

    std::thread worker_;
};

} // namespace vortex
