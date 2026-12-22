#include "vortex/flush_coordinator.hpp"
#include <utility>

namespace vortex {

FlushCoordinator::FlushCoordinator(FlushCoordinatorOptions options,
                                   FlushCallback flush_callback)
    : options_(options)
    , flush_callback_(std::move(flush_callback))
    , active_(std::make_shared<SkipListMemTable>(options_.arena_chunk_size)) {
    if (!flush_callback_) {
        flush_callback_ = [](const MemTableSnapshot&) -> Status {
            return Status::OK();
        };
    }
    worker_ = std::thread(&FlushCoordinator::worker_loop, this);
}

FlushCoordinator::~FlushCoordinator() {
    shutdown();
}

Status FlushCoordinator::wait_for_queue_capacity() {
    if (options_.max_immutable_queue == 0) {
        return Status::OK();
    }
    std::unique_lock<std::mutex> qlock(queue_mutex_);
    done_cv_.wait(qlock, [this]() {
        return stopping_ || flush_queue_.size() < options_.max_immutable_queue;
    });
    if (stopping_) {
        return Status::InvalidArgument("FlushCoordinator is stopping");
    }
    return Status::OK();
}

Status FlushCoordinator::put(uint64_t series_id, Timestamp ts, std::string_view value) {
    Status cap_st = wait_for_queue_capacity();
    if (!cap_st.ok()) {
        return cap_st;
    }

    std::lock_guard<std::mutex> lock(state_mutex_);
    if (stopped_) {
        return Status::InvalidArgument("FlushCoordinator is shut down");
    }

    const uint64_t seq = next_sequence_.fetch_add(1, std::memory_order_relaxed);
    Status st = active_->put(series_id, ts, value, seq);
    if (!st.ok()) {
        return st;
    }

    if (options_.max_memtable_bytes > 0 &&
        active_->approximate_memory_usage() >= options_.max_memtable_bytes) {
        return freeze_active_locked(nullptr);
    }
    return Status::OK();
}

Status FlushCoordinator::remove(uint64_t series_id, Timestamp ts) {
    Status cap_st = wait_for_queue_capacity();
    if (!cap_st.ok()) {
        return cap_st;
    }

    std::lock_guard<std::mutex> lock(state_mutex_);
    if (stopped_) {
        return Status::InvalidArgument("FlushCoordinator is shut down");
    }

    const uint64_t seq = next_sequence_.fetch_add(1, std::memory_order_relaxed);
    Status st = active_->remove(series_id, ts, seq);
    if (!st.ok()) {
        return st;
    }

    if (options_.max_memtable_bytes > 0 &&
        active_->approximate_memory_usage() >= options_.max_memtable_bytes) {
        return freeze_active_locked(nullptr);
    }
    return Status::OK();
}

void FlushCoordinator::advance_sequence_to(uint64_t min_next_sequence) noexcept {
    uint64_t cur = next_sequence_.load(std::memory_order_acquire);
    while (cur < min_next_sequence &&
           !next_sequence_.compare_exchange_weak(
               cur, min_next_sequence, std::memory_order_release, std::memory_order_acquire)) {
    }
}

Status FlushCoordinator::apply_batch(const std::vector<WriteBatchOp>& ops,
                                     uint64_t commit_sequence) {
    if (ops.empty()) {
        advance_sequence_to(commit_sequence + 1);
        return Status::OK();
    }

    Status cap_st = wait_for_queue_capacity();
    if (!cap_st.ok()) {
        return cap_st;
    }

    std::lock_guard<std::mutex> lock(state_mutex_);
    if (stopped_) {
        return Status::InvalidArgument("FlushCoordinator is shut down");
    }

    for (const auto& op : ops) {
        Status st = (op.entry_type == EntryType::Delete)
                        ? active_->remove(op.series_id, op.timestamp, commit_sequence)
                        : active_->put(op.series_id, op.timestamp, op.value, commit_sequence);
        if (!st.ok()) {
            return st;
        }
    }

    advance_sequence_to(commit_sequence + 1);

    if (options_.max_memtable_bytes > 0 &&
        active_->approximate_memory_usage() >= options_.max_memtable_bytes) {
        return freeze_active_locked(nullptr);
    }
    return Status::OK();
}

bool FlushCoordinator::get(uint64_t series_id, Timestamp ts, std::string& out_value,
                           bool* is_deleted) const {
    std::shared_ptr<SkipListMemTable> active_copy;
    std::vector<MemTableSnapshot> imm_copy;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        active_copy = active_;
        imm_copy = immutable_snapshots_;
    }

    if (active_copy && active_copy->get(series_id, ts, out_value, is_deleted)) {
        return true;
    }

    // Search immutable snapshots from newest to oldest
    for (auto it = imm_copy.rbegin(); it != imm_copy.rend(); ++it) {
        if (it->memtable && it->memtable->get(series_id, ts, out_value, is_deleted)) {
            return true;
        }
    }

    if (is_deleted != nullptr) {
        *is_deleted = false;
    }
    return false;
}

Status FlushCoordinator::freeze_active(uint64_t* out_snapshot_id) {
    Status cap_st = wait_for_queue_capacity();
    if (!cap_st.ok()) {
        return cap_st;
    }

    std::lock_guard<std::mutex> lock(state_mutex_);
    if (stopped_) {
        return Status::InvalidArgument("FlushCoordinator is shut down");
    }
    return freeze_active_locked(out_snapshot_id);
}

Status FlushCoordinator::freeze_active_locked(uint64_t* out_snapshot_id) {
    if (active_->entry_count() == 0) {
        if (out_snapshot_id != nullptr) {
            *out_snapshot_id = 0;
        }
        return Status::OK();
    }

    const uint64_t snap_id = next_snapshot_id_.fetch_add(1, std::memory_order_relaxed);
    std::shared_ptr<SkipListMemTable> frozen = std::move(active_);
    active_ = std::make_shared<SkipListMemTable>(options_.arena_chunk_size);

    MemTableSnapshot snapshot;
    snapshot.snapshot_id = snap_id;
    snapshot.min_sequence = frozen->min_sequence();
    snapshot.max_sequence = frozen->max_sequence();
    snapshot.entry_count = frozen->entry_count();
    snapshot.memory_bytes = frozen->approximate_memory_usage();
    snapshot.memtable = frozen;

    immutable_snapshots_.push_back(snapshot);

    {
        std::lock_guard<std::mutex> slock(stats_mutex_);
        stats_.total_flushes_requested += 1;
        stats_.pending_snapshots += 1;
    }

    {
        std::lock_guard<std::mutex> qlock(queue_mutex_);
        flush_queue_.push_back(std::move(snapshot));
    }
    queue_cv_.notify_one();

    if (out_snapshot_id != nullptr) {
        *out_snapshot_id = snap_id;
    }
    return Status::OK();
}

Status FlushCoordinator::wait_for_flush(uint64_t snapshot_id) {
    std::unique_lock<std::mutex> qlock(queue_mutex_);
    if (snapshot_id == 0) {
        done_cv_.wait(qlock, [this]() {
            std::lock_guard<std::mutex> slock(stats_mutex_);
            return flush_queue_.empty() && stats_.pending_snapshots == 0;
        });
    } else {
        done_cv_.wait(qlock, [this, snapshot_id]() {
            return last_completed_snapshot_id_ >= snapshot_id ||
                   (stopping_ && flush_queue_.empty());
        });
    }
    return last_error();
}

void FlushCoordinator::shutdown() {
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        if (stopped_) {
            return;
        }
        stopped_ = true;
    }

    {
        std::lock_guard<std::mutex> qlock(queue_mutex_);
        stopping_ = true;
    }
    queue_cv_.notify_all();
    done_cv_.notify_all();

    if (worker_.joinable()) {
        worker_.join();
    }
}

void FlushCoordinator::worker_loop() {
    while (true) {
        MemTableSnapshot snapshot;
        {
            std::unique_lock<std::mutex> qlock(queue_mutex_);
            queue_cv_.wait(qlock, [this]() {
                return stopping_ || !flush_queue_.empty();
            });
            if (stopping_ && flush_queue_.empty()) {
                break;
            }
            snapshot = std::move(flush_queue_.front());
            flush_queue_.pop_front();
        }

        Status st = flush_callback_(snapshot);

        // Remove flushed snapshot from active immutable list
        {
            std::lock_guard<std::mutex> state_lock(state_mutex_);
            for (auto it = immutable_snapshots_.begin(); it != immutable_snapshots_.end(); ++it) {
                if (it->snapshot_id == snapshot.snapshot_id) {
                    immutable_snapshots_.erase(it);
                    break;
                }
            }
        }

        {
            std::lock_guard<std::mutex> slock(stats_mutex_);
            if (stats_.pending_snapshots > 0) {
                stats_.pending_snapshots -= 1;
            }
            if (st.ok()) {
                stats_.total_flushes_completed += 1;
                stats_.total_entries_flushed += snapshot.entry_count;
                stats_.total_bytes_flushed += snapshot.memory_bytes;
            } else {
                stats_.total_flushes_failed += 1;
                last_error_ = st;
            }
        }

        {
            std::lock_guard<std::mutex> qlock(queue_mutex_);
            if (snapshot.snapshot_id > last_completed_snapshot_id_) {
                last_completed_snapshot_id_ = snapshot.snapshot_id;
            }
        }
        done_cv_.notify_all();
    }
}

FlushStats FlushCoordinator::stats() const {
    std::lock_guard<std::mutex> slock(stats_mutex_);
    return stats_;
}

Status FlushCoordinator::last_error() const {
    std::lock_guard<std::mutex> slock(stats_mutex_);
    return last_error_;
}

size_t FlushCoordinator::active_entry_count() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return active_->entry_count();
}

size_t FlushCoordinator::active_memory_usage() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return active_->approximate_memory_usage();
}

size_t FlushCoordinator::pending_snapshot_count() const {
    std::lock_guard<std::mutex> slock(stats_mutex_);
    return stats_.pending_snapshots;
}

std::vector<std::shared_ptr<const SkipListMemTable>>
FlushCoordinator::active_and_immutable_memtables() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    std::vector<std::shared_ptr<const SkipListMemTable>> tables;
    tables.reserve(1 + immutable_snapshots_.size());
    if (active_) {
        tables.push_back(active_);
    }
    for (auto it = immutable_snapshots_.rbegin(); it != immutable_snapshots_.rend(); ++it) {
        if (it->memtable) {
            tables.push_back(it->memtable);
        }
    }
    return tables;
}

} // namespace vortex
