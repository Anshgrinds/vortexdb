#include "vortex/transaction.hpp"

#include <algorithm>
#include <cstring>

namespace vortex {

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr size_t kTxnWalHeaderBytes = 28; // 4 magic + 1 ver + 1 flags + 2 rsv + 8 txn + 8 seq + 4 ops
constexpr size_t kTxnWalMinOpBytes = 21;  // 1 type + 8 sid + 8 ts + 4 val_len

void append_le32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void append_le64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    }
    return v;
}

bool normalize_user_key_range(const UserKey& start_key,
                              const UserKey& end_key,
                              bool start_inclusive,
                              bool end_inclusive,
                              UserKey& out_start,
                              UserKey& out_end) noexcept {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

    if (start_inclusive) {
        out_start = start_key;
    } else {
        if (start_key.timestamp < kMaxU64) {
            out_start = UserKey{start_key.series_id, start_key.timestamp + 1};
        } else if (start_key.series_id < kMaxU64) {
            out_start = UserKey{start_key.series_id + 1, 0};
        } else {
            return false;
        }
    }

    if (end_inclusive) {
        out_end = end_key;
    } else {
        if (end_key.timestamp > 0) {
            out_end = UserKey{end_key.series_id, end_key.timestamp - 1};
        } else if (end_key.series_id > 0) {
            out_end = UserKey{end_key.series_id - 1, kMaxU64};
        } else {
            return false;
        }
    }

    return !(out_end < out_start);
}

} // namespace

// ============================================================================
// Enum String Helpers
// ============================================================================

const char* isolation_level_name(IsolationLevel level) noexcept {
    switch (level) {
        case IsolationLevel::ReadCommitted:
            return "ReadCommitted";
        case IsolationLevel::SnapshotIsolation:
            return "SnapshotIsolation";
        case IsolationLevel::Serializable:
            return "Serializable";
        default:
            return "Unknown";
    }
}

const char* concurrency_mode_name(ConcurrencyMode mode) noexcept {
    switch (mode) {
        case ConcurrencyMode::Optimistic:
            return "Optimistic";
        case ConcurrencyMode::Pessimistic:
            return "Pessimistic";
        default:
            return "Unknown";
    }
}

const char* transaction_state_name(TransactionState state) noexcept {
    switch (state) {
        case TransactionState::Active:
            return "Active";
        case TransactionState::Committed:
            return "Committed";
        case TransactionState::Aborted:
            return "Aborted";
        default:
            return "Unknown";
    }
}

// ============================================================================
// Atomic WAL Transaction Batch Codec
// ============================================================================

std::vector<uint8_t> encode_txn_wal_batch(const TxnWalBatch& batch) {
    size_t total_bytes = kTxnWalHeaderBytes;
    for (const auto& op : batch.ops) {
        total_bytes += kTxnWalMinOpBytes + op.value.size();
    }

    std::vector<uint8_t> buf;
    buf.reserve(total_bytes);

    // Header: Magic (4B) | Version (1B) | Flags (1B) | Reserved (2B)
    buf.push_back(TXN_WAL_BATCH_MAGIC[0]);
    buf.push_back(TXN_WAL_BATCH_MAGIC[1]);
    buf.push_back(TXN_WAL_BATCH_MAGIC[2]);
    buf.push_back(TXN_WAL_BATCH_MAGIC[3]);
    buf.push_back(TXN_WAL_BATCH_VERSION);
    buf.push_back(0u);
    buf.push_back(0u);
    buf.push_back(0u);

    append_le64(buf, batch.txn_id);
    append_le64(buf, batch.commit_sequence);
    append_le32(buf, static_cast<uint32_t>(batch.ops.size()));

    for (const auto& op : batch.ops) {
        buf.push_back(static_cast<uint8_t>(op.entry_type));
        append_le64(buf, op.series_id);
        append_le64(buf, op.timestamp);
        append_le32(buf, static_cast<uint32_t>(op.value.size()));
        if (!op.value.empty()) {
            const auto* raw = reinterpret_cast<const uint8_t*>(op.value.data());
            buf.insert(buf.end(), raw, raw + op.value.size());
        }
    }

    return buf;
}

Status decode_txn_wal_batch(const void* data, size_t length, TxnWalBatch& out_batch) {
    out_batch = TxnWalBatch{};

    if (data == nullptr || length < kTxnWalHeaderBytes) {
        return Status::Corruption("TxnWalBatch payload truncated below 28-byte header");
    }

    const auto* ptr = static_cast<const uint8_t*>(data);
    const auto* end = ptr + length;

    if (std::memcmp(ptr, TXN_WAL_BATCH_MAGIC, sizeof(TXN_WAL_BATCH_MAGIC)) != 0) {
        return Status::Corruption("TxnWalBatch invalid magic header");
    }
    ptr += 4;

    const uint8_t version = *ptr++;
    if (version != TXN_WAL_BATCH_VERSION) {
        return Status::Corruption("TxnWalBatch unsupported format version");
    }
    ptr += 3; // flags + reserved

    out_batch.txn_id = read_le64(ptr);
    ptr += 8;
    out_batch.commit_sequence = read_le64(ptr);
    ptr += 8;
    const uint32_t op_count = read_le32(ptr);
    ptr += 4;

    const size_t remaining = static_cast<size_t>(end - ptr);
    if (static_cast<uint64_t>(op_count) * static_cast<uint64_t>(kTxnWalMinOpBytes) > remaining) {
        return Status::Corruption("TxnWalBatch op_count exceeds payload bounds");
    }

    out_batch.ops.reserve(op_count);
    for (uint32_t i = 0; i < op_count; ++i) {
        if (static_cast<size_t>(end - ptr) < kTxnWalMinOpBytes) {
            return Status::Corruption("TxnWalBatch truncated operation header");
        }
        const uint8_t raw_type = *ptr++;
        if (raw_type != static_cast<uint8_t>(EntryType::Put) &&
            raw_type != static_cast<uint8_t>(EntryType::Delete)) {
            return Status::Corruption("TxnWalBatch invalid EntryType tag");
        }

        WriteBatchOp op;
        op.entry_type = static_cast<EntryType>(raw_type);
        op.series_id = read_le64(ptr);
        ptr += 8;
        op.timestamp = read_le64(ptr);
        ptr += 8;
        const uint32_t val_len = read_le32(ptr);
        ptr += 4;

        if (static_cast<size_t>(end - ptr) < val_len) {
            return Status::Corruption("TxnWalBatch value length overflows payload");
        }
        if (val_len > 0) {
            op.value.assign(reinterpret_cast<const char*>(ptr), val_len);
            ptr += val_len;
        }
        out_batch.ops.push_back(std::move(op));
    }

    if (ptr != end) {
        return Status::Corruption("TxnWalBatch has unexpected trailing bytes");
    }

    return Status::OK();
}

// ============================================================================
// ManagedSnapshot Implementation
// ============================================================================

ManagedSnapshot::ManagedSnapshot(TransactionManager* manager,
                                 uint64_t sequence,
                                 ReadSnapshot read_snapshot) noexcept
    : manager_(manager)
    , sequence_(sequence)
    , read_snapshot_(std::move(read_snapshot))
    , active_(manager != nullptr) {}

ManagedSnapshot::~ManagedSnapshot() {
    release();
}

ManagedSnapshot::ManagedSnapshot(ManagedSnapshot&& other) noexcept
    : manager_(other.manager_)
    , sequence_(other.sequence_)
    , read_snapshot_(std::move(other.read_snapshot_))
    , active_(other.active_) {
    other.manager_ = nullptr;
    other.sequence_ = 0;
    other.active_ = false;
}

ManagedSnapshot& ManagedSnapshot::operator=(ManagedSnapshot&& other) noexcept {
    if (this != &other) {
        release();
        manager_ = other.manager_;
        sequence_ = other.sequence_;
        read_snapshot_ = std::move(other.read_snapshot_);
        active_ = other.active_;
        other.manager_ = nullptr;
        other.sequence_ = 0;
        other.active_ = false;
    }
    return *this;
}

void ManagedSnapshot::release() noexcept {
    if (active_ && manager_ != nullptr) {
        manager_->unregister_snapshot(sequence_);
        active_ = false;
        manager_ = nullptr;
        read_snapshot_ = ReadSnapshot{};
    }
}

Status ManagedSnapshot::get(const UserKey& key,
                            std::string& out_value,
                            ReadOptions options,
                            PointQueryTrace* out_trace) const {
    if (!valid() || manager_->query_engine() == nullptr) {
        return Status::InvalidArgument("ManagedSnapshot is released or unbound");
    }
    options.snapshot_sequence = sequence_;
    options.pin_snapshot_sequence = false;
    return manager_->query_engine()->get_with_snapshot(
        read_snapshot_, key, out_value, options, out_trace);
}

bool ManagedSnapshot::exists(uint64_t series_id, Timestamp ts, ReadOptions options) const {
    std::string ignored;
    return get(UserKey{series_id, ts}, ignored, options, nullptr).ok();
}

ScanIterator ManagedSnapshot::new_scan_iterator(const UserKey& start_key,
                                                const UserKey& end_key,
                                                ScanOptions options) const {
    if (!valid() || manager_->query_engine() == nullptr) {
        return ScanIterator{};
    }
    options.read_options.snapshot_sequence = sequence_;
    options.read_options.pin_snapshot_sequence = false;
    return manager_->query_engine()->new_scan_iterator_with_snapshot(
        read_snapshot_, start_key, end_key, options);
}

Status ManagedSnapshot::scan(const UserKey& start_key,
                             const UserKey& end_key,
                             std::vector<QueryResult>& out_results,
                             ScanOptions options,
                             ScanTrace* out_trace) const {
    out_results.clear();
    if (!valid() || manager_->query_engine() == nullptr) {
        return Status::InvalidArgument("ManagedSnapshot is released or unbound");
    }
    ScanIterator it = new_scan_iterator(start_key, end_key, options);
    while (it.valid()) {
        out_results.push_back(it.current_result());
        it.next();
    }
    if (out_trace != nullptr) {
        *out_trace = it.trace();
    }
    if (!it.status().ok()) {
        out_results.clear();
        return it.status();
    }
    return Status::OK();
}

Status ManagedSnapshot::scan_series(uint64_t series_id,
                                    Timestamp start_ts,
                                    Timestamp end_ts,
                                    std::vector<QueryResult>& out_results,
                                    ScanOptions options,
                                    ScanTrace* out_trace) const {
    return scan(UserKey{series_id, start_ts}, UserKey{series_id, end_ts},
                out_results, options, out_trace);
}

// ============================================================================
// Transaction Implementation
// ============================================================================

Transaction::Transaction(TransactionManager* manager,
                         uint64_t txn_id,
                         uint64_t start_sequence,
                         ReadSnapshot pinned_snapshot,
                         bool has_snapshot_registration,
                         bool has_rw_registration,
                         TransactionOptions options) noexcept
    : manager_(manager)
    , txn_id_(txn_id)
    , start_sequence_(start_sequence)
    , commit_sequence_(0)
    , state_(manager != nullptr ? TransactionState::Active : TransactionState::Aborted)
    , options_(options)
    , pinned_snapshot_(std::move(pinned_snapshot))
    , has_snapshot_registration_(has_snapshot_registration)
    , has_rw_registration_(has_rw_registration) {}

Transaction::~Transaction() {
    if (is_active()) {
        (void)rollback();
    }
}

Transaction::Transaction(Transaction&& other) noexcept
    : manager_(other.manager_)
    , txn_id_(other.txn_id_)
    , start_sequence_(other.start_sequence_)
    , commit_sequence_(other.commit_sequence_)
    , state_(other.state_)
    , options_(other.options_)
    , pinned_snapshot_(std::move(other.pinned_snapshot_))
    , has_snapshot_registration_(other.has_snapshot_registration_)
    , has_rw_registration_(other.has_rw_registration_)
    , write_set_(std::move(other.write_set_))
    , undo_log_(std::move(other.undo_log_))
    , savepoints_(std::move(other.savepoints_))
    , read_keys_(std::move(other.read_keys_))
    , read_ranges_(std::move(other.read_ranges_))
    , held_locks_(std::move(other.held_locks_)) {
    other.manager_ = nullptr;
    other.txn_id_ = 0;
    other.start_sequence_ = 0;
    other.commit_sequence_ = 0;
    other.state_ = TransactionState::Aborted;
    other.has_snapshot_registration_ = false;
    other.has_rw_registration_ = false;
    other.held_locks_.clear();
}

Transaction& Transaction::operator=(Transaction&& other) noexcept {
    if (this != &other) {
        if (is_active()) {
            (void)rollback();
        }
        manager_ = other.manager_;
        txn_id_ = other.txn_id_;
        start_sequence_ = other.start_sequence_;
        commit_sequence_ = other.commit_sequence_;
        state_ = other.state_;
        options_ = other.options_;
        pinned_snapshot_ = std::move(other.pinned_snapshot_);
        has_snapshot_registration_ = other.has_snapshot_registration_;
        has_rw_registration_ = other.has_rw_registration_;
        write_set_ = std::move(other.write_set_);
        undo_log_ = std::move(other.undo_log_);
        savepoints_ = std::move(other.savepoints_);
        read_keys_ = std::move(other.read_keys_);
        read_ranges_ = std::move(other.read_ranges_);
        held_locks_ = std::move(other.held_locks_);

        other.manager_ = nullptr;
        other.txn_id_ = 0;
        other.start_sequence_ = 0;
        other.commit_sequence_ = 0;
        other.state_ = TransactionState::Aborted;
        other.has_snapshot_registration_ = false;
        other.has_rw_registration_ = false;
        other.held_locks_.clear();
    }
    return *this;
}

Status Transaction::ensure_active() const {
    if (manager_ == nullptr) {
        return Status::InvalidArgument("Transaction handle is empty/moved-from");
    }
    if (state_ == TransactionState::Committed) {
        return Status::InvalidArgument("Transaction already committed");
    }
    if (state_ == TransactionState::Aborted) {
        return Status::Aborted("Transaction already aborted");
    }
    return Status::OK();
}

Status Transaction::ensure_writable() const {
    Status st = ensure_active();
    if (!st.ok()) {
        return st;
    }
    if (options_.read_only) {
        return Status::InvalidArgument("Cannot mutate inside a read-only transaction");
    }
    return Status::OK();
}

void Transaction::release_resources() noexcept {
    if (manager_ == nullptr) {
        return;
    }
    if (!held_locks_.empty()) {
        manager_->release_key_locks(txn_id_, held_locks_);
        held_locks_.clear();
    }
    if (has_snapshot_registration_) {
        manager_->unregister_snapshot(start_sequence_);
        has_snapshot_registration_ = false;
    }
    if (has_rw_registration_) {
        manager_->unregister_rw_start(start_sequence_);
        has_rw_registration_ = false;
    }
    pinned_snapshot_ = ReadSnapshot{};
    write_set_.clear();
    undo_log_.clear();
    savepoints_.clear();
    read_keys_.clear();
    read_ranges_.clear();
}

Status Transaction::acquire_write_lock_if_needed(const UserKey& key, bool force_lock) {
    if (!force_lock && options_.concurrency != ConcurrencyMode::Pessimistic) {
        return Status::OK();
    }
    const bool already_held = (held_locks_.find(key) != held_locks_.end());
    if (!already_held) {
        const uint64_t timeout = (options_.lock_timeout_ms > 0)
                                     ? options_.lock_timeout_ms
                                     : manager_->options_.lock_timeout_ms;
        Status lock_st = manager_->acquire_key_lock(txn_id_, key, timeout);
        if (!lock_st.ok()) {
            return lock_st;
        }
        held_locks_.insert(key);
    }

    // Under Snapshot Isolation / Serializable, validate that no concurrent commit
    // modified `key` after our snapshot start_sequence (prevents lost updates in 2PL).
    if (!already_held && options_.isolation != IsolationLevel::ReadCommitted) {
        Status conflict_st = manager_->check_key_conflict_since(start_sequence_, key);
        if (!conflict_st.ok()) {
            std::unordered_set<UserKey, UserKeyHash> single_release;
            single_release.insert(key);
            manager_->release_key_locks(txn_id_, single_release);
            held_locks_.erase(key);
            return conflict_st;
        }
    }

    return Status::OK();
}

Status Transaction::put(const UserKey& key, std::string_view value) {
    Status st = ensure_writable();
    if (!st.ok()) {
        return st;
    }

    st = acquire_write_lock_if_needed(key, false);
    if (!st.ok()) {
        return st;
    }

    UndoEntry undo;
    undo.key = key;
    auto it = write_set_.find(key);
    if (it != write_set_.end()) {
        undo.had_previous = true;
        undo.previous = it->second;
        it->second.entry_type = EntryType::Put;
        it->second.value.assign(value.data(), value.size());
    } else {
        undo.had_previous = false;
        WriteIntent intent;
        intent.entry_type = EntryType::Put;
        intent.value.assign(value.data(), value.size());
        write_set_.emplace(key, std::move(intent));
    }
    undo_log_.push_back(std::move(undo));
    return Status::OK();
}

Status Transaction::remove(const UserKey& key) {
    Status st = ensure_writable();
    if (!st.ok()) {
        return st;
    }

    st = acquire_write_lock_if_needed(key, false);
    if (!st.ok()) {
        return st;
    }

    UndoEntry undo;
    undo.key = key;
    auto it = write_set_.find(key);
    if (it != write_set_.end()) {
        undo.had_previous = true;
        undo.previous = it->second;
        it->second.entry_type = EntryType::Delete;
        it->second.value.clear();
    } else {
        undo.had_previous = false;
        WriteIntent intent;
        intent.entry_type = EntryType::Delete;
        write_set_.emplace(key, std::move(intent));
    }
    undo_log_.push_back(std::move(undo));
    return Status::OK();
}

Status Transaction::set_savepoint(std::string name) {
    Status st = ensure_active();
    if (!st.ok()) {
        return st;
    }
    if (name.empty()) {
        return Status::InvalidArgument("Savepoint name must not be empty");
    }
    // Overwrite existing savepoint with same name by appending latest marker (SQL standard).
    savepoints_.push_back(Savepoint{std::move(name), undo_log_.size()});
    return Status::OK();
}

Status Transaction::rollback_to_savepoint(std::string_view name) {
    Status st = ensure_active();
    if (!st.ok()) {
        return st;
    }

    size_t sp_idx = savepoints_.size();
    for (size_t i = savepoints_.size(); i > 0; --i) {
        if (savepoints_[i - 1].name == name) {
            sp_idx = i - 1;
            break;
        }
    }
    if (sp_idx == savepoints_.size()) {
        return Status::NotFound("Savepoint not found: " + std::string(name));
    }

    const size_t target_pos = savepoints_[sp_idx].undo_position;
    while (undo_log_.size() > target_pos) {
        UndoEntry entry = std::move(undo_log_.back());
        undo_log_.pop_back();
        if (entry.had_previous) {
            write_set_[entry.key] = std::move(entry.previous);
        } else {
            write_set_.erase(entry.key);
        }
    }

    // Pop any nested savepoints created after the target savepoint; keep target itself.
    savepoints_.resize(sp_idx + 1);
    return Status::OK();
}

Status Transaction::release_savepoint(std::string_view name) {
    Status st = ensure_active();
    if (!st.ok()) {
        return st;
    }

    size_t sp_idx = savepoints_.size();
    for (size_t i = savepoints_.size(); i > 0; --i) {
        if (savepoints_[i - 1].name == name) {
            sp_idx = i - 1;
            break;
        }
    }
    if (sp_idx == savepoints_.size()) {
        return Status::NotFound("Savepoint not found: " + std::string(name));
    }

    savepoints_.resize(sp_idx);
    return Status::OK();
}

Status Transaction::get(const UserKey& key,
                        std::string& out_value,
                        ReadOptions options,
                        PointQueryTrace* out_trace) {
    Status st = ensure_active();
    if (!st.ok()) {
        return st;
    }

    if (options_.isolation == IsolationLevel::Serializable && !options_.read_only) {
        read_keys_.insert(key);
    }

    // 1. Read-Your-Own-Writes (private transaction write buffer).
    auto ws_it = write_set_.find(key);
    if (ws_it != write_set_.end()) {
        if (out_trace != nullptr) {
            *out_trace = PointQueryTrace{};
            out_trace->resolved_from = ReadSource::ActiveMemTable;
            out_trace->found = (ws_it->second.entry_type == EntryType::Put);
            out_trace->hit_tombstone = (ws_it->second.entry_type == EntryType::Delete);
        }
        if (ws_it->second.entry_type == EntryType::Delete) {
            out_value.clear();
            return Status::NotFound();
        }
        out_value = ws_it->second.value;
        return Status::OK();
    }

    // 2. Lock-free MVCC read from storage snapshot.
    if (manager_->query_engine() == nullptr) {
        out_value.clear();
        return Status::NotFound();
    }

    if (options_.isolation == IsolationLevel::ReadCommitted) {
        const uint64_t fresh_seq = manager_->published_sequence();
        ReadSnapshot fresh_snap = manager_->query_engine()->capture_snapshot(fresh_seq, false);
        options.snapshot_sequence = fresh_seq;
        options.pin_snapshot_sequence = false;
        return manager_->query_engine()->get_with_snapshot(
            fresh_snap, key, out_value, options, out_trace);
    }

    options.snapshot_sequence = start_sequence_;
    options.pin_snapshot_sequence = false;
    return manager_->query_engine()->get_with_snapshot(
        pinned_snapshot_, key, out_value, options, out_trace);
}

Status Transaction::get_for_update(const UserKey& key,
                                   std::string& out_value,
                                   ReadOptions options,
                                   PointQueryTrace* out_trace) {
    Status st = ensure_writable();
    if (!st.ok()) {
        return st;
    }

    st = acquire_write_lock_if_needed(key, /*force_lock=*/true);
    if (!st.ok()) {
        return st;
    }

    return get(key, out_value, options, out_trace);
}

bool Transaction::exists(uint64_t series_id, Timestamp ts, ReadOptions options) {
    std::string ignored;
    return get(UserKey{series_id, ts}, ignored, options, nullptr).ok();
}

Status Transaction::scan(const UserKey& start_key,
                         const UserKey& end_key,
                         std::vector<QueryResult>& out_results,
                         ScanOptions options) {
    out_results.clear();
    Status st = ensure_active();
    if (!st.ok()) {
        return st;
    }

    UserKey norm_start{};
    UserKey norm_end{};
    if (!normalize_user_key_range(start_key, end_key, options.start_inclusive,
                                  options.end_inclusive, norm_start, norm_end)) {
        return Status::OK();
    }

    if (options_.isolation == IsolationLevel::Serializable && !options_.read_only) {
        read_ranges_.push_back(KeyRange{norm_start, norm_end});
    }

    // Prepare underlying storage ScanIterator at effective MVCC snapshot.
    ReadSnapshot fresh_snap;
    const ReadSnapshot* snap_ptr = &pinned_snapshot_;
    uint64_t effective_seq = start_sequence_;

    if (options_.isolation == IsolationLevel::ReadCommitted && manager_->query_engine() != nullptr) {
        effective_seq = manager_->published_sequence();
        fresh_snap = manager_->query_engine()->capture_snapshot(effective_seq, false);
        snap_ptr = &fresh_snap;
    }

    ScanIterator storage_iter;
    if (manager_->query_engine() != nullptr) {
        ScanOptions storage_opts = options;
        storage_opts.read_options.snapshot_sequence = effective_seq;
        storage_opts.read_options.pin_snapshot_sequence = false;
        storage_opts.read_options.include_tombstones = false;
        storage_opts.start_inclusive = true;
        storage_opts.end_inclusive = true;
        storage_opts.offset = 0;
        storage_opts.limit = 0;

        storage_iter = manager_->query_engine()->new_scan_iterator_with_snapshot(
            *snap_ptr, norm_start, norm_end, storage_opts);
    }

    auto ws_it = write_set_.lower_bound(norm_start);
    const auto ws_end = write_set_.upper_bound(norm_end);
    const bool include_tombstones = options.read_options.include_tombstones;
    size_t skipped = 0;

    auto emit = [&](QueryResult&& res) -> bool {
        if (skipped < options.offset) {
            ++skipped;
            return true;
        }
        out_results.push_back(std::move(res));
        if (options.limit > 0 && out_results.size() >= options.limit) {
            return false;
        }
        return true;
    };

    while (storage_iter.valid() || ws_it != ws_end) {
        const bool has_ws = (ws_it != ws_end);
        const bool has_st = storage_iter.valid();

        if (has_ws && (!has_st || ws_it->first < storage_iter.key())) {
            if (ws_it->second.entry_type == EntryType::Put || include_tombstones) {
                QueryResult res;
                res.key = ws_it->first;
                res.sequence = 0; // Uncommitted local write
                res.entry_type = ws_it->second.entry_type;
                res.value = ws_it->second.value;
                if (!emit(std::move(res))) {
                    break;
                }
            }
            ++ws_it;
        } else if (has_ws && has_st && ws_it->first == storage_iter.key()) {
            // Uncommitted write overrides committed storage entry.
            if (ws_it->second.entry_type == EntryType::Put || include_tombstones) {
                QueryResult res;
                res.key = ws_it->first;
                res.sequence = 0;
                res.entry_type = ws_it->second.entry_type;
                res.value = ws_it->second.value;
                if (!emit(std::move(res))) {
                    break;
                }
            }
            ++ws_it;
            storage_iter.next();
        } else {
            QueryResult res = storage_iter.current_result();
            if (!emit(std::move(res))) {
                break;
            }
            storage_iter.next();
        }
    }

    if (!storage_iter.status().ok()) {
        out_results.clear();
        return storage_iter.status();
    }

    return Status::OK();
}

Status Transaction::scan_series(uint64_t series_id,
                                Timestamp start_ts,
                                Timestamp end_ts,
                                std::vector<QueryResult>& out_results,
                                ScanOptions options) {
    return scan(UserKey{series_id, start_ts}, UserKey{series_id, end_ts}, out_results, options);
}

Status Transaction::commit() {
    Status st = ensure_active();
    if (!st.ok()) {
        return st;
    }
    return manager_->commit_transaction(*this);
}

Status Transaction::rollback() {
    if (manager_ == nullptr) {
        return Status::OK();
    }
    if (state_ == TransactionState::Committed) {
        return Status::InvalidArgument("Cannot rollback a committed transaction");
    }
    if (state_ == TransactionState::Aborted) {
        return Status::OK();
    }

    TransactionManager* mgr = manager_;
    const bool ro = options_.read_only;
    state_ = TransactionState::Aborted;
    release_resources();
    mgr->unregister_active_txn(ro, TransactionState::Aborted);
    mgr->stats_.total_rolled_back.fetch_add(1, std::memory_order_relaxed);
    return Status::OK();
}

// ============================================================================
// TransactionManager Implementation
// ============================================================================

TransactionManager::TransactionManager(FlushCoordinator* flush_coordinator,
                                       CompactionEngine* compaction_engine,
                                       QueryEngine* query_engine,
                                       TransactionManagerOptions options)
    : flush_coordinator_(flush_coordinator)
    , compaction_engine_(compaction_engine)
    , options_(std::move(options)) {
    if (query_engine != nullptr) {
        query_engine_ = query_engine;
    } else if (flush_coordinator_ != nullptr || compaction_engine_ != nullptr) {
        std::shared_ptr<BlockCache> cache;
        if (compaction_engine_ != nullptr) {
            cache = compaction_engine_->options().sstable_options.block_cache;
        }
        owned_query_engine_ = std::make_unique<QueryEngine>(
            flush_coordinator_, compaction_engine_, std::move(cache));
        query_engine_ = owned_query_engine_.get();
    }

    // Synchronize sequence counters with any pre-existing MemTable or SSTable entries.
    uint64_t max_existing_seq = 0;
    if (flush_coordinator_ != nullptr) {
        max_existing_seq = std::max(max_existing_seq, flush_coordinator_->latest_sequence());
    }
    if (compaction_engine_ != nullptr) {
        const LevelSnapshot snap = compaction_engine_->snapshot();
        for (const auto& lvl : snap.levels) {
            for (const auto& meta : lvl) {
                if (meta.has_keys && meta.max_sequence > max_existing_seq) {
                    max_existing_seq = meta.max_sequence;
                }
            }
        }
    }

    published_sequence_.store(max_existing_seq, std::memory_order_release);
    next_sequence_.store(max_existing_seq + 1, std::memory_order_release);
    if (flush_coordinator_ != nullptr) {
        flush_coordinator_->advance_sequence_to(max_existing_seq + 1);
    }

    // Wire MVCC compaction garbage-collection watermark callback.
    if (compaction_engine_ != nullptr && options_.register_compaction_watermark) {
        compaction_engine_->set_snapshot_watermark_callback(
            [this]() noexcept { return compaction_watermark_sequence(); });
    }

    // Auto-recover and open managed WAL if configured.
    if (!options_.wal_path.empty()) {
        if (options_.auto_recover_wal && std::filesystem::exists(options_.wal_path)) {
            init_status_ = recover_from_wal(options_.wal_path, nullptr);
        }
        if (init_status_.ok()) {
            WalWriterOptions wopts = options_.wal_options;
            wopts.append_existing = true;
            init_status_ = open_wal(options_.wal_path, wopts);
        }
    }
}

TransactionManager::~TransactionManager() {
    if (compaction_engine_ != nullptr && options_.register_compaction_watermark) {
        compaction_engine_->set_snapshot_watermark_callback(nullptr);
    }
    close_wal();
}

Status TransactionManager::open_wal(const std::filesystem::path& path,
                                    const WalWriterOptions& options) {
    std::lock_guard<std::mutex> lock(commit_mutex_);
    if (wal_writer_) {
        wal_writer_->close();
        wal_writer_.reset();
    }
    auto writer = std::make_unique<WalWriter>();
    Status st = writer->open(path, options);
    if (!st.ok()) {
        return st;
    }
    wal_writer_ = std::move(writer);
    options_.wal_path = path;
    options_.wal_options = options;
    return Status::OK();
}

void TransactionManager::close_wal() noexcept {
    std::lock_guard<std::mutex> lock(commit_mutex_);
    if (wal_writer_) {
        wal_writer_->close();
        wal_writer_.reset();
    }
}

Status TransactionManager::recover_from_wal(const std::filesystem::path& wal_path,
                                            WalRecoveryReport* out_report) {
    if (flush_coordinator_ == nullptr) {
        return Status::InvalidArgument("Cannot recover WAL without an attached FlushCoordinator");
    }

    std::lock_guard<std::mutex> lock(commit_mutex_);

    if (!std::filesystem::exists(wal_path)) {
        if (out_report != nullptr) {
            *out_report = WalRecoveryReport{};
        }
        return Status::OK();
    }

    // Close active writer handle if pointing at the same WAL file (required on Windows).
    bool reopen_writer = false;
    WalWriterOptions saved_wopts = options_.wal_options;
    if (wal_writer_ && wal_writer_->is_open() && wal_writer_->path() == wal_path) {
        wal_writer_->close();
        wal_writer_.reset();
        reopen_writer = true;
    }

    WalReaderOptions ropts;
    ropts.recovery_mode = WalRecoveryMode::TruncateCorrupted;
    ropts.verify_checksums = true;

    WalReader reader;
    Status st = reader.open(wal_path, ropts);
    if (!st.ok()) {
        return st;
    }

    std::vector<WalRecord> records;
    WalRecoveryReport report{};
    st = reader.read_all(records, &report);
    reader.close();
    if (!st.ok()) {
        return st;
    }

    uint64_t max_seq = published_sequence_.load(std::memory_order_acquire);
    uint64_t max_txn = next_txn_id_.load(std::memory_order_acquire) - 1;

    for (const auto& rec : records) {
        if (rec.type != WalRecordType::Batch) {
            continue;
        }
        TxnWalBatch batch;
        Status dec_st = decode_txn_wal_batch(rec.payload, batch);
        if (!dec_st.ok()) {
            return dec_st;
        }
        if (batch.commit_sequence == 0) {
            return Status::Corruption("Recovered TxnWalBatch has invalid commit_sequence 0");
        }
        if (batch.txn_id > max_txn) {
            max_txn = batch.txn_id;
        }
        if (batch.commit_sequence > max_seq) {
            in_flight_commits_.fetch_add(1, std::memory_order_acq_rel);
            Status apply_st = flush_coordinator_->apply_batch(batch.ops, batch.commit_sequence);
            if (!apply_st.ok()) {
                in_flight_commits_.fetch_sub(1, std::memory_order_acq_rel);
                return apply_st;
            }
            max_seq = batch.commit_sequence;
            published_sequence_.store(max_seq, std::memory_order_release);
            in_flight_commits_.fetch_sub(1, std::memory_order_acq_rel);
            stats_.wal_batches_recovered.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Advance sequence & txn_id generators strictly beyond recovered state.
    uint64_t cur_next_seq = next_sequence_.load(std::memory_order_acquire);
    while (cur_next_seq <= max_seq &&
           !next_sequence_.compare_exchange_weak(
               cur_next_seq, max_seq + 1, std::memory_order_release, std::memory_order_acquire)) {
    }
    flush_coordinator_->advance_sequence_to(max_seq + 1);

    uint64_t cur_next_txn = next_txn_id_.load(std::memory_order_acquire);
    while (cur_next_txn <= max_txn &&
           !next_txn_id_.compare_exchange_weak(
               cur_next_txn, max_txn + 1, std::memory_order_release, std::memory_order_acquire)) {
    }

    if (reopen_writer) {
        saved_wopts.append_existing = true;
        auto writer = std::make_unique<WalWriter>();
        Status open_st = writer->open(wal_path, saved_wopts);
        if (!open_st.ok()) {
            return open_st;
        }
        wal_writer_ = std::move(writer);
    }

    if (out_report != nullptr) {
        *out_report = std::move(report);
    }
    return Status::OK();
}

// ============================================================================
// Transaction & Snapshot Creation (Never Blocks on Committing Writers)
// ============================================================================

Transaction TransactionManager::begin() {
    TransactionOptions opts;
    opts.isolation = options_.default_isolation;
    opts.concurrency = options_.default_concurrency;
    return begin(opts);
}

Transaction TransactionManager::begin(TransactionOptions options) {
    const uint64_t id = next_txn_id_.fetch_add(1, std::memory_order_relaxed);
    const bool needs_snapshot = (options.isolation != IsolationLevel::ReadCommitted);
    const bool needs_rw_reg =
        (!options.read_only && options.isolation != IsolationLevel::ReadCommitted);

    uint64_t start_seq = 0;
    {
        std::lock_guard<std::mutex> slock(snapshot_mutex_);
        start_seq = published_sequence_.load(std::memory_order_acquire);
        if (needs_snapshot) {
            ++active_snapshots_[start_seq];
            ++active_snapshot_count_;
        }
        if (needs_rw_reg) {
            ++active_rw_start_seqs_[start_seq];
        }
        ++active_txn_count_;
        if (options.read_only) {
            ++active_ro_txn_count_;
        }
    }

    stats_.total_begun.fetch_add(1, std::memory_order_relaxed);
    if (options.read_only) {
        stats_.read_only_begun.fetch_add(1, std::memory_order_relaxed);
    }

    ReadSnapshot pinned;
    if (needs_snapshot && query_engine_ != nullptr) {
        pinned = query_engine_->capture_snapshot(start_seq, false);
    }

    return Transaction(this, id, start_seq, std::move(pinned),
                       needs_snapshot, needs_rw_reg, options);
}

Transaction TransactionManager::begin_read_only() {
    TransactionOptions opts;
    opts.isolation = IsolationLevel::SnapshotIsolation;
    opts.concurrency = ConcurrencyMode::Optimistic;
    opts.read_only = true;
    return begin(opts);
}

Transaction TransactionManager::begin_serializable(ConcurrencyMode concurrency) {
    TransactionOptions opts;
    opts.isolation = IsolationLevel::Serializable;
    opts.concurrency = concurrency;
    opts.read_only = false;
    return begin(opts);
}

Transaction TransactionManager::begin_pessimistic(IsolationLevel isolation) {
    TransactionOptions opts;
    opts.isolation = isolation;
    opts.concurrency = ConcurrencyMode::Pessimistic;
    opts.read_only = false;
    return begin(opts);
}

ManagedSnapshot TransactionManager::acquire_snapshot() {
    uint64_t snap_seq = 0;
    {
        std::lock_guard<std::mutex> slock(snapshot_mutex_);
        snap_seq = published_sequence_.load(std::memory_order_acquire);
        ++active_snapshots_[snap_seq];
        ++active_snapshot_count_;
    }

    ReadSnapshot pinned;
    if (query_engine_ != nullptr) {
        pinned = query_engine_->capture_snapshot(snap_seq, false);
    }

    return ManagedSnapshot(this, snap_seq, std::move(pinned));
}

// ============================================================================
// Snapshot Registry & Compaction Watermark
// ============================================================================

void TransactionManager::unregister_snapshot(uint64_t seq) noexcept {
    std::lock_guard<std::mutex> slock(snapshot_mutex_);
    auto it = active_snapshots_.find(seq);
    if (it != active_snapshots_.end()) {
        if (it->second <= 1) {
            active_snapshots_.erase(it);
        } else {
            --(it->second);
        }
    }
    if (active_snapshot_count_ > 0) {
        --active_snapshot_count_;
    }
}

void TransactionManager::unregister_rw_start(uint64_t seq) noexcept {
    std::lock_guard<std::mutex> slock(snapshot_mutex_);
    auto it = active_rw_start_seqs_.find(seq);
    if (it != active_rw_start_seqs_.end()) {
        if (it->second <= 1) {
            active_rw_start_seqs_.erase(it);
        } else {
            --(it->second);
        }
    }
}

void TransactionManager::unregister_active_txn(bool read_only,
                                               TransactionState /*final_state*/) noexcept {
    std::lock_guard<std::mutex> slock(snapshot_mutex_);
    if (active_txn_count_ > 0) {
        --active_txn_count_;
    }
    if (read_only && active_ro_txn_count_ > 0) {
        --active_ro_txn_count_;
    }
}

uint64_t TransactionManager::min_active_snapshot_sequence() const noexcept {
    std::lock_guard<std::mutex> slock(snapshot_mutex_);
    if (active_snapshots_.empty()) {
        return std::numeric_limits<uint64_t>::max();
    }
    return active_snapshots_.begin()->first;
}

uint64_t TransactionManager::compaction_watermark_sequence() const noexcept {
    std::lock_guard<std::mutex> slock(snapshot_mutex_);
    const uint64_t pub = published_sequence_.load(std::memory_order_acquire);
    if (!active_snapshots_.empty()) {
        return std::min(active_snapshots_.begin()->first, pub);
    }
    if (in_flight_commits_.load(std::memory_order_acquire) > 0) {
        return pub;
    }
    return std::numeric_limits<uint64_t>::max();
}

// ============================================================================
// Pessimistic Key Lock Manager + Wait-For Graph Deadlock Detector
// ============================================================================

bool TransactionManager::has_deadlock_cycle_locked(uint64_t waiter_txn,
                                                   uint64_t holder_txn) const {
    if (waiter_txn == holder_txn) {
        return true;
    }
    uint64_t curr = holder_txn;
    const size_t max_hops = wait_for_edge_.size() + 1;
    for (size_t hop = 0; hop < max_hops; ++hop) {
        auto it = wait_for_edge_.find(curr);
        if (it == wait_for_edge_.end()) {
            return false;
        }
        curr = it->second;
        if (curr == waiter_txn) {
            return true;
        }
    }
    return false;
}

Status TransactionManager::acquire_key_lock(uint64_t txn_id,
                                            const UserKey& key,
                                            uint64_t timeout_ms) {
    std::unique_lock<std::mutex> llock(key_lock_mutex_);
    const auto deadline = SteadyClock::now() + std::chrono::milliseconds(timeout_ms);

    while (true) {
        auto it = key_locks_.find(key);
        if (it == key_locks_.end()) {
            key_locks_.emplace(key, txn_id);
            wait_for_edge_.erase(txn_id);
            return Status::OK();
        }
        if (it->second == txn_id) {
            wait_for_edge_.erase(txn_id);
            return Status::OK();
        }

        const uint64_t holder = it->second;
        if (options_.enable_deadlock_detection && has_deadlock_cycle_locked(txn_id, holder)) {
            wait_for_edge_.erase(txn_id);
            stats_.deadlocks_detected.fetch_add(1, std::memory_order_relaxed);
            return Status::Aborted("Deadlock detected on key (" +
                                   std::to_string(key.series_id) + ", " +
                                   std::to_string(key.timestamp) + ")");
        }

        wait_for_edge_[txn_id] = holder;
        if (timeout_ms == 0) {
            wait_for_edge_.erase(txn_id);
            stats_.lock_timeouts.fetch_add(1, std::memory_order_relaxed);
            return Status::TimedOut("Immediate lock acquisition failed (key busy)");
        }

        const auto cv_st = key_lock_cv_.wait_until(llock, deadline);
        if (cv_st == std::cv_status::timeout) {
            // Re-check once after timeout in case the lock became free right at the boundary.
            auto check_it = key_locks_.find(key);
            if (check_it == key_locks_.end()) {
                key_locks_.emplace(key, txn_id);
                wait_for_edge_.erase(txn_id);
                return Status::OK();
            }
            wait_for_edge_.erase(txn_id);
            stats_.lock_timeouts.fetch_add(1, std::memory_order_relaxed);
            return Status::TimedOut("Lock acquisition timed out after " +
                                    std::to_string(timeout_ms) + " ms");
        }
    }
}

void TransactionManager::release_key_locks(
    uint64_t txn_id,
    const std::unordered_set<UserKey, UserKeyHash>& keys) noexcept {
    if (keys.empty()) {
        return;
    }
    bool released_any = false;
    {
        std::lock_guard<std::mutex> llock(key_lock_mutex_);
        wait_for_edge_.erase(txn_id);
        for (const auto& k : keys) {
            auto it = key_locks_.find(k);
            if (it != key_locks_.end() && it->second == txn_id) {
                key_locks_.erase(it);
                released_any = true;
            }
        }
    }
    if (released_any) {
        key_lock_cv_.notify_all();
    }
}

// ============================================================================
// Conflict Detection & Atomic Commit Protocol
// ============================================================================

Status TransactionManager::check_key_conflict_since(uint64_t start_sequence,
                                                    const UserKey& key) const {
    std::lock_guard<std::mutex> clock(commit_mutex_);
    for (const auto& entry : commit_history_) {
        if (entry.commit_sequence <= start_sequence) {
            continue;
        }
        if (std::binary_search(entry.write_keys.begin(), entry.write_keys.end(), key)) {
            stats_.write_write_conflicts.fetch_add(1, std::memory_order_relaxed);
            return Status::Conflict("Write-write conflict on key (" +
                                    std::to_string(key.series_id) + ", " +
                                    std::to_string(key.timestamp) +
                                    ") committed at seq " +
                                    std::to_string(entry.commit_sequence));
        }
    }
    return Status::OK();
}

void TransactionManager::prune_commit_history_locked() {
    uint64_t min_needed = published_sequence_.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> slock(snapshot_mutex_);
        if (!active_rw_start_seqs_.empty()) {
            min_needed = active_rw_start_seqs_.begin()->first;
        }
    }

    uint64_t pruned = 0;
    while (!commit_history_.empty() && commit_history_.front().commit_sequence <= min_needed) {
        commit_history_.pop_front();
        ++pruned;
    }
    if (pruned > 0) {
        stats_.commit_history_pruned.fetch_add(pruned, std::memory_order_relaxed);
    }
}

Status TransactionManager::commit_transaction(Transaction& txn) {
    // Fast path for read-only transactions or transactions with zero buffered writes:
    // never contends on commit_mutex_, WAL, or MemTable.
    if (txn.options_.read_only || txn.write_set_.empty()) {
        const bool ro = txn.options_.read_only;
        txn.commit_sequence_ = txn.start_sequence_;
        txn.state_ = TransactionState::Committed;
        txn.release_resources();
        unregister_active_txn(ro, TransactionState::Committed);
        stats_.total_committed.fetch_add(1, std::memory_order_relaxed);
        return Status::OK();
    }

    if (flush_coordinator_ == nullptr) {
        const bool ro = txn.options_.read_only;
        txn.state_ = TransactionState::Aborted;
        txn.release_resources();
        unregister_active_txn(ro, TransactionState::Aborted);
        stats_.total_aborted.fetch_add(1, std::memory_order_relaxed);
        return Status::InvalidArgument("TransactionManager has no attached FlushCoordinator");
    }

    auto abort_txn = [&](Status reason) -> Status {
        const bool ro = txn.options_.read_only;
        txn.state_ = TransactionState::Aborted;
        txn.release_resources();
        unregister_active_txn(ro, TransactionState::Aborted);
        stats_.total_aborted.fetch_add(1, std::memory_order_relaxed);
        return reason;
    };

    // Build sorted write keys & MemTable batch ops before entering commit_mutex_.
    std::vector<UserKey> write_keys;
    std::vector<WriteBatchOp> batch_ops;
    write_keys.reserve(txn.write_set_.size());
    batch_ops.reserve(txn.write_set_.size());
    for (const auto& [uk, intent] : txn.write_set_) {
        write_keys.push_back(uk); // std::map yields strictly ascending UserKey order
        WriteBatchOp op;
        op.series_id = uk.series_id;
        op.timestamp = uk.timestamp;
        op.entry_type = intent.entry_type;
        op.value = intent.value;
        batch_ops.push_back(std::move(op));
    }

    uint64_t assigned_seq = 0;
    Status failure_status = Status::OK();

    {
        std::lock_guard<std::mutex> clock(commit_mutex_);

        // 1. Validate MVCC isolation constraints against commits with seq > start_sequence.
        if (txn.options_.isolation != IsolationLevel::ReadCommitted) {
            for (const auto& hist : commit_history_) {
                if (hist.commit_sequence <= txn.start_sequence_) {
                    continue;
                }

                // 1a. First-Committer-Wins Write-Write Conflict Detection (linear merge of sorted vectors).
                size_t i = 0;
                size_t j = 0;
                while (i < write_keys.size() && j < hist.write_keys.size()) {
                    const int cmp = UserKey::compare(write_keys[i], hist.write_keys[j]);
                    if (cmp == 0) {
                        stats_.write_write_conflicts.fetch_add(1, std::memory_order_relaxed);
                        failure_status = Status::Conflict(
                            "Write-write conflict (First-Committer-Wins) on key (" +
                            std::to_string(write_keys[i].series_id) + ", " +
                            std::to_string(write_keys[i].timestamp) +
                            ") committed by txn " + std::to_string(hist.txn_id) +
                            " at seq " + std::to_string(hist.commit_sequence));
                        break;
                    }
                    if (cmp < 0) {
                        ++i;
                    } else {
                        ++j;
                    }
                }
                if (!failure_status.ok()) {
                    break;
                }

                // 1b. Serializable Snapshot Isolation (SSI): Read-Write & Phantom Detection.
                if (txn.options_.isolation == IsolationLevel::Serializable) {
                    // Point read-set conflict (Write Skew prevention)
                    for (const auto& committed_key : hist.write_keys) {
                        if (txn.read_keys_.find(committed_key) != txn.read_keys_.end()) {
                            stats_.read_write_conflicts.fetch_add(1, std::memory_order_relaxed);
                            failure_status = Status::Conflict(
                                "Serialization conflict (read-write anti-dependency) on key (" +
                                std::to_string(committed_key.series_id) + ", " +
                                std::to_string(committed_key.timestamp) +
                                ") modified at seq " + std::to_string(hist.commit_sequence));
                            break;
                        }
                    }
                    if (!failure_status.ok()) {
                        break;
                    }

                    // Range scan phantom conflict
                    for (const auto& range : txn.read_ranges_) {
                        auto lb = std::lower_bound(
                            hist.write_keys.begin(), hist.write_keys.end(), range.start);
                        if (lb != hist.write_keys.end() && range.contains(*lb)) {
                            stats_.phantom_conflicts.fetch_add(1, std::memory_order_relaxed);
                            failure_status = Status::Conflict(
                                "Serialization conflict (phantom range write) on key (" +
                                std::to_string(lb->series_id) + ", " +
                                std::to_string(lb->timestamp) +
                                ") committed at seq " + std::to_string(hist.commit_sequence));
                            break;
                        }
                    }
                    if (!failure_status.ok()) {
                        break;
                    }
                }
            }
        }

        if (failure_status.ok()) {
            // 2. Assign monotonically increasing commit sequence number.
            assigned_seq = next_sequence_.fetch_add(1, std::memory_order_acq_rel);

            // 3. Durable atomic WAL batch append (+ optional hardware fsync) BEFORE MemTable visibility.
            if (wal_writer_ && wal_writer_->is_open()) {
                TxnWalBatch wal_batch;
                wal_batch.txn_id = txn.txn_id_;
                wal_batch.commit_sequence = assigned_seq;
                wal_batch.ops = batch_ops;

                const std::vector<uint8_t> encoded = encode_txn_wal_batch(wal_batch);
                Status wal_st = wal_writer_->append(
                    WalRecordType::Batch, encoded.data(), encoded.size(), nullptr);
                if (!wal_st.ok()) {
                    failure_status = std::move(wal_st);
                } else {
                    const bool do_sync = txn.options_.sync_wal.has_value()
                                             ? *txn.options_.sync_wal
                                             : options_.sync_wal_on_commit;
                    Status flush_st = do_sync ? wal_writer_->sync() : wal_writer_->flush();
                    if (!flush_st.ok()) {
                        failure_status = std::move(flush_st);
                    } else {
                        stats_.wal_batches_written.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }

            // 4. Atomically insert all mutations into MemTable, then publish visibility sequence.
            if (failure_status.ok()) {
                in_flight_commits_.fetch_add(1, std::memory_order_acq_rel);
                Status apply_st = flush_coordinator_->apply_batch(batch_ops, assigned_seq);
                if (!apply_st.ok()) {
                    in_flight_commits_.fetch_sub(1, std::memory_order_acq_rel);
                    failure_status = std::move(apply_st);
                } else {
                    published_sequence_.store(assigned_seq, std::memory_order_release);
                    in_flight_commits_.fetch_sub(1, std::memory_order_acq_rel);

                    CommitHistoryEntry hist_entry;
                    hist_entry.commit_sequence = assigned_seq;
                    hist_entry.txn_id = txn.txn_id_;
                    hist_entry.write_keys = std::move(write_keys);
                    commit_history_.push_back(std::move(hist_entry));

                    // Unregister this txn's RW start before pruning so idle history collapses to 0.
                    if (txn.has_rw_registration_) {
                        unregister_rw_start(txn.start_sequence_);
                        txn.has_rw_registration_ = false;
                    }
                    prune_commit_history_locked();
                }
            }
        }
    } // commit_mutex_ released BEFORE releasing key locks / aborting

    if (!failure_status.ok()) {
        return abort_txn(std::move(failure_status));
    }

    const uint64_t writes_count = static_cast<uint64_t>(batch_ops.size());
    const bool ro = txn.options_.read_only;
    txn.commit_sequence_ = assigned_seq;
    txn.state_ = TransactionState::Committed;
    txn.release_resources();
    unregister_active_txn(ro, TransactionState::Committed);

    stats_.total_committed.fetch_add(1, std::memory_order_relaxed);
    stats_.total_writes_committed.fetch_add(writes_count, std::memory_order_relaxed);
    return Status::OK();
}

// ============================================================================
// Telemetry Snapshot
// ============================================================================

TransactionManagerStats TransactionManager::stats() const noexcept {
    TransactionManagerStats s;
    s.total_begun = stats_.total_begun.load(std::memory_order_relaxed);
    s.total_committed = stats_.total_committed.load(std::memory_order_relaxed);
    s.total_rolled_back = stats_.total_rolled_back.load(std::memory_order_relaxed);
    s.total_aborted = stats_.total_aborted.load(std::memory_order_relaxed);
    s.read_only_begun = stats_.read_only_begun.load(std::memory_order_relaxed);
    s.write_write_conflicts = stats_.write_write_conflicts.load(std::memory_order_relaxed);
    s.read_write_conflicts = stats_.read_write_conflicts.load(std::memory_order_relaxed);
    s.phantom_conflicts = stats_.phantom_conflicts.load(std::memory_order_relaxed);
    s.deadlocks_detected = stats_.deadlocks_detected.load(std::memory_order_relaxed);
    s.lock_timeouts = stats_.lock_timeouts.load(std::memory_order_relaxed);
    s.total_writes_committed = stats_.total_writes_committed.load(std::memory_order_relaxed);
    s.wal_batches_written = stats_.wal_batches_written.load(std::memory_order_relaxed);
    s.wal_batches_recovered = stats_.wal_batches_recovered.load(std::memory_order_relaxed);
    s.commit_history_pruned = stats_.commit_history_pruned.load(std::memory_order_relaxed);
    s.published_sequence = published_sequence_.load(std::memory_order_acquire);

    // Strictly respect lock ordering: commit_mutex_ -> snapshot_mutex_ -> key_lock_mutex_.
    {
        std::lock_guard<std::mutex> clock(commit_mutex_);
        s.commit_history_size = commit_history_.size();
    }
    {
        std::lock_guard<std::mutex> slock(snapshot_mutex_);
        s.active_transactions = active_txn_count_;
        s.active_read_only_transactions = active_ro_txn_count_;
        s.active_snapshots = active_snapshot_count_;
        s.earliest_active_snapshot_sequence =
            active_snapshots_.empty() ? std::numeric_limits<uint64_t>::max()
                                      : active_snapshots_.begin()->first;
    }
    {
        std::lock_guard<std::mutex> llock(key_lock_mutex_);
        s.active_key_locks = key_locks_.size();
    }
    return s;
}

} // namespace vortex
