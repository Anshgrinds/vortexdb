#include "vortex/query_engine.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <utility>

namespace vortex {

namespace {

using SteadyClock = std::chrono::steady_clock;

/**
 * @brief Normalize inclusive/exclusive [start_key, end_key] into a closed inclusive
 *        interval [out_start, out_end]. Returns false when the normalized interval is empty.
 */
bool normalize_scan_range(const UserKey& start_key,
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

/**
 * @brief Single-SSTable InternalIterator adapter that honors fill_cache and accumulates
 *        exact per-scan BlockCache hit/miss counts into a shared ScanCacheCounters object.
 */
class TrackedSSTableIterator final : public InternalIterator {
public:
    TrackedSSTableIterator(std::shared_ptr<const SSTableReader> reader,
                           bool fill_cache,
                           std::shared_ptr<ScanCacheCounters> counters) noexcept
        : owner_(std::move(reader))
        , iter_(owner_.get(), fill_cache)
        , counters_(std::move(counters)) {}

    [[nodiscard]] bool valid() const noexcept override { return valid_ && status_.ok(); }
    [[nodiscard]] Status status() const noexcept override { return status_; }

    void seek_to_first() override {
        status_ = Status::OK();
        valid_ = false;
        iter_.seek_to_first();
        sync_current();
    }

    void seek(const MemTableKey& target) override {
        status_ = Status::OK();
        valid_ = false;
        iter_.seek(target);
        sync_current();
    }

    void next() override {
        if (!valid()) {
            return;
        }
        iter_.next();
        sync_current();
    }

    [[nodiscard]] const MemTableKey& key() const noexcept override { return current_key_; }
    [[nodiscard]] std::string_view value() const noexcept override { return iter_.value(); }
    [[nodiscard]] EntryType entry_type() const noexcept override { return iter_.entry_type(); }

private:
    void sync_cache_delta() noexcept {
        if (!counters_) {
            return;
        }
        const uint64_t hits = iter_.cache_hits();
        const uint64_t misses = iter_.cache_misses();
        if (hits >= last_hits_) {
            counters_->hits += (hits - last_hits_);
        }
        if (misses >= last_misses_) {
            counters_->misses += (misses - last_misses_);
        }
        last_hits_ = hits;
        last_misses_ = misses;
    }

    void sync_current() {
        sync_cache_delta();
        if (!iter_.status().ok()) {
            status_ = iter_.status();
            valid_ = false;
            return;
        }
        if (!iter_.valid()) {
            valid_ = false;
            return;
        }
        Status s = iter_.memtable_key(current_key_);
        if (!s.ok()) {
            status_ = std::move(s);
            valid_ = false;
            return;
        }
        valid_ = true;
    }

    std::shared_ptr<const SSTableReader> owner_;
    SSTableReader::Iterator iter_;
    std::shared_ptr<ScanCacheCounters> counters_;
    uint64_t last_hits_{0};
    uint64_t last_misses_{0};
    MemTableKey current_key_{};
    bool valid_{false};
    Status status_{Status::OK()};
};

/**
 * @brief Probe a single SSTable for `key` at `snapshot_seq`, applying key-range pruning,
 *        MVCC sequence pruning, Bloom filter pruning, and BlockCache-backed lookup.
 */
void probe_sstable_point(const TableFileMeta& meta,
                         const UserKey& key,
                         uint64_t snapshot_seq,
                         bool fill_cache,
                         std::string& out_value,
                         PointQueryTrace& trace,
                         bool& out_resolved,
                         Status& out_status) {
    if (!meta.reader || !meta.has_keys || meta.entry_count == 0) {
        ++trace.sstables_range_pruned;
        return;
    }
    if (key < meta.smallest_key || key > meta.largest_key) {
        ++trace.sstables_range_pruned;
        return;
    }
    if (snapshot_seq < meta.min_sequence) {
        ++trace.sstables_sequence_pruned;
        return;
    }

    bool is_deleted = false;
    uint64_t found_seq = 0;
    SSTableLookupMetrics metrics{};
    Status s = meta.reader->get_at(key.series_id, key.timestamp, snapshot_seq, out_value,
                                   &is_deleted, &found_seq, fill_cache, &metrics);

    if (metrics.bloom_pruned) {
        ++trace.sstables_bloom_pruned;
        return;
    }

    ++trace.sstables_searched;
    trace.block_cache_hits += metrics.block_cache_hits;
    trace.block_cache_misses += metrics.block_cache_misses;

    const ReadSource resolved_tier =
        (metrics.block_cache_hits > 0 && metrics.block_cache_misses == 0)
            ? ReadSource::BlockCache
            : (meta.level == 0 ? ReadSource::SSTableL0 : ReadSource::SSTableLevelled);

    if (s.ok()) {
        trace.found = true;
        trace.hit_tombstone = false;
        trace.resolved_from = resolved_tier;
        trace.resolved_sequence = found_seq;
        trace.resolved_file_number = meta.file_number;
        trace.resolved_level = meta.level;
        out_resolved = true;
        out_status = Status::OK();
        return;
    }

    if (s.code() == StatusCode::NotFound) {
        if (is_deleted) {
            trace.found = false;
            trace.hit_tombstone = true;
            trace.resolved_from = resolved_tier;
            trace.resolved_sequence = found_seq;
            trace.resolved_file_number = meta.file_number;
            trace.resolved_level = meta.level;
            out_value.clear();
            out_resolved = true;
            out_status = Status::NotFound();
        }
        return;
    }

    // Propagate Corruption / IOError immediately.
    out_value.clear();
    out_resolved = true;
    out_status = std::move(s);
}

/**
 * @brief Return indices into `files` ordered from newest (highest file_number) to oldest.
 */
std::vector<size_t> newest_first_indices(const std::vector<TableFileMeta>& files) {
    std::vector<size_t> order(files.size());
    for (size_t i = 0; i < files.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&files](size_t a, size_t b) {
        return files[a].file_number > files[b].file_number;
    });
    return order;
}

} // namespace

// ============================================================================
// ReadSource Utilities
// ============================================================================

const char* read_source_name(ReadSource source) noexcept {
    switch (source) {
        case ReadSource::None:
            return "None";
        case ReadSource::ActiveMemTable:
            return "ActiveMemTable";
        case ReadSource::ImmutableMemTable:
            return "ImmutableMemTable";
        case ReadSource::BlockCache:
            return "BlockCache";
        case ReadSource::SSTableL0:
            return "SSTableL0";
        case ReadSource::SSTableLevelled:
            return "SSTableLevelled";
        default:
            return "Unknown";
    }
}

// ============================================================================
// ConcatenatingLevelIterator
// ============================================================================

ConcatenatingLevelIterator::ConcatenatingLevelIterator(
    std::vector<TableFileMeta> sorted_files,
    bool fill_cache,
    std::shared_ptr<ScanCacheCounters> cache_counters) noexcept
    : files_(std::move(sorted_files))
    , fill_cache_(fill_cache)
    , cache_counters_(std::move(cache_counters))
    , file_index_(files_.size()) {}

void ConcatenatingLevelIterator::sync_cache_delta() noexcept {
    if (!cache_counters_ || !current_iter_) {
        return;
    }
    const uint64_t hits = current_iter_->cache_hits();
    const uint64_t misses = current_iter_->cache_misses();
    if (hits >= last_iter_hits_) {
        cache_counters_->hits += (hits - last_iter_hits_);
    }
    if (misses >= last_iter_misses_) {
        cache_counters_->misses += (misses - last_iter_misses_);
    }
    last_iter_hits_ = hits;
    last_iter_misses_ = misses;
}

bool ConcatenatingLevelIterator::open_file_at(size_t index) {
    sync_cache_delta();
    current_iter_.reset();
    last_iter_hits_ = 0;
    last_iter_misses_ = 0;

    while (index < files_.size() && files_[index].reader == nullptr) {
        ++index;
    }
    if (index >= files_.size()) {
        file_index_ = files_.size();
        valid_ = false;
        return false;
    }

    file_index_ = index;
    current_iter_ = std::make_unique<SSTableReader::Iterator>(files_[index].reader.get(),
                                                              fill_cache_);
    return true;
}

void ConcatenatingLevelIterator::sync_current_or_advance() {
    while (current_iter_ != nullptr) {
        sync_cache_delta();
        if (!current_iter_->status().ok()) {
            status_ = current_iter_->status();
            valid_ = false;
            current_iter_.reset();
            file_index_ = files_.size();
            return;
        }
        if (current_iter_->valid()) {
            Status s = current_iter_->memtable_key(current_key_);
            if (!s.ok()) {
                status_ = std::move(s);
                valid_ = false;
                current_iter_.reset();
                file_index_ = files_.size();
                return;
            }
            valid_ = true;
            return;
        }

        // Current file exhausted; lazily move to the next non-overlapping SSTable in this level.
        if (!open_file_at(file_index_ + 1)) {
            return;
        }
        current_iter_->seek_to_first();
    }
    valid_ = false;
}

void ConcatenatingLevelIterator::seek_to_first() {
    status_ = Status::OK();
    valid_ = false;
    if (!open_file_at(0)) {
        return;
    }
    current_iter_->seek_to_first();
    sync_current_or_advance();
}

void ConcatenatingLevelIterator::seek(const MemTableKey& target) {
    status_ = Status::OK();
    valid_ = false;
    if (files_.empty()) {
        file_index_ = 0;
        current_iter_.reset();
        return;
    }

    const UserKey target_uk{target.series_id, target.timestamp};
    auto it = std::lower_bound(
        files_.begin(), files_.end(), target_uk,
        [](const TableFileMeta& f, const UserKey& k) {
            return f.largest_key < k;
        });

    if (it == files_.end()) {
        sync_cache_delta();
        current_iter_.reset();
        file_index_ = files_.size();
        return;
    }

    const size_t idx = static_cast<size_t>(it - files_.begin());
    if (!open_file_at(idx)) {
        return;
    }
    current_iter_->seek(target);
    sync_current_or_advance();
}

void ConcatenatingLevelIterator::next() {
    if (!valid()) {
        return;
    }
    current_iter_->next();
    sync_current_or_advance();
}

// ============================================================================
// ScanIterator
// ============================================================================

ScanIterator::ScanIterator(ReadSnapshot snapshot,
                           std::unique_ptr<MergeIterator> merge_iter,
                           std::shared_ptr<ScanCacheCounters> cache_counters,
                           ScanTrace base_trace,
                           size_t limit,
                           Status initial_status) noexcept
    : snapshot_(std::move(snapshot))
    , cache_counters_(std::move(cache_counters))
    , merge_iter_(std::move(merge_iter))
    , base_trace_(base_trace)
    , limit_(limit)
    , status_(std::move(initial_status)) {}

void ScanIterator::next() {
    if (!valid()) {
        return;
    }
    ++entries_advanced_;
    if (limit_ > 0 && entries_advanced_ >= limit_) {
        limit_reached_ = true;
        return;
    }
    merge_iter_->next();
    if (!merge_iter_->status().ok()) {
        status_ = merge_iter_->status();
    }
}

QueryResult ScanIterator::current_result() const {
    QueryResult res;
    if (!valid()) {
        return res;
    }
    const MemTableKey& k = merge_iter_->key();
    res.key = UserKey{k.series_id, k.timestamp};
    res.sequence = k.sequence;
    res.entry_type = merge_iter_->entry_type();
    const std::string_view v = merge_iter_->value();
    res.value.assign(v.data(), v.size());
    return res;
}

ScanTrace ScanIterator::trace() const noexcept {
    ScanTrace t = base_trace_;
    t.entries_returned = entries_advanced_;
    if (merge_iter_ != nullptr) {
        const MergeStats ms = merge_iter_->stats();
        t.duplicates_skipped = ms.duplicates_skipped;
        t.tombstones_filtered = ms.tombstones_filtered;
        t.invisible_versions_skipped = ms.invisible_versions_skipped;
    }
    if (cache_counters_ != nullptr) {
        t.block_cache_hits = cache_counters_->hits;
        t.block_cache_misses = cache_counters_->misses;
    }
    return t;
}

// ============================================================================
// QueryEngine Construction & Snapshot Capture
// ============================================================================

QueryEngine::QueryEngine(const FlushCoordinator* flush_coordinator,
                         const CompactionEngine* compaction_engine,
                         std::shared_ptr<BlockCache> block_cache) {
    sources_.flush_coordinator = flush_coordinator;
    sources_.compaction_engine = compaction_engine;
    sources_.block_cache = std::move(block_cache);
    if (!sources_.block_cache && sources_.compaction_engine != nullptr) {
        sources_.block_cache = sources_.compaction_engine->options().sstable_options.block_cache;
    }
}

QueryEngine::QueryEngine(QueryEngineSources sources)
    : sources_(std::move(sources)) {
    if (!sources_.block_cache && sources_.compaction_engine != nullptr) {
        sources_.block_cache = sources_.compaction_engine->options().sstable_options.block_cache;
    }
    build_extra_sstable_metas();
}

void QueryEngine::build_extra_sstable_metas() {
    extra_sstable_metas_.clear();
    extra_sstable_metas_.reserve(sources_.extra_sstables.size());

    // Preserve caller registration precedence (index 0 = newest) using descending file numbers.
    const uint64_t base_num = static_cast<uint64_t>(sources_.extra_sstables.size());
    for (size_t i = 0; i < sources_.extra_sstables.size(); ++i) {
        const auto& reader = sources_.extra_sstables[i];
        if (!reader) {
            continue;
        }
        TableFileMeta meta;
        meta.file_number = base_num - static_cast<uint64_t>(i);
        meta.level = 0;
        meta.path = reader->path();
        meta.file_size = reader->file_size();
        meta.entry_count = reader->metadata().entry_count;
        meta.min_sequence = reader->metadata().min_sequence;
        meta.max_sequence = reader->metadata().max_sequence;
        meta.reader = reader;

        MemTableKey smallest{};
        MemTableKey largest{};
        Status bounds_st = reader->key_bounds(smallest, largest);
        if (bounds_st.ok()) {
            meta.smallest_key = UserKey{smallest.series_id, smallest.timestamp};
            meta.largest_key = UserKey{largest.series_id, largest.timestamp};
            meta.has_keys = true;
        } else if (bounds_st.code() != StatusCode::NotFound) {
            // Preserve unbounded range on corruption so subsequent probes surface the error.
            constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
            meta.smallest_key = UserKey{0, 0};
            meta.largest_key = UserKey{kMaxU64, kMaxU64};
            meta.has_keys = true;
        }
        extra_sstable_metas_.push_back(std::move(meta));
    }
}

ReadSnapshot QueryEngine::capture_snapshot(uint64_t snapshot_sequence,
                                           bool pin_latest_sequence) const {
    ReadSnapshot snap;

    // Linearizable capture order:
    //   1. Optionally pin latest committed sequence BEFORE snapshotting MemTables so every
    //      write with sequence <= pinned_seq is guaranteed present in MemTables or L0.
    //   2. Capture FlushCoordinator active + immutable MemTables FIRST.
    //   3. Capture CompactionEngine LevelSnapshot SECOND.
    // Because FlushCoordinator::worker_loop invokes flush_callback_ (ingesting into L0)
    // BEFORE removing the snapshot from immutable_snapshots_, this order guarantees zero
    // visibility gaps across concurrent background flushes and compactions.
    if (snapshot_sequence != std::numeric_limits<uint64_t>::max()) {
        snap.snapshot_sequence = snapshot_sequence;
    } else if (pin_latest_sequence && sources_.flush_coordinator != nullptr) {
        snap.snapshot_sequence = sources_.flush_coordinator->latest_sequence();
    } else {
        snap.snapshot_sequence = std::numeric_limits<uint64_t>::max();
    }

    if (sources_.flush_coordinator != nullptr) {
        auto tables = sources_.flush_coordinator->active_and_immutable_memtables();
        if (!tables.empty()) {
            snap.active_memtable = std::move(tables[0]);
            for (size_t i = 1; i < tables.size(); ++i) {
                snap.immutable_memtables.push_back(std::move(tables[i]));
            }
        }
    }

    // Merge optional standalone active/immutable MemTables.
    if (sources_.active_memtable != nullptr) {
        if (!snap.active_memtable) {
            snap.active_memtable = sources_.active_memtable;
        } else {
            snap.immutable_memtables.push_back(sources_.active_memtable);
        }
    }
    for (const auto& imm : sources_.immutable_memtables) {
        if (imm != nullptr) {
            snap.immutable_memtables.push_back(imm);
        }
    }

    if (sources_.compaction_engine != nullptr) {
        snap.strategy = sources_.compaction_engine->options().strategy;
        snap.level_snapshot = sources_.compaction_engine->snapshot();
    }

    snap.extra_sstables = extra_sstable_metas_;
    return snap;
}

// ============================================================================
// Point Query Pipeline (Get / Exists / MultiGet)
// ============================================================================

void QueryEngine::record_point_stats(const PointQueryTrace& trace) const noexcept {
    stats_.point_queries.fetch_add(1, std::memory_order_relaxed);
    if (trace.found) {
        stats_.point_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
        stats_.point_misses.fetch_add(1, std::memory_order_relaxed);
    }
    if (trace.hit_tombstone) {
        stats_.point_tombstone_hits.fetch_add(1, std::memory_order_relaxed);
    }

    switch (trace.resolved_from) {
        case ReadSource::ActiveMemTable:
            stats_.active_memtable_hits.fetch_add(1, std::memory_order_relaxed);
            break;
        case ReadSource::ImmutableMemTable:
            stats_.immutable_memtable_hits.fetch_add(1, std::memory_order_relaxed);
            break;
        case ReadSource::BlockCache:
            stats_.block_cache_resolved_hits.fetch_add(1, std::memory_order_relaxed);
            break;
        case ReadSource::SSTableL0:
            stats_.sstable_l0_hits.fetch_add(1, std::memory_order_relaxed);
            break;
        case ReadSource::SSTableLevelled:
            stats_.sstable_levelled_hits.fetch_add(1, std::memory_order_relaxed);
            break;
        case ReadSource::None:
        default:
            break;
    }

    stats_.sstables_range_pruned.fetch_add(trace.sstables_range_pruned, std::memory_order_relaxed);
    stats_.sstables_sequence_pruned.fetch_add(trace.sstables_sequence_pruned,
                                              std::memory_order_relaxed);
    stats_.sstables_bloom_pruned.fetch_add(trace.sstables_bloom_pruned, std::memory_order_relaxed);
    stats_.sstables_searched.fetch_add(trace.sstables_searched, std::memory_order_relaxed);
    stats_.total_point_latency_ns.fetch_add(trace.latency_ns, std::memory_order_relaxed);
}

Status QueryEngine::get_with_snapshot(const ReadSnapshot& snapshot,
                                      const UserKey& key,
                                      std::string& out_value,
                                      ReadOptions options,
                                      PointQueryTrace* out_trace) const {
    const auto t0 = SteadyClock::now();
    PointQueryTrace trace{};
    out_value.clear();

    const uint64_t effective_seq = std::min(snapshot.snapshot_sequence, options.snapshot_sequence);

    auto finalize = [&](Status st) -> Status {
        trace.latency_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());
        record_point_stats(trace);
        if (out_trace != nullptr) {
            *out_trace = trace;
        }
        return st;
    };

    // -------------------------------------------------------------------------
    // Tier 1: Active MemTable (lock-free O(log N) short-circuit)
    // -------------------------------------------------------------------------
    if (snapshot.active_memtable != nullptr) {
        trace.active_memtable_checked = 1;
        bool is_deleted = false;
        uint64_t seq = 0;
        if (snapshot.active_memtable->get_at(key.series_id, key.timestamp, effective_seq,
                                             out_value, &is_deleted, &seq)) {
            trace.resolved_from = ReadSource::ActiveMemTable;
            trace.resolved_sequence = seq;
            trace.hit_tombstone = is_deleted;
            trace.found = !is_deleted;
            return finalize(is_deleted ? Status::NotFound() : Status::OK());
        }
    }

    // -------------------------------------------------------------------------
    // Tier 2: Immutable MemTables (newest -> oldest short-circuit)
    // -------------------------------------------------------------------------
    for (const auto& imm : snapshot.immutable_memtables) {
        if (!imm) {
            continue;
        }
        ++trace.immutable_memtables_checked;
        bool is_deleted = false;
        uint64_t seq = 0;
        if (imm->get_at(key.series_id, key.timestamp, effective_seq,
                        out_value, &is_deleted, &seq)) {
            trace.resolved_from = ReadSource::ImmutableMemTable;
            trace.resolved_sequence = seq;
            trace.hit_tombstone = is_deleted;
            trace.found = !is_deleted;
            return finalize(is_deleted ? Status::NotFound() : Status::OK());
        }
    }

    // -------------------------------------------------------------------------
    // Tier 3: L0 SSTables (newest -> oldest; overlapping allowed)
    // -------------------------------------------------------------------------
    const auto& levels = snapshot.level_snapshot.levels;
    if (!levels.empty() && !levels[0].empty()) {
        const auto& l0 = levels[0];
        const auto order = newest_first_indices(l0);
        for (size_t idx : order) {
            bool resolved = false;
            Status st = Status::OK();
            probe_sstable_point(l0[idx], key, effective_seq, options.fill_cache,
                                out_value, trace, resolved, st);
            if (resolved) {
                return finalize(std::move(st));
            }
        }
    }

    // -------------------------------------------------------------------------
    // Tier 4: L1..LN SSTables
    //   - Levelled mode: O(log F) binary search on strictly non-overlapping ranges
    //   - SizeTiered mode: newest -> oldest scan with range + sequence + Bloom pruning
    // -------------------------------------------------------------------------
    for (size_t lvl = 1; lvl < levels.size(); ++lvl) {
        const auto& lvl_files = levels[lvl];
        if (lvl_files.empty()) {
            continue;
        }

        if (snapshot.strategy == CompactionStrategy::Levelled) {
            auto it = std::lower_bound(
                lvl_files.begin(), lvl_files.end(), key,
                [](const TableFileMeta& f, const UserKey& target) {
                    return f.largest_key < target;
                });

            if (it == lvl_files.end() || !it->has_keys || key < it->smallest_key) {
                trace.sstables_range_pruned += lvl_files.size();
                continue;
            }

            trace.sstables_range_pruned += (lvl_files.size() - 1);
            bool resolved = false;
            Status st = Status::OK();
            probe_sstable_point(*it, key, effective_seq, options.fill_cache,
                                out_value, trace, resolved, st);
            if (resolved) {
                return finalize(std::move(st));
            }
        } else {
            const auto order = newest_first_indices(lvl_files);
            for (size_t idx : order) {
                bool resolved = false;
                Status st = Status::OK();
                probe_sstable_point(lvl_files[idx], key, effective_seq, options.fill_cache,
                                    out_value, trace, resolved, st);
                if (resolved) {
                    return finalize(std::move(st));
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Optional standalone SSTables (in caller registration precedence order)
    // -------------------------------------------------------------------------
    for (const auto& meta : snapshot.extra_sstables) {
        bool resolved = false;
        Status st = Status::OK();
        probe_sstable_point(meta, key, effective_seq, options.fill_cache,
                            out_value, trace, resolved, st);
        if (resolved) {
            return finalize(std::move(st));
        }
    }

    return finalize(Status::NotFound());
}

Status QueryEngine::get(const UserKey& key,
                        std::string& out_value,
                        ReadOptions options,
                        PointQueryTrace* out_trace) const {
    const ReadSnapshot snap =
        capture_snapshot(options.snapshot_sequence, options.pin_snapshot_sequence);
    return get_with_snapshot(snap, key, out_value, options, out_trace);
}

Status QueryEngine::get(uint64_t series_id,
                        Timestamp ts,
                        std::string& out_value,
                        ReadOptions options,
                        PointQueryTrace* out_trace) const {
    return get(UserKey{series_id, ts}, out_value, options, out_trace);
}

Status QueryEngine::get(const UserKey& key,
                        QueryResult& out_result,
                        ReadOptions options,
                        PointQueryTrace* out_trace) const {
    PointQueryTrace local_trace{};
    std::string value;
    Status s = get(key, value, options, &local_trace);
    if (out_trace != nullptr) {
        *out_trace = local_trace;
    }
    if (!s.ok()) {
        out_result = QueryResult{};
        return s;
    }
    out_result.key = key;
    out_result.sequence = local_trace.resolved_sequence;
    out_result.value = std::move(value);
    out_result.entry_type = EntryType::Put;
    return Status::OK();
}

bool QueryEngine::exists(uint64_t series_id, Timestamp ts, ReadOptions options) const {
    std::string ignored;
    return get(UserKey{series_id, ts}, ignored, options, nullptr).ok();
}

std::vector<Status> QueryEngine::multi_get(const std::vector<UserKey>& keys,
                                           std::vector<std::string>& out_values,
                                           ReadOptions options,
                                           std::vector<PointQueryTrace>* out_traces) const {
    stats_.multi_get_batches.fetch_add(1, std::memory_order_relaxed);

    const ReadSnapshot snap =
        capture_snapshot(options.snapshot_sequence, options.pin_snapshot_sequence);

    std::vector<Status> statuses;
    statuses.reserve(keys.size());
    out_values.assign(keys.size(), std::string{});
    if (out_traces != nullptr) {
        out_traces->assign(keys.size(), PointQueryTrace{});
    }

    for (size_t i = 0; i < keys.size(); ++i) {
        PointQueryTrace* trace_ptr = (out_traces != nullptr) ? &(*out_traces)[i] : nullptr;
        statuses.push_back(get_with_snapshot(snap, keys[i], out_values[i], options, trace_ptr));
    }
    return statuses;
}

// ============================================================================
// Range Scan Pipeline (Streaming Cursor, Materialized Vector & Visitor)
// ============================================================================

ScanIterator QueryEngine::new_scan_iterator_with_snapshot(const ReadSnapshot& snapshot,
                                                          const UserKey& start_key,
                                                          const UserKey& end_key,
                                                          ScanOptions options) const {
    ScanTrace base_trace{};
    stats_.range_scans.fetch_add(1, std::memory_order_relaxed);

    UserKey eff_start{};
    UserKey eff_end{};
    if (!normalize_scan_range(start_key, end_key,
                              options.start_inclusive, options.end_inclusive,
                              eff_start, eff_end)) {
        return ScanIterator(snapshot, nullptr, nullptr, base_trace, options.limit, Status::OK());
    }

    const uint64_t effective_seq =
        std::min(snapshot.snapshot_sequence, options.read_options.snapshot_sequence);

    auto cache_counters = std::make_shared<ScanCacheCounters>();

    MergeIteratorOptions merge_opts{};
    merge_opts.deduplicate_versions = true;
    merge_opts.drop_tombstones = !options.read_options.include_tombstones;
    merge_opts.snapshot_sequence = effective_seq;
    merge_opts.has_upper_bound = true;
    merge_opts.upper_bound_series_id = eff_end.series_id;
    merge_opts.upper_bound_timestamp = eff_end.timestamp;
    merge_opts.upper_bound_inclusive = true;

    MergeIteratorBuilder builder(merge_opts);

    // 1. Active MemTable
    if (snapshot.active_memtable != nullptr) {
        builder.add_memtable(snapshot.active_memtable);
        base_trace.active_memtable_sources = 1;
    }

    // 2. Immutable MemTables (newest -> oldest)
    for (const auto& imm : snapshot.immutable_memtables) {
        if (imm != nullptr) {
            builder.add_memtable(imm);
            ++base_trace.immutable_memtable_sources;
        }
    }

    // 3. L0 SSTables overlapping [eff_start, eff_end] (newest -> oldest)
    const auto& levels = snapshot.level_snapshot.levels;
    if (!levels.empty() && !levels[0].empty()) {
        const auto& l0 = levels[0];
        const auto order = newest_first_indices(l0);
        for (size_t idx : order) {
            const auto& meta = l0[idx];
            if (!meta.reader || !meta.has_keys || meta.entry_count == 0 ||
                !meta.overlaps(eff_start, eff_end) || effective_seq < meta.min_sequence) {
                ++base_trace.l0_sstables_pruned;
                continue;
            }
            builder.add_iterator(std::make_unique<TrackedSSTableIterator>(
                meta.reader, options.read_options.fill_cache, cache_counters));
            ++base_trace.l0_sstables_included;
        }
    }

    // 4. L1..LN SSTables overlapping [eff_start, eff_end]
    for (size_t lvl = 1; lvl < levels.size(); ++lvl) {
        const auto& lvl_files = levels[lvl];
        if (lvl_files.empty()) {
            continue;
        }

        if (snapshot.strategy == CompactionStrategy::Levelled) {
            // Binary search for the first non-overlapping file with largest_key >= eff_start.
            auto it = std::lower_bound(
                lvl_files.begin(), lvl_files.end(), eff_start,
                [](const TableFileMeta& f, const UserKey& k) {
                    return f.largest_key < k;
                });

            std::vector<TableFileMeta> overlapping;
            for (; it != lvl_files.end(); ++it) {
                if (eff_end < it->smallest_key) {
                    break;
                }
                if (!it->reader || !it->has_keys || it->entry_count == 0 ||
                    effective_seq < it->min_sequence) {
                    continue;
                }
                overlapping.push_back(*it);
            }

            const size_t included = overlapping.size();
            base_trace.levelled_sstables_included += included;
            base_trace.levelled_sstables_pruned += (lvl_files.size() - included);

            if (!overlapping.empty()) {
                builder.add_iterator(std::make_unique<ConcatenatingLevelIterator>(
                    std::move(overlapping), options.read_options.fill_cache, cache_counters));
            }
        } else {
            // SizeTiered levels can overlap; preserve newest-first precedence per file.
            const auto order = newest_first_indices(lvl_files);
            for (size_t idx : order) {
                const auto& meta = lvl_files[idx];
                if (!meta.reader || !meta.has_keys || meta.entry_count == 0 ||
                    !meta.overlaps(eff_start, eff_end) || effective_seq < meta.min_sequence) {
                    ++base_trace.levelled_sstables_pruned;
                    continue;
                }
                builder.add_iterator(std::make_unique<TrackedSSTableIterator>(
                    meta.reader, options.read_options.fill_cache, cache_counters));
                ++base_trace.levelled_sstables_included;
            }
        }
    }

    // 5. Optional standalone SSTables overlapping [eff_start, eff_end]
    for (const auto& meta : snapshot.extra_sstables) {
        if (!meta.reader || !meta.has_keys || meta.entry_count == 0 ||
            !meta.overlaps(eff_start, eff_end) || effective_seq < meta.min_sequence) {
            ++base_trace.l0_sstables_pruned;
            continue;
        }
        builder.add_iterator(std::make_unique<TrackedSSTableIterator>(
            meta.reader, options.read_options.fill_cache, cache_counters));
        ++base_trace.l0_sstables_included;
    }

    base_trace.total_merge_sources = builder.source_count();
    stats_.range_sstables_included.fetch_add(
        base_trace.l0_sstables_included + base_trace.levelled_sstables_included,
        std::memory_order_relaxed);
    stats_.range_sstables_pruned.fetch_add(
        base_trace.l0_sstables_pruned + base_trace.levelled_sstables_pruned,
        std::memory_order_relaxed);

    auto merge_iter = builder.build_unique();
    merge_iter->seek_user_key(eff_start.series_id, eff_start.timestamp);
    if (!merge_iter->status().ok()) {
        Status err = merge_iter->status();
        return ScanIterator(snapshot, std::move(merge_iter), std::move(cache_counters),
                            base_trace, options.limit, std::move(err));
    }

    // Apply pagination offset by skipping the first `options.offset` visible entries.
    for (size_t skipped = 0; skipped < options.offset && merge_iter->valid(); ++skipped) {
        merge_iter->next();
        if (!merge_iter->status().ok()) {
            Status err = merge_iter->status();
            return ScanIterator(snapshot, std::move(merge_iter), std::move(cache_counters),
                                base_trace, options.limit, std::move(err));
        }
    }

    return ScanIterator(snapshot, std::move(merge_iter), std::move(cache_counters),
                        base_trace, options.limit, Status::OK());
}

ScanIterator QueryEngine::new_scan_iterator(const UserKey& start_key,
                                            const UserKey& end_key,
                                            ScanOptions options) const {
    const ReadSnapshot snap = capture_snapshot(options.read_options.snapshot_sequence,
                                               options.read_options.pin_snapshot_sequence);
    return new_scan_iterator_with_snapshot(snap, start_key, end_key, options);
}

Status QueryEngine::scan_each(const UserKey& start_key,
                              const UserKey& end_key,
                              const std::function<bool(const QueryResult&)>& visitor,
                              ScanOptions options,
                              ScanTrace* out_trace) const {
    if (!visitor) {
        return Status::InvalidArgument("Scan visitor callback must be non-null");
    }

    const auto t0 = SteadyClock::now();
    ScanIterator it = new_scan_iterator(start_key, end_key, options);

    uint64_t emitted = 0;
    while (it.valid()) {
        QueryResult row = it.current_result();
        ++emitted;
        const bool keep_going = visitor(row);
        if (!keep_going) {
            break;
        }
        it.next();
    }

    const Status final_status = it.status();
    const uint64_t elapsed_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());

    stats_.range_entries_scanned.fetch_add(emitted, std::memory_order_relaxed);
    stats_.total_scan_latency_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);

    if (out_trace != nullptr) {
        *out_trace = it.trace();
        out_trace->entries_returned = emitted;
        out_trace->latency_ns = elapsed_ns;
    }

    return final_status;
}

Status QueryEngine::scan(const UserKey& start_key,
                         const UserKey& end_key,
                         std::vector<QueryResult>& out_results,
                         ScanOptions options,
                         ScanTrace* out_trace) const {
    out_results.clear();
    if (options.limit > 0 && options.limit <= 65536) {
        out_results.reserve(options.limit);
    }

    const auto t0 = SteadyClock::now();
    ScanIterator it = new_scan_iterator(start_key, end_key, options);

    uint64_t emitted = 0;
    while (it.valid()) {
        out_results.push_back(it.current_result());
        ++emitted;
        it.next();
    }

    const Status final_status = it.status();
    const uint64_t elapsed_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());

    stats_.range_entries_scanned.fetch_add(emitted, std::memory_order_relaxed);
    stats_.total_scan_latency_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);

    if (out_trace != nullptr) {
        *out_trace = it.trace();
        out_trace->entries_returned = emitted;
        out_trace->latency_ns = elapsed_ns;
    }

    if (!final_status.ok()) {
        out_results.clear();
    }
    return final_status;
}

Status QueryEngine::scan_series(uint64_t series_id,
                                Timestamp start_ts,
                                Timestamp end_ts,
                                std::vector<QueryResult>& out_results,
                                ScanOptions options,
                                ScanTrace* out_trace) const {
    return scan(UserKey{series_id, start_ts}, UserKey{series_id, end_ts},
                out_results, options, out_trace);
}

Status QueryEngine::scan_all(std::vector<QueryResult>& out_results,
                             ScanOptions options,
                             ScanTrace* out_trace) const {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    options.start_inclusive = true;
    options.end_inclusive = true;
    return scan(UserKey{0, 0}, UserKey{kMaxU64, kMaxU64}, out_results, options, out_trace);
}

// ============================================================================
// Telemetry
// ============================================================================

QueryEngineStats QueryEngine::stats() const noexcept {
    QueryEngineStats s{};
    s.point_queries = stats_.point_queries.load(std::memory_order_relaxed);
    s.point_hits = stats_.point_hits.load(std::memory_order_relaxed);
    s.point_misses = stats_.point_misses.load(std::memory_order_relaxed);
    s.point_tombstone_hits = stats_.point_tombstone_hits.load(std::memory_order_relaxed);
    s.active_memtable_hits = stats_.active_memtable_hits.load(std::memory_order_relaxed);
    s.immutable_memtable_hits = stats_.immutable_memtable_hits.load(std::memory_order_relaxed);
    s.block_cache_resolved_hits = stats_.block_cache_resolved_hits.load(std::memory_order_relaxed);
    s.sstable_l0_hits = stats_.sstable_l0_hits.load(std::memory_order_relaxed);
    s.sstable_levelled_hits = stats_.sstable_levelled_hits.load(std::memory_order_relaxed);
    s.sstables_range_pruned = stats_.sstables_range_pruned.load(std::memory_order_relaxed);
    s.sstables_sequence_pruned = stats_.sstables_sequence_pruned.load(std::memory_order_relaxed);
    s.sstables_bloom_pruned = stats_.sstables_bloom_pruned.load(std::memory_order_relaxed);
    s.sstables_searched = stats_.sstables_searched.load(std::memory_order_relaxed);
    s.multi_get_batches = stats_.multi_get_batches.load(std::memory_order_relaxed);
    s.range_scans = stats_.range_scans.load(std::memory_order_relaxed);
    s.range_entries_scanned = stats_.range_entries_scanned.load(std::memory_order_relaxed);
    s.range_sstables_included = stats_.range_sstables_included.load(std::memory_order_relaxed);
    s.range_sstables_pruned = stats_.range_sstables_pruned.load(std::memory_order_relaxed);
    s.total_point_latency_ns = stats_.total_point_latency_ns.load(std::memory_order_relaxed);
    s.total_scan_latency_ns = stats_.total_scan_latency_ns.load(std::memory_order_relaxed);
    return s;
}

void QueryEngine::reset_stats() noexcept {
    stats_.point_queries.store(0, std::memory_order_relaxed);
    stats_.point_hits.store(0, std::memory_order_relaxed);
    stats_.point_misses.store(0, std::memory_order_relaxed);
    stats_.point_tombstone_hits.store(0, std::memory_order_relaxed);
    stats_.active_memtable_hits.store(0, std::memory_order_relaxed);
    stats_.immutable_memtable_hits.store(0, std::memory_order_relaxed);
    stats_.block_cache_resolved_hits.store(0, std::memory_order_relaxed);
    stats_.sstable_l0_hits.store(0, std::memory_order_relaxed);
    stats_.sstable_levelled_hits.store(0, std::memory_order_relaxed);
    stats_.sstables_range_pruned.store(0, std::memory_order_relaxed);
    stats_.sstables_sequence_pruned.store(0, std::memory_order_relaxed);
    stats_.sstables_bloom_pruned.store(0, std::memory_order_relaxed);
    stats_.sstables_searched.store(0, std::memory_order_relaxed);
    stats_.multi_get_batches.store(0, std::memory_order_relaxed);
    stats_.range_scans.store(0, std::memory_order_relaxed);
    stats_.range_entries_scanned.store(0, std::memory_order_relaxed);
    stats_.range_sstables_included.store(0, std::memory_order_relaxed);
    stats_.range_sstables_pruned.store(0, std::memory_order_relaxed);
    stats_.total_point_latency_ns.store(0, std::memory_order_relaxed);
    stats_.total_scan_latency_ns.store(0, std::memory_order_relaxed);
}

} // namespace vortex
