#include "vortex/merge_iterator.hpp"

#include <utility>

namespace vortex {

// ============================================================================
// MemTableIteratorAdapter
// ============================================================================

MemTableIteratorAdapter::MemTableIteratorAdapter(const SkipListMemTable* table) noexcept
    : owner_(nullptr)
    , iter_(table) {}

MemTableIteratorAdapter::MemTableIteratorAdapter(
    std::shared_ptr<const SkipListMemTable> table) noexcept
    : owner_(std::move(table))
    , iter_(owner_.get()) {}

// ============================================================================
// SSTableIteratorAdapter
// ============================================================================

SSTableIteratorAdapter::SSTableIteratorAdapter(const SSTableReader* reader,
                                               bool fill_cache) noexcept
    : owner_(nullptr)
    , iter_(reader, fill_cache) {}

SSTableIteratorAdapter::SSTableIteratorAdapter(
    std::shared_ptr<const SSTableReader> reader,
    bool fill_cache) noexcept
    : owner_(std::move(reader))
    , iter_(owner_.get(), fill_cache) {}

void SSTableIteratorAdapter::sync_current() {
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

void SSTableIteratorAdapter::seek_to_first() {
    status_ = Status::OK();
    valid_ = false;
    iter_.seek_to_first();
    sync_current();
}

void SSTableIteratorAdapter::seek(const MemTableKey& target) {
    status_ = Status::OK();
    valid_ = false;
    iter_.seek(target);
    sync_current();
}

void SSTableIteratorAdapter::next() {
    if (!valid()) {
        return;
    }
    iter_.next();
    sync_current();
}

// ============================================================================
// MergeIterator
// ============================================================================

MergeIterator::MergeIterator(std::vector<std::unique_ptr<InternalIterator>> children,
                             MergeIteratorOptions options)
    : options_(options) {
    children_.reserve(children.size());
    for (auto& child : children) {
        if (child != nullptr) {
            children_.push_back(std::move(child));
        }
    }
    heap_.reserve(children_.size());
    stats_.source_count = children_.size();
}

bool MergeIterator::heap_entry_less(const HeapEntry& a, const HeapEntry& b) noexcept {
    ++stats_.heap_comparisons;
    const int cmp = MemTableKey::compare(a.iter->key(), b.iter->key());
    if (cmp != 0) {
        return cmp < 0;
    }
    return a.source_index < b.source_index;
}

bool MergeIterator::exceeds_upper_bound(const MemTableKey& k) const noexcept {
    if (!options_.has_upper_bound) {
        return false;
    }
    if (k.series_id > options_.upper_bound_series_id) {
        return true;
    }
    if (k.series_id < options_.upper_bound_series_id) {
        return false;
    }
    if (options_.upper_bound_inclusive) {
        return k.timestamp > options_.upper_bound_timestamp;
    }
    return k.timestamp >= options_.upper_bound_timestamp;
}

void MergeIterator::build_heap() noexcept {
    if (heap_.size() <= 1) {
        return;
    }
    for (size_t i = heap_.size() / 2; i > 0; --i) {
        sift_down(i - 1);
    }
}

void MergeIterator::sift_down(size_t index) noexcept {
    const size_t n = heap_.size();
    while (true) {
        const size_t left = (index * 2) + 1;
        if (left >= n) {
            break;
        }
        size_t smallest = left;
        const size_t right = left + 1;
        if (right < n && heap_entry_less(heap_[right], heap_[left])) {
            smallest = right;
        }
        if (!heap_entry_less(heap_[smallest], heap_[index])) {
            break;
        }
        std::swap(heap_[index], heap_[smallest]);
        index = smallest;
    }
}

bool MergeIterator::advance_heap_top() {
    InternalIterator* top_iter = heap_[0].iter;
    top_iter->next();

    if (!top_iter->status().ok()) {
        status_ = top_iter->status();
        heap_.clear();
        return false;
    }

    if (!top_iter->valid()) {
        if (heap_.size() == 1) {
            heap_.pop_back();
        } else {
            heap_[0] = heap_.back();
            heap_.pop_back();
            sift_down(0);
        }
    } else if (heap_.size() > 1) {
        sift_down(0);
    }

    return true;
}

void MergeIterator::advance_to_next_visible() {
    while (!heap_.empty()) {
        const InternalIterator* top_iter = heap_[0].iter;
        const MemTableKey& k = top_iter->key();

        // Since heap is ordered by (series_id asc, timestamp asc, sequence desc),
        // once the minimum key exceeds the upper bound, all remaining sources do too.
        if (exceeds_upper_bound(k)) {
            heap_.clear();
            return;
        }

        // Skip versions newer than the configured MVCC snapshot boundary without
        // letting invisible versions shadow older visible entries.
        if (k.sequence > options_.snapshot_sequence) {
            ++stats_.invisible_versions_skipped;
            if (!advance_heap_top()) {
                return;
            }
            continue;
        }

        // Skip older versions shadowed by an already-emitted entry or a newer tombstone.
        if (has_suppressed_user_key_ &&
            k.series_id == suppressed_series_id_ &&
            k.timestamp == suppressed_timestamp_) {
            ++stats_.duplicates_skipped;
            if (!advance_heap_top()) {
                return;
            }
            continue;
        }

        // MVCC compaction watermark: preserve every version strictly newer than
        // min_preserved_snapshot (including tombstones) so active MVCC readers pinned
        // at >= min_preserved_snapshot never lose visible historical versions.
        if (options_.min_preserved_snapshot < std::numeric_limits<uint64_t>::max() &&
            k.sequence > options_.min_preserved_snapshot) {
            if (options_.deduplicate_versions &&
                has_last_emitted_key_ &&
                k == last_emitted_key_) {
                ++stats_.duplicates_skipped;
                if (!advance_heap_top()) {
                    return;
                }
                continue;
            }
            has_last_emitted_key_ = true;
            last_emitted_key_ = k;
            ++stats_.entries_emitted;
            return;
        }

        if (top_iter->entry_type() == EntryType::Delete) {
            if (options_.drop_tombstones) {
                // Record user key as suppressed so older Put/Delete versions of this key
                // are never resurrected, then drop the tombstone itself.
                has_suppressed_user_key_ = true;
                suppressed_series_id_ = k.series_id;
                suppressed_timestamp_ = k.timestamp;
                ++stats_.tombstones_filtered;
                if (!advance_heap_top()) {
                    return;
                }
                continue;
            }

            // Preserve tombstone (e.g., non-bottommost compaction), while deduplicating
            // older obsolete versions underneath it if deduplicate_versions is enabled.
            if (options_.deduplicate_versions) {
                has_suppressed_user_key_ = true;
                suppressed_series_id_ = k.series_id;
                suppressed_timestamp_ = k.timestamp;
            }
            has_last_emitted_key_ = true;
            last_emitted_key_ = k;
            ++stats_.entries_emitted;
            return;
        }

        // Visible Put entry.
        if (options_.deduplicate_versions) {
            has_suppressed_user_key_ = true;
            suppressed_series_id_ = k.series_id;
            suppressed_timestamp_ = k.timestamp;
        }
        has_last_emitted_key_ = true;
        last_emitted_key_ = k;
        ++stats_.entries_emitted;
        return;
    }
}

void MergeIterator::seek_to_first() {
    status_ = Status::OK();
    heap_.clear();
    has_suppressed_user_key_ = false;
    has_last_emitted_key_ = false;

    for (size_t i = 0; i < children_.size(); ++i) {
        InternalIterator* child = children_[i].get();
        child->seek_to_first();
        if (!child->status().ok()) {
            status_ = child->status();
            heap_.clear();
            return;
        }
        if (child->valid()) {
            heap_.push_back(HeapEntry{child, i});
        }
    }

    build_heap();
    advance_to_next_visible();
}

void MergeIterator::seek(const MemTableKey& target) {
    status_ = Status::OK();
    heap_.clear();
    has_suppressed_user_key_ = false;
    has_last_emitted_key_ = false;

    for (size_t i = 0; i < children_.size(); ++i) {
        InternalIterator* child = children_[i].get();
        child->seek(target);
        if (!child->status().ok()) {
            status_ = child->status();
            heap_.clear();
            return;
        }
        if (child->valid()) {
            heap_.push_back(HeapEntry{child, i});
        }
    }

    build_heap();
    advance_to_next_visible();
}

void MergeIterator::seek_user_key(uint64_t series_id, Timestamp ts) {
    seek(MemTableKey{series_id, ts, options_.snapshot_sequence});
}

void MergeIterator::next() {
    if (!valid()) {
        return;
    }
    if (!advance_heap_top()) {
        return;
    }
    advance_to_next_visible();
}

const MemTableKey& MergeIterator::key() const noexcept {
    return heap_[0].iter->key();
}

std::string_view MergeIterator::value() const noexcept {
    return heap_[0].iter->value();
}

EntryType MergeIterator::entry_type() const noexcept {
    return heap_[0].iter->entry_type();
}

size_t MergeIterator::current_source_index() const noexcept {
    return heap_[0].source_index;
}

MergeStats MergeIterator::stats() const noexcept {
    MergeStats s = stats_;
    s.source_count = children_.size();
    s.active_sources = heap_.size();
    return s;
}

void MergeIterator::reset_stats() noexcept {
    stats_ = MergeStats{};
    stats_.source_count = children_.size();
    stats_.active_sources = heap_.size();
}

// ============================================================================
// MergeIteratorBuilder
// ============================================================================

MergeIteratorBuilder::MergeIteratorBuilder(MergeIteratorOptions options) noexcept
    : options_(options) {}

MergeIteratorBuilder& MergeIteratorBuilder::set_options(MergeIteratorOptions options) noexcept {
    options_ = options;
    return *this;
}

MergeIteratorBuilder& MergeIteratorBuilder::add_memtable(const SkipListMemTable* table) {
    if (table != nullptr) {
        children_.push_back(std::make_unique<MemTableIteratorAdapter>(table));
    }
    return *this;
}

MergeIteratorBuilder& MergeIteratorBuilder::add_memtable(
    std::shared_ptr<const SkipListMemTable> table) {
    if (table != nullptr) {
        children_.push_back(std::make_unique<MemTableIteratorAdapter>(std::move(table)));
    }
    return *this;
}

MergeIteratorBuilder& MergeIteratorBuilder::add_flush_coordinator(
    const FlushCoordinator& coordinator) {
    auto tables = coordinator.active_and_immutable_memtables();
    for (auto& table : tables) {
        add_memtable(std::move(table));
    }
    return *this;
}

MergeIteratorBuilder& MergeIteratorBuilder::add_sstable(const SSTableReader* reader,
                                                        bool fill_cache) {
    if (reader != nullptr) {
        children_.push_back(std::make_unique<SSTableIteratorAdapter>(reader, fill_cache));
    }
    return *this;
}

MergeIteratorBuilder& MergeIteratorBuilder::add_sstable(
    std::shared_ptr<const SSTableReader> reader,
    bool fill_cache) {
    if (reader != nullptr) {
        children_.push_back(
            std::make_unique<SSTableIteratorAdapter>(std::move(reader), fill_cache));
    }
    return *this;
}

MergeIteratorBuilder& MergeIteratorBuilder::add_iterator(
    std::unique_ptr<InternalIterator> iter) {
    if (iter != nullptr) {
        children_.push_back(std::move(iter));
    }
    return *this;
}

MergeIterator MergeIteratorBuilder::build() {
    return MergeIterator(std::move(children_), options_);
}

std::unique_ptr<MergeIterator> MergeIteratorBuilder::build_unique() {
    return std::make_unique<MergeIterator>(std::move(children_), options_);
}

// ============================================================================
// Compaction / Materialization Helper
// ============================================================================

Status merge_into_sstable(MergeIterator& iter, SSTableBuilder& builder) {
    for (iter.seek_to_first(); iter.valid(); iter.next()) {
        Status s = builder.add(iter.key(), iter.value(), iter.entry_type());
        if (!s.ok()) {
            return s;
        }
    }
    return iter.status();
}

} // namespace vortex
