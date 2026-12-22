#pragma once

#include "flush_coordinator.hpp"
#include "memtable.hpp"
#include "sstable.hpp"
#include "types.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

namespace vortex {

/**
 * @brief Unified forward iterator interface over sorted LSM storage sources
 *        (SkipListMemTable, SSTableReader, nested MergeIterator, etc.).
 *
 * All implementations must yield entries in ascending MemTableKey order:
 *   1. series_id ascending
 *   2. timestamp ascending
 *   3. sequence descending (newest version first)
 */
class InternalIterator {
public:
    virtual ~InternalIterator() = default;

    [[nodiscard]] virtual bool valid() const noexcept = 0;
    [[nodiscard]] virtual Status status() const noexcept = 0;

    virtual void seek_to_first() = 0;
    virtual void seek(const MemTableKey& target) = 0;
    virtual void next() = 0;

    [[nodiscard]] virtual const MemTableKey& key() const noexcept = 0;
    [[nodiscard]] virtual std::string_view value() const noexcept = 0;
    [[nodiscard]] virtual EntryType entry_type() const noexcept = 0;
};

/**
 * @brief InternalIterator adapter over a SkipListMemTable.
 *
 * Supports both non-owning raw pointers and reference-counted shared_ptr ownership
 * (keeping frozen immutable MemTable snapshots alive for the iterator's lifetime).
 */
class MemTableIteratorAdapter final : public InternalIterator {
public:
    explicit MemTableIteratorAdapter(const SkipListMemTable* table) noexcept;
    explicit MemTableIteratorAdapter(std::shared_ptr<const SkipListMemTable> table) noexcept;

    [[nodiscard]] bool valid() const noexcept override { return iter_.valid(); }
    [[nodiscard]] Status status() const noexcept override { return Status::OK(); }

    void seek_to_first() override { iter_.seek_to_first(); }
    void seek(const MemTableKey& target) override { iter_.seek(target); }
    void next() override { iter_.next(); }

    [[nodiscard]] const MemTableKey& key() const noexcept override { return iter_.key(); }
    [[nodiscard]] std::string_view value() const noexcept override { return iter_.value(); }
    [[nodiscard]] EntryType entry_type() const noexcept override { return iter_.entry_type(); }

private:
    std::shared_ptr<const SkipListMemTable> owner_;
    SkipListMemTable::Iterator iter_;
};

/**
 * @brief InternalIterator adapter over an SSTableReader.
 *
 * Eagerly decodes the current 24-byte encoded MemTableKey on each movement so
 * heap comparisons during k-way merging remain O(1) without repeated decoding.
 */
class SSTableIteratorAdapter final : public InternalIterator {
public:
    explicit SSTableIteratorAdapter(const SSTableReader* reader, bool fill_cache = true) noexcept;
    explicit SSTableIteratorAdapter(std::shared_ptr<const SSTableReader> reader,
                                    bool fill_cache = true) noexcept;

    [[nodiscard]] bool valid() const noexcept override { return valid_ && status_.ok(); }
    [[nodiscard]] Status status() const noexcept override { return status_; }

    void seek_to_first() override;
    void seek(const MemTableKey& target) override;
    void next() override;

    [[nodiscard]] const MemTableKey& key() const noexcept override { return current_key_; }
    [[nodiscard]] std::string_view value() const noexcept override { return iter_.value(); }
    [[nodiscard]] EntryType entry_type() const noexcept override { return iter_.entry_type(); }
    [[nodiscard]] uint64_t cache_hits() const noexcept { return iter_.cache_hits(); }
    [[nodiscard]] uint64_t cache_misses() const noexcept { return iter_.cache_misses(); }

private:
    void sync_current();

    std::shared_ptr<const SSTableReader> owner_;
    SSTableReader::Iterator iter_;
    MemTableKey current_key_{};
    bool valid_{false};
    Status status_{Status::OK()};
};

/**
 * @brief Behavioral configuration for k-way MergeIterator.
 */
struct MergeIteratorOptions {
    /// Collapse older versions of the same (series_id, timestamp) to the newest visible entry.
    bool deduplicate_versions{true};

    /// Omit EntryType::Delete tombstones from the output stream while still suppressing
    /// any older versions shadowed by those tombstones.
    /// Use true for user-facing reads and bottommost compaction; use false for
    /// non-bottommost compaction levels (e.g., L0 -> L1 when L2 exists).
    bool drop_tombstones{true};

    /// Maximum visible sequence number (MVCC snapshot boundary).
    /// Entries with key.sequence > snapshot_sequence are skipped as invisible.
    uint64_t snapshot_sequence{std::numeric_limits<uint64_t>::max()};

    /// Earliest active MVCC snapshot watermark preserved during compaction garbage collection.
    /// When < UINT64_MAX, all versions with sequence > min_preserved_snapshot (including
    /// tombstones) are retained, while versions <= min_preserved_snapshot follow normal
    /// deduplication and bottommost tombstone purging.
    uint64_t min_preserved_snapshot{std::numeric_limits<uint64_t>::max()};

    /// Optional upper bound on user key (series_id, timestamp).
    bool has_upper_bound{false};
    uint64_t upper_bound_series_id{std::numeric_limits<uint64_t>::max()};
    Timestamp upper_bound_timestamp{std::numeric_limits<Timestamp>::max()};
    bool upper_bound_inclusive{false};
};

/**
 * @brief Telemetry counters for k-way merge iteration.
 */
struct MergeStats {
    uint64_t entries_emitted{0};            ///< Visible entries surfaced to caller.
    uint64_t duplicates_skipped{0};         ///< Older versions suppressed by newer Put or Delete.
    uint64_t tombstones_filtered{0};        ///< Visible tombstones dropped when drop_tombstones=true.
    uint64_t invisible_versions_skipped{0}; ///< Versions skipped with sequence > snapshot_sequence.
    uint64_t heap_comparisons{0};           ///< Total key comparisons inside the k-way min-heap.
    size_t source_count{0};                 ///< Total child iterators registered.
    size_t active_sources{0};               ///< Child iterators currently active in the heap.
};

/**
 * @brief High-performance k-way min-heap merge iterator over heterogeneous LSM sources.
 *
 * Merges active MemTables, immutable MemTable snapshots, and any number of SSTables
 * in O(log k) per entry using a zero-allocation in-place binary min-heap.
 *
 * Ordering & Resolution Rules:
 *   1. Primary order: MemTableKey::compare (series_id asc, timestamp asc, sequence desc).
 *   2. Exact-key tie-breaker: source_index ascending (earlier/newer sources take precedence).
 *   3. Snapshot isolation: entries with sequence > snapshot_sequence are invisible and skipped
 *      without shadowing older visible versions.
 *   4. Tombstone shadowing: a visible Delete suppresses all older versions of the same
 *      (series_id, timestamp); if drop_tombstones is true the tombstone itself is omitted,
 *      otherwise it is emitted (for non-bottommost compaction).
 *   5. Error propagation: any Corruption/IOError from a child iterator immediately halts
 *      iteration and surfaces through status().
 */
class MergeIterator final : public InternalIterator {
public:
    explicit MergeIterator(std::vector<std::unique_ptr<InternalIterator>> children,
                           MergeIteratorOptions options = {});
    ~MergeIterator() override = default;

    MergeIterator(const MergeIterator&) = delete;
    MergeIterator& operator=(const MergeIterator&) = delete;
    MergeIterator(MergeIterator&&) = default;
    MergeIterator& operator=(MergeIterator&&) = default;

    [[nodiscard]] bool valid() const noexcept override {
        return !heap_.empty() && status_.ok();
    }
    [[nodiscard]] Status status() const noexcept override { return status_; }

    /**
     * @brief Position at the first visible merged entry across all sources.
     */
    void seek_to_first() override;

    /**
     * @brief Position at the first visible merged entry with key >= target.
     */
    void seek(const MemTableKey& target) override;

    /**
     * @brief Convenience seek to the newest visible entry for (series_id, ts) or later.
     */
    void seek_user_key(uint64_t series_id, Timestamp ts);

    /**
     * @brief Advance to the next visible merged entry.
     */
    void next() override;

    [[nodiscard]] const MemTableKey& key() const noexcept override;
    [[nodiscard]] std::string_view value() const noexcept override;
    [[nodiscard]] EntryType entry_type() const noexcept override;

    /**
     * @brief Source index (0-based registration precedence) of the current entry.
     * @pre valid() == true
     */
    [[nodiscard]] size_t current_source_index() const noexcept;

    [[nodiscard]] size_t source_count() const noexcept { return children_.size(); }
    [[nodiscard]] size_t active_source_count() const noexcept { return heap_.size(); }
    [[nodiscard]] const MergeIteratorOptions& options() const noexcept { return options_; }

    [[nodiscard]] MergeStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct HeapEntry {
        InternalIterator* iter{nullptr};
        size_t source_index{0};
    };

    [[nodiscard]] bool heap_entry_less(const HeapEntry& a, const HeapEntry& b) noexcept;
    [[nodiscard]] bool exceeds_upper_bound(const MemTableKey& k) const noexcept;
    void build_heap() noexcept;
    void sift_down(size_t index) noexcept;
    bool advance_heap_top();
    void advance_to_next_visible();

    std::vector<std::unique_ptr<InternalIterator>> children_;
    std::vector<HeapEntry> heap_;
    MergeIteratorOptions options_{};

    bool has_suppressed_user_key_{false};
    uint64_t suppressed_series_id_{0};
    Timestamp suppressed_timestamp_{0};

    bool has_last_emitted_key_{false};
    MemTableKey last_emitted_key_{};

    Status status_{Status::OK()};
    MergeStats stats_{};
};

/**
 * @brief Fluent builder for constructing a MergeIterator from heterogeneous LSM layers.
 *
 * Add sources in precedence order from newest to oldest (e.g., active MemTable,
 * immutable MemTables, L0 SSTables newest->oldest, L1 SSTables, L2 SSTables).
 */
class MergeIteratorBuilder {
public:
    explicit MergeIteratorBuilder(MergeIteratorOptions options = {}) noexcept;

    MergeIteratorBuilder& set_options(MergeIteratorOptions options) noexcept;
    MergeIteratorBuilder& add_memtable(const SkipListMemTable* table);
    MergeIteratorBuilder& add_memtable(std::shared_ptr<const SkipListMemTable> table);
    MergeIteratorBuilder& add_flush_coordinator(const FlushCoordinator& coordinator);
    MergeIteratorBuilder& add_sstable(const SSTableReader* reader, bool fill_cache = true);
    MergeIteratorBuilder& add_sstable(std::shared_ptr<const SSTableReader> reader,
                                      bool fill_cache = true);
    MergeIteratorBuilder& add_iterator(std::unique_ptr<InternalIterator> iter);

    [[nodiscard]] size_t source_count() const noexcept { return children_.size(); }
    [[nodiscard]] MergeIterator build();
    [[nodiscard]] std::unique_ptr<MergeIterator> build_unique();

private:
    MergeIteratorOptions options_;
    std::vector<std::unique_ptr<InternalIterator>> children_;
};

/**
 * @brief Stream all entries from a MergeIterator into an open SSTableBuilder.
 *
 * Seeks the iterator to the first entry and writes each visible entry in sorted order.
 * Useful for compaction (L0 -> L1 -> L2) and snapshot materialization.
 */
[[nodiscard]] Status merge_into_sstable(MergeIterator& iter, SSTableBuilder& builder);

} // namespace vortex
