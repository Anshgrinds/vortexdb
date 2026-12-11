#pragma once

#include "types.hpp"
#include "arena.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace vortex {

/**
 * @brief Entry operation type stored inside a MemTable.
 */
enum class EntryType : uint8_t {
    Put = 0,
    Delete = 1
};

/**
 * @brief Composite key for time-series entries in the MemTable.
 *
 * Ordering:
 *   1. series_id ascending
 *   2. timestamp ascending
 *   3. sequence descending (newest version first for point lookups)
 */
struct MemTableKey {
    uint64_t series_id{0};
    Timestamp timestamp{0};
    uint64_t sequence{0};

    constexpr MemTableKey() noexcept = default;
    constexpr MemTableKey(uint64_t sid, Timestamp ts, uint64_t seq = 0) noexcept
        : series_id(sid), timestamp(ts), sequence(seq) {}

    /**
     * @brief Three-way comparison returning <0 if a < b, 0 if equal, >0 if a > b.
     */
    [[nodiscard]] static constexpr int compare(const MemTableKey& a, const MemTableKey& b) noexcept {
        if (a.series_id < b.series_id) return -1;
        if (a.series_id > b.series_id) return 1;
        if (a.timestamp < b.timestamp) return -1;
        if (a.timestamp > b.timestamp) return 1;
        // Newer sequence sorts first so point lookups hit the latest version immediately
        if (a.sequence > b.sequence) return -1;
        if (a.sequence < b.sequence) return 1;
        return 0;
    }

    [[nodiscard]] constexpr bool operator==(const MemTableKey& other) const noexcept {
        return series_id == other.series_id &&
               timestamp == other.timestamp &&
               sequence == other.sequence;
    }
};

/**
 * @brief Concurrent Lock-Free SkipList MemTable backed by ArenaAllocator.
 *
 * Designed for single-writer bump allocation (via ArenaAllocator) and
 * lock-free concurrent readers using acquire/release atomic forward pointers.
 */
class SkipListMemTable {
public:
    static constexpr int kMaxHeight = 12;
    static constexpr int kBranching = 4;

    struct Node;

    /**
     * @brief Ordered forward iterator over MemTable entries.
     */
    class Iterator {
    public:
        explicit Iterator(const SkipListMemTable* table) noexcept;

        [[nodiscard]] bool valid() const noexcept { return current_ != nullptr; }
        void seek_to_first() noexcept;
        void seek(const MemTableKey& target) noexcept;
        void next() noexcept;

        [[nodiscard]] const MemTableKey& key() const noexcept;
        [[nodiscard]] std::string_view value() const noexcept;
        [[nodiscard]] EntryType entry_type() const noexcept;

    private:
        const SkipListMemTable* table_;
        const Node* current_{nullptr};
    };

    explicit SkipListMemTable(size_t arena_chunk_size = DEFAULT_ARENA_CHUNK_SIZE,
                              uint64_t seed = 0x9E3779B97F4A7C15ULL);
    ~SkipListMemTable() = default;

    SkipListMemTable(const SkipListMemTable&) = delete;
    SkipListMemTable& operator=(const SkipListMemTable&) = delete;
    SkipListMemTable(SkipListMemTable&&) = delete;
    SkipListMemTable& operator=(SkipListMemTable&&) = delete;

    /**
     * @brief Insert or overwrite a time-series key-value entry.
     * @note External synchronization is required if multiple writer threads exist.
     */
    Status put(uint64_t series_id, Timestamp ts, std::string_view value, uint64_t sequence = 0);

    /**
     * @brief Insert a tombstone deletion marker for (series_id, ts).
     */
    Status remove(uint64_t series_id, Timestamp ts, uint64_t sequence = 0);

    /**
     * @brief Lock-free point lookup for the latest entry matching (series_id, ts).
     * @param out_value Populated with value bytes if found and not deleted.
     * @param is_deleted Optional flag set to true if the latest entry is a tombstone.
     * @return true if an entry (Put or Delete) for (series_id, ts) exists.
     */
    [[nodiscard]] bool get(uint64_t series_id, Timestamp ts, std::string& out_value,
                           bool* is_deleted = nullptr) const;

    /**
     * @brief Lock-free MVCC point lookup for the newest entry matching (series_id, ts)
     *        with sequence <= snapshot_sequence.
     * @param out_value Populated with value bytes if found and not deleted.
     * @param is_deleted Optional flag set to true if the visible entry is a tombstone.
     * @param out_sequence Optional output receiving the matched entry's sequence number.
     * @return true if a visible entry (Put or Delete) for (series_id, ts) exists.
     */
    [[nodiscard]] bool get_at(uint64_t series_id, Timestamp ts, uint64_t snapshot_sequence,
                              std::string& out_value, bool* is_deleted = nullptr,
                              uint64_t* out_sequence = nullptr) const;

    /**
     * @brief Check whether a non-deleted entry exists for (series_id, ts).
     */
    [[nodiscard]] bool contains(uint64_t series_id, Timestamp ts) const;

    /**
     * @brief Create a forward iterator positioned as invalid (call seek/seek_to_first).
     */
    [[nodiscard]] Iterator new_iterator() const noexcept { return Iterator(this); }

    [[nodiscard]] size_t entry_count() const noexcept {
        return entry_count_.load(std::memory_order_acquire);
    }

    [[nodiscard]] size_t approximate_memory_usage() const noexcept {
        return memory_usage_.load(std::memory_order_acquire);
    }

    [[nodiscard]] size_t arena_bytes_allocated() const noexcept {
        return arena_.bytes_allocated();
    }

    [[nodiscard]] int max_height() const noexcept {
        return max_height_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uint64_t min_sequence() const noexcept {
        return min_sequence_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uint64_t max_sequence() const noexcept {
        return max_sequence_.load(std::memory_order_acquire);
    }

private:
    Status insert_entry(const MemTableKey& key, EntryType type, std::string_view value);
    Node* allocate_node(const MemTableKey& key, EntryType type, std::string_view value, int height);
    int random_height() noexcept;

    [[nodiscard]] Node* find_greater_or_equal(const MemTableKey& key, Node** prev) const noexcept;
    [[nodiscard]] bool key_is_after_node(const MemTableKey& key, const Node* n) const noexcept;

    ArenaAllocator arena_;
    Node* head_{nullptr};
    std::atomic<int> max_height_{1};
    std::atomic<size_t> entry_count_{0};
    std::atomic<size_t> memory_usage_{0};
    std::atomic<uint64_t> min_sequence_{UINT64_MAX};
    std::atomic<uint64_t> max_sequence_{0};
    uint64_t rng_state_;
};

} // namespace vortex
