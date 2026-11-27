#pragma once

#include "types.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>
#include <new>
#include <utility>
#include <type_traits>

namespace vortex {

/**
 * @brief Zero-Dependency, Cache-Line Aligned Memory Arena Allocator.
 * 
 * Provides O(1) contiguous bump allocation with zero individual deallocations.
 * Memory is reclaimed en masse via reset(), eliminating heap fragmentation
 * in high-throughput LSM-Tree MemTables, WAL buffers, and compaction merges.
 */
class ArenaAllocator {
public:
    explicit ArenaAllocator(size_t chunk_size = DEFAULT_ARENA_CHUNK_SIZE);
    ~ArenaAllocator();

    // Non-copyable
    ArenaAllocator(const ArenaAllocator&) = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;

    // Move-constructible & move-assignable
    ArenaAllocator(ArenaAllocator&& other) noexcept;
    ArenaAllocator& operator=(ArenaAllocator&& other) noexcept;

    /**
     * @brief Allocate raw uninitialized bytes with specified alignment.
     * @param bytes Number of bytes to allocate.
     * @param alignment Byte alignment (must be a power of two, defaults to 64).
     * @return Aligned pointer to allocated memory block.
     */
    [[nodiscard]] void* allocate(size_t bytes, size_t alignment = CACHE_LINE_SIZE);

    /**
     * @brief Construct an object of type T within the arena.
     */
    template <typename T, typename... Args>
    [[nodiscard]] T* allocate_object(Args&&... args) {
        void* mem = allocate(sizeof(T), alignof(T));
        return new (mem) T(std::forward<Args>(args)...);
    }

    /**
     * @brief Allocate a contiguous typed array of count elements.
     */
    template <typename T>
    [[nodiscard]] T* allocate_array(size_t count) {
        if (count == 0) return nullptr;
        void* mem = allocate(sizeof(T) * count, alignof(T));
        if constexpr (!std::is_trivially_default_constructible_v<T>) {
            T* ptr = static_cast<T*>(mem);
            for (size_t i = 0; i < count; ++i) {
                new (&ptr[i]) T();
            }
        }
        return static_cast<T*>(mem);
    }

    /**
     * @brief Reset the arena, reclaiming all allocated memory for reuse.
     * Does NOT call destructors for objects allocated in the arena (intended for PODs and trivially destructible types).
     */
    void reset() noexcept;

    /**
     * @brief Total memory allocated from OS in bytes.
     */
    [[nodiscard]] size_t bytes_allocated() const noexcept { return total_allocated_; }

    /**
     * @brief Total active payload bytes utilized.
     */
    [[nodiscard]] size_t bytes_used() const noexcept { return total_used_; }

    /**
     * @brief Number of memory chunks currently managed.
     */
    [[nodiscard]] size_t chunk_count() const noexcept { return chunks_.size(); }

private:
    struct Chunk {
        uint8_t* data = nullptr;
        size_t capacity = 0;
        size_t used = 0;
    };

    void allocate_new_chunk(size_t min_capacity);

    size_t default_chunk_size_;
    size_t total_allocated_{0};
    size_t total_used_{0};
    std::vector<Chunk> chunks_;
    size_t current_chunk_idx_{0};
};

} // namespace vortex
