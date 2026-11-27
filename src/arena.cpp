#include "vortex/arena.hpp"
#include <algorithm>
#include <cassert>
#include <cstdlib>

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h>
#define VORTEX_ALIGNED_ALLOC(alignment, size) _aligned_malloc(size, alignment)
#define VORTEX_ALIGNED_FREE(ptr) _aligned_free(ptr)
#else
#include <stdlib.h>
static inline void* vortex_posix_aligned_alloc(size_t alignment, size_t size) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return nullptr;
    }
    return ptr;
}
#define VORTEX_ALIGNED_ALLOC(alignment, size) vortex_posix_aligned_alloc(alignment, size)
#define VORTEX_ALIGNED_FREE(ptr) free(ptr)
#endif

namespace vortex {

namespace {

inline bool is_power_of_two(size_t n) noexcept {
    return n > 0 && (n & (n - 1)) == 0;
}

inline uintptr_t align_up(uintptr_t ptr, size_t alignment) noexcept {
    return (ptr + alignment - 1) & ~(static_cast<uintptr_t>(alignment) - 1);
}

} // anonymous namespace

ArenaAllocator::ArenaAllocator(size_t chunk_size)
    : default_chunk_size_(chunk_size > 0 ? chunk_size : DEFAULT_ARENA_CHUNK_SIZE) {
    allocate_new_chunk(default_chunk_size_);
}

ArenaAllocator::~ArenaAllocator() {
    for (auto& chunk : chunks_) {
        if (chunk.data) {
            VORTEX_ALIGNED_FREE(chunk.data);
            chunk.data = nullptr;
        }
    }
    chunks_.clear();
    total_allocated_ = 0;
    total_used_ = 0;
}

ArenaAllocator::ArenaAllocator(ArenaAllocator&& other) noexcept
    : default_chunk_size_(other.default_chunk_size_),
      total_allocated_(other.total_allocated_),
      total_used_(other.total_used_),
      chunks_(std::move(other.chunks_)),
      current_chunk_idx_(other.current_chunk_idx_) {
    other.total_allocated_ = 0;
    other.total_used_ = 0;
    other.current_chunk_idx_ = 0;
}

ArenaAllocator& ArenaAllocator::operator=(ArenaAllocator&& other) noexcept {
    if (this != &other) {
        // Free existing memory
        for (auto& chunk : chunks_) {
            if (chunk.data) {
                VORTEX_ALIGNED_FREE(chunk.data);
            }
        }
        chunks_.clear();

        default_chunk_size_ = other.default_chunk_size_;
        total_allocated_ = other.total_allocated_;
        total_used_ = other.total_used_;
        chunks_ = std::move(other.chunks_);
        current_chunk_idx_ = other.current_chunk_idx_;

        other.total_allocated_ = 0;
        other.total_used_ = 0;
        other.current_chunk_idx_ = 0;
    }
    return *this;
}

void ArenaAllocator::allocate_new_chunk(size_t min_capacity) {
    size_t capacity = std::max(default_chunk_size_, min_capacity);
    // Align capacity up to cache line multiple
    capacity = static_cast<size_t>(align_up(capacity, CACHE_LINE_SIZE));

    void* raw = VORTEX_ALIGNED_ALLOC(CACHE_LINE_SIZE, capacity);
    if (!raw) {
        throw std::bad_alloc();
    }

    Chunk new_chunk;
    new_chunk.data = static_cast<uint8_t*>(raw);
    new_chunk.capacity = capacity;
    new_chunk.used = 0;

    chunks_.push_back(new_chunk);
    total_allocated_ += capacity;
    current_chunk_idx_ = chunks_.size() - 1;
}

void* ArenaAllocator::allocate(size_t bytes, size_t alignment) {
    if (bytes == 0) {
        return nullptr;
    }

    if (!is_power_of_two(alignment)) {
        alignment = CACHE_LINE_SIZE;
    }

    Chunk* chunk = &chunks_[current_chunk_idx_];
    uintptr_t current_ptr = reinterpret_cast<uintptr_t>(chunk->data + chunk->used);
    uintptr_t aligned_ptr = align_up(current_ptr, alignment);
    size_t padding = static_cast<size_t>(aligned_ptr - current_ptr);

    if (chunk->used + padding + bytes <= chunk->capacity) {
        chunk->used += padding + bytes;
        total_used_ += padding + bytes;
        return reinterpret_cast<void*>(aligned_ptr);
    }

    // Current chunk doesn't fit. Check next chunks if reusing after reset
    if (current_chunk_idx_ + 1 < chunks_.size()) {
        current_chunk_idx_++;
        chunk = &chunks_[current_chunk_idx_];
        current_ptr = reinterpret_cast<uintptr_t>(chunk->data + chunk->used);
        aligned_ptr = align_up(current_ptr, alignment);
        padding = static_cast<size_t>(aligned_ptr - current_ptr);

        if (chunk->used + padding + bytes <= chunk->capacity) {
            chunk->used += padding + bytes;
            total_used_ += padding + bytes;
            return reinterpret_cast<void*>(aligned_ptr);
        }
    }

    // Need a new chunk
    size_t needed = bytes + alignment;
    allocate_new_chunk(needed);

    chunk = &chunks_[current_chunk_idx_];
    current_ptr = reinterpret_cast<uintptr_t>(chunk->data);
    aligned_ptr = align_up(current_ptr, alignment);
    padding = static_cast<size_t>(aligned_ptr - current_ptr);

    chunk->used = padding + bytes;
    total_used_ += padding + bytes;
    return reinterpret_cast<void*>(aligned_ptr);
}

void ArenaAllocator::reset() noexcept {
    for (auto& chunk : chunks_) {
        chunk.used = 0;
    }
    total_used_ = 0;
    current_chunk_idx_ = 0;
}

} // namespace vortex
