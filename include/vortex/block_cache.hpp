#pragma once

#include "sstable.hpp"
#include "types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

/**
 * @brief Eviction policy supported by BlockCache.
 */
enum class EvictionPolicy : uint8_t {
    LRU = 0,  ///< Classic per-shard Least Recently Used eviction.
    TwoQ = 1  ///< Scan-resistant 2Q (A1in probation FIFO + Am protected LRU + A1out ghost queue).
};

/**
 * @brief Composite key uniquely identifying a block across open SSTable readers.
 */
struct BlockCacheKey {
    uint64_t table_id{0};
    uint64_t block_offset{0};

    [[nodiscard]] bool operator==(const BlockCacheKey& other) const noexcept {
        return table_id == other.table_id && block_offset == other.block_offset;
    }
};

/**
 * @brief 64-bit avalanche hash functor for BlockCacheKey (MurmurHash3 fmix64 finalizer).
 */
struct BlockCacheKeyHash {
    [[nodiscard]] static uint64_t hash64(const BlockCacheKey& key) noexcept {
        uint64_t h = key.table_id * 0x9E3779B97F4A7C15ULL;
        h ^= key.block_offset + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= h >> 33;
        h *= 0xC4CEB9FE1A85EC53ULL;
        h ^= h >> 33;
        return h;
    }

    [[nodiscard]] size_t operator()(const BlockCacheKey& key) const noexcept {
        return static_cast<size_t>(hash64(key));
    }
};

/**
 * @brief Immutable, reference-counted cached block payload and pre-parsed BlockReader.
 *
 * Non-copyable and non-movable so that `reader`'s internal pointer into `payload`
 * stays valid for the entire lifetime of any `std::shared_ptr<const CachedBlock>` handle,
 * even if the block is concurrently evicted from the cache.
 */
struct CachedBlock {
    std::string payload;     ///< Immutable verified block payload bytes.
    BlockReader reader;      ///< Pre-initialized BlockReader pointing into `payload`.
    bool has_reader{false};  ///< True when `reader` has been initialized over `payload`.

    CachedBlock() = default;
    CachedBlock(const CachedBlock&) = delete;
    CachedBlock& operator=(const CachedBlock&) = delete;
    CachedBlock(CachedBlock&&) = delete;
    CachedBlock& operator=(CachedBlock&&) = delete;

    [[nodiscard]] size_t size_bytes() const noexcept { return payload.size(); }
    [[nodiscard]] std::string_view data() const noexcept { return payload; }

    /**
     * @brief Create a raw cached block without parsing SSTable block structure.
     */
    [[nodiscard]] static std::shared_ptr<const CachedBlock> create_raw(std::string bytes);

    /**
     * @brief Create a cached SSTable block and initialize its BlockReader in-place.
     */
    [[nodiscard]] static Status create_block(std::string bytes,
                                             std::shared_ptr<const CachedBlock>& out_block) noexcept;
};

/**
 * @brief Configuration parameters for BlockCache.
 */
struct BlockCacheOptions {
    size_t capacity_bytes{64ULL * 1024ULL * 1024ULL}; ///< Total memory budget across all shards (bytes).
    size_t num_shards{16};                            ///< Stripe count (rounded up to power of 2, [1..256]).
    EvictionPolicy policy{EvictionPolicy::TwoQ};      ///< Eviction policy (LRU or scan-resistant 2Q).
    double probation_ratio{0.25};                     ///< Fraction of shard capacity for 2Q A1in ([0.05..0.75]).
    double ghost_ratio{0.50};                         ///< 2Q A1out ghost logical budget multiplier ([0.0..2.0]).
};

/**
 * @brief Aggregated telemetry snapshot for BlockCache.
 */
struct BlockCacheStats {
    uint64_t hits{0};                 ///< Total cache hits across all shards.
    uint64_t misses{0};               ///< Total cache misses across all shards.
    uint64_t probation_hits{0};       ///< Hits served from 2Q A1in probation queue.
    uint64_t protected_hits{0};       ///< Hits served from Am main LRU queue.
    uint64_t ghost_hits{0};           ///< Re-insertions matched in 2Q A1out ghost history.
    uint64_t insertions{0};           ///< Successful cache insertions / updates.
    uint64_t evictions{0};            ///< Resident entries evicted due to memory budget.
    uint64_t promotions{0};           ///< Entries promoted from A1in/A1out into Am.
    uint64_t oversized_rejections{0}; ///< Insertions rejected for exceeding shard budget.

    size_t capacity_bytes{0};         ///< Configured total memory budget.
    size_t usage_bytes{0};            ///< Current resident bytes across all shards.
    size_t entry_count{0};            ///< Current resident entry count across all shards.
    size_t ghost_count{0};            ///< Current 2Q A1out ghost entry count across all shards.
    size_t num_shards{0};             ///< Active lock-striping shard count.

    [[nodiscard]] double hit_rate() const noexcept {
        const uint64_t total = hits + misses;
        return total == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
    }

    [[nodiscard]] double miss_rate() const noexcept {
        const uint64_t total = hits + misses;
        return total == 0 ? 0.0 : static_cast<double>(misses) / static_cast<double>(total);
    }
};

/**
 * @brief High-performance, thread-safe, lock-striped SSTable Block Cache (LRU / 2Q).
 *
 * Uses power-of-two sharding with 64-byte cache-line alignment per shard to eliminate
 * lock contention and false sharing under concurrent readers/writers. Enforces a strict
 * global memory budget (`usage_bytes <= capacity_bytes`) and tracks detailed hit/miss/eviction
 * telemetry counters per shard.
 */
class BlockCache {
public:
    explicit BlockCache(BlockCacheOptions options = {});
    ~BlockCache();

    BlockCache(const BlockCache&) = delete;
    BlockCache& operator=(const BlockCache&) = delete;
    BlockCache(BlockCache&&) = delete;
    BlockCache& operator=(BlockCache&&) = delete;

    /**
     * @brief Allocate a globally unique non-zero table ID for namespacing cache keys.
     */
    [[nodiscard]] uint64_t new_id() noexcept {
        return next_id_.fetch_add(1, std::memory_order_relaxed);
    }

    /**
     * @brief Look up a cached block by key.
     *
     * On hit, updates LRU/2Q recency (promoting A1in hits into Am in 2Q mode) and returns
     * a pinned handle. On miss, increments miss telemetry and returns nullptr.
     */
    [[nodiscard]] std::shared_ptr<const CachedBlock> get(const BlockCacheKey& key);

    /**
     * @brief Insert or update a block in the cache, enforcing the shard memory budget.
     *
     * @param key Block cache key.
     * @param block Non-null immutable cached block.
     * @param charge_bytes Optional explicit byte charge (0 = max(1, block->size_bytes())).
     * @return true if stored in the cache; false if block is null or exceeds shard budget.
     */
    bool insert(const BlockCacheKey& key,
                std::shared_ptr<const CachedBlock> block,
                size_t charge_bytes = 0);

    /**
     * @brief Check whether a key is currently resident without mutating recency or stats.
     */
    [[nodiscard]] bool contains(const BlockCacheKey& key) const;

    /**
     * @brief Remove a single key from resident and ghost state.
     * @return true if a resident entry was removed.
     */
    bool erase(const BlockCacheKey& key);

    /**
     * @brief Evict all resident and ghost entries belonging to a specific table_id.
     * @return Number of resident entries removed.
     */
    size_t evict_table(uint64_t table_id);

    /**
     * @brief Remove all resident and ghost entries across all shards.
     */
    void clear();

    /**
     * @brief Reset cumulative hit/miss/eviction telemetry counters across all shards.
     */
    void reset_stats();

    /**
     * @brief Collect an aggregated telemetry snapshot across all shards.
     */
    [[nodiscard]] BlockCacheStats stats() const;

    [[nodiscard]] size_t capacity_bytes() const noexcept { return capacity_bytes_; }
    [[nodiscard]] size_t usage_bytes() const;
    [[nodiscard]] size_t num_shards() const noexcept { return shards_.size(); }
    [[nodiscard]] EvictionPolicy policy() const noexcept { return policy_; }

private:
    struct Shard;

    [[nodiscard]] Shard& shard_for(const BlockCacheKey& key) const noexcept;

    size_t capacity_bytes_{0};
    size_t shard_mask_{0};
    EvictionPolicy policy_{EvictionPolicy::TwoQ};
    std::atomic<uint64_t> next_id_{1};
    std::vector<std::unique_ptr<Shard>> shards_;
};

} // namespace vortex
