#include "vortex/vortex.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#define VORTEX_CHECK(cond)                                                               \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                        \
                      << " assertion failed: " #cond << std::endl;                       \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

std::filesystem::path make_temp_path(const std::string& name) {
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day10_tests";
    std::filesystem::create_directories(dir);
    return dir / name;
}

std::shared_ptr<const vortex::CachedBlock> make_sized_block(size_t bytes, char fill) {
    return vortex::CachedBlock::create_raw(std::string(bytes, fill));
}

} // namespace

void test_lru_eviction_and_recency() {
    std::cout << "[TEST] Running test_lru_eviction_and_recency..." << std::endl;

    vortex::BlockCacheOptions opts;
    opts.capacity_bytes = 300;
    opts.num_shards = 1;
    opts.policy = vortex::EvictionPolicy::LRU;

    vortex::BlockCache cache(opts);
    VORTEX_CHECK(cache.num_shards() == 1);
    VORTEX_CHECK(cache.policy() == vortex::EvictionPolicy::LRU);

    const vortex::BlockCacheKey k1{1, 100};
    const vortex::BlockCacheKey k2{1, 200};
    const vortex::BlockCacheKey k3{1, 300};
    const vortex::BlockCacheKey k4{1, 400};

    VORTEX_CHECK(cache.insert(k1, make_sized_block(100, 'A')));
    VORTEX_CHECK(cache.insert(k2, make_sized_block(100, 'B')));
    VORTEX_CHECK(cache.insert(k3, make_sized_block(100, 'C')));
    VORTEX_CHECK(cache.usage_bytes() == 300);

    // Hold a pinned reference to k2 before it gets evicted
    auto pinned_k2 = cache.get(k2);
    VORTEX_CHECK(pinned_k2 != nullptr && pinned_k2->data() == std::string(100, 'B'));

    // Touch k1 and k3 so k2 becomes the LRU victim: order [k3 (MRU), k1, k2 (LRU)]
    VORTEX_CHECK(cache.get(k1) != nullptr);
    VORTEX_CHECK(cache.get(k3) != nullptr);

    // Insert k4 (100B) -> must evict k2
    VORTEX_CHECK(cache.insert(k4, make_sized_block(100, 'D')));
    VORTEX_CHECK(!cache.contains(k2));
    VORTEX_CHECK(cache.contains(k1));
    VORTEX_CHECK(cache.contains(k3));
    VORTEX_CHECK(cache.contains(k4));
    VORTEX_CHECK(cache.usage_bytes() == 300);

    // Pinned handle to evicted block must remain completely valid
    VORTEX_CHECK(pinned_k2->size_bytes() == 100);
    VORTEX_CHECK(pinned_k2->data()[0] == 'B');

    // Overwrite k1 with a larger 200B payload -> must evict LRU (k3) to stay within 300B
    VORTEX_CHECK(cache.insert(k1, make_sized_block(200, 'Z')));
    VORTEX_CHECK(cache.usage_bytes() <= 300);
    VORTEX_CHECK(cache.contains(k1));
    VORTEX_CHECK(cache.contains(k4));
    VORTEX_CHECK(!cache.contains(k3));

    auto updated_k1 = cache.get(k1);
    VORTEX_CHECK(updated_k1 != nullptr && updated_k1->size_bytes() == 200 &&
                 updated_k1->data()[0] == 'Z');

    const auto st = cache.stats();
    VORTEX_CHECK(st.hits == 4);
    VORTEX_CHECK(st.misses == 0);
    VORTEX_CHECK(st.evictions == 2);
    VORTEX_CHECK(st.entry_count == 2);
    VORTEX_CHECK(st.usage_bytes == 300);
}

void test_twoq_scan_resistance_and_ghost_promotion() {
    std::cout << "[TEST] Running test_twoq_scan_resistance_and_ghost_promotion..." << std::endl;

    vortex::BlockCacheOptions opts;
    opts.capacity_bytes = 1000;
    opts.num_shards = 1;
    opts.policy = vortex::EvictionPolicy::TwoQ;
    opts.probation_ratio = 0.30; // A1in target = 300B, Am protected = 700B
    opts.ghost_ratio = 0.50;     // A1out ghost history = 500B

    vortex::BlockCache cache(opts);
    const uint64_t tid = cache.new_id();

    // 1. Insert 5 hot blocks (500B total) and access them once to promote A1in -> Am
    for (uint64_t i = 0; i < 5; ++i) {
        const vortex::BlockCacheKey key{tid, i * 4096};
        VORTEX_CHECK(cache.insert(key, make_sized_block(100, static_cast<char>('A' + i))));
        auto hit = cache.get(key);
        VORTEX_CHECK(hit != nullptr);
    }

    auto st_before_scan = cache.stats();
    VORTEX_CHECK(st_before_scan.probation_hits == 5);
    VORTEX_CHECK(st_before_scan.promotions == 5);

    // 2. Simulate a 100-block cold sequential scan (each block inserted once, never re-read)
    for (uint64_t s = 100; s < 200; ++s) {
        const vortex::BlockCacheKey scan_key{tid, s * 4096};
        VORTEX_CHECK(cache.insert(scan_key, make_sized_block(100, 'S')));
        VORTEX_CHECK(cache.usage_bytes() <= opts.capacity_bytes);
    }

    // 3. All 5 hot blocks in Am must survive the entire 100-block sequential scan
    for (uint64_t i = 0; i < 5; ++i) {
        const vortex::BlockCacheKey key{tid, i * 4096};
        auto hit = cache.get(key);
        VORTEX_CHECK(hit != nullptr);
        VORTEX_CHECK(hit->data()[0] == static_cast<char>('A' + i));
    }

    auto st_after_scan = cache.stats();
    VORTEX_CHECK(st_after_scan.protected_hits >= 5);
    VORTEX_CHECK(st_after_scan.ghost_count > 0);
    VORTEX_CHECK(st_after_scan.evictions >= 90);

    // 4. Test A1out ghost-hit promotion:
    // Insert G1 into A1in, push 6 cold blocks so G1 evicts from A1in into A1out ghost list
    const vortex::BlockCacheKey ghost_key{tid, 999999};
    VORTEX_CHECK(cache.insert(ghost_key, make_sized_block(100, 'G')));
    for (uint64_t c = 500; c < 506; ++c) {
        VORTEX_CHECK(cache.insert({tid, c * 4096}, make_sized_block(100, 'C')));
    }
    VORTEX_CHECK(!cache.contains(ghost_key));

    // Re-insert ghost_key -> must match A1out ghost history and promote directly into Am!
    const uint64_t ghosts_before = cache.stats().ghost_hits;
    VORTEX_CHECK(cache.insert(ghost_key, make_sized_block(100, 'G')));
    VORTEX_CHECK(cache.stats().ghost_hits == ghosts_before + 1);

    // Follow with another 30-block cold scan -> ghost_key must remain resident in Am
    for (uint64_t c = 600; c < 630; ++c) {
        VORTEX_CHECK(cache.insert({tid, c * 4096}, make_sized_block(100, 'X')));
    }
    auto ghost_survived = cache.get(ghost_key);
    VORTEX_CHECK(ghost_survived != nullptr && ghost_survived->data()[0] == 'G');
}

void test_memory_budget_and_management() {
    std::cout << "[TEST] Running test_memory_budget_and_management..." << std::endl;

    // 1. Disabled cache (capacity == 0)
    {
        vortex::BlockCacheOptions zero_opts;
        zero_opts.capacity_bytes = 0;
        zero_opts.num_shards = 4;
        vortex::BlockCache disabled(zero_opts);
        VORTEX_CHECK(!disabled.insert({1, 0}, make_sized_block(64, 'x')));
        VORTEX_CHECK(disabled.get({1, 0}) == nullptr);
        const auto st = disabled.stats();
        VORTEX_CHECK(st.usage_bytes == 0);
        VORTEX_CHECK(st.misses == 1);
        VORTEX_CHECK(st.oversized_rejections == 1);
    }

    // 2. Non-power-of-2 shard rounding & oversized rejection with stale invalidation
    {
        vortex::BlockCacheOptions opts;
        opts.capacity_bytes = 1000;
        opts.num_shards = 7; // Rounds up to 8 shards (125B each)
        opts.policy = vortex::EvictionPolicy::TwoQ;
        vortex::BlockCache cache(opts);
        VORTEX_CHECK(cache.num_shards() == 8);
        VORTEX_CHECK(cache.capacity_bytes() == 1000);

        const vortex::BlockCacheKey k{1, 0};
        VORTEX_CHECK(cache.insert(k, make_sized_block(100, 'A')));
        VORTEX_CHECK(cache.contains(k));

        // Null block rejected
        VORTEX_CHECK(!cache.insert({1, 4096}, nullptr));

        // Oversized update (> 125B shard cap) must fail AND remove stale old entry for k
        VORTEX_CHECK(!cache.insert(k, make_sized_block(200, 'B')));
        VORTEX_CHECK(!cache.contains(k));
        VORTEX_CHECK(cache.usage_bytes() == 0);
        VORTEX_CHECK(cache.stats().oversized_rejections == 1);
    }

    // 3. Multi-table eviction, erase, clear, and reset_stats
    {
        vortex::BlockCacheOptions opts;
        opts.capacity_bytes = 4096; // 512B per shard across 8 shards -> zero accidental evictions
        opts.num_shards = 8;
        opts.policy = vortex::EvictionPolicy::TwoQ;
        vortex::BlockCache cache(opts);

        const uint64_t t1 = cache.new_id();
        const uint64_t t2 = cache.new_id();
        VORTEX_CHECK(t1 != t2);
        for (uint64_t i = 0; i < 6; ++i) {
            VORTEX_CHECK(cache.insert({t1, i * 4096}, make_sized_block(32, '1')));
            VORTEX_CHECK(cache.insert({t2, i * 4096}, make_sized_block(32, '2')));
        }
        VORTEX_CHECK(cache.erase({t1, 0}));
        VORTEX_CHECK(!cache.erase({t1, 0}));

        const size_t evicted_t1 = cache.evict_table(t1);
        VORTEX_CHECK(evicted_t1 == 5);
        for (uint64_t i = 0; i < 6; ++i) {
            VORTEX_CHECK(!cache.contains({t1, i * 4096}));
            VORTEX_CHECK(cache.contains({t2, i * 4096}));
        }

        cache.clear();
        VORTEX_CHECK(cache.usage_bytes() == 0);
        VORTEX_CHECK(cache.stats().entry_count == 0);

        cache.reset_stats();
        const auto reset = cache.stats();
        VORTEX_CHECK(reset.hits == 0 && reset.misses == 0 && reset.insertions == 0 &&
                     reset.evictions == 0 && reset.oversized_rejections == 0);
    }
}

void test_sstable_reader_block_cache_integration() {
    std::cout << "[TEST] Running test_sstable_reader_block_cache_integration..." << std::endl;

    const auto path_a = make_temp_path("cached_table_a.sst");
    const auto path_b = make_temp_path("cached_table_b.sst");
    std::filesystem::remove(path_a);
    std::filesystem::remove(path_b);

    vortex::BlockCacheOptions cache_opts;
    cache_opts.capacity_bytes = 256ULL * 1024ULL;
    cache_opts.num_shards = 16;
    cache_opts.policy = vortex::EvictionPolicy::TwoQ;
    auto cache = std::make_shared<vortex::BlockCache>(cache_opts);

    vortex::SSTableOptions opts;
    opts.block_size = 256;
    opts.index_block_size = 256;
    opts.block_restart_interval = 4;
    opts.enable_two_level_index = true;
    opts.enable_bloom_filter = true;
    opts.block_cache = cache;
    opts.cache_index_blocks = true;

    auto build_table = [&](const std::filesystem::path& p, uint64_t series_base,
                           const std::string& prefix) {
        vortex::SSTableBuilder builder(p, opts);
        VORTEX_CHECK(builder.open().ok());
        for (uint64_t sid = series_base; sid < series_base + 4; ++sid) {
            for (uint64_t ts = 0; ts < 60; ++ts) {
                const vortex::MemTableKey key(sid, ts * 10, sid * 1000 + ts);
                const std::string val = prefix + "_" + std::to_string(sid) + "_" + std::to_string(ts);
                VORTEX_CHECK(builder.add(key, val).ok());
            }
        }
        VORTEX_CHECK(builder.finish().ok());
        VORTEX_CHECK(builder.metadata().data_block_count > 4);
        VORTEX_CHECK(builder.metadata().index_partition_count > 1);
    };

    build_table(path_a, 1, "alpha");
    build_table(path_b, 100, "beta");

    std::unique_ptr<vortex::SSTableReader> reader_a;
    std::unique_ptr<vortex::SSTableReader> reader_b;
    VORTEX_CHECK(vortex::SSTableReader::open(path_a, reader_a, opts).ok());
    VORTEX_CHECK(vortex::SSTableReader::open(path_b, reader_b, opts).ok());
    VORTEX_CHECK(reader_a->cache_id() != 0);
    VORTEX_CHECK(reader_b->cache_id() != 0);
    VORTEX_CHECK(reader_a->cache_id() != reader_b->cache_id());

    // Cold pass: populates shared BlockCache with Level-2 sub-index and data blocks
    for (uint64_t sid = 1; sid < 5; ++sid) {
        for (uint64_t ts = 0; ts < 60; ts += 5) {
            std::string val;
            VORTEX_CHECK(reader_a->get(sid, ts * 10, val).ok());
            VORTEX_CHECK(val == ("alpha_" + std::to_string(sid) + "_" + std::to_string(ts)));
        }
    }
    for (uint64_t sid = 100; sid < 104; ++sid) {
        for (uint64_t ts = 0; ts < 60; ts += 5) {
            std::string val;
            VORTEX_CHECK(reader_b->get(sid, ts * 10, val).ok());
            VORTEX_CHECK(val == ("beta_" + std::to_string(sid) + "_" + std::to_string(ts)));
        }
    }

    const auto after_cold = cache->stats();
    VORTEX_CHECK(after_cold.misses > 0);
    VORTEX_CHECK(after_cold.insertions > 0);
    VORTEX_CHECK(after_cold.usage_bytes > 0);
    VORTEX_CHECK(after_cold.usage_bytes <= after_cold.capacity_bytes);

    // Warm pass: every lookup must hit BlockCache with ZERO new misses
    for (uint64_t sid = 1; sid < 5; ++sid) {
        for (uint64_t ts = 0; ts < 60; ts += 5) {
            std::string val;
            VORTEX_CHECK(reader_a->get(sid, ts * 10, val).ok());
            VORTEX_CHECK(val == ("alpha_" + std::to_string(sid) + "_" + std::to_string(ts)));
        }
    }
    for (uint64_t sid = 100; sid < 104; ++sid) {
        for (uint64_t ts = 0; ts < 60; ts += 5) {
            std::string val;
            VORTEX_CHECK(reader_b->get(sid, ts * 10, val).ok());
            VORTEX_CHECK(val == ("beta_" + std::to_string(sid) + "_" + std::to_string(ts)));
        }
    }

    const auto after_warm = cache->stats();
    VORTEX_CHECK(after_warm.misses == after_cold.misses);
    VORTEX_CHECK(after_warm.hits > after_cold.hits);
    VORTEX_CHECK(after_warm.hit_rate() > 0.5);

    // Bloom-pruned negative lookups should not trigger cache misses
    const uint64_t misses_before_neg = after_warm.misses;
    for (uint64_t i = 0; i < 100; ++i) {
        std::string val;
        VORTEX_CHECK(reader_a->get(9000 + i, 12345, val).code() == vortex::StatusCode::NotFound);
    }
    VORTEX_CHECK(reader_a->bloom_pruned_lookups() >= 95);
    VORTEX_CHECK(cache->stats().misses <= misses_before_neg + 10);

    // Evicting table A's blocks leaves table B's cached blocks intact
    const size_t evicted_a = cache->evict_table(reader_a->cache_id());
    VORTEX_CHECK(evicted_a > 0);
    VORTEX_CHECK(cache->stats().entry_count > 0);

    const uint64_t b_misses_before = cache->stats().misses;
    std::string val_b;
    VORTEX_CHECK(reader_b->get(100, 0, val_b).ok());
    VORTEX_CHECK(val_b == "beta_100_0");
    VORTEX_CHECK(cache->stats().misses == b_misses_before);

    // Full iterator scan through cached SSTable A still succeeds after eviction + refill
    auto it = reader_a->new_iterator();
    it.seek_to_first();
    size_t scanned = 0;
    while (it.valid()) {
        ++scanned;
        it.next();
    }
    VORTEX_CHECK(it.status().ok());
    VORTEX_CHECK(scanned == 240);

    reader_a.reset();
    reader_b.reset();
    std::filesystem::remove(path_a);
    std::filesystem::remove(path_b);
}

void test_concurrent_striped_stress() {
    std::cout << "[TEST] Running test_concurrent_striped_stress..." << std::endl;

    constexpr size_t kBudgetBytes = 64ULL * 1024ULL; // 4 KiB per shard across 16 shards
    vortex::BlockCacheOptions opts;
    opts.capacity_bytes = kBudgetBytes;
    opts.num_shards = 16;
    opts.policy = vortex::EvictionPolicy::TwoQ;

    vortex::BlockCache cache(opts);
    constexpr int kThreads = 8;
    constexpr int kOpsPerThread = 2500;
    std::atomic<uint64_t> total_gets{0};

    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(t + 1) * 0xBF58476D1CE4E5B9ULL;
            auto next_rand = [&]() -> uint64_t {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                return rng * 0x2545F4914F6CDD1DULL;
            };

            for (int op = 0; op < kOpsPerThread; ++op) {
                const uint64_t r = next_rand();
                const uint64_t table_id = (r % 4) + 1;
                // 60% hot key range [0..63], 40% cold scan range [64..1023]
                const uint64_t block_idx = ((r >> 8) % 10 < 6) ? ((r >> 16) % 64) : (64 + ((r >> 16) % 960));
                const vortex::BlockCacheKey key{table_id, block_idx * 4096};
                const char tag = static_cast<char>('A' + ((table_id + block_idx) % 26));

                const uint64_t action = (r >> 32) % 100;
                if (action < 65) {
                    auto hit = cache.get(key);
                    total_gets.fetch_add(1, std::memory_order_relaxed);
                    if (hit != nullptr) {
                        VORTEX_CHECK(hit->size_bytes() == 256);
                        VORTEX_CHECK(hit->data()[0] == tag);
                        VORTEX_CHECK(hit->data()[255] == tag);
                    } else {
                        cache.insert(key, make_sized_block(256, tag));
                    }
                } else if (action < 90) {
                    cache.insert(key, make_sized_block(256, tag));
                } else if (action < 97) {
                    (void)cache.contains(key);
                    cache.erase(key);
                } else {
                    const auto snap = cache.stats();
                    VORTEX_CHECK(snap.usage_bytes <= snap.capacity_bytes);
                }
            }
        });
    }

    for (auto& w : workers) {
        w.join();
    }

    const auto final_stats = cache.stats();
    std::cout << "       Concurrent 2Q stress (" << kThreads << " threads): hits=" << final_stats.hits
              << ", misses=" << final_stats.misses
              << ", hit_rate=" << (final_stats.hit_rate() * 100.0) << "%"
              << ", evictions=" << final_stats.evictions
              << ", usage=" << final_stats.usage_bytes << "/" << final_stats.capacity_bytes << "B"
              << std::endl;

    VORTEX_CHECK(final_stats.usage_bytes <= final_stats.capacity_bytes);
    VORTEX_CHECK(final_stats.hits + final_stats.misses == total_gets.load());
    VORTEX_CHECK(final_stats.hits > 0);
    VORTEX_CHECK(final_stats.evictions > 0);
}

int main() {
    test_lru_eviction_and_recency();
    test_twoq_scan_resistance_and_ghost_promotion();
    test_memory_budget_and_management();
    test_sstable_reader_block_cache_integration();
    test_concurrent_striped_stress();

    std::cout << "[PASS] All SSTable Block Cache (LRU / 2Q) unit tests passed!" << std::endl;
    return 0;
}
