#include "vortex/vortex.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <utility>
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

using GroundTruth = std::map<vortex::UserKey, std::string>;

std::filesystem::path fresh_test_dir(const std::string& subdir) {
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day13_query_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

std::string make_value(uint64_t sid, vortex::Timestamp ts, uint64_t seq, size_t pad = 32) {
    std::string v = "s" + std::to_string(sid) + "_t" + std::to_string(ts) +
                    "_q" + std::to_string(seq) + "_";
    if (v.size() < pad) {
        v.append(pad - v.size(), static_cast<char>('a' + ((sid + ts + seq) % 26)));
    }
    return v;
}

std::shared_ptr<const vortex::SSTableReader> write_and_open_sstable(
    const vortex::SkipListMemTable& table,
    const std::filesystem::path& path,
    vortex::SSTableOptions opts) {
    vortex::SSTableBuilder builder(path, opts);
    VORTEX_CHECK(builder.open().ok());
    VORTEX_CHECK(builder.write_from_memtable(table).ok());
    VORTEX_CHECK(builder.finish().ok());

    std::unique_ptr<vortex::SSTableReader> reader;
    VORTEX_CHECK(vortex::SSTableReader::open(path, reader, opts).ok());
    return std::shared_ptr<const vortex::SSTableReader>(std::move(reader));
}

} // namespace

// ============================================================================
// Test 1: Short-Circuit Retrieval Order Across All 5 Tiers
//   Active MemTable -> Immutable MemTable -> Block Cache -> L0 -> L1+ SSTables
// ============================================================================

void test_short_circuit_retrieval_order() {
    std::cout << "[TEST] Running test_short_circuit_retrieval_order..." << std::endl;

    const auto dir = fresh_test_dir("short_circuit");

    vortex::BlockCacheOptions cache_opts;
    cache_opts.capacity_bytes = 4ULL * 1024ULL * 1024ULL;
    cache_opts.num_shards = 4;
    cache_opts.policy = vortex::EvictionPolicy::TwoQ;
    auto block_cache = std::make_shared<vortex::BlockCache>(cache_opts);

    vortex::CompactionOptions comp_opts;
    comp_opts.data_dir = dir;
    comp_opts.strategy = vortex::CompactionStrategy::Levelled;
    comp_opts.num_levels = 4;
    comp_opts.l0_compaction_trigger = 100; // manual compaction control
    comp_opts.enable_background_compaction = false;
    comp_opts.sstable_options.block_size = 512;
    comp_opts.sstable_options.index_block_size = 512;
    comp_opts.sstable_options.enable_bloom_filter = true;
    comp_opts.sstable_options.block_cache = block_cache;
    comp_opts.sstable_options.cache_index_blocks = true;

    vortex::CompactionEngine compaction(comp_opts);

    // 1. Seed L1 SSTable (seq 1..10) and compact L0 -> L1.
    {
        vortex::SkipListMemTable l1_table;
        for (uint64_t ts = 10; ts <= 100; ts += 10) {
            VORTEX_CHECK(l1_table.put(1, ts, "L1_val_" + std::to_string(ts), ts / 10).ok());
        }
        VORTEX_CHECK(compaction.ingest_memtable(l1_table).ok());
        VORTEX_CHECK(compaction.compact_level(0, nullptr, true).ok());
        VORTEX_CHECK(compaction.level_file_count(0) == 0);
        VORTEX_CHECK(compaction.level_file_count(1) >= 1);
    }

    // 2. Seed L0 SSTable (seq 20..25) overwriting ts=20,30,40 and adding ts=110,120.
    {
        vortex::SkipListMemTable l0_table;
        VORTEX_CHECK(l0_table.put(1, 20, "L0_val_20", 20).ok());
        VORTEX_CHECK(l0_table.put(1, 30, "L0_val_30", 21).ok());
        VORTEX_CHECK(l0_table.put(1, 40, "L0_val_40", 22).ok());
        VORTEX_CHECK(l0_table.put(1, 110, "L0_val_110", 23).ok());
        VORTEX_CHECK(l0_table.put(1, 120, "L0_val_120", 24).ok());
        VORTEX_CHECK(compaction.ingest_memtable(l0_table).ok());
        VORTEX_CHECK(compaction.level_file_count(0) == 1);
    }

    // Clear block cache so cold SSTable reads start with empty cache.
    block_cache->clear();
    block_cache->reset_stats();

    // 3. Seed two standalone Immutable MemTables (imm_new > imm_old) and one Active MemTable.
    auto imm_old = std::make_shared<vortex::SkipListMemTable>();
    VORTEX_CHECK(imm_old->put(1, 30, "IMM_OLD_val_30", 30).ok());
    VORTEX_CHECK(imm_old->put(1, 40, "IMM_OLD_val_40", 31).ok());

    auto imm_new = std::make_shared<vortex::SkipListMemTable>();
    VORTEX_CHECK(imm_new->put(1, 30, "IMM_NEW_val_30", 40).ok()); // shadows imm_old + L0 + L1
    VORTEX_CHECK(imm_new->remove(1, 110, 41).ok());               // tombstone shadowing L0

    auto active = std::make_shared<vortex::SkipListMemTable>();
    VORTEX_CHECK(active->put(1, 20, "ACTIVE_val_20", 50).ok());   // shadows L0 + L1
    VORTEX_CHECK(active->remove(1, 50, 51).ok());                 // tombstone shadowing L1

    vortex::QueryEngineSources sources;
    sources.compaction_engine = &compaction;
    sources.block_cache = block_cache;
    sources.active_memtable = active;
    sources.immutable_memtables = {imm_new, imm_old}; // newest -> oldest

    vortex::QueryEngine qe(std::move(sources));

    std::string val;
    vortex::PointQueryTrace trace{};

    // (a) Active MemTable hit short-circuits BEFORE Immutable & SSTables.
    VORTEX_CHECK(qe.get(1, 20, val, {}, &trace).ok());
    VORTEX_CHECK(val == "ACTIVE_val_20");
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::ActiveMemTable);
    VORTEX_CHECK(trace.found);
    VORTEX_CHECK(!trace.hit_tombstone);
    VORTEX_CHECK(trace.resolved_sequence == 50);
    VORTEX_CHECK(trace.active_memtable_checked == 1);
    VORTEX_CHECK(trace.immutable_memtables_checked == 0);
    VORTEX_CHECK(trace.sstables_searched == 0);

    // (b) Active MemTable tombstone shadows L1 without ever touching Immutable or SSTables.
    vortex::Status st = qe.get(1, 50, val, {}, &trace);
    VORTEX_CHECK(st.code() == vortex::StatusCode::NotFound);
    VORTEX_CHECK(val.empty());
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::ActiveMemTable);
    VORTEX_CHECK(!trace.found);
    VORTEX_CHECK(trace.hit_tombstone);
    VORTEX_CHECK(trace.immutable_memtables_checked == 0);
    VORTEX_CHECK(trace.sstables_searched == 0);

    // (c) Newer Immutable MemTable shadows older Immutable, L0, and L1.
    VORTEX_CHECK(qe.get(1, 30, val, {}, &trace).ok());
    VORTEX_CHECK(val == "IMM_NEW_val_30");
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::ImmutableMemTable);
    VORTEX_CHECK(trace.immutable_memtables_checked == 1);
    VORTEX_CHECK(trace.sstables_searched == 0);

    // (d) Older Immutable MemTable shadows L0 and L1.
    VORTEX_CHECK(qe.get(1, 40, val, {}, &trace).ok());
    VORTEX_CHECK(val == "IMM_OLD_val_40");
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::ImmutableMemTable);
    VORTEX_CHECK(trace.immutable_memtables_checked == 2);
    VORTEX_CHECK(trace.sstables_searched == 0);

    // (e) Immutable MemTable tombstone shadows L0 without touching SSTables.
    st = qe.get(1, 110, val, {}, &trace);
    VORTEX_CHECK(st.code() == vortex::StatusCode::NotFound);
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::ImmutableMemTable);
    VORTEX_CHECK(trace.hit_tombstone);
    VORTEX_CHECK(trace.sstables_searched == 0);

    // (f) Cold L0 SSTable hit populates BlockCache, then warm repeat resolves from BlockCache.
    VORTEX_CHECK(qe.get(1, 120, val, {}, &trace).ok());
    VORTEX_CHECK(val == "L0_val_120");
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::SSTableL0);
    VORTEX_CHECK(trace.resolved_level == 0);
    VORTEX_CHECK(trace.block_cache_misses >= 1);

    VORTEX_CHECK(qe.get(1, 120, val, {}, &trace).ok());
    VORTEX_CHECK(val == "L0_val_120");
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::BlockCache);
    VORTEX_CHECK(trace.block_cache_hits >= 1);
    VORTEX_CHECK(trace.block_cache_misses == 0);

    // (g) Cold L1 SSTable hit with fill_cache=false does NOT populate BlockCache.
    //     ts=10 is strictly below L0's key range [20, 120], so L0 is deterministically range-pruned.
    vortex::ReadOptions no_fill;
    no_fill.fill_cache = false;
    VORTEX_CHECK(qe.get(1, 10, val, no_fill, &trace).ok());
    VORTEX_CHECK(val == "L1_val_10");
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::SSTableLevelled);
    VORTEX_CHECK(trace.resolved_level == 1);
    VORTEX_CHECK(trace.block_cache_misses >= 1);

    // Second read with fill_cache=false still misses cache (proving no cache pollution).
    VORTEX_CHECK(qe.get(1, 10, val, no_fill, &trace).ok());
    VORTEX_CHECK(val == "L1_val_10");
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::SSTableLevelled);
    VORTEX_CHECK(trace.block_cache_misses >= 1);

    // Third read with fill_cache=true populates cache; fourth read even with fill_cache=false hits!
    VORTEX_CHECK(qe.get(1, 10, val, {}, &trace).ok());
    VORTEX_CHECK(val == "L1_val_10");
    VORTEX_CHECK(qe.get(1, 10, val, no_fill, &trace).ok());
    VORTEX_CHECK(val == "L1_val_10");
    VORTEX_CHECK(trace.resolved_from == vortex::ReadSource::BlockCache);
    VORTEX_CHECK(trace.block_cache_hits >= 1);
    VORTEX_CHECK(trace.block_cache_misses == 0);

    // (h) Verify read_source_name and cumulative telemetry.
    VORTEX_CHECK(std::string(vortex::read_source_name(vortex::ReadSource::ActiveMemTable)) ==
                 "ActiveMemTable");
    VORTEX_CHECK(std::string(vortex::read_source_name(vortex::ReadSource::BlockCache)) ==
                 "BlockCache");

    const auto stats = qe.stats();
    VORTEX_CHECK(stats.point_queries == 11);
    VORTEX_CHECK(stats.point_hits == 9);
    VORTEX_CHECK(stats.point_misses == 2);
    VORTEX_CHECK(stats.point_tombstone_hits == 2);
    VORTEX_CHECK(stats.active_memtable_hits == 2);
    VORTEX_CHECK(stats.immutable_memtable_hits == 3);
    VORTEX_CHECK(stats.block_cache_resolved_hits == 2);
    VORTEX_CHECK(stats.sstable_l0_hits == 1);
    VORTEX_CHECK(stats.sstable_levelled_hits == 3);
    VORTEX_CHECK(stats.point_hit_rate() > 0.8);
    VORTEX_CHECK(stats.memtable_short_circuit_rate() > 0.4);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_short_circuit_retrieval_order" << std::endl;
}

// ============================================================================
// Test 2: Levelled L1 Binary Search, Range Pruning, and Bloom Filter Pruning
// ============================================================================

void test_levelled_binary_search_bloom_and_range_pruning() {
    std::cout << "[TEST] Running test_levelled_binary_search_bloom_and_range_pruning..." << std::endl;

    const auto dir = fresh_test_dir("levelled_pruning");

    vortex::CompactionOptions comp_opts;
    comp_opts.data_dir = dir;
    comp_opts.strategy = vortex::CompactionStrategy::Levelled;
    comp_opts.num_levels = 4;
    comp_opts.l0_compaction_trigger = 100;
    comp_opts.l1_max_bytes = 64ULL * 1024ULL * 1024ULL;
    comp_opts.target_file_size_base = 2048; // split L1 into many non-overlapping SSTables
    comp_opts.enable_background_compaction = false;
    comp_opts.sstable_options.block_size = 512;
    comp_opts.sstable_options.enable_bloom_filter = true;
    comp_opts.sstable_options.bloom_false_positive_rate = 0.01;

    vortex::CompactionEngine compaction(comp_opts);

    // Ingest 400 entries on even timestamps (ts = 1000, 1010, ..., 4990) and compact into L1.
    vortex::SkipListMemTable mem;
    for (uint64_t i = 0; i < 400; ++i) {
        const vortex::Timestamp ts = 1000 + i * 10;
        VORTEX_CHECK(mem.put(7, ts, make_value(7, ts, i + 1, 64), i + 1).ok());
    }
    VORTEX_CHECK(compaction.ingest_memtable(mem).ok());
    VORTEX_CHECK(compaction.compact_level(0, nullptr, true).ok());

    const size_t l1_files = compaction.level_file_count(1);
    VORTEX_CHECK(l1_files >= 5);
    std::string inv_err;
    VORTEX_CHECK(compaction.verify_level_invariants(&inv_err));

    vortex::QueryEngine qe(nullptr, &compaction);

    // 1. Positive point lookups binary-search L1 and prune all other (l1_files - 1) tables.
    for (uint64_t i = 0; i < 400; i += 25) {
        const vortex::Timestamp ts = 1000 + i * 10;
        std::string val;
        vortex::PointQueryTrace trace{};
        VORTEX_CHECK(qe.get(7, ts, val, {}, &trace).ok());
        VORTEX_CHECK(val == make_value(7, ts, i + 1, 64));
        VORTEX_CHECK(trace.sstables_range_pruned == l1_files - 1);
        VORTEX_CHECK(trace.sstables_searched == 1);
        VORTEX_CHECK(trace.sstables_bloom_pruned == 0);
    }

    // 2. Out-of-range keys prune 100% of L1 files via binary search with 0 SSTables searched.
    {
        std::string val;
        vortex::PointQueryTrace trace{};
        VORTEX_CHECK(qe.get(7, 50, val, {}, &trace).code() == vortex::StatusCode::NotFound);
        VORTEX_CHECK(trace.sstables_range_pruned == l1_files);
        VORTEX_CHECK(trace.sstables_searched == 0);
        VORTEX_CHECK(trace.sstables_bloom_pruned == 0);

        VORTEX_CHECK(qe.get(7, 999999, val, {}, &trace).code() == vortex::StatusCode::NotFound);
        VORTEX_CHECK(trace.sstables_range_pruned == l1_files);
        VORTEX_CHECK(trace.sstables_searched == 0);
    }

    // 3. In-range missing keys (odd timestamps between stored keys) are pruned by Bloom filter
    //    (or inter-file range gaps) without loading SSTable data blocks.
    size_t bloom_pruned = 0;
    size_t range_only_pruned = 0;
    size_t total_searched = 0;
    for (uint64_t i = 0; i < 200; ++i) {
        const vortex::Timestamp missing_ts = 1005 + i * 10;
        std::string val;
        vortex::PointQueryTrace trace{};
        VORTEX_CHECK(qe.get(7, missing_ts, val, {}, &trace).code() == vortex::StatusCode::NotFound);
        if (trace.sstables_bloom_pruned > 0) {
            ++bloom_pruned;
        } else if (trace.sstables_searched == 0) {
            ++range_only_pruned;
        }
        total_searched += trace.sstables_searched;
    }
    // With 1% FPR across 200 missing probes, almost all are pruned by Bloom or range bounds.
    VORTEX_CHECK(bloom_pruned >= 150);
    VORTEX_CHECK((bloom_pruned + range_only_pruned) >= 190);
    VORTEX_CHECK(total_searched <= 10);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_levelled_binary_search_bloom_and_range_pruning (l1_files="
              << l1_files << ", bloom_pruned=" << bloom_pruned << "/200)" << std::endl;
}

// ============================================================================
// Test 3: Range Scans — Bounds, Exclusive Edges, Pagination, Pruning & Cache Policy
// ============================================================================

void test_range_scan_bounds_pagination_and_pruning() {
    std::cout << "[TEST] Running test_range_scan_bounds_pagination_and_pruning..." << std::endl;

    const auto dir = fresh_test_dir("range_scans");

    vortex::BlockCacheOptions cache_opts;
    cache_opts.capacity_bytes = 4ULL * 1024ULL * 1024ULL;
    cache_opts.num_shards = 4;
    auto block_cache = std::make_shared<vortex::BlockCache>(cache_opts);

    vortex::CompactionOptions comp_opts;
    comp_opts.data_dir = dir;
    comp_opts.strategy = vortex::CompactionStrategy::Levelled;
    comp_opts.num_levels = 4;
    comp_opts.l0_compaction_trigger = 100;
    comp_opts.target_file_size_base = 2048; // split L1 into multiple SSTables
    comp_opts.enable_background_compaction = false;
    comp_opts.sstable_options.block_size = 512;
    comp_opts.sstable_options.block_cache = block_cache;

    vortex::CompactionEngine compaction(comp_opts);

    GroundTruth truth;
    uint64_t seq = 1;

    // Seed 3 series x 80 timestamps into L1 (split across multiple non-overlapping SSTables).
    {
        vortex::SkipListMemTable base;
        for (uint64_t sid = 1; sid <= 3; ++sid) {
            for (uint64_t ts = 10; ts <= 800; ts += 10) {
                const std::string v = make_value(sid, ts, seq, 48);
                VORTEX_CHECK(base.put(sid, ts, v, seq).ok());
                truth[vortex::UserKey{sid, ts}] = v;
                ++seq;
            }
        }
        VORTEX_CHECK(compaction.ingest_memtable(base).ok());
        VORTEX_CHECK(compaction.compact_level(0, nullptr, true).ok());
        VORTEX_CHECK(compaction.level_file_count(1) >= 4);
    }

    // Seed L0 with overwrites and deletes on series 2.
    {
        vortex::SkipListMemTable l0_mem;
        for (uint64_t ts = 100; ts <= 300; ts += 20) {
            const std::string v = make_value(2, ts, seq, 48);
            VORTEX_CHECK(l0_mem.put(2, ts, v, seq).ok());
            truth[vortex::UserKey{2, ts}] = v;
            ++seq;
        }
        for (uint64_t ts = 110; ts <= 290; ts += 40) {
            VORTEX_CHECK(l0_mem.remove(2, ts, seq).ok());
            truth.erase(vortex::UserKey{2, ts});
            ++seq;
        }
        VORTEX_CHECK(compaction.ingest_memtable(l0_mem).ok());
    }

    // Seed Active MemTable with newest updates + deletes + boundary max-timestamp key.
    auto active = std::make_shared<vortex::SkipListMemTable>();
    {
        const std::string v = make_value(2, 120, seq, 48);
        VORTEX_CHECK(active->put(2, 120, v, seq).ok());
        truth[vortex::UserKey{2, 120}] = v;
        ++seq;

        VORTEX_CHECK(active->remove(2, 140, seq).ok());
        truth.erase(vortex::UserKey{2, 140});
        ++seq;

        // Edge keys at (1, UINT64_MAX) and (2, 0) to verify exclusive-bound rollover math.
        const std::string v_max = make_value(1, std::numeric_limits<uint64_t>::max(), seq, 24);
        VORTEX_CHECK(active->put(1, std::numeric_limits<uint64_t>::max(), v_max, seq).ok());
        truth[vortex::UserKey{1, std::numeric_limits<uint64_t>::max()}] = v_max;
        ++seq;

        const std::string v_zero = make_value(2, 0, seq, 24);
        VORTEX_CHECK(active->put(2, 0, v_zero, seq).ok());
        truth[vortex::UserKey{2, 0}] = v_zero;
        ++seq;
    }

    block_cache->clear();
    block_cache->reset_stats();

    vortex::QueryEngineSources sources;
    sources.compaction_engine = &compaction;
    sources.block_cache = block_cache;
    sources.active_memtable = active;
    vortex::QueryEngine qe(std::move(sources));

    // 1. Full scan_all with fill_cache=false must match ground truth and NOT pollute cache.
    {
        vortex::ScanOptions opts;
        opts.read_options.fill_cache = false;
        std::vector<vortex::QueryResult> rows;
        vortex::ScanTrace trace{};
        VORTEX_CHECK(qe.scan_all(rows, opts, &trace).ok());
        VORTEX_CHECK(rows.size() == truth.size());
        size_t i = 0;
        for (const auto& [k, v] : truth) {
            VORTEX_CHECK(rows[i].key == k);
            VORTEX_CHECK(rows[i].value == v);
            ++i;
        }
        VORTEX_CHECK(block_cache->stats().insertions == 0);
        // L1 files collapse into ONE ConcatenatingLevelIterator:
        // total_merge_sources = 1 (active) + 1 (L0) + 1 (L1 concatenating iterator) = 3!
        VORTEX_CHECK(trace.total_merge_sources == 3);
        VORTEX_CHECK(trace.duplicates_skipped > 0);
        VORTEX_CHECK(trace.tombstones_filtered > 0);
    }

    // 2. Narrow series_id=2 scan prunes L1 SSTables covering series 1 and 3.
    {
        std::vector<vortex::QueryResult> rows;
        vortex::ScanTrace trace{};
        VORTEX_CHECK(qe.scan_series(2, 100, 200, rows, {}, &trace).ok());
        VORTEX_CHECK(trace.levelled_sstables_pruned > 0);

        std::vector<std::pair<vortex::UserKey, std::string>> expected;
        for (const auto& [k, v] : truth) {
            if (k.series_id == 2 && k.timestamp >= 100 && k.timestamp <= 200) {
                expected.emplace_back(k, v);
            }
        }
        VORTEX_CHECK(rows.size() == expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            VORTEX_CHECK(rows[i].key == expected[i].first);
            VORTEX_CHECK(rows[i].value == expected[i].second);
        }
    }

    // 3. Exclusive bounds: (1, UINT64_MAX) exclusive to (2, 20) exclusive -> yields (2, 0), (2, 10).
    {
        vortex::ScanOptions opts;
        opts.start_inclusive = false;
        opts.end_inclusive = false;
        std::vector<vortex::QueryResult> rows;
        VORTEX_CHECK(qe.scan(vortex::UserKey{1, std::numeric_limits<uint64_t>::max()},
                             vortex::UserKey{2, 20}, rows, opts)
                         .ok());
        VORTEX_CHECK(rows.size() == 2);
        VORTEX_CHECK(rows[0].key == vortex::UserKey(2, 0));
        VORTEX_CHECK(rows[1].key == vortex::UserKey(2, 10));
    }

    // 4. Exclusive end rollover: [(1, 800), (2, 0)) -> yields (1, 800) and (1, UINT64_MAX).
    {
        vortex::ScanOptions opts;
        opts.start_inclusive = true;
        opts.end_inclusive = false;
        std::vector<vortex::QueryResult> rows;
        VORTEX_CHECK(qe.scan(vortex::UserKey{1, 800}, vortex::UserKey{2, 0}, rows, opts).ok());
        VORTEX_CHECK(rows.size() == 2);
        VORTEX_CHECK(rows[0].key == vortex::UserKey(1, 800));
        VORTEX_CHECK(rows[1].key == vortex::UserKey(1, std::numeric_limits<uint64_t>::max()));
    }

    // 5. Empty / inverted / degenerate ranges return OK with 0 rows.
    {
        std::vector<vortex::QueryResult> rows;
        VORTEX_CHECK(qe.scan(vortex::UserKey{2, 500}, vortex::UserKey{2, 100}, rows).ok());
        VORTEX_CHECK(rows.empty());

        vortex::ScanOptions open_single;
        open_single.start_inclusive = false;
        open_single.end_inclusive = true;
        VORTEX_CHECK(qe.scan(vortex::UserKey{2, 100}, vortex::UserKey{2, 100}, rows, open_single).ok());
        VORTEX_CHECK(rows.empty());

        // Closed single-key range [k, k] returns exact 1 entry.
        VORTEX_CHECK(qe.scan(vortex::UserKey{2, 100}, vortex::UserKey{2, 100}, rows).ok());
        VORTEX_CHECK(rows.size() == 1);
        VORTEX_CHECK(rows[0].key == vortex::UserKey(2, 100));
    }

    // 6. Offset + Limit pagination across series 3 reconstructs exact full series.
    {
        std::vector<vortex::QueryResult> paginated;
        const size_t page_size = 13;
        for (size_t page = 0;; ++page) {
            vortex::ScanOptions opts;
            opts.offset = page * page_size;
            opts.limit = page_size;
            std::vector<vortex::QueryResult> chunk;
            VORTEX_CHECK(qe.scan_series(3, 0, 1000, chunk, opts).ok());
            if (chunk.empty()) {
                break;
            }
            for (auto& r : chunk) {
                paginated.push_back(std::move(r));
            }
            if (chunk.size() < page_size) {
                break;
            }
        }
        VORTEX_CHECK(paginated.size() == 80);
        for (size_t i = 0; i < 80; ++i) {
            VORTEX_CHECK(paginated[i].key == vortex::UserKey(3, (i + 1) * 10));
        }
    }

    // 7. Streaming scan_each early stop halts cleanly at 5 items.
    {
        size_t visited = 0;
        vortex::ScanTrace trace{};
        VORTEX_CHECK(qe.scan_each(
                           vortex::UserKey{1, 0}, vortex::UserKey{1, 1000},
                           [&visited](const vortex::QueryResult&) {
                               ++visited;
                               return visited < 5;
                           },
                           {}, &trace)
                         .ok());
        VORTEX_CHECK(visited == 5);
        VORTEX_CHECK(trace.entries_returned == 5);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_range_scan_bounds_pagination_and_pruning" << std::endl;
}

// ============================================================================
// Test 4: MVCC Snapshot Isolation & Historical Point/Range Reads
// ============================================================================

void test_mvcc_snapshot_isolation_and_historical_reads() {
    std::cout << "[TEST] Running test_mvcc_snapshot_isolation_and_historical_reads..." << std::endl;

    const auto dir = fresh_test_dir("mvcc_snapshots");

    vortex::CompactionOptions comp_opts;
    comp_opts.data_dir = dir;
    comp_opts.strategy = vortex::CompactionStrategy::Levelled;
    comp_opts.num_levels = 4;
    comp_opts.l0_compaction_trigger = 100; // keep L0 SSTables unmerged to test multi-version MVCC
    comp_opts.enable_background_compaction = false;

    vortex::CompactionEngine compaction(comp_opts);

    vortex::FlushCoordinatorOptions fc_opts;
    fc_opts.max_memtable_bytes = 64ULL * 1024ULL * 1024ULL;
    vortex::FlushCoordinator coordinator(fc_opts, compaction.make_flush_callback());

    vortex::QueryEngine qe(&coordinator, &compaction);

    // Wave 1: Put keys ts=10, 20, 30 and flush to L0 #1.
    VORTEX_CHECK(coordinator.put(5, 10, "v1_10").ok());
    VORTEX_CHECK(coordinator.put(5, 20, "v1_20").ok());
    VORTEX_CHECK(coordinator.put(5, 30, "v1_30").ok());
    const uint64_t seq_v1 = coordinator.latest_sequence();
    const vortex::ReadSnapshot snap_v1 =
        qe.capture_snapshot(std::numeric_limits<uint64_t>::max(), /*pin_latest_sequence=*/true);
    VORTEX_CHECK(snap_v1.snapshot_sequence == seq_v1);

    uint64_t fid = 0;
    VORTEX_CHECK(coordinator.freeze_active(&fid).ok());
    VORTEX_CHECK(coordinator.wait_for_flush(fid).ok());

    // Wave 2: Update ts=10, DELETE ts=20, insert ts=40 and flush to L0 #2.
    VORTEX_CHECK(coordinator.put(5, 10, "v2_10").ok());
    VORTEX_CHECK(coordinator.remove(5, 20).ok());
    VORTEX_CHECK(coordinator.put(5, 40, "v2_40").ok());
    const uint64_t seq_v2 = coordinator.latest_sequence();

    VORTEX_CHECK(coordinator.freeze_active(&fid).ok());
    VORTEX_CHECK(coordinator.wait_for_flush(fid).ok());

    // Wave 3 (stays in Active MemTable): Re-insert ts=20, update ts=30, delete ts=40.
    VORTEX_CHECK(coordinator.put(5, 20, "v3_20").ok());
    VORTEX_CHECK(coordinator.put(5, 30, "v3_30").ok());
    VORTEX_CHECK(coordinator.remove(5, 40).ok());
    const uint64_t seq_v3 = coordinator.latest_sequence();
    VORTEX_CHECK(seq_v1 < seq_v2 && seq_v2 < seq_v3);

    std::string val;
    vortex::PointQueryTrace trace{};

    // Point reads at seq_v1: sees v1_10, v1_20 (before Wave 2 delete!), v1_30, and NOT 40.
    vortex::ReadOptions ro_v1;
    ro_v1.snapshot_sequence = seq_v1;
    VORTEX_CHECK(qe.get(5, 10, val, ro_v1, &trace).ok() && val == "v1_10");
    // L0 #2 has min_sequence > seq_v1, so sequence pruning skips it!
    VORTEX_CHECK(trace.sstables_sequence_pruned >= 1);
    VORTEX_CHECK(qe.get(5, 20, val, ro_v1).ok() && val == "v1_20");
    VORTEX_CHECK(qe.get(5, 30, val, ro_v1).ok() && val == "v1_30");
    VORTEX_CHECK(qe.get(5, 40, val, ro_v1).code() == vortex::StatusCode::NotFound);

    // Pinned snap_v1 captured BEFORE Wave 2/3 still reads identical Wave 1 state!
    VORTEX_CHECK(qe.get_with_snapshot(snap_v1, vortex::UserKey{5, 10}, val).ok() && val == "v1_10");
    VORTEX_CHECK(qe.get_with_snapshot(snap_v1, vortex::UserKey{5, 20}, val).ok() && val == "v1_20");

    // Point reads at seq_v2: sees v2_10, ts=20 DELETED (even though Wave 3 re-inserted!), v1_30, v2_40.
    vortex::ReadOptions ro_v2;
    ro_v2.snapshot_sequence = seq_v2;
    VORTEX_CHECK(qe.get(5, 10, val, ro_v2).ok() && val == "v2_10");
    VORTEX_CHECK(qe.get(5, 20, val, ro_v2, &trace).code() == vortex::StatusCode::NotFound);
    VORTEX_CHECK(trace.hit_tombstone);
    VORTEX_CHECK(qe.get(5, 30, val, ro_v2).ok() && val == "v1_30");
    VORTEX_CHECK(qe.get(5, 40, val, ro_v2).ok() && val == "v2_40");

    // Latest reads (seq_v3): sees v2_10, v3_20, v3_30, ts=40 deleted.
    VORTEX_CHECK(qe.get(5, 10, val).ok() && val == "v2_10");
    VORTEX_CHECK(qe.get(5, 20, val).ok() && val == "v3_20");
    VORTEX_CHECK(qe.get(5, 30, val).ok() && val == "v3_30");
    VORTEX_CHECK(qe.get(5, 40, val).code() == vortex::StatusCode::NotFound);

    // Range scans at seq_v1, seq_v2, and latest match exact historical snapshots.
    {
        vortex::ScanOptions so_v1;
        so_v1.read_options.snapshot_sequence = seq_v1;
        std::vector<vortex::QueryResult> rows;
        VORTEX_CHECK(qe.scan_series(5, 0, 100, rows, so_v1).ok());
        VORTEX_CHECK(rows.size() == 3);
        VORTEX_CHECK(rows[0].key.timestamp == 10 && rows[0].value == "v1_10");
        VORTEX_CHECK(rows[1].key.timestamp == 20 && rows[1].value == "v1_20");
        VORTEX_CHECK(rows[2].key.timestamp == 30 && rows[2].value == "v1_30");
    }
    {
        vortex::ScanOptions so_v2;
        so_v2.read_options.snapshot_sequence = seq_v2;
        std::vector<vortex::QueryResult> rows;
        VORTEX_CHECK(qe.scan_series(5, 0, 100, rows, so_v2).ok());
        VORTEX_CHECK(rows.size() == 3);
        VORTEX_CHECK(rows[0].key.timestamp == 10 && rows[0].value == "v2_10");
        VORTEX_CHECK(rows[1].key.timestamp == 30 && rows[1].value == "v1_30");
        VORTEX_CHECK(rows[2].key.timestamp == 40 && rows[2].value == "v2_40");
    }
    {
        std::vector<vortex::QueryResult> rows;
        VORTEX_CHECK(qe.scan_series(5, 0, 100, rows).ok());
        VORTEX_CHECK(rows.size() == 3);
        VORTEX_CHECK(rows[0].key.timestamp == 10 && rows[0].value == "v2_10");
        VORTEX_CHECK(rows[1].key.timestamp == 20 && rows[1].value == "v3_20");
        VORTEX_CHECK(rows[2].key.timestamp == 30 && rows[2].value == "v3_30");
    }

    coordinator.shutdown();
    compaction.shutdown();

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_mvcc_snapshot_isolation_and_historical_reads" << std::endl;
}

// ============================================================================
// Test 5: Size-Tiered Compaction Strategy + MultiGet Batch + Exists + QueryResult
// ============================================================================

void test_size_tiered_and_multi_get_batch() {
    std::cout << "[TEST] Running test_size_tiered_and_multi_get_batch..." << std::endl;

    const auto dir = fresh_test_dir("size_tiered_multiget");

    vortex::CompactionOptions comp_opts;
    comp_opts.data_dir = dir;
    comp_opts.strategy = vortex::CompactionStrategy::SizeTiered;
    comp_opts.num_levels = 4;
    comp_opts.size_tiered_min_threshold = 2;
    comp_opts.enable_background_compaction = false;

    vortex::CompactionEngine compaction(comp_opts);
    GroundTruth truth;
    uint64_t seq = 1;

    // Ingest 4 overlapping tables so SizeTiered compacts into overlapping L1 tiers.
    for (int batch = 0; batch < 4; ++batch) {
        vortex::SkipListMemTable mem;
        for (uint64_t ts = 1; ts <= 30; ++ts) {
            if ((ts + static_cast<uint64_t>(batch)) % 5 == 0) {
                VORTEX_CHECK(mem.remove(9, ts, seq).ok());
                truth.erase(vortex::UserKey{9, ts});
            } else {
                const std::string v = make_value(9, ts, seq, 32);
                VORTEX_CHECK(mem.put(9, ts, v, seq).ok());
                truth[vortex::UserKey{9, ts}] = v;
            }
            ++seq;
        }
        VORTEX_CHECK(compaction.ingest_memtable(mem).ok());
        if (batch == 1) {
            VORTEX_CHECK(compaction.run_one_compaction().ok());
        }
    }

    vortex::QueryEngine qe(nullptr, &compaction);

    // MultiGet batch across present, deleted, and never-written keys.
    std::vector<vortex::UserKey> batch_keys;
    for (uint64_t ts = 1; ts <= 35; ++ts) {
        batch_keys.emplace_back(9, ts);
    }
    std::vector<std::string> values;
    std::vector<vortex::PointQueryTrace> traces;
    const auto statuses = qe.multi_get(batch_keys, values, {}, &traces);

    VORTEX_CHECK(statuses.size() == batch_keys.size());
    VORTEX_CHECK(values.size() == batch_keys.size());
    VORTEX_CHECK(traces.size() == batch_keys.size());

    for (size_t i = 0; i < batch_keys.size(); ++i) {
        const auto it = truth.find(batch_keys[i]);
        if (it == truth.end()) {
            VORTEX_CHECK(statuses[i].code() == vortex::StatusCode::NotFound);
            VORTEX_CHECK(!qe.exists(batch_keys[i].series_id, batch_keys[i].timestamp));
        } else {
            VORTEX_CHECK(statuses[i].ok());
            VORTEX_CHECK(values[i] == it->second);
            VORTEX_CHECK(qe.exists(batch_keys[i].series_id, batch_keys[i].timestamp));

            vortex::QueryResult qr;
            VORTEX_CHECK(qe.get(batch_keys[i], qr).ok());
            VORTEX_CHECK(qr.key == batch_keys[i]);
            VORTEX_CHECK(qr.value == it->second);
            VORTEX_CHECK(qr.entry_type == vortex::EntryType::Put);
        }
    }

    // Verify SizeTiered range scan also matches ground truth identically.
    std::vector<vortex::QueryResult> scan_rows;
    VORTEX_CHECK(qe.scan_series(9, 1, 100, scan_rows).ok());
    VORTEX_CHECK(scan_rows.size() == truth.size());
    size_t idx = 0;
    for (const auto& [k, v] : truth) {
        VORTEX_CHECK(scan_rows[idx].key == k);
        VORTEX_CHECK(scan_rows[idx].value == v);
        ++idx;
    }

    VORTEX_CHECK(qe.stats().multi_get_batches == 1);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_size_tiered_and_multi_get_batch" << std::endl;
}

// ============================================================================
// Test 6: CRC32-C Data-Block Corruption Propagation in Get() and Scan()
// ============================================================================

void test_corruption_propagation_in_get_and_scan() {
    std::cout << "[TEST] Running test_corruption_propagation_in_get_and_scan..." << std::endl;

    const auto dir = fresh_test_dir("corruption_propagation");
    const auto sst_path = dir / "corrupt_data.sst";

    vortex::SSTableOptions opts;
    opts.block_size = 256;
    opts.enable_bloom_filter = true;
    opts.verify_checksums_on_read = true;
    opts.block_cache = nullptr;

    vortex::SkipListMemTable mem;
    for (uint64_t ts = 1; ts <= 40; ++ts) {
        VORTEX_CHECK(mem.put(3, ts, make_value(3, ts, ts, 48), ts).ok());
    }

    // Confirm healthy read before closing reader and injecting disk corruption.
    {
        auto reader = write_and_open_sstable(mem, sst_path, opts);
        vortex::QueryEngineSources sources;
        sources.extra_sstables = {reader};
        vortex::QueryEngine qe(std::move(sources));

        std::string val;
        VORTEX_CHECK(qe.get(3, 1, val).ok());
    }

    // Corrupt a byte inside the first data block on disk (offset 8) while leaving footer/index intact.
    {
        std::fstream fs(sst_path, std::ios::in | std::ios::out | std::ios::binary);
        VORTEX_CHECK(fs.is_open());
        fs.seekg(8);
        char b = 0;
        fs.read(&b, 1);
        b = static_cast<char>(b ^ 0xFF);
        fs.seekp(8);
        fs.write(&b, 1);
        fs.flush();
    }

    // Re-open the corrupted SSTable (footer + index + bloom are still valid, data block 0 is corrupt).
    {
        std::unique_ptr<vortex::SSTableReader> corrupt_reader_raw;
        VORTEX_CHECK(vortex::SSTableReader::open(sst_path, corrupt_reader_raw, opts).ok());
        std::shared_ptr<const vortex::SSTableReader> corrupt_reader(std::move(corrupt_reader_raw));

        vortex::QueryEngineSources corrupt_sources;
        corrupt_sources.extra_sstables = {corrupt_reader};
        vortex::QueryEngine corrupt_qe(std::move(corrupt_sources));

        // Point query hitting corrupted block must propagate Corruption (NOT NotFound).
        std::string val;
        vortex::Status get_st = corrupt_qe.get(3, 1, val);
        VORTEX_CHECK(get_st.code() == vortex::StatusCode::Corruption);

        // Range scan touching corrupted block must propagate Corruption and clear output vector.
        std::vector<vortex::QueryResult> rows;
        vortex::Status scan_st = corrupt_qe.scan_series(3, 1, 40, rows);
        VORTEX_CHECK(scan_st.code() == vortex::StatusCode::Corruption);
        VORTEX_CHECK(rows.empty());
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_corruption_propagation_in_get_and_scan" << std::endl;
}

// ============================================================================
// Test 7: Concurrent Readers During Live Flushes & Background Compaction
// ============================================================================

void test_concurrent_reads_during_live_flush_and_compaction() {
    std::cout << "[TEST] Running test_concurrent_reads_during_live_flush_and_compaction..."
              << std::endl;

    const auto dir = fresh_test_dir("concurrent_stress");

    vortex::BlockCacheOptions cache_opts;
    cache_opts.capacity_bytes = 2ULL * 1024ULL * 1024ULL;
    cache_opts.num_shards = 8;
    cache_opts.policy = vortex::EvictionPolicy::TwoQ;
    auto block_cache = std::make_shared<vortex::BlockCache>(cache_opts);

    vortex::CompactionOptions comp_opts;
    comp_opts.data_dir = dir;
    comp_opts.strategy = vortex::CompactionStrategy::Levelled;
    comp_opts.num_levels = 4;
    comp_opts.l0_compaction_trigger = 2;
    comp_opts.l1_max_bytes = 12 * 1024;
    comp_opts.target_file_size_base = 4 * 1024;
    comp_opts.enable_background_compaction = true;
    comp_opts.delete_obsolete_files = true;
    comp_opts.sstable_options.block_size = 512;
    comp_opts.sstable_options.block_cache = block_cache;

    vortex::CompactionEngine compaction(comp_opts);

    vortex::FlushCoordinatorOptions fc_opts;
    fc_opts.max_memtable_bytes = 10 * 1024; // frequent auto-freezes -> frequent L0 flushes
    fc_opts.arena_chunk_size = 4096;
    fc_opts.max_immutable_queue = 8;
    vortex::FlushCoordinator coordinator(fc_opts, compaction.make_flush_callback());

    vortex::QueryEngine qe(&coordinator, &compaction, block_cache);

    std::atomic<bool> writer_done{false};
    std::atomic<uint64_t> reader_ops{0};
    GroundTruth final_truth;

    // Launch 4 concurrent reader threads performing Get, MultiGet, and Scan while writes/flushes/compactions run.
    std::vector<std::thread> readers;
    for (int tid = 0; tid < 4; ++tid) {
        readers.emplace_back([&, tid]() {
            uint64_t iter = 0;
            while (!writer_done.load(std::memory_order_acquire) || iter < 20) {
                const uint64_t sid = 1 + ((iter + static_cast<uint64_t>(tid)) % 4);
                const vortex::Timestamp ts = 1 + ((iter * 7 + static_cast<uint64_t>(tid)) % 120);

                // Point lookup
                std::string val;
                vortex::Status gs = qe.get(sid, ts, val);
                VORTEX_CHECK(gs.ok() || gs.code() == vortex::StatusCode::NotFound);
                if (gs.ok()) {
                    VORTEX_CHECK(val.rfind("s" + std::to_string(sid) + "_t" + std::to_string(ts) + "_", 0) == 0);
                }

                // MultiGet every 5th iteration
                if ((iter % 5) == 0) {
                    std::vector<vortex::UserKey> keys{
                        {sid, ts}, {sid, ts + 1}, {sid, ts + 2}};
                    std::vector<std::string> vals;
                    const auto sts = qe.multi_get(keys, vals);
                    VORTEX_CHECK(sts.size() == 3);
                    for (size_t k = 0; k < 3; ++k) {
                        VORTEX_CHECK(sts[k].ok() || sts[k].code() == vortex::StatusCode::NotFound);
                    }
                }

                // Range scan every 4th iteration — verify strict ascending key order.
                if ((iter % 4) == 0) {
                    std::vector<vortex::QueryResult> rows;
                    vortex::Status ss = qe.scan_series(sid, 1, 120, rows);
                    VORTEX_CHECK(ss.ok());
                    for (size_t i = 1; i < rows.size(); ++i) {
                        VORTEX_CHECK(rows[i - 1].key < rows[i].key);
                    }
                }

                ++iter;
                reader_ops.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    // Writer thread: 4 series x 120 timestamps x 2 waves + periodic deletes.
    uint64_t logical_seq = 1;
    for (int wave = 0; wave < 2; ++wave) {
        for (uint64_t sid = 1; sid <= 4; ++sid) {
            for (uint64_t ts = 1; ts <= 120; ++ts) {
                if (wave == 1 && (ts % 7 == 0)) {
                    VORTEX_CHECK(coordinator.remove(sid, ts).ok());
                    final_truth.erase(vortex::UserKey{sid, ts});
                } else {
                    const std::string v = make_value(sid, ts, logical_seq, 40);
                    VORTEX_CHECK(coordinator.put(sid, ts, v).ok());
                    final_truth[vortex::UserKey{sid, ts}] = v;
                }
                ++logical_seq;
            }
        }
        uint64_t fid = 0;
        VORTEX_CHECK(coordinator.freeze_active(&fid).ok());
    }

    VORTEX_CHECK(coordinator.wait_for_flush().ok());
    VORTEX_CHECK(compaction.wait_for_idle().ok());
    writer_done.store(true, std::memory_order_release);

    for (auto& t : readers) {
        t.join();
    }

    VORTEX_CHECK(reader_ops.load() >= 80);

    // Final full scan & point verification against exact ground truth.
    std::vector<vortex::QueryResult> all_rows;
    VORTEX_CHECK(qe.scan_all(all_rows).ok());
    VORTEX_CHECK(all_rows.size() == final_truth.size());

    size_t pos = 0;
    for (const auto& [k, expected_val] : final_truth) {
        VORTEX_CHECK(all_rows[pos].key == k);
        VORTEX_CHECK(all_rows[pos].value == expected_val);

        std::string got;
        VORTEX_CHECK(qe.get(k, got).ok());
        VORTEX_CHECK(got == expected_val);
        ++pos;
    }

    // Verify deleted keys return NotFound.
    for (uint64_t sid = 1; sid <= 4; ++sid) {
        for (uint64_t ts = 7; ts <= 120; ts += 7) {
            std::string got;
            VORTEX_CHECK(qe.get(sid, ts, got).code() == vortex::StatusCode::NotFound);
        }
    }

    const auto qstats = qe.stats();
    VORTEX_CHECK(qstats.point_queries > 0);
    VORTEX_CHECK(qstats.range_scans > 0);
    VORTEX_CHECK(qstats.range_entries_scanned > 0);

    coordinator.shutdown();
    compaction.shutdown();

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cout << "[PASS] test_concurrent_reads_during_live_flush_and_compaction (reader_ops="
              << reader_ops.load() << ", final_keys=" << final_truth.size() << ")" << std::endl;
}

int main() {
    std::cout << "=======================================================" << std::endl;
    std::cout << " VortexDB Day 13: Point Query & Range Scan Pipeline    " << std::endl;
    std::cout << "=======================================================" << std::endl;

    test_short_circuit_retrieval_order();
    test_levelled_binary_search_bloom_and_range_pruning();
    test_range_scan_bounds_pagination_and_pruning();
    test_mvcc_snapshot_isolation_and_historical_reads();
    test_size_tiered_and_multi_get_batch();
    test_corruption_propagation_in_get_and_scan();
    test_concurrent_reads_during_live_flush_and_compaction();

    std::cout << "=======================================================" << std::endl;
    std::cout << " All Day 13 Point Query & Range Scan Tests PASSED!     " << std::endl;
    std::cout << "=======================================================" << std::endl;
    return 0;
}
