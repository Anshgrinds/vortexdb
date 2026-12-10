#include "vortex/vortex.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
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

using UserKeyPair = std::pair<uint64_t, vortex::Timestamp>;
using GroundTruth = std::map<UserKeyPair, std::string>;

std::filesystem::path fresh_test_dir(const std::string& subdir) {
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day12_compaction_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

std::string make_payload(uint64_t series_id, vortex::Timestamp ts, uint64_t seq, size_t pad_len) {
    std::string val = "s" + std::to_string(series_id) + "_t" + std::to_string(ts) +
                      "_q" + std::to_string(seq) + "_";
    if (val.size() < pad_len) {
        val.append(pad_len - val.size(), static_cast<char>('a' + ((series_id + ts + seq) % 26)));
    }
    return val;
}

GroundTruth read_snapshot_as_map(const vortex::LevelSnapshot& snap,
                                 bool drop_tombstones = true,
                                 size_t* out_tombstone_count = nullptr) {
    vortex::MergeIteratorOptions opts;
    opts.deduplicate_versions = true;
    opts.drop_tombstones = drop_tombstones;

    auto it = snap.new_merge_iterator(opts);
    GroundTruth result;
    size_t tombstones = 0;

    for (it.seek_to_first(); it.valid(); it.next()) {
        if (it.entry_type() == vortex::EntryType::Delete) {
            ++tombstones;
        } else {
            result[{it.key().series_id, it.key().timestamp}] = std::string(it.value());
        }
    }
    VORTEX_CHECK(it.status().ok());
    if (out_tombstone_count != nullptr) {
        *out_tombstone_count = tombstones;
    }
    return result;
}

std::filesystem::path write_sstable_from_memtable(const vortex::SkipListMemTable& table,
                                                  const std::filesystem::path& path,
                                                  vortex::SSTableOptions opts = {}) {
    vortex::SSTableBuilder builder(path, opts);
    VORTEX_CHECK(builder.open().ok());
    VORTEX_CHECK(builder.write_from_memtable(table).ok());
    VORTEX_CHECK(builder.finish().ok());
    return path;
}

} // namespace

// ============================================================================
// Test 1: Token-Bucket IoRateLimiter Pacing, Dynamic Rate, and Cancel
// ============================================================================

void test_io_rate_limiter_pacing_and_cancel() {
    std::cout << "[TEST] Running test_io_rate_limiter_pacing_and_cancel..." << std::endl;

    // 1. Unlimited mode (0 bytes/sec) passes immediately without throttling.
    {
        vortex::IoRateLimiter unlimited(0);
        VORTEX_CHECK(unlimited.bytes_per_sec() == 0);
        VORTEX_CHECK(unlimited.request(100ULL * 1024ULL * 1024ULL));
        VORTEX_CHECK(unlimited.total_bytes_granted() == 100ULL * 1024ULL * 1024ULL);
        VORTEX_CHECK(unlimited.total_throttled_requests() == 0);
        VORTEX_CHECK(unlimited.total_sleep_micros() == 0);
    }

    // 2. Rate-limited pacing: 200 KB/s with 20 KB burst.
    //    Requesting 60 KB in 10 KB chunks leaves 40 KB beyond burst => ~200 ms sleep.
    {
        vortex::IoRateLimiter limiter(200000ULL, 20000ULL);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 6; ++i) {
            VORTEX_CHECK(limiter.request(10000ULL));
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();

        VORTEX_CHECK(limiter.total_bytes_granted() == 60000ULL);
        VORTEX_CHECK(limiter.total_requests() == 6);
        VORTEX_CHECK(limiter.total_throttled_requests() >= 1);
        VORTEX_CHECK(limiter.total_sleep_micros() > 0);
        VORTEX_CHECK(elapsed_ms >= 120);
    }

    // 3. Interruptible cancel wakes a deeply throttled thread immediately.
    {
        vortex::IoRateLimiter slow_limiter(100ULL, 10ULL);
        std::atomic<bool> finished{false};
        std::atomic<bool> granted{true};

        const auto cancel_start = std::chrono::steady_clock::now();
        std::thread waiter([&]() {
            granted.store(slow_limiter.request(1000000ULL), std::memory_order_release);
            finished.store(true, std::memory_order_release);
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        slow_limiter.cancel();
        waiter.join();

        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - cancel_start)
                                    .count();
        VORTEX_CHECK(finished.load(std::memory_order_acquire));
        VORTEX_CHECK(!granted.load(std::memory_order_acquire));
        VORTEX_CHECK(elapsed_ms < 2000);

        // Reset restores operation and dynamic rate adjustment works.
        slow_limiter.reset();
        slow_limiter.set_bytes_per_sec(0);
        VORTEX_CHECK(slow_limiter.request(65536ULL));
    }

    std::cout << "  -> test_io_rate_limiter_pacing_and_cancel PASSED" << std::endl;
}

// ============================================================================
// Test 2: Levelled Compaction Cascade (L0 -> L1 -> L2) & Disjoint Invariants
// ============================================================================

void test_levelled_l0_to_l1_to_l2_cascade() {
    std::cout << "[TEST] Running test_levelled_l0_to_l1_to_l2_cascade..." << std::endl;

    const auto dir = fresh_test_dir("levelled_cascade");

    vortex::CompactionOptions opts;
    opts.data_dir = dir;
    opts.strategy = vortex::CompactionStrategy::Levelled;
    opts.num_levels = 4;
    opts.l0_compaction_trigger = 4;
    opts.l1_max_bytes = 6ULL * 1024ULL;
    opts.level_size_multiplier = 4.0;
    opts.target_file_size_base = 2500ULL;
    opts.target_file_size_multiplier = 1.0;
    opts.enable_trivial_move = false;
    opts.enable_background_compaction = false;
    opts.delete_obsolete_files = true;
    opts.sstable_options.block_size = 512;
    opts.sstable_options.index_block_size = 512;

    vortex::CompactionEngine engine(opts);
    GroundTruth expected;
    uint64_t seq = 1;

    // Ingest 12 overlapping MemTables into L0 with updates, new keys, and deletes.
    for (int batch = 0; batch < 12; ++batch) {
        vortex::SkipListMemTable mem;
        for (uint64_t sid = 1; sid <= 4; ++sid) {
            const uint64_t base_ts = static_cast<uint64_t>(batch * 10);
            for (uint64_t offset = 0; offset < 20; ++offset) {
                const vortex::Timestamp ts = base_ts + offset; // Overlaps prior batch by 10 timestamps!
                if ((batch >= 3) && ((sid + ts) % 13 == 0)) {
                    VORTEX_CHECK(mem.remove(sid, ts, seq++).ok());
                    expected.erase({sid, ts});
                } else {
                    const std::string val = make_payload(sid, ts, seq, 48);
                    VORTEX_CHECK(mem.put(sid, ts, val, seq++).ok());
                    expected[{sid, ts}] = val;
                }
            }
        }

        vortex::TableFileMeta meta;
        VORTEX_CHECK(engine.ingest_memtable(mem, &meta).ok());
        VORTEX_CHECK(meta.level == 0);
        VORTEX_CHECK(meta.entry_count == mem.entry_count());
        VORTEX_CHECK(meta.has_keys);

        // Verify SSTableReader::key_bounds() agrees with recorded TableFileMeta bounds.
        vortex::MemTableKey mk_small;
        vortex::MemTableKey mk_large;
        VORTEX_CHECK(meta.reader->key_bounds(mk_small, mk_large).ok());
        VORTEX_CHECK(mk_small.series_id == meta.smallest_key.series_id);
        VORTEX_CHECK(mk_small.timestamp == meta.smallest_key.timestamp);
        VORTEX_CHECK(mk_large.series_id == meta.largest_key.series_id);
        VORTEX_CHECK(mk_large.timestamp == meta.largest_key.timestamp);

        if (engine.needs_compaction()) {
            VORTEX_CHECK(engine.compact_until_idle().ok());
            std::string inv_err;
            VORTEX_CHECK(engine.verify_level_invariants(&inv_err));
        }
    }

    // Drain any remaining scheduled compactions.
    VORTEX_CHECK(engine.compact_until_idle().ok());

    std::string inv_err;
    VORTEX_CHECK(engine.verify_level_invariants(&inv_err));

    const auto stats = engine.stats();
    VORTEX_CHECK(stats.compactions_completed >= 2);
    VORTEX_CHECK(stats.compactions_failed == 0);
    VORTEX_CHECK(stats.level_compactions[1] >= 1);
    VORTEX_CHECK(stats.level_compactions[2] >= 1);
    VORTEX_CHECK(stats.total_duplicates_dropped > 0);
    VORTEX_CHECK(stats.obsolete_files_deleted > 0);
    VORTEX_CHECK(engine.level_file_count(0) < opts.l0_compaction_trigger);
    VORTEX_CHECK(engine.level_file_count(2) >= 1);
    // Multi-file splitting should have created multiple disjoint SSTables across L1/L2.
    VORTEX_CHECK(engine.level_file_count(1) + engine.level_file_count(2) >= 3);

    // Exact data preservation check across the entire compacted LSM tree.
    const auto actual = read_snapshot_as_map(engine.snapshot(), true);
    VORTEX_CHECK(actual == expected);

    // Verify full major compaction cascades everything to L3 and leaves zero tombstones.
    VORTEX_CHECK(engine.compact_all().ok());
    VORTEX_CHECK(engine.level_file_count(0) == 0);
    VORTEX_CHECK(engine.level_file_count(1) == 0);
    VORTEX_CHECK(engine.level_file_count(2) == 0);
    VORTEX_CHECK(engine.level_file_count(3) >= 1);
    VORTEX_CHECK(engine.verify_level_invariants(&inv_err));

    size_t remaining_tombstones = 999;
    const auto after_major = read_snapshot_as_map(engine.snapshot(), false, &remaining_tombstones);
    VORTEX_CHECK(remaining_tombstones == 0);
    VORTEX_CHECK(after_major == expected);

    engine.shutdown();
    std::cout << "  -> test_levelled_l0_to_l1_to_l2_cascade PASSED" << std::endl;
}

// ============================================================================
// Test 3: Tombstone Preservation Above L2 & Bottommost Purge (Zero Resurrection)
// ============================================================================

void test_tombstone_preservation_and_bottommost_purge() {
    std::cout << "[TEST] Running test_tombstone_preservation_and_bottommost_purge..." << std::endl;

    const auto dir = fresh_test_dir("tombstone_safety");

    vortex::CompactionOptions opts;
    opts.data_dir = dir;
    opts.strategy = vortex::CompactionStrategy::Levelled;
    opts.num_levels = 3; // L0, L1, L2
    opts.enable_trivial_move = false;
    opts.enable_background_compaction = false;
    opts.delete_obsolete_files = true;

    vortex::CompactionEngine engine(opts);

    // Seed L2 with older Put versions.
    {
        vortex::SkipListMemTable l2_mem;
        VORTEX_CHECK(l2_mem.put(1, 100, "old_value_to_delete", 1).ok());
        VORTEX_CHECK(l2_mem.put(1, 200, "survivor_value", 2).ok());
        const auto l2_path = write_sstable_from_memtable(l2_mem, dir / "seed_l2.sst");
        VORTEX_CHECK(engine.register_sstable(l2_path, 2).ok());
    }

    // Ingest a tombstone for (1, 100) into L0.
    {
        vortex::SkipListMemTable l0_mem;
        VORTEX_CHECK(l0_mem.remove(1, 100, 10).ok());
        VORTEX_CHECK(engine.ingest_memtable(l0_mem).ok());
    }

    // Step 1: Compact L0 -> L1. Because L2 overlaps (1, 100), tombstone MUST be preserved!
    vortex::CompactionResult r01;
    VORTEX_CHECK(engine.compact_level(0, &r01).ok());
    VORTEX_CHECK(r01.executed);
    VORTEX_CHECK(r01.input_level == 0);
    VORTEX_CHECK(r01.output_level == 1);
    VORTEX_CHECK(!r01.is_bottommost);
    VORTEX_CHECK(r01.tombstones_dropped == 0);
    VORTEX_CHECK(r01.entries_written == 1);
    VORTEX_CHECK(engine.level_file_count(0) == 0);
    VORTEX_CHECK(engine.level_file_count(1) == 1);
    VORTEX_CHECK(engine.level_file_count(2) == 1);

    // Verify (1, 100) is still deleted (NOT resurrected from L2!) when reading the LSM tree.
    {
        const auto visible = read_snapshot_as_map(engine.snapshot(), true);
        VORTEX_CHECK(visible.size() == 1);
        VORTEX_CHECK(visible.count({1, 100}) == 0);
        VORTEX_CHECK(visible.at({1, 200}) == "survivor_value");
    }

    // Step 2: Compact L1 -> L2 (bottommost). Now tombstone AND old L2 value MUST both be purged!
    vortex::CompactionResult r12;
    VORTEX_CHECK(engine.compact_level(1, &r12).ok());
    VORTEX_CHECK(r12.executed);
    VORTEX_CHECK(r12.input_level == 1);
    VORTEX_CHECK(r12.output_level == 2);
    VORTEX_CHECK(r12.is_bottommost);
    VORTEX_CHECK(r12.tombstones_dropped == 1);
    VORTEX_CHECK(r12.duplicates_dropped == 1);
    VORTEX_CHECK(r12.entries_written == 1);
    VORTEX_CHECK(engine.level_file_count(1) == 0);
    VORTEX_CHECK(engine.level_file_count(2) == 1);

    {
        size_t physical_tombstones = 99;
        const auto physical = read_snapshot_as_map(engine.snapshot(), false, &physical_tombstones);
        VORTEX_CHECK(physical_tombstones == 0);
        VORTEX_CHECK(physical.size() == 1);
        VORTEX_CHECK(physical.at({1, 200}) == "survivor_value");
    }

    // Step 3: Delete the last remaining key and compact_all -> 0 output files should be created!
    {
        vortex::SkipListMemTable del_last;
        VORTEX_CHECK(del_last.remove(1, 200, 20).ok());
        VORTEX_CHECK(engine.ingest_memtable(del_last).ok());
    }
    VORTEX_CHECK(engine.compact_all().ok());
    VORTEX_CHECK(engine.snapshot().total_files() == 0);
    VORTEX_CHECK(read_snapshot_as_map(engine.snapshot(), false).empty());

    engine.shutdown();
    std::cout << "  -> test_tombstone_preservation_and_bottommost_purge PASSED" << std::endl;
}

// ============================================================================
// Test 4: Trivial Move Zero-I/O Optimization & Overlapping Registration Guard
// ============================================================================

void test_trivial_move_optimization() {
    std::cout << "[TEST] Running test_trivial_move_optimization..." << std::endl;

    const auto dir = fresh_test_dir("trivial_move");

    vortex::CompactionOptions opts;
    opts.data_dir = dir;
    opts.strategy = vortex::CompactionStrategy::Levelled;
    opts.num_levels = 3;
    opts.enable_trivial_move = true;
    opts.enable_background_compaction = false;

    vortex::CompactionEngine engine(opts);

    // Register disjoint range [100..110] (with a tombstone at ts=105) directly into L1,
    // and [500..510] into L2.
    {
        vortex::SkipListMemTable m1;
        for (uint64_t ts = 100; ts <= 110; ++ts) {
            VORTEX_CHECK(m1.put(1, ts, "l1_val_" + std::to_string(ts), ts).ok());
        }
        VORTEX_CHECK(m1.remove(1, 105, 999).ok()); // Physical tombstone kept across trivial move
        const auto p1 = write_sstable_from_memtable(m1, dir / "seed_l1_disjoint.sst");
        VORTEX_CHECK(engine.register_sstable(p1, 1).ok());
        VORTEX_CHECK(engine.level_file_count(1) == 1);
    }
    {
        vortex::SkipListMemTable m2;
        for (uint64_t ts = 500; ts <= 510; ++ts) {
            VORTEX_CHECK(m2.put(1, ts, "l2_val_" + std::to_string(ts), ts).ok());
        }
        const auto p2 = write_sstable_from_memtable(m2, dir / "seed_l2_disjoint.sst");
        VORTEX_CHECK(engine.register_sstable(p2, 2).ok());

        // Attempting to register an overlapping SSTable into L2 must fail cleanly.
        const auto overlap_p = write_sstable_from_memtable(m2, dir / "overlap_l2.sst");
        const auto overlap_st = engine.register_sstable(overlap_p, 2);
        VORTEX_CHECK(overlap_st.code() == vortex::StatusCode::InvalidArgument);
    }

    const auto l1_snap = engine.snapshot();
    VORTEX_CHECK(l1_snap.levels[1].size() == 1);
    const uint64_t orig_file_num = l1_snap.levels[1][0].file_number;
    const auto orig_path = l1_snap.levels[1][0].path;

    // Compact L1 -> L2: 0 overlap in L2 => zero-I/O trivial move!
    vortex::CompactionResult res;
    VORTEX_CHECK(engine.compact_level(1, &res).ok());
    VORTEX_CHECK(res.executed);
    VORTEX_CHECK(res.trivial_move);
    VORTEX_CHECK(res.input_level == 1);
    VORTEX_CHECK(res.output_level == 2);
    VORTEX_CHECK(engine.level_file_count(1) == 0);
    VORTEX_CHECK(engine.level_file_count(2) == 2);
    VORTEX_CHECK(engine.stats().trivial_moves == 1);
    VORTEX_CHECK(engine.verify_level_invariants());

    // Confirm exact same file_number and path moved into L2 without rewriting,
    // so the physical tombstone at ts=105 is still untouched prior to compact_all().
    const auto l2_snap = engine.snapshot();
    VORTEX_CHECK(l2_snap.levels[2][0].file_number == orig_file_num);
    VORTEX_CHECK(l2_snap.levels[2][0].path == orig_path);
    size_t tombstones_after_trivial = 0;
    (void)read_snapshot_as_map(l2_snap, false, &tombstones_after_trivial);
    VORTEX_CHECK(tombstones_after_trivial == 1);

    // Now force compact_all() -> rewrites bottommost L2 and scrubs the tombstone at ts=105!
    VORTEX_CHECK(engine.compact_all().ok());
    size_t physical_tombstones = 99;
    const auto final_map = read_snapshot_as_map(engine.snapshot(), false, &physical_tombstones);
    VORTEX_CHECK(physical_tombstones == 0);
    VORTEX_CHECK(final_map.count({1, 105}) == 0);
    VORTEX_CHECK(final_map.size() == 21); // 10 from [100..110]\{105} + 11 from [500..510]

    engine.shutdown();
    std::cout << "  -> test_trivial_move_optimization PASSED" << std::endl;
}

// ============================================================================
// Test 5: Size-Tiered Compaction Scheduler (Bucket Grouping & Tier Promotion)
// ============================================================================

void test_size_tiered_compaction_scheduler() {
    std::cout << "[TEST] Running test_size_tiered_compaction_scheduler..." << std::endl;

    const auto dir = fresh_test_dir("size_tiered");

    vortex::CompactionOptions opts;
    opts.data_dir = dir;
    opts.strategy = vortex::CompactionStrategy::SizeTiered;
    opts.num_levels = 3;
    opts.size_tiered_min_threshold = 4;
    opts.size_tiered_max_threshold = 8;
    opts.size_tiered_bucket_low = 0.5;
    opts.size_tiered_bucket_high = 1.5;
    opts.size_tiered_min_sstable_bytes = 512; // Small enough so 2 KB vs 20 KB land in distinct buckets
    opts.enable_background_compaction = false;
    opts.delete_obsolete_files = true;
    opts.sstable_options.block_size = 512;

    vortex::CompactionEngine engine(opts);
    GroundTruth expected;
    uint64_t seq = 1;

    auto ingest_entries = [&](int count, uint64_t series_base, uint64_t ts_base, size_t val_size) {
        vortex::SkipListMemTable mem;
        for (int i = 0; i < count; ++i) {
            const uint64_t sid = series_base + static_cast<uint64_t>(i % 3);
            const vortex::Timestamp ts = ts_base + static_cast<uint64_t>(i);
            const std::string val = make_payload(sid, ts, seq, val_size);
            VORTEX_CHECK(mem.put(sid, ts, val, seq++).ok());
            expected[{sid, ts}] = val;
        }
        vortex::TableFileMeta meta;
        VORTEX_CHECK(engine.ingest_memtable(mem, &meta).ok());
        return meta;
    };

    // 1. Ingest 3 small files (~2 KB each) + 1 large file (~20 KB):
    //    Because the large file sits in a separate size bucket, NO bucket has >= 4 files yet!
    for (int i = 0; i < 3; ++i) {
        ingest_entries(25, 1, static_cast<uint64_t>(i * 10), 40);
    }
    const auto large_meta = ingest_entries(200, 10, 1000, 96);
    VORTEX_CHECK(large_meta.file_size > 10000);
    VORTEX_CHECK(engine.level_file_count(0) == 4);
    VORTEX_CHECK(!engine.needs_compaction());

    // 2. Add a 4th small file -> small bucket hits threshold 4 and compacts ONLY the 4 small files!
    ingest_entries(25, 1, 30, 40);
    VORTEX_CHECK(engine.needs_compaction());

    auto plan = engine.pick_compaction();
    VORTEX_CHECK(plan.has_value());
    VORTEX_CHECK(plan->input_level == 0);
    VORTEX_CHECK(plan->output_level == 1);
    VORTEX_CHECK(plan->primary_inputs.size() == 4);
    for (const auto& f : plan->primary_inputs) {
        VORTEX_CHECK(f.file_number != large_meta.file_number);
    }

    vortex::CompactionResult r1;
    VORTEX_CHECK(engine.run_one_compaction(&r1).ok());
    VORTEX_CHECK(r1.executed);
    VORTEX_CHECK(r1.input_files_primary == 4);
    VORTEX_CHECK(r1.output_files == 1);
    VORTEX_CHECK(r1.output_level == 1);
    VORTEX_CHECK(engine.level_file_count(0) == 1); // Large file remained in L0
    VORTEX_CHECK(engine.level_file_count(1) == 1);

    // 3. Produce 3 more Tier-1 merged files by ingesting 3 x 4 small files -> triggers L1 -> L2!
    for (int group = 0; group < 3; ++group) {
        for (int j = 0; j < 4; ++j) {
            ingest_entries(25, 1, static_cast<uint64_t>((group + 1) * 40 + j * 8), 40);
        }
        VORTEX_CHECK(engine.compact_until_idle().ok());
    }

    VORTEX_CHECK(engine.level_file_count(2) >= 1);
    VORTEX_CHECK(engine.stats().level_compactions[1] >= 4);
    VORTEX_CHECK(engine.stats().level_compactions[2] >= 1);

    const auto actual = read_snapshot_as_map(engine.snapshot(), true);
    VORTEX_CHECK(actual == expected);

    engine.shutdown();
    std::cout << "  -> test_size_tiered_compaction_scheduler PASSED" << std::endl;
}

// ============================================================================
// Test 6: Background Thread, FlushCoordinator, BlockCache, Rate Limit & Snapshots
// ============================================================================

void test_background_compaction_flush_coordinator_and_rate_limit() {
    std::cout << "[TEST] Running test_background_compaction_flush_coordinator_and_rate_limit..."
              << std::endl;

    const auto dir = fresh_test_dir("background_e2e");

    auto cache = std::make_shared<vortex::BlockCache>(vortex::BlockCacheOptions{
        256ULL * 1024ULL, 4, vortex::EvictionPolicy::TwoQ, 0.25, 0.50});

    vortex::CompactionOptions comp_opts;
    comp_opts.data_dir = dir;
    comp_opts.strategy = vortex::CompactionStrategy::Levelled;
    comp_opts.num_levels = 4;
    comp_opts.l0_compaction_trigger = 3;
    comp_opts.l1_max_bytes = 6ULL * 1024ULL;
    comp_opts.level_size_multiplier = 4.0;
    comp_opts.target_file_size_base = 3ULL * 1024ULL;
    comp_opts.enable_trivial_move = false;
    comp_opts.enable_background_compaction = true;
    comp_opts.io_rate_limit_bytes_per_sec = 400000ULL; // 400 KB/s
    comp_opts.io_rate_limit_burst_bytes = 2048ULL;     // Small burst so pacing triggers reliably
    comp_opts.io_pacing_chunk_bytes = 1024ULL;
    comp_opts.delete_obsolete_files = true;
    comp_opts.sstable_options.block_size = 512;
    comp_opts.sstable_options.index_block_size = 512;
    comp_opts.sstable_options.block_cache = cache;

    vortex::CompactionEngine engine(comp_opts);

    vortex::FlushCoordinatorOptions flush_opts;
    flush_opts.max_memtable_bytes = 2048;
    flush_opts.max_immutable_queue = 16;

    vortex::FlushCoordinator coordinator(flush_opts, engine.make_flush_callback());

    GroundTruth expected;
    std::atomic<bool> stop_reader{false};
    std::atomic<uint64_t> concurrent_scans{0};

    // Concurrent reader scanning immutable LevelSnapshots while flushes & compactions run.
    std::thread reader_thread([&]() {
        while (!stop_reader.load(std::memory_order_acquire)) {
            auto snap = engine.snapshot();
            auto it = snap.new_merge_iterator();
            for (it.seek_to_first(); it.valid(); it.next()) {
                (void)it.key();
                (void)it.value();
            }
            VORTEX_CHECK(it.status().ok());
            concurrent_scans.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    // Write initial batch and pin an early LevelSnapshot to test deferred Windows-safe file cleanup.
    for (uint64_t i = 0; i < 60; ++i) {
        const uint64_t sid = 1 + (i % 3);
        const vortex::Timestamp ts = 100 + (i / 3);
        const std::string val = make_payload(sid, ts, i, 64);
        VORTEX_CHECK(coordinator.put(sid, ts, val).ok());
        expected[{sid, ts}] = val;
    }
    VORTEX_CHECK(coordinator.freeze_active().ok());
    VORTEX_CHECK(coordinator.wait_for_flush().ok());

    auto pinned_early_snapshot = std::make_optional(engine.snapshot());
    VORTEX_CHECK(pinned_early_snapshot->total_files() >= 1);
    const auto pinned_expected = read_snapshot_as_map(*pinned_early_snapshot, true);

    // Stream many more writes, overwrites, and deletes through FlushCoordinator -> L0 -> L1 -> L2.
    for (uint64_t round = 0; round < 6; ++round) {
        for (uint64_t i = 0; i < 50; ++i) {
            const uint64_t sid = 1 + (i % 4);
            const vortex::Timestamp ts = 100 + round * 12 + (i % 30);
            if (round >= 2 && ((sid + ts) % 11 == 0)) {
                VORTEX_CHECK(coordinator.remove(sid, ts).ok());
                expected.erase({sid, ts});
            } else {
                const std::string val = make_payload(sid, ts, round * 100 + i, 64);
                VORTEX_CHECK(coordinator.put(sid, ts, val).ok());
                expected[{sid, ts}] = val;
            }
        }
        VORTEX_CHECK(coordinator.freeze_active().ok());
    }

    VORTEX_CHECK(coordinator.wait_for_flush().ok());
    VORTEX_CHECK(engine.wait_for_idle().ok());

    stop_reader.store(true, std::memory_order_release);
    reader_thread.join();

    VORTEX_CHECK(concurrent_scans.load(std::memory_order_acquire) >= 1);

    // Early pinned snapshot must STILL be completely readable even though its SSTables were compacted!
    VORTEX_CHECK(read_snapshot_as_map(*pinned_early_snapshot, true) == pinned_expected);

    // Because pinned_early_snapshot held shared_ptr refs to obsolete SSTables, they were deferred.
    const size_t deferred_before = engine.pending_obsolete_file_count();
    VORTEX_CHECK(deferred_before >= 1);

    // Drop the pinned snapshot and verify deferred obsolete files are now deleted cleanly!
    pinned_early_snapshot.reset();
    const size_t reclaimed = engine.reclaim_obsolete_files();
    VORTEX_CHECK(reclaimed >= deferred_before);
    VORTEX_CHECK(engine.pending_obsolete_file_count() == 0);

    const auto stats = engine.stats();
    VORTEX_CHECK(stats.compactions_completed >= 2);
    VORTEX_CHECK(stats.compactions_failed == 0);
    VORTEX_CHECK(stats.io_rate_limited_bytes > 0);
    VORTEX_CHECK(stats.io_throttled_requests >= 1);
    VORTEX_CHECK(stats.io_sleep_micros > 0);
    VORTEX_CHECK(stats.obsolete_files_deleted >= reclaimed);

    std::string inv_err;
    VORTEX_CHECK(engine.verify_level_invariants(&inv_err));

    const auto final_actual = read_snapshot_as_map(engine.snapshot(), true);
    VORTEX_CHECK(final_actual == expected);

    coordinator.shutdown();
    engine.shutdown();

    std::cout << "  -> test_background_compaction_flush_coordinator_and_rate_limit PASSED"
              << std::endl;
}

// ============================================================================
// Test 7: Corruption Detection, Atomic Rollback & Zero Leftover Temp Files
// ============================================================================

void test_corruption_handling_and_atomic_abort() {
    std::cout << "[TEST] Running test_corruption_handling_and_atomic_abort..." << std::endl;

    const auto dir = fresh_test_dir("corruption_abort");

    // Create a valid multi-block SSTable (~10+ data blocks), then flip 1 byte inside a
    // middle data block (offset 1500, past block 0 and before bloom/index/footer).
    // This allows open() and register_sstable() (which reads block 0 & index) to succeed
    // while mid-compaction MergeIterator traversal triggers CRC32-C Corruption!
    const auto corrupt_path = dir / "corrupt_input.sst";
    {
        vortex::SkipListMemTable mem;
        for (uint64_t i = 0; i < 80; ++i) {
            VORTEX_CHECK(mem.put(1, i * 10, make_payload(1, i * 10, i + 1, 64), i + 1).ok());
        }
        vortex::SSTableOptions sopt;
        sopt.block_size = 512;
        sopt.verify_checksums_on_read = true;
        write_sstable_from_memtable(mem, corrupt_path, sopt);
    }

    // Flip a byte inside a middle data block payload (offset 1500).
    {
        std::fstream f(corrupt_path, std::ios::binary | std::ios::in | std::ios::out);
        VORTEX_CHECK(f.is_open());
        f.seekg(1500);
        char b = 0;
        f.read(&b, 1);
        VORTEX_CHECK(f.good());
        b = static_cast<char>(b ^ 0xFF);
        f.seekp(1500);
        f.write(&b, 1);
        f.flush();
        VORTEX_CHECK(f.good());
    }

    vortex::CompactionOptions opts;
    opts.data_dir = dir;
    opts.strategy = vortex::CompactionStrategy::Levelled;
    opts.num_levels = 3;
    opts.l0_compaction_trigger = 1;
    opts.enable_background_compaction = true;
    opts.sstable_options.verify_checksums_on_read = true;

    vortex::CompactionEngine engine(opts);

    // Registering triggers background compaction immediately (l0_compaction_trigger == 1).
    VORTEX_CHECK(engine.register_sstable(corrupt_path, 0).ok());

    // wait_for_idle() must NOT hang in an infinite retry loop and must report Corruption!
    const auto err = engine.wait_for_idle();
    VORTEX_CHECK(err.code() == vortex::StatusCode::Corruption);
    VORTEX_CHECK(engine.last_error().code() == vortex::StatusCode::Corruption);
    VORTEX_CHECK(engine.stats().compactions_failed >= 1);

    // Original L0 file must remain intact (atomic rollback) and L1 must have 0 files.
    VORTEX_CHECK(engine.level_file_count(0) == 1);
    VORTEX_CHECK(engine.level_file_count(1) == 0);

    // No leftover .tmp files should remain in data_dir.
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        VORTEX_CHECK(entry.path().extension() != ".tmp");
    }

    // Also verify explicit synchronous compaction fails cleanly with Corruption.
    const auto sync_err = engine.compact_level(0);
    VORTEX_CHECK(sync_err.code() == vortex::StatusCode::Corruption);

    engine.shutdown();
    engine.clear_error();
    VORTEX_CHECK(engine.last_error().ok());

    std::cout << "  -> test_corruption_handling_and_atomic_abort PASSED" << std::endl;
}

int main() {
    std::cout << "=======================================================" << std::endl;
    std::cout << " VortexDB Day 12: Levelled Compaction Engine Test Suite" << std::endl;
    std::cout << "=======================================================" << std::endl;

    test_io_rate_limiter_pacing_and_cancel();
    test_levelled_l0_to_l1_to_l2_cascade();
    test_tombstone_preservation_and_bottommost_purge();
    test_trivial_move_optimization();
    test_size_tiered_compaction_scheduler();
    test_background_compaction_flush_coordinator_and_rate_limit();
    test_corruption_handling_and_atomic_abort();

    std::cout << "=======================================================" << std::endl;
    std::cout << " ALL COMPACTION ENGINE TESTS PASSED!" << std::endl;
    std::cout << "=======================================================" << std::endl;
    return 0;
}
