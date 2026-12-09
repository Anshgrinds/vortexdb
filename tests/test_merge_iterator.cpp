#include "vortex/vortex.hpp"

#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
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

struct ExpectedEntry {
    uint64_t series_id{0};
    vortex::Timestamp timestamp{0};
    uint64_t sequence{0};
    vortex::EntryType type{vortex::EntryType::Put};
    std::string value;
};

std::filesystem::path test_temp_dir() {
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day11_tests";
    std::filesystem::create_directories(dir);
    return dir;
}

std::filesystem::path make_temp_path(const std::string& name) {
    return test_temp_dir() / name;
}

std::unique_ptr<vortex::SSTableReader> flush_memtable_to_sstable(
    const vortex::SkipListMemTable& table,
    const std::filesystem::path& path,
    vortex::SSTableOptions opts = {}) {
    vortex::SSTableBuilder builder(path, opts);
    VORTEX_CHECK(builder.open().ok());
    VORTEX_CHECK(builder.write_from_memtable(table).ok());
    VORTEX_CHECK(builder.finish().ok());

    std::unique_ptr<vortex::SSTableReader> reader;
    VORTEX_CHECK(vortex::SSTableReader::open(path, reader, opts).ok());
    return reader;
}

std::vector<ExpectedEntry> collect_all(vortex::MergeIterator& it) {
    std::vector<ExpectedEntry> out;
    for (it.seek_to_first(); it.valid(); it.next()) {
        out.push_back(ExpectedEntry{
            it.key().series_id,
            it.key().timestamp,
            it.key().sequence,
            it.entry_type(),
            std::string(it.value())
        });
    }
    VORTEX_CHECK(it.status().ok());
    return out;
}

/**
 * @brief Custom InternalIterator that emits scripted entries and injects an error at a chosen step.
 */
class FailingIterator final : public vortex::InternalIterator {
public:
    FailingIterator(std::vector<ExpectedEntry> entries, size_t fail_at_index, vortex::Status err)
        : entries_(std::move(entries))
        , fail_at_index_(fail_at_index)
        , injected_error_(std::move(err)) {}

    [[nodiscard]] bool valid() const noexcept override {
        return positioned_ && idx_ < entries_.size() && status_.ok();
    }

    [[nodiscard]] vortex::Status status() const noexcept override { return status_; }

    void seek_to_first() override {
        status_ = vortex::Status::OK();
        idx_ = 0;
        positioned_ = true;
        check_fail();
    }

    void seek(const vortex::MemTableKey& target) override {
        status_ = vortex::Status::OK();
        positioned_ = true;
        idx_ = 0;
        while (idx_ < entries_.size()) {
            const vortex::MemTableKey k{
                entries_[idx_].series_id, entries_[idx_].timestamp, entries_[idx_].sequence};
            if (vortex::MemTableKey::compare(k, target) >= 0) {
                break;
            }
            ++idx_;
        }
        check_fail();
    }

    void next() override {
        if (!valid()) {
            return;
        }
        ++idx_;
        check_fail();
    }

    [[nodiscard]] const vortex::MemTableKey& key() const noexcept override { return current_key_; }
    [[nodiscard]] std::string_view value() const noexcept override { return entries_[idx_].value; }
    [[nodiscard]] vortex::EntryType entry_type() const noexcept override {
        return entries_[idx_].type;
    }

private:
    void check_fail() {
        if (idx_ == fail_at_index_) {
            status_ = injected_error_;
            positioned_ = false;
            return;
        }
        if (idx_ < entries_.size()) {
            current_key_ = vortex::MemTableKey{
                entries_[idx_].series_id, entries_[idx_].timestamp, entries_[idx_].sequence};
        }
    }

    std::vector<ExpectedEntry> entries_;
    size_t fail_at_index_{0};
    vortex::Status injected_error_{vortex::Status::OK()};
    size_t idx_{0};
    bool positioned_{false};
    vortex::MemTableKey current_key_{};
    vortex::Status status_{vortex::Status::OK()};
};

} // namespace

void test_empty_and_single_source() {
    std::cout << "[TEST] Running test_empty_and_single_source..." << std::endl;

    // 1. Zero sources & null filters
    {
        auto it = vortex::MergeIteratorBuilder()
                      .add_memtable(static_cast<const vortex::SkipListMemTable*>(nullptr))
                      .add_sstable(static_cast<const vortex::SSTableReader*>(nullptr))
                      .add_iterator(nullptr)
                      .build();
        VORTEX_CHECK(it.source_count() == 0);
        VORTEX_CHECK(!it.valid());
        it.seek_to_first();
        VORTEX_CHECK(!it.valid());
        VORTEX_CHECK(it.status().ok());
        it.seek_user_key(1, 100);
        VORTEX_CHECK(!it.valid());
        it.next(); // Safe no-op
        VORTEX_CHECK(it.status().ok());
    }

    // 2. Empty MemTable + Empty SSTable
    {
        vortex::SkipListMemTable empty_mem;
        auto empty_sst = flush_memtable_to_sstable(empty_mem, make_temp_path("empty.sst"));

        auto it = vortex::MergeIteratorBuilder()
                      .add_memtable(&empty_mem)
                      .add_sstable(empty_sst.get())
                      .build();
        VORTEX_CHECK(it.source_count() == 2);
        it.seek_to_first();
        VORTEX_CHECK(!it.valid());
        VORTEX_CHECK(it.status().ok());
        VORTEX_CHECK(it.active_source_count() == 0);
    }

    // 3. Single source deduplication & tombstone dropping (zero heap comparisons)
    {
        vortex::SkipListMemTable mem;
        VORTEX_CHECK(mem.put(1, 100, "v1", 1).ok());
        VORTEX_CHECK(mem.put(1, 100, "v2", 2).ok());
        VORTEX_CHECK(mem.put(1, 200, "dead", 3).ok());
        VORTEX_CHECK(mem.remove(1, 200, 4).ok());
        VORTEX_CHECK(mem.put(1, 300, "alive", 5).ok());

        auto it = vortex::MergeIteratorBuilder().add_memtable(&mem).build();
        const auto rows = collect_all(it);

        VORTEX_CHECK(rows.size() == 2);
        VORTEX_CHECK(rows[0].timestamp == 100 && rows[0].sequence == 2 && rows[0].value == "v2");
        VORTEX_CHECK(rows[1].timestamp == 300 && rows[1].sequence == 5 && rows[1].value == "alive");

        const auto st = it.stats();
        VORTEX_CHECK(st.entries_emitted == 2);
        VORTEX_CHECK(st.duplicates_skipped == 2);   // (1,100,1) + (1,200,3)
        VORTEX_CHECK(st.tombstones_filtered == 1);  // (1,200,4)
        VORTEX_CHECK(st.heap_comparisons == 0);     // Single source never runs sift_down
    }
}

void test_memtable_and_sstables_dedup_and_tombstones() {
    std::cout << "[TEST] Running test_memtable_and_sstables_dedup_and_tombstones..." << std::endl;

    vortex::BlockCacheOptions cache_opts;
    cache_opts.capacity_bytes = 256 * 1024;
    cache_opts.num_shards = 4;
    cache_opts.policy = vortex::EvictionPolicy::TwoQ;
    auto block_cache = std::make_shared<vortex::BlockCache>(cache_opts);

    vortex::SSTableOptions sst_opts;
    sst_opts.block_size = 256;
    sst_opts.index_block_size = 256;
    sst_opts.enable_two_level_index = true;
    sst_opts.block_cache = block_cache;

    // Layer 3 (Oldest): L1 SSTable
    vortex::SkipListMemTable l1_mem;
    VORTEX_CHECK(l1_mem.put(1, 100, "l1_val_100", 1).ok());
    VORTEX_CHECK(l1_mem.put(1, 200, "l1_val_200", 2).ok());
    VORTEX_CHECK(l1_mem.put(1, 300, "l1_val_300", 3).ok());
    VORTEX_CHECK(l1_mem.put(1, 400, "l1_val_400", 4).ok());
    VORTEX_CHECK(l1_mem.put(2, 100, "l1_s2_100", 5).ok());
    VORTEX_CHECK(l1_mem.put(9, 50, "l1_tie_seq0", 0).ok()); // Same-sequence tie test
    auto l1_sst = flush_memtable_to_sstable(l1_mem, make_temp_path("layer_l1.sst"), sst_opts);

    // Layer 2: L0 SSTable
    vortex::SkipListMemTable l0_mem;
    VORTEX_CHECK(l0_mem.put(1, 200, "l0_val_200", 10).ok());     // Overrides L1
    VORTEX_CHECK(l0_mem.remove(1, 300, 11).ok());                // Deletes L1 (1,300)
    VORTEX_CHECK(l0_mem.remove(1, 400, 12).ok());                // Deletes L1 (1,400), later resurrected
    VORTEX_CHECK(l0_mem.put(2, 200, "l0_s2_200", 13).ok());      // New key in L0
    auto l0_sst = flush_memtable_to_sstable(l0_mem, make_temp_path("layer_l0.sst"), sst_opts);

    // Layer 1: Immutable MemTable
    auto imm_mem = std::make_shared<vortex::SkipListMemTable>();
    VORTEX_CHECK(imm_mem->put(1, 200, "imm_val_200", 20).ok());  // Overrides L0 & L1
    VORTEX_CHECK(imm_mem->remove(1, 300, 21).ok());              // Duplicate newer tombstone
    VORTEX_CHECK(imm_mem->remove(2, 100, 22).ok());              // Deletes L1 (2,100)

    // Layer 0 (Newest): Active MemTable
    vortex::SkipListMemTable active_mem;
    VORTEX_CHECK(active_mem.put(1, 400, "active_resurrected_400", 30).ok()); // Resurrects deleted (1,400)
    VORTEX_CHECK(active_mem.remove(1, 100, 31).ok());                        // Deletes L1 (1,100)
    VORTEX_CHECK(active_mem.put(3, 500, "active_s3_500", 32).ok());          // New series
    VORTEX_CHECK(active_mem.put(9, 50, "active_tie_seq0", 0).ok());          // Wins seq=0 tie via source_index=0

    auto it = vortex::MergeIteratorBuilder()
                  .add_memtable(&active_mem)
                  .add_memtable(imm_mem)
                  .add_sstable(l0_sst.get())
                  .add_sstable(l1_sst.get())
                  .build();

    const auto rows = collect_all(it);
    VORTEX_CHECK(rows.size() == 5);

    // Expected live entries:
    // (1, 100): deleted by active seq=31
    // (1, 200): "imm_val_200" (seq=20)
    // (1, 300): deleted by imm seq=21 & l0 seq=11
    // (1, 400): "active_resurrected_400" (seq=30)
    // (2, 100): deleted by imm seq=22
    // (2, 200): "l0_s2_200" (seq=13)
    // (3, 500): "active_s3_500" (seq=32)
    // (9, 50):  "active_tie_seq0" (seq=0, source_index=0 beats source_index=3)
    VORTEX_CHECK(rows[0].series_id == 1 && rows[0].timestamp == 200 && rows[0].value == "imm_val_200");
    VORTEX_CHECK(rows[1].series_id == 1 && rows[1].timestamp == 400 && rows[1].value == "active_resurrected_400");
    VORTEX_CHECK(rows[2].series_id == 2 && rows[2].timestamp == 200 && rows[2].value == "l0_s2_200");
    VORTEX_CHECK(rows[3].series_id == 3 && rows[3].timestamp == 500 && rows[3].value == "active_s3_500");
    VORTEX_CHECK(rows[4].series_id == 9 && rows[4].timestamp == 50 && rows[4].value == "active_tie_seq0");

    const auto st = it.stats();
    VORTEX_CHECK(st.source_count == 4);
    VORTEX_CHECK(st.entries_emitted == 5);
    VORTEX_CHECK(st.tombstones_filtered == 3); // (1,100)@31, (1,300)@21, (2,100)@22
    // Shadowed older versions:
    // (1,100)@1, (1,200)@10, (1,200)@2, (1,300)@11, (1,300)@3,
    // (1,400)@12, (1,400)@4, (2,100)@5, (9,50)@0(l1) => 9 duplicates skipped
    VORTEX_CHECK(st.duplicates_skipped == 9);
    VORTEX_CHECK(st.entries_emitted + st.tombstones_filtered + st.duplicates_skipped == 17);
    VORTEX_CHECK(block_cache->stats().insertions > 0);
}

void test_compaction_modes_and_merge_into_sstable() {
    std::cout << "[TEST] Running test_compaction_modes_and_merge_into_sstable..." << std::endl;

    vortex::SkipListMemTable m_old;
    VORTEX_CHECK(m_old.put(1, 10, "old_10", 1).ok());
    VORTEX_CHECK(m_old.put(1, 20, "old_20", 2).ok());
    VORTEX_CHECK(m_old.remove(1, 30, 3).ok());
    auto sst_old = flush_memtable_to_sstable(m_old, make_temp_path("comp_old.sst"));

    vortex::SkipListMemTable m_new;
    VORTEX_CHECK(m_new.put(1, 10, "new_10", 10).ok());
    VORTEX_CHECK(m_new.remove(1, 20, 11).ok());
    VORTEX_CHECK(m_new.remove(1, 30, 12).ok());
    VORTEX_CHECK(m_new.put(1, 40, "new_40", 13).ok());
    auto sst_new = flush_memtable_to_sstable(m_new, make_temp_path("comp_new.sst"));

    // 1. Non-bottommost compaction: deduplicate_versions=true, drop_tombstones=false
    {
        vortex::MergeIteratorOptions opts;
        opts.deduplicate_versions = true;
        opts.drop_tombstones = false;

        auto it = vortex::MergeIteratorBuilder(opts)
                      .add_sstable(sst_new.get())
                      .add_sstable(sst_old.get())
                      .build();

        const auto out_path = make_temp_path("comp_non_bottom.sst");
        vortex::SSTableBuilder builder(out_path);
        VORTEX_CHECK(builder.open().ok());
        VORTEX_CHECK(vortex::merge_into_sstable(it, builder).ok());
        VORTEX_CHECK(builder.finish().ok());

        std::unique_ptr<vortex::SSTableReader> compacted;
        VORTEX_CHECK(vortex::SSTableReader::open(out_path, compacted).ok());
        VORTEX_CHECK(compacted->metadata().entry_count == 4);

        std::string val;
        bool is_del = false;
        VORTEX_CHECK(compacted->get(1, 10, val, &is_del).ok() && val == "new_10" && !is_del);
        // Tombstones at ts=20 and ts=30 MUST be preserved to shadow deeper levels
        VORTEX_CHECK(compacted->get(1, 20, val, &is_del).code() == vortex::StatusCode::NotFound && is_del);
        VORTEX_CHECK(compacted->get(1, 30, val, &is_del).code() == vortex::StatusCode::NotFound && is_del);
        VORTEX_CHECK(compacted->get(1, 40, val, &is_del).ok() && val == "new_40" && !is_del);
    }

    // 2. Bottommost compaction: deduplicate_versions=true, drop_tombstones=true
    {
        vortex::MergeIteratorOptions opts;
        opts.deduplicate_versions = true;
        opts.drop_tombstones = true;

        auto it = vortex::MergeIteratorBuilder(opts)
                      .add_sstable(sst_new.get())
                      .add_sstable(sst_old.get())
                      .build();

        const auto out_path = make_temp_path("comp_bottom.sst");
        vortex::SSTableBuilder builder(out_path);
        VORTEX_CHECK(builder.open().ok());
        VORTEX_CHECK(vortex::merge_into_sstable(it, builder).ok());
        VORTEX_CHECK(builder.finish().ok());

        std::unique_ptr<vortex::SSTableReader> compacted;
        VORTEX_CHECK(vortex::SSTableReader::open(out_path, compacted).ok());
        VORTEX_CHECK(compacted->metadata().entry_count == 2);

        std::string val;
        bool is_del = false;
        VORTEX_CHECK(compacted->get(1, 10, val, &is_del).ok() && val == "new_10" && !is_del);
        VORTEX_CHECK(compacted->get(1, 20, val, &is_del).code() == vortex::StatusCode::NotFound && !is_del);
        VORTEX_CHECK(compacted->get(1, 30, val, &is_del).code() == vortex::StatusCode::NotFound && !is_del);
        VORTEX_CHECK(compacted->get(1, 40, val, &is_del).ok() && val == "new_40" && !is_del);
    }

    // 3. Raw history mode: deduplicate_versions=false, drop_tombstones=false
    {
        vortex::MergeIteratorOptions opts;
        opts.deduplicate_versions = false;
        opts.drop_tombstones = false;

        auto it = vortex::MergeIteratorBuilder(opts)
                      .add_sstable(sst_new.get())
                      .add_sstable(sst_old.get())
                      .build();

        const auto rows = collect_all(it);
        VORTEX_CHECK(rows.size() == 7);
        VORTEX_CHECK(rows[0].timestamp == 10 && rows[0].sequence == 10 && rows[0].type == vortex::EntryType::Put);
        VORTEX_CHECK(rows[1].timestamp == 10 && rows[1].sequence == 1 && rows[1].type == vortex::EntryType::Put);
        VORTEX_CHECK(rows[2].timestamp == 20 && rows[2].sequence == 11 && rows[2].type == vortex::EntryType::Delete);
        VORTEX_CHECK(rows[3].timestamp == 20 && rows[3].sequence == 2 && rows[3].type == vortex::EntryType::Put);
        VORTEX_CHECK(rows[4].timestamp == 30 && rows[4].sequence == 12 && rows[4].type == vortex::EntryType::Delete);
        VORTEX_CHECK(rows[5].timestamp == 30 && rows[5].sequence == 3 && rows[5].type == vortex::EntryType::Delete);
        VORTEX_CHECK(rows[6].timestamp == 40 && rows[6].sequence == 13 && rows[6].type == vortex::EntryType::Put);
    }
}

void test_snapshot_isolation_and_range_bounds() {
    std::cout << "[TEST] Running test_snapshot_isolation_and_range_bounds..." << std::endl;

    // Split version history across 2 SSTables and 1 active MemTable
    vortex::SkipListMemTable m1;
    VORTEX_CHECK(m1.put(1, 100, "v1", 5).ok());
    VORTEX_CHECK(m1.put(1, 200, "a1", 8).ok());
    VORTEX_CHECK(m1.put(2, 100, "s2", 10).ok());
    auto sst1 = flush_memtable_to_sstable(m1, make_temp_path("snap_1.sst"));

    vortex::SkipListMemTable m2;
    VORTEX_CHECK(m2.put(1, 100, "v2", 12).ok());
    VORTEX_CHECK(m2.remove(1, 200, 15).ok());
    VORTEX_CHECK(m2.remove(1, 100, 20).ok());
    auto sst2 = flush_memtable_to_sstable(m2, make_temp_path("snap_2.sst"));

    vortex::SkipListMemTable active;
    VORTEX_CHECK(active.put(1, 300, "b1", 25).ok());
    VORTEX_CHECK(active.put(1, 100, "v3", 30).ok());

    auto run_at_snapshot = [&](uint64_t snap_seq) {
        vortex::MergeIteratorOptions opts;
        opts.snapshot_sequence = snap_seq;
        auto it = vortex::MergeIteratorBuilder(opts)
                      .add_memtable(&active)
                      .add_sstable(sst2.get())
                      .add_sstable(sst1.get())
                      .build();
        auto rows = collect_all(it);
        return std::make_pair(std::move(rows), it.stats());
    };

    // Snapshot 10: sees v1, a1, s2 (all writes seq > 10 are invisible)
    {
        auto [rows, st] = run_at_snapshot(10);
        VORTEX_CHECK(rows.size() == 3);
        VORTEX_CHECK(rows[0].series_id == 1 && rows[0].timestamp == 100 && rows[0].value == "v1");
        VORTEX_CHECK(rows[1].series_id == 1 && rows[1].timestamp == 200 && rows[1].value == "a1");
        VORTEX_CHECK(rows[2].series_id == 2 && rows[2].timestamp == 100 && rows[2].value == "s2");
        VORTEX_CHECK(st.invisible_versions_skipped == 5);
    }

    // Snapshot 15: (1,100) is v2; (1,200) deleted at 15; (2,100) is s2
    {
        auto [rows, st] = run_at_snapshot(15);
        VORTEX_CHECK(rows.size() == 2);
        VORTEX_CHECK(rows[0].series_id == 1 && rows[0].timestamp == 100 && rows[0].value == "v2");
        VORTEX_CHECK(rows[1].series_id == 2 && rows[1].timestamp == 100 && rows[1].value == "s2");
        VORTEX_CHECK(st.invisible_versions_skipped == 3); // seq 30, 20, 25
    }

    // Snapshot 20: (1,100) deleted at 20, (1,200) deleted at 15, (1,300) not yet written -> only s2
    {
        auto [rows, st] = run_at_snapshot(20);
        VORTEX_CHECK(rows.size() == 1);
        VORTEX_CHECK(rows[0].series_id == 2 && rows[0].timestamp == 100 && rows[0].value == "s2");
        VORTEX_CHECK(st.tombstones_filtered == 2);
    }

    // Snapshot 30: (1,100) resurrected as v3, (1,300) is b1, (2,100) is s2
    {
        auto [rows, st] = run_at_snapshot(30);
        VORTEX_CHECK(rows.size() == 3);
        VORTEX_CHECK(rows[0].series_id == 1 && rows[0].timestamp == 100 && rows[0].value == "v3");
        VORTEX_CHECK(rows[1].series_id == 1 && rows[1].timestamp == 300 && rows[1].value == "b1");
        VORTEX_CHECK(rows[2].series_id == 2 && rows[2].timestamp == 100 && rows[2].value == "s2");
        VORTEX_CHECK(st.invisible_versions_skipped == 0);
    }

    // Half-open and inclusive upper bounds + repeated seek_user_key()
    {
        vortex::MergeIteratorOptions opts;
        opts.has_upper_bound = true;
        opts.upper_bound_series_id = 1;
        opts.upper_bound_timestamp = 300;
        opts.upper_bound_inclusive = false; // [start, (1,300))

        auto it = vortex::MergeIteratorBuilder(opts)
                      .add_memtable(&active)
                      .add_sstable(sst2.get())
                      .add_sstable(sst1.get())
                      .build();

        it.seek_user_key(1, 100);
        VORTEX_CHECK(it.valid());
        VORTEX_CHECK(it.key().series_id == 1 && it.key().timestamp == 100 && it.value() == "v3");
        it.next();
        // (1,200) is deleted, (1,300) hits exclusive upper bound -> end of scan
        VORTEX_CHECK(!it.valid());
        VORTEX_CHECK(it.status().ok());

        // Seeking directly to (1,200) (which is deleted) must skip straight past and hit upper bound
        it.seek_user_key(1, 200);
        VORTEX_CHECK(!it.valid());
        VORTEX_CHECK(it.status().ok());
    }

    // Inclusive upper bound [(1,100), (1,300)]
    {
        vortex::MergeIteratorOptions opts;
        opts.has_upper_bound = true;
        opts.upper_bound_series_id = 1;
        opts.upper_bound_timestamp = 300;
        opts.upper_bound_inclusive = true;

        auto it = vortex::MergeIteratorBuilder(opts)
                      .add_memtable(&active)
                      .add_sstable(sst2.get())
                      .add_sstable(sst1.get())
                      .build();

        const auto rows = collect_all(it);
        VORTEX_CHECK(rows.size() == 2);
        VORTEX_CHECK(rows[0].series_id == 1 && rows[0].timestamp == 100 && rows[0].value == "v3");
        VORTEX_CHECK(rows[1].series_id == 1 && rows[1].timestamp == 300 && rows[1].value == "b1");
    }
}

void test_flush_coordinator_integration_and_error_propagation() {
    std::cout << "[TEST] Running test_flush_coordinator_integration_and_error_propagation..." << std::endl;

    // 1. Live FlushCoordinator with simultaneous active MemTable + pending immutable snapshot + SSTable
    {
        const auto base_sst_path = make_temp_path("fc_base.sst");
        std::unique_ptr<vortex::SSTableReader> base_sst;

        std::mutex barrier_mu;
        std::condition_variable barrier_cv;
        bool second_flush_entered = false;
        bool allow_second_flush_finish = false;

        vortex::FlushCoordinatorOptions fc_opts;
        fc_opts.max_memtable_bytes = 1024 * 1024;
        fc_opts.max_immutable_queue = 4;

        vortex::FlushCoordinator coordinator(
            fc_opts,
            [&](const vortex::MemTableSnapshot& snap) -> vortex::Status {
                if (snap.snapshot_id == 1) {
                    vortex::SSTableBuilder builder(base_sst_path);
                    vortex::Status s = builder.open();
                    if (!s.ok()) return s;
                    s = builder.write_from_memtable(*snap.memtable);
                    if (!s.ok()) return s;
                    return builder.finish();
                }
                std::unique_lock<std::mutex> lk(barrier_mu);
                second_flush_entered = true;
                barrier_cv.notify_all();
                barrier_cv.wait(lk, [&]() { return allow_second_flush_finish; });
                return vortex::Status::OK();
            });

        // Snapshot 1: write baseline keys (seq 1..3) and flush them to disk as an SSTable
        VORTEX_CHECK(coordinator.put(1, 10, "sst_10").ok());
        VORTEX_CHECK(coordinator.put(1, 20, "sst_20").ok());
        VORTEX_CHECK(coordinator.put(1, 30, "sst_30").ok());
        uint64_t snap1_id = 0;
        VORTEX_CHECK(coordinator.freeze_active(&snap1_id).ok());
        VORTEX_CHECK(snap1_id == 1);
        VORTEX_CHECK(coordinator.wait_for_flush(snap1_id).ok());
        VORTEX_CHECK(vortex::SSTableReader::open(base_sst_path, base_sst).ok());

        // Snapshot 2: write newer keys (seq 4..5), then freeze -> held in flight on barrier
        VORTEX_CHECK(coordinator.put(1, 20, "imm_20").ok());
        VORTEX_CHECK(coordinator.remove(1, 30).ok());
        uint64_t snap2_id = 0;
        VORTEX_CHECK(coordinator.freeze_active(&snap2_id).ok());
        VORTEX_CHECK(snap2_id == 2);

        {
            std::unique_lock<std::mutex> lk(barrier_mu);
            barrier_cv.wait(lk, [&]() { return second_flush_entered; });
        }

        // Active MemTable: write newest entries (seq 6..7) while snapshot 2 is still pending
        VORTEX_CHECK(coordinator.put(1, 40, "active_40").ok());
        VORTEX_CHECK(coordinator.put(1, 20, "active_20").ok());

        // Capture active + immutable MemTables together with base SSTable
        auto it = vortex::MergeIteratorBuilder()
                      .add_flush_coordinator(coordinator)
                      .add_sstable(base_sst.get())
                      .build();
        VORTEX_CHECK(it.source_count() == 3); // active + 1 immutable + 1 SSTable

        // Allow background flush to complete BEFORE we even start iterating!
        // Shared ownership in MemTableIteratorAdapter must keep the frozen MemTable valid.
        {
            std::lock_guard<std::mutex> lk(barrier_mu);
            allow_second_flush_finish = true;
        }
        barrier_cv.notify_all();
        VORTEX_CHECK(coordinator.wait_for_flush(snap2_id).ok());

        const auto rows = collect_all(it);
        VORTEX_CHECK(rows.size() == 3);
        VORTEX_CHECK(rows[0].timestamp == 10 && rows[0].value == "sst_10");
        VORTEX_CHECK(rows[1].timestamp == 20 && rows[1].value == "active_20");
        VORTEX_CHECK(rows[2].timestamp == 40 && rows[2].value == "active_40");
        // Note: (1,30) was deleted by the frozen immutable snapshot (seq 5 > sst seq 3)!

        coordinator.shutdown();
    }

    // 2. Mid-stream error propagation from a custom failing child iterator
    {
        vortex::SkipListMemTable good_mem;
        VORTEX_CHECK(good_mem.put(1, 10, "ok_10", 1).ok());
        VORTEX_CHECK(good_mem.put(1, 30, "ok_30", 2).ok());

        std::vector<ExpectedEntry> failing_entries = {
            {1, 20, 5, vortex::EntryType::Put, "ok_20"},
            {1, 40, 6, vortex::EntryType::Put, "unreachable"}
        };
        auto failing_it = std::make_unique<FailingIterator>(
            std::move(failing_entries),
            1,
            vortex::Status::Corruption("injected mid-stream block corruption"));

        auto it = vortex::MergeIteratorBuilder()
                      .add_memtable(&good_mem)
                      .add_iterator(std::move(failing_it))
                      .build();

        it.seek_to_first();
        VORTEX_CHECK(it.valid() && it.key().timestamp == 10);
        it.next();
        VORTEX_CHECK(it.valid() && it.key().timestamp == 20);
        it.next(); // Advances failing_it onto fail_at_index=1 -> must surface Corruption!
        VORTEX_CHECK(!it.valid());
        VORTEX_CHECK(it.status().code() == vortex::StatusCode::Corruption);
    }

    // 3. Real SSTable CRC32-C corruption mid-iteration propagation
    {
        vortex::SSTableOptions opts;
        opts.block_size = 128; // Force multiple data blocks
        opts.verify_checksums_on_read = true;

        vortex::SkipListMemTable mem;
        for (uint64_t i = 0; i < 40; ++i) {
            VORTEX_CHECK(mem.put(1, i * 10, "payload_" + std::to_string(i), i + 1).ok());
        }
        const auto corrupt_path = make_temp_path("corrupt_mid_merge.sst");
        {
            vortex::SSTableBuilder builder(corrupt_path, opts);
            VORTEX_CHECK(builder.open().ok());
            VORTEX_CHECK(builder.write_from_memtable(mem).ok());
            VORTEX_CHECK(builder.finish().ok());
            VORTEX_CHECK(builder.metadata().data_block_count >= 3);
        }

        // Flip a byte inside the first data block payload (offset 16 is well inside block 0)
        {
            std::fstream f(corrupt_path, std::ios::in | std::ios::out | std::ios::binary);
            VORTEX_CHECK(f.is_open());
            f.seekg(16);
            char b = 0;
            f.read(&b, 1);
            b ^= static_cast<char>(0xFF);
            f.seekp(16);
            f.write(&b, 1);
            f.flush();
        }

        // Opening succeeds because footer/index/meta are intact, but iterating block 0 fails CRC32-C!
        std::unique_ptr<vortex::SSTableReader> corrupt_reader;
        VORTEX_CHECK(vortex::SSTableReader::open(corrupt_path, corrupt_reader, opts).ok());

        vortex::SkipListMemTable live_mem;
        VORTEX_CHECK(live_mem.put(1, 5, "live", 100).ok());

        auto it = vortex::MergeIteratorBuilder()
                      .add_memtable(&live_mem)
                      .add_sstable(corrupt_reader.get())
                      .build();

        it.seek_to_first();
        VORTEX_CHECK(!it.valid());
        VORTEX_CHECK(it.status().code() == vortex::StatusCode::Corruption);
    }
}

void test_kway_scale_merge_16_sstables() {
    std::cout << "[TEST] Running test_kway_scale_merge_16_sstables..." << std::endl;

    constexpr size_t kNumSSTables = 16;
    constexpr uint64_t kSeriesCount = 8;
    constexpr uint64_t kTimestampsPerSeries = 120;

    // Ground-truth oracle mapping (series_id, timestamp) -> optional<value> (nullopt = deleted)
    using UserKey = std::pair<uint64_t, vortex::Timestamp>;
    std::map<UserKey, std::optional<std::string>> oracle;

    vortex::BlockCacheOptions cache_opts;
    cache_opts.capacity_bytes = 512 * 1024;
    cache_opts.num_shards = 8;
    auto block_cache = std::make_shared<vortex::BlockCache>(cache_opts);

    vortex::SSTableOptions sst_opts;
    sst_opts.block_size = 512;
    sst_opts.index_block_size = 512;
    sst_opts.block_cache = block_cache;

    std::vector<std::unique_ptr<vortex::SSTableReader>> sstables;
    sstables.reserve(kNumSSTables);

    uint64_t seq = 1;
    uint64_t total_raw_entries = 0;

    // Build 16 overlapping SSTables (oldest to newest) with updates and periodic tombstones
    for (size_t t = 0; t < kNumSSTables; ++t) {
        vortex::SkipListMemTable temp_mem;
        for (uint64_t s = 1; s <= kSeriesCount; ++s) {
            for (uint64_t idx = 0; idx < kTimestampsPerSeries; ++idx) {
                // Deterministic pseudo-random subset (~45% density per table) to create heavy overlap
                const uint64_t hash = (t * 2654435761ULL) ^ (s * 40503ULL) ^ (idx * 11400714819323198485ULL);
                if ((hash % 11ULL) >= 5ULL) {
                    continue;
                }
                const vortex::Timestamp ts = idx * 100ULL;
                const bool is_delete = ((hash / 11ULL) % 7ULL) == 0ULL;
                if (is_delete) {
                    VORTEX_CHECK(temp_mem.remove(s, ts, seq).ok());
                    oracle[{s, ts}] = std::nullopt;
                } else {
                    std::string val = "t" + std::to_string(t) + "_s" + std::to_string(s) +
                                      "_ts" + std::to_string(ts) + "_seq" + std::to_string(seq);
                    VORTEX_CHECK(temp_mem.put(s, ts, val, seq).ok());
                    oracle[{s, ts}] = std::move(val);
                }
                ++seq;
                ++total_raw_entries;
            }
        }
        auto reader = flush_memtable_to_sstable(
            temp_mem,
            make_temp_path("kway_" + std::to_string(t) + ".sst"),
            sst_opts);
        sstables.push_back(std::move(reader));
    }

    // Add 17th source: active MemTable with final hot overwrites & tombstones
    vortex::SkipListMemTable active_mem;
    for (uint64_t s = 1; s <= kSeriesCount; ++s) {
        for (uint64_t idx = 0; idx < kTimestampsPerSeries; idx += 5) {
            const vortex::Timestamp ts = idx * 100ULL;
            if ((idx + s) % 4 == 0) {
                VORTEX_CHECK(active_mem.remove(s, ts, seq).ok());
                oracle[{s, ts}] = std::nullopt;
            } else {
                std::string val = "active_s" + std::to_string(s) + "_seq" + std::to_string(seq);
                VORTEX_CHECK(active_mem.put(s, ts, val, seq).ok());
                oracle[{s, ts}] = std::move(val);
            }
            ++seq;
            ++total_raw_entries;
        }
    }

    // Build expected live vector from oracle
    std::vector<std::pair<UserKey, std::string>> expected_live;
    for (const auto& [uk, opt_val] : oracle) {
        if (opt_val.has_value()) {
            expected_live.emplace_back(uk, *opt_val);
        }
    }

    // Add sources newest -> oldest (active MemTable + 16 SSTables reversed)
    vortex::MergeIteratorBuilder builder;
    builder.add_memtable(&active_mem);
    for (auto it = sstables.rbegin(); it != sstables.rend(); ++it) {
        builder.add_sstable(it->get());
    }
    auto merge_it = builder.build();
    VORTEX_CHECK(merge_it.source_count() == kNumSSTables + 1);

    // 1. Full 17-way scan verification against oracle
    const auto actual = collect_all(merge_it);
    VORTEX_CHECK(actual.size() == expected_live.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        VORTEX_CHECK(actual[i].series_id == expected_live[i].first.first);
        VORTEX_CHECK(actual[i].timestamp == expected_live[i].first.second);
        VORTEX_CHECK(actual[i].type == vortex::EntryType::Put);
        VORTEX_CHECK(actual[i].value == expected_live[i].second);
    }

    // Verify exact raw-entry accounting invariant
    const auto st = merge_it.stats();
    VORTEX_CHECK(st.entries_emitted == expected_live.size());
    VORTEX_CHECK(st.entries_emitted + st.duplicates_skipped + st.tombstones_filtered == total_raw_entries);
    VORTEX_CHECK(st.heap_comparisons > 0);

    // 2. Verify seek_user_key() probes across the 17-way merge
    for (size_t probe = 0; probe < expected_live.size(); probe += 17) {
        const auto& [target_uk, expected_val] = expected_live[probe];
        merge_it.seek_user_key(target_uk.first, target_uk.second);
        VORTEX_CHECK(merge_it.valid());
        VORTEX_CHECK(merge_it.key().series_id == target_uk.first);
        VORTEX_CHECK(merge_it.key().timestamp == target_uk.second);
        VORTEX_CHECK(merge_it.value() == expected_val);

        if (probe + 1 < expected_live.size()) {
            merge_it.next();
            VORTEX_CHECK(merge_it.valid());
            VORTEX_CHECK(merge_it.key().series_id == expected_live[probe + 1].first.first);
            VORTEX_CHECK(merge_it.key().timestamp == expected_live[probe + 1].first.second);
            VORTEX_CHECK(merge_it.value() == expected_live[probe + 1].second);
        }
    }

    // Seek past the end of all keys
    merge_it.seek_user_key(kSeriesCount + 100, 0);
    VORTEX_CHECK(!merge_it.valid());
    VORTEX_CHECK(merge_it.status().ok());

    std::cout << "  -> 17-way merge verified: " << total_raw_entries << " raw entries -> "
              << st.entries_emitted << " live, " << st.duplicates_skipped << " duplicates skipped, "
              << st.tombstones_filtered << " tombstones filtered (" << st.heap_comparisons
              << " heap comparisons)." << std::endl;
}

int main() {
    std::cout << "=== VortexDB Day 11: Multi-Way SSTable Merge Iterator Test Suite ===" << std::endl;

    test_empty_and_single_source();
    test_memtable_and_sstables_dedup_and_tombstones();
    test_compaction_modes_and_merge_into_sstable();
    test_snapshot_isolation_and_range_bounds();
    test_flush_coordinator_integration_and_error_propagation();
    test_kway_scale_merge_16_sstables();

    std::error_code ec;
    std::filesystem::remove_all(test_temp_dir(), ec);

    std::cout << "=== ALL DAY 11 MERGE ITERATOR TESTS PASSED! ===" << std::endl;
    return 0;
}
