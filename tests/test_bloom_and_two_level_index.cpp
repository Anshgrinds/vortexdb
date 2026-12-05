#include "vortex/vortex.hpp"
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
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
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day7_tests";
    std::filesystem::create_directories(dir);
    return dir / name;
}

} // namespace

void test_murmurhash3_determinism_and_lengths() {
    std::cout << "[TEST] Running test_murmurhash3_determinism_and_lengths..." << std::endl;

    for (size_t len = 0; len <= 32; ++len) {
        std::string s(len, 'a');
        uint64_t h1[2]{0, 0};
        uint64_t h2[2]{0, 0};
        vortex::BloomFilter::murmurhash3_x64_128(s.data(), s.size(), 42, h1);
        vortex::BloomFilter::murmurhash3_x64_128(s.data(), s.size(), 42, h2);
        VORTEX_CHECK(h1[0] == h2[0] && h1[1] == h2[1]);

        if (len > 0) {
            s[len - 1] = 'b';
            uint64_t h3[2]{0, 0};
            vortex::BloomFilter::murmurhash3_x64_128(s.data(), s.size(), 42, h3);
            VORTEX_CHECK(h1[0] != h3[0] || h1[1] != h3[1]);
        }
    }
}

void test_bloom_filter_false_positive_rate() {
    std::cout << "[TEST] Running test_bloom_filter_false_positive_rate..." << std::endl;

    constexpr size_t kNumKeys = 10000;
    constexpr size_t kNegativeProbes = 20000;

    std::vector<std::string> keys;
    keys.reserve(kNumKeys);
    for (size_t i = 0; i < kNumKeys; ++i) {
        keys.push_back("present_key_" + std::to_string(i));
    }

    vortex::BloomFilter filter;
    filter.build(keys, 0.01);
    VORTEX_CHECK(!filter.empty());
    VORTEX_CHECK(filter.num_probes() >= 6 && filter.num_probes() <= 8);

    // Zero false negatives allowed
    for (const auto& k : keys) {
        VORTEX_CHECK(filter.may_contain(k));
    }

    // Measure empirical false positive rate on absent keys (target <= 1%)
    size_t false_positives = 0;
    for (size_t i = 0; i < kNegativeProbes; ++i) {
        const std::string probe = "absent_key_" + std::to_string(i);
        if (filter.may_contain(probe)) {
            ++false_positives;
        }
    }

    const double fpr = static_cast<double>(false_positives) / static_cast<double>(kNegativeProbes);
    std::cout << "       Empirical FPR: " << (fpr * 100.0) << "% (" << false_positives << "/"
              << kNegativeProbes << ")" << std::endl;
    // Allow minor statistical headroom above 1.0% (expected ~0.82%)
    VORTEX_CHECK(fpr <= 0.015);
}

void test_bloom_filter_serialization_and_corruption() {
    std::cout << "[TEST] Running test_bloom_filter_serialization_and_corruption..." << std::endl;

    std::vector<std::string> keys = {"alpha", "beta", "gamma", "delta"};
    vortex::BloomFilter writer;
    writer.build(keys, 0.01);

    vortex::BloomFilter reader;
    VORTEX_CHECK(reader.load(writer.serialized()).ok());
    for (const auto& k : keys) {
        VORTEX_CHECK(reader.may_contain(k));
    }

    // Corrupted / invalid payloads
    vortex::BloomFilter bad;
    VORTEX_CHECK(bad.load("x").code() == vortex::StatusCode::Corruption);
    std::string bad_probes(10, '\0');
    bad_probes.back() = 0; // k = 0 invalid
    VORTEX_CHECK(bad.load(bad_probes).code() == vortex::StatusCode::Corruption);
    bad_probes.back() = 31; // k > 30 invalid
    VORTEX_CHECK(bad.load(bad_probes).code() == vortex::StatusCode::Corruption);
}

void test_sstable_two_level_index_and_bloom_pruning() {
    std::cout << "[TEST] Running test_sstable_two_level_index_and_bloom_pruning..." << std::endl;

    const auto path = make_temp_path("test_two_level_bloom.sst");
    std::filesystem::remove(path);

    vortex::SSTableOptions opts;
    opts.block_size = 256;
    opts.index_block_size = 256;
    opts.block_restart_interval = 4;
    opts.enable_two_level_index = true;
    opts.enable_bloom_filter = true;
    opts.bloom_false_positive_rate = 0.01;

    constexpr uint64_t kSeriesCount = 8;
    constexpr uint64_t kPointsPerSeries = 100;

    {
        vortex::SSTableBuilder builder(path, opts);
        VORTEX_CHECK(builder.open().ok());

        for (uint64_t sid = 1; sid <= kSeriesCount; ++sid) {
            for (uint64_t ts = 0; ts < kPointsPerSeries; ++ts) {
                const vortex::MemTableKey key(sid, ts * 10, sid * 1000 + ts);
                const std::string val = "telemetry_" + std::to_string(sid) + "_" + std::to_string(ts);
                VORTEX_CHECK(builder.add(key, val).ok());
            }
        }
        VORTEX_CHECK(builder.finish().ok());
        VORTEX_CHECK(builder.metadata().index_partition_count > 1);
        VORTEX_CHECK(builder.metadata().bloom_filter_bytes > 0);
        VORTEX_CHECK(builder.metadata().bloom_filter_probes >= 6);
    }

    std::unique_ptr<vortex::SSTableReader> reader;
    VORTEX_CHECK(vortex::SSTableReader::open(path, reader, opts).ok());
    VORTEX_CHECK(reader->has_two_level_index());
    VORTEX_CHECK(reader->has_bloom_filter());
    VORTEX_CHECK(reader->metadata().entry_count == kSeriesCount * kPointsPerSeries);
    VORTEX_CHECK(reader->metadata().index_partition_count > 1);

    // Full scan across all Level-2 index partitions
    auto it = reader->new_iterator();
    it.seek_to_first();
    size_t count = 0;
    while (it.valid()) {
        ++count;
        it.next();
    }
    VORTEX_CHECK(it.status().ok());
    VORTEX_CHECK(count == kSeriesCount * kPointsPerSeries);

    // Seek across partition boundaries
    for (uint64_t sid : {1ULL, 4ULL, 8ULL}) {
        it.seek(vortex::MemTableKey(sid, 550, UINT64_MAX));
        VORTEX_CHECK(it.valid());
        vortex::MemTableKey mk;
        VORTEX_CHECK(it.memtable_key(mk).ok());
        VORTEX_CHECK(mk.series_id == sid && mk.timestamp == 550);
    }

    // Positive point lookups
    for (uint64_t sid = 1; sid <= kSeriesCount; ++sid) {
        std::string val;
        bool deleted = false;
        VORTEX_CHECK(reader->get(sid, 420, val, &deleted).ok());
        VORTEX_CHECK(!deleted);
        VORTEX_CHECK(val == ("telemetry_" + std::to_string(sid) + "_42"));
    }

    // Negative lookups should be pruned in O(1) by the Bloom filter
    constexpr size_t kNegativeLookups = 500;
    for (size_t i = 0; i < kNegativeLookups; ++i) {
        std::string val;
        VORTEX_CHECK(reader->get(1000 + i, 9999, val).code() == vortex::StatusCode::NotFound);
    }
    const uint64_t pruned = reader->bloom_pruned_lookups();
    std::cout << "       Bloom pruned negative lookups: " << pruned << "/" << kNegativeLookups
              << std::endl;
    VORTEX_CHECK(pruned >= 485);

    reader.reset();
    std::filesystem::remove(path);
}

int main() {
    test_murmurhash3_determinism_and_lengths();
    test_bloom_filter_false_positive_rate();
    test_bloom_filter_serialization_and_corruption();
    test_sstable_two_level_index_and_bloom_pruning();

    std::cout << "[PASS] All Bloom Filter & Two-Level Block Index unit tests passed!" << std::endl;
    return 0;
}
