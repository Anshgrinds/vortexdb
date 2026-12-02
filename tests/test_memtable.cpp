#include "vortex/vortex.hpp"
#include <atomic>
#include <cstdlib>
#include <iostream>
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

void test_memtable_basic_crud() {
    std::cout << "[TEST] Running test_memtable_basic_crud..." << std::endl;

    vortex::SkipListMemTable mt;
    VORTEX_CHECK(mt.entry_count() == 0);

    VORTEX_CHECK(mt.put(101, 1000, "temp=23.5", 1).ok());
    VORTEX_CHECK(mt.put(101, 2000, "temp=24.0", 2).ok());
    VORTEX_CHECK(mt.put(102, 1000, "humidity=60%", 3).ok());

    VORTEX_CHECK(mt.entry_count() == 3);
    VORTEX_CHECK(mt.min_sequence() == 1);
    VORTEX_CHECK(mt.max_sequence() == 3);

    std::string val;
    bool deleted = false;
    VORTEX_CHECK(mt.get(101, 1000, val, &deleted));
    VORTEX_CHECK(!deleted);
    VORTEX_CHECK(val == "temp=23.5");

    VORTEX_CHECK(mt.get(101, 2000, val, &deleted));
    VORTEX_CHECK(!deleted);
    VORTEX_CHECK(val == "temp=24.0");

    VORTEX_CHECK(mt.get(102, 1000, val, &deleted));
    VORTEX_CHECK(!deleted);
    VORTEX_CHECK(val == "humidity=60%");

    VORTEX_CHECK(!mt.get(999, 1000, val, &deleted));
    VORTEX_CHECK(!mt.contains(101, 9999));
    VORTEX_CHECK(mt.contains(101, 1000));

    std::cout << "  -> test_memtable_basic_crud PASSED." << std::endl;
}

void test_memtable_versioning_and_tombstones() {
    std::cout << "[TEST] Running test_memtable_versioning_and_tombstones..." << std::endl;

    vortex::SkipListMemTable mt;
    VORTEX_CHECK(mt.put(1, 500, "v1", 10).ok());
    VORTEX_CHECK(mt.put(1, 500, "v2", 20).ok());

    // Duplicate exact sequence should be rejected
    VORTEX_CHECK(mt.put(1, 500, "dup", 20).code() == vortex::StatusCode::AlreadyExists);

    std::string val;
    bool deleted = false;
    VORTEX_CHECK(mt.get(1, 500, val, &deleted));
    VORTEX_CHECK(!deleted);
    VORTEX_CHECK(val == "v2");

    // Insert tombstone at higher sequence
    VORTEX_CHECK(mt.remove(1, 500, 30).ok());
    VORTEX_CHECK(mt.get(1, 500, val, &deleted));
    VORTEX_CHECK(deleted);
    VORTEX_CHECK(val.empty());
    VORTEX_CHECK(!mt.contains(1, 500));

    // Re-insert after tombstone at even higher sequence
    VORTEX_CHECK(mt.put(1, 500, "v3_resurrected", 40).ok());
    VORTEX_CHECK(mt.get(1, 500, val, &deleted));
    VORTEX_CHECK(!deleted);
    VORTEX_CHECK(val == "v3_resurrected");
    VORTEX_CHECK(mt.contains(1, 500));

    std::cout << "  -> test_memtable_versioning_and_tombstones PASSED." << std::endl;
}

void test_memtable_ordered_iterator() {
    std::cout << "[TEST] Running test_memtable_ordered_iterator..." << std::endl;

    vortex::SkipListMemTable mt;
    // Insert out of order
    VORTEX_CHECK(mt.put(3, 300, "s3_t300", 1).ok());
    VORTEX_CHECK(mt.put(1, 200, "s1_t200", 2).ok());
    VORTEX_CHECK(mt.put(2, 100, "s2_t100", 3).ok());
    VORTEX_CHECK(mt.put(1, 100, "s1_t100", 4).ok());
    VORTEX_CHECK(mt.put(2, 200, "s2_t200", 5).ok());

    auto it = mt.new_iterator();
    it.seek_to_first();

    std::vector<std::string> observed;
    while (it.valid()) {
        observed.emplace_back(it.value());
        it.next();
    }

    VORTEX_CHECK(observed.size() == 5);
    VORTEX_CHECK(observed[0] == "s1_t100");
    VORTEX_CHECK(observed[1] == "s1_t200");
    VORTEX_CHECK(observed[2] == "s2_t100");
    VORTEX_CHECK(observed[3] == "s2_t200");
    VORTEX_CHECK(observed[4] == "s3_t300");

    // Seek to (2, 150) should land on (2, 200)
    it.seek(vortex::MemTableKey{2, 150, UINT64_MAX});
    VORTEX_CHECK(it.valid());
    VORTEX_CHECK(it.key().series_id == 2);
    VORTEX_CHECK(it.key().timestamp == 200);
    VORTEX_CHECK(it.value() == "s2_t200");

    std::cout << "  -> test_memtable_ordered_iterator PASSED." << std::endl;
}

void test_memtable_concurrent_readers_single_writer() {
    std::cout << "[TEST] Running test_memtable_concurrent_readers_single_writer..." << std::endl;

    vortex::SkipListMemTable mt(16 * 1024);
    constexpr int kNumEntries = 5000;
    std::atomic<int> written_count{0};
    std::atomic<bool> writer_done{false};

    std::thread writer([&]() {
        for (int i = 0; i < kNumEntries; ++i) {
            const uint64_t sid = static_cast<uint64_t>(i % 10);
            const vortex::Timestamp ts = static_cast<vortex::Timestamp>(i);
            const std::string val = "payload_" + std::to_string(i);
            VORTEX_CHECK(mt.put(sid, ts, val, static_cast<uint64_t>(i + 1)).ok());
            written_count.store(i + 1, std::memory_order_release);
        }
        writer_done.store(true, std::memory_order_release);
    });

    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&]() {
            std::string val;
            while (!writer_done.load(std::memory_order_acquire)) {
                const int up_to = written_count.load(std::memory_order_acquire);
                if (up_to > 0) {
                    const int idx = up_to - 1;
                    const uint64_t sid = static_cast<uint64_t>(idx % 10);
                    const vortex::Timestamp ts = static_cast<vortex::Timestamp>(idx);
                    bool found = mt.get(sid, ts, val);
                    VORTEX_CHECK(found);
                    VORTEX_CHECK(val == "payload_" + std::to_string(idx));
                }
            }
        });
    }

    writer.join();
    for (auto& t : readers) {
        t.join();
    }

    VORTEX_CHECK(mt.entry_count() == static_cast<size_t>(kNumEntries));
    VORTEX_CHECK(mt.approximate_memory_usage() > 0);

    std::cout << "  -> test_memtable_concurrent_readers_single_writer PASSED." << std::endl;
}

int main() {
    std::cout << "=========================================" << std::endl;
    std::cout << " VortexDB SkipList MemTable Test Suite   " << std::endl;
    std::cout << "=========================================" << std::endl;

    test_memtable_basic_crud();
    test_memtable_versioning_and_tombstones();
    test_memtable_ordered_iterator();
    test_memtable_concurrent_readers_single_writer();

    std::cout << "\n[SUCCESS] All MemTable unit tests PASSED." << std::endl;
    return 0;
}
