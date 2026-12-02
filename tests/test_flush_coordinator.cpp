#include "vortex/vortex.hpp"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <mutex>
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

void test_manual_freeze_and_background_flush() {
    std::cout << "[TEST] Running test_manual_freeze_and_background_flush..." << std::endl;

    std::mutex flushed_mutex;
    std::vector<uint64_t> flushed_ids;
    std::vector<size_t> flushed_counts;
    std::atomic<size_t> total_iterated_entries{0};

    vortex::FlushCoordinatorOptions opts;
    opts.max_memtable_bytes = 1024 * 1024;

    vortex::FlushCoordinator coordinator(opts, [&](const vortex::MemTableSnapshot& snap) -> vortex::Status {
        size_t count = 0;
        auto it = snap.memtable->new_iterator();
        it.seek_to_first();
        while (it.valid()) {
            ++count;
            it.next();
        }
        VORTEX_CHECK(count == snap.entry_count);
        total_iterated_entries.fetch_add(count, std::memory_order_relaxed);

        std::lock_guard<std::mutex> lock(flushed_mutex);
        flushed_ids.push_back(snap.snapshot_id);
        flushed_counts.push_back(snap.entry_count);
        return vortex::Status::OK();
    });

    // Empty freeze should be a no-op
    uint64_t empty_id = 999;
    VORTEX_CHECK(coordinator.freeze_active(&empty_id).ok());
    VORTEX_CHECK(empty_id == 0);

    // Insert 50 entries and freeze
    for (int i = 0; i < 50; ++i) {
        VORTEX_CHECK(coordinator.put(1, static_cast<vortex::Timestamp>(i * 10), "val_" + std::to_string(i)).ok());
    }
    VORTEX_CHECK(coordinator.active_entry_count() == 50);

    uint64_t snap1 = 0;
    VORTEX_CHECK(coordinator.freeze_active(&snap1).ok());
    VORTEX_CHECK(snap1 == 1);
    VORTEX_CHECK(coordinator.active_entry_count() == 0);

    // Insert another 25 entries and overwrite one key
    for (int i = 0; i < 25; ++i) {
        VORTEX_CHECK(coordinator.put(2, static_cast<vortex::Timestamp>(i), "s2_" + std::to_string(i)).ok());
    }
    VORTEX_CHECK(coordinator.put(1, 0, "val_0_updated").ok());

    std::string val;
    VORTEX_CHECK(coordinator.get(1, 0, val));
    VORTEX_CHECK(val == "val_0_updated");

    VORTEX_CHECK(coordinator.wait_for_flush(snap1).ok());

    uint64_t snap2 = 0;
    VORTEX_CHECK(coordinator.freeze_active(&snap2).ok());
    VORTEX_CHECK(snap2 == 2);
    VORTEX_CHECK(coordinator.wait_for_flush().ok());

    const vortex::FlushStats st = coordinator.stats();
    VORTEX_CHECK(st.total_flushes_requested == 2);
    VORTEX_CHECK(st.total_flushes_completed == 2);
    VORTEX_CHECK(st.total_flushes_failed == 0);
    VORTEX_CHECK(st.total_entries_flushed == 76);
    VORTEX_CHECK(st.pending_snapshots == 0);
    VORTEX_CHECK(total_iterated_entries.load() == 76);
    {
        std::lock_guard<std::mutex> lock(flushed_mutex);
        VORTEX_CHECK(flushed_ids.size() == 2);
        VORTEX_CHECK(flushed_ids[0] == 1 && flushed_ids[1] == 2);
        VORTEX_CHECK(flushed_counts.size() == 2);
        VORTEX_CHECK(flushed_counts[0] == 50 && flushed_counts[1] == 26);
    }

    coordinator.shutdown();
    std::cout << "  -> test_manual_freeze_and_background_flush PASSED." << std::endl;
}

void test_auto_freeze_on_memory_threshold() {
    std::cout << "[TEST] Running test_auto_freeze_on_memory_threshold..." << std::endl;

    vortex::FlushCoordinatorOptions opts;
    opts.max_memtable_bytes = 2048; // Very small threshold to force multiple auto-freezes
    opts.arena_chunk_size = 4096;
    opts.max_immutable_queue = 4;

    std::atomic<uint64_t> callback_invocations{0};
    vortex::FlushCoordinator coordinator(opts, [&](const vortex::MemTableSnapshot& snap) -> vortex::Status {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        callback_invocations.fetch_add(1, std::memory_order_relaxed);
        VORTEX_CHECK(snap.entry_count > 0);
        return vortex::Status::OK();
    });

    for (int i = 0; i < 200; ++i) {
        const std::string big_val(64, static_cast<char>('A' + (i % 26)));
        VORTEX_CHECK(coordinator.put(static_cast<uint64_t>(i % 5), static_cast<vortex::Timestamp>(i), big_val).ok());
    }

    // Flush remaining active entries
    VORTEX_CHECK(coordinator.freeze_active().ok());
    VORTEX_CHECK(coordinator.wait_for_flush().ok());

    const vortex::FlushStats st = coordinator.stats();
    VORTEX_CHECK(st.total_flushes_completed >= 3);
    VORTEX_CHECK(st.total_entries_flushed == 200);
    VORTEX_CHECK(callback_invocations.load() == st.total_flushes_completed);

    std::cout << "  -> test_auto_freeze_on_memory_threshold PASSED." << std::endl;
}

void test_tombstone_and_read_across_snapshots() {
    std::cout << "[TEST] Running test_tombstone_and_read_across_snapshots..." << std::endl;

    std::atomic<bool> release_flush{false};
    vortex::FlushCoordinatorOptions opts;
    opts.max_memtable_bytes = 1024 * 1024;

    vortex::FlushCoordinator coordinator(opts, [&](const vortex::MemTableSnapshot&) -> vortex::Status {
        while (!release_flush.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return vortex::Status::OK();
    });

    VORTEX_CHECK(coordinator.put(7, 100, "initial").ok());
    VORTEX_CHECK(coordinator.freeze_active().ok());

    // While snapshot 1 is held in immutable queue, overwrite and then delete in active
    std::string val;
    bool deleted = false;
    VORTEX_CHECK(coordinator.get(7, 100, val, &deleted));
    VORTEX_CHECK(!deleted);
    VORTEX_CHECK(val == "initial");

    VORTEX_CHECK(coordinator.remove(7, 100).ok());
    VORTEX_CHECK(coordinator.get(7, 100, val, &deleted));
    VORTEX_CHECK(deleted);
    VORTEX_CHECK(val.empty());

    release_flush.store(true, std::memory_order_release);
    VORTEX_CHECK(coordinator.wait_for_flush().ok());

    std::cout << "  -> test_tombstone_and_read_across_snapshots PASSED." << std::endl;
}

void test_flush_error_propagation() {
    std::cout << "[TEST] Running test_flush_error_propagation..." << std::endl;

    vortex::FlushCoordinator coordinator({}, [](const vortex::MemTableSnapshot&) -> vortex::Status {
        return vortex::Status::IOError("Simulated disk full");
    });

    VORTEX_CHECK(coordinator.put(1, 1, "x").ok());
    uint64_t snap_id = 0;
    VORTEX_CHECK(coordinator.freeze_active(&snap_id).ok());

    vortex::Status st = coordinator.wait_for_flush(snap_id);
    VORTEX_CHECK(!st.ok());
    VORTEX_CHECK(st.code() == vortex::StatusCode::IOError);
    VORTEX_CHECK(coordinator.stats().total_flushes_failed == 1);

    std::cout << "  -> test_flush_error_propagation PASSED." << std::endl;
}

int main() {
    std::cout << "=========================================" << std::endl;
    std::cout << " VortexDB Flush Coordinator Test Suite   " << std::endl;
    std::cout << "=========================================" << std::endl;

    test_manual_freeze_and_background_flush();
    test_auto_freeze_on_memory_threshold();
    test_tombstone_and_read_across_snapshots();
    test_flush_error_propagation();

    std::cout << "\n[SUCCESS] All FlushCoordinator unit tests PASSED." << std::endl;
    return 0;
}
