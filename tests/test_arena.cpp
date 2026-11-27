#include "vortex/vortex.hpp"
#include <iostream>
#include <cassert>
#include <cstring>
#include <vector>
#include <chrono>

using namespace vortex;

// Simple test framework macro without third-party dependencies
#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " - " << msg << std::endl; \
            return false; \
        } \
    } while (0)

#define RUN_TEST(fn) \
    do { \
        std::cout << "[RUN ] " << #fn << "..." << std::flush; \
        if (fn()) { \
            std::cout << " [PASSED]" << std::endl; \
        } else { \
            std::cout << " [FAILED]" << std::endl; \
            all_passed = false; \
        } \
    } while (0)

bool test_basic_allocation() {
    ArenaAllocator arena(4096);
    TEST_ASSERT(arena.bytes_allocated() >= 4096, "Initial chunk allocation failed");
    TEST_ASSERT(arena.bytes_used() == 0, "Initial used bytes must be 0");

    void* p1 = arena.allocate(128);
    TEST_ASSERT(p1 != nullptr, "p1 is null");
    TEST_ASSERT(reinterpret_cast<uintptr_t>(p1) % CACHE_LINE_SIZE == 0, "p1 not cache-line aligned");

    std::memset(p1, 0xAA, 128);
    uint8_t* bytes = static_cast<uint8_t*>(p1);
    for (size_t i = 0; i < 128; ++i) {
        TEST_ASSERT(bytes[i] == 0xAA, "Memory write corruption");
    }

    return true;
}

bool test_alignment_variations() {
    ArenaAllocator arena(8192);

    for (size_t align : {8, 16, 32, 64, 128, 256}) {
        void* ptr = arena.allocate(77, align);
        TEST_ASSERT(ptr != nullptr, "Allocation failed for alignment");
        TEST_ASSERT(reinterpret_cast<uintptr_t>(ptr) % align == 0, "Pointer not aligned to requested boundary");
    }

    return true;
}

struct Point3D {
    float x, y, z;
    uint32_t id;
    Point3D(float x_, float y_, float z_, uint32_t id_) : x(x_), y(y_), z(z_), id(id_) {}
};

bool test_object_and_array_allocation() {
    ArenaAllocator arena(4096);

    Point3D* pt = arena.allocate_object<Point3D>(1.5f, 2.5f, 3.5f, 42);
    TEST_ASSERT(pt != nullptr, "Point allocation failed");
    TEST_ASSERT(pt->x == 1.5f && pt->y == 2.5f && pt->z == 3.5f && pt->id == 42, "Point values mismatch");

    constexpr size_t ARRAY_SIZE = 100;
    uint64_t* arr = arena.allocate_array<uint64_t>(ARRAY_SIZE);
    TEST_ASSERT(arr != nullptr, "Array allocation failed");
    for (size_t i = 0; i < ARRAY_SIZE; ++i) {
        arr[i] = i * 100;
    }
    for (size_t i = 0; i < ARRAY_SIZE; ++i) {
        TEST_ASSERT(arr[i] == i * 100, "Array element mismatch");
    }

    return true;
}

bool test_huge_allocation_and_chunk_growth() {
    // 16 KB default chunk
    ArenaAllocator arena(16 * 1024);
    size_t initial_chunks = arena.chunk_count();
    TEST_ASSERT(initial_chunks == 1, "Expected 1 initial chunk");

    // Allocate 1 MB block (exceeds chunk capacity)
    constexpr size_t HUGE_SIZE = 1024 * 1024;
    void* huge_ptr = arena.allocate(HUGE_SIZE);
    TEST_ASSERT(huge_ptr != nullptr, "Huge allocation failed");
    TEST_ASSERT(arena.chunk_count() > initial_chunks, "Chunk count did not grow for huge allocation");
    TEST_ASSERT(arena.bytes_allocated() >= HUGE_SIZE, "Total allocated does not account for huge chunk");

    std::memset(huge_ptr, 0x77, HUGE_SIZE);
    uint8_t* b = static_cast<uint8_t*>(huge_ptr);
    TEST_ASSERT(b[0] == 0x77 && b[HUGE_SIZE - 1] == 0x77, "Huge memory corruption");

    return true;
}

bool test_reset_and_reuse() {
    ArenaAllocator arena(4096);

    void* p1 = arena.allocate(1000);
    void* p2 = arena.allocate(2000);
    TEST_ASSERT(p1 != nullptr && p2 != nullptr, "Initial allocations failed");
    size_t used_before = arena.bytes_used();
    TEST_ASSERT(used_before >= 3000, "Bytes used should reflect allocations");

    arena.reset();
    TEST_ASSERT(arena.bytes_used() == 0, "Bytes used must be 0 after reset");

    // Allocate again into the already-allocated chunks
    void* p3 = arena.allocate(1500);
    TEST_ASSERT(p3 != nullptr, "Allocation after reset failed");
    TEST_ASSERT(arena.bytes_used() >= 1500, "Used count after reset incorrect");

    return true;
}

bool test_stress_allocations() {
    ArenaAllocator arena(32 * 1024);
    constexpr size_t NUM_ALLOCS = 50000;
    std::vector<void*> ptrs;
    ptrs.reserve(NUM_ALLOCS);

    auto start = std::chrono::high_resolution_clock::now();

    for (size_t i = 0; i < NUM_ALLOCS; ++i) {
        size_t sz = 16 + (i % 64);
        void* p = arena.allocate(sz, 16);
        TEST_ASSERT(p != nullptr, "Stress allocation returned null");
        ptrs.push_back(p);
    }

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << " (" << NUM_ALLOCS << " allocs in " << ms << " ms)" << std::flush;
    return true;
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << " VortexDB - Arena Allocator Test Suite" << std::endl;
    std::cout << "========================================" << std::endl;

    bool all_passed = true;

    RUN_TEST(test_basic_allocation);
    RUN_TEST(test_alignment_variations);
    RUN_TEST(test_object_and_array_allocation);
    RUN_TEST(test_huge_allocation_and_chunk_growth);
    RUN_TEST(test_reset_and_reuse);
    RUN_TEST(test_stress_allocations);

    std::cout << "========================================" << std::endl;
    if (all_passed) {
        std::cout << ">>> ALL ARENA TESTS PASSED! <<<" << std::endl;
        return 0;
    } else {
        std::cerr << ">>> SOME TESTS FAILED! <<<" << std::endl;
        return 1;
    }
}
