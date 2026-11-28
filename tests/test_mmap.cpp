#include "vortex/vortex.hpp"
#include <cassert>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

void test_create_and_write(const fs::path& test_file) {
    std::cout << "[TEST] Running test_create_and_write..." << std::endl;

    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    constexpr size_t TEST_SIZE = 4096;
    vortex::MMapFile mfile;

    vortex::Status st = mfile.open(test_file, vortex::MMapAccess::CreateOrTruncate, TEST_SIZE);
    assert(st.ok());
    assert(mfile.is_open());
    assert(mfile.size() == TEST_SIZE);
    assert(mfile.access() == vortex::MMapAccess::CreateOrTruncate);
    assert(mfile.data() != nullptr);

    // Write magic signature
    const char magic[] = "VORTEX_MMAP_DAY_02";
    std::memcpy(mfile.data(), magic, sizeof(magic));

    // Write sequence of 64-bit integers
    uint64_t* int_ptr = reinterpret_cast<uint64_t*>(mfile.data() + 64);
    for (size_t i = 0; i < 100; ++i) {
        int_ptr[i] = 0xDEADBEEF00000000ULL + i;
    }

    // Flush synchronously
    st = mfile.flush(0, 0, true);
    assert(st.ok());

    mfile.close();
    assert(!mfile.is_open());
    assert(mfile.data() == nullptr);
    assert(mfile.size() == 0);
    assert(fs::exists(test_file));
    assert(fs::file_size(test_file) == TEST_SIZE);

    std::cout << "  -> test_create_and_write PASSED." << std::endl;
}

void test_read_existing(const fs::path& test_file) {
    std::cout << "[TEST] Running test_read_existing..." << std::endl;

    vortex::MMapFile mfile;
    vortex::Status st = mfile.open(test_file, vortex::MMapAccess::ReadOnly);
    assert(st.ok());
    assert(mfile.is_open());
    assert(mfile.size() == 4096);
    assert(mfile.access() == vortex::MMapAccess::ReadOnly);

    // Verify magic signature
    const char magic[] = "VORTEX_MMAP_DAY_02";
    assert(std::memcmp(mfile.data(), magic, sizeof(magic)) == 0);

    // Verify 64-bit integers
    const uint64_t* int_ptr = reinterpret_cast<const uint64_t*>(mfile.data() + 64);
    for (size_t i = 0; i < 100; ++i) {
        assert(int_ptr[i] == (0xDEADBEEF00000000ULL + i));
    }

    // Paging advice
    st = mfile.advise(vortex::MMapAdvice::Sequential);
    assert(st.ok());

    mfile.close();
    std::cout << "  -> test_read_existing PASSED." << std::endl;
}

void test_resize_grow_and_shrink(const fs::path& test_file) {
    std::cout << "[TEST] Running test_resize_grow_and_shrink..." << std::endl;

    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    vortex::MMapFile mfile;
    vortex::Status st = mfile.open(test_file, vortex::MMapAccess::CreateOrTruncate, 2048);
    assert(st.ok());
    assert(mfile.size() == 2048);

    // Write initial anchor payload at offset 0
    uint32_t* ptr32 = mfile.data_as<uint32_t>();
    ptr32[0] = 0xAA55AA55;
    ptr32[1] = 0x12345678;

    // Extend to 16 KB (16384 bytes)
    st = mfile.resize(16384);
    assert(st.ok());
    assert(mfile.size() == 16384);
    assert(fs::file_size(test_file) == 16384);

    // Verify original data survived extension
    ptr32 = mfile.data_as<uint32_t>();
    assert(ptr32[0] == 0xAA55AA55);
    assert(ptr32[1] == 0x12345678);

    // Write near the end of the extended boundary (offset 15000)
    uint64_t* high_ptr = reinterpret_cast<uint64_t*>(mfile.data() + 15000);
    *high_ptr = 0x9999888877776666ULL;

    st = mfile.flush(0, 0, true);
    assert(st.ok());

    // Shrink to 8192 bytes
    st = mfile.resize(8192);
    assert(st.ok());
    assert(mfile.size() == 8192);
    assert(fs::file_size(test_file) == 8192);

    // Verify initial data still intact
    ptr32 = mfile.data_as<uint32_t>();
    assert(ptr32[0] == 0xAA55AA55);
    assert(ptr32[1] == 0x12345678);

    mfile.close();
    std::cout << "  -> test_resize_grow_and_shrink PASSED." << std::endl;
}

void test_error_handling(const fs::path& non_existent_file, const fs::path& test_file) {
    std::cout << "[TEST] Running test_error_handling..." << std::endl;

    if (fs::exists(non_existent_file)) {
        fs::remove(non_existent_file);
    }

    vortex::MMapFile mfile;

    // 1. Opening non-existent file in ReadOnly must fail with NotFound or IOError
    vortex::Status st = mfile.open(non_existent_file, vortex::MMapAccess::ReadOnly);
    assert(!st.ok());
    assert(st.code() == vortex::StatusCode::NotFound || st.code() == vortex::StatusCode::IOError);
    assert(!mfile.is_open());

    // 2. Creating with initial_size = 0 must fail
    st = mfile.open(non_existent_file, vortex::MMapAccess::CreateOrTruncate, 0);
    assert(!st.ok());
    assert(st.code() == vortex::StatusCode::InvalidArgument);

    // 3. Resizing a ReadOnly mapping must fail
    st = mfile.open(test_file, vortex::MMapAccess::ReadOnly);
    assert(st.ok());
    st = mfile.resize(32768);
    assert(!st.ok());
    assert(st.code() == vortex::StatusCode::InvalidArgument);

    // 4. Flushing with offset >= size must fail
    st = mfile.flush(999999, 10, true);
    assert(!st.ok());
    assert(st.code() == vortex::StatusCode::InvalidArgument);

    mfile.close();
    std::cout << "  -> test_error_handling PASSED." << std::endl;
}

void test_move_semantics(const fs::path& test_file) {
    std::cout << "[TEST] Running test_move_semantics..." << std::endl;

    vortex::MMapFile f1;
    vortex::Status st = f1.open(test_file, vortex::MMapAccess::ReadOnly);
    assert(st.ok());
    assert(f1.is_open());

    // Move construct
    vortex::MMapFile f2(std::move(f1));
    assert(!f1.is_open());
    assert(f1.data() == nullptr);
    assert(f1.size() == 0);
    assert(f2.is_open());
    assert(f2.data() != nullptr);

    // Move assign
    vortex::MMapFile f3;
    f3 = std::move(f2);
    assert(!f2.is_open());
    assert(f3.is_open());
    assert(f3.data() != nullptr);

    f3.close();
    assert(!f3.is_open());

    std::cout << "  -> test_move_semantics PASSED." << std::endl;
}

struct TestHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t entry_count;
};

void test_typed_access(const fs::path& test_file) {
    std::cout << "[TEST] Running test_typed_access..." << std::endl;

    vortex::MMapFile mfile;
    vortex::Status st = mfile.open(test_file, vortex::MMapAccess::ReadWrite, sizeof(TestHeader) * 4);
    assert(st.ok());

    TestHeader* hdr = mfile.data_as<TestHeader>();
    hdr->magic = 0x56545831; // VTX1
    hdr->version = 2;
    hdr->entry_count = 1000000;

    const vortex::MMapFile& const_mfile = mfile;
    const TestHeader* const_hdr = const_mfile.data_as<TestHeader>();
    assert(const_hdr->magic == 0x56545831);
    assert(const_hdr->version == 2);
    assert(const_hdr->entry_count == 1000000);

    mfile.close();
    std::cout << "  -> test_typed_access PASSED." << std::endl;
}

int main() {
    std::cout << "=======================================================" << std::endl;
    std::cout << " Running VortexDB MMapFile Test Suite (Day 2 Milestone)" << std::endl;
    std::cout << "=======================================================" << std::endl;

    fs::path temp_dir = fs::current_path() / "test_mmap_tmp";
    fs::create_directories(temp_dir);

    fs::path file1 = temp_dir / "test_mmap_primary.bin";
    fs::path file2 = temp_dir / "test_mmap_resize.bin";
    fs::path file3 = temp_dir / "test_mmap_nonexistent.bin";

    try {
        test_create_and_write(file1);
        test_read_existing(file1);
        test_resize_grow_and_shrink(file2);
        test_error_handling(file3, file1);
        test_move_semantics(file1);
        test_typed_access(file1);

        // Cleanup
        std::error_code ec;
        fs::remove_all(temp_dir, ec);

        std::cout << "=======================================================" << std::endl;
        std::cout << " [SUCCESS] All MMapFile test cases passed cleanly!" << std::endl;
        std::cout << "=======================================================" << std::endl;
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] Unexpected exception: " << ex.what() << std::endl;
        return 1;
    }
}
