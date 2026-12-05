#include "vortex/vortex.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

std::filesystem::path make_temp_sstable_path(const std::string& name) {
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_sstable_tests";
    std::filesystem::create_directories(dir);
    return dir / name;
}

} // namespace

void test_block_builder_and_prefix_compression() {
    std::cout << "[TEST] Running test_block_builder_and_prefix_compression..." << std::endl;

    vortex::BlockBuilder builder(4);
    size_t raw_bytes = 0;

    for (int i = 0; i < 40; ++i) {
        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "sensor_cluster_alpha_node_%04d", i * 2);
        std::string key(key_buf);
        std::string val = "payload_" + std::to_string(i);
        raw_bytes += key.size() + val.size();
        builder.add(key, val, (i % 10 == 0) ? vortex::EntryType::Delete : vortex::EntryType::Put);
    }

    const std::string_view block_bytes = builder.finish();
    VORTEX_CHECK(builder.entry_count() == 40);
    // Prefix compression should make the block smaller than raw key+value bytes
    VORTEX_CHECK(block_bytes.size() < raw_bytes);

    vortex::BlockReader reader;
    VORTEX_CHECK(reader.init(block_bytes).ok());
    VORTEX_CHECK(reader.num_restarts() == 10);

    auto it = reader.new_iterator();
    it.seek_to_first();
    int count = 0;
    while (it.valid()) {
        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "sensor_cluster_alpha_node_%04d", count * 2);
        VORTEX_CHECK(it.key() == key_buf);
        VORTEX_CHECK(it.value() == ("payload_" + std::to_string(count)));
        const auto expected_type =
            (count % 10 == 0) ? vortex::EntryType::Delete : vortex::EntryType::Put;
        VORTEX_CHECK(it.entry_type() == expected_type);
        ++count;
        it.next();
    }
    VORTEX_CHECK(count == 40);
    VORTEX_CHECK(it.status().ok());

    // Exact seek
    it.seek("sensor_cluster_alpha_node_0026");
    VORTEX_CHECK(it.valid());
    VORTEX_CHECK(it.key() == "sensor_cluster_alpha_node_0026");
    VORTEX_CHECK(it.value() == "payload_13");

    // Between-keys seek (0027 -> lands on 0028)
    it.seek("sensor_cluster_alpha_node_0027");
    VORTEX_CHECK(it.valid());
    VORTEX_CHECK(it.key() == "sensor_cluster_alpha_node_0028");

    // Before first key
    it.seek("a");
    VORTEX_CHECK(it.valid());
    VORTEX_CHECK(it.key() == "sensor_cluster_alpha_node_0000");

    // Past last key
    it.seek("zzzz");
    VORTEX_CHECK(!it.valid());
}

void test_sstable_write_read_and_point_lookup() {
    std::cout << "[TEST] Running test_sstable_write_read_and_point_lookup..." << std::endl;

    const auto path = make_temp_sstable_path("test_multi_block.sst");
    std::filesystem::remove(path);

    vortex::SSTableOptions opts;
    opts.block_size = 512; // Force multiple data blocks
    opts.block_restart_interval = 8;

    {
        vortex::SSTableBuilder builder(path, opts);
        VORTEX_CHECK(builder.open().ok());

        for (uint64_t sid = 1; sid <= 5; ++sid) {
            for (uint64_t ts = 100; ts < 200; ++ts) {
                const uint64_t seq = sid * 1000 + ts;
                const vortex::MemTableKey k(sid, ts, seq);
                const std::string val = "v_" + std::to_string(sid) + "_" + std::to_string(ts);
                VORTEX_CHECK(builder.add(k, val).ok());
            }
        }
        VORTEX_CHECK(builder.finish().ok());
        VORTEX_CHECK(builder.entry_count() == 500);
        VORTEX_CHECK(builder.metadata().data_block_count > 1);
    }

    std::unique_ptr<vortex::SSTableReader> reader;
    VORTEX_CHECK(vortex::SSTableReader::open(path, reader, opts).ok());
    VORTEX_CHECK(reader->metadata().entry_count == 500);
    VORTEX_CHECK(reader->metadata().data_block_count > 1);
    VORTEX_CHECK(reader->metadata().format_version == vortex::SSTABLE_FORMAT_VERSION);
    VORTEX_CHECK(reader->metadata().min_sequence == 1100);
    VORTEX_CHECK(reader->metadata().max_sequence == 5199);

    // Point lookups across blocks
    for (uint64_t sid = 1; sid <= 5; ++sid) {
        for (uint64_t ts : {100ULL, 149ULL, 199ULL}) {
            std::string val;
            bool deleted = false;
            VORTEX_CHECK(reader->get(sid, ts, val, &deleted).ok());
            VORTEX_CHECK(!deleted);
            VORTEX_CHECK(val == ("v_" + std::to_string(sid) + "_" + std::to_string(ts)));
        }
    }

    // Missing key lookup
    {
        std::string val;
        bool deleted = true;
        const auto s = reader->get(99, 100, val, &deleted);
        VORTEX_CHECK(s.code() == vortex::StatusCode::NotFound);
        VORTEX_CHECK(!deleted);
    }

    // Full two-level scan
    auto it = reader->new_iterator();
    it.seek_to_first();
    size_t total = 0;
    while (it.valid()) {
        ++total;
        it.next();
    }
    VORTEX_CHECK(it.status().ok());
    VORTEX_CHECK(total == 500);

    // Seek to middle series
    it.seek(vortex::MemTableKey(3, 150, UINT64_MAX));
    VORTEX_CHECK(it.valid());
    vortex::MemTableKey mk;
    VORTEX_CHECK(it.memtable_key(mk).ok());
    VORTEX_CHECK(mk.series_id == 3 && mk.timestamp == 150);

    reader.reset();
    std::filesystem::remove(path);
}

void test_sstable_memtable_flush_and_tombstones() {
    std::cout << "[TEST] Running test_sstable_memtable_flush_and_tombstones..." << std::endl;

    vortex::SkipListMemTable memtable;
    VORTEX_CHECK(memtable.put(10, 1000, "v1", 1).ok());
    VORTEX_CHECK(memtable.put(10, 1000, "v2", 2).ok());
    VORTEX_CHECK(memtable.put(10, 2000, "to_delete", 3).ok());
    VORTEX_CHECK(memtable.remove(10, 2000, 4).ok());
    VORTEX_CHECK(memtable.put(20, 500, "alive", 5).ok());

    const auto path = make_temp_sstable_path("test_memtable_flush.sst");
    std::filesystem::remove(path);

    {
        vortex::SSTableBuilder builder(path);
        VORTEX_CHECK(builder.open().ok());
        VORTEX_CHECK(builder.write_from_memtable(memtable).ok());
        VORTEX_CHECK(builder.finish().ok());
    }

    std::unique_ptr<vortex::SSTableReader> reader;
    VORTEX_CHECK(vortex::SSTableReader::open(path, reader).ok());
    VORTEX_CHECK(reader->metadata().entry_count == 5);

    std::string val;
    bool deleted = false;
    // Latest version for (10, 1000) is "v2"
    VORTEX_CHECK(reader->get(10, 1000, val, &deleted).ok());
    VORTEX_CHECK(!deleted);
    VORTEX_CHECK(val == "v2");

    // Deleted key (10, 2000) returns NotFound with is_deleted = true
    auto s = reader->get(10, 2000, val, &deleted);
    VORTEX_CHECK(s.code() == vortex::StatusCode::NotFound);
    VORTEX_CHECK(deleted);

    // Alive key (20, 500)
    VORTEX_CHECK(reader->get(20, 500, val, &deleted).ok());
    VORTEX_CHECK(!deleted);
    VORTEX_CHECK(val == "alive");

    reader.reset();
    std::filesystem::remove(path);
}

void test_sstable_corruption_detection() {
    std::cout << "[TEST] Running test_sstable_corruption_detection..." << std::endl;

    const auto path = make_temp_sstable_path("test_corrupt.sst");
    std::filesystem::remove(path);

    {
        vortex::SSTableBuilder builder(path);
        VORTEX_CHECK(builder.open().ok());
        for (int i = 0; i < 20; ++i) {
            VORTEX_CHECK(builder.add(vortex::MemTableKey(1, static_cast<vortex::Timestamp>(i), 1),
                                     "value_" + std::to_string(i))
                             .ok());
        }
        VORTEX_CHECK(builder.finish().ok());
    }

    // 1. Corrupt byte in first data block
    {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        VORTEX_CHECK(f.is_open());
        f.seekp(10);
        char b = 0;
        f.seekg(10);
        f.get(b);
        b ^= 0x55;
        f.seekp(10);
        f.put(b);
        f.flush();
    }

    {
        std::unique_ptr<vortex::SSTableReader> reader;
        VORTEX_CHECK(vortex::SSTableReader::open(path, reader).ok());
        std::string val;
        const auto s = reader->get(1, 0, val);
        VORTEX_CHECK(s.code() == vortex::StatusCode::Corruption);
    }

    // 2. Corrupt byte in footer
    {
        const auto sz = std::filesystem::file_size(path);
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(static_cast<std::streamoff>(sz - 20));
        char b = 0;
        f.get(b);
        b ^= 0xAA;
        f.seekp(static_cast<std::streamoff>(sz - 20));
        f.put(b);
        f.flush();
    }

    {
        std::unique_ptr<vortex::SSTableReader> reader;
        const auto s = vortex::SSTableReader::open(path, reader);
        VORTEX_CHECK(s.code() == vortex::StatusCode::Corruption);
    }

    std::filesystem::remove(path);
}

void test_sstable_empty_table() {
    std::cout << "[TEST] Running test_sstable_empty_table..." << std::endl;

    const auto path = make_temp_sstable_path("test_empty.sst");
    std::filesystem::remove(path);

    {
        vortex::SSTableBuilder builder(path);
        VORTEX_CHECK(builder.open().ok());
        VORTEX_CHECK(builder.finish().ok());
        VORTEX_CHECK(builder.entry_count() == 0);
    }

    std::unique_ptr<vortex::SSTableReader> reader;
    VORTEX_CHECK(vortex::SSTableReader::open(path, reader).ok());
    VORTEX_CHECK(reader->metadata().entry_count == 0);
    VORTEX_CHECK(reader->metadata().data_block_count == 0);

    auto it = reader->new_iterator();
    it.seek_to_first();
    VORTEX_CHECK(!it.valid());
    VORTEX_CHECK(it.status().ok());

    std::string val;
    VORTEX_CHECK(reader->get(1, 1, val).code() == vortex::StatusCode::NotFound);

    reader.reset();
    std::filesystem::remove(path);
}

int main() {
    test_block_builder_and_prefix_compression();
    test_sstable_write_read_and_point_lookup();
    test_sstable_memtable_flush_and_tombstones();
    test_sstable_corruption_detection();
    test_sstable_empty_table();

    std::cout << "[PASS] All SSTable v1 unit tests passed!" << std::endl;
    return 0;
}
