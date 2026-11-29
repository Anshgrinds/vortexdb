#include "vortex/vortex.hpp"
#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

void test_crc32c_accuracy() {
    std::cout << "[TEST] Running test_crc32c_accuracy..." << std::endl;

    // Standard Castagnoli test vectors
    // 1. Empty buffer
    assert(vortex::crc32c("", 0) == 0x00000000UL);

    // 2. Standard test vector "123456789" -> 0xE3069283
    const char input1[] = "123456789";
    uint32_t c1 = vortex::crc32c(input1, 9);
    assert(c1 == 0xE3069283UL);

    // 3. Known phrase test vector
    const char input2[] = "The quick brown fox jumps over the lazy dog";
    uint32_t c2 = vortex::crc32c(input2, std::strlen(input2));
    assert(c2 == 0x22620404UL);

    // 4. Incremental / streaming calculation
    uint32_t part1 = vortex::crc32c(input1, 4); // "1234"
    uint32_t part2 = vortex::crc32c(input1 + 4, 5, part1); // "56789"
    assert(part2 == 0xE3069283UL);

    // 5. CRC masking and unmasking roundtrip
    for (uint32_t val : {0x00000000UL, 0xE3069283UL, 0x12345678UL, 0xFFFFFFFFUL}) {
        uint32_t masked = vortex::CRC32C::mask(val);
        uint32_t unmasked = vortex::CRC32C::unmask(masked);
        assert(unmasked == val);
    }

    std::cout << "  -> test_crc32c_accuracy PASSED." << std::endl;
}

void test_wal_basic_append_and_read(const fs::path& test_file) {
    std::cout << "[TEST] Running test_wal_basic_append_and_read..." << std::endl;

    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    // 1. Write Records
    {
        vortex::WalWriter writer;
        vortex::WalWriterOptions opts;
        opts.buffer_size = 1024;
        opts.append_existing = false;

        vortex::Status st = writer.open(test_file, opts);
        assert(st.ok());
        assert(writer.is_open());
        assert(writer.record_count() == 0);

        uint64_t off0 = 0;
        st = writer.append(vortex::WalRecordType::Put, "key1:value1_hello_world", &off0);
        assert(st.ok());
        assert(off0 == 0);

        uint64_t off1 = 0;
        st = writer.append(vortex::WalRecordType::Delete, "key2:tombstone", &off1);
        assert(st.ok());
        assert(off1 > off0);

        uint64_t off2 = 0;
        st = writer.append(vortex::WalRecordType::Batch, "batch_payload_bytes_here", &off2);
        assert(st.ok());
        assert(off2 > off1);

        uint64_t off3 = 0;
        st = writer.append(vortex::WalRecordType::Checkpoint, "checkpoint_seq_100", &off3);
        assert(st.ok());
        assert(off3 > off2);

        assert(writer.record_count() == 4);

        st = writer.sync();
        assert(st.ok());
        writer.close();
        assert(!writer.is_open());
    }

    // 2. Read and Verify Records
    {
        vortex::WalReader reader;
        vortex::WalReaderOptions opts;
        opts.recovery_mode = vortex::WalRecoveryMode::FailOnCorruption;
        opts.verify_checksums = true;

        vortex::Status st = reader.open(test_file, opts);
        assert(st.ok());
        assert(reader.is_open());

        std::vector<vortex::WalRecord> records;
        vortex::WalRecoveryReport report;
        st = reader.read_all(records, &report);
        assert(st.ok());
        assert(records.size() == 4);
        assert(report.valid_records_read == 4);
        assert(report.corrupted_records_found == 0);
        assert(!report.truncated);

        assert(records[0].type == vortex::WalRecordType::Put);
        assert(records[0].payload_as_string() == "key1:value1_hello_world");
        assert(records[0].log_offset == 0);

        assert(records[1].type == vortex::WalRecordType::Delete);
        assert(records[1].payload_as_string() == "key2:tombstone");

        assert(records[2].type == vortex::WalRecordType::Batch);
        assert(records[2].payload_as_string() == "batch_payload_bytes_here");

        assert(records[3].type == vortex::WalRecordType::Checkpoint);
        assert(records[3].payload_as_string() == "checkpoint_seq_100");

        reader.close();
    }

    std::cout << "  -> test_wal_basic_append_and_read PASSED." << std::endl;
}

void test_wal_structured_entry(const fs::path& test_file) {
    std::cout << "[TEST] Running test_wal_structured_entry..." << std::endl;

    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    // 1. Write structured entries
    {
        vortex::WalWriter writer;
        vortex::Status st = writer.open(test_file);
        assert(st.ok());

        st = writer.append_put("sensor:temperature:node_01", "24.5C", 1700000000123456789ULL);
        assert(st.ok());

        st = writer.append_put("sensor:pressure:node_01", "101.3kPa", 1700000000123456790ULL);
        assert(st.ok());

        st = writer.append_delete("sensor:stale:node_99", 1700000000123456791ULL);
        assert(st.ok());

        writer.close();
    }

    // 2. Read and deserialize structured entries
    {
        vortex::WalReader reader;
        vortex::Status st = reader.open(test_file);
        assert(st.ok());

        std::vector<vortex::WalRecord> records;
        st = reader.read_all(records);
        assert(st.ok());
        assert(records.size() == 3);

        vortex::WalEntry e0;
        st = vortex::WalEntry::deserialize(records[0].payload, e0);
        assert(st.ok());
        assert(e0.type == vortex::WalRecordType::Put);
        assert(e0.key == "sensor:temperature:node_01");
        assert(e0.value == "24.5C");
        assert(e0.timestamp == 1700000000123456789ULL);

        vortex::WalEntry e1;
        st = vortex::WalEntry::deserialize(records[1].payload, e1);
        assert(st.ok());
        assert(e1.type == vortex::WalRecordType::Put);
        assert(e1.key == "sensor:pressure:node_01");
        assert(e1.value == "101.3kPa");
        assert(e1.timestamp == 1700000000123456790ULL);

        vortex::WalEntry e2;
        st = vortex::WalEntry::deserialize(records[2].payload, e2);
        assert(st.ok());
        assert(e2.type == vortex::WalRecordType::Delete);
        assert(e2.key == "sensor:stale:node_99");
        assert(e2.value.empty());
        assert(e2.timestamp == 1700000000123456791ULL);

        reader.close();
    }

    std::cout << "  -> test_wal_structured_entry PASSED." << std::endl;
}

void test_wal_buffering_and_sync(const fs::path& test_file) {
    std::cout << "[TEST] Running test_wal_buffering_and_sync..." << std::endl;

    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    constexpr size_t NUM_RECORDS = 500;
    {
        vortex::WalWriter writer;
        vortex::WalWriterOptions opts;
        opts.buffer_size = 4096; // 4 KB buffer
        opts.sync_on_write = false;

        vortex::Status st = writer.open(test_file, opts);
        assert(st.ok());

        for (size_t i = 0; i < NUM_RECORDS; ++i) {
            std::string payload = "telemetry_record_payload_id_" + std::to_string(i);
            st = writer.append(vortex::WalRecordType::Put, payload);
            assert(st.ok());
        }

        assert(writer.record_count() == NUM_RECORDS);
        st = writer.flush();
        assert(st.ok());
        st = writer.sync();
        assert(st.ok());
        writer.close();
    }

    // Verify all records intact
    {
        vortex::WalReader reader;
        vortex::Status st = reader.open(test_file);
        assert(st.ok());

        std::vector<vortex::WalRecord> records;
        st = reader.read_all(records);
        assert(st.ok());
        assert(records.size() == NUM_RECORDS);

        for (size_t i = 0; i < NUM_RECORDS; ++i) {
            std::string expected = "telemetry_record_payload_id_" + std::to_string(i);
            assert(records[i].payload_as_string() == expected);
        }

        reader.close();
    }

    std::cout << "  -> test_wal_buffering_and_sync PASSED." << std::endl;
}

void test_wal_crash_recovery_torn_header(const fs::path& test_file) {
    std::cout << "[TEST] Running test_wal_crash_recovery_torn_header..." << std::endl;

    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    uint64_t valid_size = 0;

    // 1. Write 5 valid records
    {
        vortex::WalWriter writer;
        vortex::WalWriterOptions opts;
        opts.sync_on_write = true;
        vortex::Status st = writer.open(test_file, opts);
        assert(st.ok());

        for (int i = 0; i < 5; ++i) {
            st = writer.append(vortex::WalRecordType::Put, "valid_record_" + std::to_string(i));
            assert(st.ok());
        }

        valid_size = writer.file_size();
        writer.close();
    }

    // 2. Simulate torn write by appending 4 garbage bytes (partial 9-byte header)
    {
        std::ofstream raw_file(test_file, std::ios::binary | std::ios::app);
        const char garbage[] = "\x01\x02\x03\x04";
        raw_file.write(garbage, 4);
        raw_file.close();
    }

    assert(fs::file_size(test_file) == valid_size + 4);

    // 3. Test FailOnCorruption mode
    {
        vortex::WalReader reader;
        vortex::WalReaderOptions opts;
        opts.recovery_mode = vortex::WalRecoveryMode::FailOnCorruption;
        vortex::Status st = reader.open(test_file, opts);
        assert(st.ok());

        std::vector<vortex::WalRecord> records;
        st = reader.read_all(records);
        assert(!st.ok());
        assert(st.code() == vortex::StatusCode::Corruption);
        reader.close();
    }

    // 4. Test TruncateCorrupted recovery mode
    {
        vortex::WalRecoveryReport report;
        vortex::WalReaderOptions opts;
        opts.recovery_mode = vortex::WalRecoveryMode::TruncateCorrupted;

        vortex::Status st = vortex::WalReader::recover_and_repair(test_file, opts, report);
        assert(st.ok());
        assert(report.valid_records_read == 5);
        assert(report.corrupted_records_found == 1);
        assert(report.truncated);
        assert(report.recovered_file_size == valid_size);
        assert(fs::file_size(test_file) == valid_size);
    }

    // 5. Subsequent read should be 100% clean
    {
        vortex::WalReader reader;
        vortex::WalReaderOptions opts;
        opts.recovery_mode = vortex::WalRecoveryMode::FailOnCorruption;
        vortex::Status st = reader.open(test_file, opts);
        assert(st.ok());

        std::vector<vortex::WalRecord> records;
        st = reader.read_all(records);
        assert(st.ok());
        assert(records.size() == 5);
        reader.close();
    }

    std::cout << "  -> test_wal_crash_recovery_torn_header PASSED." << std::endl;
}

void test_wal_crash_recovery_torn_payload(const fs::path& test_file) {
    std::cout << "[TEST] Running test_wal_crash_recovery_torn_payload..." << std::endl;

    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    uint64_t valid_size = 0;

    // 1. Write 3 valid records
    {
        vortex::WalWriter writer;
        vortex::WalWriterOptions opts;
        opts.sync_on_write = true;
        vortex::Status st = writer.open(test_file, opts);
        assert(st.ok());

        for (int i = 0; i < 3; ++i) {
            st = writer.append(vortex::WalRecordType::Put, "valid_rec_" + std::to_string(i));
            assert(st.ok());
        }

        valid_size = writer.file_size();
        writer.close();
    }

    // 2. Simulate torn payload: header says 100 bytes, but crash happens after 20 bytes
    {
        std::ofstream raw_file(test_file, std::ios::binary | std::ios::app);
        vortex::WalRecordHeader torn_header;
        torn_header.length = 100;
        torn_header.checksum = 0x12345678;
        torn_header.type = static_cast<uint8_t>(vortex::WalRecordType::Put);

        raw_file.write(reinterpret_cast<const char*>(&torn_header), sizeof(torn_header));
        std::vector<char> partial_payload(20, 'A');
        raw_file.write(partial_payload.data(), 20);
        raw_file.close();
    }

    assert(fs::file_size(test_file) == valid_size + sizeof(vortex::WalRecordHeader) + 20);

    // 3. Recover and repair
    {
        vortex::WalRecoveryReport report;
        vortex::WalReaderOptions opts;
        opts.recovery_mode = vortex::WalRecoveryMode::TruncateCorrupted;

        vortex::Status st = vortex::WalReader::recover_and_repair(test_file, opts, report);
        assert(st.ok());
        assert(report.valid_records_read == 3);
        assert(report.corrupted_records_found == 1);
        assert(report.truncated);
        assert(report.recovered_file_size == valid_size);
        assert(fs::file_size(test_file) == valid_size);
    }

    std::cout << "  -> test_wal_crash_recovery_torn_payload PASSED." << std::endl;
}

void test_wal_crash_recovery_bitflip_checksum(const fs::path& test_file) {
    std::cout << "[TEST] Running test_wal_crash_recovery_bitflip_checksum..." << std::endl;

    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    uint64_t rec1_offset = 0;
    // 1. Write 2 records
    {
        vortex::WalWriter writer;
        vortex::WalWriterOptions opts;
        opts.sync_on_write = true;
        vortex::Status st = writer.open(test_file, opts);
        assert(st.ok());

        st = writer.append(vortex::WalRecordType::Put, "record_one_good");
        assert(st.ok());

        st = writer.append(vortex::WalRecordType::Put, "record_two_corrupted_later", &rec1_offset);
        assert(st.ok());

        writer.close();
    }

    // 2. Corrupt a bit in record two's payload
    {
        std::fstream raw_file(test_file, std::ios::in | std::ios::out | std::ios::binary);
        // Seek to payload of record two
        raw_file.seekp(rec1_offset + sizeof(vortex::WalRecordHeader) + 2);
        char c = 0;
        raw_file.read(&c, 1);
        c ^= 0x01; // flip 1 bit
        raw_file.seekp(rec1_offset + sizeof(vortex::WalRecordHeader) + 2);
        raw_file.write(&c, 1);
        raw_file.close();
    }

    // 3. Read with FailOnCorruption
    {
        vortex::WalReader reader;
        vortex::WalReaderOptions opts;
        opts.recovery_mode = vortex::WalRecoveryMode::FailOnCorruption;
        vortex::Status st = reader.open(test_file, opts);
        assert(st.ok());

        std::vector<vortex::WalRecord> records;
        st = reader.read_all(records);
        assert(!st.ok());
        assert(st.code() == vortex::StatusCode::Corruption);
        reader.close();
    }

    // 4. Recover and repair (truncate corrupted record 2)
    {
        vortex::WalRecoveryReport report;
        vortex::WalReaderOptions opts;
        opts.recovery_mode = vortex::WalRecoveryMode::TruncateCorrupted;

        vortex::Status st = vortex::WalReader::recover_and_repair(test_file, opts, report);
        assert(st.ok());
        assert(report.valid_records_read == 1);
        assert(report.corrupted_records_found == 1);
        assert(report.truncated);
        assert(report.recovered_file_size == rec1_offset);
    }

    std::cout << "  -> test_wal_crash_recovery_bitflip_checksum PASSED." << std::endl;
}

void test_wal_append_to_existing(const fs::path& test_file) {
    std::cout << "[TEST] Running test_wal_append_to_existing..." << std::endl;

    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    // 1. Write first batch
    {
        vortex::WalWriter writer;
        vortex::Status st = writer.open(test_file);
        assert(st.ok());

        for (int i = 0; i < 10; ++i) {
            st = writer.append(vortex::WalRecordType::Put, "batch1_rec_" + std::to_string(i));
            assert(st.ok());
        }
        writer.close();
    }

    // 2. Re-open and append second batch
    {
        vortex::WalWriter writer;
        vortex::WalWriterOptions opts;
        opts.append_existing = true;
        vortex::Status st = writer.open(test_file, opts);
        assert(st.ok());

        for (int i = 0; i < 10; ++i) {
            st = writer.append(vortex::WalRecordType::Put, "batch2_rec_" + std::to_string(i));
            assert(st.ok());
        }
        writer.close();
    }

    // 3. Read back all 20 records
    {
        vortex::WalReader reader;
        vortex::Status st = reader.open(test_file);
        assert(st.ok());

        std::vector<vortex::WalRecord> records;
        st = reader.read_all(records);
        assert(st.ok());
        assert(records.size() == 20);

        for (int i = 0; i < 10; ++i) {
            assert(records[i].payload_as_string() == "batch1_rec_" + std::to_string(i));
        }
        for (int i = 0; i < 10; ++i) {
            assert(records[10 + i].payload_as_string() == "batch2_rec_" + std::to_string(i));
        }

        reader.close();
    }

    // Clean up temporary test file
    if (fs::exists(test_file)) {
        fs::remove(test_file);
    }

    std::cout << "  -> test_wal_append_to_existing PASSED." << std::endl;
}

int main() {
    std::cout << "=======================================================" << std::endl;
    std::cout << " VortexDB WAL & CRC32-C Test Suite (Day 3)" << std::endl;
    std::cout << "=======================================================" << std::endl;

    fs::path temp_dir = fs::current_path() / "test_wal_tmp";
    fs::create_directories(temp_dir);

    fs::path test_wal_file = temp_dir / "wal_test.log";

    test_crc32c_accuracy();
    test_wal_basic_append_and_read(test_wal_file);
    test_wal_structured_entry(test_wal_file);
    test_wal_buffering_and_sync(test_wal_file);
    test_wal_crash_recovery_torn_header(test_wal_file);
    test_wal_crash_recovery_torn_payload(test_wal_file);
    test_wal_crash_recovery_bitflip_checksum(test_wal_file);
    test_wal_append_to_existing(test_wal_file);

    // Clean up temp dir
    std::error_code ec;
    fs::remove_all(temp_dir, ec);

    std::cout << "=======================================================" << std::endl;
    std::cout << " [SUCCESS] All 8 WAL & CRC32-C Tests PASSED!" << std::endl;
    std::cout << "=======================================================" << std::endl;

    return 0;
}
