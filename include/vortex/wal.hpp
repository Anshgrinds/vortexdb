#pragma once

#include "types.hpp"
#include "crc32c.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

/**
 * @brief WAL Record Operation Types.
 */
enum class WalRecordType : uint8_t {
    Zero = 0,       ///< Uninitialized padding / zero block
    Put = 1,        ///< Insert or update key-value pair
    Delete = 2,     ///< Tombstone deletion
    Batch = 3,      ///< Atomic multi-operation batch
    Checkpoint = 4, ///< Checkpoint or snapshot boundary
    Custom = 5      ///< Custom engine payload
};

/**
 * @brief Exact 9-byte binary record header.
 *
 * Framing Format:
 * [Length (4B) | CRC32C (4B) | RecordType (1B) | Payload (NB)]
 */
#pragma pack(push, 1)
struct WalRecordHeader {
    uint32_t length{0};    ///< Payload size in bytes
    uint32_t checksum{0};  ///< CRC32-C checksum computed over [RecordType (1B) | Payload (NB)]
    uint8_t type{0};       ///< WalRecordType encoded as uint8_t
};
#pragma pack(pop)

static_assert(sizeof(WalRecordHeader) == 9, "WalRecordHeader must be exactly 9 bytes");

/**
 * @brief Deserialized in-memory representation of a WAL record.
 */
struct WalRecord {
    WalRecordType type{WalRecordType::Zero};
    std::vector<uint8_t> payload;
    uint64_t log_offset{0};   ///< Physical file offset where this record begins
    uint64_t next_offset{0};  ///< Physical file offset immediately following this record
    uint32_t checksum{0};     ///< Verified CRC32-C checksum

    [[nodiscard]] std::string_view payload_as_string() const noexcept {
        return std::string_view(reinterpret_cast<const char*>(payload.data()), payload.size());
    }
};

/**
 * @brief Structured key-value time-series entry serialized into WAL records.
 */
struct WalEntry {
    WalRecordType type{WalRecordType::Put};
    std::string key;
    Timestamp timestamp{0};
    std::string value;

    /**
     * @brief Serialize this entry into a binary payload buffer.
     */
    [[nodiscard]] std::vector<uint8_t> serialize() const;

    /**
     * @brief Deserialize a binary payload into a WalEntry.
     */
    static Status deserialize(const void* data, size_t length, WalEntry& entry);
    static Status deserialize(std::span<const uint8_t> bytes, WalEntry& entry) {
        return deserialize(bytes.data(), bytes.size(), entry);
    }
};

/**
 * @brief Configuration options for WalWriter.
 */
struct WalWriterOptions {
    bool sync_on_write{false};        ///< If true, executes physical fsync after every append
    size_t buffer_size{64 * 1024};    ///< User-space buffer size in bytes (0 to disable buffering)
    bool append_existing{true};       ///< Append to existing WAL file or overwrite
};

/**
 * @brief Recovery mode when corrupted or torn records are encountered during WAL scan.
 */
enum class WalRecoveryMode : uint8_t {
    FailOnCorruption = 0,   ///< Abort scan and return Status::Corruption
    TruncateCorrupted,      ///< Automatically truncate file at last valid offset to restore log consistency
    SkipCorrupted           ///< Skip corrupted byte sequence and continue scanning
};

/**
 * @brief Configuration options for WalReader and crash recovery.
 */
struct WalReaderOptions {
    WalRecoveryMode recovery_mode{WalRecoveryMode::TruncateCorrupted};
    uint32_t max_record_size{64 * 1024 * 1024}; ///< 64 MB upper sanity bound against corrupted length headers
    bool verify_checksums{true};                ///< Verify CRC32-C on every scanned record
};

/**
 * @brief Diagnostic telemetry report produced during WAL scanning / crash recovery.
 */
struct WalRecoveryReport {
    size_t valid_records_read{0};
    size_t corrupted_records_found{0};
    uint64_t last_valid_offset{0};
    uint64_t original_file_size{0};
    uint64_t recovered_file_size{0};
    bool truncated{false};
    std::string corruption_reason;
};

/**
 * @brief Append-only write-ahead log (WAL) writer with buffered I/O and synchronous fsync.
 */
class WalWriter {
public:
    WalWriter() noexcept;
    ~WalWriter();

    WalWriter(const WalWriter&) = delete;
    WalWriter& operator=(const WalWriter&) = delete;

    WalWriter(WalWriter&& other) noexcept;
    WalWriter& operator=(WalWriter&& other) noexcept;

    /**
     * @brief Open a WAL file for writing.
     * @param path Target file path.
     * @param options Writer configuration options.
     * @return Status indicating success or failure.
     */
    Status open(const std::filesystem::path& path, const WalWriterOptions& options = {});

    /**
     * @brief Append a raw framed record to the log.
     * @param type Record type enum.
     * @param data Pointer to payload bytes.
     * @param length Number of payload bytes.
     * @param written_offset Optional out-parameter to receive starting byte offset of this record.
     * @return Status code.
     */
    Status append(WalRecordType type, const void* data, size_t length, uint64_t* written_offset = nullptr);

    /**
     * @brief Append string-view payload.
     */
    Status append(WalRecordType type, std::string_view payload, uint64_t* written_offset = nullptr) {
        return append(type, payload.data(), payload.size(), written_offset);
    }

    /**
     * @brief Append structured key-value time-series entry.
     */
    Status append_entry(const WalEntry& entry, uint64_t* written_offset = nullptr);

    /**
     * @brief Append standard Put operation helper.
     */
    Status append_put(std::string_view key, std::string_view value, Timestamp ts = 0, uint64_t* written_offset = nullptr);

    /**
     * @brief Append standard Delete tombstone operation helper.
     */
    Status append_delete(std::string_view key, Timestamp ts = 0, uint64_t* written_offset = nullptr);

    /**
     * @brief Flush user-space buffer to operating system file cache.
     */
    Status flush();

    /**
     * @brief Flush user-space buffer and issue OS hardware disk sync (fsync / FlushFileBuffers).
     */
    Status sync();

    /**
     * @brief Flush and close file handles.
     */
    void close() noexcept;

    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] uint64_t file_size() const noexcept;
    [[nodiscard]] size_t record_count() const noexcept { return record_count_; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::filesystem::path path_;
    WalWriterOptions options_;
    size_t record_count_{0};
    mutable std::mutex mutex_;
};

/**
 * @brief Crash-recovery log scanner with corrupted record truncation and integrity recovery.
 */
class WalReader {
public:
    WalReader() noexcept;
    ~WalReader();

    WalReader(const WalReader&) = delete;
    WalReader& operator=(const WalReader&) = delete;

    WalReader(WalReader&& other) noexcept;
    WalReader& operator=(WalReader&& other) noexcept;

    /**
     * @brief Open a WAL file for sequential scanning and recovery.
     * @param path Target WAL file.
     * @param options Reader configuration and recovery options.
     * @return Status.
     */
    Status open(const std::filesystem::path& path, const WalReaderOptions& options = {});

    /**
     * @brief Read the next sequential valid record from the log.
     * @param record Output record.
     * @return Status::OK if a record was read, Status::EndOfIteration on clean EOF, or Status::Corruption.
     */
    Status next_record(WalRecord& record);

    /**
     * @brief Read all valid records in the WAL file into a vector.
     * @param records Output vector of records.
     * @param report Optional diagnostic recovery report.
     * @return Status.
     */
    Status read_all(std::vector<WalRecord>& records, WalRecoveryReport* report = nullptr);

    /**
     * @brief Scan and repair a WAL file in-place, truncating any torn/corrupted records at the tail.
     * @param path Target WAL file.
     * @param options Reader configuration.
     * @param report Output diagnostic report detailing repaired bytes and records.
     * @return Status.
     */
    static Status recover_and_repair(const std::filesystem::path& path,
                                    const WalReaderOptions& options,
                                    WalRecoveryReport& report);

    /**
     * @brief Close file handles.
     */
    void close() noexcept;

    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] uint64_t current_offset() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::filesystem::path path_;
    WalReaderOptions options_;
};

} // namespace vortex
