#pragma once

#include "types.hpp"
#include "bloom_filter.hpp"
#include "memtable.hpp"
#include "mmap.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

class BlockCache;
struct CachedBlock;

/**
 * @brief SSTable v1 format constants.
 */
inline constexpr uint64_t SSTABLE_MAGIC = 0x5654585353543031ULL; // "VTXSST01"
inline constexpr uint32_t SSTABLE_FORMAT_VERSION = 1;
inline constexpr size_t SSTABLE_BLOCK_TRAILER_SIZE = 5; // 1B compression + 4B masked CRC32C
inline constexpr size_t SSTABLE_FOOTER_SIZE = 48;       // 16B meta + 16B index + 4B crc + 4B ver + 8B magic

/**
 * @brief Compression algorithms supported in SSTable data/index blocks.
 */
enum class CompressionType : uint8_t {
    None = 0
};

/**
 * @brief Byte offset and payload size (excluding 5-byte trailer) of a block inside an SSTable.
 */
struct BlockHandle {
    uint64_t offset{0};
    uint64_t size{0};

    void encode_to(std::string& dst) const;
    [[nodiscard]] static Status decode_from(std::string_view& input, BlockHandle& out);
};

/**
 * @brief Configuration options for building and reading SSTable v1 files.
 */
struct SSTableOptions {
    size_t block_size{4096};               ///< Target uncompressed data block size (bytes).
    size_t block_restart_interval{16};     ///< Number of keys between prefix-compression restart points.
    size_t index_block_size{4096};         ///< Target size for Level-2 index partition blocks.
    bool enable_two_level_index{true};     ///< Use two-level partitioned block index.
    bool enable_bloom_filter{true};        ///< Generate MurmurHash3 Bloom filter for O(1) negative pruning.
    double bloom_false_positive_rate{BloomFilter::kDefaultFalsePositiveRate};
    bool verify_checksums_on_read{true};   ///< Verify CRC32-C trailer on every block read.
    std::shared_ptr<BlockCache> block_cache{nullptr}; ///< Optional shared BlockCache for data & sub-index blocks.
    bool cache_index_blocks{true};         ///< Cache Level-2 sub-index partition blocks when block_cache is set.
};

/**
 * @brief Summary metadata stored in the SSTable meta-index block and footer.
 */
struct SSTableMetadata {
    uint64_t entry_count{0};
    uint64_t data_block_count{0};
    uint64_t index_partition_count{0};
    uint64_t min_sequence{0};
    uint64_t max_sequence{0};
    uint64_t raw_key_bytes{0};
    uint64_t raw_value_bytes{0};
    uint64_t bloom_filter_bytes{0};
    uint8_t bloom_filter_probes{0};
    uint64_t file_size{0};
    uint32_t format_version{SSTABLE_FORMAT_VERSION};
};

/**
 * @brief Encode a MemTableKey into a 24-byte big-endian sortable key.
 *
 * Byte layout:
 *   [0..7]   series_id (big-endian, ascending)
 *   [8..15]  timestamp (big-endian, ascending)
 *   [16..23] ~sequence (big-endian, descending so newest version sorts first)
 */
std::string encode_memtable_key(const MemTableKey& key);

/**
 * @brief Decode a 24-byte encoded key back into a MemTableKey.
 */
[[nodiscard]] Status decode_memtable_key(std::string_view encoded, MemTableKey& out_key);

/**
 * @brief Builds a prefix-compressed SSTable block with restart points.
 */
class BlockBuilder {
public:
    explicit BlockBuilder(size_t restart_interval = 16);

    /**
     * @brief Append a key-value entry in strictly non-decreasing key order.
     */
    void add(std::string_view key, std::string_view value, EntryType type = EntryType::Put);

    /**
     * @brief Finalize the block by appending the restart array and count.
     * @return View into internal buffer (valid until reset() or destruction).
     */
    [[nodiscard]] std::string_view finish();

    /**
     * @brief Reset builder state for reuse without releasing buffer capacity.
     */
    void reset();

    [[nodiscard]] bool empty() const noexcept { return entry_count_ == 0; }
    [[nodiscard]] size_t entry_count() const noexcept { return entry_count_; }
    [[nodiscard]] size_t current_size_estimate() const noexcept;

private:
    size_t restart_interval_;
    std::string buffer_;
    std::vector<uint32_t> restarts_;
    size_t counter_{0};
    size_t entry_count_{0};
    std::string last_key_;
    bool finished_{false};
};

/**
 * @brief Zero-copy reader for a prefix-compressed SSTable block.
 */
class BlockReader {
public:
    BlockReader() noexcept = default;

    /**
     * @brief Initialize reader over a block payload (excluding the 5-byte trailer).
     */
    [[nodiscard]] Status init(std::string_view block_data);

    [[nodiscard]] bool is_initialized() const noexcept { return data_ != nullptr; }
    [[nodiscard]] uint32_t num_restarts() const noexcept { return num_restarts_; }

    class Iterator {
    public:
        Iterator() noexcept = default;
        explicit Iterator(const BlockReader* block) noexcept;

        [[nodiscard]] bool valid() const noexcept { return current_offset_ < restarts_offset_; }
        [[nodiscard]] Status status() const noexcept { return status_; }

        void seek_to_first() noexcept;
        void seek_to_last() noexcept;
        void seek(std::string_view target) noexcept;
        void next() noexcept;

        [[nodiscard]] std::string_view key() const noexcept { return key_; }
        [[nodiscard]] std::string_view value() const noexcept { return value_; }
        [[nodiscard]] EntryType entry_type() const noexcept { return entry_type_; }

    private:
        bool parse_next_entry() noexcept;
        void seek_to_restart_point(uint32_t index) noexcept;

        const char* data_{nullptr};
        uint32_t restarts_offset_{0};
        uint32_t num_restarts_{0};
        uint32_t current_offset_{0};
        uint32_t next_offset_{0};
        uint32_t restart_index_{0};

        std::string key_;
        std::string_view value_;
        EntryType entry_type_{EntryType::Put};
        Status status_{Status::OK()};
    };

    [[nodiscard]] Iterator new_iterator() const noexcept { return Iterator(this); }

private:
    friend class Iterator;

    uint32_t get_restart_offset(uint32_t index) const noexcept;
    bool decode_key_at(uint32_t offset, std::string& out_key) const noexcept;

    const char* data_{nullptr};
    uint32_t size_{0};
    uint32_t restarts_offset_{0};
    uint32_t num_restarts_{0};
};

/**
 * @brief Sequential writer that builds a complete SSTable v1 file on disk.
 */
class SSTableBuilder {
public:
    explicit SSTableBuilder(std::filesystem::path path, SSTableOptions options = {});
    ~SSTableBuilder();

    SSTableBuilder(const SSTableBuilder&) = delete;
    SSTableBuilder& operator=(const SSTableBuilder&) = delete;

    /**
     * @brief Open/create the target SSTable file for writing.
     */
    [[nodiscard]] Status open();

    /**
     * @brief Add a raw lexicographically-ordered entry.
     */
    [[nodiscard]] Status add(std::string_view key, std::string_view value,
                             EntryType type = EntryType::Put);

    /**
     * @brief Add a MemTableKey entry in sorted order.
     */
    [[nodiscard]] Status add(const MemTableKey& key, std::string_view value,
                             EntryType type = EntryType::Put);

    /**
     * @brief Stream all sorted entries from a SkipListMemTable into this SSTable.
     */
    [[nodiscard]] Status write_from_memtable(const SkipListMemTable& memtable);

    /**
     * @brief Flush remaining data, write meta-index, index, and footer, and close file.
     */
    [[nodiscard]] Status finish();

    /**
     * @brief Abort building and close the underlying file.
     */
    void abandon() noexcept;

    [[nodiscard]] const SSTableMetadata& metadata() const noexcept { return meta_; }
    [[nodiscard]] uint64_t file_size() const noexcept { return offset_; }
    [[nodiscard]] uint64_t entry_count() const noexcept { return meta_.entry_count; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    Status flush_data_block();
    Status flush_index_partition();
    Status write_raw_block(std::string_view block_bytes, CompressionType compression,
                           BlockHandle& out_handle);

    std::filesystem::path path_;
    SSTableOptions options_;
    std::ofstream file_;

    BlockBuilder data_block_;
    BlockBuilder index_block_;
    BlockBuilder top_level_index_block_;
    BlockBuilder meta_index_block_;

    std::string last_key_;
    std::string last_index_key_;
    std::string last_bloom_key_;
    std::vector<std::string> bloom_keys_;
    bool has_last_key_{false};

    uint64_t offset_{0};
    SSTableMetadata meta_{};
    bool opened_{false};
    bool finished_{false};
    bool abandoned_{false};
    Status status_{Status::OK()};
};

/**
 * @brief Per-lookup telemetry returned by SSTableReader::get_at().
 */
struct SSTableLookupMetrics {
    bool bloom_pruned{false};
    uint64_t block_cache_hits{0};
    uint64_t block_cache_misses{0};
};

/**
 * @brief Memory-mapped reader for SSTable v1 files with CRC32-C verification.
 */
class SSTableReader {
public:
    ~SSTableReader() = default;

    SSTableReader(const SSTableReader&) = delete;
    SSTableReader& operator=(const SSTableReader&) = delete;

    /**
     * @brief Open, memory-map, and validate an SSTable v1 file.
     */
    [[nodiscard]] static Status open(const std::filesystem::path& path,
                                     std::unique_ptr<SSTableReader>& out_reader,
                                     SSTableOptions options = {});

    /**
     * @brief Two-level iterator across the SSTable's index and data blocks.
     */
    class Iterator {
    public:
        explicit Iterator(const SSTableReader* reader, bool fill_cache = true) noexcept;

        [[nodiscard]] bool valid() const noexcept {
            return data_iter_.valid() && status_.ok();
        }
        [[nodiscard]] Status status() const noexcept { return status_; }

        void seek_to_first() noexcept;
        void seek(std::string_view encoded_key) noexcept;
        void seek(const MemTableKey& key) noexcept;
        void next() noexcept;

        [[nodiscard]] std::string_view key() const noexcept { return data_iter_.key(); }
        [[nodiscard]] Status memtable_key(MemTableKey& out_key) const noexcept {
            return decode_memtable_key(data_iter_.key(), out_key);
        }
        [[nodiscard]] std::string_view value() const noexcept { return data_iter_.value(); }
        [[nodiscard]] EntryType entry_type() const noexcept { return data_iter_.entry_type(); }
        [[nodiscard]] uint64_t cache_hits() const noexcept { return cache_hits_; }
        [[nodiscard]] uint64_t cache_misses() const noexcept { return cache_misses_; }

    private:
        void init_sub_index_block() noexcept;
        void init_data_block() noexcept;
        void skip_empty_data_blocks_forward() noexcept;

        const SSTableReader* reader_;
        bool fill_cache_{true};
        uint64_t cache_hits_{0};
        uint64_t cache_misses_{0};
        BlockReader::Iterator top_index_iter_;
        std::shared_ptr<const CachedBlock> pinned_sub_index_block_;
        BlockReader current_sub_index_block_;
        BlockReader::Iterator sub_index_iter_;
        BlockHandle current_sub_index_handle_{};
        bool has_current_sub_index_handle_{false};

        std::shared_ptr<const CachedBlock> pinned_data_block_;
        BlockReader current_data_block_;
        BlockReader::Iterator data_iter_;
        BlockHandle current_handle_{};
        bool has_current_handle_{false};
        Status status_{Status::OK()};
    };

    [[nodiscard]] Iterator new_iterator(bool fill_cache = true) const noexcept {
        return Iterator(this, fill_cache);
    }

    /**
     * @brief Point lookup for the newest entry matching (series_id, ts).
     * @param out_value Populated with value bytes if found and not deleted.
     * @param is_deleted Optional flag set to true if the newest entry is a tombstone.
     * @return Status::OK() if found (Put), Status::NotFound() if missing or tombstone,
     *         or Status::Corruption() on checksum/format error.
     */
    [[nodiscard]] Status get(uint64_t series_id, Timestamp ts, std::string& out_value,
                             bool* is_deleted = nullptr) const;

    /**
     * @brief MVCC point lookup for the newest entry matching (series_id, ts) with
     *        sequence <= snapshot_sequence, reporting per-lookup Bloom & BlockCache metrics.
     */
    [[nodiscard]] Status get_at(uint64_t series_id, Timestamp ts, uint64_t snapshot_sequence,
                                std::string& out_value, bool* is_deleted = nullptr,
                                uint64_t* out_sequence = nullptr, bool fill_cache = true,
                                SSTableLookupMetrics* out_metrics = nullptr) const;

    /**
     * @brief Point lookup by exact raw encoded key.
     */
    [[nodiscard]] Status get_raw(std::string_view encoded_key, std::string& out_value,
                                 EntryType* out_type = nullptr) const;

    /**
     * @brief Retrieve the smallest and largest MemTableKeys stored in this SSTable.
     * @return Status::OK() on success, Status::NotFound() if empty, or Status::Corruption().
     */
    [[nodiscard]] Status key_bounds(MemTableKey& out_smallest, MemTableKey& out_largest) const;

    [[nodiscard]] const SSTableMetadata& metadata() const noexcept { return meta_; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return file_.path(); }
    [[nodiscard]] uint64_t file_size() const noexcept { return file_.size(); }
    [[nodiscard]] bool has_bloom_filter() const noexcept { return !bloom_filter_.empty(); }
    [[nodiscard]] bool has_two_level_index() const noexcept { return two_level_index_; }
    [[nodiscard]] uint64_t cache_id() const noexcept { return cache_id_; }
    [[nodiscard]] std::shared_ptr<BlockCache> block_cache() const noexcept {
        return options_.block_cache;
    }
    [[nodiscard]] uint64_t bloom_pruned_lookups() const noexcept {
        return bloom_pruned_lookups_.load(std::memory_order_relaxed);
    }

private:
    SSTableReader(MMapFile&& file, SSTableOptions options) noexcept;

    Status load_and_verify();
    Status read_raw_payload(const BlockHandle& handle, std::string_view& out_payload) const;
    Status read_block(const BlockHandle& handle, BlockReader& out_block) const;
    Status read_cached_block(const BlockHandle& handle,
                             bool allow_cache,
                             BlockReader& out_block,
                             std::shared_ptr<const CachedBlock>& out_pinned,
                             bool fill_cache = true,
                             bool* out_cache_hit = nullptr) const noexcept;

    MMapFile file_;
    SSTableOptions options_;
    uint64_t cache_id_{0};
    BlockReader index_block_;
    BlockReader meta_index_block_;
    BloomFilter bloom_filter_;
    bool two_level_index_{false};
    mutable std::atomic<uint64_t> bloom_pruned_lookups_{0};
    SSTableMetadata meta_{};
};

} // namespace vortex
