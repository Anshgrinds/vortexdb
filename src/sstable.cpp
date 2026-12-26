#include "vortex/sstable.hpp"
#include "vortex/block_cache.hpp"
#include "vortex/crc32c.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <utility>

namespace vortex {

namespace {

inline void put_fixed32_le(std::string& dst, uint32_t v) {
    char buf[4];
    buf[0] = static_cast<char>(v & 0xFF);
    buf[1] = static_cast<char>((v >> 8) & 0xFF);
    buf[2] = static_cast<char>((v >> 16) & 0xFF);
    buf[3] = static_cast<char>((v >> 24) & 0xFF);
    dst.append(buf, 4);
}

inline void put_fixed64_le(std::string& dst, uint64_t v) {
    char buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<char>((v >> (i * 8)) & 0xFF);
    }
    dst.append(buf, 8);
}

inline uint32_t get_fixed32_le(const char* p) noexcept {
    const auto* u = reinterpret_cast<const uint8_t*>(p);
    return static_cast<uint32_t>(u[0]) |
           (static_cast<uint32_t>(u[1]) << 8) |
           (static_cast<uint32_t>(u[2]) << 16) |
           (static_cast<uint32_t>(u[3]) << 24);
}

inline uint64_t get_fixed64_le(const char* p) noexcept {
    const auto* u = reinterpret_cast<const uint8_t*>(p);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(u[i]) << (i * 8);
    }
    return v;
}

inline void put_fixed64_be(std::string& dst, uint64_t v) {
    char buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<char>((v >> ((7 - i) * 8)) & 0xFF);
    }
    dst.append(buf, 8);
}

inline uint64_t get_fixed64_be(const char* p) noexcept {
    const auto* u = reinterpret_cast<const uint8_t*>(p);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v = (v << 8) | static_cast<uint64_t>(u[i]);
    }
    return v;
}

inline void put_varint32(std::string& dst, uint32_t v) {
    uint8_t buf[5];
    size_t n = 0;
    while (v >= 0x80U) {
        buf[n++] = static_cast<uint8_t>((v & 0x7FU) | 0x80U);
        v >>= 7;
    }
    buf[n++] = static_cast<uint8_t>(v);
    dst.append(reinterpret_cast<const char*>(buf), n);
}

inline void put_varint64(std::string& dst, uint64_t v) {
    uint8_t buf[10];
    size_t n = 0;
    while (v >= 0x80ULL) {
        buf[n++] = static_cast<uint8_t>((v & 0x7FULL) | 0x80ULL);
        v >>= 7;
    }
    buf[n++] = static_cast<uint8_t>(v);
    dst.append(reinterpret_cast<const char*>(buf), n);
}

inline const char* get_varint32_ptr(const char* p, const char* limit, uint32_t& out) noexcept {
    uint32_t result = 0;
    for (uint32_t shift = 0; shift <= 28 && p < limit; shift += 7) {
        const uint8_t byte = static_cast<uint8_t>(*p++);
        if (byte & 0x80U) {
            result |= static_cast<uint32_t>(byte & 0x7FU) << shift;
        } else {
            result |= static_cast<uint32_t>(byte) << shift;
            out = result;
            return p;
        }
    }
    return nullptr;
}

inline bool get_varint64(std::string_view& input, uint64_t& out) noexcept {
    uint64_t result = 0;
    size_t idx = 0;
    for (uint32_t shift = 0; shift <= 63 && idx < input.size(); shift += 7) {
        const uint8_t byte = static_cast<uint8_t>(input[idx++]);
        if (byte & 0x80U) {
            result |= static_cast<uint64_t>(byte & 0x7FU) << shift;
        } else {
            result |= static_cast<uint64_t>(byte) << shift;
            input.remove_prefix(idx);
            out = result;
            return true;
        }
    }
    return false;
}

} // namespace

// -----------------------------------------------------------------------------
// BlockHandle & Key Encoding
// -----------------------------------------------------------------------------

void BlockHandle::encode_to(std::string& dst) const {
    put_varint64(dst, offset);
    put_varint64(dst, size);
}

Status BlockHandle::decode_from(std::string_view& input, BlockHandle& out) {
    if (!get_varint64(input, out.offset) || !get_varint64(input, out.size)) {
        return Status::Corruption("Corrupted BlockHandle encoding");
    }
    return Status::OK();
}

std::string encode_memtable_key(const MemTableKey& key) {
    std::string out;
    out.reserve(24);
    put_fixed64_be(out, key.series_id);
    put_fixed64_be(out, key.timestamp);
    put_fixed64_be(out, ~key.sequence);
    return out;
}

Status decode_memtable_key(std::string_view encoded, MemTableKey& out_key) {
    if (encoded.size() != 24) {
        return Status::Corruption("Invalid encoded MemTableKey length (expected 24 bytes)");
    }
    out_key.series_id = get_fixed64_be(encoded.data());
    out_key.timestamp = get_fixed64_be(encoded.data() + 8);
    out_key.sequence = ~get_fixed64_be(encoded.data() + 16);
    return Status::OK();
}

// -----------------------------------------------------------------------------
// BlockBuilder
// -----------------------------------------------------------------------------

BlockBuilder::BlockBuilder(size_t restart_interval)
    : restart_interval_(restart_interval > 0 ? restart_interval : 1) {
    restarts_.push_back(0);
}

void BlockBuilder::reset() {
    buffer_.clear();
    restarts_.clear();
    restarts_.push_back(0);
    counter_ = 0;
    entry_count_ = 0;
    last_key_.clear();
    finished_ = false;
}

size_t BlockBuilder::current_size_estimate() const noexcept {
    return buffer_.size() + restarts_.size() * sizeof(uint32_t) + sizeof(uint32_t);
}

void BlockBuilder::add(std::string_view key, std::string_view value, EntryType type) {
    size_t shared = 0;
    if (counter_ < restart_interval_) {
        const size_t min_len = std::min(last_key_.size(), key.size());
        while (shared < min_len && last_key_[shared] == key[shared]) {
            ++shared;
        }
    } else {
        restarts_.push_back(static_cast<uint32_t>(buffer_.size()));
        counter_ = 0;
    }

    const size_t unshared = key.size() - shared;
    put_varint32(buffer_, static_cast<uint32_t>(shared));
    put_varint32(buffer_, static_cast<uint32_t>(unshared));
    put_varint32(buffer_, static_cast<uint32_t>(value.size()));
    buffer_.push_back(static_cast<char>(static_cast<uint8_t>(type)));
    buffer_.append(key.data() + shared, unshared);
    buffer_.append(value.data(), value.size());

    last_key_.assign(key.data(), key.size());
    ++counter_;
    ++entry_count_;
}

std::string_view BlockBuilder::finish() {
    if (!finished_) {
        for (uint32_t r : restarts_) {
            put_fixed32_le(buffer_, r);
        }
        put_fixed32_le(buffer_, static_cast<uint32_t>(restarts_.size()));
        finished_ = true;
    }
    return buffer_;
}

// -----------------------------------------------------------------------------
// BlockReader
// -----------------------------------------------------------------------------

Status BlockReader::init(std::string_view block_data) {
    if (block_data.size() < sizeof(uint32_t)) {
        return Status::Corruption("SSTable block smaller than restart count");
    }

    const uint32_t total_size = static_cast<uint32_t>(block_data.size());
    const uint32_t restarts_count = get_fixed32_le(block_data.data() + total_size - sizeof(uint32_t));
    const uint64_t restarts_bytes =
        static_cast<uint64_t>(restarts_count) * sizeof(uint32_t) + sizeof(uint32_t);

    if (restarts_count == 0 || restarts_bytes > total_size) {
        return Status::Corruption("Corrupted SSTable block restart array");
    }

    data_ = block_data.data();
    size_ = total_size;
    num_restarts_ = restarts_count;
    restarts_offset_ = total_size - static_cast<uint32_t>(restarts_bytes);

    for (uint32_t i = 0; i < num_restarts_; ++i) {
        const uint32_t r_off = get_restart_offset(i);
        if (r_off > restarts_offset_) {
            return Status::Corruption("Restart offset out of block bounds");
        }
        if (i > 0 && r_off < get_restart_offset(i - 1)) {
            return Status::Corruption("Restart offsets are not monotonic");
        }
    }

    return Status::OK();
}

uint32_t BlockReader::get_restart_offset(uint32_t index) const noexcept {
    return get_fixed32_le(data_ + restarts_offset_ + index * sizeof(uint32_t));
}

bool BlockReader::decode_key_at(uint32_t offset, std::string& out_key) const noexcept {
    if (offset >= restarts_offset_) {
        return false;
    }
    const char* p = data_ + offset;
    const char* limit = data_ + restarts_offset_;
    uint32_t shared = 0;
    uint32_t unshared = 0;
    uint32_t val_len = 0;

    p = get_varint32_ptr(p, limit, shared);
    if (!p) return false;
    p = get_varint32_ptr(p, limit, unshared);
    if (!p) return false;
    p = get_varint32_ptr(p, limit, val_len);
    if (!p) return false;
    if (p >= limit) return false; // 1B entry_type
    ++p;
    if (shared != 0 || static_cast<size_t>(limit - p) < static_cast<size_t>(unshared) + val_len) {
        return false;
    }
    out_key.assign(p, unshared);
    return true;
}

BlockReader::Iterator::Iterator(const BlockReader* block) noexcept
    : data_(block ? block->data_ : nullptr),
      restarts_offset_(block ? block->restarts_offset_ : 0),
      num_restarts_(block ? block->num_restarts_ : 0),
      current_offset_(restarts_offset_),
      next_offset_(restarts_offset_) {}

void BlockReader::Iterator::seek_to_restart_point(uint32_t index) noexcept {
    key_.clear();
    restart_index_ = index;
    const uint32_t offset = get_fixed32_le(data_ + restarts_offset_ + index * sizeof(uint32_t));
    current_offset_ = offset;
    next_offset_ = offset;
    value_ = std::string_view{};
}

bool BlockReader::Iterator::parse_next_entry() noexcept {
    current_offset_ = next_offset_;
    if (current_offset_ >= restarts_offset_) {
        current_offset_ = restarts_offset_;
        value_ = std::string_view{};
        return false;
    }

    const char* p = data_ + current_offset_;
    const char* limit = data_ + restarts_offset_;

    uint32_t shared = 0;
    uint32_t unshared = 0;
    uint32_t val_len = 0;
    p = get_varint32_ptr(p, limit, shared);
    if (!p) {
        status_ = Status::Corruption("Corrupted block entry shared length");
        current_offset_ = restarts_offset_;
        return false;
    }
    p = get_varint32_ptr(p, limit, unshared);
    if (!p) {
        status_ = Status::Corruption("Corrupted block entry unshared length");
        current_offset_ = restarts_offset_;
        return false;
    }
    p = get_varint32_ptr(p, limit, val_len);
    if (!p) {
        status_ = Status::Corruption("Corrupted block entry value length");
        current_offset_ = restarts_offset_;
        return false;
    }
    if (p >= limit) {
        status_ = Status::Corruption("Truncated block entry type");
        current_offset_ = restarts_offset_;
        return false;
    }

    const uint8_t raw_type = static_cast<uint8_t>(*p++);
    if (raw_type > static_cast<uint8_t>(EntryType::Delete)) {
        status_ = Status::Corruption("Unknown block entry type");
        current_offset_ = restarts_offset_;
        return false;
    }
    entry_type_ = static_cast<EntryType>(raw_type);

    if (shared > key_.size() ||
        static_cast<size_t>(limit - p) < static_cast<size_t>(unshared) + val_len) {
        status_ = Status::Corruption("Corrupted block entry payload bounds");
        current_offset_ = restarts_offset_;
        return false;
    }

    key_.resize(shared);
    key_.append(p, unshared);
    p += unshared;
    value_ = std::string_view(p, val_len);
    p += val_len;
    next_offset_ = static_cast<uint32_t>(p - data_);
    return true;
}

void BlockReader::Iterator::seek_to_first() noexcept {
    if (!data_ || restarts_offset_ == 0) {
        current_offset_ = restarts_offset_;
        return;
    }
    status_ = Status::OK();
    seek_to_restart_point(0);
    parse_next_entry();
}

void BlockReader::Iterator::seek_to_last() noexcept {
    if (!data_ || restarts_offset_ == 0 || num_restarts_ == 0) {
        current_offset_ = restarts_offset_;
        return;
    }
    status_ = Status::OK();
    seek_to_restart_point(num_restarts_ - 1);
    while (parse_next_entry()) {
        if (next_offset_ >= restarts_offset_) {
            return;
        }
    }
}

void BlockReader::Iterator::next() noexcept {
    if (!valid()) return;
    parse_next_entry();
}

void BlockReader::Iterator::seek(std::string_view target) noexcept {
    if (!data_ || restarts_offset_ == 0 || num_restarts_ == 0) {
        current_offset_ = restarts_offset_;
        return;
    }

    status_ = Status::OK();
    uint32_t left = 0;
    uint32_t right = num_restarts_ - 1;
    std::string mid_key;

    while (left < right) {
        const uint32_t mid = (left + right + 1) / 2;
        const uint32_t r_off = get_fixed32_le(data_ + restarts_offset_ + mid * sizeof(uint32_t));
        // Decode key directly at restart point (shared == 0)
        const char* p = data_ + r_off;
        const char* limit = data_ + restarts_offset_;
        uint32_t shared = 0, unshared = 0, val_len = 0;
        p = get_varint32_ptr(p, limit, shared);
        p = p ? get_varint32_ptr(p, limit, unshared) : nullptr;
        p = p ? get_varint32_ptr(p, limit, val_len) : nullptr;
        if (!p || p >= limit || shared != 0 ||
            static_cast<size_t>(limit - (p + 1)) < static_cast<size_t>(unshared) + val_len) {
            status_ = Status::Corruption("Corrupted restart entry during seek");
            current_offset_ = restarts_offset_;
            return;
        }
        mid_key.assign(p + 1, unshared);
        if (mid_key < target) {
            left = mid;
        } else {
            right = mid - 1;
        }
    }

    seek_to_restart_point(left);
    while (parse_next_entry()) {
        if (key_ >= target) {
            return;
        }
    }
}

// -----------------------------------------------------------------------------
// SSTableBuilder
// -----------------------------------------------------------------------------

SSTableBuilder::SSTableBuilder(std::filesystem::path path, SSTableOptions options)
    : path_(std::move(path)),
      options_(std::move(options)),
      data_block_(options_.block_restart_interval),
      index_block_(1),           // Index block uses restart interval 1 for fast binary seek
      top_level_index_block_(1), // Top-level index partition directory
      meta_index_block_(1) {}

SSTableBuilder::~SSTableBuilder() {
    if (opened_ && !finished_ && !abandoned_) {
        abandon();
    }
}

Status SSTableBuilder::open() {
    if (opened_) {
        return Status::InvalidArgument("SSTableBuilder already opened");
    }
    if (path_.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path_.parent_path(), ec);
        if (ec) {
            return Status::IOError("Failed to create parent directory: " + ec.message());
        }
    }
    file_.open(path_, std::ios::binary | std::ios::trunc);
    if (!file_.is_open()) {
        return Status::IOError("Failed to open SSTable file for writing: " + path_.string());
    }
    opened_ = true;
    return Status::OK();
}

Status SSTableBuilder::add(std::string_view key, std::string_view value, EntryType type) {
    if (!opened_ || finished_ || abandoned_) {
        return Status::InvalidArgument("SSTableBuilder is not in a writable state");
    }
    if (!status_.ok()) {
        return status_;
    }
    if (has_last_key_ && key < last_key_) {
        status_ = Status::InvalidArgument("Keys must be added to SSTableBuilder in sorted order");
        return status_;
    }

    data_block_.add(key, value, type);
    last_key_.assign(key.data(), key.size());
    has_last_key_ = true;

    if (options_.enable_bloom_filter) {
        const std::string_view lookup_key = BloomFilter::extract_lookup_key(key);
        if (bloom_keys_.empty() || lookup_key != last_bloom_key_) {
            bloom_keys_.emplace_back(lookup_key);
            last_bloom_key_.assign(lookup_key.data(), lookup_key.size());
        }
    }

    meta_.entry_count++;
    meta_.raw_key_bytes += key.size();
    meta_.raw_value_bytes += value.size();

    if (data_block_.current_size_estimate() >= options_.block_size) {
        status_ = flush_data_block();
    }
    return status_;
}

Status SSTableBuilder::add(const MemTableKey& key, std::string_view value, EntryType type) {
    if (meta_.entry_count == 0 || key.sequence < meta_.min_sequence) {
        meta_.min_sequence = key.sequence;
    }
    if (meta_.entry_count == 0 || key.sequence > meta_.max_sequence) {
        meta_.max_sequence = key.sequence;
    }
    const std::string encoded = encode_memtable_key(key);
    return add(encoded, value, type);
}

Status SSTableBuilder::write_from_memtable(const SkipListMemTable& memtable) {
    auto it = memtable.new_iterator();
    it.seek_to_first();
    while (it.valid()) {
        Status s = add(it.key(), it.value(), it.entry_type());
        if (!s.ok()) {
            return s;
        }
        it.next();
    }
    return Status::OK();
}

Status SSTableBuilder::write_raw_block(std::string_view block_bytes, CompressionType compression,
                                       BlockHandle& out_handle) {
    out_handle.offset = offset_;
    out_handle.size = block_bytes.size();

    char trailer[SSTABLE_BLOCK_TRAILER_SIZE];
    trailer[0] = static_cast<char>(static_cast<uint8_t>(compression));

    uint32_t crc = CRC32C::calculate(block_bytes.data(), block_bytes.size(), 0);
    crc = CRC32C::calculate(trailer, 1, crc);
    const uint32_t masked_crc = CRC32C::mask(crc);

    trailer[1] = static_cast<char>(masked_crc & 0xFF);
    trailer[2] = static_cast<char>((masked_crc >> 8) & 0xFF);
    trailer[3] = static_cast<char>((masked_crc >> 16) & 0xFF);
    trailer[4] = static_cast<char>((masked_crc >> 24) & 0xFF);

    file_.write(block_bytes.data(), static_cast<std::streamsize>(block_bytes.size()));
    file_.write(trailer, SSTABLE_BLOCK_TRAILER_SIZE);
    if (!file_.good()) {
        return Status::IOError("Failed writing block to SSTable file");
    }

    offset_ += block_bytes.size() + SSTABLE_BLOCK_TRAILER_SIZE;
    return Status::OK();
}

Status SSTableBuilder::flush_index_partition() {
    if (index_block_.empty()) {
        return Status::OK();
    }
    const std::string_view raw = index_block_.finish();
    BlockHandle part_handle;
    Status s = write_raw_block(raw, CompressionType::None, part_handle);
    if (!s.ok()) {
        return s;
    }

    std::string encoded_handle;
    part_handle.encode_to(encoded_handle);
    top_level_index_block_.add(last_index_key_, encoded_handle, EntryType::Put);
    meta_.index_partition_count++;

    index_block_.reset();
    return Status::OK();
}

Status SSTableBuilder::flush_data_block() {
    if (data_block_.empty()) {
        return Status::OK();
    }
    const std::string_view raw = data_block_.finish();
    BlockHandle handle;
    Status s = write_raw_block(raw, CompressionType::None, handle);
    if (!s.ok()) {
        return s;
    }

    std::string encoded_handle;
    handle.encode_to(encoded_handle);
    index_block_.add(last_key_, encoded_handle, EntryType::Put);
    last_index_key_ = last_key_;
    meta_.data_block_count++;

    data_block_.reset();

    if (options_.enable_two_level_index &&
        index_block_.current_size_estimate() >= options_.index_block_size) {
        return flush_index_partition();
    }
    return Status::OK();
}

Status SSTableBuilder::finish() {
    if (!opened_ || finished_ || abandoned_) {
        return Status::InvalidArgument("SSTableBuilder cannot finish in current state");
    }
    if (!status_.ok()) {
        return status_;
    }

    status_ = flush_data_block();
    if (!status_.ok()) return status_;

    BlockHandle bloom_handle{};
    bool has_bloom = false;
    if (options_.enable_bloom_filter) {
        BloomFilter filter;
        filter.build(bloom_keys_, options_.bloom_false_positive_rate);
        status_ = write_raw_block(filter.serialized(), CompressionType::None, bloom_handle);
        if (!status_.ok()) return status_;
        meta_.bloom_filter_bytes = filter.serialized().size();
        meta_.bloom_filter_probes = filter.num_probes();
        has_bloom = true;
    }

    BlockHandle index_handle{};
    if (options_.enable_two_level_index) {
        status_ = flush_index_partition();
        if (!status_.ok()) return status_;
        status_ = write_raw_block(top_level_index_block_.finish(), CompressionType::None,
                                  index_handle);
        if (!status_.ok()) return status_;
    } else {
        status_ = write_raw_block(index_block_.finish(), CompressionType::None, index_handle);
        if (!status_.ok()) return status_;
    }

    const uint64_t now_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());

    auto add_meta_u64 = [&](std::string_view k, uint64_t v) {
        std::string val;
        put_fixed64_le(val, v);
        meta_index_block_.add(k, val, EntryType::Put);
    };

    // Keys added in strict ASCII lexicographical order
    add_meta_u64("vortex.bloom_filter_bytes", meta_.bloom_filter_bytes);
    add_meta_u64("vortex.bloom_filter_probes", meta_.bloom_filter_probes);
    add_meta_u64("vortex.created_at_ns", now_ns);
    add_meta_u64("vortex.data_block_count", meta_.data_block_count);
    add_meta_u64("vortex.entry_count", meta_.entry_count);
    if (has_bloom) {
        std::string encoded_bloom;
        bloom_handle.encode_to(encoded_bloom);
        meta_index_block_.add("vortex.filter.bloom", encoded_bloom, EntryType::Put);
    }
    add_meta_u64("vortex.index.two_level", options_.enable_two_level_index ? 1ULL : 0ULL);
    add_meta_u64("vortex.index_partition_count", meta_.index_partition_count);
    add_meta_u64("vortex.max_sequence", meta_.max_sequence);
    add_meta_u64("vortex.min_sequence", meta_.min_sequence);
    add_meta_u64("vortex.raw_key_bytes", meta_.raw_key_bytes);
    add_meta_u64("vortex.raw_value_bytes", meta_.raw_value_bytes);

    BlockHandle meta_handle;
    status_ = write_raw_block(meta_index_block_.finish(), CompressionType::None, meta_handle);
    if (!status_.ok()) return status_;

    // Encode fixed 48-byte footer
    std::string footer;
    footer.reserve(SSTABLE_FOOTER_SIZE);
    put_fixed64_le(footer, meta_handle.offset);
    put_fixed64_le(footer, meta_handle.size);
    put_fixed64_le(footer, index_handle.offset);
    put_fixed64_le(footer, index_handle.size);

    std::string ver_bytes;
    put_fixed32_le(ver_bytes, SSTABLE_FORMAT_VERSION);

    uint32_t fcrc = CRC32C::calculate(footer.data(), footer.size(), 0);
    fcrc = CRC32C::calculate(ver_bytes.data(), ver_bytes.size(), fcrc);
    put_fixed32_le(footer, CRC32C::mask(fcrc));
    footer.append(ver_bytes);
    put_fixed64_le(footer, SSTABLE_MAGIC);

    file_.write(footer.data(), static_cast<std::streamsize>(footer.size()));
    file_.flush();
    if (!file_.good()) {
        status_ = Status::IOError("Failed writing SSTable footer");
        return status_;
    }

    offset_ += SSTABLE_FOOTER_SIZE;
    meta_.file_size = offset_;
    file_.close();
    finished_ = true;
    return Status::OK();
}

void SSTableBuilder::abandon() noexcept {
    if (file_.is_open()) {
        file_.close();
    }
    abandoned_ = true;
}

// -----------------------------------------------------------------------------
// SSTableReader
// -----------------------------------------------------------------------------

SSTableReader::SSTableReader(MMapFile&& file, SSTableOptions options) noexcept
    : file_(std::move(file)),
      options_(std::move(options)),
      cache_id_(options_.block_cache ? options_.block_cache->new_id() : 0) {}

Status SSTableReader::open(const std::filesystem::path& path,
                           std::unique_ptr<SSTableReader>& out_reader,
                           SSTableOptions options) {
    MMapFile mmap_file;
    Status s = mmap_file.open(path, MMapAccess::ReadOnly);
    if (!s.ok()) {
        return s;
    }
    mmap_file.advise(MMapAdvice::Random);

    std::unique_ptr<SSTableReader> reader(
        new SSTableReader(std::move(mmap_file), std::move(options)));
    s = reader->load_and_verify();
    if (!s.ok()) {
        return s;
    }
    out_reader = std::move(reader);
    return Status::OK();
}

Status SSTableReader::read_raw_payload(const BlockHandle& handle,
                                       std::string_view& out_payload) const {
    if (file_.size() < SSTABLE_FOOTER_SIZE) {
        return Status::Corruption("SSTable file smaller than footer");
    }
    const uint64_t data_limit = file_.size() - SSTABLE_FOOTER_SIZE;
    if (handle.offset > data_limit ||
        handle.size + SSTABLE_BLOCK_TRAILER_SIZE > data_limit - handle.offset) {
        return Status::Corruption("SSTable block handle out of file bounds");
    }

    const char* block_ptr = reinterpret_cast<const char*>(file_.data()) + handle.offset;
    const char* trailer = block_ptr + handle.size;

    const auto compression = static_cast<CompressionType>(static_cast<uint8_t>(trailer[0]));
    if (compression != CompressionType::None) {
        return Status::Corruption("Unsupported SSTable block compression type");
    }

    if (options_.verify_checksums_on_read) {
        const uint32_t expected_crc = CRC32C::unmask(get_fixed32_le(trailer + 1));
        const uint32_t actual_crc =
            CRC32C::calculate(block_ptr, static_cast<size_t>(handle.size + 1), 0);
        if (actual_crc != expected_crc) {
            return Status::Corruption("SSTable block CRC32-C checksum mismatch");
        }
    }

    out_payload = std::string_view(block_ptr, static_cast<size_t>(handle.size));
    return Status::OK();
}

Status SSTableReader::read_block(const BlockHandle& handle, BlockReader& out_block) const {
    std::string_view payload;
    Status s = read_raw_payload(handle, payload);
    if (!s.ok()) {
        return s;
    }
    return out_block.init(payload);
}

Status SSTableReader::read_cached_block(const BlockHandle& handle,
                                        bool allow_cache,
                                        BlockReader& out_block,
                                        std::shared_ptr<const CachedBlock>& out_pinned,
                                        bool fill_cache,
                                        bool* out_cache_hit) const noexcept {
    if (out_cache_hit != nullptr) {
        *out_cache_hit = false;
    }
    if (allow_cache && options_.block_cache != nullptr) {
        try {
            const BlockCacheKey key{cache_id_, handle.offset};
            if (auto cached = options_.block_cache->get(key)) {
                if (cached->has_reader) {
                    if (out_cache_hit != nullptr) {
                        *out_cache_hit = true;
                    }
                    out_pinned = std::move(cached);
                    out_block = out_pinned->reader;
                    return Status::OK();
                }
            }

            std::string_view payload;
            Status s = read_raw_payload(handle, payload);
            if (!s.ok()) {
                return s;
            }

            if (!fill_cache) {
                out_pinned.reset();
                return out_block.init(payload);
            }

            std::shared_ptr<const CachedBlock> new_block;
            s = CachedBlock::create_block(std::string(payload), new_block);
            if (!s.ok()) {
                return s;
            }

            options_.block_cache->insert(key, new_block);
            out_pinned = std::move(new_block);
            out_block = out_pinned->reader;
            return Status::OK();
        } catch (const std::bad_alloc&) {
            return Status::OutOfMemory("Failed to allocate cached SSTable block");
        }
    }

    out_pinned.reset();
    return read_block(handle, out_block);
}

Status SSTableReader::load_and_verify() {
    if (file_.size() < SSTABLE_FOOTER_SIZE) {
        return Status::Corruption("File is too small to be a valid SSTable");
    }

    const char* footer =
        reinterpret_cast<const char*>(file_.data()) + (file_.size() - SSTABLE_FOOTER_SIZE);

    const uint64_t magic = get_fixed64_le(footer + 40);
    if (magic != SSTABLE_MAGIC) {
        return Status::Corruption("Invalid SSTable magic number");
    }

    const uint32_t version = get_fixed32_le(footer + 36);
    if (version != SSTABLE_FORMAT_VERSION) {
        return Status::Corruption("Unsupported SSTable format version");
    }

    const uint32_t expected_fcrc = CRC32C::unmask(get_fixed32_le(footer + 32));
    uint32_t actual_fcrc = CRC32C::calculate(footer, 32, 0);
    actual_fcrc = CRC32C::calculate(footer + 36, 4, actual_fcrc);
    if (actual_fcrc != expected_fcrc) {
        return Status::Corruption("SSTable footer CRC32-C mismatch");
    }

    BlockHandle meta_handle{get_fixed64_le(footer), get_fixed64_le(footer + 8)};
    BlockHandle index_handle{get_fixed64_le(footer + 16), get_fixed64_le(footer + 24)};

    Status s = read_block(meta_handle, meta_index_block_);
    if (!s.ok()) return s;

    s = read_block(index_handle, index_block_);
    if (!s.ok()) return s;

    meta_.file_size = file_.size();
    meta_.format_version = version;

    BlockHandle bloom_handle{};
    bool has_bloom_handle = false;

    auto meta_it = meta_index_block_.new_iterator();
    meta_it.seek_to_first();
    while (meta_it.valid()) {
        const std::string_view k = meta_it.key();
        const std::string_view v = meta_it.value();
        if (k == "vortex.filter.bloom") {
            std::string_view handle_view = v;
            s = BlockHandle::decode_from(handle_view, bloom_handle);
            if (!s.ok()) return s;
            has_bloom_handle = true;
        } else if (v.size() == 8) {
            const uint64_t val = get_fixed64_le(v.data());
            if (k == "vortex.entry_count") meta_.entry_count = val;
            else if (k == "vortex.data_block_count") meta_.data_block_count = val;
            else if (k == "vortex.index_partition_count") meta_.index_partition_count = val;
            else if (k == "vortex.bloom_filter_bytes") meta_.bloom_filter_bytes = val;
            else if (k == "vortex.bloom_filter_probes") {
                meta_.bloom_filter_probes = static_cast<uint8_t>(val);
            } else if (k == "vortex.index.two_level") two_level_index_ = (val != 0);
            else if (k == "vortex.min_sequence") meta_.min_sequence = val;
            else if (k == "vortex.max_sequence") meta_.max_sequence = val;
            else if (k == "vortex.raw_key_bytes") meta_.raw_key_bytes = val;
            else if (k == "vortex.raw_value_bytes") meta_.raw_value_bytes = val;
        }
        meta_it.next();
    }
    if (!meta_it.status().ok()) {
        return meta_it.status();
    }

    if (has_bloom_handle) {
        std::string_view bloom_payload;
        s = read_raw_payload(bloom_handle, bloom_payload);
        if (!s.ok()) return s;
        s = bloom_filter_.load(bloom_payload);
        if (!s.ok()) return s;
    }

    return Status::OK();
}

// -----------------------------------------------------------------------------
// SSTableReader::Iterator
// -----------------------------------------------------------------------------

SSTableReader::Iterator::Iterator(const SSTableReader* reader, bool fill_cache) noexcept
    : reader_(reader),
      fill_cache_(fill_cache),
      top_index_iter_(reader ? reader->index_block_.new_iterator() : BlockReader::Iterator()) {}

void SSTableReader::Iterator::init_sub_index_block() noexcept {
    if (!reader_ || !reader_->two_level_index_) {
        return;
    }
    if (!top_index_iter_.valid()) {
        sub_index_iter_ = BlockReader::Iterator();
        current_sub_index_block_ = BlockReader();
        pinned_sub_index_block_.reset();
        has_current_sub_index_handle_ = false;
        return;
    }

    std::string_view handle_bytes = top_index_iter_.value();
    BlockHandle handle;
    Status s = BlockHandle::decode_from(handle_bytes, handle);
    if (!s.ok()) {
        status_ = s;
        sub_index_iter_ = BlockReader::Iterator();
        current_sub_index_block_ = BlockReader();
        pinned_sub_index_block_.reset();
        has_current_sub_index_handle_ = false;
        return;
    }

    if (has_current_sub_index_handle_ && handle.offset == current_sub_index_handle_.offset &&
        handle.size == current_sub_index_handle_.size) {
        sub_index_iter_ = current_sub_index_block_.new_iterator();
        return;
    }

    sub_index_iter_ = BlockReader::Iterator();
    BlockReader next_block;
    std::shared_ptr<const CachedBlock> next_pinned;
    bool cache_hit = false;
    const bool check_cache =
        reader_->options_.cache_index_blocks && reader_->options_.block_cache != nullptr;
    s = reader_->read_cached_block(
        handle, reader_->options_.cache_index_blocks, next_block, next_pinned,
        fill_cache_, &cache_hit);
    if (check_cache) {
        if (cache_hit) {
            ++cache_hits_;
        } else {
            ++cache_misses_;
        }
    }
    if (!s.ok()) {
        status_ = s;
        current_sub_index_block_ = BlockReader();
        pinned_sub_index_block_.reset();
        has_current_sub_index_handle_ = false;
        return;
    }

    pinned_sub_index_block_ = std::move(next_pinned);
    current_sub_index_block_ = next_block;
    current_sub_index_handle_ = handle;
    has_current_sub_index_handle_ = true;
    sub_index_iter_ = current_sub_index_block_.new_iterator();
}

void SSTableReader::Iterator::init_data_block() noexcept {
    const BlockReader::Iterator& active_idx =
        (reader_ && reader_->two_level_index_) ? sub_index_iter_ : top_index_iter_;

    if (!active_idx.valid()) {
        data_iter_ = BlockReader::Iterator();
        current_data_block_ = BlockReader();
        pinned_data_block_.reset();
        has_current_handle_ = false;
        return;
    }

    std::string_view handle_bytes = active_idx.value();
    BlockHandle handle;
    Status s = BlockHandle::decode_from(handle_bytes, handle);
    if (!s.ok()) {
        status_ = s;
        data_iter_ = BlockReader::Iterator();
        current_data_block_ = BlockReader();
        pinned_data_block_.reset();
        has_current_handle_ = false;
        return;
    }

    if (has_current_handle_ && handle.offset == current_handle_.offset &&
        handle.size == current_handle_.size) {
        data_iter_ = current_data_block_.new_iterator();
        return;
    }

    data_iter_ = BlockReader::Iterator();
    BlockReader next_block;
    std::shared_ptr<const CachedBlock> next_pinned;
    bool cache_hit = false;
    const bool check_cache = reader_->options_.block_cache != nullptr;
    s = reader_->read_cached_block(handle, true, next_block, next_pinned, fill_cache_, &cache_hit);
    if (check_cache) {
        if (cache_hit) {
            ++cache_hits_;
        } else {
            ++cache_misses_;
        }
    }
    if (!s.ok()) {
        status_ = s;
        current_data_block_ = BlockReader();
        pinned_data_block_.reset();
        has_current_handle_ = false;
        return;
    }

    pinned_data_block_ = std::move(next_pinned);
    current_data_block_ = next_block;
    current_handle_ = handle;
    has_current_handle_ = true;
    data_iter_ = current_data_block_.new_iterator();
}

void SSTableReader::Iterator::skip_empty_data_blocks_forward() noexcept {
    while (!data_iter_.valid()) {
        if (!data_iter_.status().ok()) {
            status_ = data_iter_.status();
            return;
        }
        if (reader_ && reader_->two_level_index_) {
            if (sub_index_iter_.valid()) {
                sub_index_iter_.next();
                if (!sub_index_iter_.status().ok()) {
                    status_ = sub_index_iter_.status();
                    return;
                }
            }
            while (!sub_index_iter_.valid()) {
                if (!sub_index_iter_.status().ok()) {
                    status_ = sub_index_iter_.status();
                    return;
                }
                if (!top_index_iter_.valid()) {
                    if (!top_index_iter_.status().ok()) {
                        status_ = top_index_iter_.status();
                    }
                    data_iter_ = BlockReader::Iterator();
                    return;
                }
                top_index_iter_.next();
                if (!top_index_iter_.status().ok()) {
                    status_ = top_index_iter_.status();
                    return;
                }
                if (!top_index_iter_.valid()) {
                    data_iter_ = BlockReader::Iterator();
                    return;
                }
                init_sub_index_block();
                if (!status_.ok()) return;
                sub_index_iter_.seek_to_first();
                if (!sub_index_iter_.status().ok()) {
                    status_ = sub_index_iter_.status();
                    return;
                }
            }
            init_data_block();
            if (!status_.ok()) return;
            data_iter_.seek_to_first();
            if (!data_iter_.status().ok()) {
                status_ = data_iter_.status();
                return;
            }
        } else {
            if (!top_index_iter_.valid()) {
                if (!top_index_iter_.status().ok()) {
                    status_ = top_index_iter_.status();
                }
                return;
            }
            top_index_iter_.next();
            if (!top_index_iter_.status().ok()) {
                status_ = top_index_iter_.status();
                return;
            }
            if (!top_index_iter_.valid()) {
                data_iter_ = BlockReader::Iterator();
                return;
            }
            init_data_block();
            if (!status_.ok()) return;
            data_iter_.seek_to_first();
            if (!data_iter_.status().ok()) {
                status_ = data_iter_.status();
                return;
            }
        }
    }
}

void SSTableReader::Iterator::seek_to_first() noexcept {
    if (!reader_) return;
    status_ = Status::OK();
    top_index_iter_.seek_to_first();
    if (!top_index_iter_.status().ok()) {
        status_ = top_index_iter_.status();
        data_iter_ = BlockReader::Iterator();
        return;
    }
    if (reader_->two_level_index_) {
        init_sub_index_block();
        if (!status_.ok()) return;
        if (top_index_iter_.valid()) {
            sub_index_iter_.seek_to_first();
            if (!sub_index_iter_.status().ok()) {
                status_ = sub_index_iter_.status();
                data_iter_ = BlockReader::Iterator();
                return;
            }
        }
    }
    init_data_block();
    if (!status_.ok()) return;
    if (data_iter_.valid() ||
        (reader_->two_level_index_ ? sub_index_iter_.valid() : top_index_iter_.valid())) {
        data_iter_.seek_to_first();
        if (!data_iter_.status().ok()) {
            status_ = data_iter_.status();
            return;
        }
        skip_empty_data_blocks_forward();
    }
}

void SSTableReader::Iterator::seek(std::string_view encoded_key) noexcept {
    if (!reader_) return;
    status_ = Status::OK();
    top_index_iter_.seek(encoded_key);
    if (!top_index_iter_.status().ok()) {
        status_ = top_index_iter_.status();
        data_iter_ = BlockReader::Iterator();
        return;
    }
    if (reader_->two_level_index_) {
        init_sub_index_block();
        if (!status_.ok()) return;
        if (top_index_iter_.valid()) {
            sub_index_iter_.seek(encoded_key);
            if (!sub_index_iter_.status().ok()) {
                status_ = sub_index_iter_.status();
                return;
            }
        }
    }
    init_data_block();
    if (!status_.ok()) return;
    if (reader_->two_level_index_ ? sub_index_iter_.valid() : top_index_iter_.valid()) {
        data_iter_.seek(encoded_key);
        if (!data_iter_.status().ok()) {
            status_ = data_iter_.status();
            return;
        }
        skip_empty_data_blocks_forward();
    }
}

void SSTableReader::Iterator::seek(const MemTableKey& key) noexcept {
    const std::string encoded = encode_memtable_key(key);
    seek(encoded);
}

void SSTableReader::Iterator::next() noexcept {
    if (!valid()) return;
    data_iter_.next();
    if (!data_iter_.status().ok()) {
        status_ = data_iter_.status();
        return;
    }
    skip_empty_data_blocks_forward();
}

// -----------------------------------------------------------------------------
// SSTableReader Point Lookups
// -----------------------------------------------------------------------------

Status SSTableReader::get_raw(std::string_view encoded_key, std::string& out_value,
                              EntryType* out_type) const {
    if (!bloom_filter_.empty() &&
        !bloom_filter_.may_contain(BloomFilter::extract_lookup_key(encoded_key))) {
        bloom_pruned_lookups_.fetch_add(1, std::memory_order_relaxed);
        return Status::NotFound();
    }

    Iterator it(this);
    it.seek(encoded_key);
    if (!it.status().ok()) {
        return it.status();
    }
    if (!it.valid() || it.key() != encoded_key) {
        return Status::NotFound();
    }
    if (out_type) {
        *out_type = it.entry_type();
    }
    if (it.entry_type() == EntryType::Put) {
        out_value.assign(it.value().data(), it.value().size());
    } else {
        out_value.clear();
    }
    return Status::OK();
}

Status SSTableReader::get(uint64_t series_id, Timestamp ts, std::string& out_value,
                          bool* is_deleted) const {
    return get_at(series_id, ts, UINT64_MAX, out_value, is_deleted, nullptr, true, nullptr);
}

Status SSTableReader::get_at(uint64_t series_id, Timestamp ts, uint64_t snapshot_sequence,
                             std::string& out_value, bool* is_deleted,
                             uint64_t* out_sequence, bool fill_cache,
                             SSTableLookupMetrics* out_metrics) const {
    if (is_deleted != nullptr) *is_deleted = false;
    if (out_sequence != nullptr) *out_sequence = 0;
    if (out_metrics != nullptr) *out_metrics = SSTableLookupMetrics{};

    const MemTableKey search_key(series_id, ts, snapshot_sequence);
    const std::string encoded_search = encode_memtable_key(search_key);

    if (!bloom_filter_.empty() &&
        !bloom_filter_.may_contain(BloomFilter::extract_lookup_key(encoded_search))) {
        bloom_pruned_lookups_.fetch_add(1, std::memory_order_relaxed);
        if (out_metrics != nullptr) {
            out_metrics->bloom_pruned = true;
        }
        return Status::NotFound();
    }

    Iterator it(this, fill_cache);
    it.seek(encoded_search);
    if (out_metrics != nullptr) {
        out_metrics->block_cache_hits = it.cache_hits();
        out_metrics->block_cache_misses = it.cache_misses();
    }
    if (!it.status().ok()) {
        return it.status();
    }
    if (!it.valid()) {
        return Status::NotFound();
    }

    MemTableKey found;
    Status s = it.memtable_key(found);
    if (!s.ok()) {
        return s;
    }
    if (found.series_id != series_id || found.timestamp != ts) {
        return Status::NotFound();
    }
    if (out_sequence != nullptr) {
        *out_sequence = found.sequence;
    }
    if (it.entry_type() == EntryType::Delete) {
        if (is_deleted != nullptr) *is_deleted = true;
        out_value.clear();
        return Status::NotFound();
    }
    out_value.assign(it.value().data(), it.value().size());
    return Status::OK();
}

Status SSTableReader::key_bounds(MemTableKey& out_smallest, MemTableKey& out_largest) const {
    if (meta_.entry_count == 0) {
        return Status::NotFound("SSTable is empty");
    }

    Iterator it(this);
    it.seek_to_first();
    if (!it.status().ok()) {
        return it.status();
    }
    if (!it.valid()) {
        return Status::NotFound("SSTable contains no readable entries");
    }
    Status s = it.memtable_key(out_smallest);
    if (!s.ok()) {
        return s;
    }

    auto idx_it = index_block_.new_iterator();
    idx_it.seek_to_last();
    if (!idx_it.status().ok()) {
        return idx_it.status();
    }
    if (!idx_it.valid()) {
        return Status::Corruption("Non-empty SSTable has empty index block");
    }
    return decode_memtable_key(idx_it.key(), out_largest);
}

} // namespace vortex
