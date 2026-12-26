#include "vortex/fault_injection.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace vortex {

namespace {

using SteadyClock = std::chrono::steady_clock;

inline constexpr const char* kManifestFilename = "VORTEXDB_MANIFEST";
inline constexpr const char* kSstablesSubdir = "sstables";
inline constexpr const char* kWalFilename = "vortex.wal";
inline constexpr const char* kVectorIndexFilename = "vectors.vtxhnsw";
inline constexpr const char* kVectorMetaFilename = "vectors.vtxmeta";

inline constexpr uint8_t kVectorMetaMagic[8] = {'V', 'T', 'X', 'M', 'E', 'T', 'A', '1'};
inline constexpr uint32_t kVectorMetaVersion = 1u;
inline constexpr size_t kVectorMetaHeaderSize = 20;
inline constexpr size_t kVectorMetaEntrySize = 32;
inline constexpr size_t kVectorMetaFooterSize = 4;

inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    }
    return v;
}

inline void write_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

bool ends_with(std::string_view sv, std::string_view suffix) noexcept {
    return sv.size() >= suffix.size() &&
           sv.substr(sv.size() - suffix.size()) == suffix;
}

bool parse_sstable_filename(const std::string& name,
                            size_t& out_level,
                            uint64_t& out_file_num) noexcept {
    if (name.size() < 7 || name[0] != 'L') {
        return false;
    }
    const std::string_view sv(name);
    if (!ends_with(sv, ".sst")) {
        return false;
    }
    const size_t underscore = sv.find('_');
    if (underscore == std::string_view::npos || underscore <= 1 ||
        underscore + 1 >= sv.size() - 4) {
        return false;
    }

    const std::string_view level_sv = sv.substr(1, underscore - 1);
    const std::string_view num_sv =
        sv.substr(underscore + 1, (sv.size() - 4) - (underscore + 1));

    size_t lvl = 0;
    for (char c : level_sv) {
        if (c < '0' || c > '9') return false;
        lvl = lvl * 10 + static_cast<size_t>(c - '0');
    }
    uint64_t fnum = 0;
    for (char c : num_sv) {
        if (c < '0' || c > '9') return false;
        if (fnum > (std::numeric_limits<uint64_t>::max)() / 10ULL) return false;
        fnum = fnum * 10ULL + static_cast<uint64_t>(c - '0');
    }
    if (fnum == 0) {
        return false;
    }
    out_level = lvl;
    out_file_num = fnum;
    return true;
}

std::filesystem::path format_sstable_filename(const std::filesystem::path& sst_dir,
                                              size_t level,
                                              uint64_t file_number,
                                              bool temp) {
    std::ostringstream oss;
    oss << "L" << level << "_" << std::setw(6) << std::setfill('0') << file_number << ".sst";
    if (temp) {
        oss << ".tmp";
    }
    return sst_dir / oss.str();
}

Status read_entire_file(const std::filesystem::path& path, std::vector<uint8_t>& out_bytes) {
    out_bytes.clear();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        return Status::NotFound("File does not exist: " + path.string());
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return Status::IOError("Failed to open file for reading: " + path.string());
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0) {
        return Status::IOError("Failed to query file size: " + path.string());
    }
    out_bytes.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) {
        if (!ifs.read(reinterpret_cast<char*>(out_bytes.data()), sz)) {
            return Status::IOError("Failed to read file bytes: " + path.string());
        }
    }
    return Status::OK();
}

Status write_entire_file(const std::filesystem::path& path, std::span<const uint8_t> bytes) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::IOError("Failed to open file for writing: " + path.string());
    }
    if (!bytes.empty()) {
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    ofs.flush();
    if (!ofs) {
        return Status::IOError("Failed to flush file bytes: " + path.string());
    }
    return Status::OK();
}

Status copy_file_stream(const std::filesystem::path& src,
                        const std::filesystem::path& dst,
                        uint64_t& out_bytes_copied) {
    out_bytes_copied = 0;
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            return Status::IOError("Failed to create destination directory: " + ec.message());
        }
    }
    std::ifstream ifs(src, std::ios::binary);
    if (!ifs) {
        return Status::IOError("Failed to open source file for snapshot copy: " + src.string());
    }
    std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::IOError("Failed to open destination file for snapshot copy: " + dst.string());
    }

    std::array<char, 65536> buf{};
    while (ifs) {
        ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            ofs.write(buf.data(), got);
            if (!ofs) {
                return Status::IOError("Failed writing snapshot copy to: " + dst.string());
            }
            out_bytes_copied += static_cast<uint64_t>(got);
        }
    }
    ofs.flush();
    if (!ofs) {
        return Status::IOError("Failed flushing snapshot copy to: " + dst.string());
    }
    return Status::OK();
}

struct RawWalRecordSpan {
    uint64_t offset{0};
    uint32_t payload_length{0};
    uint32_t checksum{0};
    uint8_t type{0};
    uint64_t total_size{0};
};

std::vector<RawWalRecordSpan> scan_wal_record_spans(std::span<const uint8_t> raw) {
    std::vector<RawWalRecordSpan> spans;
    uint64_t offset = 0;
    const uint64_t total = static_cast<uint64_t>(raw.size());
    while (offset + sizeof(WalRecordHeader) <= total) {
        WalRecordHeader hdr{};
        std::memcpy(&hdr, raw.data() + offset, sizeof(WalRecordHeader));
        if (hdr.length > (64U * 1024U * 1024U)) {
            break;
        }
        const uint64_t rec_total = static_cast<uint64_t>(sizeof(WalRecordHeader)) + hdr.length;
        if (offset + rec_total > total) {
            break;
        }
        uint32_t expected_crc = CRC32C::calculate(&hdr.type, 1);
        if (hdr.length > 0) {
            expected_crc = CRC32C::calculate(
                raw.data() + offset + sizeof(WalRecordHeader), hdr.length, expected_crc);
        }
        if (expected_crc != hdr.checksum) {
            break;
        }
        RawWalRecordSpan s;
        s.offset = offset;
        s.payload_length = hdr.length;
        s.checksum = hdr.checksum;
        s.type = hdr.type;
        s.total_size = rec_total;
        spans.push_back(s);
        offset += rec_total;
    }
    return spans;
}

std::vector<uint8_t> build_framed_wal_record(WalRecordType type,
                                             std::span<const uint8_t> payload) {
    const uint8_t type_byte = static_cast<uint8_t>(type);
    uint32_t crc = CRC32C::calculate(&type_byte, 1);
    if (!payload.empty()) {
        crc = CRC32C::calculate(payload.data(), payload.size(), crc);
    }

    WalRecordHeader hdr{};
    hdr.length = static_cast<uint32_t>(payload.size());
    hdr.checksum = crc;
    hdr.type = type_byte;

    std::vector<uint8_t> framed(sizeof(WalRecordHeader) + payload.size());
    std::memcpy(framed.data(), &hdr, sizeof(WalRecordHeader));
    if (!payload.empty()) {
        std::memcpy(framed.data() + sizeof(WalRecordHeader), payload.data(), payload.size());
    }
    return framed;
}

Status verify_and_slice_sstable_block(std::span<const uint8_t> raw,
                                      const BlockHandle& handle,
                                      bool verify_crc,
                                      std::string_view& out_payload) {
    if (raw.size() < SSTABLE_FOOTER_SIZE) {
        return Status::Corruption("SSTable file smaller than 48-byte footer");
    }
    const uint64_t data_limit = static_cast<uint64_t>(raw.size() - SSTABLE_FOOTER_SIZE);
    if (handle.offset > data_limit ||
        handle.size + SSTABLE_BLOCK_TRAILER_SIZE > data_limit - handle.offset) {
        return Status::Corruption("SSTable block handle exceeds file bounds");
    }
    const uint8_t* ptr = raw.data() + handle.offset;
    const uint8_t* trailer = ptr + handle.size;
    if (trailer[0] != static_cast<uint8_t>(CompressionType::None)) {
        return Status::Corruption("Unsupported SSTable block compression tag");
    }
    if (verify_crc) {
        const uint32_t stored_crc = CRC32C::unmask(read_le32(trailer + 1));
        const uint32_t calc_crc =
            CRC32C::calculate(ptr, static_cast<size_t>(handle.size + 1), 0);
        if (calc_crc != stored_crc) {
            return Status::Corruption("SSTable block CRC32-C checksum mismatch");
        }
    }
    out_payload = std::string_view(reinterpret_cast<const char*>(ptr),
                                   static_cast<size_t>(handle.size));
    return Status::OK();
}

struct ParsedSstableDetail {
    SstableLayout layout{};
    bool footer_valid{false};
    bool meta_index_valid{false};
    bool top_index_valid{false};
    bool bloom_valid{true};
    size_t corrupted_sub_index_blocks{0};
    std::string error_message;
};

Status parse_sstable_bytes(const std::filesystem::path& path,
                           std::span<const uint8_t> raw,
                           bool verify_crc,
                           bool tolerate_bad_sub_index,
                           ParsedSstableDetail& out) {
    out = ParsedSstableDetail{};
    out.layout.path = path;
    out.layout.file_size = static_cast<uint64_t>(raw.size());

    if (raw.size() < SSTABLE_FOOTER_SIZE) {
        out.error_message = "File smaller than 48-byte SSTable footer";
        return Status::Corruption(out.error_message);
    }

    out.layout.footer_offset = static_cast<uint64_t>(raw.size() - SSTABLE_FOOTER_SIZE);
    const uint8_t* footer = raw.data() + out.layout.footer_offset;

    const uint64_t magic = read_le64(footer + 40);
    if (magic != SSTABLE_MAGIC) {
        out.error_message = "Invalid SSTable footer magic";
        return Status::Corruption(out.error_message);
    }

    const uint32_t version = read_le32(footer + 36);
    if (version != SSTABLE_FORMAT_VERSION) {
        out.error_message = "Unsupported SSTable format version";
        return Status::Corruption(out.error_message);
    }

    if (verify_crc) {
        const uint32_t expected_fcrc = CRC32C::unmask(read_le32(footer + 32));
        uint32_t actual_fcrc = CRC32C::calculate(footer, 32, 0);
        actual_fcrc = CRC32C::calculate(footer + 36, 4, actual_fcrc);
        if (actual_fcrc != expected_fcrc) {
            out.error_message = "SSTable footer CRC32-C checksum mismatch";
            return Status::Corruption(out.error_message);
        }
    }
    out.footer_valid = true;

    out.layout.meta_handle = BlockHandle{read_le64(footer), read_le64(footer + 8)};
    out.layout.index_handle = BlockHandle{read_le64(footer + 16), read_le64(footer + 24)};
    out.layout.metadata.file_size = out.layout.file_size;
    out.layout.metadata.format_version = version;

    // 1. Meta-index block
    std::string_view meta_payload;
    Status st = verify_and_slice_sstable_block(raw, out.layout.meta_handle, verify_crc, meta_payload);
    if (!st.ok()) {
        out.error_message = "Meta-index block corrupted: " + st.to_string();
        return st;
    }
    BlockReader meta_block;
    st = meta_block.init(meta_payload);
    if (!st.ok()) {
        out.error_message = "Meta-index BlockReader init failed: " + st.to_string();
        return st;
    }

    auto meta_it = meta_block.new_iterator();
    for (meta_it.seek_to_first(); meta_it.valid(); meta_it.next()) {
        const std::string_view k = meta_it.key();
        const std::string_view v = meta_it.value();
        if (k == "vortex.filter.bloom") {
            std::string_view hv = v;
            st = BlockHandle::decode_from(hv, out.layout.bloom_handle);
            if (!st.ok()) {
                out.error_message = "Invalid Bloom filter BlockHandle in meta-index";
                return st;
            }
            out.layout.has_bloom = true;
        } else if (v.size() == 8) {
            const uint64_t val = read_le64(reinterpret_cast<const uint8_t*>(v.data()));
            if (k == "vortex.entry_count") out.layout.metadata.entry_count = val;
            else if (k == "vortex.data_block_count") out.layout.metadata.data_block_count = val;
            else if (k == "vortex.index_partition_count") out.layout.metadata.index_partition_count = val;
            else if (k == "vortex.bloom_filter_bytes") out.layout.metadata.bloom_filter_bytes = val;
            else if (k == "vortex.bloom_filter_probes") {
                out.layout.metadata.bloom_filter_probes = static_cast<uint8_t>(val);
            } else if (k == "vortex.index.two_level") out.layout.two_level_index = (val != 0);
            else if (k == "vortex.min_sequence") out.layout.metadata.min_sequence = val;
            else if (k == "vortex.max_sequence") out.layout.metadata.max_sequence = val;
            else if (k == "vortex.raw_key_bytes") out.layout.metadata.raw_key_bytes = val;
            else if (k == "vortex.raw_value_bytes") out.layout.metadata.raw_value_bytes = val;
        }
    }
    if (!meta_it.status().ok()) {
        out.error_message = "Meta-index iteration error: " + meta_it.status().to_string();
        return meta_it.status();
    }
    out.meta_index_valid = true;

    // 2. Bloom filter block (verify even if we still want to inspect index)
    if (out.layout.has_bloom) {
        std::string_view bloom_payload;
        Status bst = verify_and_slice_sstable_block(
            raw, out.layout.bloom_handle, verify_crc, bloom_payload);
        if (!bst.ok()) {
            out.bloom_valid = false;
            if (out.error_message.empty()) {
                out.error_message = "Bloom filter block corrupted: " + bst.to_string();
            }
        } else {
            BloomFilter bf;
            bst = bf.load(bloom_payload);
            if (!bst.ok()) {
                out.bloom_valid = false;
                if (out.error_message.empty()) {
                    out.error_message = "Bloom filter payload invalid: " + bst.to_string();
                }
            }
        }
    }

    // 3. Top-level index block
    std::string_view index_payload;
    st = verify_and_slice_sstable_block(raw, out.layout.index_handle, verify_crc, index_payload);
    if (!st.ok()) {
        out.error_message = "Top-level index block corrupted: " + st.to_string();
        return st;
    }
    BlockReader index_block;
    st = index_block.init(index_payload);
    if (!st.ok()) {
        out.error_message = "Top-level index BlockReader init failed: " + st.to_string();
        return st;
    }

    auto top_it = index_block.new_iterator();
    for (top_it.seek_to_first(); top_it.valid(); top_it.next()) {
        std::string_view hv = top_it.value();
        BlockHandle h{};
        st = BlockHandle::decode_from(hv, h);
        if (!st.ok()) {
            out.error_message = "Corrupted handle inside top-level index block";
            return st;
        }
        if (out.layout.two_level_index) {
            out.layout.sub_index_handles.push_back(h);
        } else {
            out.layout.data_block_handles.push_back(h);
            out.layout.data_block_last_keys.emplace_back(top_it.key());
        }
    }
    if (!top_it.status().ok()) {
        out.error_message = "Top-level index iteration failed: " + top_it.status().to_string();
        return top_it.status();
    }
    out.top_index_valid = true;

    // 4. Level-2 sub-index partitions (if two-level index)
    if (out.layout.two_level_index) {
        for (size_t i = 0; i < out.layout.sub_index_handles.size(); ++i) {
            std::string_view sub_payload;
            Status sub_st = verify_and_slice_sstable_block(
                raw, out.layout.sub_index_handles[i], verify_crc, sub_payload);
            if (!sub_st.ok()) {
                ++out.corrupted_sub_index_blocks;
                if (out.error_message.empty()) {
                    out.error_message = "Sub-index partition #" + std::to_string(i) +
                                        " corrupted: " + sub_st.to_string();
                }
                if (!tolerate_bad_sub_index) {
                    return sub_st;
                }
                continue;
            }
            BlockReader sub_block;
            sub_st = sub_block.init(sub_payload);
            if (!sub_st.ok()) {
                ++out.corrupted_sub_index_blocks;
                if (out.error_message.empty()) {
                    out.error_message = "Sub-index partition #" + std::to_string(i) +
                                        " init failed: " + sub_st.to_string();
                }
                if (!tolerate_bad_sub_index) {
                    return sub_st;
                }
                continue;
            }

            bool sub_ok = true;
            std::vector<BlockHandle> part_handles;
            std::vector<std::string> part_keys;
            auto sub_it = sub_block.new_iterator();
            for (sub_it.seek_to_first(); sub_it.valid(); sub_it.next()) {
                std::string_view hv = sub_it.value();
                BlockHandle dh{};
                if (!BlockHandle::decode_from(hv, dh).ok()) {
                    sub_ok = false;
                    break;
                }
                part_handles.push_back(dh);
                part_keys.emplace_back(sub_it.key());
            }
            if (!sub_ok || !sub_it.status().ok()) {
                ++out.corrupted_sub_index_blocks;
                if (out.error_message.empty()) {
                    out.error_message = "Sub-index partition #" + std::to_string(i) +
                                        " contains corrupted entries";
                }
                if (!tolerate_bad_sub_index) {
                    return Status::Corruption(out.error_message);
                }
                continue;
            }
            for (size_t j = 0; j < part_handles.size(); ++j) {
                out.layout.data_block_handles.push_back(part_handles[j]);
                out.layout.data_block_last_keys.push_back(std::move(part_keys[j]));
            }
        }
    }

    return Status::OK();
}

struct MemTableKeyLess {
    bool operator()(const MemTableKey& a, const MemTableKey& b) const noexcept {
        return MemTableKey::compare(a, b) < 0;
    }
};

std::filesystem::path unique_quarantine_dest(const std::filesystem::path& quarantine_dir,
                                             const std::filesystem::path& src_path) {
    const std::string base = src_path.filename().string();
    auto candidate = quarantine_dir / base;
    std::error_code ec;
    if (!std::filesystem::exists(candidate, ec)) {
        return candidate;
    }
    for (size_t i = 1; i < 10000; ++i) {
        candidate = quarantine_dir / (base + "." + std::to_string(i));
        ec.clear();
        if (!std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
    }
    return quarantine_dir / (base + ".corrupt");
}

Status move_to_quarantine(const std::filesystem::path& src_path,
                          const std::filesystem::path& quarantine_dir,
                          std::filesystem::path& out_dest) {
    std::error_code ec;
    std::filesystem::create_directories(quarantine_dir, ec);
    if (ec) {
        return Status::IOError("Failed to create quarantine directory: " + ec.message());
    }
    out_dest = unique_quarantine_dest(quarantine_dir, src_path);
    std::filesystem::rename(src_path, out_dest, ec);
    if (ec) {
        // Fallback: copy + remove in case of cross-device move.
        uint64_t copied = 0;
        Status cp_st = copy_file_stream(src_path, out_dest, copied);
        if (!cp_st.ok()) {
            return cp_st;
        }
        std::error_code rm_ec;
        std::filesystem::remove(src_path, rm_ec);
        if (rm_ec) {
            return Status::IOError("Failed to remove quarantined original: " + rm_ec.message());
        }
    }
    return Status::OK();
}

} // namespace

// ============================================================================
// Enum Name Helpers
// ============================================================================

const char* wal_fault_name(WalFaultType type) noexcept {
    switch (type) {
        case WalFaultType::TruncateMidHeader:     return "TruncateMidHeader";
        case WalFaultType::TruncateMidPayload:    return "TruncateMidPayload";
        case WalFaultType::ZeroFillTail:          return "ZeroFillTail";
        case WalFaultType::BitFlipHeaderLength:   return "BitFlipHeaderLength";
        case WalFaultType::BitFlipHeaderChecksum: return "BitFlipHeaderChecksum";
        case WalFaultType::BitFlipRecordType:     return "BitFlipRecordType";
        case WalFaultType::BitFlipPayload:        return "BitFlipPayload";
        case WalFaultType::PhantomGarbageTail:    return "PhantomGarbageTail";
        case WalFaultType::CorruptMidLogRecord:   return "CorruptMidLogRecord";
        case WalFaultType::TornMultiRecordTail:   return "TornMultiRecordTail";
        default:                                  return "UnknownWalFault";
    }
}

const char* sstable_fault_name(SstableFaultType type) noexcept {
    switch (type) {
        case SstableFaultType::TruncateMidFooter:       return "TruncateMidFooter";
        case SstableFaultType::CorruptFooterMagic:      return "CorruptFooterMagic";
        case SstableFaultType::CorruptFooterChecksum:   return "CorruptFooterChecksum";
        case SstableFaultType::CorruptFooterVersion:    return "CorruptFooterVersion";
        case SstableFaultType::CorruptMetaIndexBlock:   return "CorruptMetaIndexBlock";
        case SstableFaultType::CorruptTopIndexBlock:    return "CorruptTopIndexBlock";
        case SstableFaultType::CorruptSubIndexBlock:    return "CorruptSubIndexBlock";
        case SstableFaultType::CorruptBloomFilterBlock: return "CorruptBloomFilterBlock";
        case SstableFaultType::CorruptDataBlockPayload: return "CorruptDataBlockPayload";
        case SstableFaultType::CorruptDataBlockTrailer: return "CorruptDataBlockTrailer";
        case SstableFaultType::TruncateMidDataBlock:    return "TruncateMidDataBlock";
        case SstableFaultType::ZeroOutSector:           return "ZeroOutSector";
        default:                                        return "UnknownSstableFault";
    }
}

// ============================================================================
// FaultInjector Implementation
// ============================================================================

Status FaultInjector::inspect_sstable_layout(const std::filesystem::path& sst_path,
                                             SstableLayout& out_layout) {
    out_layout = SstableLayout{};
    std::vector<uint8_t> raw;
    Status st = read_entire_file(sst_path, raw);
    if (!st.ok()) {
        return st;
    }
    ParsedSstableDetail parsed;
    st = parse_sstable_bytes(sst_path, raw, /*verify_crc=*/true,
                             /*tolerate_bad_sub_index=*/false, parsed);
    if (!st.ok()) {
        return st;
    }
    out_layout = std::move(parsed.layout);
    return Status::OK();
}

Status FaultInjector::inject_bit_flips(const std::filesystem::path& file_path,
                                       uint64_t byte_offset,
                                       size_t num_flips,
                                       ChaosRng& rng,
                                       FaultInjectionRecord* out_record) {
    if (num_flips == 0) {
        return Status::InvalidArgument("num_flips must be >= 1");
    }
    std::vector<uint8_t> raw;
    Status st = read_entire_file(file_path, raw);
    if (!st.ok()) {
        return st;
    }
    if (raw.empty() || byte_offset >= raw.size()) {
        return Status::InvalidArgument("Bit flip offset out of file bounds");
    }

    const uint64_t orig_size = static_cast<uint64_t>(raw.size());
    const size_t max_span = std::min<size_t>(num_flips, static_cast<size_t>(raw.size() - byte_offset));
    for (size_t i = 0; i < max_span; ++i) {
        const uint8_t mask = static_cast<uint8_t>(1u << (rng.next_u64() & 7ULL));
        raw[static_cast<size_t>(byte_offset) + i] ^= mask;
    }

    st = write_entire_file(file_path, raw);
    if (!st.ok()) {
        return st;
    }

    if (out_record != nullptr) {
        out_record->target_path = file_path;
        out_record->fault_name = "BitFlips";
        out_record->byte_offset = byte_offset;
        out_record->bytes_affected = static_cast<uint64_t>(max_span);
        out_record->original_file_size = orig_size;
        out_record->resulting_file_size = orig_size;
        out_record->detail = "Flipped " + std::to_string(max_span) + " byte(s) at offset " +
                             std::to_string(byte_offset);
    }
    return Status::OK();
}

Status FaultInjector::truncate_file(const std::filesystem::path& file_path,
                                    uint64_t new_size,
                                    FaultInjectionRecord* out_record) {
    std::error_code ec;
    if (!std::filesystem::exists(file_path, ec) || ec) {
        return Status::NotFound("File does not exist: " + file_path.string());
    }
    const uint64_t orig_size = std::filesystem::file_size(file_path, ec);
    if (ec) {
        return Status::IOError("Failed to read file size: " + ec.message());
    }
    const uint64_t clamped = std::min(new_size, orig_size);
    std::filesystem::resize_file(file_path, clamped, ec);
    if (ec) {
        return Status::IOError("Failed to truncate file: " + ec.message());
    }
    if (out_record != nullptr) {
        out_record->target_path = file_path;
        out_record->fault_name = "Truncate";
        out_record->byte_offset = clamped;
        out_record->bytes_affected = orig_size - clamped;
        out_record->original_file_size = orig_size;
        out_record->resulting_file_size = clamped;
        out_record->detail = "Truncated from " + std::to_string(orig_size) + " to " +
                             std::to_string(clamped) + " bytes";
    }
    return Status::OK();
}

Status FaultInjector::append_bytes(const std::filesystem::path& file_path,
                                   std::span<const uint8_t> bytes,
                                   FaultInjectionRecord* out_record) {
    std::error_code ec;
    const uint64_t orig_size = std::filesystem::exists(file_path, ec) && !ec
                                   ? std::filesystem::file_size(file_path, ec)
                                   : 0ULL;

    std::ofstream ofs(file_path, std::ios::binary | std::ios::app);
    if (!ofs) {
        return Status::IOError("Failed to open file for append: " + file_path.string());
    }
    if (!bytes.empty()) {
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    ofs.flush();
    if (!ofs) {
        return Status::IOError("Failed appending bytes to: " + file_path.string());
    }

    if (out_record != nullptr) {
        out_record->target_path = file_path;
        out_record->fault_name = "AppendBytes";
        out_record->byte_offset = orig_size;
        out_record->bytes_affected = static_cast<uint64_t>(bytes.size());
        out_record->original_file_size = orig_size;
        out_record->resulting_file_size = orig_size + static_cast<uint64_t>(bytes.size());
        out_record->detail = "Appended " + std::to_string(bytes.size()) + " byte(s) at EOF";
    }
    return Status::OK();
}

Status FaultInjector::zero_range(const std::filesystem::path& file_path,
                                 uint64_t offset,
                                 uint64_t length,
                                 FaultInjectionRecord* out_record) {
    std::vector<uint8_t> raw;
    Status st = read_entire_file(file_path, raw);
    if (!st.ok()) {
        return st;
    }
    if (offset >= raw.size() || length == 0) {
        return Status::InvalidArgument("Zero-fill range invalid or out of file bounds");
    }
    const uint64_t orig_size = static_cast<uint64_t>(raw.size());
    const uint64_t actual_len = std::min<uint64_t>(length, orig_size - offset);
    std::memset(raw.data() + offset, 0, static_cast<size_t>(actual_len));
    st = write_entire_file(file_path, raw);
    if (!st.ok()) {
        return st;
    }

    if (out_record != nullptr) {
        out_record->target_path = file_path;
        out_record->fault_name = "ZeroRange";
        out_record->byte_offset = offset;
        out_record->bytes_affected = actual_len;
        out_record->original_file_size = orig_size;
        out_record->resulting_file_size = orig_size;
        out_record->detail = "Zeroed " + std::to_string(actual_len) + " byte(s) at offset " +
                             std::to_string(offset);
    }
    return Status::OK();
}

Status FaultInjector::inject_wal_fault(const std::filesystem::path& wal_path,
                                       WalFaultType type,
                                       ChaosRng& rng,
                                       FaultInjectionRecord* out_record,
                                       std::optional<size_t> target_record_index,
                                       const TxnWalBatch* torn_batch) {
    std::vector<uint8_t> raw;
    Status st = read_entire_file(wal_path, raw);
    if (!st.ok()) {
        return st;
    }
    const uint64_t orig_size = static_cast<uint64_t>(raw.size());

    FaultInjectionRecord rec;
    rec.target_path = wal_path;
    rec.fault_name = wal_fault_name(type);
    rec.original_file_size = orig_size;

    // Tail-appending faults do not require pre-existing records.
    if (type == WalFaultType::ZeroFillTail) {
        const size_t zero_len = static_cast<size_t>(rng.next_range(16, 128));
        std::vector<uint8_t> zeros(zero_len, 0u);
        st = append_bytes(wal_path, zeros, nullptr);
        if (!st.ok()) return st;
        rec.byte_offset = orig_size;
        rec.bytes_affected = static_cast<uint64_t>(zero_len);
        rec.resulting_file_size = orig_size + zero_len;
        rec.detail = "Appended " + std::to_string(zero_len) + " zero-filled tail bytes";
        if (out_record != nullptr) *out_record = std::move(rec);
        return Status::OK();
    }

    if (type == WalFaultType::PhantomGarbageTail) {
        const size_t junk_len = static_cast<size_t>(rng.next_range(13, 97));
        std::vector<uint8_t> junk(junk_len);
        for (size_t i = 0; i < junk_len; ++i) {
            junk[i] = static_cast<uint8_t>((rng.next_u64() & 0xFEULL) | 0x01ULL);
        }
        st = append_bytes(wal_path, junk, nullptr);
        if (!st.ok()) return st;
        rec.byte_offset = orig_size;
        rec.bytes_affected = static_cast<uint64_t>(junk_len);
        rec.resulting_file_size = orig_size + junk_len;
        rec.detail = "Appended " + std::to_string(junk_len) + " unframed garbage tail bytes";
        if (out_record != nullptr) *out_record = std::move(rec);
        return Status::OK();
    }

    if (type == WalFaultType::TornMultiRecordTail) {
        TxnWalBatch batch;
        if (torn_batch != nullptr) {
            batch = *torn_batch;
        } else {
            batch.txn_id = 999999ULL;
            batch.commit_sequence = 999999ULL;
            for (uint64_t i = 0; i < 4; ++i) {
                WriteBatchOp op;
                op.series_id = 999900ULL;
                op.timestamp = 1000ULL + i;
                op.entry_type = EntryType::Put;
                op.value = "TORN_BATCH_UNCOMMITTED_PAYLOAD_" + std::to_string(i);
                batch.ops.push_back(std::move(op));
            }
        }
        const std::vector<uint8_t> encoded = encode_txn_wal_batch(batch);
        const std::vector<uint8_t> framed = build_framed_wal_record(WalRecordType::Batch, encoded);
        const size_t cut_len = framed.size() > (sizeof(WalRecordHeader) + 4)
                                   ? static_cast<size_t>(rng.next_range(
                                         sizeof(WalRecordHeader) + 2, framed.size() - 2))
                                   : std::max<size_t>(1, framed.size() / 2);
        st = append_bytes(wal_path, std::span<const uint8_t>(framed.data(), cut_len), nullptr);
        if (!st.ok()) return st;
        rec.byte_offset = orig_size;
        rec.bytes_affected = static_cast<uint64_t>(cut_len);
        rec.resulting_file_size = orig_size + cut_len;
        rec.detail = "Appended torn TxnWalBatch (" + std::to_string(cut_len) + "/" +
                     std::to_string(framed.size()) + " bytes written before power loss)";
        if (out_record != nullptr) *out_record = std::move(rec);
        return Status::OK();
    }

    // Record-targeted faults inspect existing valid records.
    const std::vector<RawWalRecordSpan> spans = scan_wal_record_spans(raw);
    if (spans.empty()) {
        return Status::InvalidArgument("WAL contains no valid records to inject fault into");
    }

    size_t idx = spans.size() - 1;
    if (target_record_index.has_value()) {
        if (*target_record_index >= spans.size()) {
            return Status::InvalidArgument("target_record_index exceeds WAL record count");
        }
        idx = *target_record_index;
    } else if (type == WalFaultType::CorruptMidLogRecord) {
        idx = spans.size() / 2;
    }

    const RawWalRecordSpan& target = spans[idx];

    switch (type) {
        case WalFaultType::TruncateMidHeader: {
            const uint64_t keep_hdr = rng.next_range(1, sizeof(WalRecordHeader) - 1);
            const uint64_t new_size = target.offset + keep_hdr;
            st = truncate_file(wal_path, new_size, nullptr);
            if (!st.ok()) return st;
            rec.byte_offset = new_size;
            rec.bytes_affected = orig_size - new_size;
            rec.resulting_file_size = new_size;
            rec.detail = "Truncated record #" + std::to_string(idx) + " after " +
                         std::to_string(keep_hdr) + "/9 header bytes";
            break;
        }
        case WalFaultType::TruncateMidPayload: {
            uint64_t new_size = target.offset + sizeof(WalRecordHeader);
            if (target.payload_length > 1) {
                const uint64_t keep_payload = rng.next_range(1, target.payload_length - 1);
                new_size = target.offset + sizeof(WalRecordHeader) + keep_payload;
            } else if (target.payload_length == 0) {
                new_size = target.offset + 4;
            }
            st = truncate_file(wal_path, new_size, nullptr);
            if (!st.ok()) return st;
            rec.byte_offset = new_size;
            rec.bytes_affected = orig_size - new_size;
            rec.resulting_file_size = new_size;
            rec.detail = "Truncated record #" + std::to_string(idx) + " mid-payload at offset " +
                         std::to_string(new_size);
            break;
        }
        case WalFaultType::BitFlipHeaderLength: {
            // Corrupt length so it either exceeds max_record_size or mismatches payload/CRC.
            const uint32_t bad_len = target.payload_length ^ 0x40000001u;
            write_le32(raw.data() + target.offset, bad_len);
            st = write_entire_file(wal_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = target.offset;
            rec.bytes_affected = 4;
            rec.resulting_file_size = orig_size;
            rec.detail = "Corrupted header length of record #" + std::to_string(idx) +
                         " from " + std::to_string(target.payload_length) +
                         " to " + std::to_string(bad_len);
            break;
        }
        case WalFaultType::BitFlipHeaderChecksum: {
            const uint64_t off = target.offset + 4 + rng.next_range(0, 3);
            raw[static_cast<size_t>(off)] ^= static_cast<uint8_t>(1u << (rng.next_u64() & 7ULL));
            st = write_entire_file(wal_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Flipped checksum bit in record #" + std::to_string(idx);
            break;
        }
        case WalFaultType::BitFlipRecordType: {
            const uint64_t off = target.offset + 8;
            raw[static_cast<size_t>(off)] ^= 0x01u;
            st = write_entire_file(wal_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Flipped record type byte in record #" + std::to_string(idx);
            break;
        }
        case WalFaultType::BitFlipPayload:
        case WalFaultType::CorruptMidLogRecord: {
            uint64_t off = target.offset + 4;
            if (target.payload_length > 0) {
                off = target.offset + sizeof(WalRecordHeader) +
                      rng.next_range(0, target.payload_length - 1);
            }
            raw[static_cast<size_t>(off)] ^= static_cast<uint8_t>(1u << (rng.next_u64() & 7ULL));
            st = write_entire_file(wal_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Bitflipped record #" + std::to_string(idx) + " at offset " +
                         std::to_string(off);
            break;
        }
        case WalFaultType::ZeroFillTail:
        case WalFaultType::PhantomGarbageTail:
        case WalFaultType::TornMultiRecordTail:
            break;
    }

    if (out_record != nullptr) {
        *out_record = std::move(rec);
    }
    return Status::OK();
}

Status FaultInjector::inject_sstable_fault(const std::filesystem::path& sst_path,
                                           SstableFaultType type,
                                           ChaosRng& rng,
                                           FaultInjectionRecord* out_record,
                                           std::optional<size_t> target_block_index) {
    SstableLayout layout;
    Status st = inspect_sstable_layout(sst_path, layout);
    if (!st.ok()) {
        return st;
    }

    std::vector<uint8_t> raw;
    st = read_entire_file(sst_path, raw);
    if (!st.ok()) {
        return st;
    }
    const uint64_t orig_size = static_cast<uint64_t>(raw.size());

    FaultInjectionRecord rec;
    rec.target_path = sst_path;
    rec.fault_name = sstable_fault_name(type);
    rec.original_file_size = orig_size;

    auto choose_data_block = [&]() -> std::optional<size_t> {
        if (layout.data_block_handles.empty()) {
            return std::nullopt;
        }
        if (target_block_index.has_value()) {
            if (*target_block_index >= layout.data_block_handles.size()) {
                return std::nullopt;
            }
            return *target_block_index;
        }
        return layout.data_block_handles.size() / 2;
    };

    switch (type) {
        case SstableFaultType::TruncateMidFooter: {
            const uint64_t trim = rng.next_range(1, SSTABLE_FOOTER_SIZE - 1);
            const uint64_t new_size = orig_size - trim;
            st = truncate_file(sst_path, new_size, nullptr);
            if (!st.ok()) return st;
            rec.byte_offset = new_size;
            rec.bytes_affected = trim;
            rec.resulting_file_size = new_size;
            rec.detail = "Truncated " + std::to_string(trim) + " bytes from SSTable footer";
            break;
        }
        case SstableFaultType::CorruptFooterMagic: {
            const uint64_t off = layout.footer_offset + 40 + rng.next_range(0, 7);
            raw[static_cast<size_t>(off)] ^= 0xFFu;
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Corrupted SSTable footer magic byte at offset " + std::to_string(off);
            break;
        }
        case SstableFaultType::CorruptFooterChecksum: {
            const uint64_t off = layout.footer_offset + 32 + rng.next_range(0, 3);
            raw[static_cast<size_t>(off)] ^= static_cast<uint8_t>(1u << (rng.next_u64() & 7ULL));
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Flipped bit in SSTable footer CRC32-C at offset " + std::to_string(off);
            break;
        }
        case SstableFaultType::CorruptFooterVersion: {
            const uint64_t off = layout.footer_offset + 36;
            write_le32(raw.data() + off, SSTABLE_FORMAT_VERSION + 77u);
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 4;
            rec.resulting_file_size = orig_size;
            rec.detail = "Mutated SSTable footer format version";
            break;
        }
        case SstableFaultType::CorruptMetaIndexBlock: {
            const uint64_t off = layout.meta_handle.offset +
                                 (layout.meta_handle.size > 0
                                      ? rng.next_range(0, layout.meta_handle.size - 1)
                                      : 0ULL);
            raw[static_cast<size_t>(off)] ^= 0x5Au;
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Corrupted meta-index block at offset " + std::to_string(off);
            break;
        }
        case SstableFaultType::CorruptTopIndexBlock: {
            const uint64_t off = layout.index_handle.offset +
                                 (layout.index_handle.size > 0
                                      ? rng.next_range(0, layout.index_handle.size - 1)
                                      : 0ULL);
            raw[static_cast<size_t>(off)] ^= 0xA5u;
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Corrupted top-level index block at offset " + std::to_string(off);
            break;
        }
        case SstableFaultType::CorruptSubIndexBlock: {
            if (!layout.two_level_index || layout.sub_index_handles.empty()) {
                return Status::NotSupported("SSTable does not contain Level-2 sub-index partitions");
            }
            const size_t sidx = target_block_index.has_value()
                                    ? *target_block_index
                                    : (layout.sub_index_handles.size() / 2);
            if (sidx >= layout.sub_index_handles.size()) {
                return Status::InvalidArgument("target_block_index exceeds sub-index count");
            }
            const BlockHandle& h = layout.sub_index_handles[sidx];
            const uint64_t off = h.offset + (h.size > 0 ? rng.next_range(0, h.size - 1) : 0ULL);
            raw[static_cast<size_t>(off)] ^= 0x3Cu;
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Corrupted Level-2 sub-index partition #" + std::to_string(sidx);
            break;
        }
        case SstableFaultType::CorruptBloomFilterBlock: {
            if (!layout.has_bloom || layout.bloom_handle.size == 0) {
                return Status::NotSupported("SSTable has no Bloom filter block");
            }
            const uint64_t off =
                layout.bloom_handle.offset + rng.next_range(0, layout.bloom_handle.size - 1);
            raw[static_cast<size_t>(off)] ^= 0xC3u;
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Corrupted Bloom filter block at offset " + std::to_string(off);
            break;
        }
        case SstableFaultType::CorruptDataBlockPayload: {
            const auto bidx = choose_data_block();
            if (!bidx.has_value()) {
                return Status::InvalidArgument("Target data block index unavailable");
            }
            const BlockHandle& h = layout.data_block_handles[*bidx];
            const uint64_t off = h.offset + (h.size > 0 ? rng.next_range(0, h.size - 1) : 0ULL);
            raw[static_cast<size_t>(off)] ^= static_cast<uint8_t>(1u << (rng.next_u64() & 7ULL));
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Bitflipped data block #" + std::to_string(*bidx) + " payload at offset " +
                         std::to_string(off);
            break;
        }
        case SstableFaultType::CorruptDataBlockTrailer: {
            const auto bidx = choose_data_block();
            if (!bidx.has_value()) {
                return Status::InvalidArgument("Target data block index unavailable");
            }
            const BlockHandle& h = layout.data_block_handles[*bidx];
            const uint64_t trailer_off = h.offset + h.size;
            const uint64_t off = trailer_off + rng.next_range(0, SSTABLE_BLOCK_TRAILER_SIZE - 1);
            raw[static_cast<size_t>(off)] ^= 0x81u;
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = off;
            rec.bytes_affected = 1;
            rec.resulting_file_size = orig_size;
            rec.detail = "Corrupted data block #" + std::to_string(*bidx) + " 5-byte trailer";
            break;
        }
        case SstableFaultType::TruncateMidDataBlock: {
            const auto bidx = choose_data_block();
            if (!bidx.has_value()) {
                return Status::InvalidArgument("Target data block index unavailable");
            }
            const BlockHandle& h = layout.data_block_handles[*bidx];
            const uint64_t cut = h.offset + std::max<uint64_t>(1ULL, h.size / 2);
            st = truncate_file(sst_path, cut, nullptr);
            if (!st.ok()) return st;
            rec.byte_offset = cut;
            rec.bytes_affected = orig_size - cut;
            rec.resulting_file_size = cut;
            rec.detail = "Truncated SSTable inside data block #" + std::to_string(*bidx) +
                         " at offset " + std::to_string(cut);
            break;
        }
        case SstableFaultType::ZeroOutSector: {
            const auto bidx = choose_data_block();
            if (!bidx.has_value()) {
                return Status::InvalidArgument("Target data block index unavailable");
            }
            const BlockHandle& h = layout.data_block_handles[*bidx];
            const uint64_t sector_len = std::min<uint64_t>(512ULL, std::max<uint64_t>(1ULL, h.size));
            // Keep zeroing strictly inside this block (+ its trailer) so adjacent blocks remain salvageable!
            std::memset(raw.data() + h.offset, 0, static_cast<size_t>(sector_len));
            // Ensure at least one byte changed even if block started with zeros.
            if (h.size > 0) {
                raw[static_cast<size_t>(h.offset + h.size + 1)] ^= 0xFFu;
            }
            st = write_entire_file(sst_path, raw);
            if (!st.ok()) return st;
            rec.byte_offset = h.offset;
            rec.bytes_affected = sector_len;
            rec.resulting_file_size = orig_size;
            rec.detail = "Zeroed " + std::to_string(sector_len) + "-byte sector in data block #" +
                         std::to_string(*bidx);
            break;
        }
    }

    if (out_record != nullptr) {
        *out_record = std::move(rec);
    }
    return Status::OK();
}

Status FaultInjector::inject_orphan_temp_files(const std::filesystem::path& data_dir,
                                               ChaosRng& rng,
                                               std::vector<FaultInjectionRecord>* out_records) {
    std::error_code ec;
    std::filesystem::create_directories(data_dir / kSstablesSubdir, ec);
    if (ec) {
        return Status::IOError("Failed to prepare directory for orphan temp files: " + ec.message());
    }

    const std::array<std::filesystem::path, 4> targets = {
        data_dir / kSstablesSubdir / "L0_999991.sst.tmp",
        data_dir / kSstablesSubdir / "L1_999992.sst.tmp",
        data_dir / (std::string(kManifestFilename) + ".tmp"),
        data_dir / (std::string(kVectorMetaFilename) + ".tmp")
    };

    for (const auto& p : targets) {
        const size_t sz = static_cast<size_t>(rng.next_range(24, 256));
        std::vector<uint8_t> junk(sz);
        for (size_t i = 0; i < sz; ++i) {
            junk[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFULL);
        }
        Status st = write_entire_file(p, junk);
        if (!st.ok()) {
            return st;
        }
        if (out_records != nullptr) {
            FaultInjectionRecord rec;
            rec.target_path = p;
            rec.fault_name = "OrphanTempFile";
            rec.byte_offset = 0;
            rec.bytes_affected = static_cast<uint64_t>(sz);
            rec.original_file_size = 0;
            rec.resulting_file_size = static_cast<uint64_t>(sz);
            rec.detail = "Created half-written orphan temp artifact (" + std::to_string(sz) + "B)";
            out_records->push_back(std::move(rec));
        }
    }
    return Status::OK();
}

// ============================================================================
// PowerLossSimulator Implementation
// ============================================================================

Status PowerLossSimulator::capture_crash_snapshot(const std::filesystem::path& live_data_dir,
                                                  const std::filesystem::path& crash_dir,
                                                  const PowerLossOptions& options,
                                                  ChaosRng& rng,
                                                  PowerLossSnapshotReport* out_report) {
    PowerLossSnapshotReport report;
    report.source_dir = live_data_dir;
    report.crash_dir = crash_dir;

    std::error_code ec;
    if (!std::filesystem::exists(live_data_dir, ec) || ec) {
        return Status::NotFound("Live data directory does not exist: " + live_data_dir.string());
    }

    std::filesystem::remove_all(crash_dir, ec);
    ec.clear();
    std::filesystem::create_directories(crash_dir / kSstablesSubdir, ec);
    if (ec) {
        return Status::IOError("Failed to create crash snapshot directory: " + ec.message());
    }

    // 1. Clone all regular files recursively via read-only streams (works while DB handles are live).
    for (const auto& entry : std::filesystem::recursive_directory_iterator(live_data_dir, ec)) {
        if (ec) {
            return Status::IOError("Failed enumerating live directory: " + ec.message());
        }
        if (!entry.is_regular_file(ec) || ec) {
            ec.clear();
            continue;
        }
        const auto rel = std::filesystem::relative(entry.path(), live_data_dir, ec);
        if (ec) {
            return Status::IOError("Failed resolving relative path: " + ec.message());
        }
        // Skip historical quarantine directories when capturing a fresh crash image.
        auto first_comp = rel.begin();
        if (first_comp != rel.end() && first_comp->string() == "quarantine") {
            continue;
        }
        uint64_t copied = 0;
        Status cp_st = copy_file_stream(entry.path(), crash_dir / rel, copied);
        if (!cp_st.ok()) {
            return cp_st;
        }
        ++report.files_copied;
        report.bytes_copied += copied;
    }

    // 2. Apply WAL power-loss faults on the crash snapshot.
    const auto crash_wal = crash_dir / kWalFilename;
    if (options.drop_wal_tail_bytes > 0 && std::filesystem::exists(crash_wal, ec) && !ec) {
        const uint64_t cur_sz = std::filesystem::file_size(crash_wal, ec);
        if (!ec && cur_sz > 0) {
            const uint64_t target_sz =
                options.drop_wal_tail_bytes >= cur_sz ? 0ULL : (cur_sz - options.drop_wal_tail_bytes);
            FaultInjectionRecord frec;
            Status st = FaultInjector::truncate_file(crash_wal, target_sz, &frec);
            if (!st.ok()) return st;
            frec.fault_name = "DropUnsyncedWalTail";
            report.injected_faults.push_back(std::move(frec));
        }
    }

    if (options.wal_fault.has_value() && std::filesystem::exists(crash_wal, ec) && !ec) {
        const TxnWalBatch* batch_ptr =
            options.torn_tail_batch.has_value() ? &(*options.torn_tail_batch) : nullptr;
        FaultInjectionRecord frec;
        Status st = FaultInjector::inject_wal_fault(
            crash_wal, *options.wal_fault, rng, &frec, std::nullopt, batch_ptr);
        if (!st.ok()) return st;
        report.injected_faults.push_back(std::move(frec));
    }

    // 3. Apply SSTable fault on one deterministic SSTable in sstables/.
    if (options.sstable_fault.has_value()) {
        std::vector<std::filesystem::path> ssts;
        const auto sst_dir = crash_dir / kSstablesSubdir;
        for (const auto& entry : std::filesystem::directory_iterator(sst_dir, ec)) {
            if (!ec && entry.is_regular_file(ec)) {
                size_t lvl = 0;
                uint64_t fnum = 0;
                if (parse_sstable_filename(entry.path().filename().string(), lvl, fnum)) {
                    ssts.push_back(entry.path());
                }
            }
        }
        std::sort(ssts.begin(), ssts.end());
        if (!ssts.empty()) {
            const size_t tidx = options.sstable_target_index.has_value()
                                    ? (*options.sstable_target_index % ssts.size())
                                    : rng.next_index(ssts.size());
            FaultInjectionRecord frec;
            Status st = FaultInjector::inject_sstable_fault(
                ssts[tidx], *options.sstable_fault, rng, &frec, options.sstable_block_index);
            if (!st.ok()) return st;
            report.injected_faults.push_back(std::move(frec));
        }
    }

    // 4. Optional vector index / metadata corruption.
    const auto crash_hnsw = crash_dir / kVectorIndexFilename;
    if (options.corrupt_vector_index && std::filesystem::exists(crash_hnsw, ec) && !ec) {
        const uint64_t sz = std::filesystem::file_size(crash_hnsw, ec);
        if (!ec && sz > 8) {
            FaultInjectionRecord frec;
            Status st = FaultInjector::inject_bit_flips(
                crash_hnsw, rng.next_range(0, sz - 1), 4, rng, &frec);
            if (!st.ok()) return st;
            frec.fault_name = "CorruptVectorIndex";
            report.injected_faults.push_back(std::move(frec));
        }
    }

    const auto crash_vmeta = crash_dir / kVectorMetaFilename;
    if (options.corrupt_vector_meta && std::filesystem::exists(crash_vmeta, ec) && !ec) {
        const uint64_t sz = std::filesystem::file_size(crash_vmeta, ec);
        if (!ec && sz > 4) {
            FaultInjectionRecord frec;
            Status st = FaultInjector::inject_bit_flips(
                crash_vmeta, rng.next_range(0, sz - 1), 2, rng, &frec);
            if (!st.ok()) return st;
            frec.fault_name = "CorruptVectorMeta";
            report.injected_faults.push_back(std::move(frec));
        }
    }

    // 5. Optional orphan temp files simulating crash mid-flush/compaction/checkpoint.
    if (options.inject_orphan_temps) {
        Status st = FaultInjector::inject_orphan_temp_files(
            crash_dir, rng, &report.injected_faults);
        if (!st.ok()) return st;
    }

    if (out_report != nullptr) {
        *out_report = std::move(report);
    }
    return Status::OK();
}

// ============================================================================
// IntegrityVerifier Implementation
// ============================================================================

Status IntegrityVerifier::verify_wal(const std::filesystem::path& wal_path,
                                     WalIntegrityReport& out_report,
                                     bool validate_txn_batches) {
    out_report = WalIntegrityReport{};
    out_report.path = wal_path;

    std::error_code ec;
    if (!std::filesystem::exists(wal_path, ec) || ec) {
        out_report.exists = false;
        out_report.healthy = true;
        return Status::OK();
    }

    out_report.exists = true;
    out_report.file_size = std::filesystem::file_size(wal_path, ec);
    if (ec) {
        out_report.healthy = false;
        out_report.error_message = "Failed to stat WAL file: " + ec.message();
        return Status::IOError(out_report.error_message);
    }

    WalReaderOptions ropts;
    ropts.recovery_mode = WalRecoveryMode::FailOnCorruption;
    ropts.verify_checksums = true;

    WalReader reader;
    Status st = reader.open(wal_path, ropts);
    if (!st.ok()) {
        out_report.healthy = false;
        out_report.error_message = st.to_string();
        return st;
    }

    uint64_t last_good_offset = 0;
    WalRecord rec;
    while (true) {
        st = reader.next_record(rec);
        if (st.code() == StatusCode::EndOfIteration) {
            break;
        }
        if (!st.ok()) {
            out_report.healthy = false;
            out_report.first_corrupt_offset = last_good_offset;
            out_report.corrupt_tail_bytes =
                out_report.file_size >= last_good_offset
                    ? (out_report.file_size - last_good_offset)
                    : 0ULL;
            out_report.error_message = st.to_string();
            reader.close();
            return Status::OK();
        }

        if (validate_txn_batches && rec.type == WalRecordType::Batch) {
            TxnWalBatch batch;
            Status dst = decode_txn_wal_batch(rec.payload, batch);
            if (!dst.ok() || batch.commit_sequence == 0) {
                out_report.healthy = false;
                out_report.first_corrupt_offset = rec.log_offset;
                out_report.corrupt_tail_bytes =
                    out_report.file_size >= rec.log_offset
                        ? (out_report.file_size - rec.log_offset)
                        : 0ULL;
                out_report.error_message =
                    !dst.ok() ? dst.to_string()
                              : "TxnWalBatch has invalid commit_sequence 0";
                reader.close();
                return Status::OK();
            }
            if (batch.commit_sequence <= out_report.max_commit_sequence) {
                out_report.monotonic_sequences = false;
            } else {
                out_report.max_commit_sequence = batch.commit_sequence;
            }
            ++out_report.valid_txn_batches;
        }

        ++out_report.valid_records;
        last_good_offset = rec.next_offset;
    }

    reader.close();
    out_report.healthy = true;
    out_report.first_corrupt_offset = out_report.file_size;
    out_report.corrupt_tail_bytes = 0;
    return Status::OK();
}

Status IntegrityVerifier::verify_sstable_deep(const std::filesystem::path& sst_path,
                                              SstableIntegrityReport& out_report,
                                              bool verify_checksums) {
    out_report = SstableIntegrityReport{};
    out_report.path = sst_path;
    (void)parse_sstable_filename(sst_path.filename().string(),
                                 out_report.level, out_report.file_number);

    std::vector<uint8_t> raw;
    Status st = read_entire_file(sst_path, raw);
    if (!st.ok()) {
        out_report.healthy = false;
        out_report.error_message = st.to_string();
        return st;
    }
    out_report.file_size = static_cast<uint64_t>(raw.size());

    ParsedSstableDetail parsed;
    Status pst = parse_sstable_bytes(
        sst_path, raw, verify_checksums, /*tolerate_bad_sub_index=*/true, parsed);

    out_report.footer_valid = parsed.footer_valid;
    out_report.meta_index_valid = parsed.meta_index_valid;
    out_report.top_index_valid = parsed.top_index_valid;
    out_report.bloom_valid = parsed.bloom_valid;
    out_report.total_sub_index_blocks = parsed.layout.sub_index_handles.size();
    out_report.corrupted_sub_index_blocks = parsed.corrupted_sub_index_blocks;
    out_report.total_data_blocks = parsed.layout.data_block_handles.size();
    out_report.error_message = parsed.error_message;

    if (!pst.ok()) {
        out_report.healthy = false;
        return Status::OK();
    }

    // Verify EVERY single data block (payload CRC32-C, restart table, key decoding, sort order).
    bool has_prev_key = false;
    MemTableKey prev_key{};

    for (size_t i = 0; i < parsed.layout.data_block_handles.size(); ++i) {
        const BlockHandle& dh = parsed.layout.data_block_handles[i];
        std::string_view block_payload;
        Status bst = verify_and_slice_sstable_block(raw, dh, verify_checksums, block_payload);
        if (!bst.ok()) {
            ++out_report.corrupted_data_blocks;
            out_report.corrupted_block_indices.push_back(i);
            if (out_report.error_message.empty()) {
                out_report.error_message = "Data block #" + std::to_string(i) +
                                           " failed verification: " + bst.to_string();
            }
            continue;
        }

        BlockReader br;
        bst = br.init(block_payload);
        if (!bst.ok()) {
            ++out_report.corrupted_data_blocks;
            out_report.corrupted_block_indices.push_back(i);
            if (out_report.error_message.empty()) {
                out_report.error_message = "Data block #" + std::to_string(i) +
                                           " BlockReader init failed: " + bst.to_string();
            }
            continue;
        }

        bool block_ok = true;
        uint64_t block_entries = 0;
        auto it = br.new_iterator();
        for (it.seek_to_first(); it.valid(); it.next()) {
            MemTableKey mk{};
            Status kst = decode_memtable_key(it.key(), mk);
            if (!kst.ok()) {
                block_ok = false;
                if (out_report.error_message.empty()) {
                    out_report.error_message = "Data block #" + std::to_string(i) +
                                               " invalid MemTableKey: " + kst.to_string();
                }
                break;
            }
            if (has_prev_key && MemTableKey::compare(mk, prev_key) < 0) {
                block_ok = false;
                if (out_report.error_message.empty()) {
                    out_report.error_message = "Data block #" + std::to_string(i) +
                                               " out-of-order key detected";
                }
                break;
            }
            prev_key = mk;
            has_prev_key = true;
            ++block_entries;
        }
        if (!it.status().ok()) {
            block_ok = false;
            if (out_report.error_message.empty()) {
                out_report.error_message = "Data block #" + std::to_string(i) +
                                           " iterator corruption: " + it.status().to_string();
            }
        }

        if (block_ok) {
            ++out_report.healthy_data_blocks;
            out_report.entries_verified += block_entries;
        } else {
            ++out_report.corrupted_data_blocks;
            out_report.corrupted_block_indices.push_back(i);
        }
    }

    if (out_report.corrupted_sub_index_blocks == 0 &&
        out_report.corrupted_data_blocks == 0 &&
        out_report.entries_verified != parsed.layout.metadata.entry_count) {
        if (out_report.error_message.empty()) {
            out_report.error_message =
                "Entry count mismatch: verified " + std::to_string(out_report.entries_verified) +
                " vs metadata " + std::to_string(parsed.layout.metadata.entry_count);
        }
    }

    out_report.healthy = out_report.footer_valid &&
                         out_report.meta_index_valid &&
                         out_report.top_index_valid &&
                         out_report.bloom_valid &&
                         out_report.corrupted_sub_index_blocks == 0 &&
                         out_report.corrupted_data_blocks == 0 &&
                         out_report.error_message.empty();
    return Status::OK();
}

Status IntegrityVerifier::verify_vector_meta(const std::filesystem::path& meta_path,
                                             size_t* out_entry_count) {
    if (out_entry_count != nullptr) {
        *out_entry_count = 0;
    }
    std::vector<uint8_t> buf;
    Status st = read_entire_file(meta_path, buf);
    if (!st.ok()) {
        return st;
    }
    if (buf.size() < kVectorMetaHeaderSize + kVectorMetaFooterSize) {
        return Status::Corruption("Vector metadata file is truncated");
    }
    if (std::memcmp(buf.data(), kVectorMetaMagic, sizeof(kVectorMetaMagic)) != 0) {
        return Status::Corruption("Invalid vector metadata magic header");
    }
    const uint32_t version = read_le32(buf.data() + 8);
    if (version != kVectorMetaVersion) {
        return Status::NotSupported("Unsupported vector metadata format version");
    }
    const uint64_t count = read_le64(buf.data() + 12);
    const size_t body_len = buf.size() - kVectorMetaFooterSize;
    if (count > (body_len - kVectorMetaHeaderSize) / kVectorMetaEntrySize ||
        kVectorMetaHeaderSize + static_cast<size_t>(count) * kVectorMetaEntrySize != body_len) {
        return Status::Corruption("Vector metadata entry count mismatches file length");
    }
    const uint32_t stored_crc = read_le32(buf.data() + body_len);
    const uint32_t expected_crc = CRC32C::mask(CRC32C::calculate(buf.data(), body_len));
    if (stored_crc != expected_crc) {
        return Status::Corruption("Vector metadata CRC32-C checksum mismatch");
    }
    if (out_entry_count != nullptr) {
        *out_entry_count = static_cast<size_t>(count);
    }
    return Status::OK();
}

Status IntegrityVerifier::verify_database_directory(const std::filesystem::path& data_dir,
                                                    DatabaseIntegrityReport& out_report,
                                                    CompactionStrategy strategy) {
    out_report = DatabaseIntegrityReport{};
    out_report.data_dir = data_dir;

    std::error_code ec;
    if (!std::filesystem::exists(data_dir, ec) || ec) {
        return Status::NotFound("Database directory does not exist: " + data_dir.string());
    }

    out_report.manifest_present =
        std::filesystem::exists(data_dir / kManifestFilename, ec) && !ec;

    // 1. Scan for orphan .tmp files in data_dir and sstables/
    auto collect_temps = [&](const std::filesystem::path& dir) {
        std::error_code dir_ec;
        if (!std::filesystem::exists(dir, dir_ec) || dir_ec) return;
        for (const auto& entry : std::filesystem::directory_iterator(dir, dir_ec)) {
            if (dir_ec) break;
            if (entry.is_regular_file(dir_ec) && !dir_ec) {
                const std::string fn = entry.path().filename().string();
                if (ends_with(fn, ".tmp")) {
                    out_report.orphan_temp_files.push_back(entry.path());
                }
            }
        }
    };
    collect_temps(data_dir);
    collect_temps(data_dir / kSstablesSubdir);
    std::sort(out_report.orphan_temp_files.begin(), out_report.orphan_temp_files.end());

    // 2. Verify WAL read-only
    Status st = verify_wal(data_dir / kWalFilename, out_report.wal, /*validate_txn_batches=*/true);
    if (!st.ok()) {
        return st;
    }

    // 3. Deep-verify every SSTable in sstables/
    const auto sst_dir = data_dir / kSstablesSubdir;
    std::vector<std::filesystem::path> sst_files;
    if (std::filesystem::exists(sst_dir, ec) && !ec) {
        for (const auto& entry : std::filesystem::directory_iterator(sst_dir, ec)) {
            if (ec) {
                return Status::IOError("Failed enumerating sstables/: " + ec.message());
            }
            if (!entry.is_regular_file(ec) || ec) {
                ec.clear();
                continue;
            }
            size_t lvl = 0;
            uint64_t fnum = 0;
            if (parse_sstable_filename(entry.path().filename().string(), lvl, fnum)) {
                sst_files.push_back(entry.path());
            }
        }
    }
    std::sort(sst_files.begin(), sst_files.end());

    std::unordered_map<size_t, std::vector<std::pair<UserKey, UserKey>>> level_ranges;
    std::set<uint64_t> seen_file_nums;

    for (const auto& p : sst_files) {
        SstableIntegrityReport srep;
        st = verify_sstable_deep(p, srep, /*verify_checksums=*/true);
        if (!st.ok()) {
            return st;
        }
        if (srep.file_number > 0) {
            if (!seen_file_nums.insert(srep.file_number).second) {
                out_report.level_invariants_valid = false;
                out_report.level_invariant_error =
                    "Duplicate SSTable file_number " + std::to_string(srep.file_number);
            }
        }
        if (srep.healthy && strategy == CompactionStrategy::Levelled && srep.level >= 1) {
            std::unique_ptr<SSTableReader> reader;
            if (SSTableReader::open(p, reader).ok() && reader->metadata().entry_count > 0) {
                MemTableKey sk{};
                MemTableKey lk{};
                if (reader->key_bounds(sk, lk).ok()) {
                    level_ranges[srep.level].emplace_back(
                        UserKey{sk.series_id, sk.timestamp},
                        UserKey{lk.series_id, lk.timestamp});
                }
            }
        }
        out_report.sstables.push_back(std::move(srep));
    }

    if (strategy == CompactionStrategy::Levelled && out_report.level_invariants_valid) {
        for (auto& [lvl, ranges] : level_ranges) {
            std::sort(ranges.begin(), ranges.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 1; i < ranges.size(); ++i) {
                if (!(ranges[i - 1].second < ranges[i].first)) {
                    out_report.level_invariants_valid = false;
                    out_report.level_invariant_error =
                        "Overlapping SSTable key ranges detected in levelled tier L" +
                        std::to_string(lvl);
                    break;
                }
            }
        }
    }

    // 4. Verify persisted HNSW index & temporal metadata manifest
    const auto hnsw_path = data_dir / kVectorIndexFilename;
    if (std::filesystem::exists(hnsw_path, ec) && !ec) {
        out_report.vectors.hnsw_present = true;
        HnswIndex probe;
        Status hst = HnswIndex::load(hnsw_path, probe, /*verify_checksum=*/true);
        if (hst.ok()) {
            out_report.vectors.hnsw_valid = true;
            out_report.vectors.hnsw_nodes = probe.total_nodes();
        } else {
            out_report.vectors.hnsw_valid = false;
            out_report.vectors.error_message = "HNSW index corrupted: " + hst.to_string();
        }
    }

    const auto meta_path = data_dir / kVectorMetaFilename;
    ec.clear();
    if (std::filesystem::exists(meta_path, ec) && !ec) {
        out_report.vectors.meta_present = true;
        size_t meta_count = 0;
        Status mst = verify_vector_meta(meta_path, &meta_count);
        if (mst.ok()) {
            out_report.vectors.meta_valid = true;
            out_report.vectors.meta_entries = meta_count;
        } else {
            out_report.vectors.meta_valid = false;
            if (!out_report.vectors.error_message.empty()) {
                out_report.vectors.error_message += "; ";
            }
            out_report.vectors.error_message += "Vector meta corrupted: " + mst.to_string();
        }
    }

    return Status::OK();
}

std::string format_integrity_report(const DatabaseIntegrityReport& report) {
    std::ostringstream oss;
    oss << "=== VortexDB Integrity Scrub Report ===\n";
    oss << "Data Dir         : " << report.data_dir.string() << "\n";
    oss << "Overall Health   : " << (report.healthy() ? "HEALTHY" : "CORRUPTED") << "\n";
    oss << "Manifest Present : " << (report.manifest_present ? "yes" : "no") << "\n";
    oss << "Orphan .tmp Files: " << report.orphan_temp_files.size() << "\n";
    oss << "WAL              : "
        << (!report.wal.exists ? "absent"
                               : (report.wal.healthy ? "HEALTHY" : "CORRUPTED"))
        << " (records=" << report.wal.valid_records
        << ", batches=" << report.wal.valid_txn_batches
        << ", corrupt_tail=" << report.wal.corrupt_tail_bytes << "B)\n";
    oss << "SSTables         : " << report.sstables.size()
        << " total (" << report.corrupted_sstable_count() << " corrupted)\n";
    for (const auto& s : report.sstables) {
        oss << "  - " << s.path.filename().string()
            << " [" << (s.healthy ? "OK" : "CORRUPT") << "] blocks="
            << s.healthy_data_blocks << "/" << s.total_data_blocks
            << " entries=" << s.entries_verified;
        if (!s.error_message.empty()) {
            oss << " (" << s.error_message << ")";
        }
        oss << "\n";
    }
    oss << "LSM Invariants   : " << (report.level_invariants_valid ? "OK" : "VIOLATED");
    if (!report.level_invariant_error.empty()) {
        oss << " (" << report.level_invariant_error << ")";
    }
    oss << "\n";
    oss << "Vectors          : hnsw="
        << (!report.vectors.hnsw_present ? "none"
                                         : (report.vectors.hnsw_valid ? "OK" : "CORRUPT"))
        << ", meta="
        << (!report.vectors.meta_present ? "none"
                                         : (report.vectors.meta_valid ? "OK" : "CORRUPT"))
        << "\n";
    return oss.str();
}

// ============================================================================
// DisasterRecoveryManager Implementation
// ============================================================================

Status DisasterRecoveryManager::salvage_sstable(const std::filesystem::path& corrupted_sst_path,
                                                const std::filesystem::path& rebuilt_sst_path,
                                                SalvagedSstableReport& out_action,
                                                const SSTableOptions& sstable_options) {
    out_action = SalvagedSstableReport{};
    out_action.original_path = corrupted_sst_path;

    std::vector<uint8_t> raw;
    Status st = read_entire_file(corrupted_sst_path, raw);
    if (!st.ok()) {
        out_action.reason = st.to_string();
        return st;
    }

    ParsedSstableDetail parsed;
    st = parse_sstable_bytes(
        corrupted_sst_path, raw, /*verify_crc=*/true,
        /*tolerate_bad_sub_index=*/true, parsed);
    if (!st.ok()) {
        // Footer, meta-index, or top-level index is unparseable -> cannot salvage blocks.
        out_action.reason = "Unparseable SSTable structure (" + parsed.error_message + ")";
        return Status::OK();
    }

    std::map<MemTableKey, std::pair<EntryType, std::string>, MemTableKeyLess> salvaged_entries;

    for (size_t i = 0; i < parsed.layout.data_block_handles.size(); ++i) {
        const BlockHandle& dh = parsed.layout.data_block_handles[i];
        std::string_view block_payload;
        if (!verify_and_slice_sstable_block(raw, dh, /*verify_crc=*/true, block_payload).ok()) {
            ++out_action.blocks_lost;
            continue;
        }
        BlockReader br;
        if (!br.init(block_payload).ok()) {
            ++out_action.blocks_lost;
            continue;
        }

        std::vector<std::tuple<MemTableKey, EntryType, std::string>> block_rows;
        bool block_ok = true;
        auto it = br.new_iterator();
        for (it.seek_to_first(); it.valid(); it.next()) {
            MemTableKey mk{};
            if (!decode_memtable_key(it.key(), mk).ok()) {
                block_ok = false;
                break;
            }
            block_rows.emplace_back(mk, it.entry_type(), std::string(it.value()));
        }
        if (!block_ok || !it.status().ok()) {
            ++out_action.blocks_lost;
            continue;
        }

        ++out_action.blocks_salvaged;
        for (auto& [mk, etype, val] : block_rows) {
            salvaged_entries.emplace(mk, std::make_pair(etype, std::move(val)));
        }
    }

    if (salvaged_entries.empty()) {
        out_action.reason = "Zero healthy data blocks could be salvaged";
        return Status::OK();
    }

    SSTableBuilder builder(rebuilt_sst_path, sstable_options);
    st = builder.open();
    if (!st.ok()) {
        out_action.reason = "Failed to open rebuilt SSTable: " + st.to_string();
        return st;
    }

    for (const auto& [mk, payload] : salvaged_entries) {
        st = builder.add(mk, payload.second, payload.first);
        if (!st.ok()) {
            builder.abandon();
            std::error_code rm_ec;
            std::filesystem::remove(rebuilt_sst_path, rm_ec);
            out_action.reason = "Failed writing salvaged entry: " + st.to_string();
            return st;
        }
    }

    st = builder.finish();
    if (!st.ok()) {
        builder.abandon();
        std::error_code rm_ec;
        std::filesystem::remove(rebuilt_sst_path, rm_ec);
        out_action.reason = "Failed finishing rebuilt SSTable: " + st.to_string();
        return st;
    }

    // Deep-verify the rebuilt replacement SSTable before trusting it.
    SstableIntegrityReport verify_rep;
    st = IntegrityVerifier::verify_sstable_deep(rebuilt_sst_path, verify_rep, true);
    if (!st.ok() || !verify_rep.healthy) {
        std::error_code rm_ec;
        std::filesystem::remove(rebuilt_sst_path, rm_ec);
        out_action.reason = "Rebuilt SSTable failed verification";
        return Status::Corruption(out_action.reason);
    }

    out_action.salvaged = true;
    out_action.rebuilt_path = rebuilt_sst_path;
    out_action.entries_salvaged = static_cast<uint64_t>(salvaged_entries.size());
    out_action.reason = "Salvaged " + std::to_string(out_action.blocks_salvaged) + "/" +
                        std::to_string(out_action.blocks_salvaged + out_action.blocks_lost) +
                        " data blocks (" + std::to_string(out_action.entries_salvaged) +
                        " entries)";
    return Status::OK();
}

Status DisasterRecoveryManager::recover_database(const std::filesystem::path& data_dir,
                                                 const DisasterRecoveryOptions& options,
                                                 DisasterRecoveryReport& out_report) {
    out_report = DisasterRecoveryReport{};
    out_report.data_dir = data_dir;

    std::error_code ec;
    if (!std::filesystem::exists(data_dir, ec) || ec) {
        out_report.summary_message = "Database directory not found: " + data_dir.string();
        return Status::NotFound(out_report.summary_message);
    }

    const auto quarantine_dir = data_dir / options.quarantine_subdir;
    const auto sst_dir = data_dir / kSstablesSubdir;
    const auto wal_path = data_dir / kWalFilename;

    // 1. Scrub initial state across all artifacts.
    DatabaseIntegrityReport scrub;
    Status st = IntegrityVerifier::verify_database_directory(
        data_dir, scrub, options.compaction_strategy);
    if (!st.ok()) {
        out_report.summary_message = "Initial integrity scrub failed: " + st.to_string();
        return st;
    }

    // 2. Remove stale orphan .tmp artifacts.
    if (options.clean_orphan_temp_files) {
        for (const auto& tmp_file : scrub.orphan_temp_files) {
            std::error_code rm_ec;
            if (std::filesystem::remove(tmp_file, rm_ec) && !rm_ec) {
                ++out_report.orphan_temps_removed;
            }
        }
    }

    // 3. Repair WAL (torn headers, torn payloads, CRC mismatches, and malformed trailing batches).
    if (options.repair_wal && scrub.wal.exists) {
        const uint64_t orig_wal_size = scrub.wal.file_size;

        WalReaderOptions ropts;
        ropts.recovery_mode = WalRecoveryMode::TruncateCorrupted;
        ropts.verify_checksums = true;

        WalRecoveryReport wal_rep{};
        st = WalReader::recover_and_repair(wal_path, ropts, wal_rep);
        if (!st.ok()) {
            out_report.summary_message = "WAL repair failed: " + st.to_string();
            return st;
        }

        // Also validate inner TxnWalBatch framing; truncate back if an inner batch is corrupt.
        WalReader check_reader;
        WalReaderOptions check_opts;
        check_opts.recovery_mode = WalRecoveryMode::FailOnCorruption;
        check_opts.verify_checksums = true;
        st = check_reader.open(wal_path, check_opts);
        if (!st.ok()) {
            out_report.summary_message = "WAL post-repair scan failed: " + st.to_string();
            return st;
        }

        size_t valid_count = 0;
        uint64_t valid_prefix_end = 0;
        bool need_inner_trunc = false;
        WalRecord rec;
        while (true) {
            Status rst = check_reader.next_record(rec);
            if (rst.code() == StatusCode::EndOfIteration) {
                break;
            }
            if (!rst.ok()) {
                need_inner_trunc = true;
                break;
            }
            if (rec.type == WalRecordType::Batch) {
                TxnWalBatch batch;
                if (!decode_txn_wal_batch(rec.payload, batch).ok() ||
                    batch.commit_sequence == 0) {
                    need_inner_trunc = true;
                    break;
                }
            }
            ++valid_count;
            valid_prefix_end = rec.next_offset;
        }
        check_reader.close();

        if (need_inner_trunc) {
            std::error_code trunc_ec;
            std::filesystem::resize_file(wal_path, valid_prefix_end, trunc_ec);
            if (trunc_ec) {
                out_report.summary_message =
                    "Failed truncating malformed WAL batch tail: " + trunc_ec.message();
                return Status::IOError(out_report.summary_message);
            }
        }

        ec.clear();
        const uint64_t final_wal_size = std::filesystem::file_size(wal_path, ec);
        out_report.wal_valid_records = valid_count;
        if (!ec && orig_wal_size > final_wal_size) {
            out_report.wal_repaired = true;
            out_report.wal_truncated_bytes = orig_wal_size - final_wal_size;
        }
    } else if (scrub.wal.exists) {
        out_report.wal_valid_records = scrub.wal.valid_records;
    }

    // 4. Handle corrupted SSTables according to SstableRecoveryPolicy.
    bool lost_any_sstable_data = false;
    for (const auto& srep : scrub.sstables) {
        if (srep.healthy) {
            ++out_report.sstables_verified_healthy;
            continue;
        }

        if (options.sstable_policy == SstableRecoveryPolicy::FailFast) {
            out_report.summary_message =
                "FailFast aborted recovery on corrupted SSTable: " +
                srep.path.filename().string() + " (" + srep.error_message + ")";
            return Status::Corruption(out_report.summary_message);
        }

        SalvagedSstableReport action;
        action.original_path = srep.path;
        action.reason = srep.error_message;

        if (options.sstable_policy == SstableRecoveryPolicy::SalvageAndQuarantine) {
            const auto tmp_rebuilt =
                srep.path.parent_path() / (srep.path.filename().string() + ".salvage.tmp");
            SSTableOptions sst_opts;
            if (options.use_custom_reopen_options) {
                sst_opts = options.reopen_options.compaction_options.sstable_options;
            }
            Status sst_st = salvage_sstable(srep.path, tmp_rebuilt, action, sst_opts);
            if (!sst_st.ok()) {
                std::error_code rm_ec;
                std::filesystem::remove(tmp_rebuilt, rm_ec);
                out_report.summary_message = "SSTable salvage error: " + sst_st.to_string();
                return sst_st;
            }

            // Quarantine damaged original first, then install rebuilt file in-place if salvaged.
            std::filesystem::path qpath;
            Status qst = move_to_quarantine(srep.path, quarantine_dir, qpath);
            if (!qst.ok()) {
                std::error_code rm_ec;
                std::filesystem::remove(tmp_rebuilt, rm_ec);
                return qst;
            }
            action.quarantined = true;
            action.quarantined_path = qpath;

            if (action.salvaged) {
                std::error_code ren_ec;
                std::filesystem::rename(tmp_rebuilt, srep.path, ren_ec);
                if (ren_ec) {
                    std::error_code rm_ec;
                    std::filesystem::remove(tmp_rebuilt, rm_ec);
                    return Status::IOError("Failed installing salvaged SSTable: " + ren_ec.message());
                }
                action.rebuilt_path = srep.path;
                ++out_report.sstables_salvaged;
                if (action.blocks_lost > 0 || srep.corrupted_sub_index_blocks > 0) {
                    lost_any_sstable_data = true;
                }
            } else {
                std::error_code rm_ec;
                std::filesystem::remove(tmp_rebuilt, rm_ec);
                ++out_report.sstables_quarantined;
                lost_any_sstable_data = true;
            }
        } else {
            // QuarantineOnly
            std::filesystem::path qpath;
            Status qst = move_to_quarantine(srep.path, quarantine_dir, qpath);
            if (!qst.ok()) {
                return qst;
            }
            action.quarantined = true;
            action.quarantined_path = qpath;
            ++out_report.sstables_quarantined;
            lost_any_sstable_data = true;
        }

        out_report.sstable_actions.push_back(std::move(action));
    }

    // 5. Lossless WAL backfill for any lost SSTable blocks/files covered by WAL history.
    //    Only needed when surviving SSTables still hold a non-zero max_sequence > 0
    //    (otherwise normal VortexDB::open() WAL replay already replays from seq 1!).
    if (options.merge_wal_into_salvaged_sstables && lost_any_sstable_data &&
        std::filesystem::exists(wal_path, ec) && !ec) {
        std::vector<std::tuple<MemTableKey, EntryType, std::string>> backfill_entries;
        uint64_t next_l0_file_num = 1;

        {
            CompactionOptions copts;
            copts.data_dir = sst_dir;
            copts.strategy = options.compaction_strategy;
            copts.enable_background_compaction = false;
            CompactionEngine probe_compaction(copts);
            Status rec_st = probe_compaction.recover_from_data_dir(nullptr);
            if (rec_st.ok()) {
                const LevelSnapshot snap = probe_compaction.snapshot();
                uint64_t max_disk_seq = 0;
                uint64_t max_file_num = 0;
                for (const auto& lvl : snap.levels) {
                    for (const auto& f : lvl) {
                        if (f.has_keys && f.max_sequence > max_disk_seq) {
                            max_disk_seq = f.max_sequence;
                        }
                        if (f.file_number > max_file_num) {
                            max_file_num = f.file_number;
                        }
                    }
                }
                next_l0_file_num = max_file_num + 1;

                if (max_disk_seq > 0) {
                    // Collect the latest committed state per UserKey in WAL up to max_disk_seq.
                    struct WalKeyState {
                        uint64_t seq{0};
                        EntryType type{EntryType::Put};
                        std::string value;
                    };
                    std::map<UserKey, WalKeyState> wal_latest;

                    WalReader wreader;
                    WalReaderOptions wopts;
                    wopts.recovery_mode = WalRecoveryMode::FailOnCorruption;
                    wopts.verify_checksums = true;
                    if (wreader.open(wal_path, wopts).ok()) {
                        WalRecord wrec;
                        while (wreader.next_record(wrec).ok()) {
                            if (wrec.type != WalRecordType::Batch) {
                                continue;
                            }
                            TxnWalBatch batch;
                            if (!decode_txn_wal_batch(wrec.payload, batch).ok()) {
                                continue;
                            }
                            if (batch.commit_sequence == 0 || batch.commit_sequence > max_disk_seq) {
                                continue;
                            }
                            for (const auto& op : batch.ops) {
                                const UserKey uk{op.series_id, op.timestamp};
                                auto it = wal_latest.find(uk);
                                if (it == wal_latest.end() ||
                                    batch.commit_sequence > it->second.seq) {
                                    wal_latest[uk] = WalKeyState{
                                        batch.commit_sequence, op.entry_type, op.value};
                                }
                            }
                        }
                        wreader.close();
                    }

                    // Compare each WAL key against surviving SSTables; emit only missing/older keys.
                    QueryEngine probe_query(nullptr, &probe_compaction, nullptr);
                    for (const auto& [uk, wst] : wal_latest) {
                        ReadOptions ro;
                        ro.snapshot_sequence = max_disk_seq;
                        ro.pin_snapshot_sequence = false;
                        ro.fill_cache = false;
                        std::string existing_val;
                        PointQueryTrace trace{};
                        Status gst = probe_query.get(uk, existing_val, ro, &trace);
                        const bool has_disk_version = trace.found || trace.hit_tombstone;
                        if (!gst.ok() && gst.code() != StatusCode::NotFound) {
                            continue;
                        }
                        if (!has_disk_version || trace.resolved_sequence < wst.seq) {
                            backfill_entries.emplace_back(
                                MemTableKey{uk.series_id, uk.timestamp, wst.seq},
                                wst.type, wst.value);
                        }
                    }
                }
            }
            probe_compaction.shutdown();
        } // probe_compaction releases all mmap handles before writing new L0 SSTable.

        if (!backfill_entries.empty()) {
            std::sort(backfill_entries.begin(), backfill_entries.end(),
                      [](const auto& a, const auto& b) {
                          return MemTableKey::compare(std::get<0>(a), std::get<0>(b)) < 0;
                      });

            const auto tmp_path = format_sstable_filename(sst_dir, 0, next_l0_file_num, true);
            const auto final_path = format_sstable_filename(sst_dir, 0, next_l0_file_num, false);

            SSTableOptions sst_opts;
            if (options.use_custom_reopen_options) {
                sst_opts = options.reopen_options.compaction_options.sstable_options;
            }
            SSTableBuilder builder(tmp_path, sst_opts);
            st = builder.open();
            if (!st.ok()) {
                return st;
            }
            for (const auto& [mk, etype, val] : backfill_entries) {
                st = builder.add(mk, val, etype);
                if (!st.ok()) {
                    builder.abandon();
                    std::error_code rm_ec;
                    std::filesystem::remove(tmp_path, rm_ec);
                    return st;
                }
            }
            st = builder.finish();
            if (!st.ok()) {
                builder.abandon();
                std::error_code rm_ec;
                std::filesystem::remove(tmp_path, rm_ec);
                return st;
            }
            std::error_code ren_ec;
            std::filesystem::rename(tmp_path, final_path, ren_ec);
            if (ren_ec) {
                std::error_code rm_ec;
                std::filesystem::remove(tmp_path, rm_ec);
                return Status::IOError("Failed finalizing WAL backfill SSTable: " +
                                       ren_ec.message());
            }
            out_report.entries_restored_from_wal_backfill =
                static_cast<uint64_t>(backfill_entries.size());
        }
    }

    // 6. Quarantine corrupted vector index / metadata artifacts so LSM data remains accessible.
    if (options.quarantine_corrupted_vectors) {
        const auto hnsw_path = data_dir / kVectorIndexFilename;
        const auto meta_path = data_dir / kVectorMetaFilename;
        bool hnsw_quarantined = false;
        if (scrub.vectors.hnsw_present && !scrub.vectors.hnsw_valid) {
            std::filesystem::path qpath;
            Status qst = move_to_quarantine(hnsw_path, quarantine_dir, qpath);
            if (!qst.ok()) return qst;
            ++out_report.vector_artifacts_quarantined;
            hnsw_quarantined = true;
        }
        if (scrub.vectors.meta_present && (!scrub.vectors.meta_valid || hnsw_quarantined)) {
            std::filesystem::path qpath;
            Status qst = move_to_quarantine(meta_path, quarantine_dir, qpath);
            if (!qst.ok()) return qst;
            ++out_report.vector_artifacts_quarantined;
        }
    }

    // 7. Reopen VortexDB to execute automated WAL replay and validate LSM invariants.
    if (options.verify_reopen) {
        VortexDBOptions open_opts;
        if (options.use_custom_reopen_options) {
            open_opts = options.reopen_options;
        }
        open_opts.data_dir = data_dir;
        open_opts.in_memory = false;
        open_opts.create_if_missing = true;
        open_opts.error_if_exists = false;
        open_opts.compaction_options.strategy = options.compaction_strategy;
        open_opts.compaction_options.enable_background_compaction = false;
        open_opts.enable_wal = true;
        open_opts.transaction_options.auto_recover_wal = true;
        open_opts.flush_on_close = true;

        auto db_res = VortexDB::open(open_opts);
        if (!db_res.ok()) {
            out_report.summary_message =
                "Post-recovery VortexDB::open() failed: " + db_res.status().to_string();
            return db_res.status();
        }
        auto db = std::move(db_res.value());

        std::string inv_err;
        if (db->compaction_engine() != nullptr &&
            !db->compaction_engine()->verify_level_invariants(&inv_err)) {
            (void)db->close();
            out_report.summary_message = "Post-recovery LSM invariant check failed: " + inv_err;
            return Status::Corruption(out_report.summary_message);
        }

        const VortexDBStats st_snap = db->stats();
        out_report.wal_batches_replayed = st_snap.transactions.wal_batches_recovered;
        out_report.recovered_published_sequence = st_snap.published_sequence;

        Status cst = db->close();
        if (!cst.ok()) {
            out_report.summary_message = "Post-recovery close() failed: " + cst.to_string();
            return cst;
        }

        // Count final persisted SSTables after WAL replay flush.
        size_t final_ssts = 0;
        if (std::filesystem::exists(sst_dir, ec) && !ec) {
            for (const auto& entry : std::filesystem::directory_iterator(sst_dir, ec)) {
                if (!ec && entry.is_regular_file(ec)) {
                    size_t lvl = 0;
                    uint64_t fnum = 0;
                    if (parse_sstable_filename(entry.path().filename().string(), lvl, fnum)) {
                        ++final_ssts;
                    }
                }
            }
        }
        out_report.recovered_sstable_count = final_ssts;
        out_report.reopen_verified = true;
    }

    out_report.recovered = true;
    std::ostringstream sum;
    sum << "Recovered database cleanly (wal_repaired="
        << (out_report.wal_repaired ? "yes" : "no")
        << ", wal_truncated=" << out_report.wal_truncated_bytes << "B"
        << ", batches_replayed=" << out_report.wal_batches_replayed
        << ", ssts_healthy=" << out_report.sstables_verified_healthy
        << ", ssts_salvaged=" << out_report.sstables_salvaged
        << ", ssts_quarantined=" << out_report.sstables_quarantined
        << ", wal_backfill_entries=" << out_report.entries_restored_from_wal_backfill
        << ", temps_cleaned=" << out_report.orphan_temps_removed
        << ", seq=" << out_report.recovered_published_sequence << ")";
    out_report.summary_message = sum.str();
    return Status::OK();
}

std::string format_recovery_report(const DisasterRecoveryReport& report) {
    std::ostringstream oss;
    oss << "=== VortexDB Disaster Recovery Report ===\n";
    oss << "Data Dir             : " << report.data_dir.string() << "\n";
    oss << "Status               : " << (report.recovered ? "RECOVERED" : "FAILED") << "\n";
    oss << "Orphan .tmp Removed  : " << report.orphan_temps_removed << "\n";
    oss << "WAL Repaired         : " << (report.wal_repaired ? "yes" : "no")
        << " (valid_records=" << report.wal_valid_records
        << ", truncated=" << report.wal_truncated_bytes << "B"
        << ", batches_replayed=" << report.wal_batches_replayed << ")\n";
    oss << "SSTables             : healthy=" << report.sstables_verified_healthy
        << ", salvaged=" << report.sstables_salvaged
        << ", quarantined=" << report.sstables_quarantined
        << ", final_count=" << report.recovered_sstable_count << "\n";
    oss << "WAL Backfill Entries : " << report.entries_restored_from_wal_backfill << "\n";
    oss << "Vectors Quarantined  : " << report.vector_artifacts_quarantined << "\n";
    oss << "Published Sequence   : " << report.recovered_published_sequence << "\n";
    oss << "Reopen Verified      : " << (report.reopen_verified ? "yes" : "no") << "\n";
    if (!report.summary_message.empty()) {
        oss << "Summary              : " << report.summary_message << "\n";
    }
    return oss.str();
}

// ============================================================================
// ChaosFuzzer Implementation
// ============================================================================

Status ChaosFuzzer::run(const ChaosFuzzerConfig& config, ChaosFuzzReport& out_report) {
    out_report = ChaosFuzzReport{};
    out_report.seed = config.seed;

    if (config.work_dir.empty()) {
        return Status::InvalidArgument("ChaosFuzzerConfig::work_dir must not be empty");
    }
    if (config.num_rounds == 0 || config.num_series == 0 || config.max_timestamp == 0) {
        return Status::InvalidArgument("ChaosFuzzerConfig dimensions/rounds must be >= 1");
    }

    const auto start_tp = SteadyClock::now();
    ChaosRng rng(config.seed);

    std::error_code ec;
    std::filesystem::remove_all(config.work_dir, ec);
    ec.clear();
    std::filesystem::create_directories(config.work_dir, ec);
    if (ec) {
        return Status::IOError("Failed to create ChaosFuzzer work_dir: " + ec.message());
    }

    // Authoritative reference oracle of all durably committed key-value state.
    std::map<UserKey, std::string> oracle_live;
    std::set<UserKey> oracle_deleted;
    std::vector<UserKey> uncommitted_sentinels;
    uint64_t prev_recovered_seq = 0;

    auto make_db_options = [&](const std::filesystem::path& dir) -> VortexDBOptions {
        VortexDBOptions opts;
        opts.data_dir = dir;
        opts.in_memory = false;
        opts.create_if_missing = true;
        opts.error_if_exists = false;
        opts.flush_on_close = false; // ChaosFuzzer controls flushes explicitly!
        opts.save_vectors_on_close = false;
        opts.flush_options.max_memtable_bytes = config.memtable_bytes;
        opts.flush_options.max_immutable_queue = 8;
        opts.enable_block_cache = true;
        opts.block_cache_options.capacity_bytes = 512 * 1024;
        opts.compaction_options.strategy = CompactionStrategy::Levelled;
        opts.compaction_options.num_levels = 4;
        opts.compaction_options.l0_compaction_trigger = config.l0_compaction_trigger;
        opts.compaction_options.l1_max_bytes = 32 * 1024;
        opts.compaction_options.target_file_size_base = 8 * 1024;
        opts.compaction_options.enable_background_compaction = false;
        opts.compaction_options.sstable_options.block_size = 512;
        opts.compaction_options.sstable_options.index_block_size = 256;
        opts.enable_wal = true;
        opts.transaction_options.sync_wal_on_commit = config.sync_wal_on_commit;
        opts.transaction_options.auto_recover_wal = true;
        opts.transaction_options.wal_options.buffer_size = 4096;
        if (config.enable_vectors) {
            opts.enable_vector_index = true;
            opts.vector_config.dimensions = config.vector_dims;
            opts.vector_config.metric = MetricType::L2Distance;
            opts.vector_config.max_m = 8;
            opts.vector_config.ef_construction = 32;
            opts.vector_config.seed = config.seed;
        }
        return opts;
    };

    auto random_key = [&]() -> UserKey {
        const uint64_t sid = 1ULL + (rng.next_u64() % config.num_series);
        const Timestamp ts = 1ULL + (rng.next_u64() % config.max_timestamp);
        return UserKey{sid, ts};
    };

    auto make_value = [&](size_t round, size_t step) -> std::string {
        const size_t pad_len = static_cast<size_t>(rng.next_range(12, 72));
        std::string v = "r" + std::to_string(round) + "_s" + std::to_string(step) + "_";
        while (v.size() < pad_len) {
            v.push_back(static_cast<char>('a' + (rng.next_u64() % 26ULL)));
        }
        return v;
    };

    const std::array<WalFaultType, 9> wal_fault_cycle = {
        WalFaultType::TornMultiRecordTail,
        WalFaultType::TruncateMidHeader,
        WalFaultType::TruncateMidPayload,
        WalFaultType::ZeroFillTail,
        WalFaultType::BitFlipHeaderChecksum,
        WalFaultType::BitFlipHeaderLength,
        WalFaultType::BitFlipRecordType,
        WalFaultType::BitFlipPayload,
        WalFaultType::PhantomGarbageTail
    };

    const std::array<SstableFaultType, 4> sst_fault_cycle = {
        SstableFaultType::CorruptDataBlockPayload,
        SstableFaultType::CorruptDataBlockTrailer,
        SstableFaultType::ZeroOutSector,
        SstableFaultType::CorruptFooterChecksum
    };

    std::filesystem::path current_dir = config.work_dir / "gen_0_live";

    for (size_t round = 0; round < config.num_rounds; ++round) {
        ChaosRoundReport rrep;
        rrep.round_index = round;

        const std::filesystem::path crash_dir =
            config.work_dir / ("gen_" + std::to_string(round) + "_crashed");

        // --- Phase A: Live workload + sudden power-loss snapshot capture ---
        {
            auto open_res = VortexDB::open(make_db_options(current_dir));
            if (!open_res.ok()) {
                rrep.failure_detail =
                    "Failed to open live DB for round " + std::to_string(round) + ": " +
                    open_res.status().to_string();
                out_report.rounds.push_back(std::move(rrep));
                out_report.rounds_completed = out_report.rounds.size();
                return open_res.status();
            }
            auto db = std::move(open_res.value());

            for (size_t step = 0; step < config.ops_per_round; ++step) {
                const uint64_t roll = rng.next_range(0, 99);

                if (roll < 32) {
                    // Single durable Put
                    const UserKey k = random_key();
                    const std::string val = make_value(round, step);
                    auto put_res = db->put(k.series_id, k.timestamp, val, config.sync_wal_on_commit);
                    if (!put_res.ok()) {
                        rrep.failure_detail = "put() failed: " + put_res.status().to_string();
                        break;
                    }
                    oracle_live[k] = val;
                    oracle_deleted.erase(k);
                    ++rrep.committed_ops;
                } else if (roll < 46) {
                    // Single durable Delete
                    const UserKey k = random_key();
                    auto del_res = db->remove(k.series_id, k.timestamp, config.sync_wal_on_commit);
                    if (!del_res.ok()) {
                        rrep.failure_detail = "remove() failed: " + del_res.status().to_string();
                        break;
                    }
                    oracle_live.erase(k);
                    oracle_deleted.insert(k);
                    ++rrep.committed_ops;
                } else if (roll < 66) {
                    // Atomic multi-key WriteBatch
                    auto batch = db->write_batch().sync_wal(config.sync_wal_on_commit);
                    const size_t n = static_cast<size_t>(rng.next_range(2, 5));
                    std::map<UserKey, std::optional<std::string>> staged;
                    for (size_t b = 0; b < n; ++b) {
                        const UserKey k = random_key();
                        if (rng.next_bool(0.75)) {
                            const std::string val = make_value(round, step * 10 + b);
                            batch.put(k, val);
                            staged[k] = val;
                        } else {
                            batch.remove(k);
                            staged[k] = std::nullopt;
                        }
                    }
                    auto cres = batch.commit();
                    if (!cres.ok()) {
                        rrep.failure_detail = "batch.commit() failed: " + cres.status().to_string();
                        break;
                    }
                    for (const auto& [k, vopt] : staged) {
                        if (vopt.has_value()) {
                            oracle_live[k] = *vopt;
                            oracle_deleted.erase(k);
                        } else {
                            oracle_live.erase(k);
                            oracle_deleted.insert(k);
                        }
                    }
                    ++rrep.batches_committed;
                    rrep.committed_ops += staged.size();
                } else if (roll < 82) {
                    // Explicit ACID MVCC transaction with savepoint + commit or rollback
                    auto tres = db->transaction()
                                    .snapshot_isolation()
                                    .sync_wal(config.sync_wal_on_commit)
                                    .begin();
                    if (!tres.ok()) {
                        rrep.failure_detail = "txn.begin() failed: " + tres.status().to_string();
                        break;
                    }
                    Transaction txn = std::move(tres.value());
                    const UserKey k1 = random_key();
                    const std::string v1 = make_value(round, step * 10 + 1);
                    Status st1 = txn.put(k1, v1);
                    Status stsp = st1.ok() ? txn.set_savepoint("sp1") : st1;

                    const UserKey k2{800000ULL + round, 1000ULL + step};
                    Status st2 = stsp.ok() ? txn.put(k2, "SAVEPOINT_UNDONE") : stsp;
                    const bool undo_sp = rng.next_bool(0.5);
                    if (st2.ok() && undo_sp) {
                        st2 = txn.rollback_to_savepoint("sp1");
                    }
                    const bool do_commit = rng.next_bool(0.7);
                    if (st2.ok() && do_commit) {
                        Status cst = txn.commit();
                        if (!cst.ok()) {
                            rrep.failure_detail = "txn.commit() failed: " + cst.to_string();
                            break;
                        }
                        oracle_live[k1] = v1;
                        oracle_deleted.erase(k1);
                        ++rrep.committed_ops;
                        if (undo_sp) {
                            uncommitted_sentinels.push_back(k2);
                        } else {
                            oracle_live[k2] = "SAVEPOINT_UNDONE";
                            oracle_deleted.erase(k2);
                            ++rrep.committed_ops;
                        }
                        ++rrep.txns_committed;
                    } else {
                        (void)txn.rollback();
                        uncommitted_sentinels.push_back(k2);
                        ++rrep.txns_rolled_back;
                    }
                } else if (roll < 90) {
                    // Gorilla Float64LE telemetry ingest batch
                    const uint64_t sid = 1ULL + (rng.next_u64() % config.num_series);
                    auto ing = db->ingest_telemetry(sid).sync_wal(config.sync_wal_on_commit);
                    const size_t n = static_cast<size_t>(rng.next_range(2, 4));
                    std::map<UserKey, std::string> staged;
                    for (size_t i = 0; i < n; ++i) {
                        const Timestamp ts = 1ULL + (rng.next_u64() % config.max_timestamp);
                        const double dv = static_cast<double>(round * 100 + step + i) * 0.25;
                        ing.point(ts, dv);
                        char buf[8];
                        encode_float64_le(dv, buf);
                        staged[UserKey{sid, ts}] = std::string(buf, 8);
                    }
                    auto ires = ing.commit();
                    if (!ires.ok()) {
                        rrep.failure_detail = "ingest.commit() failed: " + ires.status().to_string();
                        break;
                    }
                    for (const auto& [k, v] : staged) {
                        oracle_live[k] = v;
                        oracle_deleted.erase(k);
                    }
                    rrep.committed_ops += staged.size();
                } else if (roll < 96) {
                    // Flush active MemTable to L0 SSTable
                    Status fst = db->flush(true);
                    if (!fst.ok()) {
                        rrep.failure_detail = "flush() failed: " + fst.to_string();
                        break;
                    }
                    ++rrep.flushes_executed;
                } else {
                    // Trigger scheduled or level compaction
                    if (db->compaction_engine() != nullptr &&
                        db->compaction_engine()->needs_compaction()) {
                        Status cst = db->compaction_engine()->compact_until_idle();
                        if (!cst.ok()) {
                            rrep.failure_detail = "compact_until_idle() failed: " + cst.to_string();
                            break;
                        }
                        ++rrep.compactions_executed;
                    }
                }
            }

            if (config.enable_vectors && db->has_vector_index() && rrep.failure_detail.empty()) {
                std::vector<float> emb(config.vector_dims, 0.0f);
                for (uint32_t d = 0; d < config.vector_dims; ++d) {
                    emb[d] = static_cast<float>(rng.next_unit());
                }
                const VectorId vid = 1000ULL + static_cast<VectorId>(round);
                (void)db->vector(vid)
                    .embedding(emb)
                    .series(1)
                    .timestamp(100 + round)
                    .upsert();
                (void)db->checkpoint();
            }

            // Open uncommitted transactions right before simulated power cut (must NEVER survive!).
            std::vector<Transaction> live_uncommitted;
            if (config.inject_uncommitted_txns && rrep.failure_detail.empty()) {
                auto utres = db->transaction().snapshot_isolation().begin();
                if (utres.ok()) {
                    Transaction utxn = std::move(utres.value());
                    for (uint64_t u = 0; u < 3; ++u) {
                        const UserKey uk{900000ULL + round, 100ULL + u};
                        (void)utxn.put(uk, "UNCOMMITTED_BEFORE_CRASH");
                        uncommitted_sentinels.push_back(uk);
                    }
                    live_uncommitted.push_back(std::move(utxn));
                    ++rrep.uncommitted_abandoned;
                }
            }

            if (!rrep.failure_detail.empty()) {
                out_report.rounds.push_back(std::move(rrep));
                out_report.rounds_completed = out_report.rounds.size();
                return Status::Corruption(out_report.rounds.back().failure_detail);
            }

            // Capture sudden power-loss disk image while DB & uncommitted txns are STILL OPEN!
            PowerLossOptions pl_opts;
            pl_opts.inject_orphan_temps = config.inject_orphan_temps;
            pl_opts.corrupt_vector_meta = config.enable_vectors && config.inject_vector_faults &&
                                          ((round % 2) == 1);
            pl_opts.corrupt_vector_index = config.enable_vectors && config.inject_vector_faults &&
                                           ((round % 2) == 0);

            if (config.inject_sstable_faults && config.use_disaster_recovery) {
                pl_opts.sstable_fault = sst_fault_cycle[round % sst_fault_cycle.size()];
            }

            PowerLossSnapshotReport snap_rep;
            Status snap_st = PowerLossSimulator::capture_crash_snapshot(
                current_dir, crash_dir, pl_opts, rng, &snap_rep);
            if (!snap_st.ok()) {
                rrep.failure_detail = "capture_crash_snapshot failed: " + snap_st.to_string();
                out_report.rounds.push_back(std::move(rrep));
                out_report.rounds_completed = out_report.rounds.size();
                return snap_st;
            }
            rrep.injected_faults = std::move(snap_rep.injected_faults);

            // Inject round-specific WAL crash fault onto the captured crash image.
            if (config.inject_wal_faults) {
                const auto crash_wal = crash_dir / kWalFilename;
                const WalFaultType wtype = wal_fault_cycle[round % wal_fault_cycle.size()];

                // Build an uncommitted in-flight TxnWalBatch whose keys MUST NEVER leak.
                TxnWalBatch inflight;
                inflight.txn_id = 700000ULL + round;
                inflight.commit_sequence = db->published_sequence() + 1000ULL + round;
                for (uint64_t j = 0; j < 3; ++j) {
                    WriteBatchOp op;
                    op.series_id = 950000ULL + round;
                    op.timestamp = 500ULL + j;
                    op.entry_type = EntryType::Put;
                    op.value = "INFLIGHT_TORN_TXN_MUST_NOT_LEAK_" + std::to_string(j);
                    inflight.ops.push_back(std::move(op));
                    uncommitted_sentinels.push_back(UserKey{op.series_id, op.timestamp});
                }

                // For in-place record faults, append the in-flight record first, then corrupt it,
                // simulating power cut while writing that in-flight record (all prior synced
                // commits remain intact and must recover 100%).
                const bool tail_append_fault =
                    (wtype == WalFaultType::ZeroFillTail ||
                     wtype == WalFaultType::PhantomGarbageTail ||
                     wtype == WalFaultType::TornMultiRecordTail);

                if (!tail_append_fault) {
                    const auto encoded_batch = encode_txn_wal_batch(inflight);
                    const auto framed_rec =
                        build_framed_wal_record(WalRecordType::Batch, encoded_batch);
                    Status app_st = FaultInjector::append_bytes(crash_wal, framed_rec, nullptr);
                    if (!app_st.ok()) {
                        rrep.failure_detail = "Failed staging in-flight WAL record: " +
                                              app_st.to_string();
                        out_report.rounds.push_back(std::move(rrep));
                        out_report.rounds_completed = out_report.rounds.size();
                        return app_st;
                    }
                }

                FaultInjectionRecord wfrec;
                Status wfst = FaultInjector::inject_wal_fault(
                    crash_wal, wtype, rng, &wfrec, std::nullopt, &inflight);
                if (!wfst.ok()) {
                    rrep.failure_detail = "inject_wal_fault failed: " + wfst.to_string();
                    out_report.rounds.push_back(std::move(rrep));
                    out_report.rounds_completed = out_report.rounds.size();
                    return wfst;
                }
                rrep.injected_faults.push_back(std::move(wfrec));
            }

            // live_uncommitted rolls back and db closes on the old live_dir (already cloned!).
        }

        ++out_report.total_crashes_simulated;
        out_report.total_faults_injected += static_cast<uint64_t>(rrep.injected_faults.size());

        // --- Phase B: Automated Disaster Recovery & Log Replay ---
        if (config.use_disaster_recovery) {
            DisasterRecoveryOptions dropts;
            dropts.clean_orphan_temp_files = true;
            dropts.repair_wal = true;
            dropts.sstable_policy = SstableRecoveryPolicy::SalvageAndQuarantine;
            dropts.merge_wal_into_salvaged_sstables = true;
            dropts.quarantine_corrupted_vectors = true;
            dropts.verify_reopen = true;
            dropts.compaction_strategy = CompactionStrategy::Levelled;
            dropts.use_custom_reopen_options = true;
            dropts.reopen_options = make_db_options(crash_dir);

            DisasterRecoveryReport dr_rep;
            Status dr_st = DisasterRecoveryManager::recover_database(crash_dir, dropts, dr_rep);
            if (!dr_st.ok() || !dr_rep.recovered) {
                rrep.failure_detail = "DisasterRecoveryManager failed: " + dr_st.to_string() +
                                      " (" + dr_rep.summary_message + ")";
                out_report.rounds.push_back(std::move(rrep));
                out_report.rounds_completed = out_report.rounds.size();
                return dr_st.ok() ? Status::Corruption(rrep.failure_detail) : dr_st;
            }
            rrep.wal_truncated_bytes = dr_rep.wal_truncated_bytes;
            rrep.sstables_salvaged = dr_rep.sstables_salvaged;
            rrep.sstables_quarantined = dr_rep.sstables_quarantined;
            rrep.orphan_temps_cleaned = dr_rep.orphan_temps_removed;

            if (dr_rep.wal_repaired) ++out_report.total_wal_repairs;
            out_report.total_sstables_salvaged += dr_rep.sstables_salvaged;
            out_report.total_sstables_quarantined += dr_rep.sstables_quarantined;
            out_report.total_orphan_temps_cleaned += dr_rep.orphan_temps_removed;
        }

        // --- Phase C: Reopen Recovered DB & Exhaustive Oracle Verification ---
        {
            auto rec_opts = make_db_options(crash_dir);
            rec_opts.flush_on_close = true;
            auto rec_res = VortexDB::open(rec_opts);
            if (!rec_res.ok()) {
                rrep.failure_detail =
                    "Recovered VortexDB::open() failed: " + rec_res.status().to_string();
                out_report.rounds.push_back(std::move(rrep));
                out_report.rounds_completed = out_report.rounds.size();
                return rec_res.status();
            }
            auto rdb = std::move(rec_res.value());

            rrep.recovered_sequence = rdb->published_sequence();
            if (rrep.recovered_sequence < prev_recovered_seq) {
                rrep.failure_detail = "Published sequence regressed after crash recovery (" +
                                      std::to_string(rrep.recovered_sequence) + " < " +
                                      std::to_string(prev_recovered_seq) + ")";
            }
            prev_recovered_seq = rrep.recovered_sequence;

            // 1. Point-verify every live key in oracle
            for (const auto& [k, expected_val] : oracle_live) {
                auto gres = rdb->get(k.series_id, k.timestamp);
                ++rrep.oracle_keys_verified;
                ++out_report.total_oracle_checks;
                if (!gres.ok() || gres.value() != expected_val) {
                    ++rrep.value_mismatches;
                    ++out_report.total_mismatches;
                    if (rrep.failure_detail.empty()) {
                        rrep.failure_detail =
                            "Live key mismatch (" + std::to_string(k.series_id) + "," +
                            std::to_string(k.timestamp) + "): status=" +
                            gres.status().to_string();
                    }
                }
            }

            // 2. Verify every deleted key remains deleted
            for (const auto& k : oracle_deleted) {
                auto gres = rdb->get(k.series_id, k.timestamp);
                ++rrep.deleted_keys_verified;
                ++out_report.total_oracle_checks;
                if (gres.code() != StatusCode::NotFound) {
                    ++rrep.value_mismatches;
                    ++out_report.total_mismatches;
                    if (rrep.failure_detail.empty()) {
                        rrep.failure_detail =
                            "Deleted key resurrected (" + std::to_string(k.series_id) + "," +
                            std::to_string(k.timestamp) + ")";
                    }
                }
            }

            // 3. Verify zero uncommitted / rolled-back / torn-tail sentinel keys leaked
            for (const auto& sk : uncommitted_sentinels) {
                if (oracle_live.find(sk) != oracle_live.end()) {
                    continue;
                }
                auto gres = rdb->get(sk.series_id, sk.timestamp);
                ++out_report.total_oracle_checks;
                if (gres.code() != StatusCode::NotFound) {
                    ++rrep.uncommitted_leaks;
                    ++out_report.total_uncommitted_leaks;
                    if (rrep.failure_detail.empty()) {
                        rrep.failure_detail =
                            "Uncommitted/torn key leaked after crash (" +
                            std::to_string(sk.series_id) + "," +
                            std::to_string(sk.timestamp) + ")";
                    }
                }
            }

            // 4. Full range scan parity against oracle_live
            auto scan_res = rdb->scan().execute();
            if (!scan_res.ok()) {
                ++rrep.value_mismatches;
                ++out_report.total_mismatches;
                if (rrep.failure_detail.empty()) {
                    rrep.failure_detail = "Full scan failed: " + scan_res.status().to_string();
                }
            } else {
                const auto& rows = scan_res.value();
                if (rows.size() != oracle_live.size()) {
                    ++rrep.value_mismatches;
                    ++out_report.total_mismatches;
                    if (rrep.failure_detail.empty()) {
                        rrep.failure_detail = "Scan row count mismatch: got " +
                                              std::to_string(rows.size()) + " vs oracle " +
                                              std::to_string(oracle_live.size());
                    }
                } else {
                    auto oit = oracle_live.begin();
                    for (const auto& row : rows) {
                        const UserKey rk{row.series_id, row.timestamp};
                        if (rk != oit->first || row.value != oit->second) {
                            ++rrep.value_mismatches;
                            ++out_report.total_mismatches;
                            if (rrep.failure_detail.empty()) {
                                rrep.failure_detail = "Scan content diverged from oracle";
                            }
                            break;
                        }
                        ++oit;
                    }
                }
            }

            // 5. Verify LSM invariants on recovered DB
            std::string inv_err;
            if (rdb->compaction_engine() != nullptr &&
                !rdb->compaction_engine()->verify_level_invariants(&inv_err)) {
                ++rrep.value_mismatches;
                ++out_report.total_mismatches;
                if (rrep.failure_detail.empty()) {
                    rrep.failure_detail = "LSM level invariants violated: " + inv_err;
                }
            }

            Status close_st = rdb->close();
            if (!close_st.ok() && rrep.failure_detail.empty()) {
                rrep.failure_detail = "Recovered DB close failed: " + close_st.to_string();
            }
        }

        rrep.passed = rrep.failure_detail.empty() &&
                      rrep.value_mismatches == 0 &&
                      rrep.uncommitted_leaks == 0;
        if (rrep.passed) {
            ++out_report.rounds_passed;
        }
        out_report.total_ops_committed += rrep.committed_ops;

        // Clean up previous generation directory to keep disk footprint tiny.
        if (rrep.passed || !config.keep_artifacts_on_failure) {
            std::error_code rm_ec;
            std::filesystem::remove_all(current_dir, rm_ec);
        }

        out_report.rounds.push_back(std::move(rrep));
        if (!out_report.rounds.back().passed) {
            break;
        }

        // Promote recovered crash_dir as the live DB for the next round!
        current_dir = crash_dir;
    }

    // Final cleanup if everything passed.
    if (out_report.all_passed() || !config.keep_artifacts_on_failure) {
        std::error_code rm_ec;
        std::filesystem::remove_all(config.work_dir, rm_ec);
    }

    out_report.rounds_completed = out_report.rounds.size();
    const auto end_tp = SteadyClock::now();
    out_report.duration_ms =
        std::chrono::duration<double, std::milli>(end_tp - start_tp).count();

    return out_report.all_passed()
               ? Status::OK()
               : Status::Corruption("ChaosFuzzer detected verification failure");
}

std::string format_chaos_report(const ChaosFuzzReport& report) {
    std::ostringstream oss;
    oss << "=== VortexDB Chaos Fuzzer Report ===\n";
    oss << "Seed                : 0x" << std::hex << report.seed << std::dec << "\n";
    oss << "Result              : " << (report.all_passed() ? "ALL PASSED" : "FAILED") << "\n";
    oss << "Rounds Passed       : " << report.rounds_passed << "/" << report.rounds_completed << "\n";
    oss << "Committed Ops       : " << report.total_ops_committed << "\n";
    oss << "Crashes Simulated   : " << report.total_crashes_simulated << "\n";
    oss << "Faults Injected     : " << report.total_faults_injected << "\n";
    oss << "WAL Repairs         : " << report.total_wal_repairs << "\n";
    oss << "SSTables Salvaged   : " << report.total_sstables_salvaged << "\n";
    oss << "SSTables Quarantined: " << report.total_sstables_quarantined << "\n";
    oss << "Orphan .tmp Cleaned : " << report.total_orphan_temps_cleaned << "\n";
    oss << "Oracle Checks       : " << report.total_oracle_checks << "\n";
    oss << "Mismatches / Leaks  : " << report.total_mismatches << " / "
        << report.total_uncommitted_leaks << "\n";
    oss << "Duration            : " << std::fixed << std::setprecision(2)
        << report.duration_ms << " ms\n";
    return oss.str();
}

} // namespace vortex
