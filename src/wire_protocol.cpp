#include "vortex/wire_protocol.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>

namespace vortex {

namespace {

using SteadyClock = std::chrono::steady_clock;

void put_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void put_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void put_le64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

uint16_t get_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t get_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t get_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    }
    return v;
}

bool is_valid_message_type(uint8_t raw) noexcept {
    return raw >= static_cast<uint8_t>(VwpMessageType::Request) &&
           raw <= static_cast<uint8_t>(VwpMessageType::Heartbeat);
}

bool is_valid_compression(uint8_t raw) noexcept {
    return raw <= static_cast<uint8_t>(VwpCompression::GorillaTimeSeries);
}

bool is_valid_status_code(uint8_t raw) noexcept {
    return raw <= static_cast<uint8_t>(StatusCode::TimedOut);
}

void append_lz_ext_length(std::vector<uint8_t>& out, size_t len) {
    while (len >= 255) {
        out.push_back(255u);
        len -= 255;
    }
    out.push_back(static_cast<uint8_t>(len));
}

Timestamp current_unix_nanos() noexcept {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    return ns > 0 ? static_cast<Timestamp>(ns) : 0;
}

} // namespace

// ============================================================================
// Enum Name Helpers
// ============================================================================

const char* vwp_message_type_name(VwpMessageType type) noexcept {
    switch (type) {
        case VwpMessageType::Request: return "Request";
        case VwpMessageType::Response: return "Response";
        case VwpMessageType::Error: return "Error";
        case VwpMessageType::StreamChunk: return "StreamChunk";
        case VwpMessageType::StreamEnd: return "StreamEnd";
        case VwpMessageType::Heartbeat: return "Heartbeat";
        default: return "Unknown";
    }
}

const char* vwp_compression_name(VwpCompression codec) noexcept {
    switch (codec) {
        case VwpCompression::None: return "None";
        case VwpCompression::Lz77: return "Lz77";
        case VwpCompression::GorillaTimeSeries: return "GorillaTimeSeries";
        default: return "Unknown";
    }
}

const char* vwp_opcode_name(VwpOpcode opcode) noexcept {
    switch (opcode) {
        case VwpOpcode::Ping: return "Ping";
        case VwpOpcode::Handshake: return "Handshake";
        case VwpOpcode::Stats: return "Stats";
        case VwpOpcode::Put: return "Put";
        case VwpOpcode::Get: return "Get";
        case VwpOpcode::Delete: return "Delete";
        case VwpOpcode::BatchWrite: return "BatchWrite";
        case VwpOpcode::Scan: return "Scan";
        case VwpOpcode::Rollup: return "Rollup";
        case VwpOpcode::TelemetryIngest: return "TelemetryIngest";
        case VwpOpcode::VectorSearch: return "VectorSearch";
        case VwpOpcode::TxnBegin: return "TxnBegin";
        case VwpOpcode::TxnCommit: return "TxnCommit";
        case VwpOpcode::TxnRollback: return "TxnRollback";
        case VwpOpcode::Error: return "Error";
        default: return "CustomOrUnknown";
    }
}

// ============================================================================
// Fixed 32-Byte Header Codec & CRC32-C Checksum
// ============================================================================

void encode_vwp_header(const VwpFrameHeader& header, uint8_t out[VWP_HEADER_SIZE]) noexcept {
    out[0] = VWP_MAGIC[0];
    out[1] = VWP_MAGIC[1];
    out[2] = VWP_MAGIC[2];
    out[3] = VWP_MAGIC[3];
    out[4] = header.version;
    out[5] = static_cast<uint8_t>(header.message_type);
    put_le16(out + 6, static_cast<uint16_t>(header.opcode));
    put_le16(out + 8, header.flags);
    out[10] = static_cast<uint8_t>(header.compression);
    out[11] = static_cast<uint8_t>(header.status_code);
    put_le64(out + 12, header.request_id);
    put_le32(out + 20, header.payload_length);
    put_le32(out + 24, header.raw_length);
    put_le32(out + 28, header.checksum);
}

Status decode_vwp_header(std::span<const uint8_t> bytes,
                         VwpFrameHeader& out_header,
                         uint32_t max_payload_bytes) {
    out_header = VwpFrameHeader{};
    if (bytes.size() < VWP_HEADER_SIZE) {
        return Status(StatusCode::EndOfIteration, "Incomplete VWP 32-byte header");
    }

    const uint8_t* p = bytes.data();
    if (std::memcmp(p, VWP_MAGIC, sizeof(VWP_MAGIC)) != 0) {
        return Status::Corruption("Invalid VWP magic bytes");
    }

    const uint8_t version = p[4];
    if (version != VWP_PROTOCOL_VERSION) {
        return Status::Corruption("Unsupported VWP protocol version: " + std::to_string(version));
    }

    const uint8_t raw_msg_type = p[5];
    if (!is_valid_message_type(raw_msg_type)) {
        return Status::Corruption("Invalid VWP message_type");
    }

    const uint8_t raw_comp = p[10];
    if (!is_valid_compression(raw_comp)) {
        return Status::Corruption("Invalid VWP compression codec");
    }

    const uint8_t raw_status = p[11];
    if (!is_valid_status_code(raw_status)) {
        return Status::Corruption("Invalid VWP status_code");
    }

    out_header.version = version;
    out_header.message_type = static_cast<VwpMessageType>(raw_msg_type);
    out_header.opcode = static_cast<VwpOpcode>(get_le16(p + 6));
    out_header.flags = get_le16(p + 8);
    out_header.compression = static_cast<VwpCompression>(raw_comp);
    out_header.status_code = static_cast<StatusCode>(raw_status);
    out_header.request_id = get_le64(p + 12);
    out_header.payload_length = get_le32(p + 20);
    out_header.raw_length = get_le32(p + 24);
    out_header.checksum = get_le32(p + 28);

    if (out_header.payload_length > max_payload_bytes) {
        return Status::Corruption("VWP payload_length exceeds max_payload_bytes limit");
    }
    if (out_header.raw_length > max_payload_bytes) {
        return Status::Corruption("VWP raw_length exceeds max_payload_bytes limit");
    }
    if ((out_header.flags & VwpFlags::Compressed) != 0 &&
        out_header.compression == VwpCompression::None) {
        return Status::Corruption("VWP Compressed flag set with compression=None");
    }
    if ((out_header.flags & VwpFlags::Compressed) == 0 &&
        out_header.raw_length != 0 &&
        out_header.raw_length != out_header.payload_length) {
        return Status::Corruption("VWP uncompressed frame raw_length != payload_length");
    }

    return Status::OK();
}

uint32_t compute_vwp_frame_checksum(const uint8_t header_bytes[VWP_HEADER_SIZE],
                                    std::span<const uint8_t> wire_payload) noexcept {
    uint32_t crc = CRC32C::calculate(header_bytes, VWP_HEADER_SIZE - 4, 0);
    if (!wire_payload.empty()) {
        crc = CRC32C::calculate(wire_payload.data(), wire_payload.size(), crc);
    }
    return CRC32C::mask(crc);
}

// ============================================================================
// Zero-Copy Buffer Reader & Writer
// ============================================================================

Status VwpBufferReader::read_u8(uint8_t& out) noexcept {
    if (remaining() < 1) {
        return Status::Corruption("VWP buffer underflow reading uint8");
    }
    out = buffer_[offset_++];
    return Status::OK();
}

Status VwpBufferReader::read_bool(bool& out) noexcept {
    uint8_t b = 0;
    Status st = read_u8(b);
    if (!st.ok()) return st;
    if (b > 1) {
        return Status::Corruption("VWP invalid boolean byte");
    }
    out = (b != 0);
    return Status::OK();
}

Status VwpBufferReader::read_u16(uint16_t& out) noexcept {
    if (remaining() < 2) {
        return Status::Corruption("VWP buffer underflow reading uint16");
    }
    out = get_le16(buffer_.data() + offset_);
    offset_ += 2;
    return Status::OK();
}

Status VwpBufferReader::read_u32(uint32_t& out) noexcept {
    if (remaining() < 4) {
        return Status::Corruption("VWP buffer underflow reading uint32");
    }
    out = get_le32(buffer_.data() + offset_);
    offset_ += 4;
    return Status::OK();
}

Status VwpBufferReader::read_u64(uint64_t& out) noexcept {
    if (remaining() < 8) {
        return Status::Corruption("VWP buffer underflow reading uint64");
    }
    out = get_le64(buffer_.data() + offset_);
    offset_ += 8;
    return Status::OK();
}

Status VwpBufferReader::read_i64(int64_t& out) noexcept {
    uint64_t u = 0;
    Status st = read_u64(u);
    if (!st.ok()) return st;
    out = static_cast<int64_t>(u);
    return Status::OK();
}

Status VwpBufferReader::read_f32(float& out) noexcept {
    uint32_t bits = 0;
    Status st = read_u32(bits);
    if (!st.ok()) return st;
    out = std::bit_cast<float>(bits);
    return Status::OK();
}

Status VwpBufferReader::read_f64(double& out) noexcept {
    uint64_t bits = 0;
    Status st = read_u64(bits);
    if (!st.ok()) return st;
    out = std::bit_cast<double>(bits);
    return Status::OK();
}

Status VwpBufferReader::read_string_view(std::string_view& out) noexcept {
    uint32_t len = 0;
    Status st = read_u32(len);
    if (!st.ok()) return st;
    if (remaining() < len) {
        return Status::Corruption("VWP buffer underflow reading string slice");
    }
    out = std::string_view(reinterpret_cast<const char*>(buffer_.data() + offset_), len);
    offset_ += len;
    return Status::OK();
}

Status VwpBufferReader::read_string(std::string& out) {
    std::string_view sv;
    Status st = read_string_view(sv);
    if (!st.ok()) return st;
    out.assign(sv.data(), sv.size());
    return Status::OK();
}

Status VwpBufferReader::read_bytes_view(std::span<const uint8_t>& out) noexcept {
    uint32_t len = 0;
    Status st = read_u32(len);
    if (!st.ok()) return st;
    if (remaining() < len) {
        return Status::Corruption("VWP buffer underflow reading byte span");
    }
    out = buffer_.subspan(offset_, len);
    offset_ += len;
    return Status::OK();
}

Status VwpBufferReader::read_float_vector(std::vector<float>& out, uint32_t max_dims) {
    out.clear();
    uint32_t count = 0;
    Status st = read_u32(count);
    if (!st.ok()) return st;
    if (count > max_dims) {
        return Status::Corruption("VWP float vector dimension exceeds max_dims");
    }
    if (remaining() < static_cast<size_t>(count) * 4) {
        return Status::Corruption("VWP buffer underflow reading float vector");
    }
    out.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        out[i] = std::bit_cast<float>(get_le32(buffer_.data() + offset_));
        offset_ += 4;
    }
    return Status::OK();
}

Status VwpBufferReader::expect_eof() const {
    if (!eof()) {
        return Status::Corruption("VWP payload has unexpected trailing bytes");
    }
    return Status::OK();
}

void VwpBufferWriter::write_u8(uint8_t v) {
    target_.push_back(v);
}

void VwpBufferWriter::write_bool(bool v) {
    target_.push_back(v ? 1u : 0u);
}

void VwpBufferWriter::write_u16(uint16_t v) {
    uint8_t tmp[2];
    put_le16(tmp, v);
    target_.insert(target_.end(), tmp, tmp + 2);
}

void VwpBufferWriter::write_u32(uint32_t v) {
    uint8_t tmp[4];
    put_le32(tmp, v);
    target_.insert(target_.end(), tmp, tmp + 4);
}

void VwpBufferWriter::write_u64(uint64_t v) {
    uint8_t tmp[8];
    put_le64(tmp, v);
    target_.insert(target_.end(), tmp, tmp + 8);
}

void VwpBufferWriter::write_i64(int64_t v) {
    write_u64(static_cast<uint64_t>(v));
}

void VwpBufferWriter::write_f32(float v) {
    write_u32(std::bit_cast<uint32_t>(v));
}

void VwpBufferWriter::write_f64(double v) {
    write_u64(std::bit_cast<uint64_t>(v));
}

void VwpBufferWriter::write_string(std::string_view sv) {
    write_u32(static_cast<uint32_t>(sv.size()));
    if (!sv.empty()) {
        const auto* raw = reinterpret_cast<const uint8_t*>(sv.data());
        target_.insert(target_.end(), raw, raw + sv.size());
    }
}

void VwpBufferWriter::write_bytes(std::span<const uint8_t> bytes) {
    write_u32(static_cast<uint32_t>(bytes.size()));
    if (!bytes.empty()) {
        target_.insert(target_.end(), bytes.begin(), bytes.end());
    }
}

void VwpBufferWriter::write_float_span(std::span<const float> values) {
    write_u32(static_cast<uint32_t>(values.size()));
    const size_t start = target_.size();
    target_.resize(start + values.size() * 4);
    uint8_t* dst = target_.data() + start;
    for (float f : values) {
        put_le32(dst, std::bit_cast<uint32_t>(f));
        dst += 4;
    }
}

// ============================================================================
// Built-In Zero-Dependency Payload Compression (LZ77 Block + Gorilla TS)
// ============================================================================

Status vwp_compress_lz77(std::span<const uint8_t> raw, std::vector<uint8_t>& out_compressed) {
    out_compressed.clear();
    if (raw.empty()) {
        return Status::OK();
    }

    constexpr size_t kMinMatch = 4;
    constexpr size_t kLastLiterals = 5;
    constexpr size_t kMfLimit = 12;
    constexpr size_t kHashSize = 4096;
    constexpr uint32_t kNoEntry = std::numeric_limits<uint32_t>::max();

    const uint8_t* src = raw.data();
    const size_t n = raw.size();
    out_compressed.reserve(n / 2 + 16);

    auto emit_last_literals = [&](size_t anchor) {
        const size_t lit_len = n - anchor;
        const uint8_t lit_nibble = static_cast<uint8_t>(std::min<size_t>(lit_len, 15));
        out_compressed.push_back(static_cast<uint8_t>(lit_nibble << 4));
        if (lit_len >= 15) {
            append_lz_ext_length(out_compressed, lit_len - 15);
        }
        out_compressed.insert(out_compressed.end(), src + anchor, src + n);
    };

    if (n < kMfLimit) {
        emit_last_literals(0);
        return Status::OK();
    }

    std::vector<uint32_t> hash_table(kHashSize, kNoEntry);
    const size_t mf_limit = n - kMfLimit;
    const size_t match_limit = n - kLastLiterals;

    auto hash4 = [src](size_t pos) noexcept -> size_t {
        const uint32_t v = get_le32(src + pos);
        return static_cast<size_t>(((v * 2654435761u) >> 20) & (kHashSize - 1));
    };

    size_t anchor = 0;
    size_t ip = 0;
    hash_table[hash4(0)] = 0;
    ip = 1;

    while (ip <= mf_limit) {
        const size_t h = hash4(ip);
        const uint32_t ref = hash_table[h];
        hash_table[h] = static_cast<uint32_t>(ip);

        if (ref == kNoEntry || ip <= ref || (ip - ref) > 65535u ||
            get_le32(src + ref) != get_le32(src + ip)) {
            ++ip;
            continue;
        }

        // Extend match forward within match_limit.
        size_t match_len = kMinMatch;
        while (ip + match_len < match_limit && src[ref + match_len] == src[ip + match_len]) {
            ++match_len;
        }

        const size_t lit_len = ip - anchor;
        const size_t ml_extra = match_len - kMinMatch;
        const uint8_t token = static_cast<uint8_t>(
            (std::min<size_t>(lit_len, 15) << 4) | std::min<size_t>(ml_extra, 15));

        out_compressed.push_back(token);
        if (lit_len >= 15) {
            append_lz_ext_length(out_compressed, lit_len - 15);
        }
        if (lit_len > 0) {
            out_compressed.insert(out_compressed.end(), src + anchor, src + ip);
        }

        uint8_t off_bytes[2];
        put_le16(off_bytes, static_cast<uint16_t>(ip - ref));
        out_compressed.push_back(off_bytes[0]);
        out_compressed.push_back(off_bytes[1]);

        if (ml_extra >= 15) {
            append_lz_ext_length(out_compressed, ml_extra - 15);
        }

        ip += match_len;
        anchor = ip;

        if (ip <= mf_limit) {
            hash_table[hash4(ip - 2)] = static_cast<uint32_t>(ip - 2);
        }
    }

    emit_last_literals(anchor);
    return Status::OK();
}

Status vwp_decompress_lz77(std::span<const uint8_t> compressed,
                           uint32_t expected_raw_length,
                           std::vector<uint8_t>& out_raw,
                           uint32_t max_raw_bytes) {
    out_raw.clear();

    if (expected_raw_length > max_raw_bytes) {
        return Status::Corruption("LZ77 expected_raw_length exceeds max_raw_bytes limit");
    }
    if (expected_raw_length == 0) {
        if (!compressed.empty()) {
            return Status::Corruption("LZ77 non-empty stream for zero expected_raw_length");
        }
        return Status::OK();
    }
    if (compressed.empty()) {
        return Status::Corruption("LZ77 empty compressed stream for non-zero raw_length");
    }

    out_raw.reserve(expected_raw_length);
    const uint8_t* ptr = compressed.data();
    const uint8_t* end = ptr + compressed.size();

    while (ptr < end) {
        const uint8_t token = *ptr++;
        size_t lit_len = static_cast<size_t>(token >> 4);
        if (lit_len == 15) {
            while (true) {
                if (ptr >= end) {
                    out_raw.clear();
                    return Status::Corruption("LZ77 truncated literal length extension");
                }
                const uint8_t b = *ptr++;
                lit_len += b;
                if (out_raw.size() + lit_len > expected_raw_length) {
                    out_raw.clear();
                    return Status::Corruption("LZ77 literal length exceeds expected_raw_length");
                }
                if (b < 255) {
                    break;
                }
            }
        }

        if (static_cast<size_t>(end - ptr) < lit_len ||
            out_raw.size() + lit_len > expected_raw_length) {
            out_raw.clear();
            return Status::Corruption("LZ77 literal payload out of bounds");
        }
        if (lit_len > 0) {
            out_raw.insert(out_raw.end(), ptr, ptr + lit_len);
            ptr += lit_len;
        }

        // Last sequence terminates directly after literals (no offset/match).
        if (ptr == end) {
            if ((token & 0x0Fu) != 0) {
                out_raw.clear();
                return Status::Corruption("LZ77 truncated final match sequence");
            }
            break;
        }

        if (static_cast<size_t>(end - ptr) < 2) {
            out_raw.clear();
            return Status::Corruption("LZ77 truncated match offset");
        }
        const uint16_t offset = get_le16(ptr);
        ptr += 2;
        if (offset == 0 || offset > out_raw.size()) {
            out_raw.clear();
            return Status::Corruption("LZ77 invalid match back-reference offset");
        }

        size_t match_len = static_cast<size_t>(token & 0x0Fu) + 4;
        if ((token & 0x0Fu) == 15) {
            while (true) {
                if (ptr >= end) {
                    out_raw.clear();
                    return Status::Corruption("LZ77 truncated match length extension");
                }
                const uint8_t b = *ptr++;
                match_len += b;
                if (out_raw.size() + match_len > expected_raw_length) {
                    out_raw.clear();
                    return Status::Corruption("LZ77 match length exceeds expected_raw_length");
                }
                if (b < 255) {
                    break;
                }
            }
        }

        if (out_raw.size() + match_len > expected_raw_length) {
            out_raw.clear();
            return Status::Corruption("LZ77 match expansion exceeds expected_raw_length");
        }

        // Byte-by-byte copy handles overlapping RLE matches (e.g. offset == 1) safely.
        const size_t dst_start = out_raw.size();
        out_raw.resize(dst_start + match_len);
        for (size_t i = 0; i < match_len; ++i) {
            out_raw[dst_start + i] = out_raw[dst_start + i - offset];
        }
    }

    if (out_raw.size() != expected_raw_length) {
        out_raw.clear();
        return Status::Corruption("LZ77 decoded size mismatch against header raw_length");
    }
    return Status::OK();
}

Status vwp_compress_gorilla_points(std::span<const DataPoint> points,
                                   std::vector<uint8_t>& out_compressed) {
    out_compressed.clear();
    VwpBufferWriter w(out_compressed);
    w.write_u32(static_cast<uint32_t>(points.size()));

    if (points.empty()) {
        w.write_u32(0);
        w.write_u32(0);
        return Status::OK();
    }

    std::vector<int64_t> timestamps;
    std::vector<double> values;
    timestamps.reserve(points.size());
    values.reserve(points.size());
    for (const auto& pt : points) {
        timestamps.push_back(static_cast<int64_t>(pt.timestamp));
        values.push_back(pt.value);
    }

    const auto enc_ts = GorillaTimestampEncoder::encode_all(timestamps);
    const auto enc_vals = GorillaValueEncoder::encode_all(values);

    w.write_bytes(enc_ts);
    w.write_bytes(enc_vals);
    return Status::OK();
}

Status vwp_decompress_gorilla_points(std::span<const uint8_t> compressed,
                                     std::vector<DataPoint>& out_points,
                                     uint32_t max_points) {
    out_points.clear();
    VwpBufferReader r(compressed);

    uint32_t count = 0;
    Status st = r.read_u32(count);
    if (!st.ok()) return st;
    if (count > max_points) {
        return Status::Corruption("Gorilla wire point count exceeds max_points");
    }

    std::span<const uint8_t> enc_ts;
    std::span<const uint8_t> enc_vals;
    st = r.read_bytes_view(enc_ts);
    if (!st.ok()) return st;
    st = r.read_bytes_view(enc_vals);
    if (!st.ok()) return st;
    st = r.expect_eof();
    if (!st.ok()) return st;

    if (count == 0) {
        return Status::OK();
    }

    std::vector<int64_t> timestamps;
    std::vector<double> values;
    st = GorillaTimestampDecoder::decode_all(enc_ts, timestamps);
    if (!st.ok()) return st;
    st = GorillaValueDecoder::decode_all(enc_vals, values);
    if (!st.ok()) return st;

    if (timestamps.size() != count || values.size() != count) {
        return Status::Corruption("Gorilla wire stream count mismatch");
    }

    out_points.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        out_points[i].timestamp = static_cast<Timestamp>(timestamps[i]);
        out_points[i].value = values[i];
    }
    return Status::OK();
}

// ============================================================================
// Frame Encoding, Zero-Copy Viewing & Incremental Stream Decoding
// ============================================================================

Status encode_vwp_frame(VwpMessageType message_type,
                        VwpOpcode opcode,
                        uint64_t request_id,
                        StatusCode status_code,
                        std::span<const uint8_t> raw_payload,
                        std::vector<uint8_t>& out_frame,
                        const VwpEncodeOptions& options,
                        bool append) {
    if (!append) {
        out_frame.clear();
    }
    if (raw_payload.size() > options.max_payload_bytes) {
        return Status::InvalidArgument("VWP raw payload exceeds max_payload_bytes");
    }

    VwpFrameHeader hdr;
    hdr.version = VWP_PROTOCOL_VERSION;
    hdr.message_type = message_type;
    hdr.opcode = opcode;
    hdr.flags = options.extra_flags;
    if (options.enable_checksum) {
        hdr.flags = static_cast<uint16_t>(hdr.flags | VwpFlags::HasChecksum);
    } else {
        hdr.flags = static_cast<uint16_t>(hdr.flags & ~VwpFlags::HasChecksum);
    }
    hdr.compression = VwpCompression::None;
    hdr.status_code = status_code;
    hdr.request_id = request_id;
    hdr.raw_length = static_cast<uint32_t>(raw_payload.size());

    std::vector<uint8_t> compressed_buf;
    std::span<const uint8_t> wire_payload = raw_payload;

    if (options.compression == VwpCompression::Lz77 &&
        raw_payload.size() >= options.compression_threshold) {
        Status cst = vwp_compress_lz77(raw_payload, compressed_buf);
        if (!cst.ok()) {
            return cst;
        }
        // Automatic incompressible fallback: only transmit compressed if strictly smaller.
        if (compressed_buf.size() < raw_payload.size()) {
            wire_payload = compressed_buf;
            hdr.compression = VwpCompression::Lz77;
            hdr.flags = static_cast<uint16_t>(hdr.flags | VwpFlags::Compressed);
        } else {
            hdr.flags = static_cast<uint16_t>(hdr.flags & ~VwpFlags::Compressed);
        }
    } else if (options.compression == VwpCompression::GorillaTimeSeries) {
        // Payload is already Gorilla-encoded by caller/codec; preserve marker flag.
        hdr.compression = VwpCompression::GorillaTimeSeries;
        hdr.flags = static_cast<uint16_t>(hdr.flags | VwpFlags::Compressed);
    } else {
        hdr.flags = static_cast<uint16_t>(hdr.flags & ~VwpFlags::Compressed);
    }

    if (wire_payload.size() > options.max_payload_bytes) {
        return Status::InvalidArgument("VWP wire payload exceeds max_payload_bytes");
    }
    hdr.payload_length = static_cast<uint32_t>(wire_payload.size());

    uint8_t hdr_bytes[VWP_HEADER_SIZE];
    hdr.checksum = 0;
    encode_vwp_header(hdr, hdr_bytes);
    if (hdr.has_checksum()) {
        hdr.checksum = compute_vwp_frame_checksum(hdr_bytes, wire_payload);
        put_le32(hdr_bytes + 28, hdr.checksum);
    }

    const size_t base = out_frame.size();
    out_frame.resize(base + VWP_HEADER_SIZE + wire_payload.size());
    std::memcpy(out_frame.data() + base, hdr_bytes, VWP_HEADER_SIZE);
    if (!wire_payload.empty()) {
        std::memcpy(out_frame.data() + base + VWP_HEADER_SIZE,
                    wire_payload.data(), wire_payload.size());
    }
    return Status::OK();
}

Status decode_vwp_frame_view(std::span<const uint8_t> wire_bytes,
                             VwpFrameView& out_view,
                             size_t* out_consumed,
                             bool verify_checksum,
                             uint32_t max_payload_bytes) {
    out_view = VwpFrameView{};
    if (out_consumed != nullptr) {
        *out_consumed = 0;
    }

    VwpFrameHeader hdr;
    Status st = decode_vwp_header(wire_bytes, hdr, max_payload_bytes);
    if (!st.ok()) {
        return st;
    }

    const size_t frame_bytes = hdr.total_frame_bytes();
    if (wire_bytes.size() < frame_bytes) {
        return Status(StatusCode::EndOfIteration, "Incomplete VWP frame payload");
    }

    const std::span<const uint8_t> payload_span =
        wire_bytes.subspan(VWP_HEADER_SIZE, hdr.payload_length);

    if (verify_checksum && hdr.has_checksum()) {
        const uint32_t actual = compute_vwp_frame_checksum(wire_bytes.data(), payload_span);
        if (actual != hdr.checksum) {
            return Status::Corruption("VWP frame CRC32-C checksum mismatch");
        }
    }

    out_view.header = hdr;
    out_view.wire_payload = payload_span;
    if (out_consumed != nullptr) {
        *out_consumed = frame_bytes;
    }
    return Status::OK();
}

Status materialize_vwp_frame(const VwpFrameView& view,
                             VwpDecodedFrame& out_frame,
                             uint32_t max_payload_bytes) {
    out_frame.header = view.header;
    out_frame.payload.clear();

    if (view.header.is_compressed() && view.header.compression == VwpCompression::Lz77) {
        return vwp_decompress_lz77(
            view.wire_payload, view.header.raw_length, out_frame.payload, max_payload_bytes);
    }

    out_frame.payload.assign(view.wire_payload.begin(), view.wire_payload.end());
    return Status::OK();
}

// ============================================================================
// VwpStreamDecoder
// ============================================================================

VwpStreamDecoder::VwpStreamDecoder(VwpStreamDecoderOptions options) noexcept
    : options_(options) {}

void VwpStreamDecoder::reset() noexcept {
    buffer_.clear();
    read_pos_ = 0;
    frames_decoded_ = 0;
    bytes_consumed_ = 0;
}

void VwpStreamDecoder::maybe_compact() noexcept {
    if (read_pos_ >= buffer_.size()) {
        buffer_.clear();
        read_pos_ = 0;
        return;
    }
    if (read_pos_ >= 65536 && read_pos_ * 2 >= buffer_.size()) {
        buffer_.erase(buffer_.begin(),
                      buffer_.begin() + static_cast<std::ptrdiff_t>(read_pos_));
        read_pos_ = 0;
    }
}

Status VwpStreamDecoder::append(std::span<const uint8_t> chunk) {
    if (chunk.empty()) {
        return Status::OK();
    }
    const size_t unread = buffered_bytes();
    if (unread + chunk.size() > options_.max_buffer_bytes) {
        return Status::OutOfMemory("VWP stream decoder buffer capacity exceeded");
    }
    if (read_pos_ > 0 && buffer_.size() + chunk.size() > options_.max_buffer_bytes) {
        buffer_.erase(buffer_.begin(),
                      buffer_.begin() + static_cast<std::ptrdiff_t>(read_pos_));
        read_pos_ = 0;
    }
    buffer_.insert(buffer_.end(), chunk.begin(), chunk.end());
    return Status::OK();
}

Status VwpStreamDecoder::next_frame(VwpDecodedFrame& out_frame) {
    const std::span<const uint8_t> avail(buffer_.data() + read_pos_, buffered_bytes());
    VwpFrameView view;
    size_t consumed = 0;
    Status st = decode_vwp_frame_view(
        avail, view, &consumed, options_.verify_checksums, options_.max_payload_bytes);
    if (!st.ok()) {
        return st;
    }

    st = materialize_vwp_frame(view, out_frame, options_.max_payload_bytes);
    if (!st.ok()) {
        return st;
    }

    read_pos_ += consumed;
    ++frames_decoded_;
    bytes_consumed_ += consumed;
    maybe_compact();
    return Status::OK();
}

Status VwpStreamDecoder::drain_views(const std::function<Status(const VwpFrameView&)>& callback) {
    while (buffered_bytes() >= VWP_HEADER_SIZE) {
        const std::span<const uint8_t> avail(buffer_.data() + read_pos_, buffered_bytes());
        VwpFrameView view;
        size_t consumed = 0;
        Status st = decode_vwp_frame_view(
            avail, view, &consumed, options_.verify_checksums, options_.max_payload_bytes);
        if (st.code() == StatusCode::EndOfIteration) {
            return Status::OK();
        }
        if (!st.ok()) {
            return st;
        }

        Status cb_st = callback(view);
        read_pos_ += consumed;
        ++frames_decoded_;
        bytes_consumed_ += consumed;
        maybe_compact();
        if (!cb_st.ok()) {
            return cb_st;
        }
    }
    return Status::OK();
}

// ============================================================================
// Typed RPC Payload Codecs
// ============================================================================

void encode_payload(const VwpPingRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.reserve(16);
    w.write_u64(req.nonce);
    w.write_u64(req.client_timestamp);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpPingRequest& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.nonce);
    if (!st.ok()) return st;
    st = r.read_u64(out.client_timestamp);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpPingResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.reserve(16);
    w.write_u64(resp.nonce);
    w.write_u64(resp.server_timestamp);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpPingResponse& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.nonce);
    if (!st.ok()) return st;
    st = r.read_u64(out.server_timestamp);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpHandshakeRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u8(req.client_protocol_version);
    w.write_u32(req.client_capabilities);
    w.write_string(req.client_name);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpHandshakeRequest& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u8(out.client_protocol_version);
    if (!st.ok()) return st;
    st = r.read_u32(out.client_capabilities);
    if (!st.ok()) return st;
    st = r.read_string(out.client_name);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpHandshakeResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u8(resp.server_protocol_version);
    w.write_u32(resp.negotiated_capabilities);
    w.write_u32(resp.max_payload_bytes);
    w.write_string(resp.server_version);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpHandshakeResponse& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u8(out.server_protocol_version);
    if (!st.ok()) return st;
    st = r.read_u32(out.negotiated_capabilities);
    if (!st.ok()) return st;
    st = r.read_u32(out.max_payload_bytes);
    if (!st.ok()) return st;
    st = r.read_string(out.server_version);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpErrorPayload& err, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u8(static_cast<uint8_t>(err.code));
    w.write_string(err.message);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpErrorPayload& out) {
    VwpBufferReader r(bytes);
    uint8_t raw_code = 0;
    Status st = r.read_u8(raw_code);
    if (!st.ok()) return st;
    if (!is_valid_status_code(raw_code)) {
        return Status::Corruption("Invalid StatusCode in VwpErrorPayload");
    }
    out.code = static_cast<StatusCode>(raw_code);
    st = r.read_string(out.message);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpPutRequestView& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.reserve(29 + req.value.size());
    w.write_u64(req.series_id);
    w.write_u64(req.timestamp);
    w.write_u64(req.txn_id);
    w.write_bool(req.sync_wal);
    w.write_string(req.value);
}

void encode_payload(const VwpPutRequest& req, std::vector<uint8_t>& out) {
    VwpPutRequestView view{req.series_id, req.timestamp, req.txn_id, req.sync_wal, req.value};
    encode_payload(view, out);
}

Status decode_payload_view(std::span<const uint8_t> bytes, VwpPutRequestView& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.series_id);
    if (!st.ok()) return st;
    st = r.read_u64(out.timestamp);
    if (!st.ok()) return st;
    st = r.read_u64(out.txn_id);
    if (!st.ok()) return st;
    st = r.read_bool(out.sync_wal);
    if (!st.ok()) return st;
    st = r.read_string_view(out.value);
    if (!st.ok()) return st;
    return r.expect_eof();
}

Status decode_payload(std::span<const uint8_t> bytes, VwpPutRequest& out) {
    VwpPutRequestView view;
    Status st = decode_payload_view(bytes, view);
    if (!st.ok()) return st;
    out.series_id = view.series_id;
    out.timestamp = view.timestamp;
    out.txn_id = view.txn_id;
    out.sync_wal = view.sync_wal;
    out.value.assign(view.value.data(), view.value.size());
    return Status::OK();
}

void encode_payload(const VwpPutResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u64(resp.commit_sequence);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpPutResponse& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.commit_sequence);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpGetRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.reserve(32);
    w.write_u64(req.series_id);
    w.write_u64(req.timestamp);
    w.write_u64(req.snapshot_sequence);
    w.write_u64(req.txn_id);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpGetRequest& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.series_id);
    if (!st.ok()) return st;
    st = r.read_u64(out.timestamp);
    if (!st.ok()) return st;
    st = r.read_u64(out.snapshot_sequence);
    if (!st.ok()) return st;
    st = r.read_u64(out.txn_id);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpGetResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.reserve(13 + resp.value.size());
    w.write_bool(resp.found);
    w.write_u64(resp.sequence);
    w.write_string(resp.value);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpGetResponse& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_bool(out.found);
    if (!st.ok()) return st;
    st = r.read_u64(out.sequence);
    if (!st.ok()) return st;
    st = r.read_string(out.value);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpDeleteRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.reserve(25);
    w.write_u64(req.series_id);
    w.write_u64(req.timestamp);
    w.write_u64(req.txn_id);
    w.write_bool(req.sync_wal);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpDeleteRequest& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.series_id);
    if (!st.ok()) return st;
    st = r.read_u64(out.timestamp);
    if (!st.ok()) return st;
    st = r.read_u64(out.txn_id);
    if (!st.ok()) return st;
    st = r.read_bool(out.sync_wal);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpBatchWriteRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u64(req.txn_id);
    w.write_bool(req.sync_wal);
    w.write_u32(static_cast<uint32_t>(req.ops.size()));
    for (const auto& op : req.ops) {
        w.write_u8(static_cast<uint8_t>(op.entry_type));
        w.write_u64(op.series_id);
        w.write_u64(op.timestamp);
        w.write_string(op.value);
    }
}

Status decode_payload(std::span<const uint8_t> bytes, VwpBatchWriteRequest& out) {
    out = VwpBatchWriteRequest{};
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.txn_id);
    if (!st.ok()) return st;
    st = r.read_bool(out.sync_wal);
    if (!st.ok()) return st;
    uint32_t count = 0;
    st = r.read_u32(count);
    if (!st.ok()) return st;
    if (static_cast<uint64_t>(count) * 21u > r.remaining()) {
        return Status::Corruption("VwpBatchWriteRequest op_count exceeds payload");
    }
    out.ops.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint8_t raw_type = 0;
        st = r.read_u8(raw_type);
        if (!st.ok()) return st;
        if (raw_type > static_cast<uint8_t>(EntryType::Delete)) {
            return Status::Corruption("Invalid EntryType in VwpBatchWriteRequest");
        }
        WriteBatchOp op;
        op.entry_type = static_cast<EntryType>(raw_type);
        st = r.read_u64(op.series_id);
        if (!st.ok()) return st;
        st = r.read_u64(op.timestamp);
        if (!st.ok()) return st;
        st = r.read_string(op.value);
        if (!st.ok()) return st;
        out.ops.push_back(std::move(op));
    }
    return r.expect_eof();
}

void encode_payload(const VwpBatchWriteResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u32(resp.applied_count);
    w.write_u64(resp.commit_sequence);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpBatchWriteResponse& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u32(out.applied_count);
    if (!st.ok()) return st;
    st = r.read_u64(out.commit_sequence);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpScanRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u64(req.start_key.series_id);
    w.write_u64(req.start_key.timestamp);
    w.write_u64(req.end_key.series_id);
    w.write_u64(req.end_key.timestamp);
    w.write_bool(req.start_inclusive);
    w.write_bool(req.end_inclusive);
    w.write_u32(req.offset);
    w.write_u32(req.limit);
    w.write_u64(req.snapshot_sequence);
    w.write_u64(req.txn_id);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpScanRequest& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.start_key.series_id);
    if (!st.ok()) return st;
    st = r.read_u64(out.start_key.timestamp);
    if (!st.ok()) return st;
    st = r.read_u64(out.end_key.series_id);
    if (!st.ok()) return st;
    st = r.read_u64(out.end_key.timestamp);
    if (!st.ok()) return st;
    st = r.read_bool(out.start_inclusive);
    if (!st.ok()) return st;
    st = r.read_bool(out.end_inclusive);
    if (!st.ok()) return st;
    st = r.read_u32(out.offset);
    if (!st.ok()) return st;
    st = r.read_u32(out.limit);
    if (!st.ok()) return st;
    st = r.read_u64(out.snapshot_sequence);
    if (!st.ok()) return st;
    st = r.read_u64(out.txn_id);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpScanResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_bool(resp.has_more);
    w.write_u32(static_cast<uint32_t>(resp.results.size()));
    for (const auto& item : resp.results) {
        w.write_u64(item.key.series_id);
        w.write_u64(item.key.timestamp);
        w.write_u64(item.sequence);
        w.write_u8(static_cast<uint8_t>(item.entry_type));
        w.write_string(item.value);
    }
}

Status decode_payload(std::span<const uint8_t> bytes, VwpScanResponse& out) {
    out = VwpScanResponse{};
    VwpBufferReader r(bytes);
    Status st = r.read_bool(out.has_more);
    if (!st.ok()) return st;
    uint32_t count = 0;
    st = r.read_u32(count);
    if (!st.ok()) return st;
    if (static_cast<uint64_t>(count) * 29u > r.remaining()) {
        return Status::Corruption("VwpScanResponse result count exceeds payload");
    }
    out.results.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        QueryResult qr;
        st = r.read_u64(qr.key.series_id);
        if (!st.ok()) return st;
        st = r.read_u64(qr.key.timestamp);
        if (!st.ok()) return st;
        st = r.read_u64(qr.sequence);
        if (!st.ok()) return st;
        uint8_t raw_type = 0;
        st = r.read_u8(raw_type);
        if (!st.ok()) return st;
        if (raw_type > static_cast<uint8_t>(EntryType::Delete)) {
            return Status::Corruption("Invalid EntryType in VwpScanResponse");
        }
        qr.entry_type = static_cast<EntryType>(raw_type);
        st = r.read_string(qr.value);
        if (!st.ok()) return st;
        out.results.push_back(std::move(qr));
    }
    return r.expect_eof();
}

void encode_payload(const VwpRollupRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u64(req.series_id);
    w.write_u64(req.start_ts);
    w.write_u64(req.end_ts);
    w.write_u64(req.window_size);
    w.write_u64(req.slide_interval);
    w.write_u64(req.alignment_offset);
    w.write_f64(req.rate_unit_ns);
    w.write_u8(static_cast<uint8_t>(req.rate_mode));
    w.write_u8(static_cast<uint8_t>(req.fill_policy));
    w.write_u8(static_cast<uint8_t>(req.encoding));
    w.write_u64(req.snapshot_sequence);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpRollupRequest& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.series_id);
    if (!st.ok()) return st;
    st = r.read_u64(out.start_ts);
    if (!st.ok()) return st;
    st = r.read_u64(out.end_ts);
    if (!st.ok()) return st;
    st = r.read_u64(out.window_size);
    if (!st.ok()) return st;
    st = r.read_u64(out.slide_interval);
    if (!st.ok()) return st;
    st = r.read_u64(out.alignment_offset);
    if (!st.ok()) return st;
    st = r.read_f64(out.rate_unit_ns);
    if (!st.ok()) return st;
    uint8_t rm = 0, fp = 0, enc = 0;
    st = r.read_u8(rm);
    if (!st.ok()) return st;
    st = r.read_u8(fp);
    if (!st.ok()) return st;
    st = r.read_u8(enc);
    if (!st.ok()) return st;
    if (rm > static_cast<uint8_t>(RateMode::CounterResetAware) ||
        fp > static_cast<uint8_t>(FillPolicy::CarryForward) ||
        enc > static_cast<uint8_t>(ValueEncoding::Custom)) {
        return Status::Corruption("Invalid enum in VwpRollupRequest");
    }
    out.rate_mode = static_cast<RateMode>(rm);
    out.fill_policy = static_cast<FillPolicy>(fp);
    out.encoding = static_cast<ValueEncoding>(enc);
    st = r.read_u64(out.snapshot_sequence);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpRollupResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u32(static_cast<uint32_t>(resp.buckets.size()));
    for (const auto& b : resp.buckets) {
        w.write_u64(b.series_id);
        w.write_u64(b.window_start);
        w.write_u64(b.window_end);
        w.write_u64(b.count);
        w.write_f64(b.sum);
        w.write_f64(b.avg);
        w.write_f64(b.min);
        w.write_f64(b.max);
        w.write_f64(b.rate);
        w.write_u64(b.first_timestamp);
        w.write_u64(b.last_timestamp);
        w.write_f64(b.first_value);
        w.write_f64(b.last_value);
        w.write_bool(b.has_rate);
        w.write_bool(b.is_filled);
    }
}

Status decode_payload(std::span<const uint8_t> bytes, VwpRollupResponse& out) {
    out = VwpRollupResponse{};
    VwpBufferReader r(bytes);
    uint32_t count = 0;
    Status st = r.read_u32(count);
    if (!st.ok()) return st;
    constexpr size_t kBucketWireBytes = 13 * 8 + 2;
    if (static_cast<uint64_t>(count) * kBucketWireBytes > r.remaining()) {
        return Status::Corruption("VwpRollupResponse bucket count exceeds payload");
    }
    out.buckets.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        RollupBucket b;
        st = r.read_u64(b.series_id); if (!st.ok()) return st;
        st = r.read_u64(b.window_start); if (!st.ok()) return st;
        st = r.read_u64(b.window_end); if (!st.ok()) return st;
        st = r.read_u64(b.count); if (!st.ok()) return st;
        st = r.read_f64(b.sum); if (!st.ok()) return st;
        st = r.read_f64(b.avg); if (!st.ok()) return st;
        st = r.read_f64(b.min); if (!st.ok()) return st;
        st = r.read_f64(b.max); if (!st.ok()) return st;
        st = r.read_f64(b.rate); if (!st.ok()) return st;
        st = r.read_u64(b.first_timestamp); if (!st.ok()) return st;
        st = r.read_u64(b.last_timestamp); if (!st.ok()) return st;
        st = r.read_f64(b.first_value); if (!st.ok()) return st;
        st = r.read_f64(b.last_value); if (!st.ok()) return st;
        st = r.read_bool(b.has_rate); if (!st.ok()) return st;
        st = r.read_bool(b.is_filled); if (!st.ok()) return st;
        out.buckets.push_back(b);
    }
    return r.expect_eof();
}

Status encode_payload(const VwpTelemetryIngestRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u64(req.series_id);
    w.write_u64(req.txn_id);
    w.write_bool(req.sync_wal);
    w.write_bool(req.use_gorilla_compression);
    if (req.use_gorilla_compression) {
        std::vector<uint8_t> gorilla_blob;
        Status st = vwp_compress_gorilla_points(req.points, gorilla_blob);
        if (!st.ok()) return st;
        w.write_bytes(gorilla_blob);
    } else {
        w.write_u32(static_cast<uint32_t>(req.points.size()));
        for (const auto& pt : req.points) {
            w.write_u64(pt.timestamp);
            w.write_f64(pt.value);
        }
    }
    return Status::OK();
}

Status decode_payload(std::span<const uint8_t> bytes, VwpTelemetryIngestRequest& out) {
    out = VwpTelemetryIngestRequest{};
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.series_id);
    if (!st.ok()) return st;
    st = r.read_u64(out.txn_id);
    if (!st.ok()) return st;
    st = r.read_bool(out.sync_wal);
    if (!st.ok()) return st;
    st = r.read_bool(out.use_gorilla_compression);
    if (!st.ok()) return st;

    if (out.use_gorilla_compression) {
        std::span<const uint8_t> blob;
        st = r.read_bytes_view(blob);
        if (!st.ok()) return st;
        st = r.expect_eof();
        if (!st.ok()) return st;
        return vwp_decompress_gorilla_points(blob, out.points);
    }

    uint32_t count = 0;
    st = r.read_u32(count);
    if (!st.ok()) return st;
    if (static_cast<uint64_t>(count) * 16u > r.remaining()) {
        return Status::Corruption("VwpTelemetryIngestRequest raw point count exceeds payload");
    }
    out.points.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        st = r.read_u64(out.points[i].timestamp);
        if (!st.ok()) return st;
        st = r.read_f64(out.points[i].value);
        if (!st.ok()) return st;
    }
    return r.expect_eof();
}

void encode_payload(const VwpTelemetryIngestResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u32(resp.ingested_count);
    w.write_u64(resp.commit_sequence);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpTelemetryIngestResponse& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u32(out.ingested_count);
    if (!st.ok()) return st;
    st = r.read_u64(out.commit_sequence);
    if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpVectorSearchRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_float_span(req.query_vector);
    w.write_u32(req.top_k);
    w.write_bool(req.override_metric);
    w.write_u8(static_cast<uint8_t>(req.metric));
    w.write_u32(req.ef_search);
    w.write_u32(req.ivf_nprobe);
    w.write_bool(req.has_time_window);
    w.write_u64(req.time_window.start_ts);
    w.write_u64(req.time_window.end_ts);
    w.write_bool(req.time_window.start_inclusive);
    w.write_bool(req.time_window.end_inclusive);
    w.write_u32(static_cast<uint32_t>(req.series_ids.size()));
    for (uint64_t sid : req.series_ids) {
        w.write_u64(sid);
    }
    w.write_u64(req.required_tag_mask);
    w.write_u64(req.excluded_tag_mask);
    w.write_u8(static_cast<uint8_t>(req.strategy));
    w.write_u8(static_cast<uint8_t>(req.score_mode));
}

Status decode_payload(std::span<const uint8_t> bytes, VwpVectorSearchRequest& out) {
    out = VwpVectorSearchRequest{};
    VwpBufferReader r(bytes);
    Status st = r.read_float_vector(out.query_vector);
    if (!st.ok()) return st;
    st = r.read_u32(out.top_k);
    if (!st.ok()) return st;
    st = r.read_bool(out.override_metric);
    if (!st.ok()) return st;
    uint8_t raw_metric = 0;
    st = r.read_u8(raw_metric);
    if (!st.ok()) return st;
    if (raw_metric > static_cast<uint8_t>(MetricType::DotProduct)) {
        return Status::Corruption("Invalid MetricType in VwpVectorSearchRequest");
    }
    out.metric = static_cast<MetricType>(raw_metric);
    st = r.read_u32(out.ef_search); if (!st.ok()) return st;
    st = r.read_u32(out.ivf_nprobe); if (!st.ok()) return st;
    st = r.read_bool(out.has_time_window); if (!st.ok()) return st;
    st = r.read_u64(out.time_window.start_ts); if (!st.ok()) return st;
    st = r.read_u64(out.time_window.end_ts); if (!st.ok()) return st;
    st = r.read_bool(out.time_window.start_inclusive); if (!st.ok()) return st;
    st = r.read_bool(out.time_window.end_inclusive); if (!st.ok()) return st;
    uint32_t sid_count = 0;
    st = r.read_u32(sid_count); if (!st.ok()) return st;
    if (static_cast<uint64_t>(sid_count) * 8u > r.remaining()) {
        return Status::Corruption("VwpVectorSearchRequest series_ids exceeds payload");
    }
    out.series_ids.resize(sid_count);
    for (uint32_t i = 0; i < sid_count; ++i) {
        st = r.read_u64(out.series_ids[i]);
        if (!st.ok()) return st;
    }
    st = r.read_u64(out.required_tag_mask); if (!st.ok()) return st;
    st = r.read_u64(out.excluded_tag_mask); if (!st.ok()) return st;
    uint8_t raw_strat = 0, raw_score = 0;
    st = r.read_u8(raw_strat); if (!st.ok()) return st;
    st = r.read_u8(raw_score); if (!st.ok()) return st;
    if (raw_strat > static_cast<uint8_t>(HybridExecutionStrategy::TimeSeriesDrivenJoin) ||
        raw_score > static_cast<uint8_t>(HybridScoreMode::ReciprocalRankFusion)) {
        return Status::Corruption("Invalid strategy/score_mode in VwpVectorSearchRequest");
    }
    out.strategy = static_cast<HybridExecutionStrategy>(raw_strat);
    out.score_mode = static_cast<HybridScoreMode>(raw_score);
    return r.expect_eof();
}

void encode_payload(const VwpVectorSearchResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u8(static_cast<uint8_t>(resp.strategy_used));
    w.write_f64(resp.latency_us);
    w.write_u32(static_cast<uint32_t>(resp.results.size()));
    for (const auto& res : resp.results) {
        w.write_u64(res.vector_id);
        w.write_u64(res.series_id);
        w.write_u64(res.timestamp);
        w.write_u64(res.tag_bits);
        w.write_f32(res.vector_distance);
        w.write_f64(res.hybrid_score);
        w.write_bool(res.has_metric_value);
        w.write_f64(res.metric_value);
    }
}

Status decode_payload(std::span<const uint8_t> bytes, VwpVectorSearchResponse& out) {
    out = VwpVectorSearchResponse{};
    VwpBufferReader r(bytes);
    uint8_t raw_strat = 0;
    Status st = r.read_u8(raw_strat);
    if (!st.ok()) return st;
    if (raw_strat > static_cast<uint8_t>(HybridExecutionStrategy::TimeSeriesDrivenJoin)) {
        return Status::Corruption("Invalid strategy_used in VwpVectorSearchResponse");
    }
    out.strategy_used = static_cast<HybridExecutionStrategy>(raw_strat);
    st = r.read_f64(out.latency_us);
    if (!st.ok()) return st;
    uint32_t count = 0;
    st = r.read_u32(count);
    if (!st.ok()) return st;
    constexpr size_t kHitBytes = 4 * 8 + 4 + 8 + 1 + 8;
    if (static_cast<uint64_t>(count) * kHitBytes > r.remaining()) {
        return Status::Corruption("VwpVectorSearchResponse hit count exceeds payload");
    }
    out.results.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        HybridSearchResult hit;
        st = r.read_u64(hit.vector_id); if (!st.ok()) return st;
        st = r.read_u64(hit.series_id); if (!st.ok()) return st;
        st = r.read_u64(hit.timestamp); if (!st.ok()) return st;
        st = r.read_u64(hit.tag_bits); if (!st.ok()) return st;
        st = r.read_f32(hit.vector_distance); if (!st.ok()) return st;
        st = r.read_f64(hit.hybrid_score); if (!st.ok()) return st;
        st = r.read_bool(hit.has_metric_value); if (!st.ok()) return st;
        st = r.read_f64(hit.metric_value); if (!st.ok()) return st;
        out.results.push_back(hit);
    }
    return r.expect_eof();
}

void encode_payload(const VwpTxnBeginRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u8(static_cast<uint8_t>(req.isolation));
    w.write_u8(static_cast<uint8_t>(req.concurrency));
    w.write_bool(req.read_only);
    w.write_u64(req.lock_timeout_ms);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpTxnBeginRequest& out) {
    VwpBufferReader r(bytes);
    uint8_t iso = 0, conc = 0;
    Status st = r.read_u8(iso); if (!st.ok()) return st;
    st = r.read_u8(conc); if (!st.ok()) return st;
    if (iso > static_cast<uint8_t>(IsolationLevel::Serializable) ||
        conc > static_cast<uint8_t>(ConcurrencyMode::Pessimistic)) {
        return Status::Corruption("Invalid isolation/concurrency enum in VwpTxnBeginRequest");
    }
    out.isolation = static_cast<IsolationLevel>(iso);
    out.concurrency = static_cast<ConcurrencyMode>(conc);
    st = r.read_bool(out.read_only); if (!st.ok()) return st;
    st = r.read_u64(out.lock_timeout_ms); if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpTxnBeginResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u64(resp.txn_id);
    w.write_u64(resp.start_sequence);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpTxnBeginResponse& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.txn_id); if (!st.ok()) return st;
    st = r.read_u64(out.start_sequence); if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpTxnControlRequest& req, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u64(req.txn_id);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpTxnControlRequest& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.txn_id); if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpTxnCommitResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u64(resp.commit_sequence);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpTxnCommitResponse& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.commit_sequence); if (!st.ok()) return st;
    return r.expect_eof();
}

void encode_payload(const VwpStatsResponse& resp, std::vector<uint8_t>& out) {
    out.clear();
    VwpBufferWriter w(out);
    w.write_u64(resp.published_sequence);
    w.write_u64(resp.active_transactions);
    w.write_u64(resp.active_snapshots);
    w.write_u64(resp.frames_routed);
    w.write_u64(resp.wire_bytes_in);
    w.write_u64(resp.wire_bytes_out);
}

Status decode_payload(std::span<const uint8_t> bytes, VwpStatsResponse& out) {
    VwpBufferReader r(bytes);
    Status st = r.read_u64(out.published_sequence); if (!st.ok()) return st;
    st = r.read_u64(out.active_transactions); if (!st.ok()) return st;
    st = r.read_u64(out.active_snapshots); if (!st.ok()) return st;
    st = r.read_u64(out.frames_routed); if (!st.ok()) return st;
    st = r.read_u64(out.wire_bytes_in); if (!st.ok()) return st;
    st = r.read_u64(out.wire_bytes_out); if (!st.ok()) return st;
    return r.expect_eof();
}

// ============================================================================
// VwpRouter Implementation
// ============================================================================

VwpRouter::VwpRouter(VwpEncodeOptions default_response_options) noexcept
    : default_response_options_(default_response_options) {}

void VwpRouter::register_handler(VwpOpcode opcode, VwpHandler handler) {
    std::lock_guard<std::mutex> lock(table_mutex_);
    handlers_[static_cast<uint16_t>(opcode)] = std::move(handler);
}

void VwpRouter::add_middleware(VwpMiddleware middleware) {
    std::lock_guard<std::mutex> lock(table_mutex_);
    middlewares_.push_back(std::move(middleware));
}

bool VwpRouter::has_handler(VwpOpcode opcode) const {
    std::lock_guard<std::mutex> lock(table_mutex_);
    return handlers_.find(static_cast<uint16_t>(opcode)) != handlers_.end();
}

size_t VwpRouter::handler_count() const {
    std::lock_guard<std::mutex> lock(table_mutex_);
    return handlers_.size();
}

Status VwpRouter::dispatch_frame(const VwpDecodedFrame& frame,
                                 std::vector<uint8_t>& out_response_bytes,
                                 uint64_t connection_id,
                                 bool append) const {
    const auto t0 = SteadyClock::now();
    if (!append) {
        out_response_bytes.clear();
    }

    stats_.frames_received.fetch_add(1, std::memory_order_relaxed);
    stats_.wire_bytes_in.fetch_add(frame.header.total_frame_bytes(), std::memory_order_relaxed);
    const size_t raw_in = VWP_HEADER_SIZE +
                          (frame.header.raw_length > 0 ? frame.header.raw_length
                                                       : frame.payload.size());
    stats_.raw_bytes_in.fetch_add(raw_in, std::memory_order_relaxed);

    VwpRequestContext ctx;
    ctx.header = frame.header;
    ctx.payload = frame.payload;
    ctx.connection_id = connection_id;

    // Copy middlewares and target handler while releasing table_mutex_ before invocation.
    std::vector<VwpMiddleware> middlewares_copy;
    VwpHandler handler_copy;
    {
        std::lock_guard<std::mutex> lock(table_mutex_);
        middlewares_copy = middlewares_;
        auto it = handlers_.find(static_cast<uint16_t>(frame.header.opcode));
        if (it != handlers_.end()) {
            handler_copy = it->second;
        }
    }

    VwpResponseBuilder builder;
    builder.encode_options = default_response_options_;

    auto emit_error = [&](const Status& err) -> Status {
        stats_.errors_returned.fetch_add(1, std::memory_order_relaxed);
        std::vector<uint8_t> err_payload;
        encode_payload(VwpErrorPayload{err.code(), std::string(err.message())}, err_payload);

        const size_t before = out_response_bytes.size();
        Status enc_st = encode_vwp_frame(
            VwpMessageType::Error, frame.header.opcode, frame.header.request_id,
            err.code(), err_payload, out_response_bytes, builder.encode_options, true);
        if (enc_st.ok()) {
            const size_t wire_out = out_response_bytes.size() - before;
            stats_.frames_sent.fetch_add(1, std::memory_order_relaxed);
            stats_.wire_bytes_out.fetch_add(wire_out, std::memory_order_relaxed);
            stats_.raw_bytes_out.fetch_add(VWP_HEADER_SIZE + err_payload.size(),
                                           std::memory_order_relaxed);
        }
        const auto ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());
        stats_.total_routing_latency_ns.fetch_add(ns, std::memory_order_relaxed);
        return enc_st;
    };

    for (const auto& mw : middlewares_copy) {
        if (!mw) continue;
        Status mw_st = mw(ctx);
        if (!mw_st.ok()) {
            return emit_error(mw_st);
        }
    }

    if (!handler_copy) {
        stats_.unknown_opcodes.fetch_add(1, std::memory_order_relaxed);
        return emit_error(Status::NotSupported(
            "Unsupported VWP opcode: " +
            std::to_string(static_cast<uint16_t>(frame.header.opcode))));
    }

    stats_.requests_routed.fetch_add(1, std::memory_order_relaxed);
    Status handler_st = handler_copy(ctx, builder);
    if (!handler_st.ok()) {
        return emit_error(handler_st);
    }
    if (!builder.status.ok()) {
        return emit_error(builder.status);
    }

    const size_t before = out_response_bytes.size();
    Status enc_st = encode_vwp_frame(
        builder.message_type, frame.header.opcode, frame.header.request_id,
        StatusCode::OK, builder.payload, out_response_bytes, builder.encode_options, true);
    if (enc_st.ok()) {
        const size_t wire_out = out_response_bytes.size() - before;
        stats_.frames_sent.fetch_add(1, std::memory_order_relaxed);
        stats_.wire_bytes_out.fetch_add(wire_out, std::memory_order_relaxed);
        stats_.raw_bytes_out.fetch_add(VWP_HEADER_SIZE + builder.payload.size(),
                                       std::memory_order_relaxed);
    }

    const auto ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());
    stats_.total_routing_latency_ns.fetch_add(ns, std::memory_order_relaxed);
    return enc_st;
}

Status VwpRouter::process_stream_chunk(VwpStreamDecoder& decoder,
                                       std::span<const uint8_t> incoming,
                                       std::vector<uint8_t>& out_response_bytes,
                                       uint64_t connection_id,
                                       size_t* out_frames_processed) const {
    if (out_frames_processed != nullptr) {
        *out_frames_processed = 0;
    }

    Status st = decoder.append(incoming);
    if (!st.ok()) {
        stats_.checksum_or_decode_errors.fetch_add(1, std::memory_order_relaxed);
        return st;
    }

    size_t count = 0;
    while (true) {
        VwpDecodedFrame frame;
        Status dec_st = decoder.next_frame(frame);
        if (dec_st.code() == StatusCode::EndOfIteration) {
            break;
        }
        if (!dec_st.ok()) {
            stats_.checksum_or_decode_errors.fetch_add(1, std::memory_order_relaxed);
            return dec_st;
        }

        Status route_st = dispatch_frame(frame, out_response_bytes, connection_id, true);
        if (!route_st.ok()) {
            return route_st;
        }
        ++count;
    }

    if (out_frames_processed != nullptr) {
        *out_frames_processed = count;
    }
    return Status::OK();
}

VwpRouterStats VwpRouter::stats() const noexcept {
    VwpRouterStats s;
    s.frames_received = stats_.frames_received.load(std::memory_order_relaxed);
    s.frames_sent = stats_.frames_sent.load(std::memory_order_relaxed);
    s.requests_routed = stats_.requests_routed.load(std::memory_order_relaxed);
    s.errors_returned = stats_.errors_returned.load(std::memory_order_relaxed);
    s.unknown_opcodes = stats_.unknown_opcodes.load(std::memory_order_relaxed);
    s.checksum_or_decode_errors = stats_.checksum_or_decode_errors.load(std::memory_order_relaxed);
    s.wire_bytes_in = stats_.wire_bytes_in.load(std::memory_order_relaxed);
    s.raw_bytes_in = stats_.raw_bytes_in.load(std::memory_order_relaxed);
    s.wire_bytes_out = stats_.wire_bytes_out.load(std::memory_order_relaxed);
    s.raw_bytes_out = stats_.raw_bytes_out.load(std::memory_order_relaxed);
    s.total_routing_latency_ns = stats_.total_routing_latency_ns.load(std::memory_order_relaxed);
    return s;
}

void VwpRouter::reset_stats() noexcept {
    stats_.frames_received.store(0, std::memory_order_relaxed);
    stats_.frames_sent.store(0, std::memory_order_relaxed);
    stats_.requests_routed.store(0, std::memory_order_relaxed);
    stats_.errors_returned.store(0, std::memory_order_relaxed);
    stats_.unknown_opcodes.store(0, std::memory_order_relaxed);
    stats_.checksum_or_decode_errors.store(0, std::memory_order_relaxed);
    stats_.wire_bytes_in.store(0, std::memory_order_relaxed);
    stats_.raw_bytes_in.store(0, std::memory_order_relaxed);
    stats_.wire_bytes_out.store(0, std::memory_order_relaxed);
    stats_.raw_bytes_out.store(0, std::memory_order_relaxed);
    stats_.total_routing_latency_ns.store(0, std::memory_order_relaxed);
}

// ============================================================================
// VwpEngineDispatcher Implementation
// ============================================================================

VwpEngineDispatcher::VwpEngineDispatcher(VwpEngineBindings bindings)
    : bindings_(std::move(bindings))
    , router_(bindings_.response_options) {
    if (bindings_.query_engine == nullptr && bindings_.transaction_manager != nullptr) {
        bindings_.query_engine = bindings_.transaction_manager->query_engine();
    }
    register_builtin_handlers();
}

VwpEngineDispatcher::~VwpEngineDispatcher() {
    std::vector<std::shared_ptr<ActiveSessionTxn>> to_rollback;
    {
        std::lock_guard<std::mutex> lock(session_mutex_);
        to_rollback.reserve(session_txns_.size());
        for (auto& [id, entry] : session_txns_) {
            (void)id;
            if (entry) {
                to_rollback.push_back(std::move(entry));
            }
        }
        session_txns_.clear();
    }
    for (auto& entry : to_rollback) {
        std::lock_guard<std::mutex> tlock(entry->txn_mutex);
        if (entry->txn && entry->txn->is_active()) {
            (void)entry->txn->rollback();
        }
    }
}

size_t VwpEngineDispatcher::close_connection_sessions(uint64_t connection_id) {
    std::vector<std::shared_ptr<ActiveSessionTxn>> to_rollback;
    {
        std::lock_guard<std::mutex> lock(session_mutex_);
        for (auto it = session_txns_.begin(); it != session_txns_.end();) {
            if (it->second && it->second->connection_id == connection_id) {
                to_rollback.push_back(std::move(it->second));
                it = session_txns_.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& entry : to_rollback) {
        std::lock_guard<std::mutex> tlock(entry->txn_mutex);
        if (entry->txn && entry->txn->is_active()) {
            (void)entry->txn->rollback();
        }
    }
    return to_rollback.size();
}

size_t VwpEngineDispatcher::open_session_txn_count() const {
    std::lock_guard<std::mutex> lock(session_mutex_);
    return session_txns_.size();
}

Status VwpEngineDispatcher::lookup_session_txn(
    uint64_t txn_id,
    uint64_t connection_id,
    std::shared_ptr<ActiveSessionTxn>& out_entry) const {
    std::lock_guard<std::mutex> lock(session_mutex_);
    auto it = session_txns_.find(txn_id);
    if (it == session_txns_.end() || !it->second) {
        return Status::NotFound("Unknown or already closed txn_id");
    }
    if (it->second->connection_id != connection_id) {
        return Status::InvalidArgument("txn_id belongs to a different connection");
    }
    out_entry = it->second;
    return Status::OK();
}

Status VwpEngineDispatcher::take_session_txn(
    uint64_t txn_id,
    uint64_t connection_id,
    std::shared_ptr<ActiveSessionTxn>& out_entry) {
    std::lock_guard<std::mutex> lock(session_mutex_);
    auto it = session_txns_.find(txn_id);
    if (it == session_txns_.end() || !it->second) {
        return Status::NotFound("Unknown or already closed txn_id");
    }
    if (it->second->connection_id != connection_id) {
        return Status::InvalidArgument("txn_id belongs to a different connection");
    }
    out_entry = std::move(it->second);
    session_txns_.erase(it);
    return Status::OK();
}

void VwpEngineDispatcher::register_builtin_handlers() {
    // 1. Ping
    router_.register_handler(
        VwpOpcode::Ping,
        [](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            VwpPingRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;
            VwpPingResponse out{req.nonce, current_unix_nanos()};
            encode_payload(out, resp.payload);
            return Status::OK();
        });

    // 2. Handshake & Capability Negotiation
    router_.register_handler(
        VwpOpcode::Handshake,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            VwpHandshakeRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;
            if (req.client_protocol_version != VWP_PROTOCOL_VERSION) {
                return Status::NotSupported("Incompatible client VWP protocol version");
            }
            uint32_t server_caps =
                VwpCapabilities::CompressionLz77 | VwpCapabilities::CompressionGorilla |
                VwpCapabilities::Pipelining;
            if (bindings_.transaction_manager != nullptr) {
                server_caps |= VwpCapabilities::AcidMvcc;
            }
            if (bindings_.rollup_engine != nullptr) {
                server_caps |= VwpCapabilities::RollupAnalytics;
            }
            if (bindings_.hybrid_planner != nullptr) {
                server_caps |= VwpCapabilities::VectorSearch | VwpCapabilities::HybridPlanner;
            }
            VwpHandshakeResponse out;
            out.server_protocol_version = VWP_PROTOCOL_VERSION;
            out.negotiated_capabilities = (req.client_capabilities & server_caps);
            out.max_payload_bytes = bindings_.response_options.max_payload_bytes;
            out.server_version = bindings_.server_version;
            encode_payload(out, resp.payload);
            return Status::OK();
        });

    // 3. Stats
    router_.register_handler(
        VwpOpcode::Stats,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            if (!ctx.payload.empty()) {
                return Status::Corruption("Stats request expects empty payload");
            }
            VwpStatsResponse out;
            if (bindings_.transaction_manager != nullptr) {
                const auto tm_st = bindings_.transaction_manager->stats();
                out.published_sequence = tm_st.published_sequence;
                out.active_transactions = tm_st.active_transactions;
                out.active_snapshots = tm_st.active_snapshots;
            }
            const auto r_st = router_.stats();
            out.frames_routed = r_st.requests_routed;
            out.wire_bytes_in = r_st.wire_bytes_in;
            out.wire_bytes_out = r_st.wire_bytes_out;
            encode_payload(out, resp.payload);
            return Status::OK();
        });

    // 4. TxnBegin
    router_.register_handler(
        VwpOpcode::TxnBegin,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            if (bindings_.transaction_manager == nullptr) {
                return Status::NotSupported("TransactionManager not attached");
            }
            VwpTxnBeginRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            TransactionOptions opts;
            opts.isolation = req.isolation;
            opts.concurrency = req.concurrency;
            opts.read_only = req.read_only;
            opts.lock_timeout_ms = req.lock_timeout_ms;

            auto entry = std::make_shared<ActiveSessionTxn>();
            entry->connection_id = ctx.connection_id;
            entry->txn = std::make_unique<Transaction>(bindings_.transaction_manager->begin(opts));
            const uint64_t tid = entry->txn->txn_id();
            const uint64_t start_seq = entry->txn->start_sequence();

            {
                std::lock_guard<std::mutex> lock(session_mutex_);
                session_txns_.emplace(tid, std::move(entry));
            }

            encode_payload(VwpTxnBeginResponse{tid, start_seq}, resp.payload);
            return Status::OK();
        });

    // 5. TxnCommit
    router_.register_handler(
        VwpOpcode::TxnCommit,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            VwpTxnControlRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            std::shared_ptr<ActiveSessionTxn> entry;
            st = take_session_txn(req.txn_id, ctx.connection_id, entry);
            if (!st.ok()) return st;

            std::lock_guard<std::mutex> tlock(entry->txn_mutex);
            Status cst = entry->txn->commit();
            if (!cst.ok()) return cst;

            encode_payload(VwpTxnCommitResponse{entry->txn->commit_sequence()}, resp.payload);
            return Status::OK();
        });

    // 6. TxnRollback
    router_.register_handler(
        VwpOpcode::TxnRollback,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            VwpTxnControlRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            std::shared_ptr<ActiveSessionTxn> entry;
            st = take_session_txn(req.txn_id, ctx.connection_id, entry);
            if (!st.ok()) return st;

            (void)resp;
            std::lock_guard<std::mutex> tlock(entry->txn_mutex);
            return entry->txn->rollback();
        });

    // 7. Put (zero-copy payload view!)
    router_.register_handler(
        VwpOpcode::Put,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            if (bindings_.transaction_manager == nullptr) {
                return Status::NotSupported("TransactionManager not attached");
            }
            VwpPutRequestView req;
            Status st = decode_payload_view(ctx.payload, req);
            if (!st.ok()) return st;

            if (req.txn_id != 0) {
                std::shared_ptr<ActiveSessionTxn> entry;
                st = lookup_session_txn(req.txn_id, ctx.connection_id, entry);
                if (!st.ok()) return st;
                std::lock_guard<std::mutex> tlock(entry->txn_mutex);
                Status pst = entry->txn->put(req.series_id, req.timestamp, req.value);
                if (!pst.ok()) return pst;
                encode_payload(VwpPutResponse{0}, resp.payload);
                return Status::OK();
            }

            TransactionOptions opts;
            if (req.sync_wal || (ctx.header.flags & VwpFlags::SyncWal) != 0) {
                opts.sync_wal = true;
            }
            Transaction txn = bindings_.transaction_manager->begin(opts);
            st = txn.put(req.series_id, req.timestamp, req.value);
            if (!st.ok()) return st;
            st = txn.commit();
            if (!st.ok()) return st;
            encode_payload(VwpPutResponse{txn.commit_sequence()}, resp.payload);
            return Status::OK();
        });

    // 8. Delete
    router_.register_handler(
        VwpOpcode::Delete,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            if (bindings_.transaction_manager == nullptr) {
                return Status::NotSupported("TransactionManager not attached");
            }
            VwpDeleteRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            if (req.txn_id != 0) {
                std::shared_ptr<ActiveSessionTxn> entry;
                st = lookup_session_txn(req.txn_id, ctx.connection_id, entry);
                if (!st.ok()) return st;
                std::lock_guard<std::mutex> tlock(entry->txn_mutex);
                Status dst = entry->txn->remove(req.series_id, req.timestamp);
                if (!dst.ok()) return dst;
                encode_payload(VwpPutResponse{0}, resp.payload);
                return Status::OK();
            }

            TransactionOptions opts;
            if (req.sync_wal || (ctx.header.flags & VwpFlags::SyncWal) != 0) {
                opts.sync_wal = true;
            }
            Transaction txn = bindings_.transaction_manager->begin(opts);
            st = txn.remove(req.series_id, req.timestamp);
            if (!st.ok()) return st;
            st = txn.commit();
            if (!st.ok()) return st;
            encode_payload(VwpPutResponse{txn.commit_sequence()}, resp.payload);
            return Status::OK();
        });

    // 9. Get
    router_.register_handler(
        VwpOpcode::Get,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            VwpGetRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            VwpGetResponse out;
            if (req.txn_id != 0) {
                std::shared_ptr<ActiveSessionTxn> entry;
                st = lookup_session_txn(req.txn_id, ctx.connection_id, entry);
                if (!st.ok()) return st;
                std::lock_guard<std::mutex> tlock(entry->txn_mutex);
                PointQueryTrace trace{};
                Status gst = entry->txn->get(req.series_id, req.timestamp, out.value, {}, &trace);
                if (gst.ok()) {
                    out.found = true;
                    out.sequence = trace.resolved_sequence;
                } else if (gst.code() == StatusCode::NotFound) {
                    out.found = false;
                } else {
                    return gst;
                }
                encode_payload(out, resp.payload);
                return Status::OK();
            }

            if (bindings_.query_engine == nullptr) {
                return Status::NotSupported("QueryEngine not attached");
            }
            ReadOptions ro;
            if (req.snapshot_sequence != std::numeric_limits<uint64_t>::max()) {
                ro.snapshot_sequence = req.snapshot_sequence;
            } else if (bindings_.transaction_manager != nullptr) {
                ro.snapshot_sequence = bindings_.transaction_manager->published_sequence();
            }

            PointQueryTrace trace{};
            Status gst = bindings_.query_engine->get(req.series_id, req.timestamp, out.value, ro, &trace);
            if (gst.ok()) {
                out.found = true;
                out.sequence = trace.resolved_sequence;
            } else if (gst.code() == StatusCode::NotFound) {
                out.found = false;
            } else {
                return gst;
            }
            encode_payload(out, resp.payload);
            return Status::OK();
        });

    // 10. BatchWrite
    router_.register_handler(
        VwpOpcode::BatchWrite,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            if (bindings_.transaction_manager == nullptr) {
                return Status::NotSupported("TransactionManager not attached");
            }
            VwpBatchWriteRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            if (req.txn_id != 0) {
                std::shared_ptr<ActiveSessionTxn> entry;
                st = lookup_session_txn(req.txn_id, ctx.connection_id, entry);
                if (!st.ok()) return st;
                std::lock_guard<std::mutex> tlock(entry->txn_mutex);
                for (const auto& op : req.ops) {
                    Status ost = (op.entry_type == EntryType::Delete)
                                     ? entry->txn->remove(op.series_id, op.timestamp)
                                     : entry->txn->put(op.series_id, op.timestamp, op.value);
                    if (!ost.ok()) return ost;
                }
                encode_payload(
                    VwpBatchWriteResponse{static_cast<uint32_t>(req.ops.size()), 0},
                    resp.payload);
                return Status::OK();
            }

            TransactionOptions opts;
            if (req.sync_wal || (ctx.header.flags & VwpFlags::SyncWal) != 0) {
                opts.sync_wal = true;
            }
            Transaction txn = bindings_.transaction_manager->begin(opts);
            for (const auto& op : req.ops) {
                Status ost = (op.entry_type == EntryType::Delete)
                                 ? txn.remove(op.series_id, op.timestamp)
                                 : txn.put(op.series_id, op.timestamp, op.value);
                if (!ost.ok()) return ost;
            }
            st = txn.commit();
            if (!st.ok()) return st;

            encode_payload(
                VwpBatchWriteResponse{static_cast<uint32_t>(req.ops.size()), txn.commit_sequence()},
                resp.payload);
            return Status::OK();
        });

    // 11. Scan
    router_.register_handler(
        VwpOpcode::Scan,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            VwpScanRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            ScanOptions opts;
            opts.start_inclusive = req.start_inclusive;
            opts.end_inclusive = req.end_inclusive;
            opts.offset = req.offset;
            opts.limit = req.limit > 0 ? static_cast<size_t>(req.limit) + 1 : 0;

            VwpScanResponse out;
            if (req.txn_id != 0) {
                std::shared_ptr<ActiveSessionTxn> entry;
                st = lookup_session_txn(req.txn_id, ctx.connection_id, entry);
                if (!st.ok()) return st;
                std::lock_guard<std::mutex> tlock(entry->txn_mutex);
                st = entry->txn->scan(req.start_key, req.end_key, out.results, opts);
                if (!st.ok()) return st;
            } else {
                if (bindings_.query_engine == nullptr) {
                    return Status::NotSupported("QueryEngine not attached");
                }
                if (req.snapshot_sequence != std::numeric_limits<uint64_t>::max()) {
                    opts.read_options.snapshot_sequence = req.snapshot_sequence;
                } else if (bindings_.transaction_manager != nullptr) {
                    opts.read_options.snapshot_sequence =
                        bindings_.transaction_manager->published_sequence();
                }
                st = bindings_.query_engine->scan(req.start_key, req.end_key, out.results, opts);
                if (!st.ok()) return st;
            }

            if (req.limit > 0 && out.results.size() > req.limit) {
                out.results.resize(req.limit);
                out.has_more = true;
            }
            encode_payload(out, resp.payload);
            return Status::OK();
        });

    // 12. Rollup Analytics
    router_.register_handler(
        VwpOpcode::Rollup,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            if (bindings_.rollup_engine == nullptr) {
                return Status::NotSupported("RollupEngine not attached");
            }
            VwpRollupRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            RollupQueryOptions rqo;
            rqo.rollup.window_size = req.window_size;
            rqo.rollup.slide_interval = req.slide_interval;
            rqo.rollup.alignment_offset = req.alignment_offset;
            rqo.rollup.rate_unit_ns = req.rate_unit_ns;
            rqo.rollup.rate_mode = req.rate_mode;
            rqo.rollup.fill_policy = req.fill_policy;
            rqo.encoding = req.encoding;
            if (req.snapshot_sequence != std::numeric_limits<uint64_t>::max()) {
                rqo.read_options.snapshot_sequence = req.snapshot_sequence;
            } else if (bindings_.transaction_manager != nullptr) {
                rqo.read_options.snapshot_sequence =
                    bindings_.transaction_manager->published_sequence();
            }

            VwpRollupResponse out;
            st = bindings_.rollup_engine->rollup_series(
                req.series_id, req.start_ts, req.end_ts, rqo, out.buckets);
            if (!st.ok()) return st;
            encode_payload(out, resp.payload);
            return Status::OK();
        });

    // 13. Gorilla Telemetry Ingest
    router_.register_handler(
        VwpOpcode::TelemetryIngest,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            if (bindings_.transaction_manager == nullptr) {
                return Status::NotSupported("TransactionManager not attached");
            }
            VwpTelemetryIngestRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            if (req.txn_id != 0) {
                std::shared_ptr<ActiveSessionTxn> entry;
                st = lookup_session_txn(req.txn_id, ctx.connection_id, entry);
                if (!st.ok()) return st;
                std::lock_guard<std::mutex> tlock(entry->txn_mutex);
                for (const auto& pt : req.points) {
                    Status pst = entry->txn->put(
                        req.series_id, pt.timestamp, encode_float64_le(pt.value));
                    if (!pst.ok()) return pst;
                }
                encode_payload(
                    VwpTelemetryIngestResponse{static_cast<uint32_t>(req.points.size()), 0},
                    resp.payload);
                return Status::OK();
            }

            TransactionOptions opts;
            if (req.sync_wal || (ctx.header.flags & VwpFlags::SyncWal) != 0) {
                opts.sync_wal = true;
            }
            Transaction txn = bindings_.transaction_manager->begin(opts);
            for (const auto& pt : req.points) {
                Status pst = txn.put(req.series_id, pt.timestamp, encode_float64_le(pt.value));
                if (!pst.ok()) return pst;
            }
            st = txn.commit();
            if (!st.ok()) return st;

            encode_payload(
                VwpTelemetryIngestResponse{static_cast<uint32_t>(req.points.size()),
                                           txn.commit_sequence()},
                resp.payload);
            return Status::OK();
        });

    // 14. Hybrid Time-Series + Vector Search
    router_.register_handler(
        VwpOpcode::VectorSearch,
        [this](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            if (bindings_.hybrid_planner == nullptr) {
                return Status::NotSupported("HybridQueryPlanner not attached");
            }
            VwpVectorSearchRequest req;
            Status st = decode_payload(ctx.payload, req);
            if (!st.ok()) return st;

            HybridQuery hq{};
            hq.query_vector = VectorSpan(req.query_vector);
            hq.top_k = req.top_k;
            hq.override_metric = req.override_metric;
            hq.metric = req.metric;
            hq.ef_search = req.ef_search;
            hq.ivf_nprobe = req.ivf_nprobe;
            hq.has_time_window = req.has_time_window;
            hq.time_window = req.time_window;
            hq.series_ids = req.series_ids;
            hq.required_tag_mask = req.required_tag_mask;
            hq.excluded_tag_mask = req.excluded_tag_mask;
            hq.strategy = req.strategy;
            hq.scoring.mode = req.score_mode;

            VwpVectorSearchResponse out;
            HybridQueryTrace trace{};
            st = bindings_.hybrid_planner->execute(hq, out.results, &trace);
            if (!st.ok()) return st;

            out.strategy_used = trace.actual_strategy;
            out.latency_us = trace.total_time_us;
            encode_payload(out, resp.payload);
            return Status::OK();
        });
}

} // namespace vortex
