#pragma once

#include "crc32c.hpp"
#include "gorilla_timestamp.hpp"
#include "gorilla_value.hpp"
#include "hybrid_planner.hpp"
#include "query_engine.hpp"
#include "rollup.hpp"
#include "transaction.hpp"
#include "types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace vortex {

// ============================================================================
// Day 23: Vortex Wire Protocol (VWP) — Zero-Copy Binary Framing, Compression & Routing
// ============================================================================

/// 4-byte protocol magic identifier ("VWP1").
inline constexpr uint8_t VWP_MAGIC[4] = {'V', 'W', 'P', '1'};
/// Current wire protocol version.
inline constexpr uint8_t VWP_PROTOCOL_VERSION = 1;
/// Exact fixed byte size of every VWP frame header.
inline constexpr size_t VWP_HEADER_SIZE = 32;
/// Default maximum payload length (16 MiB) enforced against memory-exhaustion / zip bombs.
inline constexpr uint32_t VWP_DEFAULT_MAX_PAYLOAD_BYTES = 16u * 1024u * 1024u;
/// Default threshold (bytes) below which payloads skip block compression.
inline constexpr size_t VWP_DEFAULT_COMPRESSION_THRESHOLD = 128;

/**
 * @brief High-level VWP envelope message role.
 */
enum class VwpMessageType : uint8_t {
    Request = 1,      ///< Client-to-server RPC request
    Response = 2,     ///< Server-to-client successful RPC reply
    Error = 3,        ///< Server-to-client structured StatusCode + error message reply
    StreamChunk = 4,  ///< Intermediate chunk of a streaming response or ingest
    StreamEnd = 5,    ///< Terminal frame closing a multi-chunk stream
    Heartbeat = 6     ///< Keepalive / liveness probe
};

/**
 * @brief Built-in zero-dependency wire payload compression codecs.
 */
enum class VwpCompression : uint8_t {
    None = 0,               ///< Uncompressed raw payload (zero-copy view eligible)
    Lz77 = 1,               ///< Built-in LZ4-style hash-table LZ77 block compressor
    GorillaTimeSeries = 2   ///< Native VortexDB Gorilla delta-of-deltas + IEEE-754 XOR stream
};

/**
 * @brief Wire frame feature/control flags (uint16_t bitmask).
 */
namespace VwpFlags {
inline constexpr uint16_t None = 0x0000;
inline constexpr uint16_t Compressed = 0x0001;  ///< Payload is compressed via header.compression
inline constexpr uint16_t HasChecksum = 0x0002; ///< Masked CRC32-C checksum present in header[28..31]
inline constexpr uint16_t ExpectAck = 0x0004;   ///< Caller requests explicit acknowledgement
inline constexpr uint16_t ReadOnly = 0x0008;    ///< Operation is read-only / snapshot eligible
inline constexpr uint16_t SyncWal = 0x0010;     ///< Request synchronous hardware WAL flush on commit
inline constexpr uint16_t StreamMore = 0x0020;  ///< Additional stream chunks follow for request_id
} // namespace VwpFlags

/**
 * @brief Capability negotiation bitmask exchanged during VwpOpcode::Handshake.
 */
namespace VwpCapabilities {
inline constexpr uint32_t None = 0x00000000u;
inline constexpr uint32_t CompressionLz77 = 0x00000001u;
inline constexpr uint32_t CompressionGorilla = 0x00000002u;
inline constexpr uint32_t AcidMvcc = 0x00000004u;
inline constexpr uint32_t VectorSearch = 0x00000008u;
inline constexpr uint32_t HybridPlanner = 0x00000010u;
inline constexpr uint32_t RollupAnalytics = 0x00000020u;
inline constexpr uint32_t Pipelining = 0x00000040u;
inline constexpr uint32_t All =
    CompressionLz77 | CompressionGorilla | AcidMvcc | VectorSearch |
    HybridPlanner | RollupAnalytics | Pipelining;
} // namespace VwpCapabilities

/**
 * @brief Wire protocol request routing opcodes.
 */
enum class VwpOpcode : uint16_t {
    Unknown = 0x0000,

    // Control & Session
    Ping = 0x0001,
    Handshake = 0x0002,
    Stats = 0x0003,

    // Time-Series LSM & Analytics
    Put = 0x0010,
    Get = 0x0011,
    Delete = 0x0012,
    BatchWrite = 0x0013,
    Scan = 0x0014,
    Rollup = 0x0015,
    TelemetryIngest = 0x0016,

    // Vector & Hybrid Search
    VectorSearch = 0x0021,

    // Stateful ACID MVCC Transactions
    TxnBegin = 0x0030,
    TxnCommit = 0x0031,
    TxnRollback = 0x0032,

    // Extension Range
    CustomBase = 0x8000,
    Error = 0xFFFF
};

[[nodiscard]] const char* vwp_message_type_name(VwpMessageType type) noexcept;
[[nodiscard]] const char* vwp_compression_name(VwpCompression codec) noexcept;
[[nodiscard]] const char* vwp_opcode_name(VwpOpcode opcode) noexcept;

// ============================================================================
// Fixed 32-Byte Endian-Safe Frame Header
// ============================================================================

/**
 * @brief Canonical 32-byte VWP binary frame header.
 *
 * Little-endian wire layout:
 *   [0..3]   magic ("VWP1")
 *   [4]      version (1)
 *   [5]      message_type (VwpMessageType)
 *   [6..7]   opcode (VwpOpcode)
 *   [8..9]   flags (VwpFlags bitmask)
 *   [10]     compression (VwpCompression)
 *   [11]     status_code (StatusCode)
 *   [12..19] request_id (uint64_t correlation ID)
 *   [20..23] payload_length (uint32_t wire payload size in bytes)
 *   [24..27] raw_length (uint32_t uncompressed payload size in bytes)
 *   [28..31] checksum (uint32_t masked Castagnoli CRC32-C over header[0..27] + wire_payload)
 */
struct VwpFrameHeader {
    uint8_t version{VWP_PROTOCOL_VERSION};
    VwpMessageType message_type{VwpMessageType::Request};
    VwpOpcode opcode{VwpOpcode::Ping};
    uint16_t flags{VwpFlags::HasChecksum};
    VwpCompression compression{VwpCompression::None};
    StatusCode status_code{StatusCode::OK};
    uint64_t request_id{0};
    uint32_t payload_length{0};
    uint32_t raw_length{0};
    uint32_t checksum{0};

    [[nodiscard]] bool is_compressed() const noexcept {
        return (flags & VwpFlags::Compressed) != 0 && compression != VwpCompression::None;
    }

    [[nodiscard]] bool has_checksum() const noexcept {
        return (flags & VwpFlags::HasChecksum) != 0;
    }

    [[nodiscard]] size_t total_frame_bytes() const noexcept {
        return VWP_HEADER_SIZE + static_cast<size_t>(payload_length);
    }
};

/**
 * @brief Serialize a VwpFrameHeader into a 32-byte little-endian buffer.
 */
void encode_vwp_header(const VwpFrameHeader& header, uint8_t out[VWP_HEADER_SIZE]) noexcept;

/**
 * @brief Deserialize and validate a 32-byte VwpFrameHeader (magic, version, enum bounds).
 */
[[nodiscard]] Status decode_vwp_header(std::span<const uint8_t> bytes,
                                       VwpFrameHeader& out_header,
                                       uint32_t max_payload_bytes = VWP_DEFAULT_MAX_PAYLOAD_BYTES);

/**
 * @brief Compute the masked Castagnoli CRC32-C over header[0..27] + wire payload bytes.
 */
[[nodiscard]] uint32_t compute_vwp_frame_checksum(const uint8_t header_bytes[VWP_HEADER_SIZE],
                                                  std::span<const uint8_t> wire_payload) noexcept;

// ============================================================================
// Zero-Copy Wire Buffer Cursor (Reader & Reusable Writer)
// ============================================================================

/**
 * @brief Zero-copy bounds-checked little-endian binary reader over a wire span.
 *
 * String and byte slice reads return std::string_view / std::span pointing directly
 * into the caller's network or IPC receive buffer with zero heap allocations.
 */
class VwpBufferReader {
public:
    explicit VwpBufferReader(std::span<const uint8_t> buffer) noexcept
        : buffer_(buffer), offset_(0) {}

    [[nodiscard]] size_t offset() const noexcept { return offset_; }
    [[nodiscard]] size_t size() const noexcept { return buffer_.size(); }
    [[nodiscard]] size_t remaining() const noexcept { return buffer_.size() - offset_; }
    [[nodiscard]] bool eof() const noexcept { return offset_ == buffer_.size(); }

    [[nodiscard]] Status read_u8(uint8_t& out) noexcept;
    [[nodiscard]] Status read_bool(bool& out) noexcept;
    [[nodiscard]] Status read_u16(uint16_t& out) noexcept;
    [[nodiscard]] Status read_u32(uint32_t& out) noexcept;
    [[nodiscard]] Status read_u64(uint64_t& out) noexcept;
    [[nodiscard]] Status read_i64(int64_t& out) noexcept;
    [[nodiscard]] Status read_f32(float& out) noexcept;
    [[nodiscard]] Status read_f64(double& out) noexcept;

    /// Zero-copy string_view directly referencing the underlying wire buffer.
    [[nodiscard]] Status read_string_view(std::string_view& out) noexcept;
    [[nodiscard]] Status read_string(std::string& out);
    /// Zero-copy byte span directly referencing the underlying wire buffer.
    [[nodiscard]] Status read_bytes_view(std::span<const uint8_t>& out) noexcept;
    [[nodiscard]] Status read_float_vector(std::vector<float>& out,
                                           uint32_t max_dims = 65536);

    [[nodiscard]] Status expect_eof() const;

private:
    std::span<const uint8_t> buffer_;
    size_t offset_{0};
};

/**
 * @brief Little-endian binary writer targeting a reusable caller-owned byte buffer.
 */
class VwpBufferWriter {
public:
    explicit VwpBufferWriter(std::vector<uint8_t>& target) noexcept : target_(target) {}

    void reserve(size_t bytes) { target_.reserve(target_.size() + bytes); }
    [[nodiscard]] size_t size() const noexcept { return target_.size(); }

    void write_u8(uint8_t v);
    void write_bool(bool v);
    void write_u16(uint16_t v);
    void write_u32(uint32_t v);
    void write_u64(uint64_t v);
    void write_i64(int64_t v);
    void write_f32(float v);
    void write_f64(double v);

    void write_string(std::string_view sv);
    void write_bytes(std::span<const uint8_t> bytes);
    void write_float_span(std::span<const float> values);

private:
    std::vector<uint8_t>& target_;
};

// ============================================================================
// Built-In Zero-Dependency Payload Compression (LZ77 Block + Gorilla TS)
// ============================================================================

/**
 * @brief Compress an arbitrary binary payload using VortexDB's built-in LZ4-style LZ77 codec.
 */
[[nodiscard]] Status vwp_compress_lz77(std::span<const uint8_t> raw,
                                       std::vector<uint8_t>& out_compressed);

/**
 * @brief Decompress a bounds-checked LZ77 wire payload verifying exact expected_raw_length.
 */
[[nodiscard]] Status vwp_decompress_lz77(std::span<const uint8_t> compressed,
                                         uint32_t expected_raw_length,
                                         std::vector<uint8_t>& out_raw,
                                         uint32_t max_raw_bytes = VWP_DEFAULT_MAX_PAYLOAD_BYTES);

/**
 * @brief Compress a time-series datapoint stream using VortexDB's Gorilla timestamp + XOR value codecs.
 */
[[nodiscard]] Status vwp_compress_gorilla_points(std::span<const DataPoint> points,
                                                 std::vector<uint8_t>& out_compressed);

/**
 * @brief Decompress a Gorilla-compressed datapoint stream back into DataPoint structs.
 */
[[nodiscard]] Status vwp_decompress_gorilla_points(std::span<const uint8_t> compressed,
                                                   std::vector<DataPoint>& out_points,
                                                   uint32_t max_points = 1'000'000);

// ============================================================================
// Frame Encoding, Zero-Copy Viewing & Incremental Stream Decoding
// ============================================================================

/**
 * @brief Options controlling VWP wire frame encoding, checksumming, and compression.
 */
struct VwpEncodeOptions {
    VwpCompression compression{VwpCompression::None};
    size_t compression_threshold{VWP_DEFAULT_COMPRESSION_THRESHOLD};
    bool enable_checksum{true};
    uint16_t extra_flags{VwpFlags::None};
    uint32_t max_payload_bytes{VWP_DEFAULT_MAX_PAYLOAD_BYTES};
};

/**
 * @brief Zero-copy view of a complete framed packet inside a caller's network/IPC buffer.
 */
struct VwpFrameView {
    VwpFrameHeader header{};
    std::span<const uint8_t> wire_payload{}; ///< Zero-copy slice into caller buffer
};

/**
 * @brief Owned/decoded frame with payload decompressed (if header.is_compressed()) and verified.
 */
struct VwpDecodedFrame {
    VwpFrameHeader header{};
    std::vector<uint8_t> payload; ///< Ready-to-parse uncompressed payload bytes
};

/**
 * @brief Encode a complete VWP frame (32-byte header + optional LZ77 compression + CRC32-C)
 *        into `out_frame` (appending when `append == true`, otherwise overwriting).
 *
 * If LZ77 compression does not strictly shrink the payload, automatically falls back
 * to uncompressed zero-copy wire encoding so packets never expand.
 */
[[nodiscard]] Status encode_vwp_frame(VwpMessageType message_type,
                                      VwpOpcode opcode,
                                      uint64_t request_id,
                                      StatusCode status_code,
                                      std::span<const uint8_t> raw_payload,
                                      std::vector<uint8_t>& out_frame,
                                      const VwpEncodeOptions& options = {},
                                      bool append = false);

/**
 * @brief Zero-copy parse of a single VWP frame directly from `wire_bytes`.
 *
 * @return Status::OK() on complete valid frame (`*out_consumed` = total frame bytes);
 *         StatusCode::EndOfIteration when more network bytes are needed (incomplete frame);
 *         StatusCode::Corruption on bad magic, checksum mismatch, or payload limit violation.
 */
[[nodiscard]] Status decode_vwp_frame_view(
    std::span<const uint8_t> wire_bytes,
    VwpFrameView& out_view,
    size_t* out_consumed = nullptr,
    bool verify_checksum = true,
    uint32_t max_payload_bytes = VWP_DEFAULT_MAX_PAYLOAD_BYTES);

/**
 * @brief Materialize (and decompress if needed) a VwpFrameView into a VwpDecodedFrame.
 */
[[nodiscard]] Status materialize_vwp_frame(
    const VwpFrameView& view,
    VwpDecodedFrame& out_frame,
    uint32_t max_payload_bytes = VWP_DEFAULT_MAX_PAYLOAD_BYTES);

/**
 * @brief Configuration for VwpStreamDecoder.
 */
struct VwpStreamDecoderOptions {
    bool verify_checksums{true};
    uint32_t max_payload_bytes{VWP_DEFAULT_MAX_PAYLOAD_BYTES};
    size_t max_buffer_bytes{32u * 1024u * 1024u}; ///< Hard cap on buffered unread bytes
};

/**
 * @brief Incremental TCP / IPC byte-stream frame reassembler.
 *
 * Safely handles arbitrary fragmentation (including 1-byte trickles, split headers)
 * and coalesced pipelined multi-frame buffers with amortized O(1) cursor advancement.
 */
class VwpStreamDecoder {
public:
    explicit VwpStreamDecoder(VwpStreamDecoderOptions options = {}) noexcept;

    /**
     * @brief Append raw bytes arriving from a socket, named pipe, or shared-memory ring.
     */
    [[nodiscard]] Status append(std::span<const uint8_t> chunk);

    /**
     * @brief Pull the next complete, verified, decompressed frame from the internal buffer.
     * @return Status::OK() if a frame was popped;
     *         StatusCode::EndOfIteration if awaiting more bytes;
     *         StatusCode::Corruption if the wire stream is corrupted.
     */
    [[nodiscard]] Status next_frame(VwpDecodedFrame& out_frame);

    /**
     * @brief Zero-copy callback delivery for every complete frame currently buffered.
     *        The VwpFrameView is valid for the duration of `callback`.
     */
    [[nodiscard]] Status drain_views(
        const std::function<Status(const VwpFrameView&)>& callback);

    void reset() noexcept;

    [[nodiscard]] size_t buffered_bytes() const noexcept { return buffer_.size() - read_pos_; }
    [[nodiscard]] uint64_t total_frames_decoded() const noexcept { return frames_decoded_; }
    [[nodiscard]] uint64_t total_bytes_consumed() const noexcept { return bytes_consumed_; }

private:
    void maybe_compact() noexcept;

    VwpStreamDecoderOptions options_{};
    std::vector<uint8_t> buffer_;
    size_t read_pos_{0};
    uint64_t frames_decoded_{0};
    uint64_t bytes_consumed_{0};
};

// ============================================================================
// Typed VWP RPC Request & Response Payloads
// ============================================================================

struct VwpPingRequest {
    uint64_t nonce{0};
    Timestamp client_timestamp{0};
};

struct VwpPingResponse {
    uint64_t nonce{0};
    Timestamp server_timestamp{0};
};

struct VwpHandshakeRequest {
    uint8_t client_protocol_version{VWP_PROTOCOL_VERSION};
    uint32_t client_capabilities{VwpCapabilities::All};
    std::string client_name;
};

struct VwpHandshakeResponse {
    uint8_t server_protocol_version{VWP_PROTOCOL_VERSION};
    uint32_t negotiated_capabilities{VwpCapabilities::All};
    uint32_t max_payload_bytes{VWP_DEFAULT_MAX_PAYLOAD_BYTES};
    std::string server_version;
};

struct VwpErrorPayload {
    StatusCode code{StatusCode::OK};
    std::string message;
};

/// Zero-copy view for high-frequency Put ingestion directly off the wire buffer.
struct VwpPutRequestView {
    uint64_t series_id{0};
    Timestamp timestamp{0};
    uint64_t txn_id{0}; ///< 0 = auto-commit single-operation transaction
    bool sync_wal{false};
    std::string_view value; ///< Zero-copy view into decoded frame buffer
};

struct VwpPutRequest {
    uint64_t series_id{0};
    Timestamp timestamp{0};
    uint64_t txn_id{0};
    bool sync_wal{false};
    std::string value;
};

struct VwpPutResponse {
    uint64_t commit_sequence{0};
};

struct VwpGetRequest {
    uint64_t series_id{0};
    Timestamp timestamp{0};
    uint64_t snapshot_sequence{std::numeric_limits<uint64_t>::max()};
    uint64_t txn_id{0};
};

struct VwpGetResponse {
    bool found{false};
    uint64_t sequence{0};
    std::string value;
};

struct VwpDeleteRequest {
    uint64_t series_id{0};
    Timestamp timestamp{0};
    uint64_t txn_id{0};
    bool sync_wal{false};
};

struct VwpBatchWriteRequest {
    uint64_t txn_id{0};
    bool sync_wal{false};
    std::vector<WriteBatchOp> ops;
};

struct VwpBatchWriteResponse {
    uint32_t applied_count{0};
    uint64_t commit_sequence{0};
};

struct VwpScanRequest {
    UserKey start_key{};
    UserKey end_key{std::numeric_limits<uint64_t>::max(),
                    std::numeric_limits<Timestamp>::max()};
    bool start_inclusive{true};
    bool end_inclusive{true};
    uint32_t offset{0};
    uint32_t limit{0};
    uint64_t snapshot_sequence{std::numeric_limits<uint64_t>::max()};
    uint64_t txn_id{0};
};

struct VwpScanResponse {
    std::vector<QueryResult> results;
    bool has_more{false};
};

struct VwpRollupRequest {
    uint64_t series_id{0};
    Timestamp start_ts{0};
    Timestamp end_ts{std::numeric_limits<Timestamp>::max()};
    Timestamp window_size{0};
    Timestamp slide_interval{0};
    Timestamp alignment_offset{0};
    double rate_unit_ns{1'000'000'000.0};
    RateMode rate_mode{RateMode::LinearSlope};
    FillPolicy fill_policy{FillPolicy::Skip};
    ValueEncoding encoding{ValueEncoding::Float64LE};
    uint64_t snapshot_sequence{std::numeric_limits<uint64_t>::max()};
};

struct VwpRollupResponse {
    std::vector<RollupBucket> buckets;
};

struct VwpTelemetryIngestRequest {
    uint64_t series_id{0};
    uint64_t txn_id{0};
    bool sync_wal{false};
    bool use_gorilla_compression{true};
    std::vector<DataPoint> points;
};

struct VwpTelemetryIngestResponse {
    uint32_t ingested_count{0};
    uint64_t commit_sequence{0};
};

struct VwpVectorSearchRequest {
    std::vector<float> query_vector;
    uint32_t top_k{10};
    bool override_metric{false};
    MetricType metric{MetricType::L2Distance};
    uint32_t ef_search{0};
    uint32_t ivf_nprobe{0};
    bool has_time_window{false};
    TemporalWindow time_window{};
    std::vector<uint64_t> series_ids;
    uint64_t required_tag_mask{0};
    uint64_t excluded_tag_mask{0};
    HybridExecutionStrategy strategy{HybridExecutionStrategy::Auto};
    HybridScoreMode score_mode{HybridScoreMode::VectorDistanceOnly};
};

struct VwpVectorSearchResponse {
    HybridExecutionStrategy strategy_used{HybridExecutionStrategy::PreFilterExactScan};
    double latency_us{0.0};
    std::vector<HybridSearchResult> results;
};

struct VwpTxnBeginRequest {
    IsolationLevel isolation{IsolationLevel::SnapshotIsolation};
    ConcurrencyMode concurrency{ConcurrencyMode::Optimistic};
    bool read_only{false};
    uint64_t lock_timeout_ms{0};
};

struct VwpTxnBeginResponse {
    uint64_t txn_id{0};
    uint64_t start_sequence{0};
};

struct VwpTxnControlRequest {
    uint64_t txn_id{0};
};

struct VwpTxnCommitResponse {
    uint64_t commit_sequence{0};
};

struct VwpStatsResponse {
    uint64_t published_sequence{0};
    uint64_t active_transactions{0};
    uint64_t active_snapshots{0};
    uint64_t frames_routed{0};
    uint64_t wire_bytes_in{0};
    uint64_t wire_bytes_out{0};
};

// Typed payload serialization & deserialization helpers
void encode_payload(const VwpPingRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpPingRequest& out);

void encode_payload(const VwpPingResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpPingResponse& out);

void encode_payload(const VwpHandshakeRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpHandshakeRequest& out);

void encode_payload(const VwpHandshakeResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpHandshakeResponse& out);

void encode_payload(const VwpErrorPayload& err, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpErrorPayload& out);

void encode_payload(const VwpPutRequest& req, std::vector<uint8_t>& out);
void encode_payload(const VwpPutRequestView& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload_view(std::span<const uint8_t> bytes, VwpPutRequestView& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpPutRequest& out);

void encode_payload(const VwpPutResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpPutResponse& out);

void encode_payload(const VwpGetRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpGetRequest& out);

void encode_payload(const VwpGetResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpGetResponse& out);

void encode_payload(const VwpDeleteRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpDeleteRequest& out);

void encode_payload(const VwpBatchWriteRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpBatchWriteRequest& out);

void encode_payload(const VwpBatchWriteResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpBatchWriteResponse& out);

void encode_payload(const VwpScanRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpScanRequest& out);

void encode_payload(const VwpScanResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpScanResponse& out);

void encode_payload(const VwpRollupRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpRollupRequest& out);

void encode_payload(const VwpRollupResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpRollupResponse& out);

[[nodiscard]] Status encode_payload(const VwpTelemetryIngestRequest& req,
                                    std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes,
                                    VwpTelemetryIngestRequest& out);

void encode_payload(const VwpTelemetryIngestResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes,
                                    VwpTelemetryIngestResponse& out);

void encode_payload(const VwpVectorSearchRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpVectorSearchRequest& out);

void encode_payload(const VwpVectorSearchResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpVectorSearchResponse& out);

void encode_payload(const VwpTxnBeginRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpTxnBeginRequest& out);

void encode_payload(const VwpTxnBeginResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpTxnBeginResponse& out);

void encode_payload(const VwpTxnControlRequest& req, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpTxnControlRequest& out);

void encode_payload(const VwpTxnCommitResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpTxnCommitResponse& out);

void encode_payload(const VwpStatsResponse& resp, std::vector<uint8_t>& out);
[[nodiscard]] Status decode_payload(std::span<const uint8_t> bytes, VwpStatsResponse& out);

// ============================================================================
// Request Router & Full VortexDB Engine Wire Dispatcher
// ============================================================================

/**
 * @brief Execution context passed into registered VwpRouter handlers.
 */
struct VwpRequestContext {
    VwpFrameHeader header{};
    std::span<const uint8_t> payload{}; ///< Verified, decompressed request payload
    uint64_t connection_id{0};          ///< Caller-supplied socket/IPC session identifier
};

/**
 * @brief Response builder populated by VwpRouter handlers.
 */
struct VwpResponseBuilder {
    Status status{Status::OK()};
    VwpMessageType message_type{VwpMessageType::Response};
    std::vector<uint8_t> payload;
    VwpEncodeOptions encode_options{};
};

using VwpHandler = std::function<Status(const VwpRequestContext&, VwpResponseBuilder&)>;
using VwpMiddleware = std::function<Status(const VwpRequestContext&)>;

/**
 * @brief Thread-safe telemetry snapshot for VwpRouter.
 */
struct VwpRouterStats {
    uint64_t frames_received{0};
    uint64_t frames_sent{0};
    uint64_t requests_routed{0};
    uint64_t errors_returned{0};
    uint64_t unknown_opcodes{0};
    uint64_t checksum_or_decode_errors{0};
    uint64_t wire_bytes_in{0};
    uint64_t raw_bytes_in{0};
    uint64_t wire_bytes_out{0};
    uint64_t raw_bytes_out{0};
    uint64_t total_routing_latency_ns{0};

    [[nodiscard]] double inbound_compression_ratio() const noexcept {
        return raw_bytes_in == 0
                   ? 1.0
                   : static_cast<double>(wire_bytes_in) / static_cast<double>(raw_bytes_in);
    }

    [[nodiscard]] double outbound_compression_ratio() const noexcept {
        return raw_bytes_out == 0
                   ? 1.0
                   : static_cast<double>(wire_bytes_out) / static_cast<double>(raw_bytes_out);
    }
};

/**
 * @brief High-throughput opcode-based VWP Request Router with middleware hooks,
 *        pipelined stream batching, automatic error framing, and wire telemetry.
 */
class VwpRouter {
public:
    explicit VwpRouter(VwpEncodeOptions default_response_options = {}) noexcept;

    /**
     * @brief Register (or replace) a handler for `opcode`.
     */
    void register_handler(VwpOpcode opcode, VwpHandler handler);

    /**
     * @brief Register a pre-dispatch middleware guard (e.g., auth, quota, audit).
     *        Returning a non-OK Status short-circuits dispatch and emits a VwpMessageType::Error frame.
     */
    void add_middleware(VwpMiddleware middleware);

    [[nodiscard]] bool has_handler(VwpOpcode opcode) const;
    [[nodiscard]] size_t handler_count() const;

    /**
     * @brief Route a single verified, decompressed VwpDecodedFrame and append the encoded
     *        Response/Error frame to `out_response_bytes`.
     */
    [[nodiscard]] Status dispatch_frame(const VwpDecodedFrame& frame,
                                        std::vector<uint8_t>& out_response_bytes,
                                        uint64_t connection_id = 0,
                                        bool append = true) const;

    /**
     * @brief Feed arbitrary raw TCP/IPC bytes into `decoder`, route every complete pipelined
     *        request frame, and append all encoded response frames into `out_response_bytes`.
     * @param out_frames_processed Optional count of frames dispatched during this call.
     */
    [[nodiscard]] Status process_stream_chunk(VwpStreamDecoder& decoder,
                                              std::span<const uint8_t> incoming,
                                              std::vector<uint8_t>& out_response_bytes,
                                              uint64_t connection_id = 0,
                                              size_t* out_frames_processed = nullptr) const;

    [[nodiscard]] VwpRouterStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct AtomicStats {
        std::atomic<uint64_t> frames_received{0};
        std::atomic<uint64_t> frames_sent{0};
        std::atomic<uint64_t> requests_routed{0};
        std::atomic<uint64_t> errors_returned{0};
        std::atomic<uint64_t> unknown_opcodes{0};
        std::atomic<uint64_t> checksum_or_decode_errors{0};
        std::atomic<uint64_t> wire_bytes_in{0};
        std::atomic<uint64_t> raw_bytes_in{0};
        std::atomic<uint64_t> wire_bytes_out{0};
        std::atomic<uint64_t> raw_bytes_out{0};
        std::atomic<uint64_t> total_routing_latency_ns{0};
    };

    VwpEncodeOptions default_response_options_{};
    mutable std::mutex table_mutex_;
    std::unordered_map<uint16_t, VwpHandler> handlers_;
    std::vector<VwpMiddleware> middlewares_;
    mutable AtomicStats stats_{};
};

/**
 * @brief Engine bindings for VwpEngineDispatcher (any subset may be non-null).
 */
struct VwpEngineBindings {
    TransactionManager* transaction_manager{nullptr};
    const QueryEngine* query_engine{nullptr};
    const RollupEngine* rollup_engine{nullptr};
    const HybridQueryPlanner* hybrid_planner{nullptr};
    std::string server_version{"0.23.0"};
    VwpEncodeOptions response_options{};
};

/**
 * @brief Ready-to-use VortexDB Wire Protocol RPC Dispatcher connecting VwpRouter
 *        to TransactionManager (ACID MVCC + stateful sessions), QueryEngine,
 *        RollupEngine, Gorilla Telemetry Ingest, and HybridQueryPlanner.
 */
class VwpEngineDispatcher {
public:
    explicit VwpEngineDispatcher(VwpEngineBindings bindings);
    ~VwpEngineDispatcher();

    VwpEngineDispatcher(const VwpEngineDispatcher&) = delete;
    VwpEngineDispatcher& operator=(const VwpEngineDispatcher&) = delete;

    [[nodiscard]] VwpRouter& router() noexcept { return router_; }
    [[nodiscard]] const VwpRouter& router() const noexcept { return router_; }

    /**
     * @brief Abort and clean up all open stateful transactions belonging to `connection_id`
     *        (e.g., on client socket disconnect).
     * @return Number of active transactions rolled back.
     */
    size_t close_connection_sessions(uint64_t connection_id);

    /**
     * @brief Number of currently open stateful wire transactions across all connections.
     */
    [[nodiscard]] size_t open_session_txn_count() const;

private:
    struct ActiveSessionTxn {
        uint64_t connection_id{0};
        std::mutex txn_mutex;
        std::unique_ptr<Transaction> txn;
    };

    void register_builtin_handlers();
    [[nodiscard]] Status lookup_session_txn(uint64_t txn_id,
                                            uint64_t connection_id,
                                            std::shared_ptr<ActiveSessionTxn>& out_entry) const;
    [[nodiscard]] Status take_session_txn(uint64_t txn_id,
                                          uint64_t connection_id,
                                          std::shared_ptr<ActiveSessionTxn>& out_entry);

    VwpEngineBindings bindings_{};
    VwpRouter router_;

    mutable std::mutex session_mutex_;
    std::unordered_map<uint64_t, std::shared_ptr<ActiveSessionTxn>> session_txns_;
};

} // namespace vortex
