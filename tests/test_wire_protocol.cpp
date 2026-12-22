#include "vortex/vortex.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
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

bool approx_eq(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) <= tol;
}

// Helper to roundtrip a single request frame through a VwpRouter and decode the response frame.
vortex::VwpDecodedFrame rpc_call(const vortex::VwpRouter& router,
                                 vortex::VwpOpcode opcode,
                                 uint64_t request_id,
                                 const std::vector<uint8_t>& req_payload,
                                 uint64_t connection_id = 1,
                                 const vortex::VwpEncodeOptions& enc_opts = {}) {
    using namespace vortex;
    std::vector<uint8_t> req_wire;
    VORTEX_CHECK(encode_vwp_frame(VwpMessageType::Request, opcode, request_id,
                                  StatusCode::OK, req_payload, req_wire, enc_opts)
                     .ok());

    VwpStreamDecoder server_dec;
    std::vector<uint8_t> resp_wire;
    size_t processed = 0;
    VORTEX_CHECK(router.process_stream_chunk(server_dec, req_wire, resp_wire,
                                             connection_id, &processed)
                     .ok());
    VORTEX_CHECK(processed == 1);

    VwpStreamDecoder client_dec;
    VORTEX_CHECK(client_dec.append(resp_wire).ok());
    VwpDecodedFrame resp_frame;
    VORTEX_CHECK(client_dec.next_frame(resp_frame).ok());
    VORTEX_CHECK(resp_frame.header.request_id == request_id);
    VORTEX_CHECK(resp_frame.header.opcode == opcode);
    return resp_frame;
}

// ============================================================================
// Test 1: 32-Byte Header Framing, Zero-Copy Wire Views & CRC32-C Integrity
// ============================================================================
void test_header_framing_zero_copy_views_and_checksums() {
    using namespace vortex;

    VwpPutRequest put_req;
    put_req.series_id = 42;
    put_req.timestamp = 1'700'000'000'123ULL;
    put_req.txn_id = 7;
    put_req.sync_wal = true;
    put_req.value = "zero_copy_sensor_reading_98.6";

    std::vector<uint8_t> raw_payload;
    encode_payload(put_req, raw_payload);

    std::vector<uint8_t> wire_frame;
    VwpEncodeOptions enc_opts;
    enc_opts.compression = VwpCompression::None;
    enc_opts.enable_checksum = true;
    enc_opts.extra_flags = VwpFlags::ExpectAck | VwpFlags::SyncWal;

    VORTEX_CHECK(encode_vwp_frame(VwpMessageType::Request, VwpOpcode::Put, 9001,
                                  StatusCode::OK, raw_payload, wire_frame, enc_opts)
                     .ok());
    VORTEX_CHECK(wire_frame.size() == VWP_HEADER_SIZE + raw_payload.size());
    VORTEX_CHECK(wire_frame[0] == 'V' && wire_frame[1] == 'W' &&
                 wire_frame[2] == 'P' && wire_frame[3] == '1');

    // Zero-copy view points directly into wire_frame memory!
    VwpFrameView view;
    size_t consumed = 0;
    VORTEX_CHECK(decode_vwp_frame_view(wire_frame, view, &consumed, true).ok());
    VORTEX_CHECK(consumed == wire_frame.size());
    VORTEX_CHECK(view.header.version == VWP_PROTOCOL_VERSION);
    VORTEX_CHECK(view.header.message_type == VwpMessageType::Request);
    VORTEX_CHECK(view.header.opcode == VwpOpcode::Put);
    VORTEX_CHECK(view.header.request_id == 9001);
    VORTEX_CHECK(view.header.has_checksum());
    VORTEX_CHECK(!view.header.is_compressed());
    VORTEX_CHECK((view.header.flags & VwpFlags::SyncWal) != 0);
    VORTEX_CHECK(view.wire_payload.data() == wire_frame.data() + VWP_HEADER_SIZE);

    // Zero-copy Put view string_view points directly inside wire_frame!
    VwpPutRequestView put_view;
    VORTEX_CHECK(decode_payload_view(view.wire_payload, put_view).ok());
    VORTEX_CHECK(put_view.series_id == 42);
    VORTEX_CHECK(put_view.timestamp == 1'700'000'000'123ULL);
    VORTEX_CHECK(put_view.txn_id == 7);
    VORTEX_CHECK(put_view.sync_wal == true);
    VORTEX_CHECK(put_view.value == "zero_copy_sensor_reading_98.6");
    const auto* val_ptr = reinterpret_cast<const uint8_t*>(put_view.value.data());
    VORTEX_CHECK(val_ptr >= wire_frame.data() && val_ptr < wire_frame.data() + wire_frame.size());

    // Corruption detection: bad magic, bad version, header bitflip, payload bitflip, max limit.
    {
        auto bad_magic = wire_frame;
        bad_magic[0] = 'X';
        VORTEX_CHECK(decode_vwp_frame_view(bad_magic, view).code() == StatusCode::Corruption);

        auto bad_ver = wire_frame;
        bad_ver[4] = 99;
        VORTEX_CHECK(decode_vwp_frame_view(bad_ver, view).code() == StatusCode::Corruption);

        auto hdr_flip = wire_frame;
        hdr_flip[12] ^= 0x01; // Flip bit in request_id
        VORTEX_CHECK(decode_vwp_frame_view(hdr_flip, view).code() == StatusCode::Corruption);

        auto payload_flip = wire_frame;
        payload_flip.back() ^= 0x80; // Flip bit in payload
        VORTEX_CHECK(decode_vwp_frame_view(payload_flip, view).code() == StatusCode::Corruption);

        // Enforce strict max_payload_bytes DoS protection.
        VORTEX_CHECK(decode_vwp_frame_view(wire_frame, view, nullptr, true, 8).code() ==
                     StatusCode::Corruption);
    }

    // Checksum-disabled fast path for trusted loopback IPC.
    {
        VwpEncodeOptions no_crc;
        no_crc.enable_checksum = false;
        std::vector<uint8_t> ipc_wire;
        VORTEX_CHECK(encode_vwp_frame(VwpMessageType::Heartbeat, VwpOpcode::Ping, 1,
                                      StatusCode::OK, raw_payload, ipc_wire, no_crc)
                         .ok());
        VwpFrameView ipc_view;
        VORTEX_CHECK(decode_vwp_frame_view(ipc_wire, ipc_view, nullptr, true).ok());
        VORTEX_CHECK(!ipc_view.header.has_checksum());
        VORTEX_CHECK(ipc_view.header.checksum == 0);
    }

    std::cout << "[PASS] test_header_framing_zero_copy_views_and_checksums" << std::endl;
}

// ============================================================================
// Test 2: Built-In LZ77 Block Compression & Gorilla Time-Series Wire Codec
// ============================================================================
void test_lz77_and_gorilla_wire_compression() {
    using namespace vortex;

    // 2A. Edge sizes (0, 1, 7, 11, 12, 64 bytes).
    for (size_t sz : {size_t{0}, size_t{1}, size_t{7}, size_t{11}, size_t{12}, size_t{64}}) {
        std::vector<uint8_t> input(sz);
        for (size_t i = 0; i < sz; ++i) {
            input[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFFu);
        }
        std::vector<uint8_t> comp, decomp;
        VORTEX_CHECK(vwp_compress_lz77(input, comp).ok());
        VORTEX_CHECK(vwp_decompress_lz77(comp, static_cast<uint32_t>(sz), decomp).ok());
        VORTEX_CHECK(decomp == input);
    }

    // 2B. High-compression repetitive JSON/telemetry payload (>85% savings) & overlapping RLE (>98%).
    {
        std::string json_batch;
        for (int i = 0; i < 200; ++i) {
            json_batch += "{\"sensor\":\"lidar_front_01\",\"status\":\"nominal\",\"temp_c\":42.50}\n";
        }
        std::span<const uint8_t> raw(
            reinterpret_cast<const uint8_t*>(json_batch.data()), json_batch.size());

        VwpEncodeOptions opts;
        opts.compression = VwpCompression::Lz77;
        opts.compression_threshold = 64;

        std::vector<uint8_t> wire;
        VORTEX_CHECK(encode_vwp_frame(VwpMessageType::Request, VwpOpcode::BatchWrite, 10,
                                      StatusCode::OK, raw, wire, opts)
                         .ok());

        VwpFrameView view;
        VORTEX_CHECK(decode_vwp_frame_view(wire, view).ok());
        VORTEX_CHECK(view.header.is_compressed());
        VORTEX_CHECK(view.header.compression == VwpCompression::Lz77);
        VORTEX_CHECK(view.header.raw_length == raw.size());
        VORTEX_CHECK(view.header.payload_length < raw.size() / 6); // >83% compression!

        VwpDecodedFrame decoded;
        VORTEX_CHECK(materialize_vwp_frame(view, decoded).ok());
        VORTEX_CHECK(decoded.payload.size() == raw.size());
        VORTEX_CHECK(std::equal(decoded.payload.begin(), decoded.payload.end(), raw.begin()));

        // Extreme RLE run (overlapping offset == 1 match of 10,000 bytes).
        std::vector<uint8_t> rle_in(10'000, static_cast<uint8_t>('A'));
        std::vector<uint8_t> rle_comp, rle_out;
        VORTEX_CHECK(vwp_compress_lz77(rle_in, rle_comp).ok());
        VORTEX_CHECK(rle_comp.size() < 100); // >99% compression!
        VORTEX_CHECK(vwp_decompress_lz77(rle_comp, 10'000, rle_out).ok());
        VORTEX_CHECK(rle_out == rle_in);
    }

    // 2C. Incompressible pseudo-random payload automatically falls back to VwpCompression::None.
    {
        std::vector<uint8_t> random_buf(1024);
        uint64_t rng = 0xDEADBEEFCAFEBABEULL;
        for (size_t i = 0; i < random_buf.size(); ++i) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            random_buf[i] = static_cast<uint8_t>((rng * 0x2545F4914F6CDD1DULL) >> 56);
        }

        VwpEncodeOptions opts;
        opts.compression = VwpCompression::Lz77;
        opts.compression_threshold = 64;
        std::vector<uint8_t> wire;
        VORTEX_CHECK(encode_vwp_frame(VwpMessageType::Request, VwpOpcode::Put, 11,
                                      StatusCode::OK, random_buf, wire, opts)
                         .ok());
        VwpFrameView view;
        VORTEX_CHECK(decode_vwp_frame_view(wire, view).ok());
        VORTEX_CHECK(!view.header.is_compressed());
        VORTEX_CHECK(view.header.compression == VwpCompression::None);
        VORTEX_CHECK(view.header.payload_length == random_buf.size());
    }

    // 2D. LZ77 decompressor corruption & zip-bomb rejection.
    {
        std::vector<uint8_t> out;
        // Invalid offset == 0
        const uint8_t bad_offset0[] = {0x10, 'A', 0x00, 0x00};
        VORTEX_CHECK(vwp_decompress_lz77(bad_offset0, 10, out).code() == StatusCode::Corruption);
        // Offset > output size
        const uint8_t bad_offset_oob[] = {0x10, 'A', 0x05, 0x00};
        VORTEX_CHECK(vwp_decompress_lz77(bad_offset_oob, 10, out).code() == StatusCode::Corruption);
        // Zip-bomb limit
        const uint8_t tiny[] = {0x10, 'A'};
        VORTEX_CHECK(vwp_decompress_lz77(tiny, 1'000'000, out, 1024).code() ==
                     StatusCode::Corruption);
    }

    // 2E. Gorilla Time-Series wire compression (>80% reduction on telemetry stream).
    {
        std::vector<DataPoint> pts;
        pts.reserve(500);
        for (int i = 0; i < 500; ++i) {
            const Timestamp ts = 1'700'000'000'000ULL + static_cast<Timestamp>(i) * 1'000'000ULL;
            // Smooth sensor reading with occasional step change
            const double val = 24.5 + static_cast<double>(i / 50) * 0.25;
            pts.push_back(DataPoint{ts, val});
        }
        std::vector<uint8_t> gorilla_wire;
        VORTEX_CHECK(vwp_compress_gorilla_points(pts, gorilla_wire).ok());
        const size_t raw_bytes = pts.size() * 16; // 8B ts + 8B double = 8000 bytes
        VORTEX_CHECK(gorilla_wire.size() < raw_bytes / 5); // >80% wire compression!

        std::vector<DataPoint> decoded;
        VORTEX_CHECK(vwp_decompress_gorilla_points(gorilla_wire, decoded).ok());
        VORTEX_CHECK(decoded.size() == pts.size());
        for (size_t i = 0; i < pts.size(); ++i) {
            VORTEX_CHECK(decoded[i].timestamp == pts[i].timestamp);
            VORTEX_CHECK(decoded[i].value == pts[i].value);
        }
    }

    std::cout << "[PASS] test_lz77_and_gorilla_wire_compression" << std::endl;
}

// ============================================================================
// Test 3: Incremental Stream Decoder (1-Byte Trickles, Split Headers & Pipelining)
// ============================================================================
void test_stream_decoder_fragmentation_and_pipelining() {
    using namespace vortex;

    // Build a coalesced wire stream of 12 mixed frames (compressed + uncompressed).
    std::vector<uint8_t> stream;
    std::vector<std::string> expected_payloads;
    for (uint64_t i = 0; i < 12; ++i) {
        std::string body = (i % 2 == 0)
                               ? std::string(400, static_cast<char>('A' + (i % 26)))
                               : ("short_msg_" + std::to_string(i));
        expected_payloads.push_back(body);

        VwpEncodeOptions opts;
        opts.compression = (i % 2 == 0) ? VwpCompression::Lz77 : VwpCompression::None;
        opts.compression_threshold = 64;
        std::span<const uint8_t> raw(
            reinterpret_cast<const uint8_t*>(body.data()), body.size());
        VORTEX_CHECK(encode_vwp_frame(VwpMessageType::Request, VwpOpcode::Put, 100 + i,
                                      StatusCode::OK, raw, stream, opts, /*append=*/true)
                         .ok());
    }

    // 3A. Feed 1 byte at a time (worst-case TCP trickle fragmentation).
    {
        VwpStreamDecoder dec;
        std::vector<VwpDecodedFrame> decoded_frames;
        for (size_t pos = 0; pos < stream.size(); ++pos) {
            VORTEX_CHECK(dec.append(std::span<const uint8_t>(stream.data() + pos, 1)).ok());
            VwpDecodedFrame frame;
            Status st = dec.next_frame(frame);
            if (st.ok()) {
                decoded_frames.push_back(std::move(frame));
            } else {
                VORTEX_CHECK(st.code() == StatusCode::EndOfIteration);
            }
        }
        VORTEX_CHECK(decoded_frames.size() == 12);
        VORTEX_CHECK(dec.buffered_bytes() == 0);
        VORTEX_CHECK(dec.total_frames_decoded() == 12);
        VORTEX_CHECK(dec.total_bytes_consumed() == stream.size());

        for (size_t i = 0; i < 12; ++i) {
            VORTEX_CHECK(decoded_frames[i].header.request_id == 100 + i);
            std::string got(reinterpret_cast<const char*>(decoded_frames[i].payload.data()),
                            decoded_frames[i].payload.size());
            VORTEX_CHECK(got == expected_payloads[i]);
        }
    }

    // 3B. Zero-copy drain_views() with odd chunk sizes splitting headers and payloads.
    {
        VwpStreamDecoder dec;
        size_t view_count = 0;
        const size_t chunk_sizes[] = {5, 19, 13, 37, 111, 250};
        size_t pos = 0;
        size_t ci = 0;
        while (pos < stream.size()) {
            const size_t n = std::min(chunk_sizes[ci % 6], stream.size() - pos);
            ++ci;
            VORTEX_CHECK(dec.append(std::span<const uint8_t>(stream.data() + pos, n)).ok());
            pos += n;

            VORTEX_CHECK(dec.drain_views([&](const VwpFrameView& v) -> Status {
                VORTEX_CHECK(v.header.request_id == 100 + view_count);
                ++view_count;
                return Status::OK();
            }).ok());
        }
        VORTEX_CHECK(view_count == 12);
        VORTEX_CHECK(dec.buffered_bytes() == 0);
    }

    // 3C. Buffer capacity DoS protection.
    {
        VwpStreamDecoderOptions small_opts;
        small_opts.max_buffer_bytes = 64;
        VwpStreamDecoder dec(small_opts);
        std::vector<uint8_t> big(128, 0);
        VORTEX_CHECK(dec.append(big).code() == StatusCode::OutOfMemory);
    }

    std::cout << "[PASS] test_stream_decoder_fragmentation_and_pipelining" << std::endl;
}

// ============================================================================
// Test 4: VwpRouter Middleware, Custom Opcodes, Unknown Opcodes & Pipelining
// ============================================================================
void test_router_middleware_unknown_opcodes_and_error_envelopes() {
    using namespace vortex;

    VwpRouter router;
    constexpr VwpOpcode kEchoOp = static_cast<VwpOpcode>(static_cast<uint16_t>(VwpOpcode::CustomBase) + 1);

    // Middleware blocks connection_id == 999 (simulated unauthorized client).
    router.add_middleware([](const VwpRequestContext& ctx) -> Status {
        if (ctx.connection_id == 999) {
            return Status::InvalidArgument("Unauthorized connection");
        }
        return Status::OK();
    });

    router.register_handler(
        kEchoOp,
        [](const VwpRequestContext& ctx, VwpResponseBuilder& resp) -> Status {
            resp.payload.assign(ctx.payload.begin(), ctx.payload.end());
            return Status::OK();
        });
    VORTEX_CHECK(router.has_handler(kEchoOp));
    VORTEX_CHECK(router.handler_count() == 1);

    // Authorized custom opcode succeeds.
    {
        std::vector<uint8_t> payload = {'h', 'i', '!'};
        VwpDecodedFrame resp = rpc_call(router, kEchoOp, 55, payload, /*conn=*/1);
        VORTEX_CHECK(resp.header.message_type == VwpMessageType::Response);
        VORTEX_CHECK(resp.header.status_code == StatusCode::OK);
        VORTEX_CHECK(resp.payload == payload);
    }

    // Blocked by middleware -> VwpMessageType::Error envelope.
    {
        std::vector<uint8_t> payload = {'x'};
        VwpDecodedFrame resp = rpc_call(router, kEchoOp, 56, payload, /*conn=*/999);
        VORTEX_CHECK(resp.header.message_type == VwpMessageType::Error);
        VORTEX_CHECK(resp.header.status_code == StatusCode::InvalidArgument);
        VwpErrorPayload err;
        VORTEX_CHECK(decode_payload(resp.payload, err).ok());
        VORTEX_CHECK(err.code == StatusCode::InvalidArgument);
        VORTEX_CHECK(err.message == "Unauthorized connection");
    }

    // Unknown opcode -> StatusCode::NotSupported Error envelope.
    {
        constexpr VwpOpcode kMissing = static_cast<VwpOpcode>(0x9999);
        VwpDecodedFrame resp = rpc_call(router, kMissing, 57, {}, /*conn=*/1);
        VORTEX_CHECK(resp.header.message_type == VwpMessageType::Error);
        VORTEX_CHECK(resp.header.status_code == StatusCode::NotSupported);
    }

    // Pipelined multi-request chunk processed in one call.
    {
        std::vector<uint8_t> batch_in;
        for (uint64_t id = 1; id <= 8; ++id) {
            std::string s = "pipe_" + std::to_string(id);
            VORTEX_CHECK(encode_vwp_frame(
                             VwpMessageType::Request, kEchoOp, 500 + id, StatusCode::OK,
                             std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s.data()),
                                                      s.size()),
                             batch_in, {}, /*append=*/true)
                             .ok());
        }

        VwpStreamDecoder srv_dec;
        std::vector<uint8_t> batch_out;
        size_t handled = 0;
        VORTEX_CHECK(router.process_stream_chunk(srv_dec, batch_in, batch_out, 1, &handled).ok());
        VORTEX_CHECK(handled == 8);

        VwpStreamDecoder cli_dec;
        VORTEX_CHECK(cli_dec.append(batch_out).ok());
        for (uint64_t id = 1; id <= 8; ++id) {
            VwpDecodedFrame rf;
            VORTEX_CHECK(cli_dec.next_frame(rf).ok());
            VORTEX_CHECK(rf.header.request_id == 500 + id);
            std::string got(reinterpret_cast<const char*>(rf.payload.data()), rf.payload.size());
            VORTEX_CHECK(got == "pipe_" + std::to_string(id));
        }
    }

    const auto st = router.stats();
    VORTEX_CHECK(st.frames_received == 11);
    VORTEX_CHECK(st.frames_sent == 11);
    VORTEX_CHECK(st.unknown_opcodes == 1);
    VORTEX_CHECK(st.errors_returned == 2);

    std::cout << "[PASS] test_router_middleware_unknown_opcodes_and_error_envelopes" << std::endl;
}

// ============================================================================
// Test 5: VwpEngineDispatcher — Handshake, CRUD, Scan & Stateful ACID MVCC Sessions
// ============================================================================
void test_engine_dispatcher_end_to_end_mvcc_sessions_and_disconnect_cleanup() {
    using namespace vortex;

    FlushCoordinator fc;
    QueryEngine qe(&fc, nullptr);
    TransactionManager tm(&fc, nullptr, &qe);

    VwpEngineBindings bindings;
    bindings.transaction_manager = &tm;
    bindings.query_engine = &qe;
    bindings.server_version = VORTEX_VERSION;
    bindings.response_options.compression = VwpCompression::Lz77;
    bindings.response_options.compression_threshold = 64;

    VwpEngineDispatcher dispatcher(bindings);
    const VwpRouter& router = dispatcher.router();

    // 5A. Ping & Handshake negotiation.
    {
        std::vector<uint8_t> p;
        encode_payload(VwpPingRequest{0xABCD1234ULL, 12345}, p);
        auto rf = rpc_call(router, VwpOpcode::Ping, 1, p);
        VwpPingResponse pr;
        VORTEX_CHECK(decode_payload(rf.payload, pr).ok());
        VORTEX_CHECK(pr.nonce == 0xABCD1234ULL);

        encode_payload(VwpHandshakeRequest{VWP_PROTOCOL_VERSION, VwpCapabilities::All, "vortex-cli"}, p);
        auto hf = rpc_call(router, VwpOpcode::Handshake, 2, p);
        VwpHandshakeResponse hr;
        VORTEX_CHECK(decode_payload(hf.payload, hr).ok());
        VORTEX_CHECK(hr.server_protocol_version == VWP_PROTOCOL_VERSION);
        VORTEX_CHECK((hr.negotiated_capabilities & VwpCapabilities::AcidMvcc) != 0);
        VORTEX_CHECK((hr.negotiated_capabilities & VwpCapabilities::CompressionLz77) != 0);
        VORTEX_CHECK(hr.server_version == VORTEX_VERSION);
    }

    // 5B. Auto-commit Put, BatchWrite, Get, Scan (with pagination & LZ77 response compression), Delete.
    {
        std::vector<uint8_t> p;
        encode_payload(VwpPutRequest{1, 10, 0, false, "v_10"}, p);
        auto pf = rpc_call(router, VwpOpcode::Put, 10, p);
        VwpPutResponse pr;
        VORTEX_CHECK(decode_payload(pf.payload, pr).ok());
        VORTEX_CHECK(pr.commit_sequence == 1);

        VwpBatchWriteRequest bwr;
        for (uint64_t ts = 20; ts <= 100; ts += 10) {
            bwr.ops.push_back(WriteBatchOp{1, ts, EntryType::Put, "telemetry_payload_value_" + std::to_string(ts)});
        }
        encode_payload(bwr, p);
        auto bf = rpc_call(router, VwpOpcode::BatchWrite, 11, p);
        VwpBatchWriteResponse bresp;
        VORTEX_CHECK(decode_payload(bf.payload, bresp).ok());
        VORTEX_CHECK(bresp.applied_count == 9);
        VORTEX_CHECK(bresp.commit_sequence == 2);

        // Scan with limit=5 -> verifies has_more == true and compressed response.
        VwpScanRequest sreq;
        sreq.start_key = UserKey{1, 0};
        sreq.end_key = UserKey{1, 200};
        sreq.limit = 5;
        encode_payload(sreq, p);
        auto sf = rpc_call(router, VwpOpcode::Scan, 12, p);
        VwpScanResponse sresp;
        VORTEX_CHECK(decode_payload(sf.payload, sresp).ok());
        VORTEX_CHECK(sresp.results.size() == 5);
        VORTEX_CHECK(sresp.has_more == true);
        VORTEX_CHECK(sresp.results[0].key.timestamp == 10);
        VORTEX_CHECK(sresp.results[4].key.timestamp == 50);

        // Delete key (1, 10) and confirm Get returns found=false.
        encode_payload(VwpDeleteRequest{1, 10, 0, false}, p);
        auto df = rpc_call(router, VwpOpcode::Delete, 13, p);
        VORTEX_CHECK(df.header.status_code == StatusCode::OK);

        encode_payload(VwpGetRequest{1, 10, std::numeric_limits<uint64_t>::max(), 0}, p);
        auto gf = rpc_call(router, VwpOpcode::Get, 14, p);
        VwpGetResponse gresp;
        VORTEX_CHECK(decode_payload(gf.payload, gresp).ok());
        VORTEX_CHECK(!gresp.found);
    }

    // 5C. Stateful MVCC Transaction over wire (RYOW + Isolation + Ownership Check + Commit).
    {
        std::vector<uint8_t> p;
        encode_payload(VwpTxnBeginRequest{IsolationLevel::Serializable, ConcurrencyMode::Optimistic, false, 0}, p);
        auto begin_f = rpc_call(router, VwpOpcode::TxnBegin, 20, p, /*conn=*/101);
        VwpTxnBeginResponse begin_r;
        VORTEX_CHECK(decode_payload(begin_f.payload, begin_r).ok());
        VORTEX_CHECK(begin_r.txn_id > 0);
        VORTEX_CHECK(dispatcher.open_session_txn_count() == 1);

        // Write inside session txn (conn 101).
        encode_payload(VwpPutRequest{9, 500, begin_r.txn_id, false, "mvcc_wire_secret"}, p);
        VORTEX_CHECK(rpc_call(router, VwpOpcode::Put, 21, p, /*conn=*/101).header.status_code == StatusCode::OK);

        // Conn 101 sees its own uncommitted write (RYOW).
        encode_payload(VwpGetRequest{9, 500, std::numeric_limits<uint64_t>::max(), begin_r.txn_id}, p);
        auto ryow_f = rpc_call(router, VwpOpcode::Get, 22, p, /*conn=*/101);
        VwpGetResponse ryow_r;
        VORTEX_CHECK(decode_payload(ryow_f.payload, ryow_r).ok());
        VORTEX_CHECK(ryow_r.found && ryow_r.value == "mvcc_wire_secret");

        // Conn 202 (outside txn) sees NO dirty read!
        encode_payload(VwpGetRequest{9, 500, std::numeric_limits<uint64_t>::max(), 0}, p);
        auto clean_f = rpc_call(router, VwpOpcode::Get, 23, p, /*conn=*/202);
        VwpGetResponse clean_r;
        VORTEX_CHECK(decode_payload(clean_f.payload, clean_r).ok());
        VORTEX_CHECK(!clean_r.found);

        // Conn 202 attempting to hijack conn 101's txn_id is rejected!
        encode_payload(VwpTxnControlRequest{begin_r.txn_id}, p);
        auto hijack_f = rpc_call(router, VwpOpcode::TxnCommit, 24, p, /*conn=*/202);
        VORTEX_CHECK(hijack_f.header.message_type == VwpMessageType::Error);
        VORTEX_CHECK(hijack_f.header.status_code == StatusCode::InvalidArgument);

        // Conn 101 commits cleanly.
        auto commit_f = rpc_call(router, VwpOpcode::TxnCommit, 25, p, /*conn=*/101);
        VORTEX_CHECK(commit_f.header.status_code == StatusCode::OK);
        VwpTxnCommitResponse commit_r;
        VORTEX_CHECK(decode_payload(commit_f.payload, commit_r).ok());
        VORTEX_CHECK(commit_r.commit_sequence > begin_r.start_sequence);
        VORTEX_CHECK(dispatcher.open_session_txn_count() == 0);

        // Now Conn 202 sees the committed write!
        encode_payload(VwpGetRequest{9, 500, std::numeric_limits<uint64_t>::max(), 0}, p);
        auto after_f = rpc_call(router, VwpOpcode::Get, 26, p, /*conn=*/202);
        VwpGetResponse after_r;
        VORTEX_CHECK(decode_payload(after_f.payload, after_r).ok());
        VORTEX_CHECK(after_r.found && after_r.value == "mvcc_wire_secret");
    }

    // 5D. Disconnect cleanup automatically rolls back abandoned transactions.
    {
        std::vector<uint8_t> p;
        encode_payload(VwpTxnBeginRequest{}, p);
        auto bf = rpc_call(router, VwpOpcode::TxnBegin, 30, p, /*conn=*/777);
        VwpTxnBeginResponse br;
        VORTEX_CHECK(decode_payload(bf.payload, br).ok());

        encode_payload(VwpPutRequest{9, 999, br.txn_id, false, "orphaned"}, p);
        VORTEX_CHECK(rpc_call(router, VwpOpcode::Put, 31, p, /*conn=*/777).header.status_code == StatusCode::OK);
        VORTEX_CHECK(dispatcher.open_session_txn_count() == 1);

        const size_t cleaned = dispatcher.close_connection_sessions(777);
        VORTEX_CHECK(cleaned == 1);
        VORTEX_CHECK(dispatcher.open_session_txn_count() == 0);
        VORTEX_CHECK(tm.stats().active_transactions == 0);

        encode_payload(VwpGetRequest{9, 999, std::numeric_limits<uint64_t>::max(), 0}, p);
        auto gf = rpc_call(router, VwpOpcode::Get, 32, p, /*conn=*/202);
        VwpGetResponse gr;
        VORTEX_CHECK(decode_payload(gf.payload, gr).ok());
        VORTEX_CHECK(!gr.found);
    }

    // 5E. Stats RPC reports live engine & wire counters.
    {
        auto sf = rpc_call(router, VwpOpcode::Stats, 40, {});
        VwpStatsResponse sr;
        VORTEX_CHECK(decode_payload(sf.payload, sr).ok());
        VORTEX_CHECK(sr.published_sequence == tm.published_sequence());
        VORTEX_CHECK(sr.frames_routed > 10);
        VORTEX_CHECK(sr.wire_bytes_in > 0 && sr.wire_bytes_out > 0);
    }

    fc.shutdown();
    std::cout << "[PASS] test_engine_dispatcher_end_to_end_mvcc_sessions_and_disconnect_cleanup"
              << std::endl;
}

// ============================================================================
// Test 6: Gorilla Telemetry Ingest + Rollup Analytics + Hybrid Vector Search RPC
// ============================================================================
void test_engine_dispatcher_gorilla_telemetry_rollup_and_hybrid_vector_rpc() {
    using namespace vortex;

    FlushCoordinator fc;
    QueryEngine qe(&fc, nullptr);
    RollupEngine rollup(&qe);
    TransactionManager tm(&fc, nullptr, &qe);

    // Build a small temporal VectorTable + HybridQueryPlanner.
    VectorTable vtable;
    VORTEX_CHECK(VectorTable::create(4, VectorPrecision::FP32, vtable, 16).ok());
    std::vector<TemporalVectorEntry> temporal_entries;
    for (uint32_t i = 0; i < 12; ++i) {
        std::vector<float> vec = {
            static_cast<float>(i),
            static_cast<float>(i) * 0.5f,
            1.0f,
            0.0f};
        const VectorId vid = 500 + i;
        const Timestamp ts = 1000 + static_cast<Timestamp>(i) * 100;
        VORTEX_CHECK(vtable.append(vid, VectorSpan(vec), ts).ok());
        TemporalVectorEntry te;
        te.timestamp = ts;
        te.series_id = (i % 2 == 0) ? 10 : 20;
        te.vector_id = vid;
        te.storage_slot = i;
        te.tag_bits = (i % 3 == 0) ? 0x1ULL : 0x2ULL;
        temporal_entries.push_back(te);
    }

    HybridPlannerSources hsources;
    hsources.vector_table = &vtable;
    hsources.query_engine = &qe;
    hsources.rollup_engine = &rollup;
    HybridQueryPlanner planner(hsources);
    for (const auto& te : temporal_entries) {
        planner.upsert_temporal_entry(te);
    }

    VwpEngineBindings bindings;
    bindings.transaction_manager = &tm;
    bindings.query_engine = &qe;
    bindings.rollup_engine = &rollup;
    bindings.hybrid_planner = &planner;
    bindings.response_options.compression = VwpCompression::Lz77;
    VwpEngineDispatcher dispatcher(bindings);
    const VwpRouter& router = dispatcher.router();

    // 6A. Ingest 200 Gorilla-compressed sensor telemetry points via VWP.
    {
        VwpTelemetryIngestRequest ingest_req;
        ingest_req.series_id = 77;
        ingest_req.use_gorilla_compression = true;
        for (int i = 0; i < 200; ++i) {
            // 20 buckets of 10 points each: ts in [0..199], values = 10.0 + bucket_index
            ingest_req.points.push_back(DataPoint{
                static_cast<Timestamp>(i),
                10.0 + static_cast<double>(i / 10)});
        }

        std::vector<uint8_t> gorilla_payload;
        VORTEX_CHECK(encode_payload(ingest_req, gorilla_payload).ok());
        // Raw uncompressed 200 points = 3200B; Gorilla payload must be dramatically smaller.
        VORTEX_CHECK(gorilla_payload.size() < 600);

        auto rf = rpc_call(router, VwpOpcode::TelemetryIngest, 100, gorilla_payload);
        VORTEX_CHECK(rf.header.status_code == StatusCode::OK);
        VwpTelemetryIngestResponse iresp;
        VORTEX_CHECK(decode_payload(rf.payload, iresp).ok());
        VORTEX_CHECK(iresp.ingested_count == 200);
        VORTEX_CHECK(iresp.commit_sequence == 1);
    }

    // 6B. Execute tumbling Rollup query over the wire against the ingested Gorilla data.
    {
        VwpRollupRequest rreq;
        rreq.series_id = 77;
        rreq.start_ts = 0;
        rreq.end_ts = 199;
        rreq.window_size = 10;
        rreq.slide_interval = 10;
        rreq.encoding = ValueEncoding::Float64LE;

        std::vector<uint8_t> p;
        encode_payload(rreq, p);
        auto rf = rpc_call(router, VwpOpcode::Rollup, 101, p);
        VORTEX_CHECK(rf.header.status_code == StatusCode::OK);

        VwpRollupResponse rresp;
        VORTEX_CHECK(decode_payload(rf.payload, rresp).ok());
        VORTEX_CHECK(rresp.buckets.size() == 20);
        VORTEX_CHECK(rresp.buckets[0].count == 10);
        VORTEX_CHECK(approx_eq(rresp.buckets[0].avg, 10.0));
        VORTEX_CHECK(approx_eq(rresp.buckets[19].avg, 29.0));
        VORTEX_CHECK(approx_eq(rresp.buckets[19].sum, 290.0));
    }

    // 6C. Execute filtered Hybrid Time-Series + Vector Similarity Search over VWP.
    {
        VwpVectorSearchRequest vreq;
        vreq.query_vector = {6.0f, 3.0f, 1.0f, 0.0f}; // Exact match for vector i=6 (vid=506, ts=1600)
        vreq.top_k = 3;
        vreq.has_time_window = true;
        vreq.time_window = TemporalWindow{1400, 1800, true, true}; // i=4..8
        vreq.series_ids = {10}; // Even i only -> i=4, 6, 8

        std::vector<uint8_t> p;
        encode_payload(vreq, p);
        auto vf = rpc_call(router, VwpOpcode::VectorSearch, 102, p);
        VORTEX_CHECK(vf.header.status_code == StatusCode::OK);

        VwpVectorSearchResponse vresp;
        VORTEX_CHECK(decode_payload(vf.payload, vresp).ok());
        VORTEX_CHECK(vresp.results.size() == 3);
        VORTEX_CHECK(vresp.results[0].vector_id == 506);
        VORTEX_CHECK(approx_eq(vresp.results[0].vector_distance, 0.0, 1e-5));
        for (const auto& hit : vresp.results) {
            VORTEX_CHECK(hit.series_id == 10);
            VORTEX_CHECK(hit.timestamp >= 1400 && hit.timestamp <= 1800);
        }
    }

    fc.shutdown();
    std::cout << "[PASS] test_engine_dispatcher_gorilla_telemetry_rollup_and_hybrid_vector_rpc"
              << std::endl;
}

// ============================================================================
// Test 7: Concurrent Multi-Client Pipelined & Fragmented VWP Stress Test
// ============================================================================
void test_concurrent_multiclient_wire_pipeline_stress() {
    using namespace vortex;

    FlushCoordinator fc;
    QueryEngine qe(&fc, nullptr);
    TransactionManager tm(&fc, nullptr, &qe);

    VwpEngineBindings bindings;
    bindings.transaction_manager = &tm;
    bindings.query_engine = &qe;
    bindings.response_options.compression = VwpCompression::Lz77;
    bindings.response_options.compression_threshold = 64;

    VwpEngineDispatcher dispatcher(bindings);
    const VwpRouter& router = dispatcher.router();

    constexpr size_t kClients = 4;
    constexpr size_t kOpsPerClient = 40;
    std::atomic<uint64_t> total_verified{0};

    std::vector<std::thread> threads;
    threads.reserve(kClients);
    for (size_t c = 0; c < kClients; ++c) {
        threads.emplace_back([&, c]() {
            const uint64_t conn_id = 1000 + c;
            const uint64_t series_id = 500 + c;
            VwpEncodeOptions enc;
            enc.compression = VwpCompression::Lz77;
            enc.compression_threshold = 64;

            // Pipeline a batch of Put frames in a fragmented stream per client.
            std::vector<uint8_t> req_stream;
            for (size_t i = 0; i < kOpsPerClient; ++i) {
                std::vector<uint8_t> payload;
                std::string val = "client_" + std::to_string(c) + "_payload_" +
                                  std::string(64, static_cast<char>('a' + (i % 26))) + "_" +
                                  std::to_string(i);
                encode_payload(VwpPutRequest{series_id, 1000 + i, 0, false, val}, payload);
                VORTEX_CHECK(encode_vwp_frame(VwpMessageType::Request, VwpOpcode::Put,
                                              conn_id * 1000 + i, StatusCode::OK, payload,
                                              req_stream, enc, /*append=*/true)
                                 .ok());
            }

            VwpStreamDecoder srv_dec;
            std::vector<uint8_t> resp_stream;
            size_t total_handled = 0;
            size_t pos = 0;
            while (pos < req_stream.size()) {
                const size_t chunk = std::min<size_t>(53, req_stream.size() - pos);
                size_t handled = 0;
                VORTEX_CHECK(router.process_stream_chunk(
                                       srv_dec,
                                       std::span<const uint8_t>(req_stream.data() + pos, chunk),
                                       resp_stream, conn_id, &handled)
                                 .ok());
                total_handled += handled;
                pos += chunk;
            }
            VORTEX_CHECK(total_handled == kOpsPerClient);

            // Verify every correlated response ID came back OK.
            VwpStreamDecoder cli_dec;
            VORTEX_CHECK(cli_dec.append(resp_stream).ok());
            for (size_t i = 0; i < kOpsPerClient; ++i) {
                VwpDecodedFrame rf;
                VORTEX_CHECK(cli_dec.next_frame(rf).ok());
                VORTEX_CHECK(rf.header.request_id == conn_id * 1000 + i);
                VORTEX_CHECK(rf.header.status_code == StatusCode::OK);
                total_verified.fetch_add(1, std::memory_order_relaxed);
            }

            // Read back via Scan RPC and validate exact key count.
            std::vector<uint8_t> sp;
            VwpScanRequest sreq;
            sreq.start_key = UserKey{series_id, 0};
            sreq.end_key = UserKey{series_id, 99999};
            encode_payload(sreq, sp);
            auto sf = rpc_call(router, VwpOpcode::Scan, conn_id * 1000 + 999, sp, conn_id, enc);
            VORTEX_CHECK(sf.header.status_code == StatusCode::OK);
            VwpScanResponse sresp;
            VORTEX_CHECK(decode_payload(sf.payload, sresp).ok());
            VORTEX_CHECK(sresp.results.size() == kOpsPerClient);
        });
    }

    for (auto& th : threads) {
        th.join();
    }

    VORTEX_CHECK(total_verified.load() == kClients * kOpsPerClient);
    VORTEX_CHECK(dispatcher.open_session_txn_count() == 0);
    const auto st = router.stats();
    VORTEX_CHECK(st.checksum_or_decode_errors == 0);
    VORTEX_CHECK(st.errors_returned == 0);
    VORTEX_CHECK(st.inbound_compression_ratio() < 0.75);

    fc.shutdown();
    std::cout << "[PASS] test_concurrent_multiclient_wire_pipeline_stress"
              << " (routed=" << st.requests_routed
              << ", in_ratio=" << st.inbound_compression_ratio()
              << ", out_ratio=" << st.outbound_compression_ratio() << ")" << std::endl;
}

} // namespace

int main() {
    std::cout << "=== VortexDB Day 23: Vortex Wire Protocol (VWP) Test Suite ===" << std::endl;

    test_header_framing_zero_copy_views_and_checksums();
    test_lz77_and_gorilla_wire_compression();
    test_stream_decoder_fragmentation_and_pipelining();
    test_router_middleware_unknown_opcodes_and_error_envelopes();
    test_engine_dispatcher_end_to_end_mvcc_sessions_and_disconnect_cleanup();
    test_engine_dispatcher_gorilla_telemetry_rollup_and_hybrid_vector_rpc();
    test_concurrent_multiclient_wire_pipeline_stress();

    std::cout << "=== All 7 Day 23 Vortex Wire Protocol Tests PASSED ===" << std::endl;
    return 0;
}
