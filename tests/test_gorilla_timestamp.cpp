#include "vortex/bitstream.hpp"
#include "vortex/gorilla_timestamp.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace vortex;

static void test_bitstream_roundtrip() {
    BitWriter writer;
    writer.write_bit(true);
    writer.write_bit(false);
    writer.write_bits(0b10110ULL, 5);
    writer.write_signed_bits(-42, 7);
    writer.write_signed_bits(-2000, 12);
    writer.write_bits(0xDEADBEEFCAFEBABEULL, 64);

    std::vector<uint8_t> bytes = writer.take_buffer();
    BitReader reader(bytes);

    bool b1 = false, b2 = true;
    assert(reader.read_bit(b1).ok() && b1 == true);
    assert(reader.read_bit(b2).ok() && b2 == false);

    uint64_t u5 = 0;
    assert(reader.read_bits(5, u5).ok() && u5 == 0b10110ULL);

    int64_t s7 = 0;
    assert(reader.read_signed_bits(7, s7).ok() && s7 == -42);

    int64_t s12 = 0;
    assert(reader.read_signed_bits(12, s12).ok() && s12 == -2000);

    uint64_t u64 = 0;
    assert(reader.read_bits(64, u64).ok() && u64 == 0xDEADBEEFCAFEBABEULL);

    // Truncated read should fail cleanly
    uint64_t extra = 0;
    Status err = reader.read_bits(16, extra);
    assert(!err.ok());

    std::cout << "  [PASS] test_bitstream_roundtrip\n";
}

static void test_gorilla_empty_and_single() {
    std::vector<int64_t> decoded;

    // 0 timestamps
    auto enc0 = GorillaTimestampEncoder::encode_all({});
    assert(GorillaTimestampDecoder::decode_all(enc0, decoded).ok());
    assert(decoded.empty());

    // 1 timestamp
    std::vector<int64_t> one = {1700000000123LL};
    auto enc1 = GorillaTimestampEncoder::encode_all(one);
    assert(GorillaTimestampDecoder::decode_all(enc1, decoded).ok());
    assert(decoded == one);

    // 2 timestamps
    std::vector<int64_t> two = {1700000000000LL, 1700000001000LL};
    auto enc2 = GorillaTimestampEncoder::encode_all(two);
    assert(GorillaTimestampDecoder::decode_all(enc2, decoded).ok());
    assert(decoded == two);

    std::cout << "  [PASS] test_gorilla_empty_and_single\n";
}

static void test_gorilla_constant_interval_compression() {
    constexpr size_t N = 10000;
    std::vector<int64_t> ts;
    ts.reserve(N);

    int64_t base = 1733500000000LL;
    for (size_t i = 0; i < N; ++i) {
        ts.push_back(base + static_cast<int64_t>(i) * 1000LL);
    }

    auto encoded = GorillaTimestampEncoder::encode_all(ts);
    const size_t raw_bytes = N * sizeof(int64_t);
    // 10,000 constant-interval timestamps should compress to ~1,270 bytes (>98% savings)
    assert(encoded.size() < raw_bytes / 20);

    std::vector<int64_t> decoded;
    Status s = GorillaTimestampDecoder::decode_all(encoded, decoded);
    assert(s.ok());
    assert(decoded == ts);

    std::cout << "  [PASS] test_gorilla_constant_interval_compression ("
              << raw_bytes << "B -> " << encoded.size() << "B)\n";
}

static void test_gorilla_jittered_intervals_and_all_buckets() {
    std::vector<int64_t> ts = {
        1000000LL,
        1001000LL, // delta = 1000
        1002000LL, // dod = 0
        1003025LL, // dod = +25 (7-bit bucket)
        1004000LL, // delta = 975 -> dod = -50 (7-bit bucket)
        1005175LL, // delta = 1175 -> dod = +200 (9-bit bucket)
        1006150LL, // delta = 975 -> dod = -200 (9-bit bucket)
        1008525LL, // delta = 2375 -> dod = +1400 (12-bit bucket)
        1009500LL, // delta = 975 -> dod = -1400 (12-bit bucket)
        2009500LL, // delta = 1000000 -> 64-bit fallback
        3009500LL  // delta = 1000000 -> dod = 0
    };

    auto encoded = GorillaTimestampEncoder::encode_all(ts);
    std::vector<int64_t> decoded;
    assert(GorillaTimestampDecoder::decode_all(encoded, decoded).ok());
    assert(decoded == ts);

    std::cout << "  [PASS] test_gorilla_jittered_intervals_and_all_buckets\n";
}

static void test_gorilla_corruption_detection() {
    std::vector<int64_t> ts = {100, 200, 300, 400, 500};
    auto encoded = GorillaTimestampEncoder::encode_all(ts);
    encoded.resize(encoded.size() / 2);

    std::vector<int64_t> decoded;
    Status s = GorillaTimestampDecoder::decode_all(encoded, decoded);
    assert(!s.ok());

    std::cout << "  [PASS] test_gorilla_corruption_detection\n";
}

int main() {
    std::cout << "Running VortexDB Gorilla Timestamp Tests (Day 8)...\n";
    test_bitstream_roundtrip();
    test_gorilla_empty_and_single();
    test_gorilla_constant_interval_compression();
    test_gorilla_jittered_intervals_and_all_buckets();
    test_gorilla_corruption_detection();
    std::cout << "All Day 8 Gorilla Timestamp tests passed!\n";
    return 0;
}
