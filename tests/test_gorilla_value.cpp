#include "vortex/gorilla_value.hpp"

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

using namespace vortex;

static void assert_bit_exact(const std::vector<double>& expected, const std::vector<double>& actual) {
    assert(expected.size() == actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        assert(std::bit_cast<uint64_t>(expected[i]) == std::bit_cast<uint64_t>(actual[i]));
    }
}

static void test_gorilla_value_empty_and_single() {
    std::vector<double> decoded;

    // 0 values
    auto enc0 = GorillaValueEncoder::encode_all({});
    assert(GorillaValueDecoder::decode_all(enc0, decoded).ok());
    assert(decoded.empty());

    // 1 value
    std::vector<double> one = {42.125};
    auto enc1 = GorillaValueEncoder::encode_all(one);
    assert(GorillaValueDecoder::decode_all(enc1, decoded).ok());
    assert_bit_exact(one, decoded);

    // 2 values
    std::vector<double> two = {42.125, 42.25};
    auto enc2 = GorillaValueEncoder::encode_all(two);
    assert(GorillaValueDecoder::decode_all(enc2, decoded).ok());
    assert_bit_exact(two, decoded);

    std::cout << "  [PASS] test_gorilla_value_empty_and_single\n";
}

static void test_gorilla_value_telemetry_compression_90_plus() {
    constexpr size_t N = 10000;
    std::vector<double> metrics;
    metrics.reserve(N);

    // Simulate realistic server/sensor telemetry:
    // mostly steady plateaus with periodic small quantized changes (0.25 / 0.5 steps)
    double current = 37.5;
    for (size_t i = 0; i < N; ++i) {
        if (i % 25 == 0) {
            current += ((i / 25) % 2 == 0) ? 0.25 : -0.25;
        } else if (i % 100 == 7) {
            current += 0.5;
        }
        metrics.push_back(current);
    }

    auto encoded = GorillaValueEncoder::encode_all(metrics);
    const size_t raw_bytes = N * sizeof(double);

    // Must achieve >90% compression on realistic telemetry stream
    assert(encoded.size() * 10 < raw_bytes);

    std::vector<double> decoded;
    Status s = GorillaValueDecoder::decode_all(encoded, decoded);
    assert(s.ok());
    assert_bit_exact(metrics, decoded);

    const double ratio = 100.0 * (1.0 - static_cast<double>(encoded.size()) / static_cast<double>(raw_bytes));
    std::cout << "  [PASS] test_gorilla_value_telemetry_compression_90_plus ("
              << raw_bytes << "B -> " << encoded.size() << "B, "
              << ratio << "% savings)\n";
}

static void test_gorilla_value_varying_precision_and_blocks() {
    std::vector<double> values;
    values.reserve(2000);

    for (int i = 0; i < 2000; ++i) {
        if (i < 500) {
            // Smooth sinusoidal telemetry
            values.push_back(100.0 + 15.0 * std::sin(static_cast<double>(i) * 0.05));
        } else if (i < 1000) {
            // Alternating sign & magnitude to exercise 64-bit full-width XOR blocks
            values.push_back((i % 2 == 0) ? (1e12 + i * 0.123456789) : (-1e-12 - i * 1e-15));
        } else if (i < 1500) {
            // Tiny LSB-only changes to exercise leading > 31 clamping
            uint64_t base_bits = std::bit_cast<uint64_t>(256.0);
            values.push_back(std::bit_cast<double>(base_bits ^ static_cast<uint64_t>(i & 0x7)));
        } else {
            // Constant run
            values.push_back(99.995);
        }
    }

    auto encoded = GorillaValueEncoder::encode_all(values);
    std::vector<double> decoded;
    Status s = GorillaValueDecoder::decode_all(encoded, decoded);
    assert(s.ok());
    assert_bit_exact(values, decoded);

    std::cout << "  [PASS] test_gorilla_value_varying_precision_and_blocks\n";
}

static void test_gorilla_value_ieee754_specials() {
    const std::vector<double> specials = {
        0.0,
        -0.0,
        0.0,
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::min(),
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::lowest(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN(),
        -1.0
    };

    auto encoded = GorillaValueEncoder::encode_all(specials);
    std::vector<double> decoded;
    Status s = GorillaValueDecoder::decode_all(encoded, decoded);
    assert(s.ok());
    assert_bit_exact(specials, decoded);

    std::cout << "  [PASS] test_gorilla_value_ieee754_specials\n";
}

static void test_gorilla_value_corruption_detection() {
    std::vector<double> decoded;

    // Empty / short header
    assert(!GorillaValueDecoder::decode_all({}, decoded).ok());
    std::vector<uint8_t> short_hdr = {1, 0, 0};
    assert(!GorillaValueDecoder::decode_all(short_hdr, decoded).ok());

    // Truncated payload
    std::vector<double> sample = {1.0, 2.0, 3.0, 4.0};
    auto encoded = GorillaValueEncoder::encode_all(sample);
    std::vector<uint8_t> truncated(encoded.begin(), encoded.begin() + 6);
    assert(!GorillaValueDecoder::decode_all(truncated, decoded).ok());

    // Corrupt stream: count = 2, V0 = 0.0 (64 zero bits), then '10' (reuse block before any block exists)
    // Header: [2, 0, 0, 0], 8 bytes of V0 (0), then 1 byte 0b10000000
    std::vector<uint8_t> bad_reuse = {2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x80};
    assert(!GorillaValueDecoder::decode_all(bad_reuse, decoded).ok());

    // Corrupt stream: count = 2, V0 = 0.0, then '11' + leading=31 (11111) + len_minus_1=63 (111111) -> 31+64 > 64
    // Bits after V0: 1 1 11111 111111 -> 1111 1111 1111 1000 -> 0xFF, 0xF8
    std::vector<uint8_t> bad_len = {2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xF8};
    assert(!GorillaValueDecoder::decode_all(bad_len, decoded).ok());

    std::cout << "  [PASS] test_gorilla_value_corruption_detection\n";
}

int main() {
    std::cout << "Running Gorilla IEEE-754 Value Compression Tests...\n";
    test_gorilla_value_empty_and_single();
    test_gorilla_value_telemetry_compression_90_plus();
    test_gorilla_value_varying_precision_and_blocks();
    test_gorilla_value_ieee754_specials();
    test_gorilla_value_corruption_detection();
    std::cout << "All Gorilla IEEE-754 Value Compression Tests PASSED!\n";
    return 0;
}
