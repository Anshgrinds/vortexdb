#pragma once

#include "bitstream.hpp"
#include "types.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace vortex {

/**
 * @brief Gorilla IEEE-754 double-precision XOR floating-point value encoder.
 *
 * Wire format:
 *   [Count (32-bit little-endian unsigned)]
 *   If Count >= 1: V0 (64-bit IEEE-754 raw bits)
 *   For i >= 1, xor_val = bits(Vi) ^ bits(Vi-1):
 *     - xor_val == 0 -> '0' (1 bit)
 *     - xor_val != 0 -> '1' + control bit:
 *         - '0' (fits in previous [prev_leading, prev_trailing] block)
 *           + meaningful_bits (64 - prev_leading - prev_trailing bits)
 *         - '1' (new block)
 *           + leading_zeros (5 bits, clamped to 31)
 *           + meaningful_len_minus_1 (6 bits, representing 1..64)
 *           + meaningful_bits (meaningful_len bits)
 */
class GorillaValueEncoder {
public:
    GorillaValueEncoder() = default;

    void add_value(double value);
    [[nodiscard]] std::vector<uint8_t> finish();
    void reset();

    [[nodiscard]] uint32_t count() const noexcept { return count_; }

    static std::vector<uint8_t> encode_all(std::span<const double> values);

private:
    BitWriter writer_;
    uint32_t count_ = 0;
    uint64_t prev_bits_ = 0;
    uint8_t prev_leading_ = 0;
    uint8_t prev_trailing_ = 0;
    bool has_prev_block_ = false;
};

/**
 * @brief Decoder for Gorilla IEEE-754 XOR compressed floating-point streams.
 */
class GorillaValueDecoder {
public:
    static Status decode_all(
        std::span<const uint8_t> encoded,
        std::vector<double>& out_values
    );
};

} // namespace vortex
