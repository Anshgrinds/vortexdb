#pragma once

#include "bitstream.hpp"
#include "types.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace vortex {

/**
 * @brief Gorilla delta-of-deltas variable-length encoder for monotonic/regular timestamps.
 *
 * Wire format:
 *   [Count (32-bit unsigned)]
 *   If Count >= 1: T0 (64-bit signed)
 *   If Count >= 2: Delta0 = T1 - T0 (64-bit signed)
 *   For i >= 2, D = (Ti - Ti-1) - (Ti-1 - Ti-2):
 *     - D == 0          -> '0' (1 bit)
 *     - [-63, 64]       -> '10' + 7-bit signed D (9 bits)
 *     - [-255, 256]     -> '110' + 9-bit signed D (12 bits)
 *     - [-2047, 2048]   -> '1110' + 12-bit signed D (16 bits)
 *     - Otherwise       -> '1111' + 64-bit signed D (68 bits)
 */
class GorillaTimestampEncoder {
public:
    GorillaTimestampEncoder() = default;

    void add_timestamp(int64_t timestamp);
    [[nodiscard]] std::vector<uint8_t> finish();
    void reset();

    [[nodiscard]] uint32_t count() const noexcept { return count_; }

    static std::vector<uint8_t> encode_all(std::span<const int64_t> timestamps);

private:
    BitWriter writer_;
    uint32_t count_ = 0;
    int64_t prev_timestamp_ = 0;
    int64_t prev_delta_ = 0;
};

/**
 * @brief Decoder for Gorilla delta-of-deltas compressed timestamp streams.
 */
class GorillaTimestampDecoder {
public:
    static Status decode_all(
        std::span<const uint8_t> encoded,
        std::vector<int64_t>& out_timestamps
    );
};

} // namespace vortex
