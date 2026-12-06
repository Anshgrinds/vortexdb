#pragma once

#include "types.hpp"
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vortex {

/**
 * @brief MSB-first bit-level output stream for compact time-series compression.
 */
class BitWriter {
public:
    BitWriter() = default;
    explicit BitWriter(size_t reserve_bytes);

    void write_bit(bool bit);
    void write_bits(uint64_t value, uint8_t num_bits);
    void write_signed_bits(int64_t value, uint8_t num_bits);

    void flush();
    void reset();

    [[nodiscard]] size_t bit_length() const noexcept { return bit_count_; }
    [[nodiscard]] size_t byte_length() const noexcept { return buffer_.size(); }
    [[nodiscard]] const std::vector<uint8_t>& buffer() const noexcept { return buffer_; }
    [[nodiscard]] std::vector<uint8_t> take_buffer();

private:
    std::vector<uint8_t> buffer_;
    size_t bit_count_ = 0;
    uint8_t current_byte_ = 0;
    uint8_t bits_in_current_ = 0;
};

/**
 * @brief MSB-first bit-level input stream with bounds-checked decoding.
 */
class BitReader {
public:
    BitReader(const uint8_t* data, size_t size_bytes);
    explicit BitReader(std::span<const uint8_t> data);

    Status read_bit(bool& out_bit);
    Status read_bits(uint8_t num_bits, uint64_t& out_value);
    Status read_signed_bits(uint8_t num_bits, int64_t& out_value);

    [[nodiscard]] size_t bits_read() const noexcept { return bit_pos_; }
    [[nodiscard]] size_t total_bits() const noexcept { return size_bytes_ * 8; }
    [[nodiscard]] size_t remaining_bits() const noexcept {
        return (bit_pos_ < total_bits()) ? (total_bits() - bit_pos_) : 0;
    }

private:
    const uint8_t* data_ = nullptr;
    size_t size_bytes_ = 0;
    size_t bit_pos_ = 0;
};

} // namespace vortex
