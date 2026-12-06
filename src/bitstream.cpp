#include "vortex/bitstream.hpp"

namespace vortex {

BitWriter::BitWriter(size_t reserve_bytes) {
    buffer_.reserve(reserve_bytes);
}

void BitWriter::write_bit(bool bit) {
    current_byte_ = static_cast<uint8_t>((current_byte_ << 1) | (bit ? 1U : 0U));
    ++bits_in_current_;
    ++bit_count_;

    if (bits_in_current_ == 8) {
        buffer_.push_back(current_byte_);
        current_byte_ = 0;
        bits_in_current_ = 0;
    }
}

void BitWriter::write_bits(uint64_t value, uint8_t num_bits) {
    if (num_bits == 0 || num_bits > 64) return;

    for (int i = static_cast<int>(num_bits) - 1; i >= 0; --i) {
        const bool bit = ((value >> i) & 1ULL) != 0ULL;
        write_bit(bit);
    }
}

void BitWriter::write_signed_bits(int64_t value, uint8_t num_bits) {
    if (num_bits == 0 || num_bits > 64) return;
    const uint64_t raw = static_cast<uint64_t>(value);
    const uint64_t mask = (num_bits == 64) ? ~0ULL : ((1ULL << num_bits) - 1ULL);
    write_bits(raw & mask, num_bits);
}

void BitWriter::flush() {
    if (bits_in_current_ > 0) {
        const uint8_t shift = static_cast<uint8_t>(8 - bits_in_current_);
        buffer_.push_back(static_cast<uint8_t>(current_byte_ << shift));
        current_byte_ = 0;
        bits_in_current_ = 0;
    }
}

void BitWriter::reset() {
    buffer_.clear();
    bit_count_ = 0;
    current_byte_ = 0;
    bits_in_current_ = 0;
}

std::vector<uint8_t> BitWriter::take_buffer() {
    flush();
    std::vector<uint8_t> out = std::move(buffer_);
    reset();
    return out;
}

BitReader::BitReader(const uint8_t* data, size_t size_bytes)
    : data_(data), size_bytes_(size_bytes) {}

BitReader::BitReader(std::span<const uint8_t> data)
    : data_(data.data()), size_bytes_(data.size()) {}

Status BitReader::read_bit(bool& out_bit) {
    if (bit_pos_ >= total_bits() || data_ == nullptr) {
        return Status(StatusCode::EndOfIteration, "BitReader reached end of stream");
    }
    const size_t byte_idx = bit_pos_ / 8;
    const uint8_t bit_offset = static_cast<uint8_t>(7 - (bit_pos_ % 8));
    out_bit = ((data_[byte_idx] >> bit_offset) & 1U) != 0U;
    ++bit_pos_;
    return Status::OK();
}

Status BitReader::read_bits(uint8_t num_bits, uint64_t& out_value) {
    if (num_bits == 0 || num_bits > 64) {
        return Status::InvalidArgument("num_bits must be between 1 and 64");
    }
    if (remaining_bits() < num_bits) {
        return Status::Corruption("BitReader truncated while reading bits");
    }

    uint64_t val = 0;
    for (uint8_t i = 0; i < num_bits; ++i) {
        bool bit = false;
        Status s = read_bit(bit);
        if (!s.ok()) return s;
        val = (val << 1) | (bit ? 1ULL : 0ULL);
    }
    out_value = val;
    return Status::OK();
}

Status BitReader::read_signed_bits(uint8_t num_bits, int64_t& out_value) {
    uint64_t raw = 0;
    Status s = read_bits(num_bits, raw);
    if (!s.ok()) return s;

    if (num_bits < 64) {
        const uint64_t sign_bit = 1ULL << (num_bits - 1);
        if ((raw & sign_bit) != 0ULL) {
            raw |= (~0ULL << num_bits);
        }
    }
    out_value = static_cast<int64_t>(raw);
    return Status::OK();
}

} // namespace vortex
