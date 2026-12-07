#include "vortex/gorilla_value.hpp"

#include <bit>

namespace vortex {

void GorillaValueEncoder::add_value(double value) {
    const uint64_t bits = std::bit_cast<uint64_t>(value);

    if (count_ == 0) {
        writer_.write_bits(bits, 64);
        prev_bits_ = bits;
        ++count_;
        return;
    }

    const uint64_t xor_val = bits ^ prev_bits_;
    if (xor_val == 0ULL) {
        writer_.write_bit(false);
    } else {
        writer_.write_bit(true);

        uint8_t leading = static_cast<uint8_t>(std::countl_zero(xor_val));
        const uint8_t trailing = static_cast<uint8_t>(std::countr_zero(xor_val));

        // Gorilla stores leading zero count in 5 bits (0..31).
        if (leading > 31U) {
            leading = 31U;
        }

        if (has_prev_block_ && leading >= prev_leading_ && trailing >= prev_trailing_) {
            writer_.write_bit(false);
            const uint8_t meaningful_len = static_cast<uint8_t>(64U - prev_leading_ - prev_trailing_);
            writer_.write_bits(xor_val >> prev_trailing_, meaningful_len);
        } else {
            writer_.write_bit(true);
            const uint8_t meaningful_len = static_cast<uint8_t>(64U - leading - trailing);
            writer_.write_bits(leading, 5);
            writer_.write_bits(static_cast<uint64_t>(meaningful_len - 1U), 6);
            writer_.write_bits(xor_val >> trailing, meaningful_len);

            prev_leading_ = leading;
            prev_trailing_ = trailing;
            has_prev_block_ = true;
        }
    }

    prev_bits_ = bits;
    ++count_;
}

std::vector<uint8_t> GorillaValueEncoder::finish() {
    std::vector<uint8_t> payload = writer_.take_buffer();
    std::vector<uint8_t> out;
    out.reserve(4 + payload.size());

    // 4-byte little-endian count header
    out.push_back(static_cast<uint8_t>(count_ & 0xFFU));
    out.push_back(static_cast<uint8_t>((count_ >> 8) & 0xFFU));
    out.push_back(static_cast<uint8_t>((count_ >> 16) & 0xFFU));
    out.push_back(static_cast<uint8_t>((count_ >> 24) & 0xFFU));
    out.insert(out.end(), payload.begin(), payload.end());

    reset();
    return out;
}

void GorillaValueEncoder::reset() {
    writer_.reset();
    count_ = 0;
    prev_bits_ = 0;
    prev_leading_ = 0;
    prev_trailing_ = 0;
    has_prev_block_ = false;
}

std::vector<uint8_t> GorillaValueEncoder::encode_all(std::span<const double> values) {
    GorillaValueEncoder encoder;
    for (double val : values) {
        encoder.add_value(val);
    }
    return encoder.finish();
}

Status GorillaValueDecoder::decode_all(
    std::span<const uint8_t> encoded,
    std::vector<double>& out_values
) {
    out_values.clear();
    if (encoded.size() < 4) {
        return Status::Corruption("Gorilla value stream missing 4-byte count header");
    }

    const uint32_t count =
        static_cast<uint32_t>(encoded[0]) |
        (static_cast<uint32_t>(encoded[1]) << 8) |
        (static_cast<uint32_t>(encoded[2]) << 16) |
        (static_cast<uint32_t>(encoded[3]) << 24);

    if (count == 0) {
        return Status::OK();
    }

    BitReader reader(encoded.subspan(4));
    out_values.reserve(count);

    uint64_t prev_bits = 0;
    Status s = reader.read_bits(64, prev_bits);
    if (!s.ok()) return s;
    out_values.push_back(std::bit_cast<double>(prev_bits));

    uint8_t prev_leading = 0;
    uint8_t prev_trailing = 0;
    bool has_prev_block = false;

    for (uint32_t i = 1; i < count; ++i) {
        bool non_zero_xor = false;
        s = reader.read_bit(non_zero_xor);
        if (!s.ok()) return s;

        if (!non_zero_xor) {
            out_values.push_back(std::bit_cast<double>(prev_bits));
            continue;
        }

        bool new_block = false;
        s = reader.read_bit(new_block);
        if (!s.ok()) return s;

        uint8_t leading = prev_leading;
        uint8_t trailing = prev_trailing;
        uint8_t meaningful_len = 0;

        if (!new_block) {
            if (!has_prev_block) {
                return Status::Corruption("Gorilla value stream references previous block before first XOR");
            }
            meaningful_len = static_cast<uint8_t>(64U - prev_leading - prev_trailing);
        } else {
            uint64_t raw_leading = 0;
            uint64_t raw_len_minus_1 = 0;
            s = reader.read_bits(5, raw_leading);
            if (!s.ok()) return s;
            s = reader.read_bits(6, raw_len_minus_1);
            if (!s.ok()) return s;

            leading = static_cast<uint8_t>(raw_leading);
            meaningful_len = static_cast<uint8_t>(raw_len_minus_1 + 1U);
            if (static_cast<uint32_t>(leading) + static_cast<uint32_t>(meaningful_len) > 64U) {
                return Status::Corruption("Gorilla value stream has invalid leading/meaningful bit lengths");
            }

            trailing = static_cast<uint8_t>(64U - leading - meaningful_len);
            prev_leading = leading;
            prev_trailing = trailing;
            has_prev_block = true;
        }

        uint64_t meaningful_bits = 0;
        s = reader.read_bits(meaningful_len, meaningful_bits);
        if (!s.ok()) return s;

        const uint64_t xor_val = meaningful_bits << trailing;
        prev_bits ^= xor_val;
        out_values.push_back(std::bit_cast<double>(prev_bits));
    }

    return Status::OK();
}

} // namespace vortex
