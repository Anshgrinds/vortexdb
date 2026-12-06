#include "vortex/gorilla_timestamp.hpp"

namespace vortex {

void GorillaTimestampEncoder::add_timestamp(int64_t timestamp) {
    if (count_ == 0) {
        writer_.write_signed_bits(timestamp, 64);
        prev_timestamp_ = timestamp;
        ++count_;
        return;
    }

    const uint64_t u_delta = static_cast<uint64_t>(timestamp) - static_cast<uint64_t>(prev_timestamp_);
    const int64_t delta = static_cast<int64_t>(u_delta);

    if (count_ == 1) {
        writer_.write_signed_bits(delta, 64);
        prev_timestamp_ = timestamp;
        prev_delta_ = delta;
        ++count_;
        return;
    }

    const uint64_t u_dod = static_cast<uint64_t>(delta) - static_cast<uint64_t>(prev_delta_);
    const int64_t dod = static_cast<int64_t>(u_dod);

    if (dod == 0) {
        writer_.write_bit(false);
    } else if (dod >= -63 && dod <= 63) {
        writer_.write_bits(0b10ULL, 2);
        writer_.write_signed_bits(dod, 7);
    } else if (dod >= -255 && dod <= 255) {
        writer_.write_bits(0b110ULL, 3);
        writer_.write_signed_bits(dod, 9);
    } else if (dod >= -2047 && dod <= 2047) {
        writer_.write_bits(0b1110ULL, 4);
        writer_.write_signed_bits(dod, 12);
    } else {
        writer_.write_bits(0b1111ULL, 4);
        writer_.write_signed_bits(dod, 64);
    }

    prev_timestamp_ = timestamp;
    prev_delta_ = delta;
    ++count_;
}

std::vector<uint8_t> GorillaTimestampEncoder::finish() {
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

void GorillaTimestampEncoder::reset() {
    writer_.reset();
    count_ = 0;
    prev_timestamp_ = 0;
    prev_delta_ = 0;
}

std::vector<uint8_t> GorillaTimestampEncoder::encode_all(std::span<const int64_t> timestamps) {
    GorillaTimestampEncoder encoder;
    for (int64_t ts : timestamps) {
        encoder.add_timestamp(ts);
    }
    return encoder.finish();
}

Status GorillaTimestampDecoder::decode_all(
    std::span<const uint8_t> encoded,
    std::vector<int64_t>& out_timestamps
) {
    out_timestamps.clear();
    if (encoded.size() < 4) {
        return Status::Corruption("Gorilla timestamp stream missing 4-byte count header");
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
    out_timestamps.reserve(count);

    int64_t prev_ts = 0;
    Status s = reader.read_signed_bits(64, prev_ts);
    if (!s.ok()) return s;
    out_timestamps.push_back(prev_ts);

    if (count == 1) {
        return Status::OK();
    }

    int64_t prev_delta = 0;
    s = reader.read_signed_bits(64, prev_delta);
    if (!s.ok()) return s;
    prev_ts = static_cast<int64_t>(static_cast<uint64_t>(prev_ts) + static_cast<uint64_t>(prev_delta));
    out_timestamps.push_back(prev_ts);

    for (uint32_t i = 2; i < count; ++i) {
        bool bit = false;
        s = reader.read_bit(bit);
        if (!s.ok()) return s;

        int64_t dod = 0;
        if (bit) {
            bool bit2 = false;
            s = reader.read_bit(bit2);
            if (!s.ok()) return s;

            if (!bit2) {
                s = reader.read_signed_bits(7, dod);
                if (!s.ok()) return s;
            } else {
                bool bit3 = false;
                s = reader.read_bit(bit3);
                if (!s.ok()) return s;

                if (!bit3) {
                    s = reader.read_signed_bits(9, dod);
                    if (!s.ok()) return s;
                } else {
                    bool bit4 = false;
                    s = reader.read_bit(bit4);
                    if (!s.ok()) return s;

                    if (!bit4) {
                        s = reader.read_signed_bits(12, dod);
                        if (!s.ok()) return s;
                    } else {
                        s = reader.read_signed_bits(64, dod);
                        if (!s.ok()) return s;
                    }
                }
            }
        }

        const int64_t delta = static_cast<int64_t>(static_cast<uint64_t>(prev_delta) + static_cast<uint64_t>(dod));
        prev_ts = static_cast<int64_t>(static_cast<uint64_t>(prev_ts) + static_cast<uint64_t>(delta));
        prev_delta = delta;
        out_timestamps.push_back(prev_ts);
    }

    return Status::OK();
}

} // namespace vortex
