#include "vortex/bloom_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vortex {

namespace {

inline uint64_t rotl64(uint64_t x, int8_t r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t fmix64(uint64_t k) noexcept {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

} // namespace

void BloomFilter::murmurhash3_x64_128(const void* data, size_t len, uint32_t seed,
                                      uint64_t out_hash[2]) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    const size_t nblocks = len / 16;

    uint64_t h1 = seed;
    uint64_t h2 = seed;

    constexpr uint64_t c1 = 0x87c37b91114253d5ULL;
    constexpr uint64_t c2 = 0x4cf5ad432745937fULL;

    for (size_t i = 0; i < nblocks; ++i) {
        uint64_t k1 = read_u64_le(bytes + i * 16);
        uint64_t k2 = read_u64_le(bytes + i * 16 + 8);

        k1 *= c1;
        k1 = rotl64(k1, 31);
        k1 *= c2;
        h1 ^= k1;

        h1 = rotl64(h1, 27);
        h1 += h2;
        h1 = h1 * 5 + 0x52dce729ULL;

        k2 *= c2;
        k2 = rotl64(k2, 33);
        k2 *= c1;
        h2 ^= k2;

        h2 = rotl64(h2, 31);
        h2 += h1;
        h2 = h2 * 5 + 0x38495ab5ULL;
    }

    const uint8_t* tail = bytes + nblocks * 16;
    uint64_t k1 = 0;
    uint64_t k2 = 0;

    switch (len & 15U) {
        case 15: k2 ^= static_cast<uint64_t>(tail[14]) << 48; [[fallthrough]];
        case 14: k2 ^= static_cast<uint64_t>(tail[13]) << 40; [[fallthrough]];
        case 13: k2 ^= static_cast<uint64_t>(tail[12]) << 32; [[fallthrough]];
        case 12: k2 ^= static_cast<uint64_t>(tail[11]) << 24; [[fallthrough]];
        case 11: k2 ^= static_cast<uint64_t>(tail[10]) << 16; [[fallthrough]];
        case 10: k2 ^= static_cast<uint64_t>(tail[9]) << 8; [[fallthrough]];
        case 9:
            k2 ^= static_cast<uint64_t>(tail[8]) << 0;
            k2 *= c2;
            k2 = rotl64(k2, 33);
            k2 *= c1;
            h2 ^= k2;
            [[fallthrough]];
        case 8: k1 ^= static_cast<uint64_t>(tail[7]) << 56; [[fallthrough]];
        case 7: k1 ^= static_cast<uint64_t>(tail[6]) << 48; [[fallthrough]];
        case 6: k1 ^= static_cast<uint64_t>(tail[5]) << 40; [[fallthrough]];
        case 5: k1 ^= static_cast<uint64_t>(tail[4]) << 32; [[fallthrough]];
        case 4: k1 ^= static_cast<uint64_t>(tail[3]) << 24; [[fallthrough]];
        case 3: k1 ^= static_cast<uint64_t>(tail[2]) << 16; [[fallthrough]];
        case 2: k1 ^= static_cast<uint64_t>(tail[1]) << 8; [[fallthrough]];
        case 1:
            k1 ^= static_cast<uint64_t>(tail[0]) << 0;
            k1 *= c1;
            k1 = rotl64(k1, 31);
            k1 *= c2;
            h1 ^= k1;
            [[fallthrough]];
        default: break;
    }

    h1 ^= static_cast<uint64_t>(len);
    h2 ^= static_cast<uint64_t>(len);

    h1 += h2;
    h2 += h1;

    h1 = fmix64(h1);
    h2 = fmix64(h2);

    h1 += h2;
    h2 += h1;

    out_hash[0] = h1;
    out_hash[1] = h2;
}

size_t BloomFilter::optimal_bits_per_key(double false_positive_rate) noexcept {
    const double clamped = std::clamp(false_positive_rate, 1e-6, 0.5);
    constexpr double kLn2Sq = 0.4804530139182014; // (ln 2)^2
    const double bits = -std::log(clamped) / kLn2Sq;
    return std::max<size_t>(2, static_cast<size_t>(std::ceil(bits)));
}

uint8_t BloomFilter::optimal_num_probes(size_t bits_per_key) noexcept {
    constexpr double kLn2 = 0.6931471805599453;
    const size_t k = static_cast<size_t>(std::round(static_cast<double>(bits_per_key) * kLn2));
    return static_cast<uint8_t>(std::clamp<size_t>(k, 1, 30));
}

template <typename Range>
void BloomFilter::build_impl(const Range& keys, double false_positive_rate) {
    bytes_.clear();
    const size_t bits_per_key = optimal_bits_per_key(false_positive_rate);
    num_probes_ = optimal_num_probes(bits_per_key);

    size_t bits = keys.size() * bits_per_key;
    if (bits < 64) {
        bits = 64; // Minimum 8-byte bit-vector to avoid high saturation on tiny filters
    }
    const size_t byte_len = (bits + 7) / 8;
    bits = byte_len * 8;

    bytes_.assign(byte_len + 1, '\0');
    bytes_[byte_len] = static_cast<char>(num_probes_);

    auto* bit_array = reinterpret_cast<uint8_t*>(bytes_.data());
    for (const auto& k : keys) {
        const std::string_view sv(k);
        uint64_t h[2]{0, 0};
        murmurhash3_x64_128(sv.data(), sv.size(), kDefaultSeed, h);
        const uint64_t h1 = h[0];
        const uint64_t h2 = h[1];
        for (uint8_t i = 0; i < num_probes_; ++i) {
            const uint64_t bitpos = (h1 + static_cast<uint64_t>(i) * h2) % bits;
            bit_array[bitpos / 8] |= static_cast<uint8_t>(1U << (bitpos % 8));
        }
    }
}

void BloomFilter::build(const std::vector<std::string>& keys, double false_positive_rate) {
    build_impl(keys, false_positive_rate);
}

void BloomFilter::build(const std::vector<std::string_view>& keys, double false_positive_rate) {
    build_impl(keys, false_positive_rate);
}

Status BloomFilter::load(std::string_view serialized) {
    if (serialized.size() < 2) {
        return Status::Corruption("BloomFilter payload too small");
    }
    const uint8_t k = static_cast<uint8_t>(serialized.back());
    if (k == 0 || k > 30) {
        return Status::Corruption("Invalid BloomFilter probe count");
    }
    bytes_.assign(serialized.data(), serialized.size());
    num_probes_ = k;
    return Status::OK();
}

bool BloomFilter::may_contain(std::string_view key) const noexcept {
    if (bytes_.size() < 2) {
        return true; // No filter loaded -> cannot prune
    }
    const size_t byte_len = bytes_.size() - 1;
    const size_t bits = byte_len * 8;
    const auto* bit_array = reinterpret_cast<const uint8_t*>(bytes_.data());

    uint64_t h[2]{0, 0};
    murmurhash3_x64_128(key.data(), key.size(), kDefaultSeed, h);
    const uint64_t h1 = h[0];
    const uint64_t h2 = h[1];

    for (uint8_t i = 0; i < num_probes_; ++i) {
        const uint64_t bitpos = (h1 + static_cast<uint64_t>(i) * h2) % bits;
        if ((bit_array[bitpos / 8] & static_cast<uint8_t>(1U << (bitpos % 8))) == 0) {
            return false;
        }
    }
    return true;
}

} // namespace vortex
