#pragma once

#include "types.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

/**
 * @brief MurmurHash3-x64-128 & Kirsch-Mitzenmacher double-hashing Bloom filter.
 *
 * Designed for O(1) negative lookup pruning in VortexDB SSTables with
 * configurable false-positive rate (default <= 1%, ~10 bits/key, k=7 probes).
 *
 * Serialized binary layout:
 *   [bit_array_bytes ...][k_probes (1 byte)]
 */
class BloomFilter {
public:
    static constexpr double kDefaultFalsePositiveRate = 0.01;
    static constexpr uint32_t kDefaultSeed = 0xBC9F1D34U;

    BloomFilter() noexcept = default;

    /**
     * @brief Compute optimal bits per key for a target false-positive rate.
     */
    [[nodiscard]] static size_t optimal_bits_per_key(double false_positive_rate) noexcept;

    /**
     * @brief Compute optimal number of hash probes k for given bits_per_key.
     */
    [[nodiscard]] static uint8_t optimal_num_probes(size_t bits_per_key) noexcept;

    /**
     * @brief 128-bit MurmurHash3 (x64_128) returning two 64-bit hash halves.
     */
    static void murmurhash3_x64_128(const void* data, size_t len, uint32_t seed,
                                    uint64_t out_hash[2]) noexcept;

    /**
     * @brief Build a serialized Bloom filter from a collection of keys.
     * @param keys Input keys to insert into the filter.
     * @param false_positive_rate Target FPR in (0.0, 1.0), e.g., 0.01 for 1%.
     */
    void build(const std::vector<std::string>& keys,
               double false_positive_rate = kDefaultFalsePositiveRate);

    /**
     * @brief Build a serialized Bloom filter from string_view keys.
     */
    void build(const std::vector<std::string_view>& keys,
               double false_positive_rate = kDefaultFalsePositiveRate);

    /**
     * @brief Initialize a read-only Bloom filter view from serialized filter bytes.
     * @param serialized Serialized filter bytes (must remain valid for non-owning view,
     *                   or use load() to copy).
     */
    [[nodiscard]] Status load(std::string_view serialized);

    /**
     * @brief Check whether a key may exist in the set.
     * @return false guarantees the key is NOT present; true means it may be present.
     */
    [[nodiscard]] bool may_contain(std::string_view key) const noexcept;

    /**
     * @brief Extract the 16-byte lookup prefix (series_id, timestamp) from a 24-byte
     *        encoded MemTableKey, or return the key unchanged if not 24 bytes.
     */
    [[nodiscard]] static std::string_view extract_lookup_key(std::string_view encoded_key) noexcept {
        return (encoded_key.size() == 24) ? encoded_key.substr(0, 16) : encoded_key;
    }

    [[nodiscard]] bool empty() const noexcept { return bytes_.empty(); }
    [[nodiscard]] std::string_view serialized() const noexcept { return bytes_; }
    [[nodiscard]] size_t bit_count() const noexcept {
        return bytes_.size() > 1 ? (bytes_.size() - 1) * 8 : 0;
    }
    [[nodiscard]] uint8_t num_probes() const noexcept { return num_probes_; }

private:
    template <typename Range>
    void build_impl(const Range& keys, double false_positive_rate);

    std::string bytes_;
    uint8_t num_probes_{0};
};

} // namespace vortex
