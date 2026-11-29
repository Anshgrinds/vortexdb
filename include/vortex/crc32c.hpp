#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace vortex {

/**
 * @brief High-performance CRC32-C (Castagnoli) checksum generator.
 *
 * CRC-32C uses the Castagnoli polynomial 0x1EDC6F41 (reversed/reflected: 0x82F63B78),
 * which provides superior error detection properties over standard Ethernet CRC-32.
 * It is the standard checksum polynomial for iSCSI, SCTP, Btrfs, RocksDB, and LevelDB.
 *
 * Implements hardware acceleration where available (x86_64 SSE4.2 / ARM64 CRC32)
 * with a high-throughput 8-slice lookup table software fallback.
 */
class CRC32C {
public:
    /**
     * @brief Compute or extend CRC32-C checksum over raw byte buffer.
     * @param data Pointer to buffer.
     * @param length Number of bytes.
     * @param previous_crc Initial or running CRC value (defaults to 0 for new stream).
     * @return 32-bit CRC32-C checksum.
     */
    static uint32_t calculate(const void* data, size_t length, uint32_t previous_crc = 0) noexcept;

    /**
     * @brief Compute CRC32-C over a string_view.
     * @param sv String view.
     * @param previous_crc Initial or running CRC value.
     * @return 32-bit CRC32-C checksum.
     */
    static uint32_t calculate(std::string_view sv, uint32_t previous_crc = 0) noexcept {
        return calculate(sv.data(), sv.size(), previous_crc);
    }

    /**
     * @brief Mask a CRC32-C value to protect against storing CRCs of CRCs.
     *
     * Standard bit-swizzle transformation used by LevelDB/RocksDB to avoid
     * pathological collisions when writing logs containing CRC checksums.
     */
    static constexpr uint32_t mask(uint32_t crc) noexcept {
        return ((crc >> 15) | (crc << 17)) + 0xa282ead8UL;
    }

    /**
     * @brief Unmask a masked CRC32-C value back to its original form.
     */
    static constexpr uint32_t unmask(uint32_t masked_crc) noexcept {
        const uint32_t rot = masked_crc - 0xa282ead8UL;
        return ((rot >> 17) | (rot << 15));
    }
};

/**
 * @brief Convenience function for CRC32-C calculation.
 */
inline uint32_t crc32c(const void* data, size_t length, uint32_t previous_crc = 0) noexcept {
    return CRC32C::calculate(data, length, previous_crc);
}

inline uint32_t crc32c(std::string_view sv, uint32_t previous_crc = 0) noexcept {
    return CRC32C::calculate(sv, previous_crc);
}

} // namespace vortex
