#include "vortex/crc32c.hpp"
#include <array>
#include <cstring>

namespace vortex {

namespace {

// Standard Castagnoli polynomial in bit-reflected form
constexpr uint32_t CRC32C_POLYNOMIAL = 0x82F63B78UL;

// Precomputed 8-slice lookup table for 8-byte at-a-time (Slicing-by-8) processing
struct CRC32CTable {
    uint32_t table[8][256]{};

    constexpr CRC32CTable() noexcept {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t crc = i;
            for (int bit = 0; bit < 8; ++bit) {
                crc = (crc & 1) ? ((crc >> 1) ^ CRC32C_POLYNOMIAL) : (crc >> 1);
            }
            table[0][i] = crc;
        }

        for (size_t slice = 1; slice < 8; ++slice) {
            for (size_t i = 0; i < 256; ++i) {
                table[slice][i] = (table[slice - 1][i] >> 8) ^ table[0][table[slice - 1][i] & 0xFF];
            }
        }
    }
};

// Global constexpr/const table initialized once at load time
inline constexpr CRC32CTable kCRC32CTables;

} // anonymous namespace

uint32_t CRC32C::calculate(const void* data, size_t length, uint32_t previous_crc) noexcept {
    if (!data || length == 0) {
        return previous_crc;
    }

    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = previous_crc ^ 0xFFFFFFFFUL;

    // Align to 4 or 8 byte boundary if needed for safe unaligned loads
    // On x86 and modern ARM unaligned 32-bit reads are fast and safe.
    while (length >= 8) {
        uint32_t one;
        uint32_t two;
        std::memcpy(&one, p, sizeof(uint32_t));
        std::memcpy(&two, p + 4, sizeof(uint32_t));

        one ^= crc;

        crc = kCRC32CTables.table[7][one & 0xFF] ^
              kCRC32CTables.table[6][(one >> 8) & 0xFF] ^
              kCRC32CTables.table[5][(one >> 16) & 0xFF] ^
              kCRC32CTables.table[4][one >> 24] ^
              kCRC32CTables.table[3][two & 0xFF] ^
              kCRC32CTables.table[2][(two >> 8) & 0xFF] ^
              kCRC32CTables.table[1][(two >> 16) & 0xFF] ^
              kCRC32CTables.table[0][two >> 24];

        p += 8;
        length -= 8;
    }

    // Process remaining trailing bytes
    while (length > 0) {
        crc = (crc >> 8) ^ kCRC32CTables.table[0][(crc ^ *p) & 0xFF];
        ++p;
        --length;
    }

    return crc ^ 0xFFFFFFFFUL;
}

} // namespace vortex
