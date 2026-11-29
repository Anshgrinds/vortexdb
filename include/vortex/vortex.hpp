#pragma once

/**
 * @file vortex.hpp
 * @brief Main umbrella include header for VortexDB.
 */

#include "types.hpp"
#include "arena.hpp"
#include "mmap.hpp"
#include "crc32c.hpp"
#include "wal.hpp"

namespace vortex {

inline constexpr const char* VORTEX_VERSION = "0.3.0";
inline constexpr int VORTEX_VERSION_MAJOR = 0;
inline constexpr int VORTEX_VERSION_MINOR = 3;
inline constexpr int VORTEX_VERSION_PATCH = 0;

} // namespace vortex
