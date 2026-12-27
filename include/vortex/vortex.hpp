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
#include "memtable.hpp"
#include "flush_coordinator.hpp"
#include "bloom_filter.hpp"
#include "sstable.hpp"
#include "block_cache.hpp"
#include "merge_iterator.hpp"
#include "compaction.hpp"
#include "query_engine.hpp"
#include "rollup.hpp"
#include "bitstream.hpp"
#include "gorilla_timestamp.hpp"
#include "gorilla_value.hpp"
#include "vector_storage.hpp"
#include "simd_distance.hpp"
#include "quantization.hpp"
#include "ivf_pq.hpp"
#include "hnsw.hpp"
#include "hnsw_search.hpp"
#include "hybrid_planner.hpp"
#include "transaction.hpp"
#include "wire_protocol.hpp"
#include "client.hpp"
#include "vortexdb.h"
#include "server.hpp"
#include "cli.hpp"
#include "fault_injection.hpp"
#include "benchmark.hpp"

namespace vortex {

inline constexpr const char* VORTEX_VERSION = "0.29.0";
inline constexpr int VORTEX_VERSION_MAJOR = 0;
inline constexpr int VORTEX_VERSION_MINOR = 29;
inline constexpr int VORTEX_VERSION_PATCH = 0;

} // namespace vortex
