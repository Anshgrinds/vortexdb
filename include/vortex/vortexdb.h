#ifndef VORTEXDB_C_API_H
#define VORTEXDB_C_API_H

/**
 * @file vortexdb.h
 * @brief Stable C99/C11 Application Binary Interface (ABI) for VortexDB.
 *
 * Designed for direct consumption from pure C as well as zero-dependency foreign
 * language bindings (Python ctypes/cffi, Rust bindgen, Go cgo, Zig, C# P/Invoke).
 *
 * ABI Stability Guarantees:
 * - All public enums use fixed-width integer typedefs (int32_t / uint32_t / uint8_t).
 * - All extensible configuration, query, and stats structs begin with `uint32_t struct_size`
 *   initialized via the corresponding `vortex_*_default()` constructor function.
 * - No C++ exception ever crosses the `extern "C"` boundary; all errors return a
 *   `vortex_status_t` code and populate `vortex_last_error_message()` (thread-local).
 * - Memory allocated by VortexDB must be released with its paired `vortex_*_free()` or
 *   `vortex_*_destroy()` function.
 */

#include <stddef.h>
#include <stdint.h>

/* Symbol export / import visibility */
#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(VORTEX_BUILD_SHARED)
#    define VORTEX_API __declspec(dllexport)
#  elif defined(VORTEX_USE_SHARED)
#    define VORTEX_API __declspec(dllimport)
#  else
#    define VORTEX_API
#  endif
#elif defined(__GNUC__) && (__GNUC__ >= 4)
#  if defined(VORTEX_BUILD_SHARED)
#    define VORTEX_API __attribute__((visibility("default")))
#  else
#    define VORTEX_API
#  endif
#else
#  define VORTEX_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Version & ABI Constants
 * ============================================================================ */

#define VORTEX_C_ABI_VERSION 1u
#define VORTEX_C_VERSION_MAJOR 0
#define VORTEX_C_VERSION_MINOR 24
#define VORTEX_C_VERSION_PATCH 0

#define VORTEX_SNAPSHOT_LATEST UINT64_MAX

typedef uint8_t vortex_bool_t;
typedef int32_t vortex_status_t;

enum vortex_status_code {
    VORTEX_OK = 0,
    VORTEX_ERR_NOT_FOUND = 1,
    VORTEX_ERR_ALREADY_EXISTS = 2,
    VORTEX_ERR_INVALID_ARGUMENT = 3,
    VORTEX_ERR_CORRUPTION = 4,
    VORTEX_ERR_IO = 5,
    VORTEX_ERR_OUT_OF_MEMORY = 6,
    VORTEX_ERR_END_OF_ITERATION = 7,
    VORTEX_ERR_NOT_SUPPORTED = 8,
    VORTEX_ERR_CONFLICT = 9,
    VORTEX_ERR_ABORTED = 10,
    VORTEX_ERR_TIMED_OUT = 11,
    VORTEX_ERR_INTERNAL = 255
};

typedef uint32_t vortex_metric_t;
enum vortex_metric_kind {
    VORTEX_METRIC_L2 = 0,
    VORTEX_METRIC_COSINE = 1,
    VORTEX_METRIC_DOT_PRODUCT = 2
};

typedef uint32_t vortex_vector_precision_t;
enum vortex_vector_precision_kind {
    VORTEX_PRECISION_FP32 = 0,
    VORTEX_PRECISION_FP16 = 1
};

typedef uint32_t vortex_eviction_policy_t;
enum vortex_eviction_policy_kind {
    VORTEX_EVICTION_LRU = 0,
    VORTEX_EVICTION_TWO_Q = 1
};

typedef uint32_t vortex_compaction_strategy_t;
enum vortex_compaction_strategy_kind {
    VORTEX_COMPACTION_LEVELLED = 0,
    VORTEX_COMPACTION_SIZE_TIERED = 1
};

typedef uint32_t vortex_isolation_level_t;
enum vortex_isolation_level_kind {
    VORTEX_ISOLATION_READ_COMMITTED = 0,
    VORTEX_ISOLATION_SNAPSHOT = 1,
    VORTEX_ISOLATION_SERIALIZABLE = 2
};

typedef uint32_t vortex_concurrency_mode_t;
enum vortex_concurrency_mode_kind {
    VORTEX_CONCURRENCY_OPTIMISTIC = 0,
    VORTEX_CONCURRENCY_PESSIMISTIC = 1
};

typedef uint32_t vortex_aggregation_t;
enum vortex_aggregation_kind {
    VORTEX_AGG_SUM = 0,
    VORTEX_AGG_AVG = 1,
    VORTEX_AGG_MIN = 2,
    VORTEX_AGG_MAX = 3,
    VORTEX_AGG_COUNT = 4,
    VORTEX_AGG_RATE = 5
};

typedef uint32_t vortex_rate_mode_t;
enum vortex_rate_mode_kind {
    VORTEX_RATE_LINEAR_SLOPE = 0,
    VORTEX_RATE_COUNTER_RESET_AWARE = 1
};

typedef uint32_t vortex_fill_policy_t;
enum vortex_fill_policy_kind {
    VORTEX_FILL_SKIP = 0,
    VORTEX_FILL_ZERO = 1,
    VORTEX_FILL_NAN = 2,
    VORTEX_FILL_CARRY_FORWARD = 3
};

typedef uint32_t vortex_value_encoding_t;
enum vortex_value_encoding_kind {
    VORTEX_ENCODING_FLOAT64_LE = 0,
    VORTEX_ENCODING_FLOAT32_LE = 1,
    VORTEX_ENCODING_ASCII_DECIMAL = 2
};

typedef uint32_t vortex_hybrid_strategy_t;
enum vortex_hybrid_strategy_kind {
    VORTEX_HYBRID_AUTO = 0,
    VORTEX_HYBRID_PRE_FILTER_EXACT = 1,
    VORTEX_HYBRID_FILTERED_HNSW = 2,
    VORTEX_HYBRID_POST_FILTER_HNSW = 3,
    VORTEX_HYBRID_FILTERED_IVF_PQ = 4,
    VORTEX_HYBRID_TS_DRIVEN_JOIN = 5
};

typedef uint32_t vortex_hybrid_score_mode_t;
enum vortex_hybrid_score_mode_kind {
    VORTEX_SCORE_VECTOR_ONLY = 0,
    VORTEX_SCORE_TEMPORAL_DECAY = 1,
    VORTEX_SCORE_METRIC_WEIGHT = 2,
    VORTEX_SCORE_RRF = 3
};

/* ============================================================================
 * Opaque Handles
 * ============================================================================ */

typedef struct vortex_db vortex_db_t;
typedef struct vortex_write_batch vortex_write_batch_t;
typedef struct vortex_scan_iter vortex_scan_iter_t;
typedef struct vortex_txn vortex_txn_t;
typedef struct vortex_snapshot vortex_snapshot_t;

/* ============================================================================
 * Owned Buffers & Value Structs
 * ============================================================================ */

/**
 * @brief Heap-allocated binary-safe byte buffer returned by VortexDB.
 *
 * Always NUL-terminated at `data[length]` for convenient C string printing,
 * while `length` preserves exact binary size including embedded NUL bytes.
 * Release with `vortex_bytes_free()`.
 */
typedef struct vortex_bytes {
    uint8_t* data;
    size_t length;
} vortex_bytes_t;

/**
 * @brief Uncompressed time-series datapoint for bulk ingestion.
 */
typedef struct vortex_datapoint {
    uint64_t timestamp;
    double value;
} vortex_datapoint_t;

/**
 * @brief Zero-copy borrowed view of the current entry yielded by a `vortex_scan_iter_t`.
 *
 * `value` remains valid until the next `vortex_scan_iter_next()` or `vortex_scan_iter_destroy()`.
 */
typedef struct vortex_scan_entry_view {
    uint64_t series_id;
    uint64_t timestamp;
    uint64_t sequence;
    const uint8_t* value;
    size_t value_length;
    uint8_t is_tombstone;
    uint8_t reserved[7];
} vortex_scan_entry_view_t;

/**
 * @brief Single aggregated rollup time window [window_start, window_end).
 */
typedef struct vortex_rollup_bucket {
    uint64_t series_id;
    uint64_t window_start;
    uint64_t window_end;
    uint64_t count;
    double sum;
    double avg;
    double min;
    double max;
    double rate;
    uint64_t first_timestamp;
    uint64_t last_timestamp;
    double first_value;
    double last_value;
    uint8_t has_rate;
    uint8_t is_filled;
    uint8_t reserved[6];
} vortex_rollup_bucket_t;

/**
 * @brief Owned array of rollup buckets. Release with `vortex_rollup_result_free()`.
 */
typedef struct vortex_rollup_result {
    vortex_rollup_bucket_t* buckets;
    size_t count;
} vortex_rollup_result_t;

/**
 * @brief Single hybrid time-series + vector similarity search hit.
 */
typedef struct vortex_hybrid_hit {
    uint64_t vector_id;
    uint64_t series_id;
    uint64_t timestamp;
    uint64_t tag_bits;
    float vector_distance;
    uint32_t reserved0;
    double hybrid_score;
    double metric_value;
    double rollup_value;
    uint8_t has_metric_value;
    uint8_t has_rollup_value;
    uint8_t reserved1[6];
} vortex_hybrid_hit_t;

/**
 * @brief Owned array of hybrid search hits. Release with `vortex_hybrid_result_free()`.
 */
typedef struct vortex_hybrid_result {
    vortex_hybrid_hit_t* hits;
    size_t count;
    vortex_hybrid_strategy_t strategy_used;
    uint32_t reserved;
    double latency_us;
} vortex_hybrid_result_t;

/* ============================================================================
 * Versioned Configuration, Query & Statistics Structs
 * ============================================================================ */

/**
 * @brief Database open options. Always initialize via `vortex_options_default()`.
 */
typedef struct vortex_options {
    uint32_t struct_size;
    uint32_t reserved0;

    const char* data_dir;              /* UTF-8 directory path (ignored if in_memory != 0) */
    vortex_bool_t in_memory;
    vortex_bool_t create_if_missing;
    vortex_bool_t error_if_exists;
    vortex_bool_t flush_on_close;
    vortex_bool_t save_vectors_on_close;
    vortex_bool_t enable_wal;
    vortex_bool_t sync_wal_on_commit;
    vortex_bool_t enable_background_compaction;

    size_t memtable_bytes;
    size_t block_cache_bytes;
    size_t block_cache_shards;
    vortex_eviction_policy_t block_cache_policy;
    vortex_compaction_strategy_t compaction_strategy;
    size_t l0_compaction_trigger;
    uint64_t compaction_rate_limit_bps;

    vortex_isolation_level_t default_isolation;
    vortex_concurrency_mode_t default_concurrency;
    uint64_t lock_timeout_ms;
    vortex_bool_t enable_deadlock_detection;
    vortex_bool_t enable_vector_index;
    uint8_t reserved1[6];

    uint32_t vector_dimensions;
    vortex_metric_t vector_metric;
    vortex_vector_precision_t vector_precision;
    uint32_t hnsw_max_m;
    uint32_t hnsw_ef_construction;
    uint32_t hnsw_default_ef_search;
    uint64_t hnsw_seed;
} vortex_options_t;

/**
 * @brief Range scan options. Always initialize via `vortex_scan_options_default()`.
 */
typedef struct vortex_scan_options {
    uint32_t struct_size;
    uint32_t reserved0;
    uint64_t snapshot_sequence;        /* VORTEX_SNAPSHOT_LATEST for latest published */
    size_t offset;
    size_t limit;                      /* 0 = unlimited */
    vortex_bool_t start_inclusive;
    vortex_bool_t end_inclusive;
    vortex_bool_t fill_cache;
    vortex_bool_t include_tombstones;
    vortex_bool_t verify_checksums;
    uint8_t reserved1[3];
} vortex_scan_options_t;

/**
 * @brief Rollup aggregation options. Always initialize via `vortex_rollup_options_default()`.
 */
typedef struct vortex_rollup_options {
    uint32_t struct_size;
    uint32_t reserved0;
    uint64_t window_size;
    uint64_t slide_interval;           /* 0 or == window_size => tumbling */
    uint64_t alignment_offset;
    double rate_unit_ns;
    vortex_rate_mode_t rate_mode;
    vortex_fill_policy_t fill_policy;
    vortex_value_encoding_t value_encoding;
    uint32_t reserved1;
    uint64_t snapshot_sequence;        /* VORTEX_SNAPSHOT_LATEST for latest published */
    size_t max_buckets;                /* 0 = unlimited */
    vortex_bool_t align_to_range_start;
    vortex_bool_t require_full_window;
    vortex_bool_t start_inclusive;
    vortex_bool_t end_inclusive;
    uint8_t reserved2[4];
} vortex_rollup_options_t;

/**
 * @brief Transaction begin options. Always initialize via `vortex_txn_options_default()`.
 */
typedef struct vortex_txn_options {
    uint32_t struct_size;
    vortex_isolation_level_t isolation;
    vortex_concurrency_mode_t concurrency;
    vortex_bool_t read_only;
    vortex_bool_t sync_wal;
    uint8_t has_sync_wal_override;
    uint8_t reserved0;
    uint64_t lock_timeout_ms;
} vortex_txn_options_t;

/**
 * @brief Hybrid time-series + vector similarity query specification.
 *        Always initialize via `vortex_hybrid_query_default()`.
 */
typedef struct vortex_hybrid_query {
    uint32_t struct_size;
    uint32_t dimensions;
    const float* query_vector;
    size_t top_k;

    vortex_bool_t override_metric;
    uint8_t reserved0[3];
    vortex_metric_t metric;
    float max_distance;                /* <= 0 or +Inf when unused; default +Inf */
    vortex_bool_t has_max_distance;
    vortex_bool_t has_time_window;
    vortex_bool_t start_inclusive;
    vortex_bool_t end_inclusive;

    uint64_t start_ts;
    uint64_t end_ts;
    const uint64_t* series_ids;
    size_t series_id_count;
    uint64_t required_tag_mask;
    uint64_t excluded_tag_mask;

    /* Optional LSM metric filter / enrichment */
    vortex_bool_t enable_metric_filter;
    vortex_bool_t attach_metric_value;
    vortex_bool_t has_min_metric;
    vortex_bool_t has_max_metric;
    vortex_value_encoding_t metric_encoding;
    double min_metric_value;
    double max_metric_value;

    /* Strategy, HNSW & scoring controls */
    vortex_hybrid_strategy_t strategy;
    vortex_hybrid_score_mode_t score_mode;
    uint32_t ef_search;
    uint32_t ef_upper;
    double temporal_weight;
    double decay_half_life;
    double metric_weight;
    double rrf_k;
    vortex_bool_t prefer_higher_metric;
    vortex_bool_t allow_exact_fallback;
    uint8_t reserved1[6];
    uint64_t snapshot_sequence;        /* VORTEX_SNAPSHOT_LATEST for latest published */
} vortex_hybrid_query_t;

/**
 * @brief Snapshot of operational statistics across VortexDB subsystems.
 */
typedef struct vortex_db_stats {
    uint32_t struct_size;
    vortex_bool_t is_open;
    vortex_bool_t in_memory;
    vortex_bool_t vector_index_enabled;
    uint8_t reserved0;

    uint64_t published_sequence;
    uint64_t active_memtable_entries;
    uint64_t active_memtable_bytes;
    uint64_t lsm_total_sstables;
    uint64_t lsm_total_bytes;
    uint64_t vector_count;
    uint32_t vector_dimensions;
    uint32_t reserved1;

    uint64_t block_cache_hits;
    uint64_t block_cache_misses;
    uint64_t block_cache_usage_bytes;

    uint64_t compactions_completed;
    uint64_t point_queries;
    uint64_t range_scans;
    uint64_t rollup_queries;
    uint64_t hybrid_queries;

    uint64_t txns_committed;
    uint64_t txns_rolled_back;
    uint64_t txns_aborted;
    uint64_t active_transactions;
    uint64_t active_snapshots;
} vortex_db_stats_t;

/* ============================================================================
 * 1. Version, Diagnostics & Memory Management
 * ============================================================================ */

VORTEX_API const char* vortex_version_string(void);
VORTEX_API void vortex_version_numbers(int32_t* major, int32_t* minor, int32_t* patch);
VORTEX_API uint32_t vortex_abi_version(void);
VORTEX_API const char* vortex_status_name(vortex_status_t status);

/**
 * @brief Returns the thread-local error message from the last C API call on this thread
 *        (empty string "" if the last call succeeded).
 */
VORTEX_API const char* vortex_last_error_message(void);
VORTEX_API void vortex_clear_last_error(void);

VORTEX_API void vortex_bytes_free(vortex_bytes_t* bytes);
VORTEX_API void vortex_string_free(char* str);
VORTEX_API void vortex_rollup_result_free(vortex_rollup_result_t* result);
VORTEX_API void vortex_hybrid_result_free(vortex_hybrid_result_t* result);

/* ============================================================================
 * 2. Database Lifecycle & Maintenance
 * ============================================================================ */

VORTEX_API void vortex_options_default(vortex_options_t* out_options);

VORTEX_API vortex_status_t vortex_open(const vortex_options_t* options, vortex_db_t** out_db);
VORTEX_API vortex_status_t vortex_close(vortex_db_t* db);

VORTEX_API vortex_status_t vortex_flush(vortex_db_t* db, vortex_bool_t wait);
VORTEX_API vortex_status_t vortex_compact(vortex_db_t* db);
VORTEX_API vortex_status_t vortex_checkpoint(vortex_db_t* db);

VORTEX_API uint64_t vortex_published_sequence(const vortex_db_t* db);
VORTEX_API vortex_status_t vortex_get_stats(const vortex_db_t* db, vortex_db_stats_t* out_stats);

/* ============================================================================
 * 3. Time-Series KV CRUD & Bulk Telemetry Ingest
 * ============================================================================ */

VORTEX_API vortex_status_t vortex_put(vortex_db_t* db,
                                      uint64_t series_id,
                                      uint64_t timestamp,
                                      const uint8_t* value,
                                      size_t value_len,
                                      vortex_bool_t sync_wal,
                                      uint64_t* out_commit_seq);

VORTEX_API vortex_status_t vortex_put_f64(vortex_db_t* db,
                                          uint64_t series_id,
                                          uint64_t timestamp,
                                          double value,
                                          vortex_bool_t sync_wal,
                                          uint64_t* out_commit_seq);

VORTEX_API vortex_status_t vortex_get(const vortex_db_t* db,
                                      uint64_t series_id,
                                      uint64_t timestamp,
                                      vortex_bytes_t* out_value);

VORTEX_API vortex_status_t vortex_get_f64(const vortex_db_t* db,
                                          uint64_t series_id,
                                          uint64_t timestamp,
                                          double* out_value);

VORTEX_API vortex_status_t vortex_exists(const vortex_db_t* db,
                                         uint64_t series_id,
                                         uint64_t timestamp,
                                         vortex_bool_t* out_exists);

VORTEX_API vortex_status_t vortex_delete(vortex_db_t* db,
                                         uint64_t series_id,
                                         uint64_t timestamp,
                                         vortex_bool_t sync_wal,
                                         uint64_t* out_commit_seq);

VORTEX_API vortex_status_t vortex_ingest_points(vortex_db_t* db,
                                                uint64_t series_id,
                                                const vortex_datapoint_t* points,
                                                size_t point_count,
                                                vortex_bool_t sync_wal,
                                                uint64_t* out_commit_seq);

/* ============================================================================
 * 4. Atomic Write Batches
 * ============================================================================ */

VORTEX_API vortex_write_batch_t* vortex_write_batch_create(void);
VORTEX_API void vortex_write_batch_destroy(vortex_write_batch_t* batch);
VORTEX_API void vortex_write_batch_clear(vortex_write_batch_t* batch);
VORTEX_API size_t vortex_write_batch_count(const vortex_write_batch_t* batch);

VORTEX_API vortex_status_t vortex_write_batch_put(vortex_write_batch_t* batch,
                                                  uint64_t series_id,
                                                  uint64_t timestamp,
                                                  const uint8_t* value,
                                                  size_t value_len);

VORTEX_API vortex_status_t vortex_write_batch_put_f64(vortex_write_batch_t* batch,
                                                      uint64_t series_id,
                                                      uint64_t timestamp,
                                                      double value);

VORTEX_API vortex_status_t vortex_write_batch_delete(vortex_write_batch_t* batch,
                                                     uint64_t series_id,
                                                     uint64_t timestamp);

VORTEX_API vortex_status_t vortex_write_batch_commit(vortex_db_t* db,
                                                     vortex_write_batch_t* batch,
                                                     vortex_bool_t sync_wal,
                                                     uint64_t* out_commit_seq);

/* ============================================================================
 * 5. Streaming Range Scan Cursors
 * ============================================================================ */

VORTEX_API void vortex_scan_options_default(vortex_scan_options_t* out_options);

VORTEX_API vortex_status_t vortex_scan_open(const vortex_db_t* db,
                                            uint64_t start_series,
                                            uint64_t start_ts,
                                            uint64_t end_series,
                                            uint64_t end_ts,
                                            const vortex_scan_options_t* options,
                                            vortex_scan_iter_t** out_iter);

VORTEX_API vortex_status_t vortex_scan_series_open(const vortex_db_t* db,
                                                   uint64_t series_id,
                                                   uint64_t start_ts,
                                                   uint64_t end_ts,
                                                   const vortex_scan_options_t* options,
                                                   vortex_scan_iter_t** out_iter);

VORTEX_API vortex_bool_t vortex_scan_iter_valid(const vortex_scan_iter_t* iter);
VORTEX_API void vortex_scan_iter_next(vortex_scan_iter_t* iter);
VORTEX_API vortex_status_t vortex_scan_iter_status(const vortex_scan_iter_t* iter);
VORTEX_API vortex_status_t vortex_scan_iter_entry(const vortex_scan_iter_t* iter,
                                                  vortex_scan_entry_view_t* out_view);
VORTEX_API void vortex_scan_iter_destroy(vortex_scan_iter_t* iter);

/* ============================================================================
 * 6. Time-Series Rollup & Downsampling
 * ============================================================================ */

VORTEX_API void vortex_rollup_options_default(vortex_rollup_options_t* out_options);

VORTEX_API vortex_status_t vortex_rollup_series(const vortex_db_t* db,
                                                uint64_t series_id,
                                                uint64_t start_ts,
                                                uint64_t end_ts,
                                                const vortex_rollup_options_t* options,
                                                vortex_rollup_result_t* out_result);

VORTEX_API vortex_status_t vortex_rollup_multi_series(const vortex_db_t* db,
                                                      const uint64_t* series_ids,
                                                      size_t series_count,
                                                      uint64_t start_ts,
                                                      uint64_t end_ts,
                                                      const vortex_rollup_options_t* options,
                                                      vortex_rollup_result_t* out_result);

/* ============================================================================
 * 7. Vector Index & Hybrid Time-Series + Vector Search
 * ============================================================================ */

VORTEX_API vortex_status_t vortex_vector_insert(vortex_db_t* db,
                                                uint64_t vector_id,
                                                uint64_t series_id,
                                                uint64_t timestamp,
                                                uint64_t tag_bits,
                                                const float* values,
                                                uint32_t dimensions);

VORTEX_API vortex_status_t vortex_vector_upsert(vortex_db_t* db,
                                                uint64_t vector_id,
                                                uint64_t series_id,
                                                uint64_t timestamp,
                                                uint64_t tag_bits,
                                                const float* values,
                                                uint32_t dimensions);

VORTEX_API vortex_status_t vortex_vector_delete(vortex_db_t* db, uint64_t vector_id);

VORTEX_API vortex_status_t vortex_vector_get(const vortex_db_t* db,
                                             uint64_t vector_id,
                                             float* out_values,
                                             uint32_t capacity_dims,
                                             uint32_t* out_dims);

VORTEX_API void vortex_hybrid_query_default(vortex_hybrid_query_t* out_query);

VORTEX_API vortex_status_t vortex_hybrid_search(const vortex_db_t* db,
                                                const vortex_hybrid_query_t* query,
                                                vortex_hybrid_result_t* out_result);

/**
 * @brief Format Cost-Based Optimizer EXPLAIN plan into a newly allocated C string.
 *        Release `*out_plan_text` via `vortex_string_free()`.
 */
VORTEX_API vortex_status_t vortex_hybrid_explain(const vortex_db_t* db,
                                                 const vortex_hybrid_query_t* query,
                                                 char** out_plan_text);

/* ============================================================================
 * 8. ACID MVCC Transactions & Standalone Snapshots
 * ============================================================================ */

VORTEX_API void vortex_txn_options_default(vortex_txn_options_t* out_options);

VORTEX_API vortex_status_t vortex_txn_begin(vortex_db_t* db,
                                            const vortex_txn_options_t* options,
                                            vortex_txn_t** out_txn);

VORTEX_API vortex_status_t vortex_txn_put(vortex_txn_t* txn,
                                          uint64_t series_id,
                                          uint64_t timestamp,
                                          const uint8_t* value,
                                          size_t value_len);

VORTEX_API vortex_status_t vortex_txn_put_f64(vortex_txn_t* txn,
                                              uint64_t series_id,
                                              uint64_t timestamp,
                                              double value);

VORTEX_API vortex_status_t vortex_txn_delete(vortex_txn_t* txn,
                                             uint64_t series_id,
                                             uint64_t timestamp);

VORTEX_API vortex_status_t vortex_txn_get(vortex_txn_t* txn,
                                          uint64_t series_id,
                                          uint64_t timestamp,
                                          vortex_bytes_t* out_value);

VORTEX_API vortex_status_t vortex_txn_get_f64(vortex_txn_t* txn,
                                              uint64_t series_id,
                                              uint64_t timestamp,
                                              double* out_value);

VORTEX_API vortex_status_t vortex_txn_get_for_update(vortex_txn_t* txn,
                                                     uint64_t series_id,
                                                     uint64_t timestamp,
                                                     vortex_bytes_t* out_value);

VORTEX_API vortex_status_t vortex_txn_savepoint(vortex_txn_t* txn, const char* name);
VORTEX_API vortex_status_t vortex_txn_rollback_to_savepoint(vortex_txn_t* txn, const char* name);
VORTEX_API vortex_status_t vortex_txn_release_savepoint(vortex_txn_t* txn, const char* name);

VORTEX_API vortex_status_t vortex_txn_commit(vortex_txn_t* txn, uint64_t* out_commit_seq);
VORTEX_API vortex_status_t vortex_txn_rollback(vortex_txn_t* txn);

VORTEX_API uint64_t vortex_txn_id(const vortex_txn_t* txn);
VORTEX_API uint64_t vortex_txn_start_sequence(const vortex_txn_t* txn);
VORTEX_API void vortex_txn_destroy(vortex_txn_t* txn);

VORTEX_API vortex_status_t vortex_snapshot_acquire(vortex_db_t* db,
                                                   vortex_snapshot_t** out_snapshot);
VORTEX_API uint64_t vortex_snapshot_sequence(const vortex_snapshot_t* snapshot);
VORTEX_API vortex_status_t vortex_snapshot_get(const vortex_snapshot_t* snapshot,
                                               uint64_t series_id,
                                               uint64_t timestamp,
                                               vortex_bytes_t* out_value);
VORTEX_API vortex_status_t vortex_snapshot_get_f64(const vortex_snapshot_t* snapshot,
                                                   uint64_t series_id,
                                                   uint64_t timestamp,
                                                   double* out_value);
VORTEX_API void vortex_snapshot_destroy(vortex_snapshot_t* snapshot);

#ifdef __cplusplus
}
#endif

#endif /* VORTEXDB_C_API_H */
