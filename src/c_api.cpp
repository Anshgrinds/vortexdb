#include "vortex/vortexdb.h"
#include "vortex/client.hpp"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

inline constexpr const char* kCApiVersionString = "0.26.0";

thread_local std::string tls_last_error;

void clear_error() noexcept {
    tls_last_error.clear();
}

void set_error(std::string_view msg) noexcept {
    try {
        tls_last_error.assign(msg.data(), msg.size());
    } catch (...) {
        tls_last_error.clear();
    }
}

vortex_status_t to_c_status(const vortex::Status& st) noexcept {
    if (st.ok()) {
        clear_error();
        return VORTEX_OK;
    }
    set_error(st.message().empty() ? std::string_view(st.to_string()) : st.message());
    switch (st.code()) {
        case vortex::StatusCode::OK: return VORTEX_OK;
        case vortex::StatusCode::NotFound: return VORTEX_ERR_NOT_FOUND;
        case vortex::StatusCode::AlreadyExists: return VORTEX_ERR_ALREADY_EXISTS;
        case vortex::StatusCode::InvalidArgument: return VORTEX_ERR_INVALID_ARGUMENT;
        case vortex::StatusCode::Corruption: return VORTEX_ERR_CORRUPTION;
        case vortex::StatusCode::IOError: return VORTEX_ERR_IO;
        case vortex::StatusCode::OutOfMemory: return VORTEX_ERR_OUT_OF_MEMORY;
        case vortex::StatusCode::EndOfIteration: return VORTEX_ERR_END_OF_ITERATION;
        case vortex::StatusCode::NotSupported: return VORTEX_ERR_NOT_SUPPORTED;
        case vortex::StatusCode::Conflict: return VORTEX_ERR_CONFLICT;
        case vortex::StatusCode::Aborted: return VORTEX_ERR_ABORTED;
        case vortex::StatusCode::TimedOut: return VORTEX_ERR_TIMED_OUT;
        default: return VORTEX_ERR_INTERNAL;
    }
}

vortex_status_t fail_status(vortex_status_t code, std::string_view msg) noexcept {
    set_error(msg);
    return code;
}

vortex_status_t copy_string_to_bytes(std::string_view src, vortex_bytes_t* out) noexcept {
    if (out == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_value must not be null");
    }
    out->data = nullptr;
    out->length = 0;

    auto* buf = static_cast<uint8_t*>(std::malloc(src.size() + 1));
    if (buf == nullptr) {
        return fail_status(VORTEX_ERR_OUT_OF_MEMORY, "Out of memory allocating vortex_bytes_t");
    }
    if (!src.empty()) {
        std::memcpy(buf, src.data(), src.size());
    }
    buf[src.size()] = 0;
    out->data = buf;
    out->length = src.size();
    clear_error();
    return VORTEX_OK;
}

bool parse_metric(vortex_metric_t m, vortex::MetricType& out) noexcept {
    switch (m) {
        case VORTEX_METRIC_L2: out = vortex::MetricType::L2Distance; return true;
        case VORTEX_METRIC_COSINE: out = vortex::MetricType::CosineSimilarity; return true;
        case VORTEX_METRIC_DOT_PRODUCT: out = vortex::MetricType::DotProduct; return true;
        default: return false;
    }
}

bool parse_precision(vortex_vector_precision_t p, vortex::VectorPrecision& out) noexcept {
    switch (p) {
        case VORTEX_PRECISION_FP32: out = vortex::VectorPrecision::FP32; return true;
        case VORTEX_PRECISION_FP16: out = vortex::VectorPrecision::FP16; return true;
        default: return false;
    }
}

bool parse_eviction(vortex_eviction_policy_t e, vortex::EvictionPolicy& out) noexcept {
    switch (e) {
        case VORTEX_EVICTION_LRU: out = vortex::EvictionPolicy::LRU; return true;
        case VORTEX_EVICTION_TWO_Q: out = vortex::EvictionPolicy::TwoQ; return true;
        default: return false;
    }
}

bool parse_compaction(vortex_compaction_strategy_t c, vortex::CompactionStrategy& out) noexcept {
    switch (c) {
        case VORTEX_COMPACTION_LEVELLED: out = vortex::CompactionStrategy::Levelled; return true;
        case VORTEX_COMPACTION_SIZE_TIERED: out = vortex::CompactionStrategy::SizeTiered; return true;
        default: return false;
    }
}

bool parse_isolation(vortex_isolation_level_t iso, vortex::IsolationLevel& out) noexcept {
    switch (iso) {
        case VORTEX_ISOLATION_READ_COMMITTED: out = vortex::IsolationLevel::ReadCommitted; return true;
        case VORTEX_ISOLATION_SNAPSHOT: out = vortex::IsolationLevel::SnapshotIsolation; return true;
        case VORTEX_ISOLATION_SERIALIZABLE: out = vortex::IsolationLevel::Serializable; return true;
        default: return false;
    }
}

bool parse_concurrency(vortex_concurrency_mode_t mode, vortex::ConcurrencyMode& out) noexcept {
    switch (mode) {
        case VORTEX_CONCURRENCY_OPTIMISTIC: out = vortex::ConcurrencyMode::Optimistic; return true;
        case VORTEX_CONCURRENCY_PESSIMISTIC: out = vortex::ConcurrencyMode::Pessimistic; return true;
        default: return false;
    }
}

bool parse_rate_mode(vortex_rate_mode_t mode, vortex::RateMode& out) noexcept {
    switch (mode) {
        case VORTEX_RATE_LINEAR_SLOPE: out = vortex::RateMode::LinearSlope; return true;
        case VORTEX_RATE_COUNTER_RESET_AWARE: out = vortex::RateMode::CounterResetAware; return true;
        default: return false;
    }
}

bool parse_fill_policy(vortex_fill_policy_t fp, vortex::FillPolicy& out) noexcept {
    switch (fp) {
        case VORTEX_FILL_SKIP: out = vortex::FillPolicy::Skip; return true;
        case VORTEX_FILL_ZERO: out = vortex::FillPolicy::Zero; return true;
        case VORTEX_FILL_NAN: out = vortex::FillPolicy::NaN; return true;
        case VORTEX_FILL_CARRY_FORWARD: out = vortex::FillPolicy::CarryForward; return true;
        default: return false;
    }
}

bool parse_value_encoding(vortex_value_encoding_t enc, vortex::ValueEncoding& out) noexcept {
    switch (enc) {
        case VORTEX_ENCODING_FLOAT64_LE: out = vortex::ValueEncoding::Float64LE; return true;
        case VORTEX_ENCODING_FLOAT32_LE: out = vortex::ValueEncoding::Float32LE; return true;
        case VORTEX_ENCODING_ASCII_DECIMAL: out = vortex::ValueEncoding::AsciiDecimal; return true;
        default: return false;
    }
}

bool parse_hybrid_strategy(vortex_hybrid_strategy_t s, vortex::HybridExecutionStrategy& out) noexcept {
    switch (s) {
        case VORTEX_HYBRID_AUTO: out = vortex::HybridExecutionStrategy::Auto; return true;
        case VORTEX_HYBRID_PRE_FILTER_EXACT: out = vortex::HybridExecutionStrategy::PreFilterExactScan; return true;
        case VORTEX_HYBRID_FILTERED_HNSW: out = vortex::HybridExecutionStrategy::FilteredHnswBeam; return true;
        case VORTEX_HYBRID_POST_FILTER_HNSW: out = vortex::HybridExecutionStrategy::PostFilterHnsw; return true;
        case VORTEX_HYBRID_FILTERED_IVF_PQ: out = vortex::HybridExecutionStrategy::FilteredIvfPq; return true;
        case VORTEX_HYBRID_TS_DRIVEN_JOIN: out = vortex::HybridExecutionStrategy::TimeSeriesDrivenJoin; return true;
        default: return false;
    }
}

vortex_hybrid_strategy_t to_c_hybrid_strategy(vortex::HybridExecutionStrategy s) noexcept {
    switch (s) {
        case vortex::HybridExecutionStrategy::Auto: return VORTEX_HYBRID_AUTO;
        case vortex::HybridExecutionStrategy::PreFilterExactScan: return VORTEX_HYBRID_PRE_FILTER_EXACT;
        case vortex::HybridExecutionStrategy::FilteredHnswBeam: return VORTEX_HYBRID_FILTERED_HNSW;
        case vortex::HybridExecutionStrategy::PostFilterHnsw: return VORTEX_HYBRID_POST_FILTER_HNSW;
        case vortex::HybridExecutionStrategy::FilteredIvfPq: return VORTEX_HYBRID_FILTERED_IVF_PQ;
        case vortex::HybridExecutionStrategy::TimeSeriesDrivenJoin: return VORTEX_HYBRID_TS_DRIVEN_JOIN;
        default: return VORTEX_HYBRID_AUTO;
    }
}

bool parse_score_mode(vortex_hybrid_score_mode_t m, vortex::HybridScoreMode& out) noexcept {
    switch (m) {
        case VORTEX_SCORE_VECTOR_ONLY: out = vortex::HybridScoreMode::VectorDistanceOnly; return true;
        case VORTEX_SCORE_TEMPORAL_DECAY: out = vortex::HybridScoreMode::TemporalDecayFusion; return true;
        case VORTEX_SCORE_METRIC_WEIGHT: out = vortex::HybridScoreMode::MetricWeightFusion; return true;
        case VORTEX_SCORE_RRF: out = vortex::HybridScoreMode::ReciprocalRankFusion; return true;
        default: return false;
    }
}

vortex_status_t build_hybrid_query_from_c(const vortex::VortexDB& db,
                                          const vortex_hybrid_query_t* q,
                                          vortex::HybridQueryBuilder& out_builder) {
    if (q == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "query must not be null");
    }
    if (q->struct_size != sizeof(vortex_hybrid_query_t)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT,
                           "vortex_hybrid_query_t::struct_size mismatch; call vortex_hybrid_query_default()");
    }
    if (q->dimensions == 0 || q->query_vector == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT,
                           "Hybrid query requires non-null query_vector and dimensions > 0");
    }
    if (q->series_id_count > 0 && q->series_ids == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT,
                           "series_ids is null while series_id_count > 0");
    }

    vortex::HybridExecutionStrategy strat{};
    if (!parse_hybrid_strategy(q->strategy, strat)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "Invalid hybrid strategy enum value");
    }
    vortex::HybridScoreMode score_mode{};
    if (!parse_score_mode(q->score_mode, score_mode)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "Invalid hybrid score_mode enum value");
    }
    vortex::ValueEncoding metric_enc{};
    if (!parse_value_encoding(q->metric_encoding, metric_enc)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "Invalid metric_encoding enum value");
    }

    auto builder = db.hybrid_search(std::span<const float>(q->query_vector, q->dimensions));
    builder.top_k(q->top_k)
        .strategy(strat)
        .ef_search(q->ef_search)
        .ef_upper(q->ef_upper > 0 ? q->ef_upper : 1u)
        .allow_exact_fallback(q->allow_exact_fallback != 0)
        .require_tags(q->required_tag_mask)
        .exclude_tags(q->excluded_tag_mask);

    if (q->override_metric != 0) {
        vortex::MetricType m{};
        if (!parse_metric(q->metric, m)) {
            return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "Invalid vector metric enum value");
        }
        builder.metric(m);
    }
    if (q->has_max_distance != 0) {
        builder.max_distance(q->max_distance);
    }
    if (q->has_time_window != 0) {
        builder.time_window(q->start_ts, q->end_ts,
                            q->start_inclusive != 0, q->end_inclusive != 0);
    }
    if (q->series_id_count > 0) {
        builder.series(std::span<const uint64_t>(q->series_ids, q->series_id_count));
    }
    if (q->enable_metric_filter != 0) {
        if (q->has_min_metric != 0 && q->has_max_metric != 0) {
            builder.where_metric_between(q->min_metric_value, q->max_metric_value, metric_enc);
        } else if (q->has_min_metric != 0) {
            builder.where_metric_min(q->min_metric_value, metric_enc);
        } else if (q->has_max_metric != 0) {
            builder.where_metric_max(q->max_metric_value, metric_enc);
        } else {
            builder.attach_metric(metric_enc);
        }
    } else if (q->attach_metric_value != 0) {
        builder.attach_metric(metric_enc);
    }

    switch (score_mode) {
        case vortex::HybridScoreMode::VectorDistanceOnly:
            builder.score_vector_only();
            break;
        case vortex::HybridScoreMode::TemporalDecayFusion:
            builder.score_temporal_decay(q->temporal_weight, q->decay_half_life);
            break;
        case vortex::HybridScoreMode::MetricWeightFusion:
            builder.score_metric_weight(q->metric_weight, q->prefer_higher_metric != 0);
            break;
        case vortex::HybridScoreMode::ReciprocalRankFusion:
            builder.score_rrf(q->rrf_k > 0.0 ? q->rrf_k : 60.0);
            break;
    }

    if (q->snapshot_sequence != VORTEX_SNAPSHOT_LATEST) {
        builder.at_snapshot(q->snapshot_sequence);
    }

    out_builder = std::move(builder);
    return VORTEX_OK;
}

vortex_status_t populate_rollup_result(const std::vector<vortex::RollupBucket>& buckets,
                                       vortex_rollup_result_t* out_result) noexcept {
    out_result->buckets = nullptr;
    out_result->count = 0;
    if (buckets.empty()) {
        clear_error();
        return VORTEX_OK;
    }
    auto* arr = static_cast<vortex_rollup_bucket_t*>(
        std::calloc(buckets.size(), sizeof(vortex_rollup_bucket_t)));
    if (arr == nullptr) {
        return fail_status(VORTEX_ERR_OUT_OF_MEMORY, "Out of memory allocating rollup buckets");
    }
    for (size_t i = 0; i < buckets.size(); ++i) {
        const auto& b = buckets[i];
        arr[i].series_id = b.series_id;
        arr[i].window_start = b.window_start;
        arr[i].window_end = b.window_end;
        arr[i].count = b.count;
        arr[i].sum = b.sum;
        arr[i].avg = b.avg;
        arr[i].min = b.min;
        arr[i].max = b.max;
        arr[i].rate = b.rate;
        arr[i].first_timestamp = b.first_timestamp;
        arr[i].last_timestamp = b.last_timestamp;
        arr[i].first_value = b.first_value;
        arr[i].last_value = b.last_value;
        arr[i].has_rate = b.has_rate ? 1u : 0u;
        arr[i].is_filled = b.is_filled ? 1u : 0u;
    }
    out_result->buckets = arr;
    out_result->count = buckets.size();
    clear_error();
    return VORTEX_OK;
}

} // namespace

// ============================================================================
// Opaque C Handle Wrapper Structs
// ============================================================================

struct vortex_db {
    std::unique_ptr<vortex::VortexDB> impl;
};

struct vortex_write_batch {
    std::vector<vortex::WriteBatchOp> ops;
};

struct vortex_scan_iter {
    vortex::ScanIterator iter;
};

struct vortex_txn {
    vortex::Transaction txn;
    explicit vortex_txn(vortex::Transaction t) noexcept : txn(std::move(t)) {}
};

struct vortex_snapshot {
    vortex::ManagedSnapshot snap;
    explicit vortex_snapshot(vortex::ManagedSnapshot s) noexcept : snap(std::move(s)) {}
};

#define VORTEX_C_TRY try {
#define VORTEX_C_CATCH                                                                 \
    } catch (const std::bad_alloc&) {                                                  \
        return fail_status(VORTEX_ERR_OUT_OF_MEMORY, "Out of memory");                 \
    } catch (const std::exception& e) {                                                \
        return fail_status(VORTEX_ERR_INTERNAL, e.what());                             \
    } catch (...) {                                                                    \
        return fail_status(VORTEX_ERR_INTERNAL, "Unknown internal C++ exception");     \
    }

extern "C" {

// ============================================================================
// 1. Version, Diagnostics & Memory Management
// ============================================================================

const char* vortex_version_string(void) {
    return kCApiVersionString;
}

void vortex_version_numbers(int32_t* major, int32_t* minor, int32_t* patch) {
    if (major != nullptr) *major = VORTEX_C_VERSION_MAJOR;
    if (minor != nullptr) *minor = VORTEX_C_VERSION_MINOR;
    if (patch != nullptr) *patch = VORTEX_C_VERSION_PATCH;
}

uint32_t vortex_abi_version(void) {
    return VORTEX_C_ABI_VERSION;
}

const char* vortex_status_name(vortex_status_t status) {
    switch (status) {
        case VORTEX_OK: return "OK";
        case VORTEX_ERR_NOT_FOUND: return "NotFound";
        case VORTEX_ERR_ALREADY_EXISTS: return "AlreadyExists";
        case VORTEX_ERR_INVALID_ARGUMENT: return "InvalidArgument";
        case VORTEX_ERR_CORRUPTION: return "Corruption";
        case VORTEX_ERR_IO: return "IOError";
        case VORTEX_ERR_OUT_OF_MEMORY: return "OutOfMemory";
        case VORTEX_ERR_END_OF_ITERATION: return "EndOfIteration";
        case VORTEX_ERR_NOT_SUPPORTED: return "NotSupported";
        case VORTEX_ERR_CONFLICT: return "Conflict";
        case VORTEX_ERR_ABORTED: return "Aborted";
        case VORTEX_ERR_TIMED_OUT: return "TimedOut";
        case VORTEX_ERR_INTERNAL: return "InternalError";
        default: return "UnknownError";
    }
}

const char* vortex_last_error_message(void) {
    return tls_last_error.c_str();
}

void vortex_clear_last_error(void) {
    clear_error();
}

void vortex_bytes_free(vortex_bytes_t* bytes) {
    if (bytes == nullptr) {
        return;
    }
    if (bytes->data != nullptr) {
        std::free(bytes->data);
        bytes->data = nullptr;
    }
    bytes->length = 0;
}

void vortex_string_free(char* str) {
    if (str != nullptr) {
        std::free(str);
    }
}

void vortex_rollup_result_free(vortex_rollup_result_t* result) {
    if (result == nullptr) {
        return;
    }
    if (result->buckets != nullptr) {
        std::free(result->buckets);
        result->buckets = nullptr;
    }
    result->count = 0;
}

void vortex_hybrid_result_free(vortex_hybrid_result_t* result) {
    if (result == nullptr) {
        return;
    }
    if (result->hits != nullptr) {
        std::free(result->hits);
        result->hits = nullptr;
    }
    result->count = 0;
    result->strategy_used = VORTEX_HYBRID_AUTO;
    result->latency_us = 0.0;
}

// ============================================================================
// 2. Database Lifecycle & Maintenance
// ============================================================================

void vortex_options_default(vortex_options_t* out_options) {
    if (out_options == nullptr) {
        return;
    }
    std::memset(out_options, 0, sizeof(vortex_options_t));
    out_options->struct_size = static_cast<uint32_t>(sizeof(vortex_options_t));
    out_options->data_dir = nullptr;
    out_options->in_memory = 0;
    out_options->create_if_missing = 1;
    out_options->error_if_exists = 0;
    out_options->flush_on_close = 1;
    out_options->save_vectors_on_close = 1;
    out_options->enable_wal = 1;
    out_options->sync_wal_on_commit = 0;
    out_options->enable_background_compaction = 1;

    out_options->memtable_bytes = 4u * 1024u * 1024u;
    out_options->block_cache_bytes = 64u * 1024u * 1024u;
    out_options->block_cache_shards = 16u;
    out_options->block_cache_policy = VORTEX_EVICTION_TWO_Q;
    out_options->compaction_strategy = VORTEX_COMPACTION_LEVELLED;
    out_options->l0_compaction_trigger = 4u;
    out_options->compaction_rate_limit_bps = 0;

    out_options->default_isolation = VORTEX_ISOLATION_SNAPSHOT;
    out_options->default_concurrency = VORTEX_CONCURRENCY_OPTIMISTIC;
    out_options->lock_timeout_ms = 5000u;
    out_options->enable_deadlock_detection = 1;
    out_options->enable_vector_index = 0;

    out_options->vector_dimensions = 0;
    out_options->vector_metric = VORTEX_METRIC_L2;
    out_options->vector_precision = VORTEX_PRECISION_FP32;
    out_options->hnsw_max_m = 16u;
    out_options->hnsw_ef_construction = 200u;
    out_options->hnsw_default_ef_search = 64u;
    out_options->hnsw_seed = 0x564F525445584853ull;
}

vortex_status_t vortex_open(const vortex_options_t* options, vortex_db_t** out_db) {
    if (out_db == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_db must not be null");
    }
    *out_db = nullptr;
    if (options == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "options must not be null");
    }
    if (options->struct_size != sizeof(vortex_options_t)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT,
                           "vortex_options_t::struct_size mismatch; call vortex_options_default()");
    }

    VORTEX_C_TRY
    vortex::EvictionPolicy eviction{};
    vortex::CompactionStrategy comp{};
    vortex::IsolationLevel iso{};
    vortex::ConcurrencyMode conc{};
    vortex::MetricType metric{};
    vortex::VectorPrecision prec{};

    if (!parse_eviction(options->block_cache_policy, eviction) ||
        !parse_compaction(options->compaction_strategy, comp) ||
        !parse_isolation(options->default_isolation, iso) ||
        !parse_concurrency(options->default_concurrency, conc) ||
        !parse_metric(options->vector_metric, metric) ||
        !parse_precision(options->vector_precision, prec)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "Invalid enum value in vortex_options_t");
    }

    auto builder = vortex::VortexDB::builder();
    if (options->in_memory != 0) {
        builder.in_memory(true);
    } else if (options->data_dir != nullptr && options->data_dir[0] != '\0') {
        builder.data_dir(std::filesystem::path(options->data_dir));
    }

    builder.create_if_missing(options->create_if_missing != 0)
        .error_if_exists(options->error_if_exists != 0)
        .flush_on_close(options->flush_on_close != 0)
        .save_vectors_on_close(options->save_vectors_on_close != 0)
        .enable_wal(options->enable_wal != 0)
        .sync_wal_on_commit(options->sync_wal_on_commit != 0)
        .background_compaction(options->enable_background_compaction != 0)
        .memtable_size(options->memtable_bytes)
        .block_cache_size(options->block_cache_bytes)
        .block_cache_shards(options->block_cache_shards > 0 ? options->block_cache_shards : 16u)
        .block_cache_policy(eviction)
        .compaction_strategy(comp)
        .l0_compaction_trigger(options->l0_compaction_trigger > 0 ? options->l0_compaction_trigger : 4u)
        .compaction_rate_limit(options->compaction_rate_limit_bps)
        .default_isolation(iso)
        .default_concurrency(conc)
        .lock_timeout_ms(options->lock_timeout_ms)
        .deadlock_detection(options->enable_deadlock_detection != 0);

    if (options->enable_vector_index != 0) {
        builder.with_vector_index(options->vector_dimensions, metric, prec)
            .hnsw_params(
                options->hnsw_max_m > 0 ? options->hnsw_max_m : 16u,
                options->hnsw_ef_construction > 0 ? options->hnsw_ef_construction : 200u,
                options->hnsw_default_ef_search > 0 ? options->hnsw_default_ef_search : 64u)
            .hnsw_seed(options->hnsw_seed != 0 ? options->hnsw_seed : 0x564F525445584853ull);
    }

    auto res = builder.open();
    if (!res.ok()) {
        return to_c_status(res.status());
    }

    auto handle = std::make_unique<vortex_db>();
    handle->impl = std::move(res.value());
    *out_db = handle.release();
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_close(vortex_db_t* db) {
    if (db == nullptr) {
        clear_error();
        return VORTEX_OK;
    }
    VORTEX_C_TRY
    vortex::Status st = db->impl ? db->impl->close() : vortex::Status::OK();
    delete db;
    return to_c_status(st);
    VORTEX_C_CATCH
}

vortex_status_t vortex_flush(vortex_db_t* db, vortex_bool_t wait) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    VORTEX_C_TRY
    return to_c_status(db->impl->flush(wait != 0));
    VORTEX_C_CATCH
}

vortex_status_t vortex_compact(vortex_db_t* db) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    VORTEX_C_TRY
    return to_c_status(db->impl->compact());
    VORTEX_C_CATCH
}

vortex_status_t vortex_checkpoint(vortex_db_t* db) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    VORTEX_C_TRY
    return to_c_status(db->impl->checkpoint());
    VORTEX_C_CATCH
}

uint64_t vortex_published_sequence(const vortex_db_t* db) {
    if (db == nullptr || !db->impl) {
        return 0;
    }
    return db->impl->published_sequence();
}

vortex_status_t vortex_get_stats(const vortex_db_t* db, vortex_db_stats_t* out_stats) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (out_stats == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_stats must not be null");
    }
    if (out_stats->struct_size != 0 && out_stats->struct_size != sizeof(vortex_db_stats_t)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "vortex_db_stats_t::struct_size mismatch");
    }
    VORTEX_C_TRY
    const auto st = db->impl->stats();
    std::memset(out_stats, 0, sizeof(vortex_db_stats_t));
    out_stats->struct_size = static_cast<uint32_t>(sizeof(vortex_db_stats_t));
    out_stats->is_open = st.is_open ? 1u : 0u;
    out_stats->in_memory = st.in_memory ? 1u : 0u;
    out_stats->vector_index_enabled = st.vector_index_enabled ? 1u : 0u;
    out_stats->published_sequence = st.published_sequence;
    out_stats->active_memtable_entries = static_cast<uint64_t>(st.active_memtable_entries);
    out_stats->active_memtable_bytes = static_cast<uint64_t>(st.active_memtable_bytes);
    out_stats->lsm_total_sstables = static_cast<uint64_t>(st.lsm_total_sstables);
    out_stats->lsm_total_bytes = st.lsm_total_bytes;
    out_stats->vector_count = static_cast<uint64_t>(st.vector_count);
    out_stats->vector_dimensions = st.vector_dimensions;
    out_stats->block_cache_hits = st.block_cache.hits;
    out_stats->block_cache_misses = st.block_cache.misses;
    out_stats->block_cache_usage_bytes = static_cast<uint64_t>(st.block_cache.usage_bytes);
    out_stats->compactions_completed = st.compaction.compactions_completed;
    out_stats->point_queries = st.query.point_queries;
    out_stats->range_scans = st.query.range_scans;
    out_stats->rollup_queries = st.rollup.rollup_queries;
    out_stats->hybrid_queries = st.hybrid.queries_executed;
    out_stats->txns_committed = st.transactions.total_committed;
    out_stats->txns_rolled_back = st.transactions.total_rolled_back;
    out_stats->txns_aborted = st.transactions.total_aborted;
    out_stats->active_transactions = static_cast<uint64_t>(st.transactions.active_transactions);
    out_stats->active_snapshots = static_cast<uint64_t>(st.transactions.active_snapshots);
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

// ============================================================================
// 3. Time-Series KV CRUD & Bulk Telemetry Ingest
// ============================================================================

vortex_status_t vortex_put(vortex_db_t* db,
                           uint64_t series_id,
                           uint64_t timestamp,
                           const uint8_t* value,
                           size_t value_len,
                           vortex_bool_t sync_wal,
                           uint64_t* out_commit_seq) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (value_len > 0 && value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "value pointer is null with value_len > 0");
    }
    VORTEX_C_TRY
    const std::string_view sv(value != nullptr ? reinterpret_cast<const char*>(value) : "", value_len);
    auto res = db->impl->put(series_id, timestamp, sv, sync_wal != 0);
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    if (out_commit_seq != nullptr) {
        *out_commit_seq = res.value();
    }
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_put_f64(vortex_db_t* db,
                               uint64_t series_id,
                               uint64_t timestamp,
                               double value,
                               vortex_bool_t sync_wal,
                               uint64_t* out_commit_seq) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    VORTEX_C_TRY
    auto res = db->impl->put_f64(series_id, timestamp, value, sync_wal != 0);
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    if (out_commit_seq != nullptr) {
        *out_commit_seq = res.value();
    }
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_get(const vortex_db_t* db,
                           uint64_t series_id,
                           uint64_t timestamp,
                           vortex_bytes_t* out_value) {
    if (out_value != nullptr) {
        out_value->data = nullptr;
        out_value->length = 0;
    }
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (out_value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_value must not be null");
    }
    VORTEX_C_TRY
    auto res = db->impl->get(series_id, timestamp);
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    return copy_string_to_bytes(res.value(), out_value);
    VORTEX_C_CATCH
}

vortex_status_t vortex_get_f64(const vortex_db_t* db,
                               uint64_t series_id,
                               uint64_t timestamp,
                               double* out_value) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (out_value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_value must not be null");
    }
    VORTEX_C_TRY
    auto res = db->impl->get_f64(series_id, timestamp);
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    *out_value = res.value();
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_exists(const vortex_db_t* db,
                              uint64_t series_id,
                              uint64_t timestamp,
                              vortex_bool_t* out_exists) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (out_exists == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_exists must not be null");
    }
    VORTEX_C_TRY
    *out_exists = db->impl->exists(series_id, timestamp) ? 1u : 0u;
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_delete(vortex_db_t* db,
                              uint64_t series_id,
                              uint64_t timestamp,
                              vortex_bool_t sync_wal,
                              uint64_t* out_commit_seq) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    VORTEX_C_TRY
    auto res = db->impl->remove(series_id, timestamp, sync_wal != 0);
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    if (out_commit_seq != nullptr) {
        *out_commit_seq = res.value();
    }
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_ingest_points(vortex_db_t* db,
                                     uint64_t series_id,
                                     const vortex_datapoint_t* points,
                                     size_t point_count,
                                     vortex_bool_t sync_wal,
                                     uint64_t* out_commit_seq) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (point_count > 0 && points == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "points is null while point_count > 0");
    }
    VORTEX_C_TRY
    auto ingest = db->impl->ingest_telemetry(series_id);
    ingest.sync_wal(sync_wal != 0);
    for (size_t i = 0; i < point_count; ++i) {
        ingest.point(points[i].timestamp, points[i].value);
    }
    auto res = ingest.commit();
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    if (out_commit_seq != nullptr) {
        *out_commit_seq = res.value().commit_sequence;
    }
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

// ============================================================================
// 4. Atomic Write Batches
// ============================================================================

vortex_write_batch_t* vortex_write_batch_create(void) {
    try {
        clear_error();
        return new vortex_write_batch();
    } catch (...) {
        set_error("Out of memory creating write batch");
        return nullptr;
    }
}

void vortex_write_batch_destroy(vortex_write_batch_t* batch) {
    delete batch;
}

void vortex_write_batch_clear(vortex_write_batch_t* batch) {
    if (batch != nullptr) {
        batch->ops.clear();
    }
}

size_t vortex_write_batch_count(const vortex_write_batch_t* batch) {
    return batch != nullptr ? batch->ops.size() : 0u;
}

vortex_status_t vortex_write_batch_put(vortex_write_batch_t* batch,
                                       uint64_t series_id,
                                       uint64_t timestamp,
                                       const uint8_t* value,
                                       size_t value_len) {
    if (batch == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "batch handle is null");
    }
    if (value_len > 0 && value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "value pointer is null with value_len > 0");
    }
    VORTEX_C_TRY
    vortex::WriteBatchOp op;
    op.series_id = series_id;
    op.timestamp = timestamp;
    op.entry_type = vortex::EntryType::Put;
    if (value_len > 0) {
        op.value.assign(reinterpret_cast<const char*>(value), value_len);
    }
    batch->ops.push_back(std::move(op));
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_write_batch_put_f64(vortex_write_batch_t* batch,
                                           uint64_t series_id,
                                           uint64_t timestamp,
                                           double value) {
    if (batch == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "batch handle is null");
    }
    VORTEX_C_TRY
    vortex::WriteBatchOp op;
    op.series_id = series_id;
    op.timestamp = timestamp;
    op.entry_type = vortex::EntryType::Put;
    op.value = vortex::encode_float64_le(value);
    batch->ops.push_back(std::move(op));
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_write_batch_delete(vortex_write_batch_t* batch,
                                          uint64_t series_id,
                                          uint64_t timestamp) {
    if (batch == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "batch handle is null");
    }
    VORTEX_C_TRY
    vortex::WriteBatchOp op;
    op.series_id = series_id;
    op.timestamp = timestamp;
    op.entry_type = vortex::EntryType::Delete;
    batch->ops.push_back(std::move(op));
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_write_batch_commit(vortex_db_t* db,
                                          vortex_write_batch_t* batch,
                                          vortex_bool_t sync_wal,
                                          uint64_t* out_commit_seq) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (batch == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "batch handle is null");
    }
    VORTEX_C_TRY
    auto wb = db->impl->write_batch();
    wb.sync_wal(sync_wal != 0);
    for (const auto& op : batch->ops) {
        if (op.entry_type == vortex::EntryType::Delete) {
            wb.remove(op.series_id, op.timestamp);
        } else {
            wb.put(op.series_id, op.timestamp, op.value);
        }
    }
    auto res = wb.commit();
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    if (out_commit_seq != nullptr) {
        *out_commit_seq = res.value();
    }
    batch->ops.clear();
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

// ============================================================================
// 5. Streaming Range Scan Cursors
// ============================================================================

void vortex_scan_options_default(vortex_scan_options_t* out_options) {
    if (out_options == nullptr) {
        return;
    }
    std::memset(out_options, 0, sizeof(vortex_scan_options_t));
    out_options->struct_size = static_cast<uint32_t>(sizeof(vortex_scan_options_t));
    out_options->snapshot_sequence = VORTEX_SNAPSHOT_LATEST;
    out_options->offset = 0;
    out_options->limit = 0;
    out_options->start_inclusive = 1;
    out_options->end_inclusive = 1;
    out_options->fill_cache = 1;
    out_options->include_tombstones = 0;
    out_options->verify_checksums = 1;
}

vortex_status_t vortex_scan_open(const vortex_db_t* db,
                                 uint64_t start_series,
                                 uint64_t start_ts,
                                 uint64_t end_series,
                                 uint64_t end_ts,
                                 const vortex_scan_options_t* options,
                                 vortex_scan_iter_t** out_iter) {
    if (out_iter == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_iter must not be null");
    }
    *out_iter = nullptr;
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (options != nullptr && options->struct_size != sizeof(vortex_scan_options_t)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT,
                           "vortex_scan_options_t::struct_size mismatch");
    }
    VORTEX_C_TRY
    auto builder = db->impl->scan().range(vortex::UserKey{start_series, start_ts},
                                          vortex::UserKey{end_series, end_ts});
    if (options != nullptr) {
        builder.start_inclusive(options->start_inclusive != 0)
            .end_inclusive(options->end_inclusive != 0)
            .offset(options->offset)
            .limit(options->limit)
            .fill_cache(options->fill_cache != 0)
            .include_tombstones(options->include_tombstones != 0)
            .verify_checksums(options->verify_checksums != 0);
        if (options->snapshot_sequence != VORTEX_SNAPSHOT_LATEST) {
            builder.at_snapshot(options->snapshot_sequence);
        }
    }
    auto res = builder.cursor();
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    auto handle = std::make_unique<vortex_scan_iter>();
    handle->iter = std::move(res.value());
    *out_iter = handle.release();
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_scan_series_open(const vortex_db_t* db,
                                        uint64_t series_id,
                                        uint64_t start_ts,
                                        uint64_t end_ts,
                                        const vortex_scan_options_t* options,
                                        vortex_scan_iter_t** out_iter) {
    return vortex_scan_open(db, series_id, start_ts, series_id, end_ts, options, out_iter);
}

vortex_bool_t vortex_scan_iter_valid(const vortex_scan_iter_t* iter) {
    if (iter == nullptr) {
        return 0u;
    }
    return iter->iter.valid() ? 1u : 0u;
}

void vortex_scan_iter_next(vortex_scan_iter_t* iter) {
    if (iter == nullptr) {
        return;
    }
    try {
        iter->iter.next();
    } catch (const std::exception& e) {
        set_error(e.what());
    } catch (...) {
        set_error("Unknown exception in vortex_scan_iter_next");
    }
}

vortex_status_t vortex_scan_iter_status(const vortex_scan_iter_t* iter) {
    if (iter == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "iter handle is null");
    }
    return to_c_status(iter->iter.status());
}

vortex_status_t vortex_scan_iter_entry(const vortex_scan_iter_t* iter,
                                       vortex_scan_entry_view_t* out_view) {
    if (out_view == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_view must not be null");
    }
    std::memset(out_view, 0, sizeof(vortex_scan_entry_view_t));
    if (iter == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "iter handle is null");
    }
    if (!iter->iter.valid()) {
        if (!iter->iter.status().ok()) {
            return to_c_status(iter->iter.status());
        }
        return fail_status(VORTEX_ERR_END_OF_ITERATION, "Scan iterator is exhausted");
    }
    const vortex::UserKey k = iter->iter.key();
    const std::string_view v = iter->iter.value();
    out_view->series_id = k.series_id;
    out_view->timestamp = k.timestamp;
    out_view->sequence = iter->iter.sequence();
    out_view->value = reinterpret_cast<const uint8_t*>(v.data());
    out_view->value_length = v.size();
    out_view->is_tombstone = (iter->iter.entry_type() == vortex::EntryType::Delete) ? 1u : 0u;
    clear_error();
    return VORTEX_OK;
}

void vortex_scan_iter_destroy(vortex_scan_iter_t* iter) {
    delete iter;
}

// ============================================================================
// 6. Time-Series Rollup & Downsampling
// ============================================================================

void vortex_rollup_options_default(vortex_rollup_options_t* out_options) {
    if (out_options == nullptr) {
        return;
    }
    std::memset(out_options, 0, sizeof(vortex_rollup_options_t));
    out_options->struct_size = static_cast<uint32_t>(sizeof(vortex_rollup_options_t));
    out_options->window_size = 0;
    out_options->slide_interval = 0;
    out_options->alignment_offset = 0;
    out_options->rate_unit_ns = 1'000'000'000.0;
    out_options->rate_mode = VORTEX_RATE_LINEAR_SLOPE;
    out_options->fill_policy = VORTEX_FILL_SKIP;
    out_options->value_encoding = VORTEX_ENCODING_FLOAT64_LE;
    out_options->snapshot_sequence = VORTEX_SNAPSHOT_LATEST;
    out_options->max_buckets = 0;
    out_options->align_to_range_start = 0;
    out_options->require_full_window = 0;
    out_options->start_inclusive = 1;
    out_options->end_inclusive = 1;
}

vortex_status_t vortex_rollup_multi_series(const vortex_db_t* db,
                                           const uint64_t* series_ids,
                                           size_t series_count,
                                           uint64_t start_ts,
                                           uint64_t end_ts,
                                           const vortex_rollup_options_t* options,
                                           vortex_rollup_result_t* out_result) {
    if (out_result != nullptr) {
        out_result->buckets = nullptr;
        out_result->count = 0;
    }
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (series_ids == nullptr || series_count == 0) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "series_ids must be non-empty");
    }
    if (options == nullptr || options->struct_size != sizeof(vortex_rollup_options_t)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT,
                           "vortex_rollup_options_t is null or struct_size mismatch");
    }
    if (out_result == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_result must not be null");
    }

    VORTEX_C_TRY
    vortex::RateMode rate_mode{};
    vortex::FillPolicy fill_policy{};
    vortex::ValueEncoding encoding{};
    if (!parse_rate_mode(options->rate_mode, rate_mode) ||
        !parse_fill_policy(options->fill_policy, fill_policy) ||
        !parse_value_encoding(options->value_encoding, encoding)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "Invalid enum value in vortex_rollup_options_t");
    }

    std::vector<uint64_t> ids(series_ids, series_ids + series_count);
    auto builder = db->impl->rollup_multi(std::move(ids));
    builder.between(start_ts, end_ts)
        .align_offset(options->alignment_offset)
        .align_to_range_start(options->align_to_range_start != 0)
        .rate_unit_ns(options->rate_unit_ns)
        .rate_mode(rate_mode)
        .fill(fill_policy)
        .require_full_window(options->require_full_window != 0)
        .encoding(encoding)
        .start_inclusive(options->start_inclusive != 0)
        .end_inclusive(options->end_inclusive != 0)
        .max_buckets(options->max_buckets);

    if (options->slide_interval == 0 || options->slide_interval == options->window_size) {
        builder.tumbling(options->window_size);
    } else {
        builder.sliding(options->window_size, options->slide_interval);
    }
    if (options->snapshot_sequence != VORTEX_SNAPSHOT_LATEST) {
        builder.at_snapshot(options->snapshot_sequence);
    }

    auto res = builder.execute();
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    return populate_rollup_result(res.value(), out_result);
    VORTEX_C_CATCH
}

vortex_status_t vortex_rollup_series(const vortex_db_t* db,
                                     uint64_t series_id,
                                     uint64_t start_ts,
                                     uint64_t end_ts,
                                     const vortex_rollup_options_t* options,
                                     vortex_rollup_result_t* out_result) {
    return vortex_rollup_multi_series(db, &series_id, 1u, start_ts, end_ts, options, out_result);
}

// ============================================================================
// 7. Vector Index & Hybrid Time-Series + Vector Search
// ============================================================================

vortex_status_t vortex_vector_insert(vortex_db_t* db,
                                     uint64_t vector_id,
                                     uint64_t series_id,
                                     uint64_t timestamp,
                                     uint64_t tag_bits,
                                     const float* values,
                                     uint32_t dimensions) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (values == nullptr || dimensions == 0) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "values must be non-null and dimensions > 0");
    }
    VORTEX_C_TRY
    const vortex::VectorSpan span(values, dimensions);
    return to_c_status(db->impl->insert_vector(vector_id, span, series_id, timestamp, tag_bits));
    VORTEX_C_CATCH
}

vortex_status_t vortex_vector_upsert(vortex_db_t* db,
                                     uint64_t vector_id,
                                     uint64_t series_id,
                                     uint64_t timestamp,
                                     uint64_t tag_bits,
                                     const float* values,
                                     uint32_t dimensions) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (values == nullptr || dimensions == 0) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "values must be non-null and dimensions > 0");
    }
    VORTEX_C_TRY
    const vortex::VectorSpan span(values, dimensions);
    return to_c_status(db->impl->upsert_vector(vector_id, span, series_id, timestamp, tag_bits));
    VORTEX_C_CATCH
}

vortex_status_t vortex_vector_delete(vortex_db_t* db, uint64_t vector_id) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    VORTEX_C_TRY
    return to_c_status(db->impl->remove_vector(vector_id));
    VORTEX_C_CATCH
}

vortex_status_t vortex_vector_get(const vortex_db_t* db,
                                  uint64_t vector_id,
                                  float* out_values,
                                  uint32_t capacity_dims,
                                  uint32_t* out_dims) {
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    VORTEX_C_TRY
    auto res = db->impl->get_vector(vector_id);
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    const auto& vec = res.value();
    const auto dims = static_cast<uint32_t>(vec.size());
    if (out_dims != nullptr) {
        *out_dims = dims;
    }
    if (out_values != nullptr) {
        if (capacity_dims < dims) {
            return fail_status(VORTEX_ERR_INVALID_ARGUMENT,
                               "Caller output float buffer capacity is smaller than vector dimensions");
        }
        std::memcpy(out_values, vec.data(), static_cast<size_t>(dims) * sizeof(float));
    }
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

void vortex_hybrid_query_default(vortex_hybrid_query_t* out_query) {
    if (out_query == nullptr) {
        return;
    }
    std::memset(out_query, 0, sizeof(vortex_hybrid_query_t));
    out_query->struct_size = static_cast<uint32_t>(sizeof(vortex_hybrid_query_t));
    out_query->top_k = 10u;
    out_query->metric = VORTEX_METRIC_L2;
    out_query->max_distance = (std::numeric_limits<float>::infinity)();
    out_query->has_max_distance = 0;
    out_query->has_time_window = 0;
    out_query->start_inclusive = 1;
    out_query->end_inclusive = 1;
    out_query->start_ts = 0;
    out_query->end_ts = UINT64_MAX;
    out_query->metric_encoding = VORTEX_ENCODING_FLOAT64_LE;
    out_query->strategy = VORTEX_HYBRID_AUTO;
    out_query->score_mode = VORTEX_SCORE_VECTOR_ONLY;
    out_query->ef_search = 0;
    out_query->ef_upper = 1u;
    out_query->temporal_weight = 0.20;
    out_query->decay_half_life = 3'600'000'000'000.0;
    out_query->metric_weight = 0.20;
    out_query->rrf_k = 60.0;
    out_query->prefer_higher_metric = 1;
    out_query->allow_exact_fallback = 1;
    out_query->snapshot_sequence = VORTEX_SNAPSHOT_LATEST;
}

vortex_status_t vortex_hybrid_search(const vortex_db_t* db,
                                     const vortex_hybrid_query_t* query,
                                     vortex_hybrid_result_t* out_result) {
    if (out_result != nullptr) {
        std::memset(out_result, 0, sizeof(vortex_hybrid_result_t));
    }
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (out_result == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_result must not be null");
    }
    VORTEX_C_TRY
    vortex::HybridQueryBuilder builder(nullptr, {});
    vortex_status_t bst = build_hybrid_query_from_c(*db->impl, query, builder);
    if (bst != VORTEX_OK) {
        return bst;
    }

    vortex::HybridQueryTrace trace{};
    auto res = builder.execute_with_trace(trace);
    if (!res.ok()) {
        return to_c_status(res.status());
    }

    const auto& hits = res.value();
    out_result->strategy_used = to_c_hybrid_strategy(trace.actual_strategy);
    out_result->latency_us = trace.total_time_us;
    if (hits.empty()) {
        clear_error();
        return VORTEX_OK;
    }

    auto* arr = static_cast<vortex_hybrid_hit_t*>(
        std::calloc(hits.size(), sizeof(vortex_hybrid_hit_t)));
    if (arr == nullptr) {
        return fail_status(VORTEX_ERR_OUT_OF_MEMORY, "Out of memory allocating hybrid hits");
    }
    for (size_t i = 0; i < hits.size(); ++i) {
        const auto& h = hits[i];
        arr[i].vector_id = h.vector_id;
        arr[i].series_id = h.series_id;
        arr[i].timestamp = h.timestamp;
        arr[i].tag_bits = h.tag_bits;
        arr[i].vector_distance = h.vector_distance;
        arr[i].hybrid_score = h.hybrid_score;
        arr[i].metric_value = h.metric_value;
        arr[i].rollup_value = h.rollup_value;
        arr[i].has_metric_value = h.has_metric_value ? 1u : 0u;
        arr[i].has_rollup_value = h.has_rollup_value ? 1u : 0u;
    }
    out_result->hits = arr;
    out_result->count = hits.size();
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_hybrid_explain(const vortex_db_t* db,
                                      const vortex_hybrid_query_t* query,
                                      char** out_plan_text) {
    if (out_plan_text != nullptr) {
        *out_plan_text = nullptr;
    }
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (out_plan_text == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_plan_text must not be null");
    }
    VORTEX_C_TRY
    vortex::HybridQueryBuilder builder(nullptr, {});
    vortex_status_t bst = build_hybrid_query_from_c(*db->impl, query, builder);
    if (bst != VORTEX_OK) {
        return bst;
    }

    auto text_res = builder.explain_text();
    if (!text_res.ok()) {
        return to_c_status(text_res.status());
    }
    const auto& txt = text_res.value();
    auto* buf = static_cast<char*>(std::malloc(txt.size() + 1));
    if (buf == nullptr) {
        return fail_status(VORTEX_ERR_OUT_OF_MEMORY, "Out of memory allocating EXPLAIN text");
    }
    std::memcpy(buf, txt.data(), txt.size());
    buf[txt.size()] = '\0';
    *out_plan_text = buf;
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

// ============================================================================
// 8. ACID MVCC Transactions & Standalone Snapshots
// ============================================================================

void vortex_txn_options_default(vortex_txn_options_t* out_options) {
    if (out_options == nullptr) {
        return;
    }
    std::memset(out_options, 0, sizeof(vortex_txn_options_t));
    out_options->struct_size = static_cast<uint32_t>(sizeof(vortex_txn_options_t));
    out_options->isolation = VORTEX_ISOLATION_SNAPSHOT;
    out_options->concurrency = VORTEX_CONCURRENCY_OPTIMISTIC;
    out_options->read_only = 0;
    out_options->sync_wal = 0;
    out_options->has_sync_wal_override = 0;
    out_options->lock_timeout_ms = 0;
}

vortex_status_t vortex_txn_begin(vortex_db_t* db,
                                 const vortex_txn_options_t* options,
                                 vortex_txn_t** out_txn) {
    if (out_txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_txn must not be null");
    }
    *out_txn = nullptr;
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    if (options != nullptr && options->struct_size != sizeof(vortex_txn_options_t)) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT,
                           "vortex_txn_options_t::struct_size mismatch");
    }
    VORTEX_C_TRY
    auto builder = db->impl->transaction();
    if (options != nullptr) {
        vortex::IsolationLevel iso{};
        vortex::ConcurrencyMode conc{};
        if (!parse_isolation(options->isolation, iso) ||
            !parse_concurrency(options->concurrency, conc)) {
            return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "Invalid enum value in vortex_txn_options_t");
        }
        builder.isolation(iso)
            .concurrency(conc)
            .read_only(options->read_only != 0);
        if (conc == vortex::ConcurrencyMode::Pessimistic && options->lock_timeout_ms > 0) {
            builder.pessimistic(options->lock_timeout_ms);
        }
        if (options->has_sync_wal_override != 0) {
            builder.sync_wal(options->sync_wal != 0);
        }
    }
    auto res = builder.begin();
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    *out_txn = new vortex_txn(std::move(res.value()));
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_put(vortex_txn_t* txn,
                               uint64_t series_id,
                               uint64_t timestamp,
                               const uint8_t* value,
                               size_t value_len) {
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    if (value_len > 0 && value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "value pointer is null with value_len > 0");
    }
    VORTEX_C_TRY
    const std::string_view sv(value != nullptr ? reinterpret_cast<const char*>(value) : "", value_len);
    return to_c_status(txn->txn.put(series_id, timestamp, sv));
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_put_f64(vortex_txn_t* txn,
                                   uint64_t series_id,
                                   uint64_t timestamp,
                                   double value) {
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    VORTEX_C_TRY
    char buf[8];
    vortex::encode_float64_le(value, buf);
    return to_c_status(txn->txn.put(series_id, timestamp, std::string_view(buf, 8)));
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_delete(vortex_txn_t* txn, uint64_t series_id, uint64_t timestamp) {
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    VORTEX_C_TRY
    return to_c_status(txn->txn.remove(series_id, timestamp));
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_get(vortex_txn_t* txn,
                               uint64_t series_id,
                               uint64_t timestamp,
                               vortex_bytes_t* out_value) {
    if (out_value != nullptr) {
        out_value->data = nullptr;
        out_value->length = 0;
    }
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    if (out_value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_value must not be null");
    }
    VORTEX_C_TRY
    std::string val;
    vortex::Status st = txn->txn.get(series_id, timestamp, val);
    if (!st.ok()) {
        return to_c_status(st);
    }
    return copy_string_to_bytes(val, out_value);
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_get_f64(vortex_txn_t* txn,
                                   uint64_t series_id,
                                   uint64_t timestamp,
                                   double* out_value) {
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    if (out_value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_value must not be null");
    }
    VORTEX_C_TRY
    std::string val;
    vortex::Status st = txn->txn.get(series_id, timestamp, val);
    if (!st.ok()) {
        return to_c_status(st);
    }
    double decoded = 0.0;
    if (!vortex::decode_float64_le(val, decoded)) {
        return fail_status(VORTEX_ERR_CORRUPTION, "Stored value is not a valid Float64LE payload");
    }
    *out_value = decoded;
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_get_for_update(vortex_txn_t* txn,
                                          uint64_t series_id,
                                          uint64_t timestamp,
                                          vortex_bytes_t* out_value) {
    if (out_value != nullptr) {
        out_value->data = nullptr;
        out_value->length = 0;
    }
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    if (out_value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_value must not be null");
    }
    VORTEX_C_TRY
    std::string val;
    vortex::Status st = txn->txn.get_for_update(series_id, timestamp, val);
    if (!st.ok()) {
        return to_c_status(st);
    }
    return copy_string_to_bytes(val, out_value);
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_savepoint(vortex_txn_t* txn, const char* name) {
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    if (name == nullptr || name[0] == '\0') {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "savepoint name must not be empty");
    }
    VORTEX_C_TRY
    return to_c_status(txn->txn.set_savepoint(std::string(name)));
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_rollback_to_savepoint(vortex_txn_t* txn, const char* name) {
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    if (name == nullptr || name[0] == '\0') {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "savepoint name must not be empty");
    }
    VORTEX_C_TRY
    return to_c_status(txn->txn.rollback_to_savepoint(std::string_view(name)));
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_release_savepoint(vortex_txn_t* txn, const char* name) {
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    if (name == nullptr || name[0] == '\0') {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "savepoint name must not be empty");
    }
    VORTEX_C_TRY
    return to_c_status(txn->txn.release_savepoint(std::string_view(name)));
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_commit(vortex_txn_t* txn, uint64_t* out_commit_seq) {
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    VORTEX_C_TRY
    vortex::Status st = txn->txn.commit();
    if (!st.ok()) {
        return to_c_status(st);
    }
    if (out_commit_seq != nullptr) {
        *out_commit_seq = txn->txn.commit_sequence();
    }
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

vortex_status_t vortex_txn_rollback(vortex_txn_t* txn) {
    if (txn == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "txn handle is null");
    }
    VORTEX_C_TRY
    return to_c_status(txn->txn.rollback());
    VORTEX_C_CATCH
}

uint64_t vortex_txn_id(const vortex_txn_t* txn) {
    return txn != nullptr ? txn->txn.txn_id() : 0u;
}

uint64_t vortex_txn_start_sequence(const vortex_txn_t* txn) {
    return txn != nullptr ? txn->txn.start_sequence() : 0u;
}

void vortex_txn_destroy(vortex_txn_t* txn) {
    delete txn;
}

vortex_status_t vortex_snapshot_acquire(vortex_db_t* db, vortex_snapshot_t** out_snapshot) {
    if (out_snapshot == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_snapshot must not be null");
    }
    *out_snapshot = nullptr;
    if (db == nullptr || !db->impl) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "db handle is null");
    }
    VORTEX_C_TRY
    auto res = db->impl->acquire_snapshot();
    if (!res.ok()) {
        return to_c_status(res.status());
    }
    *out_snapshot = new vortex_snapshot(std::move(res.value()));
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

uint64_t vortex_snapshot_sequence(const vortex_snapshot_t* snapshot) {
    return snapshot != nullptr ? snapshot->snap.sequence() : 0u;
}

vortex_status_t vortex_snapshot_get(const vortex_snapshot_t* snapshot,
                                    uint64_t series_id,
                                    uint64_t timestamp,
                                    vortex_bytes_t* out_value) {
    if (out_value != nullptr) {
        out_value->data = nullptr;
        out_value->length = 0;
    }
    if (snapshot == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "snapshot handle is null");
    }
    if (out_value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_value must not be null");
    }
    VORTEX_C_TRY
    std::string val;
    vortex::Status st = snapshot->snap.get(series_id, timestamp, val);
    if (!st.ok()) {
        return to_c_status(st);
    }
    return copy_string_to_bytes(val, out_value);
    VORTEX_C_CATCH
}

vortex_status_t vortex_snapshot_get_f64(const vortex_snapshot_t* snapshot,
                                        uint64_t series_id,
                                        uint64_t timestamp,
                                        double* out_value) {
    if (snapshot == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "snapshot handle is null");
    }
    if (out_value == nullptr) {
        return fail_status(VORTEX_ERR_INVALID_ARGUMENT, "out_value must not be null");
    }
    VORTEX_C_TRY
    std::string val;
    vortex::Status st = snapshot->snap.get(series_id, timestamp, val);
    if (!st.ok()) {
        return to_c_status(st);
    }
    double decoded = 0.0;
    if (!vortex::decode_float64_le(val, decoded)) {
        return fail_status(VORTEX_ERR_CORRUPTION, "Stored value is not a valid Float64LE payload");
    }
    *out_value = decoded;
    clear_error();
    return VORTEX_OK;
    VORTEX_C_CATCH
}

void vortex_snapshot_destroy(vortex_snapshot_t* snapshot) {
    delete snapshot;
}

} // extern "C"
