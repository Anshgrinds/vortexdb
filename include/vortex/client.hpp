#pragma once

#include "block_cache.hpp"
#include "compaction.hpp"
#include "crc32c.hpp"
#include "flush_coordinator.hpp"
#include "gorilla_timestamp.hpp"
#include "gorilla_value.hpp"
#include "hnsw.hpp"
#include "hybrid_planner.hpp"
#include "query_engine.hpp"
#include "rollup.hpp"
#include "transaction.hpp"
#include "types.hpp"
#include "vector_storage.hpp"
#include "wire_protocol.hpp"

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vortex {

// ============================================================================
// Day 24: Modern C++20 Embedded Client & Fluent Builder API
// ============================================================================

/**
 * @brief Lightweight, exception-free C++20 value-or-Status container.
 *
 * Supports move-only payloads (e.g., std::unique_ptr<VortexDB>, Transaction,
 * ManagedSnapshot, ScanIterator) as well as monadic `transform()` and `and_then()`
 * pipelines for ergonomic chaining.
 */
template <typename T>
class Result {
public:
    Result(T value) noexcept(std::is_nothrow_move_constructible_v<T>)
        : status_(Status::OK()), value_(std::move(value)) {}

    Result(Status error_status)
        : status_(error_status.ok()
                      ? Status::InvalidArgument("Result constructed with OK status without value")
                      : std::move(error_status)),
          value_(std::nullopt) {}

    Result(StatusCode error_code)
        : Result(Status(error_code)) {}

    [[nodiscard]] bool ok() const noexcept { return status_.ok() && value_.has_value(); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }

    [[nodiscard]] const Status& status() const noexcept { return status_; }
    [[nodiscard]] StatusCode code() const noexcept { return status_.code(); }

    [[nodiscard]] T& value() & noexcept { return *value_; }
    [[nodiscard]] const T& value() const & noexcept { return *value_; }
    [[nodiscard]] T&& value() && noexcept { return std::move(*value_); }

    [[nodiscard]] T& operator*() & noexcept { return *value_; }
    [[nodiscard]] const T& operator*() const & noexcept { return *value_; }
    [[nodiscard]] T&& operator*() && noexcept { return std::move(*value_); }

    [[nodiscard]] T* operator->() noexcept { return &(*value_); }
    [[nodiscard]] const T* operator->() const noexcept { return &(*value_); }

    template <typename U>
    [[nodiscard]] T value_or(U&& fallback) const & {
        return ok() ? *value_ : static_cast<T>(std::forward<U>(fallback));
    }

    template <typename U>
    [[nodiscard]] T value_or(U&& fallback) && {
        return ok() ? std::move(*value_) : static_cast<T>(std::forward<U>(fallback));
    }

    /**
     * @brief Map the contained value via `fn(const T&)` if OK, else propagate Status.
     */
    template <typename Fn>
    [[nodiscard]] auto transform(Fn&& fn) const & {
        using U = std::remove_cvref_t<std::invoke_result_t<Fn, const T&>>;
        if (!ok()) {
            return Result<U>(status_);
        }
        return Result<U>(std::invoke(std::forward<Fn>(fn), *value_));
    }

    /**
     * @brief Map the contained value via `fn(T&&)` if OK, else propagate Status.
     */
    template <typename Fn>
    [[nodiscard]] auto transform(Fn&& fn) && {
        using U = std::remove_cvref_t<std::invoke_result_t<Fn, T&&>>;
        if (!ok()) {
            return Result<U>(std::move(status_));
        }
        return Result<U>(std::invoke(std::forward<Fn>(fn), std::move(*value_)));
    }

    /**
     * @brief Monadic bind: invoke `fn(const T&)` returning `Result<U>` or `Status`.
     */
    template <typename Fn>
    [[nodiscard]] auto and_then(Fn&& fn) const & {
        using Ret = std::remove_cvref_t<std::invoke_result_t<Fn, const T&>>;
        if (!ok()) {
            return Ret(status_);
        }
        return std::invoke(std::forward<Fn>(fn), *value_);
    }

    /**
     * @brief Monadic bind: invoke `fn(T&&)` returning `Result<U>` or `Status`.
     */
    template <typename Fn>
    [[nodiscard]] auto and_then(Fn&& fn) && {
        using Ret = std::remove_cvref_t<std::invoke_result_t<Fn, T&&>>;
        if (!ok()) {
            return Ret(std::move(status_));
        }
        return std::invoke(std::forward<Fn>(fn), std::move(*value_));
    }

private:
    Status status_{Status::OK()};
    std::optional<T> value_{std::nullopt};
};

// Forward declarations
class VortexDB;
class VortexDBBuilder;
class WriteBatchBuilder;
class TelemetryIngestBuilder;
class ScanQueryBuilder;
class RollupQueryBuilder;
class VectorUpsertBuilder;
class HybridQueryBuilder;
class TransactionBuilder;

// ============================================================================
// Database Configuration & Aggregated Telemetry
// ============================================================================

/**
 * @brief Unified configuration descriptor for an embedded VortexDB instance.
 */
struct VortexDBOptions {
    std::filesystem::path data_dir{};
    bool in_memory{false};
    bool create_if_missing{true};
    bool error_if_exists{false};
    bool flush_on_close{true};
    bool save_vectors_on_close{true};

    // MemTable & Flush subsystem
    FlushCoordinatorOptions flush_options{};

    // Shared BlockCache subsystem
    bool enable_block_cache{true};
    BlockCacheOptions block_cache_options{};

    // LSM Compaction subsystem (persistent mode)
    CompactionOptions compaction_options{};

    // ACID MVCC & WAL Durability subsystem
    bool enable_wal{true};
    TransactionManagerOptions transaction_options{};

    // Optional HNSW Vector & Hybrid Planner subsystem
    bool enable_vector_index{false};
    HnswConfig vector_config{};
    HybridCostModel hybrid_cost_model{};
};

/**
 * @brief Aggregated point-in-time operational statistics across all VortexDB tiers.
 */
struct VortexDBStats {
    bool is_open{false};
    bool in_memory{false};
    bool vector_index_enabled{false};

    uint64_t published_sequence{0};
    size_t active_memtable_entries{0};
    size_t active_memtable_bytes{0};
    size_t pending_flush_snapshots{0};
    size_t lsm_total_sstables{0};
    uint64_t lsm_total_bytes{0};
    size_t vector_count{0};
    uint32_t vector_dimensions{0};

    FlushStats flush{};
    BlockCacheStats block_cache{};
    CompactionStats compaction{};
    QueryEngineStats query{};
    RollupEngineStats rollup{};
    TransactionManagerStats transactions{};
    HybridPlannerStats hybrid{};
};

/**
 * @brief Result returned by TelemetryIngestBuilder::commit().
 */
struct TelemetryIngestResult {
    size_t ingested_count{0};
    uint64_t commit_sequence{0};
};

/**
 * @brief Gorilla-compressed rollup output returned by RollupQueryBuilder::execute_gorilla().
 */
struct GorillaRollupStream {
    std::vector<uint8_t> encoded_timestamps;
    std::vector<uint8_t> encoded_values;
    size_t bucket_count{0};
};

// ============================================================================
// Fluent Database Open Builder
// ============================================================================

/**
 * @brief Fluent C++20 builder for configuring and opening an embedded VortexDB instance.
 *
 * Example:
 * @code
 *   auto db = vortex::VortexDB::builder()
 *       .data_dir("/var/lib/vortex")
 *       .memtable_size(8 * 1024 * 1024)
 *       .block_cache_size(64 * 1024 * 1024)
 *       .block_cache_policy(vortex::EvictionPolicy::TwoQ)
 *       .sync_wal_on_commit(true)
 *       .with_vector_index(128, vortex::MetricType::CosineSimilarity, vortex::VectorPrecision::FP16)
 *       .open();
 * @endcode
 */
class VortexDBBuilder {
public:
    VortexDBBuilder() = default;

    VortexDBBuilder& data_dir(std::filesystem::path dir);
    VortexDBBuilder& in_memory(bool enable = true) noexcept;
    VortexDBBuilder& create_if_missing(bool enable) noexcept;
    VortexDBBuilder& error_if_exists(bool enable) noexcept;
    VortexDBBuilder& flush_on_close(bool enable) noexcept;
    VortexDBBuilder& save_vectors_on_close(bool enable) noexcept;

    // MemTable & Flush tuning
    VortexDBBuilder& memtable_size(size_t bytes) noexcept;
    VortexDBBuilder& arena_chunk_size(size_t bytes) noexcept;
    VortexDBBuilder& max_immutable_memtables(size_t count) noexcept;

    // BlockCache tuning
    VortexDBBuilder& enable_block_cache(bool enable) noexcept;
    VortexDBBuilder& block_cache_size(size_t bytes) noexcept;
    VortexDBBuilder& block_cache_shards(size_t shards) noexcept;
    VortexDBBuilder& block_cache_policy(EvictionPolicy policy) noexcept;

    // Compaction & SSTable tuning
    VortexDBBuilder& compaction_strategy(CompactionStrategy strategy) noexcept;
    VortexDBBuilder& num_levels(size_t levels) noexcept;
    VortexDBBuilder& l0_compaction_trigger(size_t file_count) noexcept;
    VortexDBBuilder& l1_max_bytes(uint64_t bytes) noexcept;
    VortexDBBuilder& target_file_size(uint64_t bytes) noexcept;
    VortexDBBuilder& background_compaction(bool enable) noexcept;
    VortexDBBuilder& compaction_rate_limit(uint64_t bytes_per_sec) noexcept;
    VortexDBBuilder& bloom_false_positive_rate(double fpr) noexcept;

    // WAL & ACID MVCC tuning
    VortexDBBuilder& enable_wal(bool enable) noexcept;
    VortexDBBuilder& sync_wal_on_commit(bool enable) noexcept;
    VortexDBBuilder& wal_buffer_size(size_t bytes) noexcept;
    VortexDBBuilder& auto_recover_wal(bool enable) noexcept;
    VortexDBBuilder& default_isolation(IsolationLevel level) noexcept;
    VortexDBBuilder& default_concurrency(ConcurrencyMode mode) noexcept;
    VortexDBBuilder& lock_timeout_ms(uint64_t timeout_ms) noexcept;
    VortexDBBuilder& deadlock_detection(bool enable) noexcept;

    // Vector Index (HNSW) & Hybrid Planner tuning
    VortexDBBuilder& with_vector_index(
        uint32_t dimensions,
        MetricType metric = MetricType::L2Distance,
        VectorPrecision precision = VectorPrecision::FP32) noexcept;
    VortexDBBuilder& hnsw_params(
        uint32_t max_m,
        uint32_t ef_construction = 200,
        uint32_t default_ef_search = 64) noexcept;
    VortexDBBuilder& hnsw_seed(uint64_t seed) noexcept;
    VortexDBBuilder& hybrid_cost_model(const HybridCostModel& model) noexcept;

    [[nodiscard]] const VortexDBOptions& options() const noexcept { return options_; }

    /**
     * @brief Materialize and open the configured VortexDB instance.
     */
    [[nodiscard]] Result<std::unique_ptr<VortexDB>> open() const;

private:
    VortexDBOptions options_{};
};

// ============================================================================
// Fluent Operation Builders
// ============================================================================

/**
 * @brief Fluent atomic multi-key LSM write batch builder.
 */
class WriteBatchBuilder {
public:
    explicit WriteBatchBuilder(VortexDB* db) noexcept : db_(db) {}

    WriteBatchBuilder& put(uint64_t series_id, Timestamp ts, std::string_view value);
    WriteBatchBuilder& put(const UserKey& key, std::string_view value);
    WriteBatchBuilder& put_f64(uint64_t series_id, Timestamp ts, double value);
    WriteBatchBuilder& put_f32(uint64_t series_id, Timestamp ts, float value);
    WriteBatchBuilder& put_vector_payload(uint64_t series_id,
                                          Timestamp ts,
                                          VectorSpan vec,
                                          bool normalized = false);
    WriteBatchBuilder& remove(uint64_t series_id, Timestamp ts);
    WriteBatchBuilder& remove(const UserKey& key);

    WriteBatchBuilder& sync_wal(bool sync = true) noexcept;
    WriteBatchBuilder& isolation(IsolationLevel level) noexcept;

    [[nodiscard]] size_t size() const noexcept { return ops_.size(); }
    [[nodiscard]] bool empty() const noexcept { return ops_.empty(); }
    void clear() noexcept;

    /**
     * @brief Atomically commit all buffered operations; returns assigned commit sequence.
     */
    [[nodiscard]] Result<uint64_t> commit();

private:
    VortexDB* db_{nullptr};
    std::vector<WriteBatchOp> ops_;
    std::optional<bool> sync_wal_;
    IsolationLevel isolation_{IsolationLevel::ReadCommitted};
    Status deferred_error_{Status::OK()};
};

/**
 * @brief Fluent time-series telemetry ingest builder supporting raw points and Gorilla blocks.
 */
class TelemetryIngestBuilder {
public:
    TelemetryIngestBuilder(VortexDB* db, uint64_t series_id) noexcept
        : db_(db), series_id_(series_id) {}

    TelemetryIngestBuilder& point(Timestamp ts, double value);
    TelemetryIngestBuilder& points(std::span<const DataPoint> pts);
    TelemetryIngestBuilder& gorilla_block(std::span<const uint8_t> encoded_timestamps,
                                          std::span<const uint8_t> encoded_values);
    TelemetryIngestBuilder& sync_wal(bool sync = true) noexcept;

    [[nodiscard]] size_t pending_points() const noexcept { return points_.size(); }

    /**
     * @brief Atomically ingest all points as Float64LE records under a single MVCC commit.
     */
    [[nodiscard]] Result<TelemetryIngestResult> commit();

private:
    VortexDB* db_{nullptr};
    uint64_t series_id_{0};
    std::vector<DataPoint> points_;
    std::optional<bool> sync_wal_;
    Status deferred_error_{Status::OK()};
};

/**
 * @brief Fluent bounded range scan builder over (series_id, timestamp).
 */
class ScanQueryBuilder {
public:
    explicit ScanQueryBuilder(const VortexDB* db) noexcept : db_(db) {}

    ScanQueryBuilder& series(uint64_t series_id) noexcept;
    ScanQueryBuilder& range(const UserKey& start_key, const UserKey& end_key) noexcept;
    ScanQueryBuilder& between(Timestamp start_ts, Timestamp end_ts) noexcept;
    ScanQueryBuilder& from(Timestamp start_ts) noexcept;
    ScanQueryBuilder& to(Timestamp end_ts) noexcept;
    ScanQueryBuilder& start_inclusive(bool inc) noexcept;
    ScanQueryBuilder& start_exclusive() noexcept;
    ScanQueryBuilder& end_inclusive(bool inc) noexcept;
    ScanQueryBuilder& end_exclusive() noexcept;
    ScanQueryBuilder& offset(size_t skip) noexcept;
    ScanQueryBuilder& limit(size_t max_entries) noexcept;
    ScanQueryBuilder& at_snapshot(uint64_t snapshot_sequence) noexcept;
    ScanQueryBuilder& at_snapshot(const ManagedSnapshot& snapshot) noexcept;
    ScanQueryBuilder& fill_cache(bool fill) noexcept;
    ScanQueryBuilder& include_tombstones(bool include) noexcept;
    ScanQueryBuilder& verify_checksums(bool verify) noexcept;

    [[nodiscard]] Result<std::vector<QueryResult>> execute() const;
    [[nodiscard]] Result<std::vector<QueryResult>> execute_with_trace(ScanTrace& out_trace) const;
    [[nodiscard]] Status for_each(const std::function<bool(const QueryResult&)>& visitor) const;
    [[nodiscard]] Result<ScanIterator> cursor() const;

private:
    const VortexDB* db_{nullptr};
    bool has_single_series_{false};
    uint64_t series_id_{0};
    UserKey start_key_{0, 0};
    UserKey end_key_{(std::numeric_limits<uint64_t>::max)(),
                     (std::numeric_limits<Timestamp>::max)()};
    ScanOptions options_{};
};

/**
 * @brief Fluent time-series rollup & downsampling query builder (tumbling & sliding windows).
 */
class RollupQueryBuilder {
public:
    RollupQueryBuilder(const VortexDB* db, uint64_t series_id);
    RollupQueryBuilder(const VortexDB* db, std::vector<uint64_t> series_ids);

    RollupQueryBuilder& series(uint64_t series_id);
    RollupQueryBuilder& add_series(uint64_t series_id);
    RollupQueryBuilder& between(Timestamp start_ts, Timestamp end_ts) noexcept;
    RollupQueryBuilder& tumbling(Timestamp window_size) noexcept;
    RollupQueryBuilder& sliding(Timestamp window_size, Timestamp slide_interval) noexcept;
    RollupQueryBuilder& align_offset(Timestamp offset) noexcept;
    RollupQueryBuilder& align_to_range_start(bool enable = true) noexcept;
    RollupQueryBuilder& rate_unit_ns(double unit_ns) noexcept;
    RollupQueryBuilder& rate_mode(RateMode mode) noexcept;
    RollupQueryBuilder& fill(FillPolicy policy) noexcept;
    RollupQueryBuilder& nan_policy(NaNPolicy policy) noexcept;
    RollupQueryBuilder& require_full_window(bool enable = true) noexcept;
    RollupQueryBuilder& encoding(ValueEncoding enc) noexcept;
    RollupQueryBuilder& custom_decoder(std::function<bool(std::string_view, double&)> fn);
    RollupQueryBuilder& skip_decode_errors(bool enable = true) noexcept;
    RollupQueryBuilder& at_snapshot(uint64_t snapshot_sequence) noexcept;
    RollupQueryBuilder& at_snapshot(const ManagedSnapshot& snapshot) noexcept;
    RollupQueryBuilder& fill_cache(bool fill) noexcept;
    RollupQueryBuilder& start_inclusive(bool inc) noexcept;
    RollupQueryBuilder& end_inclusive(bool inc) noexcept;
    RollupQueryBuilder& max_buckets(size_t limit) noexcept;

    [[nodiscard]] Result<std::vector<RollupBucket>> execute() const;
    [[nodiscard]] Result<std::vector<RollupBucket>> execute_with_trace(RollupTrace& out_trace) const;
    [[nodiscard]] Status for_each(const BucketCallback& visitor) const;
    [[nodiscard]] Result<GorillaRollupStream> execute_gorilla(
        AggregationType metric,
        bool use_window_end = false) const;

private:
    const VortexDB* db_{nullptr};
    std::vector<uint64_t> series_ids_;
    Timestamp start_ts_{0};
    Timestamp end_ts_{(std::numeric_limits<Timestamp>::max)()};
    RollupQueryOptions options_{};
};

/**
 * @brief Fluent builder for inserting or updating vector embeddings with temporal/tag/metric binding.
 */
class VectorUpsertBuilder {
public:
    VectorUpsertBuilder(VortexDB* db, VectorId id) noexcept : db_(db), id_(id) {}

    VectorUpsertBuilder& embedding(std::span<const float> values);
    VectorUpsertBuilder& embedding(VectorSpan vec);
    VectorUpsertBuilder& embedding(std::initializer_list<float> values);
    VectorUpsertBuilder& series(uint64_t series_id) noexcept;
    VectorUpsertBuilder& timestamp(Timestamp ts) noexcept;
    VectorUpsertBuilder& tags(uint64_t tag_bits) noexcept;
    VectorUpsertBuilder& add_tag(uint64_t tag_bit) noexcept;

    /**
     * @brief Also atomically write a Float64LE LSM telemetry datapoint at `(series_id, timestamp)`
     *        so correlated hybrid metric/rollup joins immediately see this metric.
     */
    VectorUpsertBuilder& also_store_metric(double metric_value, bool sync_wal = false) noexcept;

    [[nodiscard]] Status insert();
    [[nodiscard]] Status upsert();

private:
    [[nodiscard]] Status commit_impl(bool allow_update);

    VortexDB* db_{nullptr};
    VectorId id_{0};
    std::vector<float> embedding_;
    uint64_t series_id_{0};
    Timestamp timestamp_{0};
    uint64_t tag_bits_{0};
    std::optional<double> correlated_metric_;
    bool sync_wal_{false};
};

/**
 * @brief Fluent builder for Cost-Based Hybrid Time-Series + Vector Similarity queries.
 */
class HybridQueryBuilder {
public:
    HybridQueryBuilder(const VortexDB* db, std::vector<float> query_vec);

    HybridQueryBuilder& top_k(size_t k) noexcept;
    HybridQueryBuilder& metric(MetricType m) noexcept;
    HybridQueryBuilder& max_distance(float ceiling) noexcept;

    HybridQueryBuilder& time_window(Timestamp start_ts,
                                    Timestamp end_ts,
                                    bool start_inclusive = true,
                                    bool end_inclusive = true) noexcept;
    HybridQueryBuilder& series(uint64_t series_id);
    HybridQueryBuilder& series(std::span<const uint64_t> series_ids);
    HybridQueryBuilder& require_tags(uint64_t mask) noexcept;
    HybridQueryBuilder& exclude_tags(uint64_t mask) noexcept;
    HybridQueryBuilder& custom_predicate(HybridMetadataPredicate predicate);

    HybridQueryBuilder& where_metric_between(double min_val,
                                             double max_val,
                                             ValueEncoding enc = ValueEncoding::Float64LE) noexcept;
    HybridQueryBuilder& where_metric_min(double min_val,
                                         ValueEncoding enc = ValueEncoding::Float64LE) noexcept;
    HybridQueryBuilder& where_metric_max(double max_val,
                                         ValueEncoding enc = ValueEncoding::Float64LE) noexcept;
    HybridQueryBuilder& attach_metric(ValueEncoding enc = ValueEncoding::Float64LE) noexcept;

    HybridQueryBuilder& where_rollup(RollupOptions rollup_opts,
                                     AggregationType metric,
                                     std::optional<double> min_agg = std::nullopt,
                                     std::optional<double> max_agg = std::nullopt,
                                     ValueEncoding enc = ValueEncoding::Float64LE,
                                     bool align_to_range_start = false) noexcept;

    HybridQueryBuilder& at_snapshot(uint64_t snapshot_sequence) noexcept;
    HybridQueryBuilder& at_snapshot(const ManagedSnapshot& snapshot) noexcept;

    HybridQueryBuilder& strategy(HybridExecutionStrategy strat) noexcept;
    HybridQueryBuilder& ef_search(uint32_t ef) noexcept;
    HybridQueryBuilder& ef_upper(uint32_t ef) noexcept;
    HybridQueryBuilder& allow_exact_fallback(bool allow) noexcept;
    HybridQueryBuilder& temporal_entry_seeds(size_t seeds) noexcept;

    HybridQueryBuilder& score_vector_only() noexcept;
    HybridQueryBuilder& score_temporal_decay(double weight,
                                             double half_life,
                                             std::optional<Timestamp> ref_ts = std::nullopt) noexcept;
    HybridQueryBuilder& score_metric_weight(double weight, bool prefer_higher = true) noexcept;
    HybridQueryBuilder& score_rrf(double rrf_k = 60.0) noexcept;

    [[nodiscard]] Result<HybridQueryPlan> explain() const;
    [[nodiscard]] Result<std::string> explain_text() const;
    [[nodiscard]] Result<std::vector<HybridSearchResult>> execute() const;
    [[nodiscard]] Result<std::vector<HybridSearchResult>> execute_with_trace(
        HybridQueryTrace& out_trace) const;

private:
    [[nodiscard]] HybridQuery build_query_spec() const;

    const VortexDB* db_{nullptr};
    std::vector<float> query_vec_;
    HybridQuery query_{};
};

/**
 * @brief Fluent ACID MVCC Transaction builder with automatic retry runner.
 */
class TransactionBuilder {
public:
    explicit TransactionBuilder(VortexDB* db) noexcept : db_(db) {}

    TransactionBuilder& isolation(IsolationLevel level) noexcept;
    TransactionBuilder& read_committed() noexcept;
    TransactionBuilder& snapshot_isolation() noexcept;
    TransactionBuilder& serializable() noexcept;
    TransactionBuilder& concurrency(ConcurrencyMode mode) noexcept;
    TransactionBuilder& optimistic() noexcept;
    TransactionBuilder& pessimistic(uint64_t lock_timeout_ms = 0) noexcept;
    TransactionBuilder& read_only(bool ro = true) noexcept;
    TransactionBuilder& sync_wal(bool sync = true) noexcept;

    [[nodiscard]] Result<Transaction> begin();

    /**
     * @brief Execute `fn(Transaction&)` inside an ACID transaction with automatic
     *        rollback on error and bounded retries on Conflict / Deadlock.
     */
    template <typename Fn>
    [[nodiscard]] Status run(Fn&& fn, size_t max_retries = 3);

private:
    VortexDB* db_{nullptr};
    TransactionOptions options_{};
};

// ============================================================================
// VortexDB — Unified Embedded Time-Series + Vector Database Facade
// ============================================================================

/**
 * @brief High-level embedded VortexDB engine uniting LSM-Tree storage, Gorilla
 *        telemetry compression, BlockCache, Levelled/Size-Tiered Compaction,
 *        Rollup Analytics, HNSW Vector Search, Hybrid Cost-Based Query Planning,
 *        ACID MVCC Transactions, and Vortex Wire Protocol (VWP) dispatch.
 *
 * Thread safety:
 * - All LSM reads, writes, batches, rollups, transactions, and snapshots are
 *   thread-safe across concurrent callers.
 * - Vector reads (`hybrid_search`, `explain`, `get_vector`) execute concurrently
 *   under a shared reader lock while vector mutations (`upsert_vector`,
 *   `remove_vector`) synchronize via an exclusive writer lock.
 */
class VortexDB {
public:
    ~VortexDB();

    VortexDB(const VortexDB&) = delete;
    VortexDB& operator=(const VortexDB&) = delete;
    VortexDB(VortexDB&&) = delete;
    VortexDB& operator=(VortexDB&&) = delete;

    // -------------------------------------------------------------------------
    // Construction & Opening
    // -------------------------------------------------------------------------

    [[nodiscard]] static VortexDBBuilder builder() noexcept { return VortexDBBuilder{}; }
    [[nodiscard]] static Result<std::unique_ptr<VortexDB>> open(
        const std::filesystem::path& data_dir);
    [[nodiscard]] static Result<std::unique_ptr<VortexDB>> open(
        const VortexDBOptions& options);
    [[nodiscard]] static Result<std::unique_ptr<VortexDB>> in_memory();

    // -------------------------------------------------------------------------
    // Direct Time-Series KV CRUD & Batch Builders
    // -------------------------------------------------------------------------

    [[nodiscard]] Result<uint64_t> put(uint64_t series_id,
                                       Timestamp ts,
                                       std::string_view value,
                                       bool sync_wal = false);

    [[nodiscard]] Result<uint64_t> put_f64(uint64_t series_id,
                                           Timestamp ts,
                                           double value,
                                           bool sync_wal = false);

    [[nodiscard]] Result<uint64_t> remove(uint64_t series_id,
                                          Timestamp ts,
                                          bool sync_wal = false);

    [[nodiscard]] Result<std::string> get(uint64_t series_id,
                                          Timestamp ts,
                                          ReadOptions options = {}) const;

    [[nodiscard]] Result<double> get_f64(uint64_t series_id,
                                         Timestamp ts,
                                         ReadOptions options = {}) const;

    [[nodiscard]] bool exists(uint64_t series_id,
                              Timestamp ts,
                              ReadOptions options = {}) const;

    [[nodiscard]] std::vector<Result<std::string>> multi_get(
        const std::vector<UserKey>& keys,
        ReadOptions options = {}) const;

    [[nodiscard]] WriteBatchBuilder write_batch() noexcept { return WriteBatchBuilder(this); }
    [[nodiscard]] TelemetryIngestBuilder ingest_telemetry(uint64_t series_id) noexcept {
        return TelemetryIngestBuilder(this, series_id);
    }

    // -------------------------------------------------------------------------
    // Fluent Query, Rollup & ACID MVCC Builders
    // -------------------------------------------------------------------------

    [[nodiscard]] ScanQueryBuilder scan() const noexcept { return ScanQueryBuilder(this); }
    [[nodiscard]] RollupQueryBuilder rollup(uint64_t series_id) const {
        return RollupQueryBuilder(this, series_id);
    }
    [[nodiscard]] RollupQueryBuilder rollup_multi(std::vector<uint64_t> series_ids) const {
        return RollupQueryBuilder(this, std::move(series_ids));
    }

    [[nodiscard]] TransactionBuilder transaction() noexcept { return TransactionBuilder(this); }
    [[nodiscard]] Result<ManagedSnapshot> acquire_snapshot();

    // -------------------------------------------------------------------------
    // Vector Index & Hybrid Query Builders
    // -------------------------------------------------------------------------

    [[nodiscard]] Status enable_vector_index(const HnswConfig& config);

    [[nodiscard]] VectorUpsertBuilder vector(VectorId id) noexcept {
        return VectorUpsertBuilder(this, id);
    }

    [[nodiscard]] Status insert_vector(VectorId id,
                                       VectorSpan vec,
                                       uint64_t series_id = 0,
                                       Timestamp ts = 0,
                                       uint64_t tag_bits = 0);

    [[nodiscard]] Status upsert_vector(VectorId id,
                                       VectorSpan vec,
                                       uint64_t series_id = 0,
                                       Timestamp ts = 0,
                                       uint64_t tag_bits = 0);

    [[nodiscard]] Status remove_vector(VectorId id);

    [[nodiscard]] Result<std::vector<float>> get_vector(VectorId id) const;
    [[nodiscard]] Result<TemporalVectorEntry> get_vector_metadata(VectorId id) const;

    [[nodiscard]] HybridQueryBuilder hybrid_search(std::span<const float> query) const;
    [[nodiscard]] HybridQueryBuilder hybrid_search(VectorSpan query) const;
    [[nodiscard]] HybridQueryBuilder hybrid_search(std::initializer_list<float> query) const;

    // -------------------------------------------------------------------------
    // Durability, Maintenance, Wire Bridge & Introspection
    // -------------------------------------------------------------------------

    /**
     * @brief Freeze the active MemTable and flush to L0 SSTables (no-op in in-memory mode).
     */
    [[nodiscard]] Status flush(bool wait = true);

    /**
     * @brief Trigger full major compaction across all LSM levels (no-op in in-memory mode).
     */
    [[nodiscard]] Status compact();

    /**
     * @brief Flush active MemTables to SSTables and atomically persist the vector index
     *        and temporal metadata manifest to disk.
     */
    [[nodiscard]] Status checkpoint();

    /**
     * @brief Gracefully flush/persist (per options) and shut down all background workers.
     *        Idempotent; automatically invoked by destructor.
     */
    Status close();

    /**
     * @brief Create a ready-to-use Vortex Wire Protocol dispatcher wired to this database.
     *        The returned dispatcher must not outlive this VortexDB instance.
     */
    [[nodiscard]] Result<std::unique_ptr<VwpEngineDispatcher>> create_wire_dispatcher(
        VwpEncodeOptions response_options = {});

    [[nodiscard]] bool is_open() const noexcept {
        return open_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool is_in_memory() const noexcept { return options_.in_memory; }
    [[nodiscard]] bool has_vector_index() const noexcept;
    [[nodiscard]] const std::filesystem::path& data_dir() const noexcept {
        return options_.data_dir;
    }
    [[nodiscard]] const VortexDBOptions& options() const noexcept { return options_; }
    [[nodiscard]] uint64_t published_sequence() const noexcept;
    [[nodiscard]] VortexDBStats stats() const;

    // Low-level subsystem accessors for advanced integrations & server daemons
    [[nodiscard]] QueryEngine* query_engine() noexcept { return query_engine_.get(); }
    [[nodiscard]] const QueryEngine* query_engine() const noexcept { return query_engine_.get(); }
    [[nodiscard]] RollupEngine* rollup_engine() noexcept { return rollup_engine_.get(); }
    [[nodiscard]] const RollupEngine* rollup_engine() const noexcept { return rollup_engine_.get(); }
    [[nodiscard]] TransactionManager* transaction_manager() noexcept {
        return transaction_manager_.get();
    }
    [[nodiscard]] const TransactionManager* transaction_manager() const noexcept {
        return transaction_manager_.get();
    }
    [[nodiscard]] CompactionEngine* compaction_engine() noexcept {
        return compaction_engine_.get();
    }
    [[nodiscard]] FlushCoordinator* flush_coordinator() noexcept {
        return flush_coordinator_.get();
    }
    [[nodiscard]] std::shared_ptr<BlockCache> block_cache() const noexcept {
        return block_cache_;
    }

private:
    friend class WriteBatchBuilder;
    friend class TelemetryIngestBuilder;
    friend class ScanQueryBuilder;
    friend class RollupQueryBuilder;
    friend class VectorUpsertBuilder;
    friend class HybridQueryBuilder;
    friend class TransactionBuilder;

    explicit VortexDB(VortexDBOptions options);

    [[nodiscard]] Status initialize();
    [[nodiscard]] Status ensure_open() const;
    [[nodiscard]] Status init_vector_subsystem_locked(const HnswConfig& config);
    [[nodiscard]] Status save_vector_subsystem_locked();
    [[nodiscard]] Status load_vector_subsystem_locked();

    [[nodiscard]] Result<HybridQueryPlan> explain_hybrid_query(const HybridQuery& query) const;
    [[nodiscard]] Result<std::vector<HybridSearchResult>> execute_hybrid_query(
        const HybridQuery& query,
        HybridQueryTrace* out_trace) const;

    VortexDBOptions options_{};
    std::atomic<bool> open_{false};

    // Strict construction & reverse-destruction order:
    std::shared_ptr<BlockCache> block_cache_;
    std::unique_ptr<CompactionEngine> compaction_engine_;
    std::unique_ptr<FlushCoordinator> flush_coordinator_;
    std::unique_ptr<QueryEngine> query_engine_;
    std::unique_ptr<RollupEngine> rollup_engine_;
    std::unique_ptr<TransactionManager> transaction_manager_;

    // Vector & Hybrid query subsystem guarded by reader-writer shared_mutex.
    mutable std::shared_mutex vector_mutex_;
    std::unique_ptr<HnswIndex> hnsw_index_;
    std::unique_ptr<HybridQueryPlanner> hybrid_planner_;
    std::unordered_map<VectorId, TemporalVectorEntry> vector_meta_;
    bool vectors_dirty_{false};
};

// ============================================================================
// Template Member Definition (TransactionBuilder::run)
// ============================================================================

template <typename Fn>
Status TransactionBuilder::run(Fn&& fn, size_t max_retries) {
    if (db_ == nullptr) {
        return Status::InvalidArgument("TransactionBuilder has null VortexDB handle");
    }
    Status open_st = db_->ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    return db_->transaction_manager_->execute(std::forward<Fn>(fn), options_, max_retries);
}

} // namespace vortex
