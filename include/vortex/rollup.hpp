#pragma once

#include "gorilla_timestamp.hpp"
#include "gorilla_value.hpp"
#include "memtable.hpp"
#include "query_engine.hpp"
#include "types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

/**
 * @brief Supported time-series aggregation functions for rollup and downsampling queries.
 */
enum class AggregationType : uint8_t {
    Sum = 0,
    Avg = 1,
    Min = 2,
    Max = 3,
    Count = 4,
    Rate = 5
};

/**
 * @brief Return a human-readable uppercase name for an AggregationType ("SUM", "AVG", ...).
 */
[[nodiscard]] const char* aggregation_type_name(AggregationType type) noexcept;

/**
 * @brief Windowing semantics for time-series aggregation.
 */
enum class WindowType : uint8_t {
    Tumbling = 0,  ///< Fixed-size, non-overlapping windows (slide_interval == window_size).
    Sliding = 1    ///< Fixed-size, overlapping windows advancing by slide_interval < window_size.
};

/**
 * @brief Semantics for RATE computation across samples in a window.
 */
enum class RateMode : uint8_t {
    /// Signed slope: (last_value - first_value) / ((last_ts - first_ts) / rate_unit_ns).
    LinearSlope = 0,
    /// Monotonic counter rate (Prometheus-style): detects counter resets (v_i < v_{i-1})
    /// and sums positive increments plus post-reset values divided by elapsed time.
    CounterResetAware = 1
};

/**
 * @brief Gap-filling strategy for empty rollup windows.
 */
enum class FillPolicy : uint8_t {
    Skip = 0,          ///< Omit empty windows (default).
    Zero = 1,          ///< Emit empty windows filled with 0.0.
    NaN = 2,           ///< Emit empty windows filled with IEEE-754 quiet NaN.
    CarryForward = 3   ///< Last Observation Carried Forward (LOCF); leading empties use NaN.
};

/**
 * @brief Policy for handling IEEE-754 NaN datapoints during aggregation.
 */
enum class NaNPolicy : uint8_t {
    Ignore = 0,     ///< Skip NaN samples without poisoning bucket aggregates (default).
    Propagate = 1,  ///< Propagate NaN through sum/avg/min/max/rate while still counting samples.
    Fail = 2        ///< Immediately abort aggregation with Status::Corruption.
};

/**
 * @brief Payload decoding mode when reading metric values from VortexDB LSM storage.
 */
enum class ValueEncoding : uint8_t {
    Float64LE = 0,     ///< 8-byte little-endian IEEE-754 double (canonical, zero-copy).
    Float32LE = 1,     ///< 4-byte little-endian IEEE-754 float widened to double.
    AsciiDecimal = 2,  ///< ASCII floating-point text (e.g., "42.75", "-1.5e-3").
    Custom = 3         ///< Caller-supplied custom_decoder callback.
};

// ============================================================================
// Canonical Numeric Payload Codecs (Zero-Dependency, Endian-Safe)
// ============================================================================

void encode_float64_le(double value, char out[8]) noexcept;
[[nodiscard]] std::string encode_float64_le(double value);
[[nodiscard]] bool decode_float64_le(std::string_view bytes, double& out_value) noexcept;

void encode_float32_le(float value, char out[4]) noexcept;
[[nodiscard]] std::string encode_float32_le(float value);
[[nodiscard]] bool decode_float32_le(std::string_view bytes, double& out_value) noexcept;

[[nodiscard]] bool decode_ascii_double(std::string_view bytes, double& out_value) noexcept;

// ============================================================================
// Core Time-Series Structures
// ============================================================================

/**
 * @brief Lightweight uncompressed time-series sample for streaming and batch rollups.
 */
struct DataPoint {
    Timestamp timestamp{0};
    double value{0.0};
};

/**
 * @brief Associative monoid accumulator computing SUM, AVG, MIN, MAX, COUNT, and RATE
 *        in a single pass with Neumaier compensated summation for numerical stability.
 *
 * Because merge(earlier, later) is strictly associative over chronologically ordered
 * disjoint panes, WindowAccumulator powers O(1)-amortized Two-Stack Sliding Window
 * Aggregation (SWAG) across arbitrary overlapping windows.
 */
class WindowAccumulator {
public:
    WindowAccumulator() noexcept = default;

    void reset() noexcept;

    /**
     * @brief Fold a single chronologically ordered datapoint into this accumulator.
     * @return false only when value is NaN and nan_policy == NaNPolicy::Ignore (skipped).
     */
    bool add(Timestamp ts, double value, NaNPolicy nan_policy = NaNPolicy::Ignore) noexcept;

    /**
     * @brief Associatively combine two chronologically ordered accumulators (earlier before later).
     */
    [[nodiscard]] static WindowAccumulator merge(const WindowAccumulator& earlier,
                                                 const WindowAccumulator& later) noexcept;

    [[nodiscard]] bool empty() const noexcept { return count_ == 0; }
    [[nodiscard]] uint64_t count() const noexcept { return count_; }
    [[nodiscard]] bool has_nan() const noexcept { return has_nan_; }

    [[nodiscard]] double sum() const noexcept;
    [[nodiscard]] double avg() const noexcept;
    [[nodiscard]] double min() const noexcept;
    [[nodiscard]] double max() const noexcept;

    /**
     * @brief Compute window RATE scaled by `rate_unit_ns` (e.g., 1e9 for per-second rate).
     *
     * Sets `*out_has_rate = false` and returns 0.0 when fewer than 2 samples exist or
     * `last_timestamp == first_timestamp`.
     */
    [[nodiscard]] double rate(double rate_unit_ns = 1'000'000'000.0,
                              RateMode mode = RateMode::LinearSlope,
                              bool* out_has_rate = nullptr) const noexcept;

    [[nodiscard]] Timestamp first_timestamp() const noexcept { return first_ts_; }
    [[nodiscard]] Timestamp last_timestamp() const noexcept { return last_ts_; }
    [[nodiscard]] double first_value() const noexcept { return first_val_; }
    [[nodiscard]] double last_value() const noexcept { return last_val_; }
    [[nodiscard]] double counter_increase() const noexcept { return counter_increase_; }

private:
    uint64_t count_{0};
    double sum_{0.0};
    double compensation_{0.0};
    double min_{std::numeric_limits<double>::infinity()};
    double max_{-std::numeric_limits<double>::infinity()};
    Timestamp first_ts_{0};
    Timestamp last_ts_{0};
    double first_val_{0.0};
    double last_val_{0.0};
    double counter_increase_{0.0};
    bool has_nan_{false};
};

/**
 * @brief Materialized rollup result for a single time window [window_start, window_end).
 */
struct RollupBucket {
    uint64_t series_id{0};
    Timestamp window_start{0};  ///< Inclusive window start timestamp.
    Timestamp window_end{0};    ///< Exclusive window end timestamp (saturates at UINT64_MAX).

    uint64_t count{0};
    double sum{0.0};
    double avg{0.0};
    double min{0.0};
    double max{0.0};
    double rate{0.0};

    Timestamp first_timestamp{0};
    Timestamp last_timestamp{0};
    double first_value{0.0};
    double last_value{0.0};

    bool has_rate{false};       ///< True when >= 2 points with non-zero dt yielded a valid rate.
    bool is_filled{false};      ///< True when synthesized via FillPolicy for an empty window.

    /**
     * @brief Extract a specific scalar metric value from this bucket.
     */
    [[nodiscard]] double metric(AggregationType type) const noexcept;
};

/**
 * @brief Configuration for tumbling and sliding window rollups.
 */
struct RollupOptions {
    Timestamp window_size{0};              ///< Width of each window in timestamp units (> 0).
    Timestamp slide_interval{0};           ///< Step size (0 or == window_size => Tumbling).
    Timestamp alignment_offset{0};         ///< Grid origin timestamp (0 = UNIX epoch aligned).
    double rate_unit_ns{1'000'000'000.0};  ///< Time unit divisor for RATE (1e9 = per second; 1.0 = per tick).
    RateMode rate_mode{RateMode::LinearSlope};
    FillPolicy fill_policy{FillPolicy::Skip};
    NaNPolicy nan_policy{NaNPolicy::Ignore};
    bool require_full_window{false};       ///< When range bounds are set, emit only windows fully inside [start, end].

    [[nodiscard]] WindowType window_type() const noexcept {
        return (slide_interval == 0 || slide_interval == window_size)
                   ? WindowType::Tumbling
                   : WindowType::Sliding;
    }

    [[nodiscard]] Timestamp effective_slide() const noexcept {
        return slide_interval == 0 ? window_size : slide_interval;
    }

    [[nodiscard]] Status validate() const;

    [[nodiscard]] static RollupOptions tumbling(
        Timestamp window_size,
        Timestamp alignment_offset = 0,
        double rate_unit_ns = 1'000'000'000.0) noexcept;

    [[nodiscard]] static RollupOptions sliding(
        Timestamp window_size,
        Timestamp slide_interval,
        Timestamp alignment_offset = 0,
        double rate_unit_ns = 1'000'000'000.0) noexcept;
};

/**
 * @brief Execution trace and performance telemetry for a single rollup operation.
 */
struct RollupTrace {
    uint64_t points_processed{0};
    uint64_t points_skipped_nan{0};
    uint64_t decode_errors{0};
    uint64_t panes_created{0};
    uint64_t buckets_emitted{0};
    uint64_t buckets_filled{0};
    uint64_t latency_ns{0};
    ScanTrace scan_trace{};

    [[nodiscard]] double throughput_points_per_sec() const noexcept {
        return latency_ns == 0
                   ? 0.0
                   : (static_cast<double>(points_processed) * 1e9) /
                         static_cast<double>(latency_ns);
    }
};

/**
 * @brief Cumulative thread-safe telemetry across all RollupEngine queries.
 */
struct RollupEngineStats {
    uint64_t rollup_queries{0};
    uint64_t points_aggregated{0};
    uint64_t buckets_emitted{0};
    uint64_t buckets_filled{0};
    uint64_t decode_errors{0};
    uint64_t total_latency_ns{0};

    [[nodiscard]] double avg_latency_us() const noexcept {
        return rollup_queries == 0
                   ? 0.0
                   : (static_cast<double>(total_latency_ns) / 1000.0) /
                         static_cast<double>(rollup_queries);
    }
};

/// Streaming bucket visitor callback; returning false terminates rollup cleanly.
using BucketCallback = std::function<bool(const RollupBucket&)>;

// ============================================================================
// Streaming Tumbling & Sliding Window Aggregator
// ============================================================================

/**
 * @brief High-throughput streaming time-series window aggregator.
 *
 * - Tumbling mode: O(1) memory, zero integer division in the hot path via cached
 *   bucket boundary checks, capable of downsampling 100M+ datapoints/second.
 * - Sliding mode: Sparse pane-based partitioning (pane = gcd(window_size, slide_interval))
 *   combined with an O(1)-amortized Two-Stack Sliding Window Aggregation (SWAG) queue,
 *   evaluating SUM, AVG, MIN, MAX, COUNT, and RATE simultaneously without raw point buffering.
 *
 * Requires monotonically non-decreasing timestamps per series.
 */
class RollupAggregator {
public:
    RollupAggregator(uint64_t series_id, RollupOptions options);
    ~RollupAggregator() = default;

    RollupAggregator(const RollupAggregator&) = delete;
    RollupAggregator& operator=(const RollupAggregator&) = delete;
    RollupAggregator(RollupAggregator&&) noexcept = default;
    RollupAggregator& operator=(RollupAggregator&&) noexcept = default;

    /**
     * @brief Validate options and precompute pane/window geometry.
     */
    [[nodiscard]] Status init();

    /**
     * @brief Reset accumulator state for a new series while reusing validated options and buffers.
     */
    void reset(uint64_t new_series_id) noexcept;

    /**
     * @brief Configure explicit [range_start, range_end] (or [range_start, range_end) when
     *        end_inclusive == false) bounds for FillPolicy gap-filling and require_full_window.
     */
    void set_range_bounds(Timestamp range_start,
                          Timestamp range_end,
                          bool end_inclusive = true) noexcept;
    void clear_range_bounds() noexcept;

    /**
     * @brief Optional cap on total buckets emitted (0 = unlimited).
     */
    void set_max_buckets(size_t max_buckets) noexcept { max_buckets_ = max_buckets; }

    // Vector-appending API (zero std::function overhead in hot paths)
    [[nodiscard]] Status add(Timestamp ts, double value, std::vector<RollupBucket>& out_buckets);
    [[nodiscard]] Status add_batch(std::span<const DataPoint> points,
                                   std::vector<RollupBucket>& out_buckets);
    [[nodiscard]] Status finish(std::vector<RollupBucket>& out_buckets);

    // Streaming callback API (O(1) memory even for millions of output buckets)
    [[nodiscard]] Status add(Timestamp ts, double value, const BucketCallback& on_bucket);
    [[nodiscard]] Status add_batch(std::span<const DataPoint> points,
                                   const BucketCallback& on_bucket);
    [[nodiscard]] Status finish(const BucketCallback& on_bucket);

    [[nodiscard]] bool stopped() const noexcept { return stopped_; }
    [[nodiscard]] const RollupTrace& trace() const noexcept { return trace_; }
    [[nodiscard]] const RollupOptions& options() const noexcept { return options_; }

private:
    struct PaneEntry {
        uint64_t pane_idx{0};
        WindowAccumulator acc{};
    };

    /**
     * @brief O(1)-amortized Two-Stack Sliding Window Aggregation (SWAG) queue over
     *        chronologically ordered non-empty panes.
     */
    class TwoStackSwag {
    public:
        void clear() noexcept;
        [[nodiscard]] bool empty() const noexcept { return front_.empty() && back_.empty(); }
        [[nodiscard]] uint64_t front_pane_idx() const noexcept;
        void push_back(uint64_t pane_idx, const WindowAccumulator& acc);
        void pop_front();
        [[nodiscard]] WindowAccumulator aggregate() const noexcept;

    private:
        std::vector<PaneEntry> front_;
        std::vector<PaneEntry> back_;
        WindowAccumulator back_agg_{};
    };

    struct BucketSink {
        std::vector<RollupBucket>* vec{nullptr};
        const BucketCallback* cb{nullptr};
    };

    [[nodiscard]] Status add_impl(Timestamp ts, double value, BucketSink sink);
    [[nodiscard]] Status add_tumbling(Timestamp ts, double value, BucketSink sink);
    [[nodiscard]] Status add_sliding(Timestamp ts, double value, BucketSink sink);
    [[nodiscard]] Status finish_tumbling(BucketSink sink);
    [[nodiscard]] Status finish_sliding(BucketSink sink);

    void seal_open_pane(BucketSink sink);
    void emit_sliding_windows_before_pane(uint64_t incoming_pane_idx, BucketSink sink);
    void emit_sliding_windows_through(uint64_t max_window_m, BucketSink sink);

    [[nodiscard]] RollupBucket materialize_bucket(Timestamp w_start,
                                                  Timestamp w_end,
                                                  const WindowAccumulator& acc) const noexcept;
    [[nodiscard]] RollupBucket materialize_filled_bucket(Timestamp w_start,
                                                         Timestamp w_end) const noexcept;
    void emit_bucket(const RollupBucket& bucket, BucketSink sink);
    void emit_filled_range_tumbling(uint64_t from_m, uint64_t to_m_exclusive, BucketSink sink);
    [[nodiscard]] bool passes_full_window_filter(Timestamp w_start, Timestamp w_end) const noexcept;

    [[nodiscard]] uint64_t first_window_covering_pane(uint64_t pane_idx) const noexcept;
    [[nodiscard]] uint64_t last_window_covering_pane(uint64_t pane_idx) const noexcept;

    uint64_t series_id_{0};
    RollupOptions options_{};
    bool initialized_{false};
    bool is_tumbling_{true};

    // Precomputed window/pane geometry
    Timestamp effective_slide_{0};
    Timestamp pane_size_{0};
    uint64_t panes_per_window_{1};
    uint64_t panes_per_slide_{1};

    // Optional explicit range bounds for gap filling & full-window filtering
    bool has_range_bounds_{false};
    Timestamp range_start_{0};
    Timestamp range_end_{0};
    Timestamp range_end_exclusive_{0};
    size_t max_buckets_{0};

    // Stream state
    bool has_last_ts_{false};
    Timestamp last_ts_{0};
    bool stopped_{false};
    bool finished_{false};

    // Carry-forward state
    bool has_last_observed_value_{false};
    double last_observed_value_{0.0};

    // Tumbling state (zero-division hot path)
    bool has_open_bucket_{false};
    uint64_t open_bucket_idx_{0};
    Timestamp open_bucket_start_{0};
    Timestamp open_bucket_end_{0};
    uint64_t next_expected_bucket_idx_{0};
    bool bucket_cursor_initialized_{false};
    WindowAccumulator open_bucket_acc_{};

    // Sliding state (sparse panes + TwoStackSwag)
    bool has_open_pane_{false};
    uint64_t open_pane_idx_{0};
    Timestamp open_pane_start_{0};
    Timestamp open_pane_end_{0};
    WindowAccumulator open_pane_acc_{};
    bool sliding_cursor_initialized_{false};
    uint64_t next_window_m_{0};
    TwoStackSwag swag_{};

    RollupTrace trace_{};
};

// ============================================================================
// Standalone In-Memory & Gorilla Stream Downsampling Helpers
// ============================================================================

/**
 * @brief Downsample an in-memory span of chronologically ordered DataPoints.
 */
[[nodiscard]] Status downsample(uint64_t series_id,
                                std::span<const DataPoint> points,
                                const RollupOptions& options,
                                std::vector<RollupBucket>& out_buckets,
                                RollupTrace* out_trace = nullptr);

/**
 * @brief Decode Gorilla-compressed timestamp & value streams (Days 8 & 9) and
 *        downsample directly into RollupBuckets.
 */
[[nodiscard]] Status downsample_gorilla(uint64_t series_id,
                                        std::span<const uint8_t> encoded_timestamps,
                                        std::span<const uint8_t> encoded_values,
                                        const RollupOptions& options,
                                        std::vector<RollupBucket>& out_buckets,
                                        RollupTrace* out_trace = nullptr);

/**
 * @brief Compress a downsampled bucket sequence back into Gorilla timestamp & value streams.
 */
[[nodiscard]] Status encode_rollup_gorilla(std::span<const RollupBucket> buckets,
                                           AggregationType metric,
                                           std::vector<uint8_t>& out_encoded_timestamps,
                                           std::vector<uint8_t>& out_encoded_values,
                                           bool use_window_end = false);

// ============================================================================
// LSM-Integrated Rollup & Downsampling Execution Engine
// ============================================================================

/**
 * @brief Query options combining RollupOptions with QueryEngine MVCC/cache settings.
 */
struct RollupQueryOptions {
    [[nodiscard]] static ReadOptions default_read_options() noexcept {
        ReadOptions opts{};
        opts.fill_cache = false;  // Avoid evicting hot point-query blocks on cold analytical scans
        return opts;
    }

    RollupOptions rollup{};
    ReadOptions read_options{default_read_options()};
    ValueEncoding encoding{ValueEncoding::Float64LE};
    std::function<bool(std::string_view, double&)> custom_decoder;
    bool align_to_range_start{false};  ///< Sets alignment_offset = start_ts for range-anchored windows.
    bool skip_decode_errors{false};    ///< When false, malformed values return Status::Corruption.
    bool start_inclusive{true};
    bool end_inclusive{true};
    size_t max_buckets{0};             ///< Optional limit on emitted buckets (0 = unlimited).
};

/**
 * @brief Full-stack Time-Series Rollup & Downsampling Engine wired to QueryEngine.
 *
 * Streams deduplicated, MVCC-consistent entries directly from Active MemTable,
 * Immutable MemTables, BlockCache, and Levelled/Size-Tiered SSTables with zero
 * per-point payload heap allocations.
 */
class RollupEngine {
public:
    explicit RollupEngine(const QueryEngine* query_engine);
    ~RollupEngine() = default;

    RollupEngine(const RollupEngine&) = delete;
    RollupEngine& operator=(const RollupEngine&) = delete;
    RollupEngine(RollupEngine&&) = delete;
    RollupEngine& operator=(RollupEngine&&) = delete;

    /**
     * @brief Execute a tumbling or sliding rollup over a single series within [start_ts, end_ts].
     */
    [[nodiscard]] Status rollup_series(uint64_t series_id,
                                       Timestamp start_ts,
                                       Timestamp end_ts,
                                       const RollupQueryOptions& options,
                                       std::vector<RollupBucket>& out_buckets,
                                       RollupTrace* out_trace = nullptr) const;

    /**
     * @brief Stream rollup buckets for a single series directly to `visitor`.
     */
    [[nodiscard]] Status rollup_series_each(uint64_t series_id,
                                            Timestamp start_ts,
                                            Timestamp end_ts,
                                            const RollupQueryOptions& options,
                                            const BucketCallback& visitor,
                                            RollupTrace* out_trace = nullptr) const;

    /**
     * @brief Execute rollups across multiple series against a single consistent MVCC ReadSnapshot.
     */
    [[nodiscard]] Status rollup_multi_series(const std::vector<uint64_t>& series_ids,
                                             Timestamp start_ts,
                                             Timestamp end_ts,
                                             const RollupQueryOptions& options,
                                             std::vector<RollupBucket>& out_buckets,
                                             RollupTrace* out_trace = nullptr) const;

    /**
     * @brief Single-pass rollup across an arbitrary key range [start_key, end_key] spanning
     *        one or more series.
     */
    [[nodiscard]] Status rollup_range(const UserKey& start_key,
                                      const UserKey& end_key,
                                      const RollupQueryOptions& options,
                                      std::vector<RollupBucket>& out_buckets,
                                      RollupTrace* out_trace = nullptr) const;

    /**
     * @brief Materialize a downsampled metric stream directly into a target SkipListMemTable
     *        encoded as canonical Float64LE payloads.
     */
    [[nodiscard]] Status downsample_to_memtable(uint64_t source_series_id,
                                                uint64_t target_series_id,
                                                Timestamp start_ts,
                                                Timestamp end_ts,
                                                AggregationType metric,
                                                const RollupQueryOptions& options,
                                                SkipListMemTable& target_memtable,
                                                uint64_t start_sequence,
                                                uint64_t* out_points_written = nullptr,
                                                RollupTrace* out_trace = nullptr,
                                                bool use_window_end_ts = false) const;

    [[nodiscard]] RollupEngineStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct AtomicStats {
        std::atomic<uint64_t> rollup_queries{0};
        std::atomic<uint64_t> points_aggregated{0};
        std::atomic<uint64_t> buckets_emitted{0};
        std::atomic<uint64_t> buckets_filled{0};
        std::atomic<uint64_t> decode_errors{0};
        std::atomic<uint64_t> total_latency_ns{0};
    };

    [[nodiscard]] bool decode_value(std::string_view raw,
                                    const RollupQueryOptions& options,
                                    double& out_value) const;

    [[nodiscard]] Status execute_series_with_snapshot(const ReadSnapshot& snapshot,
                                                      uint64_t series_id,
                                                      Timestamp start_ts,
                                                      Timestamp end_ts,
                                                      const RollupQueryOptions& options,
                                                      std::vector<RollupBucket>* out_vec,
                                                      const BucketCallback* visitor,
                                                      RollupTrace& trace) const;

    void record_stats(const RollupTrace& trace) const noexcept;

    const QueryEngine* query_engine_{nullptr};
    mutable AtomicStats stats_;
};

} // namespace vortex
