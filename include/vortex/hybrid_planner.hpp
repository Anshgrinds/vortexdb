#pragma once

#include "hnsw.hpp"
#include "hnsw_search.hpp"
#include "ivf_pq.hpp"
#include "query_engine.hpp"
#include "rollup.hpp"
#include "simd_distance.hpp"
#include "types.hpp"
#include "vector_storage.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace vortex {

// ============================================================================
// Day 21: Hybrid Time-Series + Vector Similarity Query Planner
// ============================================================================

/**
 * @brief Execution strategy chosen by the Cost-Based Optimizer (or forced by caller).
 *
 * Bridges Phase 1-2 LSM Time-Series storage (QueryEngine / RollupEngine) with
 * Phase 3 SIMD Vector Storage (VectorTable / MMapVectorTable / IVF-PQ / HNSW).
 */
enum class HybridExecutionStrategy : uint8_t {
    /// Cost-Based Optimizer picks the lowest-cost eligible strategy from selectivity & metrics.
    Auto = 0,
    /// O(log N) TemporalIndex window scan -> exact 100%-recall SIMD k-NN over candidates.
    PreFilterExactScan = 1,
    /// Single-stage predicate-pushed HNSW beam search with warm temporal entry seeds & adaptive ef.
    FilteredHnswBeam = 2,
    /// Unfiltered oversampled HNSW beam search -> temporal/metadata post-filter (+ exact fallback).
    PostFilterHnsw = 3,
    /// Voronoi coarse cell probing -> zero-decode predicate-filtered PQ ADC (+ optional exact rerank).
    FilteredIvfPq = 4,
    /// LSM QueryEngine / RollupEngine temporal-metric scan -> Sort-Merge Join -> exact SIMD ranking.
    TimeSeriesDrivenJoin = 5
};

/**
 * @brief Return a human-readable static string name for a HybridExecutionStrategy.
 */
[[nodiscard]] const char* hybrid_strategy_name(HybridExecutionStrategy strategy) noexcept;

/**
 * @brief Ranking/fusion mode for combining vector similarity with temporal recency or metric severity.
 *
 * Invariant across ALL modes: SMALLER `hybrid_score` ALWAYS MEANS BETTER MATCH.
 */
enum class HybridScoreMode : uint8_t {
    /// Rank strictly by canonical vector distance (smaller = closer).
    VectorDistanceOnly = 0,
    /// Weighted linear fusion of normalized vector distance and exponential recency decay:
    ///   score = (1 - w_t) * (d / d_scale) + w_t * (1 - exp(-ln(2) * |T_ref - ts| / half_life))
    TemporalDecayFusion = 1,
    /// Weighted linear fusion of normalized vector distance and correlated LSM metric severity
    /// (requires MetricValuePredicate::enabled or attach_metric_value).
    MetricWeightFusion = 2,
    /// Reciprocal Rank Fusion (RRF) combining vector distance rank with temporal recency
    /// (or metric severity when available), mapped monotonically to [0.0, 1.0) where smaller is better.
    ReciprocalRankFusion = 3
};

/**
 * @brief Return a human-readable static string name for a HybridScoreMode.
 */
[[nodiscard]] const char* hybrid_score_mode_name(HybridScoreMode mode) noexcept;

/**
 * @brief Time window constraint [start_ts, end_ts] with configurable boundary inclusivity.
 */
struct TemporalWindow {
    Timestamp start_ts = 0;
    Timestamp end_ts = (std::numeric_limits<Timestamp>::max)();
    bool start_inclusive = true;
    bool end_inclusive = true;

    [[nodiscard]] bool is_unbounded() const noexcept {
        return start_ts == 0 && start_inclusive &&
               end_ts == (std::numeric_limits<Timestamp>::max)() && end_inclusive;
    }

    /**
     * @brief Normalize inclusive/exclusive bounds into a closed [out_lo, out_hi] interval.
     * @return false iff the resulting interval is empty.
     */
    [[nodiscard]] bool normalize(Timestamp& out_lo, Timestamp& out_hi) const noexcept {
        constexpr Timestamp kMaxTs = (std::numeric_limits<Timestamp>::max)();
        if (start_inclusive) {
            out_lo = start_ts;
        } else {
            if (start_ts == kMaxTs) {
                return false;
            }
            out_lo = start_ts + 1;
        }

        if (end_inclusive) {
            out_hi = end_ts;
        } else {
            if (end_ts == 0) {
                return false;
            }
            out_hi = end_ts - 1;
        }

        return out_lo <= out_hi;
    }

    [[nodiscard]] bool contains(Timestamp ts) const noexcept {
        Timestamp lo = 0;
        Timestamp hi = 0;
        if (!normalize(lo, hi)) {
            return false;
        }
        return ts >= lo && ts <= hi;
    }
};

/**
 * @brief LSM time-series metric value predicate & enrichment specification.
 *
 * Joins candidate vectors (series_id, timestamp) against Day 13's QueryEngine under a
 * single pinned MVCC ReadSnapshot.
 */
struct MetricValuePredicate {
    bool enabled = false;
    ValueEncoding encoding = ValueEncoding::Float64LE;
    std::function<bool(std::string_view, double&)> custom_decoder;
    bool has_min_value = false;
    double min_value = -(std::numeric_limits<double>::infinity)();
    bool has_max_value = false;
    double max_value = (std::numeric_limits<double>::infinity)();
    ReadOptions read_options{};
    /// When true, enrich returned HybridSearchResult items with the decoded LSM metric value
    /// even if `enabled == false` (left-join style telemetry enrichment).
    bool attach_metric_value = false;
    /// When `enabled == true`, require a matching LSM point at (series_id, timestamp) to exist.
    bool require_metric_match = true;

    [[nodiscard]] bool matches(double value) const noexcept {
        if (std::isnan(value)) {
            return false;
        }
        if (has_min_value && value < min_value) {
            return false;
        }
        if (has_max_value && value > max_value) {
            return false;
        }
        return true;
    }
};

/**
 * @brief Rollup-window anomaly predicate powered by Day 14's RollupEngine.
 *
 * Evaluates tumbling or sliding window aggregates (SUM, AVG, MIN, MAX, COUNT, RATE)
 * over LSM telemetry and restricts vector search strictly to timestamps falling inside
 * qualifying rollup windows (e.g. "find anomaly vectors matching signature V during
 * 1-minute windows where MAX(vibration) > 9.5").
 */
struct RollupWindowPredicate {
    bool enabled = false;
    RollupOptions rollup{};
    AggregationType metric = AggregationType::Avg;
    ValueEncoding encoding = ValueEncoding::Float64LE;
    std::function<bool(std::string_view, double&)> custom_decoder;
    ReadOptions read_options{};
    bool has_min_aggregate = false;
    double min_aggregate = -(std::numeric_limits<double>::infinity)();
    bool has_max_aggregate = false;
    double max_aggregate = (std::numeric_limits<double>::infinity)();
    bool align_to_range_start = false;

    [[nodiscard]] bool matches(double agg_value) const noexcept {
        if (std::isnan(agg_value)) {
            return false;
        }
        if (has_min_aggregate && agg_value < min_aggregate) {
            return false;
        }
        if (has_max_aggregate && agg_value > max_aggregate) {
            return false;
        }
        return true;
    }
};

/**
 * @brief Hybrid ranking and multi-signal score fusion parameters.
 */
struct HybridScoringConfig {
    HybridScoreMode mode = HybridScoreMode::VectorDistanceOnly;
    /// Blend weight in [0.0, 1.0] for TemporalDecayFusion (0 => pure vector distance).
    double temporal_weight = 0.20;
    /// Exponential half-life in timestamp units for TemporalDecayFusion (> 0).
    double decay_half_life = 3'600'000'000'000.0;
    /// When true, measure temporal decay against `reference_ts`; otherwise use query window end
    /// (if bounded) or index max_timestamp.
    bool use_custom_reference_ts = false;
    Timestamp reference_ts = 0;
    /// Vector distance normalization scale (<= 0.0 => auto-normalize using candidate max distance).
    double distance_scale = 0.0;
    /// Blend weight in [0.0, 1.0] for MetricWeightFusion.
    double metric_weight = 0.20;
    /// In MetricWeightFusion / RRF-with-metric: true => higher telemetry values rank better (anomalies).
    bool prefer_higher_metric = true;
    /// Standard Reciprocal Rank Fusion dampening constant k (> 0, canonical = 60.0).
    double rrf_k = 60.0;
};

/// Custom metadata predicate evaluated over (VectorId, series_id, Timestamp, tag_bits).
using HybridMetadataPredicate =
    std::function<bool(VectorId, uint64_t, Timestamp, uint64_t)>;

/**
 * @brief Unified Hybrid Time-Series + Vector Similarity Query Specification.
 */
struct HybridQuery {
    // -- Vector Similarity Target --
    VectorSpan query_vector{};
    size_t top_k = 10;
    bool override_metric = false;
    MetricType metric = MetricType::L2Distance;
    /// Optional hard distance ceiling (vectors with vector_distance > max_distance are excluded).
    float max_distance = (std::numeric_limits<float>::infinity)();

    // -- Temporal, Series & Tag Predicates --
    bool has_time_window = false;
    TemporalWindow time_window{};
    /// Restrict search to these time-series IDs (empty = match all series).
    std::vector<uint64_t> series_ids;
    /// Every bit set in `required_tag_mask` must be present in the vector's `tag_bits`.
    uint64_t required_tag_mask = 0;
    /// None of the bits set in `excluded_tag_mask` may be present in the vector's `tag_bits`.
    uint64_t excluded_tag_mask = 0;
    /// Optional arbitrary metadata callback predicate.
    HybridMetadataPredicate custom_predicate;

    // -- LSM Telemetry & Rollup Correlation Predicates --
    MetricValuePredicate metric_filter{};
    RollupWindowPredicate rollup_filter{};

    // -- Scoring & Ranking Fusion --
    HybridScoringConfig scoring{};

    // -- Planner & Execution Overrides --
    HybridExecutionStrategy strategy = HybridExecutionStrategy::Auto;
    /// HNSW Layer-0 beam width override (0 => planner/index default).
    uint32_t ef_search = 0;
    /// HNSW upper-layer beam width (1 => canonical greedy descent).
    uint32_t ef_upper = 1;
    /// IVF-PQ Voronoi cell probe override (0 => planner/index default).
    uint32_t ivf_nprobe = 0;
    /// Candidate shortlist size for exact SIMD re-ranking (0 => auto when exact table differs).
    size_t rerank_candidates = 0;
    /// Oversampling multiplier for PostFilterHnsw before temporal/metadata filtering.
    double post_filter_oversample_factor = 4.0;
    /// Number of in-window HNSW nodes injected as warm Layer-0 seeds for FilteredHnswBeam.
    size_t temporal_entry_seeds = 4;
    /// Automatically fall back to exact temporal scan if an approximate strategy returns < top_k
    /// hits despite additional qualifying temporal candidates existing.
    bool allow_fallback_to_exact = true;
    SimdBackend simd_backend = SimdBackend::Auto;

    /// Convenience factory: find anomaly vectors matching signature V within [start_ts, end_ts].
    [[nodiscard]] static HybridQuery anomaly_window(
        VectorSpan signature,
        size_t k,
        Timestamp start_ts,
        Timestamp end_ts,
        bool start_inclusive = true,
        bool end_inclusive = true) noexcept {
        HybridQuery q{};
        q.query_vector = signature;
        q.top_k = k;
        q.has_time_window = true;
        q.time_window = TemporalWindow{start_ts, end_ts, start_inclusive, end_inclusive};
        return q;
    }

    /// Convenience factory: find vectors matching signature V for a specific series within [start_ts, end_ts].
    [[nodiscard]] static HybridQuery series_window(
        VectorSpan signature,
        size_t k,
        uint64_t series_id,
        Timestamp start_ts,
        Timestamp end_ts) {
        HybridQuery q = anomaly_window(signature, k, start_ts, end_ts);
        q.series_ids.push_back(series_id);
        return q;
    }
};

// ============================================================================
// Secondary Temporal-Series Posting Index (O(log N) Range Selectivity & Scans)
// ============================================================================

/**
 * @brief Lightweight temporal & series metadata record bound to an indexed VectorId.
 */
struct TemporalVectorEntry {
    Timestamp timestamp = 0;
    uint64_t series_id = 0;
    VectorId vector_id = 0;
    uint32_t storage_slot = 0; ///< Fast-path slot/node hint in primary vector source.
    uint64_t tag_bits = 0;     ///< 64-bit fast attribute bitmask (sensor class, anomaly flag, etc.).
};

/**
 * @brief Summary statistics for a TemporalIndex.
 */
struct TemporalIndexStats {
    size_t total_entries = 0;
    size_t distinct_series = 0;
    Timestamp min_timestamp = 0;
    Timestamp max_timestamp = 0;
    bool is_sorted = true;
};

using SeriesMapper = std::function<uint64_t(VectorId, Timestamp)>;
using TagMapper = std::function<uint64_t(VectorId, Timestamp)>;

/**
 * @brief Secondary sorted temporal & series-time index over vector embeddings.
 *
 * Maintains dual contiguous sorted arrays:
 *   1. `by_time_` sorted by (timestamp, vector_id) -> O(log N) exact window cardinality & slice.
 *   2. `by_series_time_` sorted by (series_id, timestamp, vector_id) -> O(log N) series-window
 *      queries and O(|S| + |W|) sort-merge joins with LSM QueryEngine scans.
 *   3. `id_to_entry_` hash map -> O(1) metadata lookup during filtered HNSW / IVF-PQ traversal.
 *
 * Thread safety: Once built or compacted via `ensure_sorted()`, all read operations are safe
 * for concurrent readers. Lazy compaction is double-checked mutex-protected.
 */
class TemporalIndex {
public:
    TemporalIndex() = default;
    ~TemporalIndex() = default;

    TemporalIndex(const TemporalIndex&) = delete;
    TemporalIndex& operator=(const TemporalIndex&) = delete;
    TemporalIndex(TemporalIndex&&) = delete;
    TemporalIndex& operator=(TemporalIndex&&) = delete;

    void clear();
    void reserve(size_t capacity);

    /// Insert or update a single vector's temporal, series, slot, and tag metadata.
    void upsert(const TemporalVectorEntry& entry);

    /// Remove a vector from the temporal index (returns true if present).
    bool remove(VectorId id);

    /// Update series_id and tag_bits on an already indexed VectorId.
    [[nodiscard]] Status set_metadata(VectorId id, uint64_t series_id, uint64_t tag_bits = 0);

    /// Populate from an in-memory VectorTable.
    [[nodiscard]] Status build_from(
        const VectorTable& table,
        const SeriesMapper& series_mapper = nullptr,
        const TagMapper& tag_mapper = nullptr);

    /// Populate from a zero-copy MMapVectorTable.
    [[nodiscard]] Status build_from(
        const MMapVectorTable& table,
        const SeriesMapper& series_mapper = nullptr,
        const TagMapper& tag_mapper = nullptr);

    /// Populate active (non-deleted) nodes from an HnswIndex.
    [[nodiscard]] Status build_from(
        const HnswIndex& index,
        const SeriesMapper& series_mapper = nullptr,
        const TagMapper& tag_mapper = nullptr);

    /// Populate all indexed entries from an IvfPqIndex.
    [[nodiscard]] Status build_from(
        const IvfPqIndex& index,
        const SeriesMapper& series_mapper = nullptr,
        const TagMapper& tag_mapper = nullptr);

    /// Ensure sorted posting arrays and summary statistics are up to date (thread-safe).
    void ensure_sorted() const;

    /// O(log N) exact count of indexed vectors matching [window] and optional `series_ids`.
    [[nodiscard]] size_t count_in_window(
        const TemporalWindow& window,
        std::span<const uint64_t> series_ids = {}) const;

    /// Collect indexed vectors matching [window] and optional `series_ids` (up to `max_entries`, 0 = all).
    void collect_in_window(
        const TemporalWindow& window,
        std::span<const uint64_t> series_ids,
        std::vector<TemporalVectorEntry>& out,
        size_t max_entries = 0) const;

    /// Collect deduplicated vectors matching a list of sorted disjoint windows.
    void collect_in_windows(
        std::span<const TemporalWindow> disjoint_windows,
        std::span<const uint64_t> series_ids,
        std::vector<TemporalVectorEntry>& out) const;

    /// Evenly sample up to `max_samples` vectors inside [window] for warm HNSW entry seeding.
    void sample_in_window(
        const TemporalWindow& window,
        std::span<const uint64_t> series_ids,
        size_t max_samples,
        std::vector<TemporalVectorEntry>& out) const;

    /// Collect all vectors sharing an exact (series_id, timestamp) key.
    void find_by_series_timestamp(
        uint64_t series_id,
        Timestamp ts,
        std::vector<TemporalVectorEntry>& out) const;

    /// O(1) metadata lookup by VectorId.
    [[nodiscard]] bool find_metadata(VectorId id, TemporalVectorEntry& out) const noexcept;

    /// Return sorted list of all distinct series_ids present in this index.
    [[nodiscard]] std::vector<uint64_t> distinct_series_ids() const;

    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }
    [[nodiscard]] TemporalIndexStats stats() const;

private:
    void rebuild_sorted_locked() const;

    std::unordered_map<VectorId, TemporalVectorEntry> id_to_entry_;

    mutable std::mutex sort_mutex_;
    mutable std::atomic<bool> dirty_{false};
    mutable std::vector<TemporalVectorEntry> by_time_;
    mutable std::vector<TemporalVectorEntry> by_series_time_;
    mutable std::vector<uint64_t> distinct_series_;
    mutable Timestamp min_timestamp_ = 0;
    mutable Timestamp max_timestamp_ = 0;
};

// ============================================================================
// Cost-Based Optimizer (CBO) Model, Plans & Diagnostics
// ============================================================================

/**
 * @brief Tunable analytical cost model constants for VortexDB's Hybrid Query Planner.
 */
struct HybridCostModel {
    /// Below this candidate count, exact SIMD pre-filter scan always wins with 100% recall.
    size_t pre_filter_exact_threshold = 256;
    /// Selectivity cutoff below which HNSW filtered traversal suffers steep bridge-hop inflation.
    double pre_filter_selectivity_cutoff = 0.08;
    /// Selectivity cutoff above which unfiltered oversampled HNSW + post-filter beats inline checks.
    double post_filter_selectivity_cutoff = 0.85;
    /// Relative CPU cost per float dimension in SIMD distance evaluation.
    double dist_eval_cost_per_dim = 1.0;
    /// Relative CPU cost per PQ subspace LUT lookup during IVF-PQ ADC scan.
    double ivf_adc_cost_per_subspace = 0.35;
    /// Multiplicative penalty scale for HNSW filtered bridge traversal as selectivity -> 0.
    double hnsw_bridge_penalty_scale = 2.5;
    /// Relative cost of a single LSM point lookup via QueryEngine::get_with_snapshot().
    double lsm_point_lookup_cost = 40.0;
    /// Relative cost per sequential entry scanned via QueryEngine::new_scan_iterator_with_snapshot().
    double lsm_range_scan_cost_per_entry = 6.0;
    /// Estimated selectivity multiplier applied when bitmask tags or custom predicates are active.
    double tag_filter_default_selectivity = 0.50;
    /// Estimated selectivity multiplier applied when LSM metric bounds are active.
    double metric_filter_default_selectivity = 0.25;
};

/**
 * @brief Evaluated cost & eligibility record for one candidate execution strategy.
 */
struct StrategyCostEstimate {
    HybridExecutionStrategy strategy = HybridExecutionStrategy::Auto;
    bool eligible = false;
    double estimated_cost = (std::numeric_limits<double>::infinity)();
    size_t estimated_distance_evals = 0;
    std::string note;
};

/**
 * @brief Complete Cost-Based Optimizer query plan produced by `HybridQueryPlanner::explain()`.
 */
struct HybridQueryPlan {
    HybridExecutionStrategy chosen_strategy = HybridExecutionStrategy::PreFilterExactScan;
    MetricType effective_metric = MetricType::L2Distance;
    uint32_t dimensions = 0;
    size_t total_active_vectors = 0;
    size_t temporal_candidate_count = 0;
    double temporal_selectivity = 1.0;
    double estimated_combined_selectivity = 1.0;
    bool short_circuit_empty = false;
    bool uses_exact_rerank = false;
    bool uses_lsm_metric_filter = false;
    bool uses_rollup_window_filter = false;
    uint32_t planned_ef_search = 0;
    uint32_t planned_ivf_nprobe = 0;
    size_t planned_oversample_k = 0;
    size_t planned_rerank_candidates = 0;
    double chosen_cost = 0.0;
    std::vector<StrategyCostEstimate> candidate_plans;
    std::string rationale;
};

// ============================================================================
// Hybrid Search Results, Execution Trace & Cumulative Telemetry
// ============================================================================

/**
 * @brief Single hybrid time-series + vector search result.
 */
struct HybridSearchResult {
    VectorId vector_id = 0;
    uint64_t series_id = 0;
    Timestamp timestamp = 0;
    uint64_t tag_bits = 0;
    float vector_distance = 0.0f; ///< Canonical metric distance (smaller = closer).
    double hybrid_score = 0.0;    ///< Final ranking score (smaller = better across all modes).
    bool has_metric_value = false;
    double metric_value = 0.0;    ///< Decoded correlated LSM telemetry value at (series_id, timestamp).
    bool has_rollup_value = false;
    double rollup_value = 0.0;    ///< Qualifying RollupBucket aggregate value (e.g. AVG/MAX/RATE).
    size_t storage_slot = 0;      ///< Backing VectorTable slot, HNSW node ID, or IVF Voronoi list_id.
};

/**
 * @brief Detailed per-query execution trace (`EXPLAIN ANALYZE` telemetry).
 */
struct HybridQueryTrace {
    HybridQueryPlan plan{};
    HybridExecutionStrategy actual_strategy = HybridExecutionStrategy::PreFilterExactScan;
    bool fallback_triggered = false;
    bool short_circuited_empty = false;

    size_t temporal_candidates_checked = 0;
    size_t lsm_points_scanned = 0;
    size_t lsm_point_lookups = 0;
    size_t rollup_buckets_evaluated = 0;
    size_t rollup_windows_matched = 0;
    size_t vector_candidates_evaluated = 0;
    size_t distance_computations = 0;
    size_t rerank_evaluations = 0;
    size_t results_returned = 0;
    double candidate_pruning_ratio = 0.0;

    double plan_time_us = 0.0;
    double ts_filter_time_us = 0.0;
    double vector_search_time_us = 0.0;
    double rerank_time_us = 0.0;
    double total_time_us = 0.0;

    bool has_hnsw_trace = false;
    HnswBeamTrace hnsw_trace{};
    bool has_ivf_trace = false;
    IvfPqSearchTrace ivf_trace{};
};

/**
 * @brief Cumulative thread-safe telemetry across all HybridQueryPlanner executions.
 */
struct HybridPlannerStats {
    uint64_t queries_executed = 0;
    uint64_t pre_filter_executions = 0;
    uint64_t filtered_hnsw_executions = 0;
    uint64_t post_filter_hnsw_executions = 0;
    uint64_t filtered_ivf_pq_executions = 0;
    uint64_t ts_driven_join_executions = 0;
    uint64_t short_circuit_empty_executions = 0;
    uint64_t fallback_executions = 0;
    uint64_t total_distance_computations = 0;
    uint64_t total_latency_ns = 0;

    [[nodiscard]] double avg_latency_us() const noexcept {
        return queries_executed == 0
                   ? 0.0
                   : (static_cast<double>(total_latency_ns) / 1000.0) /
                         static_cast<double>(queries_executed);
    }
};

/**
 * @brief Flexible multi-engine wiring descriptor for HybridQueryPlanner.
 *
 * Attach any combination of vector indices/tables and time-series LSM engines.
 * At least one vector source (`hnsw_index`, `ivf_pq_index`, `vector_table`, or
 * `mmap_vector_table`) is required to execute similarity queries.
 */
struct HybridPlannerSources {
    const HnswIndex* hnsw_index = nullptr;
    const IvfPqIndex* ivf_pq_index = nullptr;
    const VectorTable* vector_table = nullptr;
    const MMapVectorTable* mmap_vector_table = nullptr;
    const QueryEngine* query_engine = nullptr;
    const RollupEngine* rollup_engine = nullptr;
};

// ============================================================================
// HybridQueryPlanner — Cost-Based Unified Time-Series & Vector Query Engine
// ============================================================================

/**
 * @brief Production Cost-Based Hybrid Time-Series + Vector Query Planner (Day 21).
 *
 * Optimizes and executes combined temporal-window, series, tag, LSM telemetry,
 * rollup anomaly-window, and high-dimensional vector similarity queries:
 *
 * - **O(log N) Selectivity Estimation**: Queries `TemporalIndex` to measure exact
 *   in-window cardinality before choosing an execution strategy.
 * - **5 Physical Execution Plans**:
 *     1. `PreFilterExactScan`   — 100%-recall SIMD scan on selective windows.
 *     2. `FilteredHnswBeam`     — Predicate-pushed HNSW beam traversal with warm
 *                                 temporal entry seeds and adaptive beam widening.
 *     3. `PostFilterHnsw`       — High-throughput unfiltered HNSW + post-filter for
 *                                 broad windows (with automatic fallback if starved).
 *     4. `FilteredIvfPq`        — Voronoi coarse cell probing + filtered O(M) PQ ADC
 *                                 + optional exact SIMD re-ranking.
 *     5. `TimeSeriesDrivenJoin` — MVCC-pinned LSM QueryEngine / RollupEngine scan +
 *                                 sort-merge temporal join + exact SIMD vector ranking.
 * - **Multi-Signal Score Fusion**: Supports pure distance ranking, exponential
 *   temporal recency decay, metric severity fusion, and Reciprocal Rank Fusion (RRF).
 *
 * Thread safety: Once temporal metadata is built (`rebuild_temporal_index`), `explain()`,
 * `execute()`, and `execute_batch()` are safe for concurrent read threads provided
 * the attached underlying indices are not mutated concurrently.
 */
class HybridQueryPlanner {
public:
    explicit HybridQueryPlanner(
        HybridPlannerSources sources,
        HybridCostModel cost_model = {});
    ~HybridQueryPlanner() = default;

    HybridQueryPlanner(const HybridQueryPlanner&) = delete;
    HybridQueryPlanner& operator=(const HybridQueryPlanner&) = delete;
    HybridQueryPlanner(HybridQueryPlanner&&) = delete;
    HybridQueryPlanner& operator=(HybridQueryPlanner&&) = delete;

    /**
     * @brief Rebuild the secondary TemporalIndex from the attached primary vector source.
     *
     * Automatically invoked on construction; call again after mutating attached
     * vector tables/indices or to bind custom series_id / tag_bits extractors.
     */
    [[nodiscard]] Status rebuild_temporal_index(
        const SeriesMapper& series_mapper = nullptr,
        const TagMapper& tag_mapper = nullptr);

    /// Bind or update series_id and tag_bits metadata for an existing VectorId.
    [[nodiscard]] Status register_vector_metadata(
        VectorId id,
        uint64_t series_id,
        uint64_t tag_bits = 0);

    /// Incrementally insert/update a vector entry in the secondary TemporalIndex.
    void upsert_temporal_entry(const TemporalVectorEntry& entry);

    /// Incrementally remove a vector entry from the secondary TemporalIndex.
    bool remove_temporal_entry(VectorId id);

    /**
     * @brief Run Cost-Based Optimization to produce a HybridQueryPlan without executing.
     */
    [[nodiscard]] Status explain(
        const HybridQuery& query,
        HybridQueryPlan& out_plan) const;

    /**
     * @brief Plan and execute a HybridQuery, returning sorted top-k HybridSearchResults.
     */
    [[nodiscard]] Status execute(
        const HybridQuery& query,
        std::vector<HybridSearchResult>& out_results,
        HybridQueryTrace* out_trace = nullptr) const;

    /**
     * @brief Execute a batch of HybridQueries in parallel across `num_threads` workers.
     */
    [[nodiscard]] Status execute_batch(
        std::span<const HybridQuery> queries,
        std::vector<std::vector<HybridSearchResult>>& out_results,
        size_t num_threads = 1,
        std::vector<HybridQueryTrace>* out_traces = nullptr) const;

    // -- Introspection & Configuration --

    [[nodiscard]] const HybridPlannerSources& sources() const noexcept { return sources_; }
    [[nodiscard]] TemporalIndex& temporal_index() noexcept { return temporal_index_; }
    [[nodiscard]] const TemporalIndex& temporal_index() const noexcept { return temporal_index_; }
    [[nodiscard]] const HybridCostModel& cost_model() const noexcept { return cost_model_; }
    void set_cost_model(const HybridCostModel& model) noexcept { cost_model_ = model; }

    [[nodiscard]] uint32_t vector_dimensions() const noexcept;
    [[nodiscard]] MetricType default_metric() const noexcept;
    [[nodiscard]] bool has_exact_vector_access() const noexcept;

    [[nodiscard]] HybridPlannerStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct AtomicStats {
        std::atomic<uint64_t> queries_executed{0};
        std::atomic<uint64_t> pre_filter_executions{0};
        std::atomic<uint64_t> filtered_hnsw_executions{0};
        std::atomic<uint64_t> post_filter_hnsw_executions{0};
        std::atomic<uint64_t> filtered_ivf_pq_executions{0};
        std::atomic<uint64_t> ts_driven_join_executions{0};
        std::atomic<uint64_t> short_circuit_empty_executions{0};
        std::atomic<uint64_t> fallback_executions{0};
        std::atomic<uint64_t> total_distance_computations{0};
        std::atomic<uint64_t> total_latency_ns{0};
    };

    struct QualifyingRollupWindow {
        uint64_t series_id = 0;
        Timestamp start_ts = 0;
        Timestamp end_ts = 0; // Inclusive normalized end timestamp
        double aggregate_value = 0.0;
    };

    struct ActiveRollupFilterState {
        bool active = false;
        /// Per-series sorted disjoint inclusive windows [start_ts, end_ts].
        std::unordered_map<uint64_t, std::vector<QualifyingRollupWindow>> windows_by_series;
        size_t buckets_evaluated = 0;
        size_t windows_matched = 0;

        [[nodiscard]] bool match(
            uint64_t series_id, Timestamp ts, double& out_rollup_val) const noexcept;
    };

    [[nodiscard]] Status validate_query(const HybridQuery& query) const;
    [[nodiscard]] bool fetch_exact_vector(
        VectorId id,
        uint32_t slot_hint,
        VectorSpan& out_span,
        size_t& out_resolved_slot) const noexcept;
    [[nodiscard]] bool decode_lsm_metric(
        std::string_view raw,
        ValueEncoding encoding,
        const std::function<bool(std::string_view, double&)>& custom_decoder,
        double& out_value) const;
    [[nodiscard]] Status evaluate_rollup_windows(
        const HybridQuery& query,
        ActiveRollupFilterState& out_state) const;

    [[nodiscard]] Status execute_pre_filter_exact(
        const HybridQuery& query,
        const HybridQueryPlan& plan,
        const ReadSnapshot* lsm_snapshot,
        const ActiveRollupFilterState& rollup_state,
        SimdBackend resolved_simd,
        std::vector<HybridSearchResult>& out_candidates,
        HybridQueryTrace& trace) const;

    [[nodiscard]] Status execute_filtered_hnsw(
        const HybridQuery& query,
        const HybridQueryPlan& plan,
        const ReadSnapshot* lsm_snapshot,
        const ActiveRollupFilterState& rollup_state,
        SimdBackend resolved_simd,
        std::vector<HybridSearchResult>& out_candidates,
        HybridQueryTrace& trace) const;

    [[nodiscard]] Status execute_post_filter_hnsw(
        const HybridQuery& query,
        const HybridQueryPlan& plan,
        const ReadSnapshot* lsm_snapshot,
        const ActiveRollupFilterState& rollup_state,
        SimdBackend resolved_simd,
        std::vector<HybridSearchResult>& out_candidates,
        HybridQueryTrace& trace) const;

    [[nodiscard]] Status execute_filtered_ivf_pq(
        const HybridQuery& query,
        const HybridQueryPlan& plan,
        const ReadSnapshot* lsm_snapshot,
        const ActiveRollupFilterState& rollup_state,
        SimdBackend resolved_simd,
        std::vector<HybridSearchResult>& out_candidates,
        HybridQueryTrace& trace) const;

    [[nodiscard]] Status execute_ts_driven_join(
        const HybridQuery& query,
        const HybridQueryPlan& plan,
        const ReadSnapshot& lsm_snapshot,
        const ActiveRollupFilterState& rollup_state,
        SimdBackend resolved_simd,
        std::vector<HybridSearchResult>& out_candidates,
        HybridQueryTrace& trace) const;

    void apply_exact_rerank_if_needed(
        const HybridQuery& query,
        const HybridQueryPlan& plan,
        SimdBackend resolved_simd,
        std::vector<HybridSearchResult>& candidates,
        HybridQueryTrace& trace) const;

    void enrich_and_score_results(
        const HybridQuery& query,
        const HybridQueryPlan& plan,
        const ReadSnapshot* lsm_snapshot,
        std::vector<HybridSearchResult>& candidates,
        HybridQueryTrace& trace) const;

    void record_stats(const HybridQueryTrace& trace) const noexcept;

    HybridPlannerSources sources_{};
    HybridCostModel cost_model_{};
    TemporalIndex temporal_index_{};
    HnswBeamSearcher beam_searcher_{};
    mutable AtomicStats stats_{};
};

// ============================================================================
// Human-Readable EXPLAIN / Trace Formatters & Selectivity Sweep Benchmark
// ============================================================================

/// Format a Cost-Based Optimizer HybridQueryPlan as a readable ASCII EXPLAIN tree.
[[nodiscard]] std::string format_hybrid_plan(const HybridQueryPlan& plan);

/// Format a HybridQueryTrace as a readable ASCII EXPLAIN ANALYZE report.
[[nodiscard]] std::string format_hybrid_trace(const HybridQueryTrace& trace);

struct HybridSelectivityBenchmarkRow {
    double target_selectivity = 0.0;
    double actual_selectivity = 0.0;
    HybridExecutionStrategy auto_strategy = HybridExecutionStrategy::PreFilterExactScan;
    double auto_recall_at_k = 0.0;
    double auto_mean_latency_us = 0.0;
    double auto_avg_dist_evals = 0.0;

    double prefilter_mean_latency_us = 0.0;
    double prefilter_avg_dist_evals = 0.0;

    double filtered_hnsw_recall_at_k = 0.0;
    double filtered_hnsw_mean_latency_us = 0.0;
    double filtered_hnsw_avg_dist_evals = 0.0;

    double postfilter_recall_at_k = 0.0;
    double postfilter_mean_latency_us = 0.0;
    double postfilter_hit_completeness = 0.0; ///< Fraction of requested top-k returned without fallback.
};

struct HybridSelectivityBenchmarkReport {
    size_t base_count = 0;
    size_t query_count = 0;
    size_t k = 0;
    uint32_t dimensions = 0;
    MetricType metric = MetricType::L2Distance;
    std::vector<HybridSelectivityBenchmarkRow> rows;
};

/**
 * @brief Benchmark CBO Auto planning against fixed PreFilter, FilteredHnsw, and PostFilter
 *        strategies across a sweep of temporal window selectivities (e.g. 1% -> 100%).
 */
[[nodiscard]] Status run_hybrid_selectivity_benchmark(
    const HybridQueryPlanner& planner,
    const VectorTable& queries,
    size_t k,
    const std::vector<double>& selectivities,
    HybridSelectivityBenchmarkReport& out_report,
    uint32_t ef_search = 64);

/// Format a HybridSelectivityBenchmarkReport as a clean ASCII comparison table.
[[nodiscard]] std::string format_hybrid_benchmark_report(
    const HybridSelectivityBenchmarkReport& report);

} // namespace vortex
