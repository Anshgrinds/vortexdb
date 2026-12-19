#pragma once

#include "hnsw.hpp"
#include "simd_distance.hpp"
#include "types.hpp"
#include "vector_storage.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vortex {

// ============================================================================
// Day 20: HNSW Greedy Beam Search Engine, Filtered Routing & Benchmarks
// ============================================================================

/**
 * @brief Predicate signature for filtered HNSW beam traversal (Day 21 ready).
 *
 * Returns true iff the candidate vector (external VectorId, Timestamp, internal
 * HNSW node slot) satisfies the caller's metadata/temporal constraint.
 * Non-matching nodes remain navigable traversal bridges so graph connectivity
 * is never broken under tight filter selectivity.
 */
using HnswFilterPredicate = std::function<bool(VectorId, Timestamp, uint32_t)>;

/**
 * @brief Built-in inclusive timestamp window filter [min_timestamp, max_timestamp].
 */
struct TimestampRangeFilter {
    Timestamp min_timestamp = 0;
    Timestamp max_timestamp = (std::numeric_limits<Timestamp>::max)();

    [[nodiscard]] bool operator()(VectorId, Timestamp ts, uint32_t) const noexcept {
        return ts >= min_timestamp && ts <= max_timestamp;
    }
};

/**
 * @brief Per-layer routing record captured during multi-layer greedy descent
 *        and Layer-0 dynamic beam search.
 */
struct HnswLayerRouteStep {
    int32_t level = 0;
    uint32_t entry_node = HNSW_INVALID_NODE;
    uint32_t exit_node = HNSW_INVALID_NODE;
    float entry_distance = 0.0f;
    float exit_distance = 0.0f;
    uint32_t hops = 0;
    size_t nodes_visited = 0;
    size_t distance_computations = 0;
};

/**
 * @brief Rich per-query beam search telemetry with layer-by-layer trace.
 */
struct HnswBeamTrace {
    int32_t entry_level = -1;
    uint32_t initial_entry_node = HNSW_INVALID_NODE;
    uint32_t layer0_entry_node = HNSW_INVALID_NODE;
    uint32_t effective_ef_used = 0;
    uint32_t hops_upper_layers = 0;
    uint32_t hops_layer0 = 0;
    size_t nodes_visited = 0;
    size_t distance_computations = 0;
    size_t prefetch_hints_issued = 0;
    size_t predicate_evaluated = 0;
    size_t predicate_passed = 0;
    bool stopped_by_patience = false;
    bool stopped_by_budget = false;
    bool expanded_beam_for_filter = false;
    double upper_descent_time_us = 0.0;
    double layer0_beam_time_us = 0.0;
    double total_time_us = 0.0;
    std::vector<HnswLayerRouteStep> layer_steps;
};

/**
 * @brief Fine-grained configuration for HnswBeamSearcher query execution.
 */
struct HnswBeamSearchOptions {
    /// Dynamic beam width on base layer 0 (0 => index.config().default_ef_search; clamped >= k).
    uint32_t ef_search = 0;
    /// Beam width on upper layers [max_level .. 1] (1 => canonical greedy 1-beam descent;
    /// > 1 => multi-beam upper routing for escaping local minima on clustered manifolds).
    uint32_t ef_upper = 1;
    /// Enable L1/L2 software prefetching of upcoming neighbor vectors during beam expansion.
    bool enable_prefetch = true;
    /// Optional SIMD backend override (Auto => inherit index backend).
    SimdBackend simd_backend = SimdBackend::Auto;
    /// Include soft-deleted nodes in returned results (default false).
    bool include_deleted = false;

    // -- Adaptive Early Termination & Latency SLO Controls --

    /// Stop Layer-0 beam expansion after this many consecutive hops fail to improve
    /// the top-k candidate set by at least `min_improvement_ratio` (0 => disabled).
    uint32_t patience_hops = 0;
    /// Relative distance improvement threshold required to reset the patience counter.
    float min_improvement_ratio = 1e-4f;
    /// Hard ceiling on total distance evaluations per query (0 => unlimited).
    size_t max_distance_computations = 0;

    // -- Filtered Search Beam Widening Controls --

    /// Maximum widened Layer-0 beam width when predicate selectivity leaves fewer than k hits
    /// (0 => auto up to 8 * effective_ef, capped at active_count).
    uint32_t max_filter_ef_expansion = 0;

    // -- Multi-Entry-Point Routing --

    /// Optional explicit internal node IDs to seed upper/Layer-0 routing alongside global entry_point.
    std::vector<uint32_t> custom_entry_points;
};

/**
 * @brief Summary telemetry for parallel multi-query batch execution.
 */
struct HnswBatchSearchStats {
    size_t query_count = 0;
    size_t threads_used = 1;
    double total_wall_time_ms = 0.0;
    double qps = 0.0;
    double mean_latency_us = 0.0;
    double p50_latency_us = 0.0;
    double p95_latency_us = 0.0;
    double p99_latency_us = 0.0;
    double avg_hops_upper = 0.0;
    double avg_hops_layer0 = 0.0;
    double avg_nodes_visited = 0.0;
    double avg_distance_computations = 0.0;
};

// ============================================================================
// HnswBeamSearcher — High-Performance Multi-Layer Greedy Beam Query Router
// ============================================================================

/**
 * @brief Production multi-layer HNSW Greedy Beam Search engine (Day 20).
 *
 * Extends Day 19's `HnswIndex` graph with:
 * - Instrumented top-down multi-layer entry-point routing (`ef_upper = 1` greedy
 *   descent or `ef_upper > 1` multi-beam upper routing + optional custom seeds).
 * - L1/L2 software-prefetched Layer-0 dynamic beam expansion using a pooled,
 *   generation-stamped visited tracker (zero per-query heap allocations after warmup).
 * - Adaptive convergence early-stopping (`patience_hops`) & hard evaluation budgets
 *   (`max_distance_computations`) for predictable p99 latency SLOs.
 * - Predicate-filtered beam search (`search_filtered`) with automatic adaptive beam
 *   widening under selective metadata/timestamp constraints.
 * - Radius / distance-threshold range search (`search_radius`).
 * - Two-stage FP32 exact re-ranking (`search_and_rerank`) over `VectorTable` or
 *   zero-copy `MMapVectorTable` for compact FP16 HNSW graphs.
 * - Lock-free parallel multi-query `search_batch` execution with percentile telemetry.
 *
 * Thread safety: All search methods are safe to invoke concurrently across threads
 * on a shared `HnswBeamSearcher` as long as the underlying `HnswIndex` is not mutated.
 */
class HnswBeamSearcher {
public:
    HnswBeamSearcher();
    ~HnswBeamSearcher() noexcept;

    HnswBeamSearcher(const HnswBeamSearcher&) = delete;
    HnswBeamSearcher& operator=(const HnswBeamSearcher&) = delete;

    HnswBeamSearcher(HnswBeamSearcher&& other) noexcept;
    HnswBeamSearcher& operator=(HnswBeamSearcher&& other) noexcept;

    /// Top-k multi-layer greedy descent + Layer-0 dynamic beam search.
    [[nodiscard]] Status search(
        const HnswIndex& index,
        VectorSpan query,
        size_t k,
        std::vector<VectorSearchResult>& out_results,
        const HnswBeamSearchOptions& options = {},
        HnswBeamTrace* out_trace = nullptr) const;

    /// Predicate-filtered top-k beam search with bridge traversal & adaptive beam widening.
    [[nodiscard]] Status search_filtered(
        const HnswIndex& index,
        VectorSpan query,
        size_t k,
        const HnswFilterPredicate& predicate,
        std::vector<VectorSearchResult>& out_results,
        const HnswBeamSearchOptions& options = {},
        HnswBeamTrace* out_trace = nullptr) const;

    /// Radius / range beam search returning all reachable active neighbors with distance <= max_radius.
    [[nodiscard]] Status search_radius(
        const HnswIndex& index,
        VectorSpan query,
        float max_radius,
        std::vector<VectorSearchResult>& out_results,
        const HnswBeamSearchOptions& options = {},
        size_t max_results = 0,
        HnswBeamTrace* out_trace = nullptr) const;

    /// Two-stage beam search + exact SIMD re-ranking over an in-memory VectorTable (e.g. FP16 graph -> FP32 exact).
    [[nodiscard]] Status search_and_rerank(
        const HnswIndex& index,
        const VectorTable& exact_vectors,
        VectorSpan query,
        size_t k,
        size_t rerank_candidates,
        std::vector<VectorSearchResult>& out_results,
        const HnswBeamSearchOptions& options = {},
        HnswBeamTrace* out_trace = nullptr) const;

    /// Two-stage beam search + exact SIMD re-ranking over a zero-copy MMapVectorTable.
    [[nodiscard]] Status search_and_rerank(
        const HnswIndex& index,
        const MMapVectorTable& exact_vectors,
        VectorSpan query,
        size_t k,
        size_t rerank_candidates,
        std::vector<VectorSearchResult>& out_results,
        const HnswBeamSearchOptions& options = {},
        HnswBeamTrace* out_trace = nullptr) const;

    /// Parallel multi-query batch execution over a VectorTable of queries with latency percentiles & QPS.
    [[nodiscard]] Status search_batch(
        const HnswIndex& index,
        const VectorTable& queries,
        size_t k,
        std::vector<std::vector<VectorSearchResult>>& out_results,
        const HnswBeamSearchOptions& options = {},
        size_t num_threads = 1,
        HnswBatchSearchStats* out_stats = nullptr) const;

private:
    class VisitedPool;

    Status execute_search_impl(
        const HnswIndex& index,
        VectorSpan query,
        size_t k,
        const HnswFilterPredicate* predicate,
        std::vector<VectorSearchResult>& out_results,
        const HnswBeamSearchOptions& options,
        HnswBeamTrace* out_trace) const;

    mutable std::unique_ptr<VisitedPool> visited_pool_;
};

// ============================================================================
// Standard ANN Benchmark Dataset Formats (.fvecs / .ivecs SIFT & GloVe Text)
// ============================================================================

/**
 * @brief Load a standard TexMex `.fvecs` binary file (used by SIFT1M / SIFT10K / GIST1M).
 *
 * Record format: repeated `[int32_t dim (LE)][float32 * dim (LE)]`.
 * VectorIds are assigned 0-based row indices [0, count) to match `.ivecs` ground truth.
 */
[[nodiscard]] Status load_fvecs(
    const std::filesystem::path& path,
    VectorTable& out_table,
    size_t max_vectors = 0,
    VectorPrecision target_precision = VectorPrecision::FP32);

/**
 * @brief Persist a VectorTable into standard TexMex `.fvecs` binary format.
 */
[[nodiscard]] Status save_fvecs(
    const std::filesystem::path& path,
    const VectorTable& table);

/**
 * @brief Load a standard TexMex `.ivecs` ground-truth nearest-neighbor ID file.
 *
 * Record format: repeated `[int32_t k (LE)][int32_t * k (LE)]`.
 */
[[nodiscard]] Status load_ivecs(
    const std::filesystem::path& path,
    std::vector<std::vector<VectorId>>& out_ground_truth,
    size_t max_queries = 0);

/**
 * @brief Persist ground-truth VectorId lists into standard TexMex `.ivecs` binary format.
 */
[[nodiscard]] Status save_ivecs(
    const std::filesystem::path& path,
    const std::vector<std::vector<VectorId>>& ground_truth);

/**
 * @brief Load a standard Stanford NLP GloVe text embedding file (`token f1 f2 ... fD`).
 *
 * Optionally L2-normalizes each embedding to unit length for angular/Cosine retrieval.
 */
[[nodiscard]] Status load_glove_txt(
    const std::filesystem::path& path,
    VectorTable& out_table,
    std::vector<std::string>* out_tokens = nullptr,
    size_t max_vectors = 0,
    bool unit_normalize = true,
    VectorPrecision target_precision = VectorPrecision::FP32);

/**
 * @brief Persist a VectorTable into Stanford NLP GloVe text format (`token f1 ... fD`).
 */
[[nodiscard]] Status save_glove_txt(
    const std::filesystem::path& path,
    const VectorTable& table,
    const std::vector<std::string>* tokens = nullptr);

// ============================================================================
// Realistic Deterministic SIFT-128 & GloVe-100 Benchmark Manifold Generators
// ============================================================================

/**
 * @brief Specification for a SIFT-like local visual descriptor manifold (128-D L2).
 *
 * Models TexMex SIFT descriptors: 128-D non-negative orientation histograms clustered
 * around visual words with Zipfian cluster weights, sparse peaked coordinates in [0, 255],
 * and held-out noisy query descriptors.
 */
struct SiftDatasetSpec {
    uint32_t dimensions = 128;
    size_t num_base = 2000;
    size_t num_queries = 60;
    size_t num_clusters = 40;
    float intra_cluster_std = 14.0f;
    float query_noise_std = 16.0f;
    uint64_t seed = 0x53494654313238ull; ///< "SIFT128"
};

/**
 * @brief Specification for a GloVe-like angular word-embedding manifold (100-D Cosine).
 *
 * Models Stanford GloVe embeddings on the unit hypersphere: Zipfian semantic topic
 * clusters, power-law singular value decay across dimensions, and compositional
 * semantic query vectors.
 */
struct GloveDatasetSpec {
    uint32_t dimensions = 100;
    size_t num_base = 2000;
    size_t num_queries = 60;
    size_t num_topics = 48;
    float intra_topic_std = 0.22f;
    float query_noise_std = 0.24f;
    float spectrum_decay = 0.45f;
    bool unit_normalize = true;
    uint64_t seed = 0x474C4F5645313030ull; ///< "GLOVE100"
};

/// Generate deterministic SIFT-like base & held-out query VectorTables (0-based VectorIds).
[[nodiscard]] Status generate_sift_like_dataset(
    const SiftDatasetSpec& spec,
    VectorTable& out_base,
    VectorTable& out_queries);

/// Generate deterministic GloVe-like base & held-out query VectorTables (0-based VectorIds).
[[nodiscard]] Status generate_glove_like_dataset(
    const GloveDatasetSpec& spec,
    VectorTable& out_base,
    VectorTable& out_queries);

// ============================================================================
// Recall@k Evaluation & efSearch Pareto Benchmark Suite
// ============================================================================

struct GroundTruthRow {
    std::vector<VectorId> ids;
    std::vector<float> distances;
};

struct HnswRecallSweepPoint {
    uint32_t ef_search = 0;
    size_t k = 0;
    double recall_at_1 = 0.0;
    double recall_at_k = 0.0;
    double mean_distance_ratio = 1.0;
    double qps = 0.0;
    double mean_latency_us = 0.0;
    double p50_latency_us = 0.0;
    double p95_latency_us = 0.0;
    double p99_latency_us = 0.0;
    double avg_hops_upper = 0.0;
    double avg_hops_layer0 = 0.0;
    double avg_nodes_visited = 0.0;
    double avg_distance_computations = 0.0;
    double eval_pruning_speedup = 1.0; ///< base_size / avg_distance_computations
};

struct HnswBenchmarkReport {
    std::string dataset_name;
    MetricType metric = MetricType::L2Distance;
    uint32_t dimensions = 0;
    size_t base_count = 0;
    size_t query_count = 0;
    size_t k = 0;
    uint32_t max_m = 0;
    uint32_t ef_construction = 0;
    double build_time_ms = 0.0;
    std::vector<HnswRecallSweepPoint> points;
};

/// Compute exact brute-force SIMD ground truth (IDs + distances) for every query row.
[[nodiscard]] Status compute_exact_ground_truth(
    const VectorTable& base_table,
    const VectorTable& queries,
    size_t k,
    MetricType metric,
    std::vector<GroundTruthRow>& out_truth,
    SimdBackend backend = SimdBackend::Auto);

/// Compute exact Recall@k in [0.0, 1.0] (tie-aware when ground-truth distances are provided).
[[nodiscard]] double evaluate_recall_at_k(
    const GroundTruthRow& truth,
    const std::vector<VectorSearchResult>& approx,
    size_t k,
    float distance_tie_eps = 1e-5f) noexcept;

/// Compute exact Recall@k directly against a plain `.ivecs` ground-truth ID list.
[[nodiscard]] double evaluate_recall_at_k_ids(
    const std::vector<VectorId>& truth_ids,
    const std::vector<VectorSearchResult>& approx,
    size_t k) noexcept;

/// Compute mean approximation distance ratio (approx_dist / exact_dist, ideal == 1.0).
[[nodiscard]] double evaluate_distance_ratio(
    const GroundTruthRow& truth,
    const std::vector<VectorSearchResult>& approx,
    size_t k,
    MetricType metric) noexcept;

/// Run a multi-efSearch Recall@k / QPS / latency-percentile Pareto sweep.
[[nodiscard]] Status run_hnsw_recall_benchmark(
    const HnswBeamSearcher& searcher,
    const HnswIndex& index,
    const VectorTable& queries,
    const std::vector<GroundTruthRow>& ground_truth,
    size_t k,
    const std::vector<uint32_t>& ef_values,
    const std::string& dataset_name,
    HnswBenchmarkReport& out_report,
    const HnswBeamSearchOptions& base_options = {},
    size_t num_threads = 1);

/// Format an HnswBenchmarkReport as a clean human-readable ASCII summary table.
[[nodiscard]] std::string format_hnsw_benchmark_report(const HnswBenchmarkReport& report);

} // namespace vortex
