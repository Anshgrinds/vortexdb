#pragma once

#include "crc32c.hpp"
#include "quantization.hpp"
#include "simd_distance.hpp"
#include "types.hpp"
#include "vector_storage.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace vortex {

// ============================================================================
// Inverted File Index with Product Quantization (IVF-PQ) Constants (Day 18)
// ============================================================================

/// Binary payload magic for standalone serialized CoarseQuantizer ("IVF1").
inline constexpr uint32_t IVF_COARSE_CODEC_MAGIC = 0x31465649u;

/// Binary file magic for persisted IVF-PQ index files ("VTXIVFPQ").
inline constexpr uint64_t IVF_PQ_INDEX_MAGIC = 0x5150465649585456ull;
inline constexpr uint32_t IVF_PQ_FORMAT_VERSION = 1u;

/**
 * @brief Predicate signature for filtered IVF-PQ Voronoi cell probing (Day 21).
 *
 * Returns true iff the candidate vector (VectorId, Timestamp, Voronoi list_id)
 * satisfies the caller's temporal/metadata constraint. Rejected vectors skip
 * PQ ADC table summation entirely.
 */
using IvfPqFilterPredicate = std::function<bool(VectorId, Timestamp, uint32_t)>;

// ============================================================================
// Part 1: Coarse Quantizer — Voronoi Cell Centroid Partitioner (K-Means++)
// ============================================================================

/**
 * @brief Configuration for Voronoi cell coarse quantization via K-Means++.
 *
 * Partitions D-dimensional embedding space into `num_lists` (`nlist`) Voronoi
 * cells represented by centroid vectors. During search, evaluating only the
 * `nprobe` nearest coarse cells prunes 90%+ of the candidate vector space.
 */
struct CoarseQuantizerConfig {
    uint32_t dimensions = 0;
    uint32_t num_lists = 64;               ///< Number of Voronoi cells (nlist).
    MetricType metric = MetricType::L2Distance;
    uint32_t max_kmeans_iterations = 25;   ///< Max Lloyd refinement iterations.
    float convergence_tolerance = 1e-4f;   ///< Early-stop threshold on max centroid shift.
    uint32_t max_training_samples = 65536; ///< Deterministic subsample cap (Algorithm R).
    /// When true (or automatically for CosineSimilarity), unit-normalizes training samples
    /// and centroids onto the unit hypersphere (spherical K-Means).
    bool spherical_kmeans = false;
    uint64_t seed = 0x564F525445584956ull; ///< Deterministic SplitMix64 seed ("VORTEXIV").
    SimdBackend simd_backend = SimdBackend::Auto;
};

/**
 * @brief Diagnostics emitted during CoarseQuantizer K-Means++ training.
 */
struct CoarseQuantizerTrainingStats {
    size_t samples_used = 0;
    uint32_t num_lists = 0;
    uint32_t iterations_run = 0;
    uint32_t empty_clusters_reassigned = 0;
    double avg_quantization_error = 0.0; ///< Mean distance to assigned coarse centroid.
    double imbalance_factor = 0.0;       ///< Faiss balance ratio: nlist * sum(|L_c|^2) / N^2 (>= 1.0).
    double training_time_ms = 0.0;
};

/**
 * @brief Single Voronoi cell match returned by CoarseQuantizer::find_nearest_cells().
 */
struct CoarseCellHit {
    uint32_t list_id = 0;
    float distance = 0.0f; ///< Canonical coarse distance (smaller = closer).
};

/**
 * @brief Voronoi cell centroid partitioner trained via deterministic K-Means++.
 *
 * Supports Euclidean L2, spherical Cosine, and Inner Product coarse partitioning,
 * SIMD-accelerated cell assignment, top-`nprobe` cell routing, and CRC32-C
 * binary serialization.
 */
class CoarseQuantizer {
public:
    CoarseQuantizer() noexcept = default;

    /// Validate configuration and initialize an untrained CoarseQuantizer.
    [[nodiscard]] static Status create(
        const CoarseQuantizerConfig& config,
        CoarseQuantizer& out);

    /// Train `num_lists` Voronoi centroids from an in-memory VectorTable.
    [[nodiscard]] Status train(
        const VectorTable& table,
        CoarseQuantizerTrainingStats* out_stats = nullptr);

    /// Train `num_lists` Voronoi centroids directly over a zero-copy MMapVectorTable.
    [[nodiscard]] Status train(
        const MMapVectorTable& table,
        CoarseQuantizerTrainingStats* out_stats = nullptr);

    /// Train `num_lists` Voronoi centroids from a contiguous FP32 matrix [vector_count x D].
    [[nodiscard]] Status train(
        std::span<const float> flat_vectors,
        size_t vector_count,
        CoarseQuantizerTrainingStats* out_stats = nullptr);

    /// Assign a single vector to its nearest Voronoi cell centroid.
    [[nodiscard]] Status assign(
        VectorSpan vec,
        uint32_t& out_list_id,
        float* out_distance = nullptr,
        SimdBackend backend = SimdBackend::Auto) const;

    /// Batch-assign every row of a VectorTable to its nearest Voronoi cell.
    [[nodiscard]] Status assign_batch(
        const VectorTable& table,
        std::vector<uint32_t>& out_list_ids,
        SimdBackend backend = SimdBackend::Auto) const;

    /// Batch-assign every row of an MMapVectorTable to its nearest Voronoi cell.
    [[nodiscard]] Status assign_batch(
        const MMapVectorTable& table,
        std::vector<uint32_t>& out_list_ids,
        SimdBackend backend = SimdBackend::Auto) const;

    /// Find the `nprobe` closest Voronoi cells to `query` in ascending distance order.
    [[nodiscard]] Status find_nearest_cells(
        VectorSpan query,
        uint32_t nprobe,
        std::vector<CoarseCellHit>& out_cells,
        SimdBackend backend = SimdBackend::Auto) const;

    /// Find the `nprobe` closest Voronoi cells using an explicit metric override.
    [[nodiscard]] Status find_nearest_cells(
        VectorSpan query,
        uint32_t nprobe,
        MetricType metric,
        std::vector<CoarseCellHit>& out_cells,
        SimdBackend backend = SimdBackend::Auto) const;

    [[nodiscard]] bool is_trained() const noexcept { return trained_; }
    [[nodiscard]] const CoarseQuantizerConfig& config() const noexcept { return config_; }
    [[nodiscard]] uint32_t dimensions() const noexcept { return config_.dimensions; }
    [[nodiscard]] uint32_t num_lists() const noexcept { return config_.num_lists; }
    [[nodiscard]] MetricType metric() const noexcept { return config_.metric; }

    /// Read-only view of coarse centroid `list_id` (length `dimensions()`).
    [[nodiscard]] std::span<const float> centroid(uint32_t list_id) const noexcept;
    [[nodiscard]] std::span<const float> raw_centroids() const noexcept { return centroids_; }
    [[nodiscard]] float centroid_norm_squared(uint32_t list_id) const noexcept;
    [[nodiscard]] size_t centroids_bytes() const noexcept {
        return centroids_.size() * sizeof(float);
    }

    /// Serialize trained coarse centroids and config into CRC32-C protected bytes.
    [[nodiscard]] Status serialize(std::vector<uint8_t>& out) const;

    /// Deserialize and validate a CoarseQuantizer from serialized bytes.
    [[nodiscard]] static Status deserialize(
        std::span<const uint8_t> bytes,
        CoarseQuantizer& out);

private:
    static Status validate_config(const CoarseQuantizerConfig& config);
    void recompute_centroid_norms();
    uint32_t assign_fp32_buffer(
        const float* vec,
        MetricType metric,
        SimdBackend resolved,
        float* out_distance = nullptr) const noexcept;

    CoarseQuantizerConfig config_{};
    bool trained_ = false;
    /// Flattened [num_lists x dimensions] coarse centroid matrix.
    std::vector<float> centroids_;
    /// Precomputed [num_lists] squared L2 norms of coarse centroids.
    std::vector<float> centroid_norm_sq_;
};

// ============================================================================
// Part 2: Inverted File Index with Product Quantization (IVF-PQ)
// ============================================================================

/**
 * @brief Configuration for VortexDB's Inverted File + Product Quantization index.
 *
 * Two-level approximate nearest neighbor architecture:
 *   1. Coarse level (`CoarseQuantizer`): partitions vectors into `num_lists` Voronoi cells.
 *   2. Fine level (`ProductQuantizer`): compresses per-cell residuals (`x - c_l`) or raw
 *      vectors into compact 4-bit or 8-bit PQ codes stored contiguously per inverted list.
 */
struct IvfPqConfig {
    uint32_t dimensions = 0;
    uint32_t num_lists = 64;                ///< Number of Voronoi cells (nlist).
    uint32_t num_subspaces = 8;             ///< PQ subspaces (M); must divide dimensions.
    uint32_t bits_per_code = 8;             ///< PQ bits per subspace: 8 (Ks=256) or 4 (Ks=16).
    MetricType metric = MetricType::L2Distance;
    /// Encode residual vectors (x - c_l) instead of raw vectors x for lower quantization error.
    bool by_residual = true;
    uint32_t default_nprobe = 8;            ///< Default number of Voronoi cells probed at query time.
    uint32_t coarse_kmeans_iterations = 25; ///< Max Lloyd iterations for coarse centroids.
    uint32_t pq_kmeans_iterations = 25;     ///< Max Lloyd iterations for PQ subspace codebooks.
    float convergence_tolerance = 1e-4f;    ///< Early-stop tolerance for both K-Means stages.
    uint32_t max_training_samples = 65536;  ///< Deterministic training sample cap.
    uint64_t seed = 0x564F525445584950ull;  ///< Deterministic SplitMix64 seed ("VORTEXIP").
    SimdBackend simd_backend = SimdBackend::Auto;
};

/**
 * @brief Combined training telemetry for CoarseQuantizer + residual ProductQuantizer.
 */
struct IvfPqTrainingStats {
    CoarseQuantizerTrainingStats coarse{};
    ProductQuantizerTrainingStats pq{};
    double total_training_time_ms = 0.0;
};

/**
 * @brief Per-query search tuning parameters for IvfPqIndex::search().
 */
struct IvfPqSearchParams {
    /// Number of closest Voronoi cells to scan (0 => use config().default_nprobe).
    uint32_t nprobe = 0;
    /// Optional SIMD backend override (Auto => inherit index config backend).
    SimdBackend simd_backend = SimdBackend::Auto;
    /// When true, evaluate distances using `metric` instead of the index's configured metric.
    bool override_metric = false;
    MetricType metric = MetricType::L2Distance;
};

/**
 * @brief Per-query execution trace verifying coarse pruning ratio and latency breakdown.
 */
struct IvfPqSearchTrace {
    uint32_t lists_probed = 0;
    uint32_t total_lists = 0;
    size_t candidates_evaluated = 0;
    size_t total_indexed_vectors = 0;
    /// Fraction of the indexed vector space pruned by the coarse quantizer:
    ///   1.0 - (candidates_evaluated / total_indexed_vectors).
    double pruned_fraction = 0.0;
    double coarse_time_us = 0.0;
    double scan_time_us = 0.0;
};

/**
 * @brief Structural balance and compression telemetry for an IvfPqIndex.
 */
struct IvfPqStats {
    size_t vector_count = 0;
    uint32_t dimensions = 0;
    uint32_t num_lists = 0;
    uint32_t non_empty_lists = 0;
    size_t min_list_size = 0;
    size_t max_list_size = 0;
    double avg_list_size = 0.0;
    double imbalance_factor = 0.0;         ///< nlist * sum(|L_c|^2) / N^2 (1.0 = uniform).
    size_t code_bytes_per_vector = 0;
    size_t raw_fp32_bytes = 0;
    size_t compressed_codes_bytes = 0;
    size_t metadata_bytes = 0;             ///< Coarse centroids + PQ codebook bytes.
    size_t total_compressed_bytes = 0;
    double compression_ratio = 0.0;        ///< raw_fp32_bytes / compressed_codes_bytes.
    double effective_compression_ratio = 0.0;
    double ram_savings_ratio = 0.0;
};

/**
 * @brief Production Inverted File Index with Residual Product Quantization (IVF-PQ).
 *
 * Features:
 * - Deterministic K-Means++ Voronoi partitioning (`CoarseQuantizer`).
 * - Residual (`x - c_l`) or raw Product Quantization (`ProductQuantizer`, 4-bit & 8-bit).
 * - Contiguous cache-friendly per-cell inverted lists with O(1) swap-and-pop removal.
 * - Zero-decode O(M) Asymmetric Distance Computation (ADC) across L2, DotProduct, and Cosine.
 * - Optional two-stage exact SIMD re-ranking against `VectorTable` or zero-copy `MMapVectorTable`.
 * - Atomic, endian-safe, CRC32-C checksummed binary persistence (`.vtxivfpq`).
 *
 * Note: In returned `VectorSearchResult`, `slot` carries the Voronoi cell `list_id`
 * from which the candidate was retrieved.
 */
class IvfPqIndex {
public:
    IvfPqIndex() noexcept = default;

    /// Validate configuration and create an untrained IvfPqIndex.
    [[nodiscard]] static Status create(
        const IvfPqConfig& config,
        IvfPqIndex& out);

    /// Train coarse centroids + PQ codebook and index all rows of a VectorTable in one call.
    [[nodiscard]] static Status build_from(
        const VectorTable& table,
        const IvfPqConfig& config,
        IvfPqIndex& out,
        IvfPqTrainingStats* out_stats = nullptr);

    /// Train coarse centroids + PQ codebook and index all rows of a zero-copy MMapVectorTable.
    [[nodiscard]] static Status build_from(
        const MMapVectorTable& table,
        const IvfPqConfig& config,
        IvfPqIndex& out,
        IvfPqTrainingStats* out_stats = nullptr);

    /// Train CoarseQuantizer and (residual) ProductQuantizer from a VectorTable.
    [[nodiscard]] Status train(
        const VectorTable& table,
        IvfPqTrainingStats* out_stats = nullptr);

    /// Train CoarseQuantizer and (residual) ProductQuantizer from an MMapVectorTable.
    [[nodiscard]] Status train(
        const MMapVectorTable& table,
        IvfPqTrainingStats* out_stats = nullptr);

    /// Train CoarseQuantizer and (residual) ProductQuantizer from flat FP32 vectors [N x D].
    [[nodiscard]] Status train(
        std::span<const float> flat_vectors,
        size_t vector_count,
        IvfPqTrainingStats* out_stats = nullptr);

    /// Assign a vector to its nearest Voronoi cell, quantize (residual) via PQ, and insert.
    [[nodiscard]] Status add(
        VectorId id,
        VectorSpan vec,
        Timestamp timestamp = 0,
        uint32_t* out_list_id = nullptr);

    /// Batch-insert all rows from an in-memory VectorTable.
    [[nodiscard]] Status add_batch(const VectorTable& table);

    /// Batch-insert all rows from a zero-copy MMapVectorTable.
    [[nodiscard]] Status add_batch(const MMapVectorTable& table);

    /// O(1) swap-and-pop removal of a vector by VectorId.
    [[nodiscard]] Status remove(VectorId id);

    /// Update an existing vector (re-assigning Voronoi cell & PQ code atomically).
    [[nodiscard]] Status update(VectorId id, VectorSpan vec, Timestamp timestamp = 0);

    /// Clear all indexed vectors while retaining trained coarse centroids & PQ codebook.
    void clear_vectors() noexcept;

    [[nodiscard]] bool contains(VectorId id) const noexcept;
    [[nodiscard]] Status find_list(VectorId id, uint32_t& out_list_id) const noexcept;
    [[nodiscard]] Status timestamp_by_id(VectorId id, Timestamp& out_timestamp) const noexcept;

    /// Reconstruct approximate FP32 vector (`c_l + PQ(r)` if residual, else `PQ(x)`).
    [[nodiscard]] Status reconstruct_by_id(VectorId id, std::span<float> out) const;

    /// Approximate top-k search probing the `nprobe` closest Voronoi cells via O(M) PQ ADC.
    [[nodiscard]] Status search(
        VectorSpan query,
        size_t k,
        std::vector<VectorSearchResult>& out_results,
        const IvfPqSearchParams& params = {},
        IvfPqSearchTrace* out_trace = nullptr) const;

    /// Predicate-filtered top-k search probing `nprobe` Voronoi cells and evaluating PQ ADC
    /// only for candidates passing `predicate(VectorId, Timestamp, list_id)`.
    [[nodiscard]] Status search_filtered(
        VectorSpan query,
        size_t k,
        const IvfPqFilterPredicate& predicate,
        std::vector<VectorSearchResult>& out_results,
        const IvfPqSearchParams& params = {},
        IvfPqSearchTrace* out_trace = nullptr) const;

    /// Two-stage IVF-PQ shortlist (`k * oversample_factor`) + exact SIMD re-ranking (VectorTable).
    [[nodiscard]] Status search_and_rerank(
        VectorSpan query,
        size_t k,
        size_t oversample_factor,
        const VectorTable& exact_table,
        std::vector<VectorSearchResult>& out_results,
        const IvfPqSearchParams& params = {},
        IvfPqSearchTrace* out_trace = nullptr) const;

    /// Two-stage IVF-PQ shortlist (`k * oversample_factor`) + exact SIMD re-ranking (MMapVectorTable).
    [[nodiscard]] Status search_and_rerank(
        VectorSpan query,
        size_t k,
        size_t oversample_factor,
        const MMapVectorTable& exact_table,
        std::vector<VectorSearchResult>& out_results,
        const IvfPqSearchParams& params = {},
        IvfPqSearchTrace* out_trace = nullptr) const;

    [[nodiscard]] bool is_trained() const noexcept { return trained_; }
    [[nodiscard]] const IvfPqConfig& config() const noexcept { return config_; }
    [[nodiscard]] const CoarseQuantizer& coarse_quantizer() const noexcept { return coarse_; }
    [[nodiscard]] const ProductQuantizer& product_quantizer() const noexcept { return pq_; }
    [[nodiscard]] uint32_t dimensions() const noexcept { return config_.dimensions; }
    [[nodiscard]] uint32_t num_lists() const noexcept { return config_.num_lists; }
    [[nodiscard]] size_t count() const noexcept { return total_vectors_; }
    [[nodiscard]] bool empty() const noexcept { return total_vectors_ == 0; }
    [[nodiscard]] size_t list_size(uint32_t list_id) const noexcept;
    [[nodiscard]] std::span<const VectorId> list_ids(uint32_t list_id) const noexcept;
    [[nodiscard]] std::span<const Timestamp> list_timestamps(uint32_t list_id) const noexcept;
    [[nodiscard]] IvfPqStats stats() const noexcept;

    /// Atomically persist trained coarse centroids, PQ codebook, and inverted lists (.vtxivfpq).
    [[nodiscard]] Status save(const std::filesystem::path& path) const;

    /// Load and CRC32-C verify a persisted .vtxivfpq file.
    [[nodiscard]] static Status load(
        const std::filesystem::path& path,
        IvfPqIndex& out,
        bool verify_checksum = true);

private:
    struct InvertedList {
        std::vector<uint8_t> codes;       ///< Contiguous [size * code_size] PQ codes.
        std::vector<VectorId> ids;        ///< Parallel VectorIds.
        std::vector<Timestamp> timestamps;///< Parallel Timestamps.
    };

    struct VectorLocation {
        uint32_t list_id = 0;
        uint32_t offset = 0;
    };

    static Status validate_config(const IvfPqConfig& config);

    Status search_impl(
        VectorSpan query,
        size_t k,
        const IvfPqFilterPredicate* predicate,
        std::vector<VectorSearchResult>& out_results,
        const IvfPqSearchParams& params,
        IvfPqSearchTrace* out_trace) const;

    IvfPqConfig config_{};
    bool trained_ = false;
    CoarseQuantizer coarse_;
    ProductQuantizer pq_;
    std::vector<InvertedList> lists_;
    std::unordered_map<VectorId, VectorLocation> id_to_location_;
    size_t total_vectors_ = 0;
};

} // namespace vortex
