#pragma once

#include "crc32c.hpp"
#include "simd_distance.hpp"
#include "types.hpp"
#include "vector_storage.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace vortex {

// ============================================================================
// Vector Quantization Constants & Shared Telemetry (Day 17)
// ============================================================================

/// Binary file magic for persisted SQ8 quantized tables ("VTXSQ801").
inline constexpr uint64_t SQ8_TABLE_MAGIC = 0x3130385153585456ull;
inline constexpr uint32_t SQ8_FORMAT_VERSION = 1u;

/// Binary file magic for persisted PQ quantized tables ("VTXPQ001").
inline constexpr uint64_t PQ_TABLE_MAGIC = 0x3130305150585456ull;
inline constexpr uint32_t PQ_FORMAT_VERSION = 1u;

/// Binary payload magic for standalone serialized SQ8 / PQ quantizer state.
inline constexpr uint32_t SQ8_CODEC_MAGIC = 0x53513831u; // "SQ81"
inline constexpr uint32_t PQ_CODEC_MAGIC = 0x50513031u;  // "PQ01"

/**
 * @brief Memory compression and footprint telemetry for quantized vector tables.
 */
struct QuantizationStats {
    size_t vector_count = 0;
    uint32_t dimensions = 0;
    size_t code_bytes_per_vector = 0;     ///< Compressed byte width of a single vector code.
    size_t raw_fp32_bytes = 0;            ///< Uncompressed FP32 baseline (vector_count * dims * 4).
    size_t compressed_codes_bytes = 0;    ///< Dense code buffer bytes (vector_count * code_bytes).
    size_t metadata_bytes = 0;            ///< Quantizer parameters (scales/offsets or PQ centroids).
    size_t total_compressed_bytes = 0;    ///< compressed_codes_bytes + metadata_bytes.
    double compression_ratio = 0.0;       ///< raw_fp32_bytes / compressed_codes_bytes.
    double effective_compression_ratio = 0.0; ///< raw_fp32_bytes / total_compressed_bytes.
    double ram_savings_ratio = 0.0;       ///< 1.0 - (compressed_codes_bytes / raw_fp32_bytes).
};

// ============================================================================
// Part 1: 8-Bit Scalar Quantization (SQ8)
// ============================================================================

/**
 * @brief Scaling strategy for 8-bit scalar quantization (FP32 -> uint8_t).
 */
enum class ScalarQuantizationMode : uint8_t {
    /// Symmetric zero-centered scaling: [-M, +M] -> [1, 255] with code 128 == exact 0.0f.
    /// Ideal for zero-centered embeddings, inner product, and cosine similarity.
    Symmetric = 0,

    /// Asymmetric affine min-max scaling: [min, max] -> [0, 255].
    /// Maximizes dynamic range resolution for skewed or shifted distributions.
    Asymmetric = 1
};

[[nodiscard]] constexpr const char* scalar_quantization_mode_name(
    ScalarQuantizationMode mode) noexcept {
    switch (mode) {
        case ScalarQuantizationMode::Symmetric:  return "Symmetric";
        case ScalarQuantizationMode::Asymmetric: return "Asymmetric";
        default:                                 return "Unknown";
    }
}

/**
 * @brief Configuration for training and operating a ScalarQuantizer (SQ8).
 */
struct ScalarQuantizerConfig {
    uint32_t dimensions = 0;
    ScalarQuantizationMode mode = ScalarQuantizationMode::Symmetric;
    /// When true, each dimension tracks its own scale/offset; when false, a single global
    /// scale/offset is shared across all dimensions.
    bool per_dimension = true;
    /// Quantile clipping in (0.5, 1.0]. 1.0 uses exact min/max; e.g. 0.99 clips 1% outliers.
    float quantile = 1.0f;
    SimdBackend simd_backend = SimdBackend::Auto;
};

/**
 * @brief 8-bit Scalar Quantizer (SQ8) providing 4x memory compression over FP32
 *        with symmetric or asymmetric range scaling and SIMD-accelerated ADC search.
 *
 * Decoding formula for dimension d:
 *   x_hat[d] = offsets_[d] + static_cast<float>(code[d]) * scales_[d]
 *
 * In Symmetric mode:
 *   scales_[d]  = max_abs_d / 127.0f
 *   offsets_[d] = -128.0f * scales_[d]   (so code == 128 reconstructs exact 0.0f)
 *
 * In Asymmetric mode:
 *   scales_[d]  = (max_d - min_d) / 255.0f
 *   offsets_[d] = min_d
 */
class ScalarQuantizer {
public:
    ScalarQuantizer() noexcept = default;

    /// Validate configuration and initialize an untrained ScalarQuantizer.
    [[nodiscard]] static Status create(
        const ScalarQuantizerConfig& config,
        ScalarQuantizer& out);

    /// Train per-dimension (or global) quantization bounds from an in-memory VectorTable.
    [[nodiscard]] Status train(const VectorTable& table);

    /// Train quantization bounds directly over a zero-copy MMapVectorTable.
    [[nodiscard]] Status train(const MMapVectorTable& table);

    /// Train quantization bounds from a contiguous flat FP32 matrix [vector_count x dimensions].
    [[nodiscard]] Status train(std::span<const float> flat_vectors, size_t vector_count);

    /// Manually configure uniform quantization bounds (e.g. [-1.0f, 1.0f]) without a training scan.
    [[nodiscard]] Status set_uniform_range(float min_val, float max_val);

    /// Quantize a single FP32 or FP16 VectorSpan into `dimensions()` uint8_t codes.
    [[nodiscard]] Status encode(VectorSpan vec, std::span<uint8_t> out_code) const;

    /// Batch-encode every row of a VectorTable into a contiguous `count * dims` byte buffer.
    [[nodiscard]] Status encode_batch(
        const VectorTable& table,
        std::vector<uint8_t>& out_codes) const;

    /// Batch-encode every row of an MMapVectorTable into a contiguous byte buffer.
    [[nodiscard]] Status encode_batch(
        const MMapVectorTable& table,
        std::vector<uint8_t>& out_codes) const;

    /// Reconstruct an approximate FP32 vector from an SQ8 uint8_t code.
    [[nodiscard]] Status decode(
        std::span<const uint8_t> code,
        std::span<float> out_vec) const;

    // -- Asymmetric Distance Computation (FP32 query vs SQ8 code, SIMD-accelerated) --

    [[nodiscard]] float asymmetric_l2_squared(
        const float* query,
        const uint8_t* code,
        SimdBackend backend = SimdBackend::Auto) const noexcept;

    [[nodiscard]] float asymmetric_dot_product(
        const float* query,
        const uint8_t* code,
        SimdBackend backend = SimdBackend::Auto) const noexcept;

    [[nodiscard]] float asymmetric_cosine_distance(
        const float* query,
        const uint8_t* code,
        SimdBackend backend = SimdBackend::Auto) const noexcept;

    /// Canonical ADC distance where SMALLER ALWAYS MEANS CLOSER.
    [[nodiscard]] float asymmetric_distance(
        VectorSpan query,
        std::span<const uint8_t> code,
        MetricType metric,
        bool squared_l2 = false,
        SimdBackend backend = SimdBackend::Auto) const noexcept;

    // -- Symmetric Distance Computation (SQ8 code vs SQ8 code) --

    [[nodiscard]] float symmetric_l2_squared(
        const uint8_t* code_a,
        const uint8_t* code_b) const noexcept;

    [[nodiscard]] float symmetric_dot_product(
        const uint8_t* code_a,
        const uint8_t* code_b) const noexcept;

    [[nodiscard]] bool is_trained() const noexcept { return trained_; }
    [[nodiscard]] const ScalarQuantizerConfig& config() const noexcept { return config_; }
    [[nodiscard]] uint32_t dimensions() const noexcept { return config_.dimensions; }
    [[nodiscard]] size_t code_size() const noexcept { return config_.dimensions; }
    [[nodiscard]] std::span<const float> scales() const noexcept { return scales_; }
    [[nodiscard]] std::span<const float> offsets() const noexcept { return offsets_; }
    [[nodiscard]] std::span<const float> inv_scales() const noexcept { return inv_scales_; }
    [[nodiscard]] size_t metadata_bytes() const noexcept {
        return (scales_.size() + offsets_.size()) * sizeof(float);
    }

    /// Serialize trained quantizer state into endian-safe CRC32-C protected bytes.
    [[nodiscard]] Status serialize(std::vector<uint8_t>& out) const;

    /// Deserialize and validate a ScalarQuantizer from serialized bytes.
    [[nodiscard]] static Status deserialize(
        std::span<const uint8_t> bytes,
        ScalarQuantizer& out);

private:
    Status finalize_parameters(
        const std::vector<float>& mins,
        const std::vector<float>& maxs);

    ScalarQuantizerConfig config_{};
    bool trained_ = false;
    std::vector<float> scales_;     ///< Per-dimension multiplicative step size (size D).
    std::vector<float> inv_scales_; ///< Per-dimension reciprocal step (0.0f if constant dim).
    std::vector<float> offsets_;    ///< Per-dimension additive decode bias (size D).
};

/**
 * @brief Contiguous 8-bit Scalar Quantized vector table with ADC search,
 *        optional exact SIMD re-ranking, and CRC32-C binary persistence (.vtxsq8).
 */
class ScalarQuantizedTable {
public:
    ScalarQuantizedTable() noexcept = default;

    /// Train a ScalarQuantizer and encode all rows from a VectorTable in one call.
    [[nodiscard]] static Status build_from(
        const VectorTable& table,
        const ScalarQuantizerConfig& config,
        ScalarQuantizedTable& out);

    /// Train a ScalarQuantizer and encode all rows from a zero-copy MMapVectorTable.
    [[nodiscard]] static Status build_from(
        const MMapVectorTable& table,
        const ScalarQuantizerConfig& config,
        ScalarQuantizedTable& out);

    /// Create an empty table backed by an already-trained ScalarQuantizer.
    [[nodiscard]] static Status create(
        ScalarQuantizer trained_quantizer,
        ScalarQuantizedTable& out,
        size_t reserve_capacity = 0);

    void reserve(size_t new_capacity);

    /// Quantize and append a vector with unique VectorId.
    [[nodiscard]] Status append(
        VectorId id,
        VectorSpan vec,
        Timestamp timestamp = 0,
        size_t* out_slot = nullptr);

    /// Append a pre-encoded SQ8 code directly.
    [[nodiscard]] Status append_code(
        VectorId id,
        std::span<const uint8_t> code,
        Timestamp timestamp = 0,
        size_t* out_slot = nullptr);

    [[nodiscard]] bool contains(VectorId id) const noexcept;
    [[nodiscard]] Status find_slot(VectorId id, size_t& out_slot) const noexcept;
    [[nodiscard]] std::span<const uint8_t> code_at(size_t slot) const noexcept;
    [[nodiscard]] Status code_by_id(VectorId id, std::span<const uint8_t>& out) const noexcept;
    [[nodiscard]] VectorId id_at(size_t slot) const noexcept { return ids_[slot]; }
    [[nodiscard]] Timestamp timestamp_at(size_t slot) const noexcept { return timestamps_[slot]; }

    /// Reconstruct approximate FP32 vector at dense slot index.
    [[nodiscard]] Status reconstruct(size_t slot, std::span<float> out) const;
    [[nodiscard]] Status reconstruct_by_id(VectorId id, std::span<float> out) const;

    /// Top-k Asymmetric Distance Computation (ADC) approximate nearest-neighbor search.
    [[nodiscard]] Status search(
        VectorSpan query,
        size_t k,
        MetricType metric,
        std::vector<VectorSearchResult>& out_results,
        SimdBackend backend = SimdBackend::Auto) const;

    /// Two-stage search: ADC shortlist (k * oversample_factor) followed by exact SIMD re-ranking.
    [[nodiscard]] Status search_and_rerank(
        VectorSpan query,
        size_t k,
        size_t oversample_factor,
        MetricType metric,
        const VectorTable& exact_table,
        std::vector<VectorSearchResult>& out_results,
        SimdBackend backend = SimdBackend::Auto) const;

    /// Two-stage ADC search + exact SIMD re-ranking directly against an MMapVectorTable.
    [[nodiscard]] Status search_and_rerank(
        VectorSpan query,
        size_t k,
        size_t oversample_factor,
        MetricType metric,
        const MMapVectorTable& exact_table,
        std::vector<VectorSearchResult>& out_results,
        SimdBackend backend = SimdBackend::Auto) const;

    [[nodiscard]] const ScalarQuantizer& quantizer() const noexcept { return quantizer_; }
    [[nodiscard]] size_t count() const noexcept { return ids_.size(); }
    [[nodiscard]] uint32_t dimensions() const noexcept { return quantizer_.dimensions(); }
    [[nodiscard]] size_t code_size() const noexcept { return quantizer_.code_size(); }
    [[nodiscard]] bool empty() const noexcept { return ids_.empty(); }
    [[nodiscard]] QuantizationStats stats() const noexcept;

    /// Persist quantizer + codes + metadata atomically with CRC32-C checksum (.vtxsq8).
    [[nodiscard]] Status save(const std::filesystem::path& path) const;

    /// Load and CRC32-C verify a persisted .vtxsq8 file.
    [[nodiscard]] static Status load(
        const std::filesystem::path& path,
        ScalarQuantizedTable& out,
        bool verify_checksum = true);

private:
    ScalarQuantizer quantizer_;
    std::vector<uint8_t> codes_;
    std::vector<VectorId> ids_;
    std::vector<Timestamp> timestamps_;
    std::unordered_map<VectorId, size_t> id_to_slot_;
};

// ============================================================================
// Part 2: Product Quantization (PQ) — Sub-Vector Centroid Assignment
// ============================================================================

/**
 * @brief Configuration for Product Quantization (PQ).
 *
 * Splits each D-dimensional vector into M orthogonal sub-vectors of dimension
 * d_s = D / M and learns K_s = 2^bits_per_code centroids per subspace via
 * K-Means++ initialization + Lloyd's iterations.
 *
 * Compression factor vs FP32:
 *   - 8-bit codes (K_s = 256): code_size = M bytes -> (4 * D) / M compression
 *     (e.g., D=128, M=64 -> 8x; D=128, M=32 -> 16x; D=128, M=16 -> 32x).
 *   - 4-bit codes (K_s = 16):  code_size = ceil(M / 2) bytes (packed nibbles) -> 2x tighter.
 */
struct ProductQuantizerConfig {
    uint32_t dimensions = 0;
    uint32_t num_subspaces = 8;           ///< M subspaces; must evenly divide dimensions.
    uint32_t bits_per_code = 8;           ///< 8 (256 centroids/subspace) or 4 (16 centroids).
    uint32_t max_kmeans_iterations = 25;  ///< Max Lloyd iterations per subspace.
    float convergence_tolerance = 1e-4f;  ///< Early-stop threshold on max centroid L2 shift.
    uint32_t max_training_samples = 65536;///< Deterministic subsample cap for huge tables.
    uint64_t seed = 0x564F525445585051ull;///< Deterministic SplitMix64 PRNG seed ("VORTEXPQ").
    SimdBackend simd_backend = SimdBackend::Auto;
};

/**
 * @brief Diagnostics emitted during ProductQuantizer K-Means++ codebook training.
 */
struct ProductQuantizerTrainingStats {
    size_t samples_used = 0;
    uint32_t subspaces_trained = 0;
    uint32_t total_kmeans_iterations = 0;
    uint32_t empty_clusters_reassigned = 0;
    double avg_reconstruction_mse = 0.0;
    double training_time_ms = 0.0;
};

/**
 * @brief Precomputed M x K_s query-to-centroid lookup table for O(M) PQ ADC search.
 */
struct PqDistanceTable {
    MetricType metric = MetricType::L2Distance;
    uint32_t num_subspaces = 0;
    uint32_t centroids_per_subspace = 0;
    uint32_t bits_per_code = 8;
    bool query_is_zero = false;
    /// Flattened [M x K_s] lookup values:
    /// - L2Distance:       ||q^(m) - C_m[k]||_2^2
    /// - DotProduct:       -(q^(m) . C_m[k])
    /// - CosineSimilarity: (q_unit^(m) . C_m[k])
    std::vector<float> values;
    /// Populated for CosineSimilarity: flattened [M x K_s] squared norms ||C_m[k]||_2^2.
    std::vector<float> centroid_norm_sq;

    [[nodiscard]] bool valid() const noexcept {
        return num_subspaces > 0 && centroids_per_subspace > 0 &&
               values.size() == static_cast<size_t>(num_subspaces) * centroids_per_subspace;
    }
};

/**
 * @brief Product Quantizer (PQ) achieving 4x-64x memory compression via
 *        orthogonal sub-vector centroid assignment and O(M) lookup-table ADC.
 *
 * Also exposes residual encoding/decoding (`encode_residual` / `decode_residual`)
 * for direct composition with Day 18's Inverted File Index (IVF-PQ).
 */
class ProductQuantizer {
public:
    ProductQuantizer() noexcept = default;

    /// Validate configuration and initialize an untrained ProductQuantizer.
    [[nodiscard]] static Status create(
        const ProductQuantizerConfig& config,
        ProductQuantizer& out);

    /// Train M subspace codebooks via K-Means++ from an in-memory VectorTable.
    [[nodiscard]] Status train(
        const VectorTable& table,
        ProductQuantizerTrainingStats* out_stats = nullptr);

    /// Train M subspace codebooks directly over a zero-copy MMapVectorTable.
    [[nodiscard]] Status train(
        const MMapVectorTable& table,
        ProductQuantizerTrainingStats* out_stats = nullptr);

    /// Train M subspace codebooks from a contiguous flat FP32 matrix [vector_count x dimensions].
    [[nodiscard]] Status train(
        std::span<const float> flat_vectors,
        size_t vector_count,
        ProductQuantizerTrainingStats* out_stats = nullptr);

    /// Assign each sub-vector to its nearest centroid and pack into `code_size()` bytes.
    [[nodiscard]] Status encode(VectorSpan vec, std::span<uint8_t> out_code) const;

    /// Encode residual vector (vec - coarse_centroid) into PQ code (Day 18 IVF-PQ ready).
    [[nodiscard]] Status encode_residual(
        VectorSpan vec,
        VectorSpan coarse_centroid,
        std::span<uint8_t> out_code) const;

    /// Batch-encode all rows of a VectorTable into a contiguous code buffer.
    [[nodiscard]] Status encode_batch(
        const VectorTable& table,
        std::vector<uint8_t>& out_codes) const;

    /// Batch-encode all rows of an MMapVectorTable into a contiguous code buffer.
    [[nodiscard]] Status encode_batch(
        const MMapVectorTable& table,
        std::vector<uint8_t>& out_codes) const;

    /// Reconstruct an approximate FP32 vector by concatenating assigned subspace centroids.
    [[nodiscard]] Status decode(
        std::span<const uint8_t> code,
        std::span<float> out_vec) const;

    /// Reconstruct approximate FP32 vector from residual PQ code + coarse centroid.
    [[nodiscard]] Status decode_residual(
        std::span<const uint8_t> code,
        VectorSpan coarse_centroid,
        std::span<float> out_vec) const;

    /// Precompute M x K_s ADC lookup table for a query vector.
    [[nodiscard]] Status build_distance_table(
        VectorSpan query,
        MetricType metric,
        PqDistanceTable& out_table,
        SimdBackend backend = SimdBackend::Auto) const;

    /// O(M) Asymmetric Distance Computation using a precomputed PqDistanceTable.
    /// Smaller always means closer.
    [[nodiscard]] float asymmetric_distance_with_table(
        const PqDistanceTable& table,
        const uint8_t* code,
        bool squared_l2 = false) const noexcept;

    /// One-shot ADC convenience helper (for single evaluations; prefer build_distance_table in loops).
    [[nodiscard]] Status asymmetric_distance(
        VectorSpan query,
        std::span<const uint8_t> code,
        MetricType metric,
        float& out_distance,
        bool squared_l2 = false,
        SimdBackend backend = SimdBackend::Auto) const;

    /// Precompute M x K_s x K_s Symmetric Distance Computation (SDC) centroid distance tables.
    [[nodiscard]] Status precompute_sdc_tables();
    [[nodiscard]] bool has_sdc_tables() const noexcept { return !sdc_tables_.empty(); }

    /// O(M) Symmetric L2^2 distance between two PQ codes (requires precompute_sdc_tables()).
    [[nodiscard]] float symmetric_l2_squared(
        const uint8_t* code_a,
        const uint8_t* code_b) const noexcept;

    [[nodiscard]] bool is_trained() const noexcept { return trained_; }
    [[nodiscard]] const ProductQuantizerConfig& config() const noexcept { return config_; }
    [[nodiscard]] uint32_t dimensions() const noexcept { return config_.dimensions; }
    [[nodiscard]] uint32_t num_subspaces() const noexcept { return config_.num_subspaces; }
    [[nodiscard]] uint32_t subspace_dim() const noexcept { return subspace_dim_; }
    [[nodiscard]] uint32_t bits_per_code() const noexcept { return config_.bits_per_code; }
    [[nodiscard]] uint32_t centroids_per_subspace() const noexcept {
        return centroids_per_subspace_;
    }
    [[nodiscard]] size_t code_size() const noexcept { return code_size_; }

    /// Direct read-only view of centroid `k` in subspace `m` (length `subspace_dim()`).
    [[nodiscard]] std::span<const float> centroid(
        uint32_t subspace,
        uint32_t centroid_idx) const noexcept;

    /// Raw flattened codebook [M x K_s x d_s].
    [[nodiscard]] std::span<const float> raw_codebook() const noexcept { return centroids_; }
    [[nodiscard]] size_t codebook_bytes() const noexcept {
        return centroids_.size() * sizeof(float);
    }

    /// Serialize trained codebook and config into endian-safe CRC32-C protected bytes.
    [[nodiscard]] Status serialize(std::vector<uint8_t>& out) const;

    /// Deserialize and validate a ProductQuantizer from serialized bytes.
    [[nodiscard]] static Status deserialize(
        std::span<const uint8_t> bytes,
        ProductQuantizer& out);

private:
    Status validate_config(const ProductQuantizerConfig& config) const;
    void recompute_centroid_norms();
    void encode_fp32_buffer(const float* vec, uint8_t* out_code, SimdBackend backend) const noexcept;

    ProductQuantizerConfig config_{};
    uint32_t subspace_dim_ = 0;
    uint32_t centroids_per_subspace_ = 0;
    size_t code_size_ = 0;
    bool trained_ = false;
    /// Flattened [M x K_s x d_s] centroid matrix.
    std::vector<float> centroids_;
    /// Precomputed [M x K_s] squared L2 norms of each centroid for zero-decode Cosine ADC.
    std::vector<float> centroid_norm_sq_;
    /// Optional [M x K_s x K_s] symmetric pairwise squared L2 distances between centroids.
    std::vector<float> sdc_tables_;
};

/**
 * @brief Contiguous Product Quantized (PQ) compressed vector table with
 *        O(M) ADC lookup-table search, optional exact SIMD re-ranking,
 *        and CRC32-C binary persistence (.vtxpq).
 */
class ProductQuantizedTable {
public:
    ProductQuantizedTable() noexcept = default;

    /// Train a ProductQuantizer and encode all rows from a VectorTable in one call.
    [[nodiscard]] static Status build_from(
        const VectorTable& table,
        const ProductQuantizerConfig& config,
        ProductQuantizedTable& out,
        ProductQuantizerTrainingStats* out_train_stats = nullptr);

    /// Train a ProductQuantizer and encode all rows from a zero-copy MMapVectorTable.
    [[nodiscard]] static Status build_from(
        const MMapVectorTable& table,
        const ProductQuantizerConfig& config,
        ProductQuantizedTable& out,
        ProductQuantizerTrainingStats* out_train_stats = nullptr);

    /// Create an empty table backed by an already-trained ProductQuantizer.
    [[nodiscard]] static Status create(
        ProductQuantizer trained_pq,
        ProductQuantizedTable& out,
        size_t reserve_capacity = 0);

    void reserve(size_t new_capacity);

    /// Quantize and append a vector with unique VectorId.
    [[nodiscard]] Status append(
        VectorId id,
        VectorSpan vec,
        Timestamp timestamp = 0,
        size_t* out_slot = nullptr);

    /// Append a pre-encoded PQ code directly.
    [[nodiscard]] Status append_code(
        VectorId id,
        std::span<const uint8_t> code,
        Timestamp timestamp = 0,
        size_t* out_slot = nullptr);

    [[nodiscard]] bool contains(VectorId id) const noexcept;
    [[nodiscard]] Status find_slot(VectorId id, size_t& out_slot) const noexcept;
    [[nodiscard]] std::span<const uint8_t> code_at(size_t slot) const noexcept;
    [[nodiscard]] Status code_by_id(VectorId id, std::span<const uint8_t>& out) const noexcept;
    [[nodiscard]] VectorId id_at(size_t slot) const noexcept { return ids_[slot]; }
    [[nodiscard]] Timestamp timestamp_at(size_t slot) const noexcept { return timestamps_[slot]; }

    /// Reconstruct approximate FP32 vector at dense slot index.
    [[nodiscard]] Status reconstruct(size_t slot, std::span<float> out) const;
    [[nodiscard]] Status reconstruct_by_id(VectorId id, std::span<float> out) const;

    /// Fast top-k ADC search using a single precomputed M x K_s lookup table.
    [[nodiscard]] Status search(
        VectorSpan query,
        size_t k,
        MetricType metric,
        std::vector<VectorSearchResult>& out_results,
        SimdBackend backend = SimdBackend::Auto) const;

    /// Two-stage search: PQ ADC shortlist (k * oversample_factor) + exact SIMD re-ranking.
    [[nodiscard]] Status search_and_rerank(
        VectorSpan query,
        size_t k,
        size_t oversample_factor,
        MetricType metric,
        const VectorTable& exact_table,
        std::vector<VectorSearchResult>& out_results,
        SimdBackend backend = SimdBackend::Auto) const;

    /// Two-stage PQ ADC shortlist + exact SIMD re-ranking directly against an MMapVectorTable.
    [[nodiscard]] Status search_and_rerank(
        VectorSpan query,
        size_t k,
        size_t oversample_factor,
        MetricType metric,
        const MMapVectorTable& exact_table,
        std::vector<VectorSearchResult>& out_results,
        SimdBackend backend = SimdBackend::Auto) const;

    [[nodiscard]] const ProductQuantizer& quantizer() const noexcept { return quantizer_; }
    [[nodiscard]] size_t count() const noexcept { return ids_.size(); }
    [[nodiscard]] uint32_t dimensions() const noexcept { return quantizer_.dimensions(); }
    [[nodiscard]] size_t code_size() const noexcept { return quantizer_.code_size(); }
    [[nodiscard]] bool empty() const noexcept { return ids_.empty(); }
    [[nodiscard]] QuantizationStats stats() const noexcept;

    /// Persist trained codebook + compressed codes + metadata atomically with CRC32-C (.vtxpq).
    [[nodiscard]] Status save(const std::filesystem::path& path) const;

    /// Load and CRC32-C verify a persisted .vtxpq file.
    [[nodiscard]] static Status load(
        const std::filesystem::path& path,
        ProductQuantizedTable& out,
        bool verify_checksum = true);

private:
    ProductQuantizer quantizer_;
    std::vector<uint8_t> codes_;
    std::vector<VectorId> ids_;
    std::vector<Timestamp> timestamps_;
    std::unordered_map<VectorId, size_t> id_to_slot_;
};

} // namespace vortex
