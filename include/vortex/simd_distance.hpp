#pragma once

#include "types.hpp"
#include "vector_storage.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vortex {

// ============================================================================
// SIMD ISA Detection & Runtime Backend Dispatch (Day 16)
// ============================================================================

/**
 * @brief Execution backend for vector distance kernels.
 *
 * `Auto` dynamically selects the widest hardware-supported SIMD ISA at runtime
 * via CPUID + OS XSAVE state verification (x86-64) or compile-time AArch64 NEON.
 * Explicit backends can be requested to verify numerical parity or benchmark
 * scalar vs. vectorized throughput.
 */
enum class SimdBackend : uint8_t {
    Auto = 0,     ///< Runtime-selected fastest supported backend on this CPU.
    Scalar = 1,   ///< Portable C++20 reference fallback kernel.
    SSE2 = 2,     ///< x86-64 128-bit SSE2 (4x FP32 lanes, 4-way unrolled).
    AVX2 = 3,     ///< x86-64 256-bit AVX2 (8x FP32 lanes, 4-way unrolled).
    AVX2_FMA = 4, ///< x86-64 256-bit AVX2 + FMA3 (+ F16C for FP16 when present).
    NEON = 5      ///< ARM64 / Apple Silicon 128-bit NEON with fused multiply-add.
};

/**
 * @brief Runtime-probed CPU SIMD capabilities.
 */
struct CpuSimdFeatures {
    bool sse2 = false;
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool neon = false;
};

/**
 * @brief Query cached runtime CPU SIMD capabilities (safe to call on hot paths).
 */
[[nodiscard]] const CpuSimdFeatures& detect_cpu_simd_features() noexcept;

/**
 * @brief Return the highest SIMD backend active when `SimdBackend::Auto` is used.
 */
[[nodiscard]] SimdBackend active_simd_backend() noexcept;

/**
 * @brief Check whether a specific SIMD backend is supported by this binary & CPU.
 */
[[nodiscard]] bool is_backend_supported(SimdBackend backend) noexcept;

/**
 * @brief Resolve `SimdBackend::Auto` (or an unsupported explicit backend) to an
 *        executable backend supported by this CPU.
 */
[[nodiscard]] SimdBackend resolve_simd_backend(SimdBackend requested) noexcept;

/**
 * @brief Human-readable name for a SIMD backend ("Scalar", "SSE2", "AVX2", "AVX2+FMA", "NEON").
 */
[[nodiscard]] constexpr const char* simd_backend_name(SimdBackend backend) noexcept {
    switch (backend) {
        case SimdBackend::Auto:     return "Auto";
        case SimdBackend::Scalar:   return "Scalar";
        case SimdBackend::SSE2:     return "SSE2";
        case SimdBackend::AVX2:     return "AVX2";
        case SimdBackend::AVX2_FMA: return "AVX2+FMA";
        case SimdBackend::NEON:     return "NEON";
        default:                    return "Unknown";
    }
}

/**
 * @brief Human-readable name for a vector distance metric.
 */
[[nodiscard]] constexpr const char* metric_type_name(MetricType metric) noexcept {
    switch (metric) {
        case MetricType::L2Distance:       return "L2Distance";
        case MetricType::CosineSimilarity: return "CosineSimilarity";
        case MetricType::DotProduct:       return "DotProduct";
        default:                           return "Unknown";
    }
}

// ============================================================================
// Low-Level Raw Pointer FP32 SIMD Kernels
// ============================================================================

/// Squared Euclidean distance: sum_i (a[i] - b[i])^2.
[[nodiscard]] float l2_squared_fp32(
    const float* a,
    const float* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Euclidean (L2) distance: sqrt(sum_i (a[i] - b[i])^2).
[[nodiscard]] float l2_distance_fp32(
    const float* a,
    const float* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Inner (dot) product: sum_i (a[i] * b[i]).
[[nodiscard]] float dot_product_fp32(
    const float* a,
    const float* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Inner product distance (smaller = more similar): -(sum_i a[i] * b[i]).
[[nodiscard]] float inner_product_distance_fp32(
    const float* a,
    const float* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Single-pass fused Cosine Similarity in [-1.0, 1.0] (returns 0.0 if either norm is 0).
[[nodiscard]] float cosine_similarity_fp32(
    const float* a,
    const float* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Cosine Distance = 1.0 - cosine_similarity in [0.0, 2.0] (returns 1.0 if either norm is 0).
[[nodiscard]] float cosine_distance_fp32(
    const float* a,
    const float* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Squared L2 norm: sum_i (a[i]^2).
[[nodiscard]] float l2_norm_squared_fp32(
    const float* a,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// L2 norm: sqrt(sum_i a[i]^2).
[[nodiscard]] float l2_norm_fp32(
    const float* a,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

// ============================================================================
// Low-Level Raw Pointer FP16 & Mixed FP32 x FP16 SIMD Kernels
// ============================================================================

/// Squared Euclidean distance between two IEEE-754 binary16 (FP16) vectors.
[[nodiscard]] float l2_squared_fp16(
    const Float16* a,
    const Float16* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Inner (dot) product between two IEEE-754 binary16 (FP16) vectors.
[[nodiscard]] float dot_product_fp16(
    const Float16* a,
    const Float16* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Single-pass Cosine Similarity between two IEEE-754 binary16 (FP16) vectors.
[[nodiscard]] float cosine_similarity_fp16(
    const Float16* a,
    const Float16* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Squared Euclidean distance between an FP32 query and an FP16 stored vector.
[[nodiscard]] float l2_squared_fp32_fp16(
    const float* a,
    const Float16* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Inner (dot) product between an FP32 query and an FP16 stored vector.
[[nodiscard]] float dot_product_fp32_fp16(
    const float* a,
    const Float16* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/// Single-pass Cosine Similarity between an FP32 query and an FP16 stored vector.
[[nodiscard]] float cosine_similarity_fp32_fp16(
    const float* a,
    const Float16* b,
    size_t dimensions,
    SimdBackend backend = SimdBackend::Auto) noexcept;

// ============================================================================
// High-Level VectorSpan Unified Distance API (FP32, FP16, and Mixed)
// ============================================================================

[[nodiscard]] float l2_squared_distance(
    VectorSpan a,
    VectorSpan b,
    SimdBackend backend = SimdBackend::Auto) noexcept;

[[nodiscard]] float l2_distance(
    VectorSpan a,
    VectorSpan b,
    SimdBackend backend = SimdBackend::Auto) noexcept;

[[nodiscard]] float dot_product(
    VectorSpan a,
    VectorSpan b,
    SimdBackend backend = SimdBackend::Auto) noexcept;

[[nodiscard]] float inner_product_distance(
    VectorSpan a,
    VectorSpan b,
    SimdBackend backend = SimdBackend::Auto) noexcept;

[[nodiscard]] float cosine_similarity(
    VectorSpan a,
    VectorSpan b,
    SimdBackend backend = SimdBackend::Auto) noexcept;

[[nodiscard]] float cosine_distance(
    VectorSpan a,
    VectorSpan b,
    SimdBackend backend = SimdBackend::Auto) noexcept;

[[nodiscard]] float l2_norm_squared(
    VectorSpan a,
    SimdBackend backend = SimdBackend::Auto) noexcept;

[[nodiscard]] float l2_norm(
    VectorSpan a,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/**
 * @brief Normalize an FP32 vector in-place to unit L2 length.
 * @return Original L2 norm prior to normalization (0.0f if vector was zero/empty).
 */
float normalize_l2(
    std::span<float> values,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/**
 * @brief Normalize a MutableVectorSpan (FP32 or FP16) in-place to unit L2 length.
 * @return Original L2 norm prior to normalization (0.0f if vector was zero/empty).
 */
float normalize_l2(
    MutableVectorSpan vec,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/**
 * @brief Compute canonical distance where SMALLER ALWAYS MEANS CLOSER:
 *        - MetricType::L2Distance       -> Euclidean L2 distance (or L2^2 if squared_l2)
 *        - MetricType::CosineSimilarity -> Cosine distance (1.0 - cosine_similarity)
 *        - MetricType::DotProduct       -> Negative dot product (-dot_product)
 */
[[nodiscard]] float compute_distance(
    VectorSpan a,
    VectorSpan b,
    MetricType metric,
    bool squared_l2 = false,
    SimdBackend backend = SimdBackend::Auto) noexcept;

/**
 * @brief Bounds- and validity-checked distance calculation returning Status.
 */
[[nodiscard]] Status compute_distance_checked(
    VectorSpan a,
    VectorSpan b,
    MetricType metric,
    float& out_distance,
    bool squared_l2 = false,
    SimdBackend backend = SimdBackend::Auto);

// ============================================================================
// Batch Distance Scanning & Exact Brute-Force Top-K Search (k-NN Oracle)
// ============================================================================

/**
 * @brief Single nearest-neighbor search hit ordered by ascending distance.
 */
struct VectorSearchResult {
    VectorId id = 0;
    size_t slot = 0;
    float distance = 0.0f;
};

/**
 * @brief Compute 1-to-N distances from `query` against every row in `table`.
 */
[[nodiscard]] Status compute_distances_batch(
    const VectorTable& table,
    VectorSpan query,
    MetricType metric,
    std::vector<float>& out_distances,
    bool squared_l2 = false,
    SimdBackend backend = SimdBackend::Auto);

/**
 * @brief Compute 1-to-N distances from `query` directly over a zero-copy MMapVectorTable.
 */
[[nodiscard]] Status compute_distances_batch(
    const MMapVectorTable& table,
    VectorSpan query,
    MetricType metric,
    std::vector<float>& out_distances,
    bool squared_l2 = false,
    SimdBackend backend = SimdBackend::Auto);

/**
 * @brief Exact SIMD-accelerated top-k nearest neighbor search over an in-memory VectorTable.
 *
 * Uses an O(N log k) bounded max-heap with deterministic tie-breaking by VectorId.
 * Results are returned sorted in ascending distance order (closest neighbor first).
 */
[[nodiscard]] Status exact_knn_search(
    const VectorTable& table,
    VectorSpan query,
    size_t k,
    MetricType metric,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend = SimdBackend::Auto);

/**
 * @brief Exact SIMD-accelerated top-k nearest neighbor search directly over a zero-copy MMapVectorTable.
 */
[[nodiscard]] Status exact_knn_search(
    const MMapVectorTable& table,
    VectorSpan query,
    size_t k,
    MetricType metric,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend = SimdBackend::Auto);

} // namespace vortex
