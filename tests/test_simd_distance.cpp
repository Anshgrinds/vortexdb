#include "vortex/vortex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#define VORTEX_CHECK(cond)                                                               \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                        \
                      << " assertion failed: " #cond << std::endl;                       \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

std::filesystem::path fresh_test_dir(const std::string& subdir) {
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day16_simd_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

bool approx_eq(float a, float b, float rel_tol = 1e-4f, float abs_tol = 1e-5f) {
    if (std::isnan(a) || std::isnan(b)) {
        return false;
    }
    const float diff = std::abs(a - b);
    const float scale = (std::max)(std::abs(a), std::abs(b));
    return diff <= (std::max)(abs_tol, rel_tol * scale);
}

std::vector<float> make_vector(size_t dims, uint64_t seed) {
    std::vector<float> out(dims);
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull;
    for (size_t i = 0; i < dims; ++i) {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBull;
        x ^= x >> 31;
        const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
        out[i] = static_cast<float>(u * 2.0 - 1.0);
    }
    return out;
}

// High-precision double oracle for ground-truth numerical verification
float oracle_l2_sq(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return static_cast<float>(s);
}

float oracle_dot(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(s);
}

float oracle_cosine(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0f;
    }
    const double sim = dot / std::sqrt(na * nb);
    return static_cast<float>((std::clamp)(sim, -1.0, 1.0));
}

// ============================================================================
// Test 1: CPU SIMD Feature Detection & Runtime Backend Dispatch
// ============================================================================
void test_cpu_feature_detection_and_backend_dispatch() {
    using namespace vortex;

    const CpuSimdFeatures& f = detect_cpu_simd_features();
    const SimdBackend active = active_simd_backend();

    VORTEX_CHECK(is_backend_supported(SimdBackend::Auto));
    VORTEX_CHECK(is_backend_supported(SimdBackend::Scalar));
    VORTEX_CHECK(is_backend_supported(active));
    VORTEX_CHECK(resolve_simd_backend(SimdBackend::Auto) == active);
    VORTEX_CHECK(resolve_simd_backend(SimdBackend::Scalar) == SimdBackend::Scalar);

#if defined(__x86_64__) || defined(_M_X64)
    VORTEX_CHECK(f.sse2);
    VORTEX_CHECK(is_backend_supported(SimdBackend::SSE2));
    VORTEX_CHECK(!is_backend_supported(SimdBackend::NEON));
    // Requesting unsupported NEON on x86-64 must gracefully fall back to active backend
    VORTEX_CHECK(resolve_simd_backend(SimdBackend::NEON) == active);
#elif defined(__aarch64__) || defined(_M_ARM64)
    VORTEX_CHECK(f.neon);
    VORTEX_CHECK(is_backend_supported(SimdBackend::NEON));
    VORTEX_CHECK(active == SimdBackend::NEON);
    VORTEX_CHECK(!is_backend_supported(SimdBackend::AVX2));
    VORTEX_CHECK(resolve_simd_backend(SimdBackend::AVX2_FMA) == SimdBackend::NEON);
#endif

    VORTEX_CHECK(std::string(simd_backend_name(SimdBackend::Scalar)) == "Scalar");
    VORTEX_CHECK(std::string(simd_backend_name(SimdBackend::SSE2)) == "SSE2");
    VORTEX_CHECK(std::string(simd_backend_name(SimdBackend::AVX2)) == "AVX2");
    VORTEX_CHECK(std::string(simd_backend_name(SimdBackend::AVX2_FMA)) == "AVX2+FMA");
    VORTEX_CHECK(std::string(simd_backend_name(SimdBackend::NEON)) == "NEON");
    VORTEX_CHECK(std::string(metric_type_name(MetricType::L2Distance)) == "L2Distance");
    VORTEX_CHECK(std::string(metric_type_name(MetricType::CosineSimilarity)) == "CosineSimilarity");
    VORTEX_CHECK(std::string(metric_type_name(MetricType::DotProduct)) == "DotProduct");

    std::cout << "[PASS] test_cpu_feature_detection_and_backend_dispatch "
              << "(active=" << simd_backend_name(active)
              << ", sse2=" << f.sse2
              << ", avx2=" << f.avx2
              << ", fma=" << f.fma
              << ", f16c=" << f.f16c
              << ", neon=" << f.neon << ")" << std::endl;
}

// ============================================================================
// Test 2: Cross-Backend FP32 Numerical Parity Across Arbitrary Dimensions
// ============================================================================
void test_fp32_cross_backend_parity_and_arbitrary_dimensions() {
    using namespace vortex;

    const std::vector<SimdBackend> candidates = {
        SimdBackend::Scalar,
        SimdBackend::SSE2,
        SimdBackend::AVX2,
        SimdBackend::AVX2_FMA,
        SimdBackend::NEON
    };

    const std::vector<size_t> dims_list = {
        1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 384, 768, 1536, 1537
    };

    for (size_t dim : dims_list) {
        // Allocate with +3 padding so we can test both aligned and unaligned (+1, +3) pointers
        auto a_raw = make_vector(dim + 3, 1000 + dim);
        auto b_raw = make_vector(dim + 3, 2000 + dim);

        for (size_t offset : {size_t{0}, size_t{1}, size_t{3}}) {
            const float* a = a_raw.data() + offset;
            const float* b = b_raw.data() + offset;

            const float ref_l2_sq = oracle_l2_sq(a, b, dim);
            const float ref_l2    = std::sqrt(ref_l2_sq);
            const float ref_dot   = oracle_dot(a, b, dim);
            const float ref_cos   = oracle_cosine(a, b, dim);
            const float ref_norm2 = oracle_dot(a, a, dim);

            for (SimdBackend backend : candidates) {
                if (!is_backend_supported(backend)) {
                    continue;
                }

                const float got_l2_sq = l2_squared_fp32(a, b, dim, backend);
                const float got_l2    = l2_distance_fp32(a, b, dim, backend);
                const float got_dot   = dot_product_fp32(a, b, dim, backend);
                const float got_ipd   = inner_product_distance_fp32(a, b, dim, backend);
                const float got_cos   = cosine_similarity_fp32(a, b, dim, backend);
                const float got_cdist = cosine_distance_fp32(a, b, dim, backend);
                const float got_norm2 = l2_norm_squared_fp32(a, dim, backend);
                const float got_norm  = l2_norm_fp32(a, dim, backend);

                VORTEX_CHECK(approx_eq(got_l2_sq, ref_l2_sq, 1e-4f, 1e-4f));
                VORTEX_CHECK(approx_eq(got_l2, ref_l2, 1e-4f, 1e-4f));
                VORTEX_CHECK(approx_eq(got_dot, ref_dot, 1e-4f, 1e-4f));
                VORTEX_CHECK(approx_eq(got_ipd, -ref_dot, 1e-4f, 1e-4f));
                VORTEX_CHECK(approx_eq(got_cos, ref_cos, 1e-4f, 1e-4f));
                VORTEX_CHECK(approx_eq(got_cdist, 1.0f - ref_cos, 1e-4f, 1e-4f));
                VORTEX_CHECK(approx_eq(got_norm2, ref_norm2, 1e-4f, 1e-4f));
                VORTEX_CHECK(approx_eq(got_norm, std::sqrt(ref_norm2), 1e-4f, 1e-4f));

                // Symmetry & identity invariants
                VORTEX_CHECK(approx_eq(l2_squared_fp32(a, a, dim, backend), 0.0f, 1e-6f, 1e-6f));
                VORTEX_CHECK(approx_eq(l2_squared_fp32(b, a, dim, backend), got_l2_sq, 1e-5f, 1e-5f));
                VORTEX_CHECK(approx_eq(dot_product_fp32(b, a, dim, backend), got_dot, 1e-5f, 1e-5f));
            }
        }
    }

    // Special geometric identities: orthogonal, parallel, antiparallel, zero-norm
    const std::vector<float> e1 = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> e2 = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> scaled = {3.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> opposite = {-2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> zeros(9, 0.0f);

    for (SimdBackend backend : candidates) {
        if (!is_backend_supported(backend)) continue;
        VORTEX_CHECK(approx_eq(cosine_similarity_fp32(e1.data(), e2.data(), 9, backend), 0.0f));
        VORTEX_CHECK(approx_eq(cosine_distance_fp32(e1.data(), e2.data(), 9, backend), 1.0f));
        VORTEX_CHECK(approx_eq(cosine_similarity_fp32(e1.data(), scaled.data(), 9, backend), 1.0f));
        VORTEX_CHECK(approx_eq(cosine_distance_fp32(e1.data(), scaled.data(), 9, backend), 0.0f));
        VORTEX_CHECK(approx_eq(cosine_similarity_fp32(e1.data(), opposite.data(), 9, backend), -1.0f));
        VORTEX_CHECK(approx_eq(cosine_distance_fp32(e1.data(), opposite.data(), 9, backend), 2.0f));
        VORTEX_CHECK(approx_eq(cosine_similarity_fp32(e1.data(), zeros.data(), 9, backend), 0.0f));
        VORTEX_CHECK(approx_eq(cosine_distance_fp32(e1.data(), zeros.data(), 9, backend), 1.0f));
    }

    std::cout << "[PASS] test_fp32_cross_backend_parity_and_arbitrary_dimensions" << std::endl;
}

// ============================================================================
// Test 3: FP16 x FP16 and Mixed FP32 x FP16 SIMD Kernels (F16C / NEON / Scalar)
// ============================================================================
void test_fp16_and_mixed_precision_simd_kernels() {
    using namespace vortex;

    const std::vector<uint32_t> dims_list = {1, 7, 15, 16, 33, 128, 768, 1537};

    for (uint32_t dim : dims_list) {
        auto a_f32_vec = make_vector(dim, 3000 + dim);
        auto b_f32_vec = make_vector(dim, 4000 + dim);

        EmbeddingVector a_fp32, b_fp32, a_fp16, b_fp16;
        VORTEX_CHECK(EmbeddingVector::from_fp32(a_f32_vec, a_fp32).ok());
        VORTEX_CHECK(EmbeddingVector::from_fp32(b_f32_vec, b_fp32).ok());
        VORTEX_CHECK(EmbeddingVector::from_span(a_fp32.view(), VectorPrecision::FP16, a_fp16).ok());
        VORTEX_CHECK(EmbeddingVector::from_span(b_fp32.view(), VectorPrecision::FP16, b_fp16).ok());

        // FP16 x FP16: SIMD vs Scalar parity
        const float l2_16_scalar  = l2_squared_distance(a_fp16.view(), b_fp16.view(), SimdBackend::Scalar);
        const float l2_16_auto    = l2_squared_distance(a_fp16.view(), b_fp16.view(), SimdBackend::Auto);
        const float dot_16_scalar = dot_product(a_fp16.view(), b_fp16.view(), SimdBackend::Scalar);
        const float dot_16_auto   = dot_product(a_fp16.view(), b_fp16.view(), SimdBackend::Auto);
        const float cos_16_scalar = cosine_similarity(a_fp16.view(), b_fp16.view(), SimdBackend::Scalar);
        const float cos_16_auto   = cosine_similarity(a_fp16.view(), b_fp16.view(), SimdBackend::Auto);

        VORTEX_CHECK(approx_eq(l2_16_auto, l2_16_scalar, 1e-4f, 1e-4f));
        VORTEX_CHECK(approx_eq(dot_16_auto, dot_16_scalar, 1e-4f, 1e-4f));
        VORTEX_CHECK(approx_eq(cos_16_auto, cos_16_scalar, 1e-4f, 1e-4f));

        // Mixed FP32 x FP16 and symmetric FP16 x FP32
        const float l2_mix_scalar  = l2_squared_distance(a_fp32.view(), b_fp16.view(), SimdBackend::Scalar);
        const float l2_mix_auto    = l2_squared_distance(a_fp32.view(), b_fp16.view(), SimdBackend::Auto);
        const float l2_mix_sym     = l2_squared_distance(b_fp16.view(), a_fp32.view(), SimdBackend::Auto);
        const float dot_mix_scalar = dot_product(a_fp32.view(), b_fp16.view(), SimdBackend::Scalar);
        const float dot_mix_auto   = dot_product(a_fp32.view(), b_fp16.view(), SimdBackend::Auto);
        const float dot_mix_sym    = dot_product(b_fp16.view(), a_fp32.view(), SimdBackend::Auto);
        const float cos_mix_scalar = cosine_similarity(a_fp32.view(), b_fp16.view(), SimdBackend::Scalar);
        const float cos_mix_auto   = cosine_similarity(a_fp32.view(), b_fp16.view(), SimdBackend::Auto);
        const float cos_mix_sym    = cosine_similarity(b_fp16.view(), a_fp32.view(), SimdBackend::Auto);

        VORTEX_CHECK(approx_eq(l2_mix_auto, l2_mix_scalar, 1e-4f, 1e-4f));
        VORTEX_CHECK(approx_eq(l2_mix_sym, l2_mix_auto, 1e-5f, 1e-5f));
        VORTEX_CHECK(approx_eq(dot_mix_auto, dot_mix_scalar, 1e-4f, 1e-4f));
        VORTEX_CHECK(approx_eq(dot_mix_sym, dot_mix_auto, 1e-5f, 1e-5f));
        VORTEX_CHECK(approx_eq(cos_mix_auto, cos_mix_scalar, 1e-4f, 1e-4f));
        VORTEX_CHECK(approx_eq(cos_mix_sym, cos_mix_auto, 1e-5f, 1e-5f));

        // Verify FP16 distance stays tightly bounded relative to FP32 ground truth
        const float l2_32_ref = l2_squared_distance(a_fp32.view(), b_fp32.view(), SimdBackend::Auto);
        VORTEX_CHECK(approx_eq(l2_16_auto, l2_32_ref, 1e-2f, 1e-2f));
    }

    std::cout << "[PASS] test_fp16_and_mixed_precision_simd_kernels" << std::endl;
}

// ============================================================================
// Test 4: SIMD L2 Normalization & Unit-Vector Metric Equivalence Identity
// ============================================================================
void test_l2_normalization_and_metric_equivalence() {
    using namespace vortex;

    auto va = make_vector(385, 701);
    auto vb = make_vector(385, 702);

    const float orig_norm_a = normalize_l2(va);
    const float orig_norm_b = normalize_l2(vb);
    VORTEX_CHECK(orig_norm_a > 1.0f);
    VORTEX_CHECK(orig_norm_b > 1.0f);
    VORTEX_CHECK(approx_eq(l2_norm_fp32(va.data(), va.size()), 1.0f, 1e-5f, 1e-5f));
    VORTEX_CHECK(approx_eq(l2_norm_fp32(vb.data(), vb.size()), 1.0f, 1e-5f, 1e-5f));

    // Fundamental unit-sphere identity: ||u - v||^2 == 2 * (1 - cos(u, v)) == 2 * (1 - u.v)
    const float l2_sq = l2_squared_fp32(va.data(), vb.data(), va.size());
    const float dot   = dot_product_fp32(va.data(), vb.data(), va.size());
    const float cdist = cosine_distance_fp32(va.data(), vb.data(), va.size());
    VORTEX_CHECK(approx_eq(l2_sq, 2.0f * cdist, 1e-4f, 1e-4f));
    VORTEX_CHECK(approx_eq(l2_sq, 2.0f * (1.0f - dot), 1e-4f, 1e-4f));

    // In-place MutableVectorSpan normalization (FP16)
    EmbeddingVector emb16;
    VORTEX_CHECK(EmbeddingVector::from_span(VectorSpan(make_vector(128, 703)), VectorPrecision::FP16, emb16).ok());
    const float norm16 = normalize_l2(emb16.mutable_view());
    VORTEX_CHECK(norm16 > 0.0f);
    VORTEX_CHECK(approx_eq(l2_norm(emb16.view()), 1.0f, 5e-3f, 5e-3f));

    // Zero-vector normalization safely returns 0.0f without NaN
    std::vector<float> zero_vec(64, 0.0f);
    VORTEX_CHECK(normalize_l2(zero_vec) == 0.0f);
    VORTEX_CHECK(zero_vec[0] == 0.0f);

    std::cout << "[PASS] test_l2_normalization_and_metric_equivalence" << std::endl;
}

// ============================================================================
// Test 5: VectorTable & Zero-Copy MMapVectorTable Exact Top-K k-NN Search
// ============================================================================
void test_vector_table_and_mmap_exact_knn_search() {
    using namespace vortex;

    const auto dir = fresh_test_dir("knn_search");
    const uint32_t dims = 128;
    const size_t num_vecs = 256;
    const size_t k = 10;

    VectorTable table_fp32;
    VORTEX_CHECK(VectorTable::create(dims, VectorPrecision::FP32, table_fp32, num_vecs).ok());

    for (size_t i = 0; i < num_vecs; ++i) {
        auto v = make_vector(dims, 9000 + i);
        VORTEX_CHECK(table_fp32.append(static_cast<VectorId>(1000 + i), VectorSpan(v), 500 + i).ok());
    }

    // Plant exact duplicate at ID 1042 and near-duplicate at ID 1099 for deterministic top-2 check
    auto query_vec = make_vector(dims, 424242);
    VORTEX_CHECK(table_fp32.update(1042, VectorSpan(query_vec), 999).ok());
    auto near_vec = query_vec;
    near_vec[0] += 0.05f;
    VORTEX_CHECK(table_fp32.update(1099, VectorSpan(near_vec), 999).ok());

    // Convert to FP16 table and persist both to disk for zero-copy MMapVectorTable search
    VectorTable table_fp16;
    VORTEX_CHECK(table_fp32.convert_precision(VectorPrecision::FP16, table_fp16).ok());

    const auto path_fp32 = dir / "vectors_fp32.vtxvec";
    const auto path_fp16 = dir / "vectors_fp16.vtxvec";
    VORTEX_CHECK(table_fp32.save(path_fp32).ok());
    VORTEX_CHECK(table_fp16.save(path_fp16).ok());

    MMapVectorTable mmap_fp32;
    MMapVectorTable mmap_fp16;
    VORTEX_CHECK(mmap_fp32.open(path_fp32, true).ok());
    VORTEX_CHECK(mmap_fp16.open(path_fp16, true).ok());

    const VectorSpan query(query_vec);

    for (MetricType metric : {MetricType::L2Distance, MetricType::CosineSimilarity, MetricType::DotProduct}) {
        std::vector<VectorSearchResult> res_mem_simd;
        std::vector<VectorSearchResult> res_mem_scalar;
        std::vector<VectorSearchResult> res_mmap_simd;
        std::vector<float> batch_dists;

        VORTEX_CHECK(exact_knn_search(table_fp32, query, k, metric, res_mem_simd, SimdBackend::Auto).ok());
        VORTEX_CHECK(exact_knn_search(table_fp32, query, k, metric, res_mem_scalar, SimdBackend::Scalar).ok());
        VORTEX_CHECK(exact_knn_search(mmap_fp32, query, k, metric, res_mmap_simd, SimdBackend::Auto).ok());
        VORTEX_CHECK(compute_distances_batch(mmap_fp32, query, metric, batch_dists, false, SimdBackend::Auto).ok());

        VORTEX_CHECK(res_mem_simd.size() == k);
        VORTEX_CHECK(res_mem_scalar.size() == k);
        VORTEX_CHECK(res_mmap_simd.size() == k);
        VORTEX_CHECK(batch_dists.size() == num_vecs);

        // Verify exact ascending ordering & parity between Scalar, SIMD, and MMapVectorTable
        for (size_t i = 0; i < k; ++i) {
            VORTEX_CHECK(res_mem_simd[i].id == res_mem_scalar[i].id);
            VORTEX_CHECK(res_mem_simd[i].id == res_mmap_simd[i].id);
            VORTEX_CHECK(res_mem_simd[i].slot == res_mmap_simd[i].slot);
            VORTEX_CHECK(approx_eq(res_mem_simd[i].distance, res_mem_scalar[i].distance, 1e-4f, 1e-4f));
            VORTEX_CHECK(approx_eq(res_mem_simd[i].distance, batch_dists[res_mem_simd[i].slot], 1e-5f, 1e-5f));
            if (i > 0) {
                VORTEX_CHECK(res_mem_simd[i - 1].distance <= res_mem_simd[i].distance);
            }
        }

        // For L2 and Cosine, exact match (1042) must be #1 and near-duplicate (1099) must be #2
        if (metric == MetricType::L2Distance || metric == MetricType::CosineSimilarity) {
            VORTEX_CHECK(res_mem_simd[0].id == 1042);
            VORTEX_CHECK(approx_eq(res_mem_simd[0].distance, 0.0f, 1e-5f, 1e-5f));
            VORTEX_CHECK(res_mem_simd[1].id == 1099);
        }

        // Also test mixed FP32 query directly against zero-copy FP16 MMapVectorTable
        std::vector<VectorSearchResult> res_fp16_mmap;
        VORTEX_CHECK(exact_knn_search(mmap_fp16, query, k, metric, res_fp16_mmap, SimdBackend::Auto).ok());
        VORTEX_CHECK(res_fp16_mmap.size() == k);
        if (metric == MetricType::L2Distance || metric == MetricType::CosineSimilarity) {
            VORTEX_CHECK(res_fp16_mmap[0].id == 1042);
            VORTEX_CHECK(res_fp16_mmap[1].id == 1099);
        }
    }

    // Deterministic tie-breaking: identical vectors ordered by ascending VectorId
    VectorTable tie_table;
    VORTEX_CHECK(VectorTable::create(16, VectorPrecision::FP32, tie_table, 4).ok());
    auto identical = make_vector(16, 555);
    VORTEX_CHECK(tie_table.append(50, VectorSpan(identical)).ok());
    VORTEX_CHECK(tie_table.append(10, VectorSpan(identical)).ok());
    VORTEX_CHECK(tie_table.append(30, VectorSpan(identical)).ok());
    VORTEX_CHECK(tie_table.append(20, VectorSpan(identical)).ok());

    std::vector<VectorSearchResult> tie_hits;
    VORTEX_CHECK(exact_knn_search(tie_table, VectorSpan(identical), 3, MetricType::L2Distance, tie_hits).ok());
    VORTEX_CHECK(tie_hits.size() == 3);
    VORTEX_CHECK(tie_hits[0].id == 10);
    VORTEX_CHECK(tie_hits[1].id == 20);
    VORTEX_CHECK(tie_hits[2].id == 30);

    mmap_fp32.close();
    mmap_fp16.close();

    std::cout << "[PASS] test_vector_table_and_mmap_exact_knn_search" << std::endl;
}

// ============================================================================
// Test 6: Error Handling & Boundary Edge Cases
// ============================================================================
void test_error_handling_and_edge_cases() {
    using namespace vortex;

    auto v4 = make_vector(4, 1);
    auto v8 = make_vector(8, 2);
    float dist = 0.0f;

    // Empty spans
    VORTEX_CHECK(compute_distance_checked(VectorSpan{}, VectorSpan(v4), MetricType::L2Distance, dist).code() ==
                 StatusCode::InvalidArgument);
    VORTEX_CHECK(compute_distance_checked(VectorSpan(v4), VectorSpan{}, MetricType::L2Distance, dist).code() ==
                 StatusCode::InvalidArgument);

    // Dimension mismatch
    VORTEX_CHECK(compute_distance_checked(VectorSpan(v4), VectorSpan(v8), MetricType::CosineSimilarity, dist).code() ==
                 StatusCode::InvalidArgument);

    // Invalid MetricType
    VORTEX_CHECK(compute_distance_checked(
                     VectorSpan(v4), VectorSpan(v4), static_cast<MetricType>(99), dist)
                     .code() == StatusCode::InvalidArgument);

    // Unopened MMapVectorTable
    MMapVectorTable unopened;
    std::vector<VectorSearchResult> hits;
    std::vector<float> batch;
    VORTEX_CHECK(exact_knn_search(unopened, VectorSpan(v4), 5, MetricType::L2Distance, hits).code() ==
                 StatusCode::InvalidArgument);
    VORTEX_CHECK(compute_distances_batch(unopened, VectorSpan(v4), MetricType::L2Distance, batch).code() ==
                 StatusCode::InvalidArgument);

    // k == 0 and k > count()
    VectorTable tbl;
    VORTEX_CHECK(VectorTable::create(4, VectorPrecision::FP32, tbl, 2).ok());
    VORTEX_CHECK(tbl.append(1, VectorSpan(v4)).ok());
    VORTEX_CHECK(tbl.append(2, VectorSpan(v4)).ok());

    VORTEX_CHECK(exact_knn_search(tbl, VectorSpan(v4), 0, MetricType::L2Distance, hits).ok());
    VORTEX_CHECK(hits.empty());

    VORTEX_CHECK(exact_knn_search(tbl, VectorSpan(v4), 100, MetricType::L2Distance, hits).ok());
    VORTEX_CHECK(hits.size() == 2);

    // Wrong query dimension against table
    VORTEX_CHECK(exact_knn_search(tbl, VectorSpan(v8), 2, MetricType::L2Distance, hits).code() ==
                 StatusCode::InvalidArgument);
    VORTEX_CHECK(compute_distances_batch(tbl, VectorSpan(v8), MetricType::DotProduct, batch).code() ==
                 StatusCode::InvalidArgument);

    std::cout << "[PASS] test_error_handling_and_edge_cases" << std::endl;
}

// ============================================================================
// Test 7: High-Dimensional SIMD vs Scalar Throughput Benchmark
// ============================================================================
void test_simd_throughput_benchmark() {
    using namespace vortex;
    using Clock = std::chrono::steady_clock;

    const uint32_t dims = 768;
    const size_t num_vecs = 10000;

    VectorTable tbl_fp32;
    VORTEX_CHECK(VectorTable::create(dims, VectorPrecision::FP32, tbl_fp32, num_vecs).ok());
    for (size_t i = 0; i < num_vecs; ++i) {
        auto v = make_vector(dims, 100000 + i);
        VORTEX_CHECK(tbl_fp32.append(static_cast<VectorId>(i), VectorSpan(v)).ok());
    }

    auto q_vec = make_vector(dims, 777777);
    const VectorSpan query(q_vec);

    std::vector<float> dists_scalar;
    std::vector<float> dists_simd;

    const auto t0 = Clock::now();
    VORTEX_CHECK(compute_distances_batch(tbl_fp32, query, MetricType::L2Distance, dists_scalar, true, SimdBackend::Scalar).ok());
    const auto t1 = Clock::now();
    VORTEX_CHECK(compute_distances_batch(tbl_fp32, query, MetricType::L2Distance, dists_simd, true, SimdBackend::Auto).ok());
    const auto t2 = Clock::now();

    VORTEX_CHECK(dists_scalar.size() == num_vecs);
    VORTEX_CHECK(dists_simd.size() == num_vecs);
    for (size_t i = 0; i < num_vecs; ++i) {
        VORTEX_CHECK(approx_eq(dists_simd[i], dists_scalar[i], 1e-4f, 1e-4f));
    }

    const double scalar_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double simd_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double speedup = (simd_ms > 0.0) ? (scalar_ms / simd_ms) : 0.0;

    std::cout << std::fixed << std::setprecision(2)
              << "[PASS] test_simd_throughput_benchmark (10,000 x 768D L2^2: "
              << "Scalar=" << scalar_ms << "ms, "
              << simd_backend_name(active_simd_backend()) << "=" << simd_ms << "ms, "
              << "speedup=" << speedup << "x)" << std::endl;
}

} // namespace

int main() {
    std::cout << "=======================================================" << std::endl;
    std::cout << " VortexDB Day 16: SIMD-Accelerated Distance Metrics" << std::endl;
    std::cout << "=======================================================" << std::endl;

    test_cpu_feature_detection_and_backend_dispatch();
    test_fp32_cross_backend_parity_and_arbitrary_dimensions();
    test_fp16_and_mixed_precision_simd_kernels();
    test_l2_normalization_and_metric_equivalence();
    test_vector_table_and_mmap_exact_knn_search();
    test_error_handling_and_edge_cases();
    test_simd_throughput_benchmark();

    std::cout << "=======================================================" << std::endl;
    std::cout << " ALL DAY 16 SIMD DISTANCE METRICS TESTS PASSED!" << std::endl;
    std::cout << "=======================================================" << std::endl;
    return 0;
}
