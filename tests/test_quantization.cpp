#include "vortex/vortex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_set>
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
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day17_quantization_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

bool approx_eq(float a, float b, float rel_tol = 1e-4f, float abs_tol = 1e-4f) {
    if (std::isnan(a) || std::isnan(b)) {
        return false;
    }
    const float diff = std::abs(a - b);
    const float scale = (std::max)(std::abs(a), std::abs(b));
    return diff <= (std::max)(abs_tol, rel_tol * scale);
}

struct TestRng {
    uint64_t state;
    explicit TestRng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    // Uniform in [-1, 1]
    float next_signed() {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(u * 2.0 - 1.0);
    }

    // Approximate standard normal via CLT sum of 6 uniforms
    float next_normal() {
        float s = 0.0f;
        for (int i = 0; i < 6; ++i) {
            s += next_signed();
        }
        return s * 0.70710678f;
    }
};

// Build a realistic clustered dataset so approximate nearest neighbors have well-defined structure.
void build_clustered_table(
    uint32_t dims,
    size_t num_vectors,
    size_t num_clusters,
    uint64_t seed,
    vortex::VectorTable& out_table,
    std::vector<std::vector<float>>* out_centers = nullptr) {
    using namespace vortex;
    TestRng rng(seed);

    std::vector<std::vector<float>> centers(num_clusters, std::vector<float>(dims));
    for (size_t c = 0; c < num_clusters; ++c) {
        for (uint32_t d = 0; d < dims; ++d) {
            centers[c][d] = rng.next_signed() * 2.0f;
        }
    }
    if (out_centers != nullptr) {
        *out_centers = centers;
    }

    VORTEX_CHECK(VectorTable::create(dims, VectorPrecision::FP32, out_table, num_vectors).ok());
    std::vector<float> v(dims);
    for (size_t i = 0; i < num_vectors; ++i) {
        const size_t c = i % num_clusters;
        for (uint32_t d = 0; d < dims; ++d) {
            v[d] = centers[c][d] + rng.next_normal() * 0.22f;
        }
        VORTEX_CHECK(out_table.append(
            static_cast<VectorId>(1000 + i),
            VectorSpan(v.data(), dims),
            static_cast<Timestamp>(1700000000ull + i)).ok());
    }
}

double compute_recall_at_k(
    const std::vector<vortex::VectorSearchResult>& truth,
    const std::vector<vortex::VectorSearchResult>& approx) {
    if (truth.empty()) return 1.0;
    std::unordered_set<vortex::VectorId> gt_ids;
    gt_ids.reserve(truth.size());
    for (const auto& r : truth) {
        gt_ids.insert(r.id);
    }
    size_t hits = 0;
    for (const auto& r : approx) {
        if (gt_ids.find(r.id) != gt_ids.end()) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(truth.size());
}

void flip_byte_in_file(const std::filesystem::path& path, size_t offset) {
    std::fstream fs(path, std::ios::binary | std::ios::in | std::ios::out);
    VORTEX_CHECK(fs.is_open());
    fs.seekg(static_cast<std::streamoff>(offset));
    char b = 0;
    fs.read(&b, 1);
    VORTEX_CHECK(fs.good());
    b = static_cast<char>(static_cast<unsigned char>(b) ^ 0x5Au);
    fs.seekp(static_cast<std::streamoff>(offset));
    fs.write(&b, 1);
    fs.flush();
    VORTEX_CHECK(fs.good());
}

// ============================================================================
// Test 1: SQ8 Symmetric & Asymmetric Range Scaling, Quantile Clipping, Edges
// ============================================================================
void test_sq8_symmetric_and_asymmetric_accuracy() {
    using namespace vortex;

    // 1A. Symmetric per-dimension scaling: exact zero at code 128, exact +/-max at 1/255
    {
        ScalarQuantizerConfig cfg{};
        cfg.dimensions = 4;
        cfg.mode = ScalarQuantizationMode::Symmetric;
        cfg.per_dimension = true;

        ScalarQuantizer sq;
        VORTEX_CHECK(ScalarQuantizer::create(cfg, sq).ok());

        // dim0 in [-2, +2], dim1 in [-10, +5] (max_abs=10), dim2 all 0.0, dim3 in [-0.5, +0.5]
        const std::vector<float> train_data = {
            -2.0f, -10.0f, 0.0f, -0.5f,
             0.0f,   0.0f, 0.0f,  0.0f,
             2.0f,   5.0f, 0.0f,  0.5f,
             1.0f,  -2.5f, 0.0f,  0.25f
        };
        VORTEX_CHECK(sq.train(train_data, 4).ok());
        VORTEX_CHECK(sq.is_trained());

        // Exact zero vector maps to code 128 and decodes to exact 0.0f
        const std::vector<float> zero_vec = {0.0f, 0.0f, 0.0f, 0.0f};
        std::vector<uint8_t> code(4);
        std::vector<float> decoded(4);
        VORTEX_CHECK(sq.encode(VectorSpan(zero_vec), code).ok());
        for (uint8_t c : code) {
            VORTEX_CHECK(c == 128u);
        }
        VORTEX_CHECK(sq.decode(code, decoded).ok());
        for (float v : decoded) {
            VORTEX_CHECK(v == 0.0f);
        }

        // Extremes map to 1 (-max_abs) and 255 (+max_abs)
        const std::vector<float> extreme_vec = {-2.0f, 10.0f, 0.0f, 0.5f};
        VORTEX_CHECK(sq.encode(VectorSpan(extreme_vec), code).ok());
        VORTEX_CHECK(code[0] == 1u);
        VORTEX_CHECK(code[1] == 255u);
        VORTEX_CHECK(code[2] == 128u);
        VORTEX_CHECK(code[3] == 255u);
        VORTEX_CHECK(sq.decode(code, decoded).ok());
        VORTEX_CHECK(approx_eq(decoded[0], -2.0f, 1e-5f, 1e-5f));
        VORTEX_CHECK(approx_eq(decoded[1], 10.0f, 1e-5f, 1e-5f));
        VORTEX_CHECK(decoded[2] == 0.0f);
        VORTEX_CHECK(approx_eq(decoded[3], 0.5f, 1e-5f, 1e-5f));

        // Reconstruction error bounded by <= scale / 2 for every in-range sample
        const std::vector<float> probe = {1.234f, -6.789f, 0.0f, -0.312f};
        VORTEX_CHECK(sq.encode(VectorSpan(probe), code).ok());
        VORTEX_CHECK(sq.decode(code, decoded).ok());
        for (size_t d = 0; d < 4; ++d) {
            const float max_err = sq.scales()[d] * 0.5f + 1e-5f;
            VORTEX_CHECK(std::abs(decoded[d] - probe[d]) <= max_err);
        }
    }

    // 1B. Asymmetric min-max scaling on positively shifted distribution + constant dim
    {
        ScalarQuantizerConfig cfg{};
        cfg.dimensions = 3;
        cfg.mode = ScalarQuantizationMode::Asymmetric;
        cfg.per_dimension = true;

        ScalarQuantizer sq;
        VORTEX_CHECK(ScalarQuantizer::create(cfg, sq).ok());

        const std::vector<float> train_data = {
            10.0f, -5.0f, 42.5f,
            20.0f,  5.0f, 42.5f,
            15.0f,  0.0f, 42.5f
        };
        VORTEX_CHECK(sq.train(train_data, 3).ok());

        std::vector<uint8_t> code(3);
        std::vector<float> decoded(3);
        const std::vector<float> lo = {10.0f, -5.0f, 42.5f};
        VORTEX_CHECK(sq.encode(VectorSpan(lo), code).ok());
        VORTEX_CHECK(code[0] == 0u && code[1] == 0u && code[2] == 0u);
        VORTEX_CHECK(sq.decode(code, decoded).ok());
        VORTEX_CHECK(approx_eq(decoded[0], 10.0f));
        VORTEX_CHECK(approx_eq(decoded[1], -5.0f));
        VORTEX_CHECK(approx_eq(decoded[2], 42.5f));

        const std::vector<float> hi = {20.0f, 5.0f, 42.5f};
        VORTEX_CHECK(sq.encode(VectorSpan(hi), code).ok());
        VORTEX_CHECK(code[0] == 255u && code[1] == 255u && code[2] == 0u);
        VORTEX_CHECK(sq.decode(code, decoded).ok());
        VORTEX_CHECK(approx_eq(decoded[0], 20.0f));
        VORTEX_CHECK(approx_eq(decoded[1], 5.0f));
        VORTEX_CHECK(approx_eq(decoded[2], 42.5f));
    }

    // 1C. Outlier-resistant quantile clipping vs unclipped SQ8
    {
        constexpr uint32_t dims = 16;
        constexpr size_t n = 200;
        TestRng rng(1701);
        std::vector<float> data(n * dims);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = rng.next_signed(); // in [-1, 1]
        }
        // Inject 2 extreme outliers (+1000) per dimension
        for (uint32_t d = 0; d < dims; ++d) {
            data[0 * dims + d] = 1000.0f;
            data[1 * dims + d] = -1000.0f;
        }

        ScalarQuantizer sq_full, sq_clipped;
        ScalarQuantizerConfig cfg_full{dims, ScalarQuantizationMode::Symmetric, true, 1.0f, SimdBackend::Auto};
        ScalarQuantizerConfig cfg_clip{dims, ScalarQuantizationMode::Symmetric, true, 0.98f, SimdBackend::Auto};
        VORTEX_CHECK(ScalarQuantizer::create(cfg_full, sq_full).ok());
        VORTEX_CHECK(ScalarQuantizer::create(cfg_clip, sq_clipped).ok());
        VORTEX_CHECK(sq_full.train(data, n).ok());
        VORTEX_CHECK(sq_clipped.train(data, n).ok());

        // Compare inlier MSE (rows 2..n-1)
        double mse_full = 0.0, mse_clip = 0.0;
        std::vector<uint8_t> code(dims);
        std::vector<float> dec(dims);
        for (size_t i = 2; i < n; ++i) {
            const VectorSpan v(data.data() + i * dims, dims);
            VORTEX_CHECK(sq_full.encode(v, code).ok());
            VORTEX_CHECK(sq_full.decode(code, dec).ok());
            mse_full += l2_squared_fp32(v.as_fp32().data(), dec.data(), dims);

            VORTEX_CHECK(sq_clipped.encode(v, code).ok());
            VORTEX_CHECK(sq_clipped.decode(code, dec).ok());
            mse_clip += l2_squared_fp32(v.as_fp32().data(), dec.data(), dims);
        }
        VORTEX_CHECK(mse_clip * 100.0 < mse_full);
    }

    // 1D. Uniform manual range & FP16 VectorSpan encoding support
    {
        ScalarQuantizerConfig cfg{8, ScalarQuantizationMode::Symmetric, false, 1.0f, SimdBackend::Auto};
        ScalarQuantizer sq;
        VORTEX_CHECK(ScalarQuantizer::create(cfg, sq).ok());
        VORTEX_CHECK(sq.set_uniform_range(-1.0f, 1.0f).ok());

        const std::vector<float> vals = {-1.0f, -0.5f, 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, -0.25f};
        EmbeddingVector fp16_vec;
        VORTEX_CHECK(EmbeddingVector::from_span(VectorSpan(vals), VectorPrecision::FP16, fp16_vec).ok());
        std::vector<uint8_t> code_fp32(8), code_fp16(8);
        VORTEX_CHECK(sq.encode(VectorSpan(vals), code_fp32).ok());
        VORTEX_CHECK(sq.encode(fp16_vec.view(), code_fp16).ok());
        VORTEX_CHECK(code_fp32 == code_fp16);
    }

    std::cout << "  [PASS] test_sq8_symmetric_and_asymmetric_accuracy" << std::endl;
}

// ============================================================================
// Test 2: SQ8 SIMD ADC Cross-Backend Parity & 4x Memory Compression
// ============================================================================
void test_sq8_simd_adc_cross_backend_parity() {
    using namespace vortex;

    const std::vector<SimdBackend> candidates = {
        SimdBackend::Scalar,
        SimdBackend::SSE2,
        SimdBackend::AVX2,
        SimdBackend::AVX2_FMA,
        SimdBackend::NEON
    };
    std::vector<SimdBackend> supported;
    for (SimdBackend b : candidates) {
        if (is_backend_supported(b)) {
            supported.push_back(b);
        }
    }

    const std::vector<uint32_t> test_dims = {1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 128, 131};
    TestRng rng(1702);

    for (uint32_t dims : test_dims) {
        constexpr size_t train_n = 32;
        std::vector<float> flat(train_n * dims);
        for (float& x : flat) {
            x = rng.next_signed() * 3.0f;
        }

        ScalarQuantizer sq;
        ScalarQuantizerConfig cfg{dims, ScalarQuantizationMode::Symmetric, true, 1.0f, SimdBackend::Auto};
        VORTEX_CHECK(ScalarQuantizer::create(cfg, sq).ok());
        VORTEX_CHECK(sq.train(flat, train_n).ok());

        std::vector<float> q(dims), x_a(dims), x_b(dims), dec_a(dims), dec_b(dims);
        for (uint32_t d = 0; d < dims; ++d) {
            q[d] = rng.next_signed() * 2.5f;
            x_a[d] = rng.next_signed() * 2.5f;
            x_b[d] = rng.next_signed() * 2.5f;
        }
        std::vector<uint8_t> code_a(dims), code_b(dims);
        VORTEX_CHECK(sq.encode(VectorSpan(x_a), code_a).ok());
        VORTEX_CHECK(sq.encode(VectorSpan(x_b), code_b).ok());
        VORTEX_CHECK(sq.decode(code_a, dec_a).ok());
        VORTEX_CHECK(sq.decode(code_b, dec_b).ok());

        const float ref_l2sq = l2_squared_fp32(q.data(), dec_a.data(), dims, SimdBackend::Scalar);
        const float ref_dot = dot_product_fp32(q.data(), dec_a.data(), dims, SimdBackend::Scalar);
        const float ref_cos = cosine_distance_fp32(q.data(), dec_a.data(), dims, SimdBackend::Scalar);

        for (SimdBackend b : supported) {
            const float got_l2sq = sq.asymmetric_l2_squared(q.data(), code_a.data(), b);
            const float got_dot = sq.asymmetric_dot_product(q.data(), code_a.data(), b);
            const float got_cos = sq.asymmetric_cosine_distance(q.data(), code_a.data(), b);
            VORTEX_CHECK(approx_eq(got_l2sq, ref_l2sq, 1e-4f, 1e-3f));
            VORTEX_CHECK(approx_eq(got_dot, ref_dot, 1e-4f, 1e-3f));
            VORTEX_CHECK(approx_eq(got_cos, ref_cos, 1e-4f, 1e-4f));
        }

        // Verify Symmetric Distance Computation (code_a vs code_b) matches decoded FP32 distance
        const float ref_sym_l2sq = l2_squared_fp32(dec_a.data(), dec_b.data(), dims, SimdBackend::Scalar);
        const float ref_sym_dot = dot_product_fp32(dec_a.data(), dec_b.data(), dims, SimdBackend::Scalar);
        VORTEX_CHECK(approx_eq(sq.symmetric_l2_squared(code_a.data(), code_b.data()), ref_sym_l2sq, 1e-4f, 1e-3f));
        VORTEX_CHECK(approx_eq(sq.symmetric_dot_product(code_a.data(), code_b.data()), ref_sym_dot, 1e-4f, 1e-3f));
    }

    // Verify exact 4x payload compression on ScalarQuantizedTable
    VectorTable raw;
    build_clustered_table(128, 256, 8, 1703, raw);
    ScalarQuantizedTable sq_table;
    ScalarQuantizerConfig cfg{128, ScalarQuantizationMode::Symmetric, true, 1.0f, SimdBackend::Auto};
    VORTEX_CHECK(ScalarQuantizedTable::build_from(raw, cfg, sq_table).ok());

    const QuantizationStats st = sq_table.stats();
    VORTEX_CHECK(st.vector_count == 256);
    VORTEX_CHECK(st.dimensions == 128);
    VORTEX_CHECK(st.code_bytes_per_vector == 128);
    VORTEX_CHECK(st.raw_fp32_bytes == 256u * 128u * 4u);
    VORTEX_CHECK(st.compressed_codes_bytes == 256u * 128u);
    VORTEX_CHECK(std::abs(st.compression_ratio - 4.0) < 1e-9);
    VORTEX_CHECK(std::abs(st.ram_savings_ratio - 0.75) < 1e-9);

    std::cout << "  [PASS] test_sq8_simd_adc_cross_backend_parity (verified across "
              << supported.size() << " ISA backend(s), 4.0x compression)" << std::endl;
}

// ============================================================================
// Test 3: Product Quantization (PQ8 & PQ4), Exact ADC/SDC Oracle & Residuals
// ============================================================================
void test_pq_kmeans_compression_and_adc_oracle() {
    using namespace vortex;

    // 3A. PQ8 (D=64, M=32, 8-bit -> exact 8x compression) + ADC/SDC mathematical equivalence
    {
        VectorTable raw;
        std::vector<std::vector<float>> centers;
        build_clustered_table(64, 400, 12, 1704, raw, &centers);

        ProductQuantizerConfig cfg{};
        cfg.dimensions = 64;
        cfg.num_subspaces = 32; // d_s = 2, code_size = 32B vs 256B = 8x compression
        cfg.bits_per_code = 8;
        cfg.max_kmeans_iterations = 20;
        cfg.seed = 0x17171717ull;

        ProductQuantizedTable pq_table;
        ProductQuantizerTrainingStats train_stats{};
        VORTEX_CHECK(ProductQuantizedTable::build_from(raw, cfg, pq_table, &train_stats).ok());

        VORTEX_CHECK(train_stats.samples_used == 400);
        VORTEX_CHECK(train_stats.subspaces_trained == 32);
        VORTEX_CHECK(train_stats.avg_reconstruction_mse >= 0.0);
        VORTEX_CHECK(train_stats.avg_reconstruction_mse < 0.05);

        const QuantizationStats st = pq_table.stats();
        VORTEX_CHECK(st.code_bytes_per_vector == 32);
        VORTEX_CHECK(std::abs(st.compression_ratio - 8.0) < 1e-9);
        VORTEX_CHECK(std::abs(st.ram_savings_ratio - 0.875) < 1e-9);

        // Verify deterministic reproducibility (same seed -> identical codebooks and codes)
        ProductQuantizedTable pq_table_repeat;
        VORTEX_CHECK(ProductQuantizedTable::build_from(raw, cfg, pq_table_repeat).ok());
        VORTEX_CHECK(pq_table.quantizer().raw_codebook().size() ==
                     pq_table_repeat.quantizer().raw_codebook().size());
        for (size_t i = 0; i < pq_table.quantizer().raw_codebook().size(); ++i) {
            VORTEX_CHECK(pq_table.quantizer().raw_codebook()[i] ==
                         pq_table_repeat.quantizer().raw_codebook()[i]);
        }
        for (size_t i = 0; i < 16; ++i) {
            const auto c1 = pq_table.code_at(i);
            const auto c2 = pq_table_repeat.code_at(i);
            VORTEX_CHECK(std::equal(c1.begin(), c1.end(), c2.begin(), c2.end()));
        }

        // Exact mathematical parity: PQ ADC with lookup table == compute_distance(query, pq.decode(code))
        const ProductQuantizer& pq = pq_table.quantizer();
        const VectorSpan query = raw.get_by_slot(7);
        const std::vector<MetricType> metrics = {
            MetricType::L2Distance,
            MetricType::DotProduct,
            MetricType::CosineSimilarity
        };

        std::vector<float> decoded(64);
        for (MetricType m : metrics) {
            PqDistanceTable lut;
            VORTEX_CHECK(pq.build_distance_table(query, m, lut).ok());
            VORTEX_CHECK(lut.valid());

            for (size_t slot = 0; slot < 32; ++slot) {
                const auto code = pq_table.code_at(slot);
                VORTEX_CHECK(pq.decode(code, decoded).ok());
                const float adc_dist = pq.asymmetric_distance_with_table(lut, code.data(), false);
                const float oracle_dist = compute_distance(query, VectorSpan(decoded), m, false);
                VORTEX_CHECK(approx_eq(adc_dist, oracle_dist, 1e-4f, 1e-4f));
            }
        }

        // Zero query cosine edge case returns 1.0f
        std::vector<float> zero_q(64, 0.0f);
        PqDistanceTable zero_lut;
        VORTEX_CHECK(pq.build_distance_table(VectorSpan(zero_q), MetricType::CosineSimilarity, zero_lut).ok());
        VORTEX_CHECK(zero_lut.query_is_zero);
        VORTEX_CHECK(pq.asymmetric_distance_with_table(zero_lut, pq_table.code_at(0).data()) == 1.0f);

        // Verify Symmetric Distance Computation (SDC) matches L2^2 of decoded vectors
        ProductQuantizer pq_sdc = pq;
        VORTEX_CHECK(!pq_sdc.has_sdc_tables());
        VORTEX_CHECK(pq_sdc.precompute_sdc_tables().ok());
        VORTEX_CHECK(pq_sdc.has_sdc_tables());
        std::vector<float> dec_a(64), dec_b(64);
        for (size_t a = 0; a < 10; ++a) {
            VORTEX_CHECK(pq_sdc.decode(pq_table.code_at(a), dec_a).ok());
            for (size_t b = 0; b < 10; ++b) {
                VORTEX_CHECK(pq_sdc.decode(pq_table.code_at(b), dec_b).ok());
                const float sdc = pq_sdc.symmetric_l2_squared(
                    pq_table.code_at(a).data(), pq_table.code_at(b).data());
                const float exact_l2sq = l2_squared_fp32(dec_a.data(), dec_b.data(), 64);
                VORTEX_CHECK(approx_eq(sdc, exact_l2sq, 1e-4f, 1e-3f));
            }
        }
    }

    // 3B. PQ4 packed 4-bit nibbles (odd subspace count M=5, D=20 -> code_size=3B -> 26.67x)
    {
        VectorTable raw;
        build_clustered_table(20, 120, 6, 1705, raw);

        ProductQuantizerConfig cfg{};
        cfg.dimensions = 20;
        cfg.num_subspaces = 5; // odd M tests nibble padding & odd tail in ADC/SDC
        cfg.bits_per_code = 4; // 16 centroids/subspace, 2 codes per byte -> ceil(5/2) = 3 bytes
        cfg.max_kmeans_iterations = 20;

        ProductQuantizedTable pq4_table;
        VORTEX_CHECK(ProductQuantizedTable::build_from(raw, cfg, pq4_table).ok());
        VORTEX_CHECK(pq4_table.code_size() == 3);
        VORTEX_CHECK(pq4_table.quantizer().centroids_per_subspace() == 16);

        const ProductQuantizer& pq4 = pq4_table.quantizer();
        const VectorSpan q = raw.get_by_slot(3);
        std::vector<float> dec(20);
        for (MetricType m : {MetricType::L2Distance, MetricType::DotProduct, MetricType::CosineSimilarity}) {
            PqDistanceTable lut;
            VORTEX_CHECK(pq4.build_distance_table(q, m, lut).ok());
            for (size_t s = 0; s < 20; ++s) {
                VORTEX_CHECK(pq4.decode(pq4_table.code_at(s), dec).ok());
                const float got = pq4.asymmetric_distance_with_table(lut, pq4_table.code_at(s).data());
                const float ref = compute_distance(q, VectorSpan(dec), m);
                VORTEX_CHECK(approx_eq(got, ref, 1e-4f, 1e-4f));
            }
        }

        ProductQuantizer pq4_sdc = pq4;
        VORTEX_CHECK(pq4_sdc.precompute_sdc_tables().ok());
        std::vector<float> dec_a(20), dec_b(20);
        VORTEX_CHECK(pq4_sdc.decode(pq4_table.code_at(1), dec_a).ok());
        VORTEX_CHECK(pq4_sdc.decode(pq4_table.code_at(4), dec_b).ok());
        VORTEX_CHECK(approx_eq(
            pq4_sdc.symmetric_l2_squared(pq4_table.code_at(1).data(), pq4_table.code_at(4).data()),
            l2_squared_fp32(dec_a.data(), dec_b.data(), 20), 1e-4f, 1e-3f));
    }

    // 3C. IVF-PQ Residual Encoding/Decoding reduces distortion dramatically over raw PQ
    {
        constexpr uint32_t dims = 32;
        TestRng rng(1706);
        std::vector<float> coarse_center(dims);
        for (uint32_t d = 0; d < dims; ++d) {
            coarse_center[d] = rng.next_signed() * 20.0f; // large cluster offset
        }

        std::vector<float> residuals(128 * dims);
        std::vector<float> full_vecs(128 * dims);
        for (size_t i = 0; i < 128; ++i) {
            for (uint32_t d = 0; d < dims; ++d) {
                const float r = rng.next_normal() * 0.25f;
                residuals[i * dims + d] = r;
                full_vecs[i * dims + d] = coarse_center[d] + r;
            }
        }

        ProductQuantizer pq_res;
        ProductQuantizerConfig cfg{dims, 8, 4, 20, 1e-4f, 65536, 99ull, SimdBackend::Auto};
        VORTEX_CHECK(ProductQuantizer::create(cfg, pq_res).ok());
        VORTEX_CHECK(pq_res.train(residuals, 128).ok());

        std::vector<uint8_t> code(pq_res.code_size());
        std::vector<float> reconstructed(dims);
        double max_rel_err = 0.0;
        for (size_t i = 0; i < 16; ++i) {
            const VectorSpan orig(full_vecs.data() + i * dims, dims);
            VORTEX_CHECK(pq_res.encode_residual(orig, VectorSpan(coarse_center), code).ok());
            VORTEX_CHECK(pq_res.decode_residual(code, VectorSpan(coarse_center), reconstructed).ok());
            const float err = l2_distance_fp32(orig.as_fp32().data(), reconstructed.data(), dims);
            const float norm = l2_norm_fp32(orig.as_fp32().data(), dims);
            max_rel_err = (std::max)(max_rel_err, static_cast<double>(err / norm));
        }
        VORTEX_CHECK(max_rel_err < 0.05);
    }

    // 3D. Small dataset edge case: N < Ks (e.g. 12 vectors with Ks = 256) converges without NaN
    {
        VectorTable tiny;
        build_clustered_table(16, 12, 3, 1707, tiny);
        ProductQuantizerConfig cfg{16, 4, 8, 10, 1e-4f, 65536, 42ull, SimdBackend::Auto};
        ProductQuantizedTable pq_tiny;
        VORTEX_CHECK(ProductQuantizedTable::build_from(tiny, cfg, pq_tiny).ok());
        std::vector<float> dec(16);
        for (size_t i = 0; i < tiny.count(); ++i) {
            VORTEX_CHECK(pq_tiny.reconstruct(i, dec).ok());
            const float err = l2_distance_fp32(tiny.get_by_slot(i).as_fp32().data(), dec.data(), 16);
            VORTEX_CHECK(err < 1e-4f);
        }
    }

    std::cout << "  [PASS] test_pq_kmeans_compression_and_adc_oracle (8x PQ8, 26.7x PQ4, SDC & residuals)"
              << std::endl;
}

// ============================================================================
// Test 4: SQ8 & PQ Recall@10 + Exact SIMD Re-Ranking (VectorTable & MMapVectorTable)
// ============================================================================
void test_sq8_and_pq_recall_and_reranking() {
    using namespace vortex;

    constexpr uint32_t dims = 64;
    constexpr size_t n = 1000;
    constexpr size_t k = 10;
    constexpr size_t num_queries = 25;

    VectorTable exact_table;
    std::vector<std::vector<float>> centers;
    build_clustered_table(dims, n, 20, 1708, exact_table, &centers);

    // Also persist to MMapVectorTable to verify zero-copy mmap build + rerank integration
    const auto dir = fresh_test_dir("recall");
    const auto mmap_path = dir / "exact.vtxvec";
    VORTEX_CHECK(exact_table.save(mmap_path).ok());
    MMapVectorTable mmap_table;
    VORTEX_CHECK(mmap_table.open(mmap_path, true).ok());

    ScalarQuantizedTable sq_table;
    ScalarQuantizerConfig sq_cfg{dims, ScalarQuantizationMode::Symmetric, true, 1.0f, SimdBackend::Auto};
    VORTEX_CHECK(ScalarQuantizedTable::build_from(mmap_table, sq_cfg, sq_table).ok());

    ProductQuantizedTable pq_table;
    ProductQuantizerConfig pq_cfg{};
    pq_cfg.dimensions = dims;
    pq_cfg.num_subspaces = 16; // d_s = 4, 16 bytes/vec -> 16x compression vs FP32!
    pq_cfg.bits_per_code = 8;
    pq_cfg.max_kmeans_iterations = 20;
    pq_cfg.seed = 1709ull;
    VORTEX_CHECK(ProductQuantizedTable::build_from(mmap_table, pq_cfg, pq_table).ok());
    VORTEX_CHECK(std::abs(pq_table.stats().compression_ratio - 16.0) < 1e-9);

    TestRng q_rng(1710);
    std::vector<std::vector<float>> queries(num_queries, std::vector<float>(dims));
    for (size_t qi = 0; qi < num_queries; ++qi) {
        const auto& c = centers[qi % centers.size()];
        for (uint32_t d = 0; d < dims; ++d) {
            queries[qi][d] = c[d] + q_rng.next_normal() * 0.25f;
        }
    }

    for (MetricType metric : {MetricType::L2Distance, MetricType::CosineSimilarity, MetricType::DotProduct}) {
        double sq_raw_sum = 0.0;
        double sq_rerank_sum = 0.0;
        double pq_raw_sum = 0.0;
        double pq_rerank_sum = 0.0;

        for (size_t qi = 0; qi < num_queries; ++qi) {
            const VectorSpan q(queries[qi]);
            std::vector<VectorSearchResult> truth, sq_raw, sq_rr, pq_raw, pq_rr;

            VORTEX_CHECK(exact_knn_search(exact_table, q, k, metric, truth).ok());
            VORTEX_CHECK(sq_table.search(q, k, metric, sq_raw).ok());
            VORTEX_CHECK(sq_table.search_and_rerank(q, k, 4, metric, exact_table, sq_rr).ok());
            VORTEX_CHECK(pq_table.search(q, k, metric, pq_raw).ok());
            VORTEX_CHECK(pq_table.search_and_rerank(q, k, 8, metric, mmap_table, pq_rr).ok());

            VORTEX_CHECK(sq_raw.size() == k);
            VORTEX_CHECK(sq_rr.size() == k);
            VORTEX_CHECK(pq_raw.size() == k);
            VORTEX_CHECK(pq_rr.size() == k);

            // Results must be sorted in ascending canonical distance order
            for (size_t j = 1; j < k; ++j) {
                VORTEX_CHECK(sq_raw[j - 1].distance <= sq_raw[j].distance);
                VORTEX_CHECK(sq_rr[j - 1].distance <= sq_rr[j].distance);
                VORTEX_CHECK(pq_raw[j - 1].distance <= pq_raw[j].distance);
                VORTEX_CHECK(pq_rr[j - 1].distance <= pq_rr[j].distance);
            }

            sq_raw_sum += compute_recall_at_k(truth, sq_raw);
            sq_rerank_sum += compute_recall_at_k(truth, sq_rr);
            pq_raw_sum += compute_recall_at_k(truth, pq_raw);
            pq_rerank_sum += compute_recall_at_k(truth, pq_rr);
        }

        const double sq_raw_rec = sq_raw_sum / static_cast<double>(num_queries);
        const double sq_rr_rec = sq_rerank_sum / static_cast<double>(num_queries);
        const double pq_raw_rec = pq_raw_sum / static_cast<double>(num_queries);
        const double pq_rr_rec = pq_rerank_sum / static_cast<double>(num_queries);

        VORTEX_CHECK(sq_raw_rec >= 0.90);
        VORTEX_CHECK(sq_rr_rec >= 0.98);
        VORTEX_CHECK(pq_raw_rec >= 0.55);
        VORTEX_CHECK(pq_rr_rec >= 0.92);
    }

    mmap_table.close();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::cout << "  [PASS] test_sq8_and_pq_recall_and_reranking (L2 / Cosine / DotProduct over 1,000x64d)"
              << std::endl;
}

// ============================================================================
// Test 5: Binary Persistence (.vtxsq8 & .vtxpq) & CRC32-C Corruption Detection
// ============================================================================
void test_binary_persistence_and_corruption_detection() {
    using namespace vortex;

    const auto dir = fresh_test_dir("persistence");
    VectorTable raw;
    build_clustered_table(32, 150, 8, 1711, raw);

    // 5A. SQ8 standalone codec & table persistence
    {
        ScalarQuantizedTable sq_table;
        ScalarQuantizerConfig cfg{32, ScalarQuantizationMode::Symmetric, true, 1.0f, SimdBackend::Auto};
        VORTEX_CHECK(ScalarQuantizedTable::build_from(raw, cfg, sq_table).ok());

        // Standalone quantizer serialize/deserialize + corruption
        std::vector<uint8_t> sq_blob;
        VORTEX_CHECK(sq_table.quantizer().serialize(sq_blob).ok());
        ScalarQuantizer sq_restored;
        VORTEX_CHECK(ScalarQuantizer::deserialize(sq_blob, sq_restored).ok());
        VORTEX_CHECK(sq_restored.dimensions() == 32);
        VORTEX_CHECK(std::equal(
            sq_table.quantizer().scales().begin(), sq_table.quantizer().scales().end(),
            sq_restored.scales().begin(), sq_restored.scales().end()));

        std::vector<uint8_t> corrupted_blob = sq_blob;
        corrupted_blob[24] ^= 0xFFu;
        ScalarQuantizer bad_sq;
        VORTEX_CHECK(ScalarQuantizer::deserialize(corrupted_blob, bad_sq).code() == StatusCode::Corruption);

        // Full .vtxsq8 file persistence
        const auto sq_path = dir / "vectors.vtxsq8";
        VORTEX_CHECK(sq_table.save(sq_path).ok());

        ScalarQuantizedTable sq_loaded;
        VORTEX_CHECK(ScalarQuantizedTable::load(sq_path, sq_loaded, true).ok());
        VORTEX_CHECK(sq_loaded.count() == sq_table.count());
        VORTEX_CHECK(sq_loaded.dimensions() == sq_table.dimensions());

        for (size_t i = 0; i < sq_table.count(); ++i) {
            VORTEX_CHECK(sq_loaded.id_at(i) == sq_table.id_at(i));
            VORTEX_CHECK(sq_loaded.timestamp_at(i) == sq_table.timestamp_at(i));
            const auto a = sq_table.code_at(i);
            const auto b = sq_loaded.code_at(i);
            VORTEX_CHECK(std::equal(a.begin(), a.end(), b.begin(), b.end()));
        }

        std::vector<VectorSearchResult> r1, r2;
        VORTEX_CHECK(sq_table.search(raw.get_by_slot(5), 5, MetricType::L2Distance, r1).ok());
        VORTEX_CHECK(sq_loaded.search(raw.get_by_slot(5), 5, MetricType::L2Distance, r2).ok());
        VORTEX_CHECK(r1.size() == r2.size());
        for (size_t i = 0; i < r1.size(); ++i) {
            VORTEX_CHECK(r1[i].id == r2[i].id);
            VORTEX_CHECK(r1[i].distance == r2[i].distance);
        }

        // Flip a byte in the code payload -> CRC check must fail with Corruption
        const size_t file_sz = static_cast<size_t>(std::filesystem::file_size(sq_path));
        flip_byte_in_file(sq_path, file_sz / 2);
        ScalarQuantizedTable sq_bad;
        VORTEX_CHECK(ScalarQuantizedTable::load(sq_path, sq_bad, true).code() == StatusCode::Corruption);
    }

    // 5B. PQ standalone codec & table persistence
    {
        ProductQuantizedTable pq_table;
        ProductQuantizerConfig cfg{32, 8, 8, 15, 1e-4f, 65536, 1712ull, SimdBackend::Auto};
        VORTEX_CHECK(ProductQuantizedTable::build_from(raw, cfg, pq_table).ok());

        std::vector<uint8_t> pq_blob;
        VORTEX_CHECK(pq_table.quantizer().serialize(pq_blob).ok());
        ProductQuantizer pq_restored;
        VORTEX_CHECK(ProductQuantizer::deserialize(pq_blob, pq_restored).ok());
        VORTEX_CHECK(pq_restored.num_subspaces() == 8);
        VORTEX_CHECK(pq_restored.code_size() == 8);
        VORTEX_CHECK(std::equal(
            pq_table.quantizer().raw_codebook().begin(), pq_table.quantizer().raw_codebook().end(),
            pq_restored.raw_codebook().begin(), pq_restored.raw_codebook().end()));

        std::vector<uint8_t> bad_blob = pq_blob;
        bad_blob[40] ^= 0x01u;
        ProductQuantizer bad_pq;
        VORTEX_CHECK(ProductQuantizer::deserialize(bad_blob, bad_pq).code() == StatusCode::Corruption);

        const auto pq_path = dir / "vectors.vtxpq";
        VORTEX_CHECK(pq_table.save(pq_path).ok());

        ProductQuantizedTable pq_loaded;
        VORTEX_CHECK(ProductQuantizedTable::load(pq_path, pq_loaded, true).ok());
        VORTEX_CHECK(pq_loaded.count() == pq_table.count());
        VORTEX_CHECK(pq_loaded.code_size() == pq_table.code_size());

        std::vector<VectorSearchResult> r1, r2;
        VORTEX_CHECK(pq_table.search(raw.get_by_slot(9), 5, MetricType::CosineSimilarity, r1).ok());
        VORTEX_CHECK(pq_loaded.search(raw.get_by_slot(9), 5, MetricType::CosineSimilarity, r2).ok());
        VORTEX_CHECK(r1.size() == r2.size());
        for (size_t i = 0; i < r1.size(); ++i) {
            VORTEX_CHECK(r1[i].id == r2[i].id);
            VORTEX_CHECK(approx_eq(r1[i].distance, r2[i].distance, 1e-6f, 1e-6f));
        }

        // Corrupt a byte in .vtxpq file -> must fail CRC32-C verification
        const size_t pq_sz = static_cast<size_t>(std::filesystem::file_size(pq_path));
        flip_byte_in_file(pq_path, pq_sz - 12);
        ProductQuantizedTable pq_bad;
        VORTEX_CHECK(ProductQuantizedTable::load(pq_path, pq_bad, true).code() == StatusCode::Corruption);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::cout << "  [PASS] test_binary_persistence_and_corruption_detection (.vtxsq8 & .vtxpq CRC32-C)"
              << std::endl;
}

// ============================================================================
// Test 6: Error Handling, Validation & Edge Cases
// ============================================================================
void test_error_handling_and_edge_cases() {
    using namespace vortex;

    // Invalid SQ8 configs
    ScalarQuantizer sq;
    VORTEX_CHECK(ScalarQuantizer::create({0, ScalarQuantizationMode::Symmetric, true, 1.0f, SimdBackend::Auto}, sq).code()
                 == StatusCode::InvalidArgument);
    VORTEX_CHECK(ScalarQuantizer::create({8, ScalarQuantizationMode::Symmetric, true, 0.5f, SimdBackend::Auto}, sq).code()
                 == StatusCode::InvalidArgument);
    VORTEX_CHECK(ScalarQuantizer::create({8, ScalarQuantizationMode::Symmetric, true, 1.1f, SimdBackend::Auto}, sq).code()
                 == StatusCode::InvalidArgument);

    // Untrained SQ8 encode/decode/serialize rejected
    VORTEX_CHECK(ScalarQuantizer::create({4, ScalarQuantizationMode::Symmetric, true, 1.0f, SimdBackend::Auto}, sq).ok());
    std::vector<uint8_t> code(4);
    std::vector<float> vec = {1.0f, 2.0f, 3.0f, 4.0f};
    VORTEX_CHECK(sq.encode(VectorSpan(vec), code).code() == StatusCode::InvalidArgument);
    VORTEX_CHECK(sq.decode(code, vec).code() == StatusCode::InvalidArgument);
    std::vector<uint8_t> blob;
    VORTEX_CHECK(sq.serialize(blob).code() == StatusCode::InvalidArgument);

    // NaN/Inf rejected in train & encode
    std::vector<float> nan_vec = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, 4.0f};
    VORTEX_CHECK(sq.train(nan_vec, 1).code() == StatusCode::InvalidArgument);
    VORTEX_CHECK(sq.set_uniform_range(-1.0f, 1.0f).ok());
    VORTEX_CHECK(sq.encode(VectorSpan(nan_vec), code).code() == StatusCode::InvalidArgument);

    // Duplicate IDs & k=0 & oversample=0 on ScalarQuantizedTable
    ScalarQuantizedTable sq_tbl;
    VORTEX_CHECK(ScalarQuantizedTable::create(sq, sq_tbl).ok());
    VORTEX_CHECK(sq_tbl.append(77, VectorSpan(vec)).ok());
    VORTEX_CHECK(sq_tbl.append(77, VectorSpan(vec)).code() == StatusCode::AlreadyExists);
    std::vector<VectorSearchResult> res;
    VORTEX_CHECK(sq_tbl.search(VectorSpan(vec), 0, MetricType::L2Distance, res).ok());
    VORTEX_CHECK(res.empty());
    VectorTable dummy_exact;
    VORTEX_CHECK(VectorTable::create(4, VectorPrecision::FP32, dummy_exact).ok());
    VORTEX_CHECK(sq_tbl.search_and_rerank(VectorSpan(vec), 1, 0, MetricType::L2Distance, dummy_exact, res).code()
                 == StatusCode::InvalidArgument);

    // Invalid PQ configs
    ProductQuantizer pq;
    VORTEX_CHECK(ProductQuantizer::create({0, 4, 8, 10, 1e-4f, 100, 1, SimdBackend::Auto}, pq).code()
                 == StatusCode::InvalidArgument);
    VORTEX_CHECK(ProductQuantizer::create({15, 4, 8, 10, 1e-4f, 100, 1, SimdBackend::Auto}, pq).code()
                 == StatusCode::InvalidArgument); // 15 % 4 != 0
    VORTEX_CHECK(ProductQuantizer::create({16, 4, 6, 10, 1e-4f, 100, 1, SimdBackend::Auto}, pq).code()
                 == StatusCode::InvalidArgument); // bits != 4 or 8
    VORTEX_CHECK(ProductQuantizer::create({16, 4, 8, 0, 1e-4f, 100, 1, SimdBackend::Auto}, pq).code()
                 == StatusCode::InvalidArgument); // max_iters == 0

    // Missing file returns NotFound
    ScalarQuantizedTable missing_sq;
    ProductQuantizedTable missing_pq;
    const auto missing = std::filesystem::temp_directory_path() / "vortexdb_nonexistent_day17.vtxpq";
    VORTEX_CHECK(ScalarQuantizedTable::load(missing, missing_sq).code() == StatusCode::NotFound);
    VORTEX_CHECK(ProductQuantizedTable::load(missing, missing_pq).code() == StatusCode::NotFound);

    std::cout << "  [PASS] test_error_handling_and_edge_cases" << std::endl;
}

// ============================================================================
// Test 7: Compression Footprint & ADC Scan Throughput Benchmark
// ============================================================================
void test_quantization_throughput_and_memory_summary() {
    using namespace vortex;

    constexpr uint32_t dims = 128;
    constexpr size_t n = 1000;
    constexpr size_t k = 10;

    VectorTable exact;
    build_clustered_table(dims, n, 24, 1713, exact);

    ScalarQuantizedTable sq_table;
    VORTEX_CHECK(ScalarQuantizedTable::build_from(
        exact, {dims, ScalarQuantizationMode::Symmetric, true, 1.0f, SimdBackend::Auto}, sq_table).ok());

    ProductQuantizedTable pq_table;
    ProductQuantizerConfig pq_cfg{};
    pq_cfg.dimensions = dims;
    pq_cfg.num_subspaces = 16; // 16 bytes vs 512 bytes = 32x compression!
    pq_cfg.bits_per_code = 8;
    pq_cfg.max_kmeans_iterations = 12;
    pq_cfg.seed = 1714ull;
    ProductQuantizerTrainingStats train_stats{};
    VORTEX_CHECK(ProductQuantizedTable::build_from(exact, pq_cfg, pq_table, &train_stats).ok());

    const QuantizationStats sq_st = sq_table.stats();
    const QuantizationStats pq_st = pq_table.stats();
    VORTEX_CHECK(std::abs(sq_st.compression_ratio - 4.0) < 1e-9);
    VORTEX_CHECK(std::abs(pq_st.compression_ratio - 32.0) < 1e-9);

    const VectorSpan q = exact.get_by_slot(42);
    std::vector<VectorSearchResult> out;

    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 20; ++r) {
        VORTEX_CHECK(sq_table.search(q, k, MetricType::L2Distance, out).ok());
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < 20; ++r) {
        VORTEX_CHECK(pq_table.search(q, k, MetricType::L2Distance, out).ok());
    }
    const auto t2 = std::chrono::steady_clock::now();

    const double sq_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
    const double pq_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / 20.0;

    std::cout << "  [PASS] test_quantization_throughput_and_memory_summary ("
              << "ISA=" << simd_backend_name(active_simd_backend())
              << ", SQ8=" << std::fixed << std::setprecision(1) << sq_st.compression_ratio << "x / "
              << std::setprecision(3) << sq_ms << " ms/query"
              << ", PQ8=" << std::setprecision(1) << pq_st.compression_ratio << "x / "
              << std::setprecision(3) << pq_ms << " ms/query"
              << ", PQ train=" << std::setprecision(1) << train_stats.training_time_ms << " ms)"
              << std::endl;
}

} // namespace

int main() {
    std::cout << "=======================================================" << std::endl;
    std::cout << " VortexDB Day 17: Product & Scalar Quantization Tests  " << std::endl;
    std::cout << "=======================================================" << std::endl;

    test_sq8_symmetric_and_asymmetric_accuracy();
    test_sq8_simd_adc_cross_backend_parity();
    test_pq_kmeans_compression_and_adc_oracle();
    test_sq8_and_pq_recall_and_reranking();
    test_binary_persistence_and_corruption_detection();
    test_error_handling_and_edge_cases();
    test_quantization_throughput_and_memory_summary();

    std::cout << "-------------------------------------------------------" << std::endl;
    std::cout << "[SUCCESS] All Day 17 Quantization tests PASSED!" << std::endl;
    std::cout << "=======================================================" << std::endl;
    return 0;
}
