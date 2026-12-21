#include "vortex/ivf_pq.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <utility>

namespace vortex {

namespace {

// ============================================================================
// Portable Little-Endian Serialization & Math Helpers
// ============================================================================

inline void put_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (size_t i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

inline void put_f32_le(uint8_t* dst, float v) noexcept {
    put_u32_le(dst, std::bit_cast<uint32_t>(v));
}

inline uint32_t get_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline uint64_t get_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0;
    for (size_t i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

inline float get_f32_le(const uint8_t* src) noexcept {
    return std::bit_cast<float>(get_u32_le(src));
}

inline void append_u8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

inline void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    uint8_t tmp[4];
    put_u32_le(tmp, v);
    buf.insert(buf.end(), tmp, tmp + 4);
}

inline void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    uint8_t tmp[8];
    put_u64_le(tmp, v);
    buf.insert(buf.end(), tmp, tmp + 8);
}

inline void append_f32(std::vector<uint8_t>& buf, float v) {
    uint8_t tmp[4];
    put_f32_le(tmp, v);
    buf.insert(buf.end(), tmp, tmp + 4);
}

inline bool mul_overflow_size(size_t a, size_t b, size_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return false;
    }
    if (a > (std::numeric_limits<size_t>::max)() / b) {
        return true;
    }
    out = a * b;
    return false;
}

inline bool is_valid_metric(MetricType metric) noexcept {
    return metric == MetricType::L2Distance ||
           metric == MetricType::CosineSimilarity ||
           metric == MetricType::DotProduct;
}

inline float coarse_pair_distance(
    const float* a,
    const float* b,
    uint32_t dims,
    MetricType metric,
    SimdBackend resolved) noexcept {
    switch (metric) {
        case MetricType::L2Distance:
            return (std::max)(0.0f, l2_squared_fp32(a, b, dims, resolved));
        case MetricType::CosineSimilarity:
            return cosine_distance_fp32(a, b, dims, resolved);
        case MetricType::DotProduct:
            return -dot_product_fp32(a, b, dims, resolved);
        default:
            return (std::max)(0.0f, l2_squared_fp32(a, b, dims, resolved));
    }
}

// Deterministic SplitMix64 PRNG for reproducible K-Means++ seeding & subsampling
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    size_t next_index(size_t bound) noexcept {
        if (bound <= 1) {
            return 0;
        }
        return static_cast<size_t>(next_u64() % static_cast<uint64_t>(bound));
    }
};

struct SearchResultWorstFirst {
    bool operator()(const VectorSearchResult& a, const VectorSearchResult& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.id < b.id;
    }
};

struct SearchResultBestFirst {
    bool operator()(const VectorSearchResult& a, const VectorSearchResult& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.id < b.id;
    }
};

struct CoarseCellWorstFirst {
    bool operator()(const CoarseCellHit& a, const CoarseCellHit& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.list_id < b.list_id;
    }
};

struct CoarseCellBestFirst {
    bool operator()(const CoarseCellHit& a, const CoarseCellHit& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.list_id < b.list_id;
    }
};

Status extract_fp32_vector(
    VectorSpan vec,
    uint32_t expected_dims,
    std::vector<float>& scratch,
    const float*& out_ptr) {
    if (vec.empty() || vec.dimensions() != expected_dims) {
        return Status::InvalidArgument("Vector dimensions mismatch");
    }
    if (vec.precision() == VectorPrecision::FP32) {
        out_ptr = vec.as_fp32().data();
    } else {
        scratch.resize(expected_dims);
        Status s = vec.copy_as_fp32(scratch);
        if (!s.ok()) return s;
        out_ptr = scratch.data();
    }
    for (uint32_t d = 0; d < expected_dims; ++d) {
        if (!std::isfinite(out_ptr[d])) {
            return Status::InvalidArgument("Vector contains NaN or Inf");
        }
    }
    return Status::OK();
}

template <typename TableT>
Status flatten_table_to_fp32(
    const TableT& table,
    uint32_t expected_dims,
    std::vector<float>& out_flat) {
    if (table.dimensions() != expected_dims) {
        return Status::InvalidArgument("Table dimensions mismatch");
    }
    const size_t n = table.count();
    if (n == 0) {
        return Status::InvalidArgument("Cannot train on an empty table");
    }
    size_t total_floats = 0;
    if (mul_overflow_size(n, expected_dims, total_floats)) {
        return Status::OutOfMemory("Training matrix size overflow");
    }
    out_flat.resize(total_floats);
    for (size_t i = 0; i < n; ++i) {
        const VectorSpan row = table.get_by_slot(i);
        Status s = row.copy_as_fp32(
            std::span<float>(out_flat.data() + i * expected_dims, expected_dims));
        if (!s.ok()) return s;
    }
    return Status::OK();
}

Status atomic_write_file(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return Status::IOError("Failed to create parent directory: " + ec.message());
        }
    }

    std::filesystem::path tmp_path = path;
    tmp_path += ".tmp";

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Status::IOError("Failed to open temporary file for writing: " + tmp_path.string());
        }
        if (!bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return Status::IOError("Failed while writing IVF-PQ index file: " + tmp_path.string());
        }
    }

    if (std::filesystem::exists(path, ec)) {
        std::filesystem::remove(path, ec);
    }
    ec.clear();
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return Status::IOError("Failed to atomically rename IVF-PQ index file: " + path.string());
    }
    return Status::OK();
}

Status read_entire_file(const std::filesystem::path& path, std::vector<uint8_t>& out_bytes) {
    out_bytes.clear();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return Status::NotFound("IVF-PQ index file not found: " + path.string());
    }
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::IOError("Failed to query IVF-PQ file size: " + ec.message());
    }
    out_bytes.resize(static_cast<size_t>(sz));
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::IOError("Failed to open IVF-PQ file for reading: " + path.string());
    }
    if (!out_bytes.empty()) {
        ifs.read(reinterpret_cast<char*>(out_bytes.data()),
                 static_cast<std::streamsize>(out_bytes.size()));
        if (!ifs.good()) {
            return Status::IOError("Failed to read complete IVF-PQ file: " + path.string());
        }
    }
    return Status::OK();
}

template <typename ExactTableT>
Status rerank_candidates(
    VectorSpan query,
    size_t k,
    MetricType metric,
    const ExactTableT& exact_table,
    const std::vector<VectorSearchResult>& shortlist,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) {
    out_results.clear();
    if (shortlist.empty() || k == 0) {
        return Status::OK();
    }
    std::vector<VectorSearchResult> rescored;
    rescored.reserve(shortlist.size());
    for (const auto& cand : shortlist) {
        VectorSpan exact_vec;
        Status s = exact_table.get(cand.id, exact_vec);
        if (!s.ok()) {
            return s;
        }
        const float exact_dist = compute_distance(query, exact_vec, metric, false, backend);
        rescored.push_back(VectorSearchResult{cand.id, cand.slot, exact_dist});
    }
    const size_t limit = (std::min)(k, rescored.size());
    std::partial_sort(
        rescored.begin(),
        rescored.begin() + static_cast<std::ptrdiff_t>(limit),
        rescored.end(),
        SearchResultBestFirst{});
    rescored.resize(limit);
    out_results = std::move(rescored);
    return Status::OK();
}

// Compute residual Cosine ADC in O(M) using precomputed per-query q_dot_pq and per-cell sub_norm_sq.
inline float eval_residual_cosine_adc_8bit(
    const uint8_t* code,
    uint32_t M,
    uint32_t Ks,
    float q_dot_c,
    const float* q_dot_pq,
    const float* sub_norm_sq) noexcept {
    float dot_acc0 = 0.0f;
    float dot_acc1 = 0.0f;
    float norm_acc0 = 0.0f;
    float norm_acc1 = 0.0f;

    uint32_t m = 0;
    for (; m + 1 < M; m += 2) {
        const size_t idx0 = static_cast<size_t>(m) * Ks + code[m];
        const size_t idx1 = static_cast<size_t>(m + 1) * Ks + code[m + 1];
        dot_acc0 += q_dot_pq[idx0];
        dot_acc1 += q_dot_pq[idx1];
        norm_acc0 += sub_norm_sq[idx0];
        norm_acc1 += sub_norm_sq[idx1];
    }
    float dot_total = q_dot_c + dot_acc0 + dot_acc1;
    float norm_sq = norm_acc0 + norm_acc1;
    if (m < M) {
        const size_t idx = static_cast<size_t>(m) * Ks + code[m];
        dot_total += q_dot_pq[idx];
        norm_sq += sub_norm_sq[idx];
    }
    if (norm_sq <= 0.0f) {
        return 1.0f;
    }
    const float cos_sim = std::clamp(dot_total / std::sqrt(norm_sq), -1.0f, 1.0f);
    return 1.0f - cos_sim;
}

inline float eval_residual_cosine_adc_4bit(
    const uint8_t* code,
    uint32_t M,
    uint32_t Ks,
    float q_dot_c,
    const float* q_dot_pq,
    const float* sub_norm_sq) noexcept {
    float dot_total = q_dot_c;
    float norm_sq = 0.0f;
    for (uint32_t m = 0; m < M; ++m) {
        const uint8_t packed = code[m >> 1];
        const uint32_t k_idx = ((m & 1u) == 0u) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
        const size_t idx = static_cast<size_t>(m) * Ks + k_idx;
        dot_total += q_dot_pq[idx];
        norm_sq += sub_norm_sq[idx];
    }
    if (norm_sq <= 0.0f) {
        return 1.0f;
    }
    const float cos_sim = std::clamp(dot_total / std::sqrt(norm_sq), -1.0f, 1.0f);
    return 1.0f - cos_sim;
}

} // namespace

// ============================================================================
// Part 1: CoarseQuantizer Implementation
// ============================================================================

Status CoarseQuantizer::validate_config(const CoarseQuantizerConfig& config) {
    if (config.dimensions == 0 || config.dimensions > MAX_VECTOR_DIMENSIONS) {
        return Status::InvalidArgument("CoarseQuantizer dimensions out of range");
    }
    if (config.num_lists == 0) {
        return Status::InvalidArgument("CoarseQuantizer num_lists must be >= 1");
    }
    if (!is_valid_metric(config.metric)) {
        return Status::InvalidArgument("CoarseQuantizer invalid MetricType");
    }
    if (config.max_kmeans_iterations == 0) {
        return Status::InvalidArgument("CoarseQuantizer max_kmeans_iterations must be >= 1");
    }
    if (!std::isfinite(config.convergence_tolerance) || config.convergence_tolerance < 0.0f) {
        return Status::InvalidArgument("CoarseQuantizer convergence_tolerance must be finite and >= 0");
    }
    if (config.max_training_samples == 0) {
        return Status::InvalidArgument("CoarseQuantizer max_training_samples must be >= 1");
    }
    return Status::OK();
}

Status CoarseQuantizer::create(const CoarseQuantizerConfig& config, CoarseQuantizer& out) {
    Status s = validate_config(config);
    if (!s.ok()) return s;

    CoarseQuantizer cq;
    cq.config_ = config;
    cq.trained_ = false;
    out = std::move(cq);
    return Status::OK();
}

void CoarseQuantizer::recompute_centroid_norms() {
    const uint32_t K = config_.num_lists;
    const uint32_t D = config_.dimensions;
    const SimdBackend resolved = resolve_simd_backend(config_.simd_backend);
    centroid_norm_sq_.resize(K);
    for (uint32_t k = 0; k < K; ++k) {
        centroid_norm_sq_[k] = l2_norm_squared_fp32(
            centroids_.data() + static_cast<size_t>(k) * D, D, resolved);
    }
}

Status CoarseQuantizer::train(
    std::span<const float> flat_vectors,
    size_t vector_count,
    CoarseQuantizerTrainingStats* out_stats) {
    Status s = validate_config(config_);
    if (!s.ok()) return s;
    if (vector_count == 0) {
        return Status::InvalidArgument("Cannot train CoarseQuantizer on zero vectors");
    }

    const uint32_t D = config_.dimensions;
    const uint32_t K = config_.num_lists;

    size_t expected_floats = 0;
    if (mul_overflow_size(vector_count, D, expected_floats) || flat_vectors.size() < expected_floats) {
        return Status::InvalidArgument("Flat vector buffer smaller than vector_count * dimensions");
    }
    for (size_t i = 0; i < expected_floats; ++i) {
        if (!std::isfinite(flat_vectors[i])) {
            return Status::InvalidArgument("CoarseQuantizer training vector contains NaN or Inf");
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const SimdBackend resolved = resolve_simd_backend(config_.simd_backend);
    SplitMix64 rng(config_.seed);

    const bool use_spherical =
        config_.spherical_kmeans || (config_.metric == MetricType::CosineSimilarity);

    // Deterministic subsampling (Algorithm R) when vector_count > max_training_samples
    const size_t sample_count = (std::min)(
        vector_count, static_cast<size_t>(config_.max_training_samples));
    std::vector<size_t> sample_indices(sample_count);
    for (size_t i = 0; i < sample_count; ++i) {
        sample_indices[i] = i;
    }
    if (sample_count < vector_count) {
        for (size_t i = sample_count; i < vector_count; ++i) {
            const size_t j = rng.next_index(i + 1);
            if (j < sample_count) {
                sample_indices[j] = i;
            }
        }
    }

    // Materialize contiguous sample matrix (unit-normalized if spherical K-Means)
    std::vector<float> samples(sample_count * D);
    for (size_t i = 0; i < sample_count; ++i) {
        const float* src = flat_vectors.data() + sample_indices[i] * D;
        float* dst = samples.data() + i * D;
        std::memcpy(dst, src, static_cast<size_t>(D) * sizeof(float));
        if (use_spherical) {
            (void)normalize_l2(std::span<float>(dst, D), resolved);
        }
    }

    centroids_.assign(static_cast<size_t>(K) * D, 0.0f);

    // ---- Step A: Deterministic K-Means++ Seeding ----
    // Always seed with Euclidean squared distance on (optionally unit-normalized) samples
    // so D^2 probability weights are strictly non-negative and maximize Voronoi spread.
    const size_t first_idx = rng.next_index(sample_count);
    std::memcpy(centroids_.data(), samples.data() + first_idx * D, static_cast<size_t>(D) * sizeof(float));

    std::vector<double> min_dist_sq(sample_count);
    for (size_t i = 0; i < sample_count; ++i) {
        const float d2 = l2_squared_fp32(samples.data() + i * D, centroids_.data(), D, resolved);
        min_dist_sq[i] = static_cast<double>((std::max)(0.0f, d2));
    }

    for (uint32_t k = 1; k < K; ++k) {
        double total_weight = 0.0;
        for (size_t i = 0; i < sample_count; ++i) {
            total_weight += min_dist_sq[i];
        }

        size_t chosen = k % sample_count;
        if (total_weight > 0.0) {
            const double threshold = rng.next_unit() * total_weight;
            double cumulative = 0.0;
            chosen = sample_count - 1;
            for (size_t i = 0; i < sample_count; ++i) {
                cumulative += min_dist_sq[i];
                if (cumulative >= threshold) {
                    chosen = i;
                    break;
                }
            }
        }

        float* ck = centroids_.data() + static_cast<size_t>(k) * D;
        std::memcpy(ck, samples.data() + chosen * D, static_cast<size_t>(D) * sizeof(float));

        if (total_weight > 0.0) {
            for (size_t i = 0; i < sample_count; ++i) {
                const float d2 = l2_squared_fp32(samples.data() + i * D, ck, D, resolved);
                const double d2d = static_cast<double>((std::max)(0.0f, d2));
                if (d2d < min_dist_sq[i]) {
                    min_dist_sq[i] = d2d;
                }
            }
        }
    }

    // ---- Step B: Lloyd's Iterative Refinement with Empty-Cluster Splitting ----
    std::vector<double> accum(static_cast<size_t>(K) * D);
    std::vector<size_t> counts(K);
    std::vector<double> cluster_inertia(K);
    std::vector<float> old_centroid(D);

    const double tol_sq = static_cast<double>(config_.convergence_tolerance) *
                          static_cast<double>(config_.convergence_tolerance);

    uint32_t iters_run = 0;
    uint32_t empty_reassigned = 0;
    double total_distortion = 0.0;

    // For Cosine/spherical K-Means on unit vectors, maximizing cosine == minimizing L2^2.
    // For DotProduct, assign using Euclidean/spherical or direct inner-product?
    // Standard Faiss IVF uses L2 clustering for L2 and Spherical L2 for Cosine/IP (or L2 on raw
    // vectors so Voronoi cells partition space cleanly without collapsing all centroids onto the
    // single highest-norm vector!). Using L2 on (optionally unit-normalized) samples guarantees
    // balanced Voronoi partitioning across all three metrics.
    for (uint32_t iter = 0; iter < config_.max_kmeans_iterations; ++iter) {
        ++iters_run;
        std::fill(accum.begin(), accum.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0u);
        std::fill(cluster_inertia.begin(), cluster_inertia.end(), 0.0);
        total_distortion = 0.0;

        for (size_t i = 0; i < sample_count; ++i) {
            const float* x = samples.data() + i * D;
            uint32_t best_k = 0;
            float best_d2 = l2_squared_fp32(x, centroids_.data(), D, resolved);
            for (uint32_t k = 1; k < K; ++k) {
                const float d2 = l2_squared_fp32(
                    x, centroids_.data() + static_cast<size_t>(k) * D, D, resolved);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_k = k;
                }
            }
            ++counts[best_k];
            const double d2_clamped = static_cast<double>((std::max)(0.0f, best_d2));
            cluster_inertia[best_k] += d2_clamped;
            total_distortion += d2_clamped;

            double* acc_k = accum.data() + static_cast<size_t>(best_k) * D;
            for (uint32_t d = 0; d < D; ++d) {
                acc_k[d] += static_cast<double>(x[d]);
            }
        }

        // Update non-empty centroids and compute max shift
        double max_shift_sq = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            if (counts[k] == 0) {
                continue;
            }
            float* ck = centroids_.data() + static_cast<size_t>(k) * D;
            std::memcpy(old_centroid.data(), ck, static_cast<size_t>(D) * sizeof(float));

            const double inv_n = 1.0 / static_cast<double>(counts[k]);
            const double* acc_k = accum.data() + static_cast<size_t>(k) * D;
            for (uint32_t d = 0; d < D; ++d) {
                ck[d] = static_cast<float>(acc_k[d] * inv_n);
            }
            if (use_spherical) {
                (void)normalize_l2(std::span<float>(ck, D), resolved);
            }

            const float shift_sq = l2_squared_fp32(old_centroid.data(), ck, D, resolved);
            if (static_cast<double>(shift_sq) > max_shift_sq) {
                max_shift_sq = static_cast<double>(shift_sq);
            }
        }

        // Faiss-style empty-cluster splitting: split the highest-inertia / largest cluster
        for (uint32_t k = 0; k < K; ++k) {
            if (counts[k] != 0) {
                continue;
            }
            uint32_t donor = 0;
            double best_score = -1.0;
            for (uint32_t j = 0; j < K; ++j) {
                if (counts[j] > 1) {
                    const double score = cluster_inertia[j] +
                                         static_cast<double>(counts[j]) * 1e-12;
                    if (score > best_score) {
                        best_score = score;
                        donor = j;
                    }
                }
            }
            if (best_score < 0.0) {
                // Fewer distinct points than K: copy a deterministic sample
                const size_t fallback = rng.next_index(sample_count);
                std::memcpy(
                    centroids_.data() + static_cast<size_t>(k) * D,
                    samples.data() + fallback * D,
                    static_cast<size_t>(D) * sizeof(float));
                continue;
            }

            ++empty_reassigned;
            float* c_donor = centroids_.data() + static_cast<size_t>(donor) * D;
            float* c_empty = centroids_.data() + static_cast<size_t>(k) * D;
            constexpr float kEps = 1e-4f;
            for (uint32_t d = 0; d < D; ++d) {
                const float sign = ((d + k + iter) & 1u) ? 1.0f : -1.0f;
                const float delta = kEps * sign * (1.0f + std::abs(c_donor[d]));
                c_empty[d] = c_donor[d] + delta;
                c_donor[d] = c_donor[d] - delta;
            }
            if (use_spherical) {
                (void)normalize_l2(std::span<float>(c_empty, D), resolved);
                (void)normalize_l2(std::span<float>(c_donor, D), resolved);
            }
            // Split donor weight so subsequent empty clusters pick other busy donors
            counts[donor] /= 2;
            cluster_inertia[donor] *= 0.5;
            counts[k] = counts[donor];
            max_shift_sq = tol_sq + 1.0; // Force another assignment pass
        }

        if (max_shift_sq <= tol_sq) {
            break;
        }
    }

    recompute_centroid_norms();
    trained_ = true;

    if (out_stats != nullptr) {
        double sum_sq_counts = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            const double c = static_cast<double>(counts[k]);
            sum_sq_counts += c * c;
        }
        const double denom = static_cast<double>(sample_count) * static_cast<double>(sample_count);
        const double imbalance = (denom > 0.0)
            ? (static_cast<double>(K) * sum_sq_counts / denom)
            : 1.0;
        const auto t1 = std::chrono::steady_clock::now();

        out_stats->samples_used = sample_count;
        out_stats->num_lists = K;
        out_stats->iterations_run = iters_run;
        out_stats->empty_clusters_reassigned = empty_reassigned;
        out_stats->avg_quantization_error =
            total_distortion / static_cast<double>(sample_count);
        out_stats->imbalance_factor = imbalance;
        out_stats->training_time_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    return Status::OK();
}

Status CoarseQuantizer::train(
    const VectorTable& table,
    CoarseQuantizerTrainingStats* out_stats) {
    std::vector<float> flat;
    Status s = flatten_table_to_fp32(table, config_.dimensions, flat);
    if (!s.ok()) return s;
    return train(flat, table.count(), out_stats);
}

Status CoarseQuantizer::train(
    const MMapVectorTable& table,
    CoarseQuantizerTrainingStats* out_stats) {
    std::vector<float> flat;
    Status s = flatten_table_to_fp32(table, config_.dimensions, flat);
    if (!s.ok()) return s;
    return train(flat, table.count(), out_stats);
}

uint32_t CoarseQuantizer::assign_fp32_buffer(
    const float* vec,
    MetricType metric,
    SimdBackend resolved,
    float* out_distance) const noexcept {
    const uint32_t K = config_.num_lists;
    const uint32_t D = config_.dimensions;

    uint32_t best_k = 0;
    float best_dist = coarse_pair_distance(vec, centroids_.data(), D, metric, resolved);
    for (uint32_t k = 1; k < K; ++k) {
        const float dist = coarse_pair_distance(
            vec, centroids_.data() + static_cast<size_t>(k) * D, D, metric, resolved);
        if (dist < best_dist) {
            best_dist = dist;
            best_k = k;
        }
    }
    if (out_distance != nullptr) {
        *out_distance = best_dist;
    }
    return best_k;
}

Status CoarseQuantizer::assign(
    VectorSpan vec,
    uint32_t& out_list_id,
    float* out_distance,
    SimdBackend backend) const {
    if (!trained_) {
        return Status::InvalidArgument("CoarseQuantizer must be trained before assign()");
    }
    std::vector<float> scratch;
    const float* ptr = nullptr;
    Status s = extract_fp32_vector(vec, config_.dimensions, scratch, ptr);
    if (!s.ok()) return s;

    const SimdBackend resolved = resolve_simd_backend(
        backend == SimdBackend::Auto ? config_.simd_backend : backend);

    // Note: For DotProduct, assign using L2 against Voronoi centroids so points
    // fall into their geometrically nearest partition (matching K-Means Voronoi cells).
    const MetricType assign_metric =
        (config_.metric == MetricType::CosineSimilarity)
            ? MetricType::CosineSimilarity
            : MetricType::L2Distance;
    out_list_id = assign_fp32_buffer(ptr, assign_metric, resolved, out_distance);
    return Status::OK();
}

Status CoarseQuantizer::assign_batch(
    const VectorTable& table,
    std::vector<uint32_t>& out_list_ids,
    SimdBackend backend) const {
    if (!trained_) {
        return Status::InvalidArgument("CoarseQuantizer must be trained before assign_batch()");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Table dimensions mismatch");
    }
    const size_t n = table.count();
    out_list_ids.resize(n);
    std::vector<float> scratch;
    const SimdBackend resolved = resolve_simd_backend(
        backend == SimdBackend::Auto ? config_.simd_backend : backend);
    const MetricType assign_metric =
        (config_.metric == MetricType::CosineSimilarity)
            ? MetricType::CosineSimilarity
            : MetricType::L2Distance;
    for (size_t i = 0; i < n; ++i) {
        const float* ptr = nullptr;
        Status s = extract_fp32_vector(table.get_by_slot(i), config_.dimensions, scratch, ptr);
        if (!s.ok()) return s;
        out_list_ids[i] = assign_fp32_buffer(ptr, assign_metric, resolved);
    }
    return Status::OK();
}

Status CoarseQuantizer::assign_batch(
    const MMapVectorTable& table,
    std::vector<uint32_t>& out_list_ids,
    SimdBackend backend) const {
    if (!trained_) {
        return Status::InvalidArgument("CoarseQuantizer must be trained before assign_batch()");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Table dimensions mismatch");
    }
    const size_t n = table.count();
    out_list_ids.resize(n);
    std::vector<float> scratch;
    const SimdBackend resolved = resolve_simd_backend(
        backend == SimdBackend::Auto ? config_.simd_backend : backend);
    const MetricType assign_metric =
        (config_.metric == MetricType::CosineSimilarity)
            ? MetricType::CosineSimilarity
            : MetricType::L2Distance;
    for (size_t i = 0; i < n; ++i) {
        const float* ptr = nullptr;
        Status s = extract_fp32_vector(table.get_by_slot(i), config_.dimensions, scratch, ptr);
        if (!s.ok()) return s;
        out_list_ids[i] = assign_fp32_buffer(ptr, assign_metric, resolved);
    }
    return Status::OK();
}

Status CoarseQuantizer::find_nearest_cells(
    VectorSpan query,
    uint32_t nprobe,
    std::vector<CoarseCellHit>& out_cells,
    SimdBackend backend) const {
    return find_nearest_cells(query, nprobe, config_.metric, out_cells, backend);
}

Status CoarseQuantizer::find_nearest_cells(
    VectorSpan query,
    uint32_t nprobe,
    MetricType metric,
    std::vector<CoarseCellHit>& out_cells,
    SimdBackend backend) const {
    out_cells.clear();
    if (!trained_) {
        return Status::InvalidArgument("CoarseQuantizer must be trained before find_nearest_cells()");
    }
    if (!is_valid_metric(metric)) {
        return Status::InvalidArgument("Invalid MetricType");
    }
    std::vector<float> scratch;
    const float* q_ptr = nullptr;
    Status s = extract_fp32_vector(query, config_.dimensions, scratch, q_ptr);
    if (!s.ok()) return s;

    if (nprobe == 0) {
        return Status::OK();
    }

    const uint32_t K = config_.num_lists;
    const uint32_t D = config_.dimensions;
    const uint32_t limit = (std::min)(nprobe, K);
    const SimdBackend resolved = resolve_simd_backend(
        backend == SimdBackend::Auto ? config_.simd_backend : backend);

    if (limit == K) {
        out_cells.resize(K);
        for (uint32_t k = 0; k < K; ++k) {
            const float dist = coarse_pair_distance(
                q_ptr, centroids_.data() + static_cast<size_t>(k) * D, D, metric, resolved);
            out_cells[k] = CoarseCellHit{k, dist};
        }
        std::sort(out_cells.begin(), out_cells.end(), CoarseCellBestFirst{});
        return Status::OK();
    }

    std::priority_queue<CoarseCellHit, std::vector<CoarseCellHit>, CoarseCellWorstFirst> heap;
    for (uint32_t k = 0; k < K; ++k) {
        const float dist = coarse_pair_distance(
            q_ptr, centroids_.data() + static_cast<size_t>(k) * D, D, metric, resolved);
        const CoarseCellHit cand{k, dist};
        if (heap.size() < limit) {
            heap.push(cand);
        } else if (CoarseCellBestFirst{}(cand, heap.top())) {
            heap.pop();
            heap.push(cand);
        }
    }

    out_cells.resize(heap.size());
    for (size_t i = heap.size(); i > 0; --i) {
        out_cells[i - 1] = heap.top();
        heap.pop();
    }
    return Status::OK();
}

std::span<const float> CoarseQuantizer::centroid(uint32_t list_id) const noexcept {
    if (!trained_ || list_id >= config_.num_lists) {
        return {};
    }
    const uint32_t D = config_.dimensions;
    return std::span<const float>(centroids_.data() + static_cast<size_t>(list_id) * D, D);
}

float CoarseQuantizer::centroid_norm_squared(uint32_t list_id) const noexcept {
    if (!trained_ || list_id >= centroid_norm_sq_.size()) {
        return 0.0f;
    }
    return centroid_norm_sq_[list_id];
}

Status CoarseQuantizer::serialize(std::vector<uint8_t>& out) const {
    if (!trained_) {
        return Status::InvalidArgument("Cannot serialize an untrained CoarseQuantizer");
    }
    out.clear();
    const size_t total_size = 40 + centroids_.size() * 4 + 4;
    out.reserve(total_size);

    append_u32(out, IVF_COARSE_CODEC_MAGIC);
    append_u32(out, IVF_PQ_FORMAT_VERSION);
    append_u32(out, config_.dimensions);
    append_u32(out, config_.num_lists);
    append_u8(out, static_cast<uint8_t>(config_.metric));
    append_u8(out, config_.spherical_kmeans ? 1u : 0u);
    append_u8(out, 0u);
    append_u8(out, 0u);
    append_u32(out, config_.max_kmeans_iterations);
    append_f32(out, config_.convergence_tolerance);
    append_u32(out, config_.max_training_samples);
    append_u64(out, config_.seed);

    for (float v : centroids_) {
        append_f32(out, v);
    }

    const uint32_t crc = CRC32C::calculate(out.data(), out.size());
    append_u32(out, CRC32C::mask(crc));
    return Status::OK();
}

Status CoarseQuantizer::deserialize(std::span<const uint8_t> bytes, CoarseQuantizer& out) {
    if (bytes.size() < 44) {
        return Status::Corruption("CoarseQuantizer payload too small");
    }
    const size_t payload_len = bytes.size() - 4;
    const uint32_t stored_crc = CRC32C::unmask(get_u32_le(bytes.data() + payload_len));
    const uint32_t actual_crc = CRC32C::calculate(bytes.data(), payload_len);
    if (stored_crc != actual_crc) {
        return Status::Corruption("CoarseQuantizer CRC32-C checksum mismatch");
    }

    const uint32_t magic = get_u32_le(bytes.data() + 0);
    const uint32_t version = get_u32_le(bytes.data() + 4);
    if (magic != IVF_COARSE_CODEC_MAGIC) {
        return Status::Corruption("Invalid CoarseQuantizer magic");
    }
    if (version != IVF_PQ_FORMAT_VERSION) {
        return Status::Corruption("Unsupported CoarseQuantizer format version");
    }

    CoarseQuantizerConfig cfg{};
    cfg.dimensions = get_u32_le(bytes.data() + 8);
    cfg.num_lists = get_u32_le(bytes.data() + 12);
    cfg.metric = static_cast<MetricType>(bytes[16]);
    cfg.spherical_kmeans = (bytes[17] != 0u);
    cfg.max_kmeans_iterations = get_u32_le(bytes.data() + 20);
    cfg.convergence_tolerance = get_f32_le(bytes.data() + 24);
    cfg.max_training_samples = get_u32_le(bytes.data() + 28);
    cfg.seed = get_u64_le(bytes.data() + 32);

    CoarseQuantizer cq;
    Status s = CoarseQuantizer::create(cfg, cq);
    if (!s.ok()) {
        return Status::Corruption("Corrupted CoarseQuantizer config: " + s.to_string());
    }

    size_t centroid_floats = 0;
    size_t centroid_bytes = 0;
    if (mul_overflow_size(cfg.num_lists, cfg.dimensions, centroid_floats) ||
        mul_overflow_size(centroid_floats, 4, centroid_bytes)) {
        return Status::Corruption("CoarseQuantizer centroid size overflow");
    }
    if (payload_len != 40 + centroid_bytes) {
        return Status::Corruption("CoarseQuantizer payload length mismatch");
    }

    cq.centroids_.resize(centroid_floats);
    const uint8_t* ptr = bytes.data() + 40;
    for (size_t i = 0; i < centroid_floats; ++i) {
        const float v = get_f32_le(ptr + i * 4);
        if (!std::isfinite(v)) {
            return Status::Corruption("CoarseQuantizer centroid contains NaN or Inf");
        }
        cq.centroids_[i] = v;
    }

    cq.recompute_centroid_norms();
    cq.trained_ = true;
    out = std::move(cq);
    return Status::OK();
}

// ============================================================================
// Part 2: IvfPqIndex Implementation
// ============================================================================

Status IvfPqIndex::validate_config(const IvfPqConfig& config) {
    if (config.dimensions == 0 || config.dimensions > MAX_VECTOR_DIMENSIONS) {
        return Status::InvalidArgument("IvfPqIndex dimensions out of range");
    }
    if (config.num_lists == 0) {
        return Status::InvalidArgument("IvfPqIndex num_lists must be >= 1");
    }
    if (config.num_subspaces == 0 || config.num_subspaces > config.dimensions ||
        (config.dimensions % config.num_subspaces) != 0) {
        return Status::InvalidArgument("IvfPqIndex dimensions must be evenly divisible by num_subspaces");
    }
    if (config.bits_per_code != 4u && config.bits_per_code != 8u) {
        return Status::InvalidArgument("IvfPqIndex bits_per_code must be 4 or 8");
    }
    if (!is_valid_metric(config.metric)) {
        return Status::InvalidArgument("IvfPqIndex invalid MetricType");
    }
    if (config.default_nprobe == 0) {
        return Status::InvalidArgument("IvfPqIndex default_nprobe must be >= 1");
    }
    if (config.coarse_kmeans_iterations == 0 || config.pq_kmeans_iterations == 0) {
        return Status::InvalidArgument("IvfPqIndex kmeans iterations must be >= 1");
    }
    if (!std::isfinite(config.convergence_tolerance) || config.convergence_tolerance < 0.0f) {
        return Status::InvalidArgument("IvfPqIndex convergence_tolerance must be finite and >= 0");
    }
    if (config.max_training_samples == 0) {
        return Status::InvalidArgument("IvfPqIndex max_training_samples must be >= 1");
    }
    return Status::OK();
}

Status IvfPqIndex::create(const IvfPqConfig& config, IvfPqIndex& out) {
    Status s = validate_config(config);
    if (!s.ok()) return s;

    IvfPqIndex idx;
    idx.config_ = config;
    idx.trained_ = false;
    idx.lists_.resize(config.num_lists);

    CoarseQuantizerConfig c_cfg{};
    c_cfg.dimensions = config.dimensions;
    c_cfg.num_lists = config.num_lists;
    c_cfg.metric = config.metric;
    c_cfg.max_kmeans_iterations = config.coarse_kmeans_iterations;
    c_cfg.convergence_tolerance = config.convergence_tolerance;
    c_cfg.max_training_samples = config.max_training_samples;
    c_cfg.spherical_kmeans = (config.metric == MetricType::CosineSimilarity);
    c_cfg.seed = config.seed;
    c_cfg.simd_backend = config.simd_backend;

    s = CoarseQuantizer::create(c_cfg, idx.coarse_);
    if (!s.ok()) return s;

    ProductQuantizerConfig pq_cfg{};
    pq_cfg.dimensions = config.dimensions;
    pq_cfg.num_subspaces = config.num_subspaces;
    pq_cfg.bits_per_code = config.bits_per_code;
    pq_cfg.max_kmeans_iterations = config.pq_kmeans_iterations;
    pq_cfg.convergence_tolerance = config.convergence_tolerance;
    pq_cfg.max_training_samples = config.max_training_samples;
    pq_cfg.seed = config.seed ^ 0x9E3779B97F4A7C15ull;
    pq_cfg.simd_backend = config.simd_backend;

    s = ProductQuantizer::create(pq_cfg, idx.pq_);
    if (!s.ok()) return s;

    out = std::move(idx);
    return Status::OK();
}

Status IvfPqIndex::build_from(
    const VectorTable& table,
    const IvfPqConfig& config,
    IvfPqIndex& out,
    IvfPqTrainingStats* out_stats) {
    IvfPqIndex idx;
    Status s = create(config, idx);
    if (!s.ok()) return s;
    s = idx.train(table, out_stats);
    if (!s.ok()) return s;
    s = idx.add_batch(table);
    if (!s.ok()) return s;
    out = std::move(idx);
    return Status::OK();
}

Status IvfPqIndex::build_from(
    const MMapVectorTable& table,
    const IvfPqConfig& config,
    IvfPqIndex& out,
    IvfPqTrainingStats* out_stats) {
    IvfPqIndex idx;
    Status s = create(config, idx);
    if (!s.ok()) return s;
    s = idx.train(table, out_stats);
    if (!s.ok()) return s;
    s = idx.add_batch(table);
    if (!s.ok()) return s;
    out = std::move(idx);
    return Status::OK();
}

Status IvfPqIndex::train(
    std::span<const float> flat_vectors,
    size_t vector_count,
    IvfPqTrainingStats* out_stats) {
    Status s = validate_config(config_);
    if (!s.ok()) return s;
    if (vector_count == 0) {
        return Status::InvalidArgument("Cannot train IvfPqIndex on zero vectors");
    }

    const uint32_t D = config_.dimensions;
    size_t expected_floats = 0;
    if (mul_overflow_size(vector_count, D, expected_floats) || flat_vectors.size() < expected_floats) {
        return Status::InvalidArgument("Flat vector buffer smaller than vector_count * dimensions");
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Stage 1: Train Coarse Voronoi Centroids
    CoarseQuantizerTrainingStats coarse_stats{};
    s = coarse_.train(flat_vectors, vector_count, &coarse_stats);
    if (!s.ok()) return s;

    // Stage 2: Train Product Quantizer on either Residuals (x - c_l) or Raw Vectors
    ProductQuantizerTrainingStats pq_stats{};
    if (config_.by_residual) {
        // Subsample deterministically if vector_count > max_training_samples so residual buffer stays bounded
        const size_t sample_count = (std::min)(
            vector_count, static_cast<size_t>(config_.max_training_samples));
        SplitMix64 rng(config_.seed ^ 0xA5A5A5A5A5A5A5A5ull);
        std::vector<size_t> sample_indices(sample_count);
        for (size_t i = 0; i < sample_count; ++i) {
            sample_indices[i] = i;
        }
        if (sample_count < vector_count) {
            for (size_t i = sample_count; i < vector_count; ++i) {
                const size_t j = rng.next_index(i + 1);
                if (j < sample_count) {
                    sample_indices[j] = i;
                }
            }
        }

        std::vector<float> residuals(sample_count * D);
        const SimdBackend resolved = resolve_simd_backend(config_.simd_backend);
        for (size_t i = 0; i < sample_count; ++i) {
            const float* x = flat_vectors.data() + sample_indices[i] * D;
            uint32_t list_id = 0;
            s = coarse_.assign(VectorSpan(x, D), list_id, nullptr, resolved);
            if (!s.ok()) return s;
            const std::span<const float> c = coarse_.centroid(list_id);
            float* r = residuals.data() + i * D;
            for (uint32_t d = 0; d < D; ++d) {
                r[d] = x[d] - c[d];
            }
        }

        s = pq_.train(residuals, sample_count, &pq_stats);
        if (!s.ok()) return s;
    } else {
        s = pq_.train(flat_vectors, vector_count, &pq_stats);
        if (!s.ok()) return s;
    }

    // Reset inverted lists cleanly upon fresh training
    clear_vectors();
    lists_.resize(config_.num_lists);
    trained_ = true;

    if (out_stats != nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        out_stats->coarse = coarse_stats;
        out_stats->pq = pq_stats;
        out_stats->total_training_time_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    return Status::OK();
}

Status IvfPqIndex::train(const VectorTable& table, IvfPqTrainingStats* out_stats) {
    std::vector<float> flat;
    Status s = flatten_table_to_fp32(table, config_.dimensions, flat);
    if (!s.ok()) return s;
    return train(flat, table.count(), out_stats);
}

Status IvfPqIndex::train(const MMapVectorTable& table, IvfPqTrainingStats* out_stats) {
    std::vector<float> flat;
    Status s = flatten_table_to_fp32(table, config_.dimensions, flat);
    if (!s.ok()) return s;
    return train(flat, table.count(), out_stats);
}

Status IvfPqIndex::add(
    VectorId id,
    VectorSpan vec,
    Timestamp timestamp,
    uint32_t* out_list_id) {
    if (!trained_) {
        return Status::InvalidArgument("IvfPqIndex must be trained before add()");
    }
    if (id_to_location_.find(id) != id_to_location_.end()) {
        return Status::AlreadyExists("VectorId already exists in IvfPqIndex");
    }

    std::vector<float> scratch;
    const float* ptr = nullptr;
    Status s = extract_fp32_vector(vec, config_.dimensions, scratch, ptr);
    if (!s.ok()) return s;

    const VectorSpan fp32_view(ptr, config_.dimensions);
    uint32_t list_id = 0;
    s = coarse_.assign(fp32_view, list_id, nullptr, config_.simd_backend);
    if (!s.ok()) return s;

    const size_t cs = pq_.code_size();
    std::vector<uint8_t> code(cs);
    if (config_.by_residual) {
        const std::span<const float> c = coarse_.centroid(list_id);
        s = pq_.encode_residual(fp32_view, VectorSpan(c), code);
    } else {
        s = pq_.encode(fp32_view, code);
    }
    if (!s.ok()) return s;

    InvertedList& list = lists_[list_id];
    const uint32_t offset = static_cast<uint32_t>(list.ids.size());
    list.codes.insert(list.codes.end(), code.begin(), code.end());
    list.ids.push_back(id);
    list.timestamps.push_back(timestamp);
    id_to_location_.emplace(id, VectorLocation{list_id, offset});
    ++total_vectors_;

    if (out_list_id != nullptr) {
        *out_list_id = list_id;
    }
    return Status::OK();
}

Status IvfPqIndex::add_batch(const VectorTable& table) {
    if (!trained_) {
        return Status::InvalidArgument("IvfPqIndex must be trained before add_batch()");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Table dimensions mismatch");
    }
    id_to_location_.reserve(id_to_location_.size() + table.count());
    for (size_t i = 0; i < table.count(); ++i) {
        Status s = add(table.id_at(i), table.get_by_slot(i), table.timestamp_at(i));
        if (!s.ok()) return s;
    }
    return Status::OK();
}

Status IvfPqIndex::add_batch(const MMapVectorTable& table) {
    if (!trained_) {
        return Status::InvalidArgument("IvfPqIndex must be trained before add_batch()");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Table dimensions mismatch");
    }
    id_to_location_.reserve(id_to_location_.size() + table.count());
    for (size_t i = 0; i < table.count(); ++i) {
        Status s = add(table.id_at(i), table.get_by_slot(i), table.timestamp_at(i));
        if (!s.ok()) return s;
    }
    return Status::OK();
}

Status IvfPqIndex::remove(VectorId id) {
    const auto it = id_to_location_.find(id);
    if (it == id_to_location_.end()) {
        return Status::NotFound("VectorId not found in IvfPqIndex");
    }

    const uint32_t list_id = it->second.list_id;
    const uint32_t offset = it->second.offset;
    InvertedList& list = lists_[list_id];
    const size_t last = list.ids.size() - 1;
    const size_t cs = pq_.code_size();

    if (static_cast<size_t>(offset) != last) {
        const VectorId moved_id = list.ids[last];
        list.ids[offset] = moved_id;
        list.timestamps[offset] = list.timestamps[last];
        std::memcpy(
            list.codes.data() + static_cast<size_t>(offset) * cs,
            list.codes.data() + last * cs,
            cs);
        id_to_location_[moved_id].offset = offset;
    }

    list.ids.pop_back();
    list.timestamps.pop_back();
    list.codes.resize(last * cs);
    id_to_location_.erase(it);
    --total_vectors_;
    return Status::OK();
}

Status IvfPqIndex::update(VectorId id, VectorSpan vec, Timestamp timestamp) {
    if (!trained_) {
        return Status::InvalidArgument("IvfPqIndex must be trained before update()");
    }
    const auto it = id_to_location_.find(id);
    if (it == id_to_location_.end()) {
        return Status::NotFound("VectorId not found in IvfPqIndex");
    }

    std::vector<float> scratch;
    const float* ptr = nullptr;
    Status s = extract_fp32_vector(vec, config_.dimensions, scratch, ptr);
    if (!s.ok()) return s;

    const VectorSpan fp32_view(ptr, config_.dimensions);
    uint32_t new_list_id = 0;
    s = coarse_.assign(fp32_view, new_list_id, nullptr, config_.simd_backend);
    if (!s.ok()) return s;

    const size_t cs = pq_.code_size();
    std::vector<uint8_t> new_code(cs);
    if (config_.by_residual) {
        s = pq_.encode_residual(fp32_view, VectorSpan(coarse_.centroid(new_list_id)), new_code);
    } else {
        s = pq_.encode(fp32_view, new_code);
    }
    if (!s.ok()) return s;

    const uint32_t old_list_id = it->second.list_id;
    const uint32_t old_offset = it->second.offset;

    if (new_list_id == old_list_id) {
        InvertedList& list = lists_[old_list_id];
        std::memcpy(list.codes.data() + static_cast<size_t>(old_offset) * cs, new_code.data(), cs);
        list.timestamps[old_offset] = timestamp;
        return Status::OK();
    }

    // Move across Voronoi cells: swap-and-pop from old cell, append to new cell
    Status rs = remove(id);
    if (!rs.ok()) return rs;

    InvertedList& dst = lists_[new_list_id];
    const uint32_t new_offset = static_cast<uint32_t>(dst.ids.size());
    dst.codes.insert(dst.codes.end(), new_code.begin(), new_code.end());
    dst.ids.push_back(id);
    dst.timestamps.push_back(timestamp);
    id_to_location_.emplace(id, VectorLocation{new_list_id, new_offset});
    ++total_vectors_;
    return Status::OK();
}

void IvfPqIndex::clear_vectors() noexcept {
    for (auto& list : lists_) {
        list.codes.clear();
        list.ids.clear();
        list.timestamps.clear();
    }
    id_to_location_.clear();
    total_vectors_ = 0;
}

bool IvfPqIndex::contains(VectorId id) const noexcept {
    return id_to_location_.find(id) != id_to_location_.end();
}

Status IvfPqIndex::find_list(VectorId id, uint32_t& out_list_id) const noexcept {
    const auto it = id_to_location_.find(id);
    if (it == id_to_location_.end()) {
        return Status::NotFound("VectorId not found in IvfPqIndex");
    }
    out_list_id = it->second.list_id;
    return Status::OK();
}

Status IvfPqIndex::timestamp_by_id(VectorId id, Timestamp& out_timestamp) const noexcept {
    const auto it = id_to_location_.find(id);
    if (it == id_to_location_.end()) {
        return Status::NotFound("VectorId not found in IvfPqIndex");
    }
    out_timestamp = lists_[it->second.list_id].timestamps[it->second.offset];
    return Status::OK();
}

Status IvfPqIndex::reconstruct_by_id(VectorId id, std::span<float> out) const {
    if (!trained_) {
        return Status::InvalidArgument("IvfPqIndex is not trained");
    }
    const auto it = id_to_location_.find(id);
    if (it == id_to_location_.end()) {
        return Status::NotFound("VectorId not found in IvfPqIndex");
    }
    const InvertedList& list = lists_[it->second.list_id];
    const size_t cs = pq_.code_size();
    const std::span<const uint8_t> code(
        list.codes.data() + static_cast<size_t>(it->second.offset) * cs, cs);

    if (config_.by_residual) {
        return pq_.decode_residual(code, VectorSpan(coarse_.centroid(it->second.list_id)), out);
    }
    return pq_.decode(code, out);
}

Status IvfPqIndex::search(
    VectorSpan query,
    size_t k,
    std::vector<VectorSearchResult>& out_results,
    const IvfPqSearchParams& params,
    IvfPqSearchTrace* out_trace) const {
    return search_impl(query, k, nullptr, out_results, params, out_trace);
}

Status IvfPqIndex::search_filtered(
    VectorSpan query,
    size_t k,
    const IvfPqFilterPredicate& predicate,
    std::vector<VectorSearchResult>& out_results,
    const IvfPqSearchParams& params,
    IvfPqSearchTrace* out_trace) const {
    return search_impl(
        query, k, predicate ? &predicate : nullptr, out_results, params, out_trace);
}

Status IvfPqIndex::search_impl(
    VectorSpan query,
    size_t k,
    const IvfPqFilterPredicate* predicate,
    std::vector<VectorSearchResult>& out_results,
    const IvfPqSearchParams& params,
    IvfPqSearchTrace* out_trace) const {
    out_results.clear();
    if (out_trace != nullptr) {
        *out_trace = IvfPqSearchTrace{};
        out_trace->total_lists = config_.num_lists;
        out_trace->total_indexed_vectors = total_vectors_;
    }

    if (!trained_) {
        return Status::InvalidArgument("IvfPqIndex must be trained before search()");
    }

    const MetricType metric = params.override_metric ? params.metric : config_.metric;
    if (!is_valid_metric(metric)) {
        return Status::InvalidArgument("Invalid MetricType");
    }

    std::vector<float> q_scratch;
    const float* q_ptr = nullptr;
    Status s = extract_fp32_vector(query, config_.dimensions, q_scratch, q_ptr);
    if (!s.ok()) return s;

    if (k == 0 || total_vectors_ == 0) {
        return Status::OK();
    }

    const uint32_t D = config_.dimensions;
    const uint32_t M = pq_.num_subspaces();
    const uint32_t Ks = pq_.centroids_per_subspace();
    const uint32_t ds = pq_.subspace_dim();
    const size_t cs = pq_.code_size();
    const SimdBackend resolved = resolve_simd_backend(
        params.simd_backend == SimdBackend::Auto ? config_.simd_backend : params.simd_backend);

    const uint32_t effective_nprobe = (std::min)(
        params.nprobe == 0 ? config_.default_nprobe : params.nprobe,
        config_.num_lists);

    // ---- Stage 1: Coarse Voronoi Cell Pruning ----
    const auto t_coarse_start = std::chrono::steady_clock::now();
    std::vector<CoarseCellHit> cells;
    s = coarse_.find_nearest_cells(
        VectorSpan(q_ptr, D), effective_nprobe, metric, cells, resolved);
    if (!s.ok()) return s;
    const auto t_coarse_end = std::chrono::steady_clock::now();

    // ---- Stage 2: Per-Cell Inverted List O(M) PQ ADC Scan ----
    const size_t limit = (std::min)(k, total_vectors_);
    std::priority_queue<VectorSearchResult, std::vector<VectorSearchResult>, SearchResultWorstFirst> heap;

    const auto push_candidate = [&](VectorId id, uint32_t list_id, float dist) {
        const VectorSearchResult cand{id, static_cast<size_t>(list_id), dist};
        if (heap.size() < limit) {
            heap.push(cand);
        } else if (SearchResultBestFirst{}(cand, heap.top())) {
            heap.pop();
            heap.push(cand);
        }
    };

    size_t candidates_evaluated = 0;

    if (!config_.by_residual) {
        // Non-residual PQ: build one M x Ks LUT for the query and scan probed cells.
        PqDistanceTable lut;
        s = pq_.build_distance_table(VectorSpan(q_ptr, D), metric, lut, resolved);
        if (!s.ok()) return s;

        const bool use_sq_l2 = (metric == MetricType::L2Distance);
        for (const auto& cell : cells) {
            const InvertedList& list = lists_[cell.list_id];
            const size_t n_list = list.ids.size();
            const uint8_t* codes_base = list.codes.data();
            for (size_t i = 0; i < n_list; ++i) {
                if (predicate != nullptr &&
                    !(*predicate)(list.ids[i], list.timestamps[i], cell.list_id)) {
                    continue;
                }
                ++candidates_evaluated;
                const float dist = pq_.asymmetric_distance_with_table(
                    lut, codes_base + i * cs, use_sq_l2);
                push_candidate(list.ids[i], cell.list_id, dist);
            }
        }
    } else if (metric == MetricType::L2Distance) {
        // Residual L2: ||q - (c_l + r_hat)||_2^2 == ||(q - c_l) - r_hat||_2^2
        std::vector<float> q_res(D);
        PqDistanceTable lut;
        for (const auto& cell : cells) {
            const InvertedList& list = lists_[cell.list_id];
            const size_t n_list = list.ids.size();
            if (n_list == 0) {
                continue;
            }
            bool lut_built = false;
            const uint8_t* codes_base = list.codes.data();
            for (size_t i = 0; i < n_list; ++i) {
                if (predicate != nullptr &&
                    !(*predicate)(list.ids[i], list.timestamps[i], cell.list_id)) {
                    continue;
                }
                if (!lut_built) {
                    const std::span<const float> c = coarse_.centroid(cell.list_id);
                    for (uint32_t d = 0; d < D; ++d) {
                        q_res[d] = q_ptr[d] - c[d];
                    }
                    s = pq_.build_distance_table(
                        VectorSpan(q_res.data(), D), MetricType::L2Distance, lut, resolved);
                    if (!s.ok()) return s;
                    lut_built = true;
                }
                ++candidates_evaluated;
                const float dist_sq = pq_.asymmetric_distance_with_table(
                    lut, codes_base + i * cs, /*squared_l2=*/true);
                push_candidate(list.ids[i], cell.list_id, dist_sq);
            }
        }
    } else if (metric == MetricType::DotProduct) {
        // Residual DotProduct: -(q . (c_l + r_hat)) == -(q . c_l) + sum_m (-(q^(m) . C_m[k_m]))
        // LUT is invariant across all probed cells!
        PqDistanceTable lut;
        s = pq_.build_distance_table(VectorSpan(q_ptr, D), MetricType::DotProduct, lut, resolved);
        if (!s.ok()) return s;

        for (const auto& cell : cells) {
            const InvertedList& list = lists_[cell.list_id];
            const size_t n_list = list.ids.size();
            if (n_list == 0) {
                continue;
            }
            const std::span<const float> c = coarse_.centroid(cell.list_id);
            const float cell_offset = -dot_product_fp32(q_ptr, c.data(), D, resolved);

            const uint8_t* codes_base = list.codes.data();
            for (size_t i = 0; i < n_list; ++i) {
                if (predicate != nullptr &&
                    !(*predicate)(list.ids[i], list.timestamps[i], cell.list_id)) {
                    continue;
                }
                ++candidates_evaluated;
                const float pq_term = pq_.asymmetric_distance_with_table(
                    lut, codes_base + i * cs, false);
                push_candidate(list.ids[i], cell.list_id, cell_offset + pq_term);
            }
        }
    } else {
        // Residual CosineSimilarity: exact zero-decode O(M) Cosine ADC on (c_l + r_hat)
        const float q_norm = l2_norm_fp32(q_ptr, D, resolved);
        const bool q_is_zero = (q_norm <= 0.0f);

        std::vector<float> q_unit(D, 0.0f);
        std::vector<float> q_dot_pq;
        std::vector<float> sub_norm_sq;
        const bool is_8bit = (pq_.bits_per_code() == 8u);

        if (!q_is_zero) {
            const float inv_q = 1.0f / q_norm;
            for (uint32_t d = 0; d < D; ++d) {
                q_unit[d] = q_ptr[d] * inv_q;
            }
            q_dot_pq.resize(static_cast<size_t>(M) * Ks);
            sub_norm_sq.resize(static_cast<size_t>(M) * Ks);

            // Precompute q_unit^(m) . C_m[k] once per query
            for (uint32_t m = 0; m < M; ++m) {
                const float* q_sub = q_unit.data() + static_cast<size_t>(m) * ds;
                for (uint32_t k_idx = 0; k_idx < Ks; ++k_idx) {
                    const std::span<const float> pq_c = pq_.centroid(m, k_idx);
                    float dot = 0.0f;
                    if (ds >= 8u) {
                        dot = dot_product_fp32(q_sub, pq_c.data(), ds, resolved);
                    } else {
                        for (uint32_t d = 0; d < ds; ++d) {
                            dot += q_sub[d] * pq_c[d];
                        }
                    }
                    q_dot_pq[static_cast<size_t>(m) * Ks + k_idx] = dot;
                }
            }
        }

        for (const auto& cell : cells) {
            const InvertedList& list = lists_[cell.list_id];
            const size_t n_list = list.ids.size();
            if (n_list == 0) {
                continue;
            }

            if (q_is_zero) {
                for (size_t i = 0; i < n_list; ++i) {
                    if (predicate != nullptr &&
                        !(*predicate)(list.ids[i], list.timestamps[i], cell.list_id)) {
                        continue;
                    }
                    ++candidates_evaluated;
                    push_candidate(list.ids[i], cell.list_id, 1.0f);
                }
                continue;
            }

            bool cell_tables_built = false;
            float q_dot_c = 0.0f;
            const uint8_t* codes_base = list.codes.data();
            for (size_t i = 0; i < n_list; ++i) {
                if (predicate != nullptr &&
                    !(*predicate)(list.ids[i], list.timestamps[i], cell.list_id)) {
                    continue;
                }
                if (!cell_tables_built) {
                    const std::span<const float> c = coarse_.centroid(cell.list_id);
                    q_dot_c = dot_product_fp32(q_unit.data(), c.data(), D, resolved);

                    // Per-cell exact subspace squared norm table: ||c_l^(m) + C_m[k]||_2^2 >= 0
                    for (uint32_t m = 0; m < M; ++m) {
                        const float* c_sub = c.data() + static_cast<size_t>(m) * ds;
                        for (uint32_t k_idx = 0; k_idx < Ks; ++k_idx) {
                            const std::span<const float> pq_c = pq_.centroid(m, k_idx);
                            float sum_sq = 0.0f;
                            for (uint32_t d = 0; d < ds; ++d) {
                                const float v = c_sub[d] + pq_c[d];
                                sum_sq += v * v;
                            }
                            sub_norm_sq[static_cast<size_t>(m) * Ks + k_idx] = sum_sq;
                        }
                    }
                    cell_tables_built = true;
                }
                ++candidates_evaluated;
                const float dist = is_8bit
                    ? eval_residual_cosine_adc_8bit(
                          codes_base + i * cs, M, Ks, q_dot_c, q_dot_pq.data(), sub_norm_sq.data())
                    : eval_residual_cosine_adc_4bit(
                          codes_base + i * cs, M, Ks, q_dot_c, q_dot_pq.data(), sub_norm_sq.data());
                push_candidate(list.ids[i], cell.list_id, dist);
            }
        }
    }

    const auto t_scan_end = std::chrono::steady_clock::now();

    out_results.resize(heap.size());
    for (size_t idx = heap.size(); idx > 0; --idx) {
        VectorSearchResult r = heap.top();
        heap.pop();
        if (metric == MetricType::L2Distance) {
            r.distance = std::sqrt((std::max)(0.0f, r.distance));
        }
        out_results[idx - 1] = r;
    }

    if (out_trace != nullptr) {
        out_trace->lists_probed = static_cast<uint32_t>(cells.size());
        out_trace->total_lists = config_.num_lists;
        out_trace->candidates_evaluated = candidates_evaluated;
        out_trace->total_indexed_vectors = total_vectors_;
        out_trace->pruned_fraction =
            (total_vectors_ > 0)
                ? (1.0 - static_cast<double>(candidates_evaluated) / static_cast<double>(total_vectors_))
                : 0.0;
        out_trace->coarse_time_us =
            std::chrono::duration<double, std::micro>(t_coarse_end - t_coarse_start).count();
        out_trace->scan_time_us =
            std::chrono::duration<double, std::micro>(t_scan_end - t_coarse_end).count();
    }

    return Status::OK();
}

Status IvfPqIndex::search_and_rerank(
    VectorSpan query,
    size_t k,
    size_t oversample_factor,
    const VectorTable& exact_table,
    std::vector<VectorSearchResult>& out_results,
    const IvfPqSearchParams& params,
    IvfPqSearchTrace* out_trace) const {
    if (oversample_factor == 0) {
        return Status::InvalidArgument("oversample_factor must be >= 1");
    }
    if (exact_table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Exact VectorTable dimensions mismatch");
    }
    size_t candidate_k = 0;
    if (mul_overflow_size(k, oversample_factor, candidate_k)) {
        candidate_k = total_vectors_;
    }
    std::vector<VectorSearchResult> shortlist;
    Status s = search(query, candidate_k, shortlist, params, out_trace);
    if (!s.ok()) return s;
    const MetricType metric = params.override_metric ? params.metric : config_.metric;
    const SimdBackend backend =
        params.simd_backend == SimdBackend::Auto ? config_.simd_backend : params.simd_backend;
    return rerank_candidates(query, k, metric, exact_table, shortlist, out_results, backend);
}

Status IvfPqIndex::search_and_rerank(
    VectorSpan query,
    size_t k,
    size_t oversample_factor,
    const MMapVectorTable& exact_table,
    std::vector<VectorSearchResult>& out_results,
    const IvfPqSearchParams& params,
    IvfPqSearchTrace* out_trace) const {
    if (oversample_factor == 0) {
        return Status::InvalidArgument("oversample_factor must be >= 1");
    }
    if (exact_table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Exact MMapVectorTable dimensions mismatch");
    }
    size_t candidate_k = 0;
    if (mul_overflow_size(k, oversample_factor, candidate_k)) {
        candidate_k = total_vectors_;
    }
    std::vector<VectorSearchResult> shortlist;
    Status s = search(query, candidate_k, shortlist, params, out_trace);
    if (!s.ok()) return s;
    const MetricType metric = params.override_metric ? params.metric : config_.metric;
    const SimdBackend backend =
        params.simd_backend == SimdBackend::Auto ? config_.simd_backend : params.simd_backend;
    return rerank_candidates(query, k, metric, exact_table, shortlist, out_results, backend);
}

size_t IvfPqIndex::list_size(uint32_t list_id) const noexcept {
    if (list_id >= lists_.size()) {
        return 0;
    }
    return lists_[list_id].ids.size();
}

std::span<const VectorId> IvfPqIndex::list_ids(uint32_t list_id) const noexcept {
    if (list_id >= lists_.size()) {
        return {};
    }
    return lists_[list_id].ids;
}

std::span<const Timestamp> IvfPqIndex::list_timestamps(uint32_t list_id) const noexcept {
    if (list_id >= lists_.size()) {
        return {};
    }
    return lists_[list_id].timestamps;
}

IvfPqStats IvfPqIndex::stats() const noexcept {
    IvfPqStats st{};
    st.vector_count = total_vectors_;
    st.dimensions = config_.dimensions;
    st.num_lists = config_.num_lists;
    st.code_bytes_per_vector = pq_.code_size();
    st.raw_fp32_bytes = total_vectors_ * static_cast<size_t>(config_.dimensions) * sizeof(float);
    st.compressed_codes_bytes = total_vectors_ * st.code_bytes_per_vector;
    st.metadata_bytes = coarse_.centroids_bytes() + pq_.codebook_bytes();
    st.total_compressed_bytes = st.compressed_codes_bytes + st.metadata_bytes;

    if (!lists_.empty()) {
        size_t min_sz = (std::numeric_limits<size_t>::max)();
        size_t max_sz = 0;
        uint32_t non_empty = 0;
        double sum_sq = 0.0;
        for (const auto& list : lists_) {
            const size_t sz = list.ids.size();
            if (sz > 0) {
                ++non_empty;
            }
            if (sz < min_sz) min_sz = sz;
            if (sz > max_sz) max_sz = sz;
            const double dsz = static_cast<double>(sz);
            sum_sq += dsz * dsz;
        }
        st.non_empty_lists = non_empty;
        st.min_list_size = min_sz;
        st.max_list_size = max_sz;
        st.avg_list_size = static_cast<double>(total_vectors_) / static_cast<double>(lists_.size());
        if (total_vectors_ > 0) {
            const double n_sq = static_cast<double>(total_vectors_) * static_cast<double>(total_vectors_);
            st.imbalance_factor = static_cast<double>(lists_.size()) * sum_sq / n_sq;
        }
    }

    if (st.compressed_codes_bytes > 0) {
        st.compression_ratio =
            static_cast<double>(st.raw_fp32_bytes) / static_cast<double>(st.compressed_codes_bytes);
    }
    if (st.total_compressed_bytes > 0 && st.raw_fp32_bytes > 0) {
        st.effective_compression_ratio =
            static_cast<double>(st.raw_fp32_bytes) / static_cast<double>(st.total_compressed_bytes);
    }
    if (st.raw_fp32_bytes > 0) {
        st.ram_savings_ratio =
            1.0 - (static_cast<double>(st.compressed_codes_bytes) / static_cast<double>(st.raw_fp32_bytes));
    }
    return st;
}

Status IvfPqIndex::save(const std::filesystem::path& path) const {
    if (!trained_) {
        return Status::InvalidArgument("Cannot save an untrained IvfPqIndex");
    }

    std::vector<uint8_t> coarse_blob;
    Status s = coarse_.serialize(coarse_blob);
    if (!s.ok()) return s;

    std::vector<uint8_t> pq_blob;
    s = pq_.serialize(pq_blob);
    if (!s.ok()) return s;

    const size_t cs = pq_.code_size();
    std::vector<uint8_t> buf;
    buf.reserve(
        72 + 8 + coarse_blob.size() + pq_blob.size() +
        static_cast<size_t>(config_.num_lists) * 4 +
        total_vectors_ * (cs + 16) + 4);

    // 72-byte fixed header
    append_u64(buf, IVF_PQ_INDEX_MAGIC);
    append_u32(buf, IVF_PQ_FORMAT_VERSION);
    append_u32(buf, config_.dimensions);
    append_u32(buf, config_.num_lists);
    append_u32(buf, config_.num_subspaces);
    append_u32(buf, config_.bits_per_code);
    append_u8(buf, static_cast<uint8_t>(config_.metric));
    append_u8(buf, config_.by_residual ? 1u : 0u);
    append_u8(buf, 0u);
    append_u8(buf, 0u);
    append_u32(buf, config_.default_nprobe);
    append_u32(buf, config_.coarse_kmeans_iterations);
    append_u32(buf, config_.pq_kmeans_iterations);
    append_f32(buf, config_.convergence_tolerance);
    append_u32(buf, config_.max_training_samples);
    append_u32(buf, 0u);
    append_u64(buf, config_.seed);
    append_u64(buf, static_cast<uint64_t>(total_vectors_));

    // Embedded CoarseQuantizer & ProductQuantizer blobs
    append_u32(buf, static_cast<uint32_t>(coarse_blob.size()));
    buf.insert(buf.end(), coarse_blob.begin(), coarse_blob.end());
    append_u32(buf, static_cast<uint32_t>(pq_blob.size()));
    buf.insert(buf.end(), pq_blob.begin(), pq_blob.end());

    // Per-cell inverted lists
    for (uint32_t l = 0; l < config_.num_lists; ++l) {
        const InvertedList& list = lists_[l];
        const uint32_t list_len = static_cast<uint32_t>(list.ids.size());
        append_u32(buf, list_len);
        if (list_len > 0) {
            buf.insert(buf.end(), list.codes.begin(), list.codes.end());
            for (uint32_t i = 0; i < list_len; ++i) {
                append_u64(buf, list.ids[i]);
            }
            for (uint32_t i = 0; i < list_len; ++i) {
                append_u64(buf, list.timestamps[i]);
            }
        }
    }

    const uint32_t crc = CRC32C::calculate(buf.data(), buf.size());
    append_u32(buf, CRC32C::mask(crc));

    return atomic_write_file(path, buf);
}

Status IvfPqIndex::load(
    const std::filesystem::path& path,
    IvfPqIndex& out,
    bool verify_checksum) {
    std::vector<uint8_t> bytes;
    Status s = read_entire_file(path, bytes);
    if (!s.ok()) return s;

    if (bytes.size() < 76) {
        return Status::Corruption("IVF-PQ file too small");
    }

    const size_t payload_len = bytes.size() - 4;
    if (verify_checksum) {
        const uint32_t stored_crc = CRC32C::unmask(get_u32_le(bytes.data() + payload_len));
        const uint32_t actual_crc = CRC32C::calculate(bytes.data(), payload_len);
        if (stored_crc != actual_crc) {
            return Status::Corruption("IVF-PQ file CRC32-C checksum mismatch");
        }
    }

    const uint64_t magic = get_u64_le(bytes.data() + 0);
    const uint32_t version = get_u32_le(bytes.data() + 8);
    if (magic != IVF_PQ_INDEX_MAGIC) {
        return Status::Corruption("Invalid IVF-PQ file magic");
    }
    if (version != IVF_PQ_FORMAT_VERSION) {
        return Status::Corruption("Unsupported IVF-PQ format version");
    }

    IvfPqConfig cfg{};
    cfg.dimensions = get_u32_le(bytes.data() + 12);
    cfg.num_lists = get_u32_le(bytes.data() + 16);
    cfg.num_subspaces = get_u32_le(bytes.data() + 20);
    cfg.bits_per_code = get_u32_le(bytes.data() + 24);
    cfg.metric = static_cast<MetricType>(bytes[28]);
    cfg.by_residual = ((bytes[29] & 0x01u) != 0u);
    cfg.default_nprobe = get_u32_le(bytes.data() + 32);
    cfg.coarse_kmeans_iterations = get_u32_le(bytes.data() + 36);
    cfg.pq_kmeans_iterations = get_u32_le(bytes.data() + 40);
    cfg.convergence_tolerance = get_f32_le(bytes.data() + 44);
    cfg.max_training_samples = get_u32_le(bytes.data() + 48);
    cfg.seed = get_u64_le(bytes.data() + 56);
    const uint64_t declared_total = get_u64_le(bytes.data() + 64);

    IvfPqIndex idx;
    s = IvfPqIndex::create(cfg, idx);
    if (!s.ok()) {
        return Status::Corruption("Corrupted IVF-PQ header config: " + s.to_string());
    }

    size_t off = 72;
    if (off + 4 > payload_len) {
        return Status::Corruption("Truncated CoarseQuantizer length");
    }
    const uint32_t coarse_len = get_u32_le(bytes.data() + off);
    off += 4;
    if (coarse_len > payload_len - off) {
        return Status::Corruption("Truncated CoarseQuantizer payload");
    }
    s = CoarseQuantizer::deserialize(
        std::span<const uint8_t>(bytes.data() + off, coarse_len), idx.coarse_);
    if (!s.ok()) return s;
    off += coarse_len;

    if (idx.coarse_.dimensions() != cfg.dimensions || idx.coarse_.num_lists() != cfg.num_lists) {
        return Status::Corruption("CoarseQuantizer dimensions/num_lists mismatch with header");
    }

    if (off + 4 > payload_len) {
        return Status::Corruption("Truncated ProductQuantizer length");
    }
    const uint32_t pq_len = get_u32_le(bytes.data() + off);
    off += 4;
    if (pq_len > payload_len - off) {
        return Status::Corruption("Truncated ProductQuantizer payload");
    }
    s = ProductQuantizer::deserialize(
        std::span<const uint8_t>(bytes.data() + off, pq_len), idx.pq_);
    if (!s.ok()) return s;
    off += pq_len;

    if (idx.pq_.dimensions() != cfg.dimensions ||
        idx.pq_.num_subspaces() != cfg.num_subspaces ||
        idx.pq_.bits_per_code() != cfg.bits_per_code) {
        return Status::Corruption("ProductQuantizer metadata mismatch with header");
    }

    const size_t cs = idx.pq_.code_size();
    idx.lists_.resize(cfg.num_lists);
    if (declared_total > 0 && declared_total <= (payload_len / (cs + 16) + 1)) {
        idx.id_to_location_.reserve(static_cast<size_t>(declared_total));
    }

    size_t read_total = 0;
    for (uint32_t l = 0; l < cfg.num_lists; ++l) {
        if (off + 4 > payload_len) {
            return Status::Corruption("Truncated inverted list length");
        }
        const uint32_t list_len = get_u32_le(bytes.data() + off);
        off += 4;

        size_t codes_bytes = 0;
        size_t ids_bytes = 0;
        if (mul_overflow_size(list_len, cs, codes_bytes) ||
            mul_overflow_size(list_len, 8, ids_bytes) ||
            codes_bytes > payload_len - off ||
            ids_bytes > (payload_len - off - codes_bytes) / 2) {
            return Status::Corruption("Truncated inverted list payload");
        }

        InvertedList& list = idx.lists_[l];
        list.codes.assign(bytes.data() + off, bytes.data() + off + codes_bytes);
        off += codes_bytes;

        list.ids.resize(list_len);
        for (uint32_t i = 0; i < list_len; ++i) {
            const VectorId id = get_u64_le(bytes.data() + off + static_cast<size_t>(i) * 8);
            list.ids[i] = id;
            auto [it, inserted] = idx.id_to_location_.emplace(id, VectorLocation{l, i});
            if (!inserted) {
                return Status::Corruption("Duplicate VectorId detected while loading IVF-PQ file");
            }
        }
        off += ids_bytes;

        list.timestamps.resize(list_len);
        for (uint32_t i = 0; i < list_len; ++i) {
            list.timestamps[i] = get_u64_le(bytes.data() + off + static_cast<size_t>(i) * 8);
        }
        off += ids_bytes;

        read_total += list_len;
    }

    if (off != payload_len || read_total != declared_total) {
        return Status::Corruption("IVF-PQ file size or total vector count mismatch");
    }

    idx.total_vectors_ = read_total;
    idx.trained_ = true;
    out = std::move(idx);
    return Status::OK();
}

} // namespace vortex
