#include "vortex/quantization.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
    #define VORTEX_Q_ARCH_X86_64 1
    #include <immintrin.h>
#else
    #define VORTEX_Q_ARCH_X86_64 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
    #define VORTEX_Q_ARCH_ARM64 1
    #include <arm_neon.h>
#else
    #define VORTEX_Q_ARCH_ARM64 0
#endif

#if defined(_MSC_VER)
    #define VORTEX_Q_TARGET_SSE2
    #define VORTEX_Q_TARGET_AVX2
    #define VORTEX_Q_TARGET_AVX2_FMA
#elif defined(__GNUC__) || defined(__clang__)
    #if VORTEX_Q_ARCH_X86_64
        #define VORTEX_Q_TARGET_SSE2 __attribute__((target("sse2")))
        #define VORTEX_Q_TARGET_AVX2 __attribute__((target("avx2")))
        #define VORTEX_Q_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
    #else
        #define VORTEX_Q_TARGET_SSE2
        #define VORTEX_Q_TARGET_AVX2
        #define VORTEX_Q_TARGET_AVX2_FMA
    #endif
#else
    #define VORTEX_Q_TARGET_SSE2
    #define VORTEX_Q_TARGET_AVX2
    #define VORTEX_Q_TARGET_AVX2_FMA
#endif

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

inline bool add_overflow_size(size_t a, size_t b, size_t& out) noexcept {
    if (a > (std::numeric_limits<size_t>::max)() - b) {
        return true;
    }
    out = a + b;
    return false;
}

inline float fast_subspace_l2_sq(
    const float* a,
    const float* b,
    uint32_t ds,
    SimdBackend resolved) noexcept {
    if (ds < 8u) {
        float acc = 0.0f;
        for (uint32_t d = 0; d < ds; ++d) {
            const float diff = a[d] - b[d];
            acc += diff * diff;
        }
        return acc;
    }
    return l2_squared_fp32(a, b, ds, resolved);
}

inline bool is_valid_metric(MetricType metric) noexcept {
    return metric == MetricType::L2Distance ||
           metric == MetricType::CosineSimilarity ||
           metric == MetricType::DotProduct;
}

// Deterministic SplitMix64 PRNG for reproducible K-Means++ initialization & subsampling
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    /// Uniform double in [0.0, 1.0)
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

// Bounded max-heap comparator: keeps k smallest distances; deterministic tie-break on VectorId.
struct SearchResultWorstFirst {
    bool operator()(const VectorSearchResult& a, const VectorSearchResult& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance; // max-heap puts largest distance on top
        }
        return a.id < b.id; // larger id evicted first on exact tie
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
            return Status::IOError("Failed while writing quantized table file: " + tmp_path.string());
        }
    }

    if (std::filesystem::exists(path, ec)) {
        std::filesystem::remove(path, ec);
    }
    ec.clear();
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return Status::IOError("Failed to atomically rename quantized table file: " + path.string());
    }
    return Status::OK();
}

Status read_entire_file(const std::filesystem::path& path, std::vector<uint8_t>& out_bytes) {
    out_bytes.clear();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return Status::NotFound("Quantized table file not found: " + path.string());
    }
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::IOError("Failed to query file size: " + ec.message());
    }
    if (sz == 0) {
        return Status::Corruption("Quantized table file is empty");
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::IOError("Failed to open quantized table file: " + path.string());
    }
    out_bytes.resize(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char*>(out_bytes.data()), static_cast<std::streamsize>(sz));
    if (!ifs || static_cast<size_t>(ifs.gcount()) != static_cast<size_t>(sz)) {
        out_bytes.clear();
        return Status::IOError("Failed to read quantized table file: " + path.string());
    }
    return Status::OK();
}

template <typename TableT>
Status extract_fp32_matrix(
    const TableT& table,
    uint32_t expected_dims,
    std::vector<float>& out_flat,
    size_t& out_count) {
    out_flat.clear();
    out_count = 0;

    if (table.count() == 0) {
        return Status::InvalidArgument("Cannot train quantizer on an empty table");
    }
    if (table.dimensions() != expected_dims) {
        return Status::InvalidArgument("Table dimensions do not match quantizer configuration");
    }

    const size_t n = table.count();
    size_t total_elems = 0;
    if (mul_overflow_size(n, expected_dims, total_elems)) {
        return Status::OutOfMemory("Training matrix size overflow");
    }

    out_flat.resize(total_elems);
    for (size_t i = 0; i < n; ++i) {
        VectorSpan row = table.get_by_slot(i);
        std::span<float> dst(out_flat.data() + i * expected_dims, expected_dims);
        Status s = row.copy_as_fp32(dst);
        if (!s.ok()) {
            out_flat.clear();
            return s;
        }
        for (uint32_t d = 0; d < expected_dims; ++d) {
            if (!std::isfinite(dst[d])) {
                out_flat.clear();
                return Status::InvalidArgument("Training vector contains NaN or Inf");
            }
        }
    }

    out_count = n;
    return Status::OK();
}

inline QuantizationStats compute_quantization_stats(
    size_t vector_count,
    uint32_t dimensions,
    size_t code_bytes_per_vector,
    size_t metadata_bytes) noexcept {
    QuantizationStats st{};
    st.vector_count = vector_count;
    st.dimensions = dimensions;
    st.code_bytes_per_vector = code_bytes_per_vector;
    st.raw_fp32_bytes = vector_count * static_cast<size_t>(dimensions) * sizeof(float);
    st.compressed_codes_bytes = vector_count * code_bytes_per_vector;
    st.metadata_bytes = metadata_bytes;
    st.total_compressed_bytes = st.compressed_codes_bytes + st.metadata_bytes;
    if (st.compressed_codes_bytes > 0) {
        st.compression_ratio =
            static_cast<double>(st.raw_fp32_bytes) / static_cast<double>(st.compressed_codes_bytes);
    }
    if (st.total_compressed_bytes > 0) {
        st.effective_compression_ratio =
            static_cast<double>(st.raw_fp32_bytes) / static_cast<double>(st.total_compressed_bytes);
    }
    if (st.raw_fp32_bytes > 0) {
        st.ram_savings_ratio = 1.0 - (static_cast<double>(st.compressed_codes_bytes) /
                                      static_cast<double>(st.raw_fp32_bytes));
    }
    return st;
}

// ============================================================================
// SIMD-Accelerated SQ8 Asymmetric Distance Computation (ADC) Kernels
// ============================================================================

struct Sq8CosineTriple {
    float dot = 0.0f;
    float norm_q = 0.0f;
    float norm_x = 0.0f;
};

inline float finalize_sq8_cosine_distance(const Sq8CosineTriple& t) noexcept {
    const double denom_sq = static_cast<double>(t.norm_q) * static_cast<double>(t.norm_x);
    if (denom_sq <= 0.0 || !std::isfinite(denom_sq)) {
        return 1.0f;
    }
    double sim = static_cast<double>(t.dot) / std::sqrt(denom_sq);
    if (sim > 1.0) sim = 1.0;
    if (sim < -1.0) sim = -1.0;
    const float dist = static_cast<float>(1.0 - sim);
    if (dist < 0.0f) return 0.0f;
    if (dist > 2.0f) return 2.0f;
    return dist;
}

// --- Portable Scalar SQ8 ADC ---

float sq8_l2_sq_scalar(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    double acc = 0.0;
    for (size_t i = 0; i < dims; ++i) {
        const float x_hat = offsets[i] + static_cast<float>(code[i]) * scales[i];
        const double diff = static_cast<double>(query[i]) - static_cast<double>(x_hat);
        acc += diff * diff;
    }
    return static_cast<float>(acc);
}

float sq8_dot_scalar(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    double acc = 0.0;
    for (size_t i = 0; i < dims; ++i) {
        const float x_hat = offsets[i] + static_cast<float>(code[i]) * scales[i];
        acc += static_cast<double>(query[i]) * static_cast<double>(x_hat);
    }
    return static_cast<float>(acc);
}

Sq8CosineTriple sq8_cosine_scalar(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    double dot = 0.0;
    double nq = 0.0;
    double nx = 0.0;
    for (size_t i = 0; i < dims; ++i) {
        const double q = static_cast<double>(query[i]);
        const double x = static_cast<double>(offsets[i] + static_cast<float>(code[i]) * scales[i]);
        dot += q * x;
        nq += q * q;
        nx += x * x;
    }
    return Sq8CosineTriple{
        static_cast<float>(dot),
        static_cast<float>(nq),
        static_cast<float>(nx)
    };
}

#if VORTEX_Q_ARCH_X86_64

#define VORTEX_Q_HSUM128(vec_expr, out_float)                                     \
    do {                                                                          \
        __m128 _s_ = (vec_expr);                                                  \
        __m128 _sh_ = _mm_shuffle_ps(_s_, _s_, _MM_SHUFFLE(2, 3, 0, 1));          \
        _s_ = _mm_add_ps(_s_, _sh_);                                              \
        _s_ = _mm_add_ss(_s_, _mm_movehl_ps(_sh_, _s_));                          \
        (out_float) = _mm_cvtss_f32(_s_);                                         \
    } while (0)

#define VORTEX_Q_HSUM256(vec_expr, out_float)                                     \
    do {                                                                          \
        __m256 _v_ = (vec_expr);                                                  \
        __m128 _s_ = _mm_add_ps(_mm256_castps256_ps128(_v_),                      \
                                _mm256_extractf128_ps(_v_, 1));                   \
        __m128 _sh_ = _mm_shuffle_ps(_s_, _s_, _MM_SHUFFLE(2, 3, 0, 1));          \
        _s_ = _mm_add_ps(_s_, _sh_);                                              \
        _s_ = _mm_add_ss(_s_, _mm_movehl_ps(_sh_, _s_));                          \
        (out_float) = _mm_cvtss_f32(_s_);                                         \
    } while (0)

// --- x86-64 SSE2 SQ8 ADC (pure SSE2; no SSE4.1 required) ---

VORTEX_Q_TARGET_SSE2
float sq8_l2_sq_sse2(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    const __m128i zero = _mm_setzero_si128();
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    size_t i = 0;

    for (; i + 8 <= dims; i += 8) {
        uint32_t w0 = 0, w1 = 0;
        std::memcpy(&w0, code + i, 4);
        std::memcpy(&w1, code + i + 4, 4);

        __m128i v0 = _mm_cvtsi32_si128(static_cast<int>(w0));
        v0 = _mm_unpacklo_epi8(v0, zero);
        v0 = _mm_unpacklo_epi16(v0, zero);
        const __m128 x0 = _mm_add_ps(
            _mm_loadu_ps(offsets + i),
            _mm_mul_ps(_mm_cvtepi32_ps(v0), _mm_loadu_ps(scales + i)));
        const __m128 d0 = _mm_sub_ps(_mm_loadu_ps(query + i), x0);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(d0, d0));

        __m128i v1 = _mm_cvtsi32_si128(static_cast<int>(w1));
        v1 = _mm_unpacklo_epi8(v1, zero);
        v1 = _mm_unpacklo_epi16(v1, zero);
        const __m128 x1 = _mm_add_ps(
            _mm_loadu_ps(offsets + i + 4),
            _mm_mul_ps(_mm_cvtepi32_ps(v1), _mm_loadu_ps(scales + i + 4)));
        const __m128 d1 = _mm_sub_ps(_mm_loadu_ps(query + i + 4), x1);
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(d1, d1));
    }

    for (; i + 4 <= dims; i += 4) {
        uint32_t w0 = 0;
        std::memcpy(&w0, code + i, 4);
        __m128i v0 = _mm_cvtsi32_si128(static_cast<int>(w0));
        v0 = _mm_unpacklo_epi8(v0, zero);
        v0 = _mm_unpacklo_epi16(v0, zero);
        const __m128 x0 = _mm_add_ps(
            _mm_loadu_ps(offsets + i),
            _mm_mul_ps(_mm_cvtepi32_ps(v0), _mm_loadu_ps(scales + i)));
        const __m128 d0 = _mm_sub_ps(_mm_loadu_ps(query + i), x0);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(d0, d0));
    }

    __m128 sum = _mm_add_ps(acc0, acc1);
    __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_ps(sum, shuf);
    sum = _mm_add_ss(sum, _mm_movehl_ps(shuf, sum));
    float total = _mm_cvtss_f32(sum);

    for (; i < dims; ++i) {
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        const float d = query[i] - x;
        total += d * d;
    }
    return total;
}

VORTEX_Q_TARGET_SSE2
float sq8_dot_sse2(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    const __m128i zero = _mm_setzero_si128();
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    size_t i = 0;

    for (; i + 8 <= dims; i += 8) {
        uint32_t w0 = 0, w1 = 0;
        std::memcpy(&w0, code + i, 4);
        std::memcpy(&w1, code + i + 4, 4);

        __m128i v0 = _mm_cvtsi32_si128(static_cast<int>(w0));
        v0 = _mm_unpacklo_epi8(v0, zero);
        v0 = _mm_unpacklo_epi16(v0, zero);
        const __m128 x0 = _mm_add_ps(
            _mm_loadu_ps(offsets + i),
            _mm_mul_ps(_mm_cvtepi32_ps(v0), _mm_loadu_ps(scales + i)));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(query + i), x0));

        __m128i v1 = _mm_cvtsi32_si128(static_cast<int>(w1));
        v1 = _mm_unpacklo_epi8(v1, zero);
        v1 = _mm_unpacklo_epi16(v1, zero);
        const __m128 x1 = _mm_add_ps(
            _mm_loadu_ps(offsets + i + 4),
            _mm_mul_ps(_mm_cvtepi32_ps(v1), _mm_loadu_ps(scales + i + 4)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(query + i + 4), x1));
    }

    for (; i + 4 <= dims; i += 4) {
        uint32_t w0 = 0;
        std::memcpy(&w0, code + i, 4);
        __m128i v0 = _mm_cvtsi32_si128(static_cast<int>(w0));
        v0 = _mm_unpacklo_epi8(v0, zero);
        v0 = _mm_unpacklo_epi16(v0, zero);
        const __m128 x0 = _mm_add_ps(
            _mm_loadu_ps(offsets + i),
            _mm_mul_ps(_mm_cvtepi32_ps(v0), _mm_loadu_ps(scales + i)));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(query + i), x0));
    }

    __m128 sum = _mm_add_ps(acc0, acc1);
    __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_ps(sum, shuf);
    sum = _mm_add_ss(sum, _mm_movehl_ps(shuf, sum));
    float total = _mm_cvtss_f32(sum);

    for (; i < dims; ++i) {
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        total += query[i] * x;
    }
    return total;
}

VORTEX_Q_TARGET_SSE2
Sq8CosineTriple sq8_cosine_sse2(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    const __m128i zero = _mm_setzero_si128();
    __m128 acc_dot = _mm_setzero_ps();
    __m128 acc_nq = _mm_setzero_ps();
    __m128 acc_nx = _mm_setzero_ps();
    size_t i = 0;

    for (; i + 4 <= dims; i += 4) {
        uint32_t w = 0;
        std::memcpy(&w, code + i, 4);
        __m128i vi = _mm_cvtsi32_si128(static_cast<int>(w));
        vi = _mm_unpacklo_epi8(vi, zero);
        vi = _mm_unpacklo_epi16(vi, zero);
        const __m128 qv = _mm_loadu_ps(query + i);
        const __m128 xv = _mm_add_ps(
            _mm_loadu_ps(offsets + i),
            _mm_mul_ps(_mm_cvtepi32_ps(vi), _mm_loadu_ps(scales + i)));
        acc_dot = _mm_add_ps(acc_dot, _mm_mul_ps(qv, xv));
        acc_nq = _mm_add_ps(acc_nq, _mm_mul_ps(qv, qv));
        acc_nx = _mm_add_ps(acc_nx, _mm_mul_ps(xv, xv));
    }

    float dot = 0.0f;
    float nq = 0.0f;
    float nx = 0.0f;
    VORTEX_Q_HSUM128(acc_dot, dot);
    VORTEX_Q_HSUM128(acc_nq, nq);
    VORTEX_Q_HSUM128(acc_nx, nx);
    for (; i < dims; ++i) {
        const float q = query[i];
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        dot += q * x;
        nq += q * q;
        nx += x * x;
    }
    return Sq8CosineTriple{dot, nq, nx};
}

// --- x86-64 AVX2 SQ8 ADC ---

VORTEX_Q_TARGET_AVX2
float sq8_l2_sq_avx2(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 16 <= dims; i += 16) {
        const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0));
        const __m256 x0 = _mm256_add_ps(
            _mm256_loadu_ps(offsets + i),
            _mm256_mul_ps(c0, _mm256_loadu_ps(scales + i)));
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(query + i), x0);
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));

        const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i + 8));
        const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r1));
        const __m256 x1 = _mm256_add_ps(
            _mm256_loadu_ps(offsets + i + 8),
            _mm256_mul_ps(c1, _mm256_loadu_ps(scales + i + 8)));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(query + i + 8), x1);
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, d1));
    }

    for (; i + 8 <= dims; i += 8) {
        const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0));
        const __m256 x0 = _mm256_add_ps(
            _mm256_loadu_ps(offsets + i),
            _mm256_mul_ps(c0, _mm256_loadu_ps(scales + i)));
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(query + i), x0);
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
    }

    const __m256 sum256 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(sum256);
    __m128 hi = _mm256_extractf128_ps(sum256, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_ps(sum, shuf);
    sum = _mm_add_ss(sum, _mm_movehl_ps(shuf, sum));
    float total = _mm_cvtss_f32(sum);

    for (; i < dims; ++i) {
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        const float d = query[i] - x;
        total += d * d;
    }
    return total;
}

VORTEX_Q_TARGET_AVX2
float sq8_dot_avx2(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 16 <= dims; i += 16) {
        const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0));
        const __m256 x0 = _mm256_add_ps(
            _mm256_loadu_ps(offsets + i),
            _mm256_mul_ps(c0, _mm256_loadu_ps(scales + i)));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(query + i), x0));

        const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i + 8));
        const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r1));
        const __m256 x1 = _mm256_add_ps(
            _mm256_loadu_ps(offsets + i + 8),
            _mm256_mul_ps(c1, _mm256_loadu_ps(scales + i + 8)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(query + i + 8), x1));
    }

    for (; i + 8 <= dims; i += 8) {
        const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0));
        const __m256 x0 = _mm256_add_ps(
            _mm256_loadu_ps(offsets + i),
            _mm256_mul_ps(c0, _mm256_loadu_ps(scales + i)));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(query + i), x0));
    }

    const __m256 sum256 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(sum256);
    __m128 hi = _mm256_extractf128_ps(sum256, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_ps(sum, shuf);
    sum = _mm_add_ss(sum, _mm_movehl_ps(shuf, sum));
    float total = _mm_cvtss_f32(sum);

    for (; i < dims; ++i) {
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        total += query[i] * x;
    }
    return total;
}

VORTEX_Q_TARGET_AVX2
Sq8CosineTriple sq8_cosine_avx2(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    __m256 acc_dot = _mm256_setzero_ps();
    __m256 acc_nq = _mm256_setzero_ps();
    __m256 acc_nx = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 8 <= dims; i += 8) {
        const __m128i r = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r));
        const __m256 q = _mm256_loadu_ps(query + i);
        const __m256 x = _mm256_add_ps(
            _mm256_loadu_ps(offsets + i),
            _mm256_mul_ps(c, _mm256_loadu_ps(scales + i)));
        acc_dot = _mm256_add_ps(acc_dot, _mm256_mul_ps(q, x));
        acc_nq = _mm256_add_ps(acc_nq, _mm256_mul_ps(q, q));
        acc_nx = _mm256_add_ps(acc_nx, _mm256_mul_ps(x, x));
    }

    float dot = 0.0f;
    float nq = 0.0f;
    float nx = 0.0f;
    VORTEX_Q_HSUM256(acc_dot, dot);
    VORTEX_Q_HSUM256(acc_nq, nq);
    VORTEX_Q_HSUM256(acc_nx, nx);
    for (; i < dims; ++i) {
        const float q = query[i];
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        dot += q * x;
        nq += q * q;
        nx += x * x;
    }
    return Sq8CosineTriple{dot, nq, nx};
}

// --- x86-64 AVX2 + FMA3 SQ8 ADC ---

VORTEX_Q_TARGET_AVX2_FMA
float sq8_l2_sq_avx2_fma(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 16 <= dims; i += 16) {
        const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0));
        const __m256 x0 = _mm256_fmadd_ps(
            c0, _mm256_loadu_ps(scales + i), _mm256_loadu_ps(offsets + i));
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(query + i), x0);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i + 8));
        const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r1));
        const __m256 x1 = _mm256_fmadd_ps(
            c1, _mm256_loadu_ps(scales + i + 8), _mm256_loadu_ps(offsets + i + 8));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(query + i + 8), x1);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }

    for (; i + 8 <= dims; i += 8) {
        const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0));
        const __m256 x0 = _mm256_fmadd_ps(
            c0, _mm256_loadu_ps(scales + i), _mm256_loadu_ps(offsets + i));
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(query + i), x0);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    }

    const __m256 sum256 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(sum256);
    __m128 hi = _mm256_extractf128_ps(sum256, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_ps(sum, shuf);
    sum = _mm_add_ss(sum, _mm_movehl_ps(shuf, sum));
    float total = _mm_cvtss_f32(sum);

    for (; i < dims; ++i) {
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        const float d = query[i] - x;
        total += d * d;
    }
    return total;
}

VORTEX_Q_TARGET_AVX2_FMA
float sq8_dot_avx2_fma(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 16 <= dims; i += 16) {
        const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0));
        const __m256 x0 = _mm256_fmadd_ps(
            c0, _mm256_loadu_ps(scales + i), _mm256_loadu_ps(offsets + i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(query + i), x0, acc0);

        const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i + 8));
        const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r1));
        const __m256 x1 = _mm256_fmadd_ps(
            c1, _mm256_loadu_ps(scales + i + 8), _mm256_loadu_ps(offsets + i + 8));
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(query + i + 8), x1, acc1);
    }

    for (; i + 8 <= dims; i += 8) {
        const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0));
        const __m256 x0 = _mm256_fmadd_ps(
            c0, _mm256_loadu_ps(scales + i), _mm256_loadu_ps(offsets + i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(query + i), x0, acc0);
    }

    const __m256 sum256 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(sum256);
    __m128 hi = _mm256_extractf128_ps(sum256, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_ps(sum, shuf);
    sum = _mm_add_ss(sum, _mm_movehl_ps(shuf, sum));
    float total = _mm_cvtss_f32(sum);

    for (; i < dims; ++i) {
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        total += query[i] * x;
    }
    return total;
}

VORTEX_Q_TARGET_AVX2_FMA
Sq8CosineTriple sq8_cosine_avx2_fma(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    __m256 acc_dot = _mm256_setzero_ps();
    __m256 acc_nq = _mm256_setzero_ps();
    __m256 acc_nx = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 8 <= dims; i += 8) {
        const __m128i r = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r));
        const __m256 q = _mm256_loadu_ps(query + i);
        const __m256 x = _mm256_fmadd_ps(
            c, _mm256_loadu_ps(scales + i), _mm256_loadu_ps(offsets + i));
        acc_dot = _mm256_fmadd_ps(q, x, acc_dot);
        acc_nq = _mm256_fmadd_ps(q, q, acc_nq);
        acc_nx = _mm256_fmadd_ps(x, x, acc_nx);
    }

    float dot = 0.0f;
    float nq = 0.0f;
    float nx = 0.0f;
    VORTEX_Q_HSUM256(acc_dot, dot);
    VORTEX_Q_HSUM256(acc_nq, nq);
    VORTEX_Q_HSUM256(acc_nx, nx);
    for (; i < dims; ++i) {
        const float q = query[i];
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        dot += q * x;
        nq += q * q;
        nx += x * x;
    }
    return Sq8CosineTriple{dot, nq, nx};
}

#endif // VORTEX_Q_ARCH_X86_64

#if VORTEX_Q_ARCH_ARM64

// --- ARM64 NEON SQ8 ADC ---

float sq8_l2_sq_neon(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;

    for (; i + 8 <= dims; i += 8) {
        const uint8x8_t raw8 = vld1_u8(code + i);
        const uint16x8_t u16 = vmovl_u8(raw8);
        const float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
        const float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));

        const float32x4_t x0 = vfmaq_f32(vld1q_f32(offsets + i), c0, vld1q_f32(scales + i));
        const float32x4_t d0 = vsubq_f32(vld1q_f32(query + i), x0);
        acc0 = vfmaq_f32(acc0, d0, d0);

        const float32x4_t x1 = vfmaq_f32(vld1q_f32(offsets + i + 4), c1, vld1q_f32(scales + i + 4));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(query + i + 4), x1);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }

    float total = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dims; ++i) {
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        const float d = query[i] - x;
        total += d * d;
    }
    return total;
}

float sq8_dot_neon(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;

    for (; i + 8 <= dims; i += 8) {
        const uint8x8_t raw8 = vld1_u8(code + i);
        const uint16x8_t u16 = vmovl_u8(raw8);
        const float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
        const float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));

        const float32x4_t x0 = vfmaq_f32(vld1q_f32(offsets + i), c0, vld1q_f32(scales + i));
        acc0 = vfmaq_f32(acc0, vld1q_f32(query + i), x0);

        const float32x4_t x1 = vfmaq_f32(vld1q_f32(offsets + i + 4), c1, vld1q_f32(scales + i + 4));
        acc1 = vfmaq_f32(acc1, vld1q_f32(query + i + 4), x1);
    }

    float total = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dims; ++i) {
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        total += query[i] * x;
    }
    return total;
}

Sq8CosineTriple sq8_cosine_neon(
    const float* query,
    const uint8_t* code,
    const float* scales,
    const float* offsets,
    size_t dims) noexcept {
    float32x4_t acc_dot = vdupq_n_f32(0.0f);
    float32x4_t acc_nq = vdupq_n_f32(0.0f);
    float32x4_t acc_nx = vdupq_n_f32(0.0f);
    size_t i = 0;

    for (; i + 8 <= dims; i += 8) {
        const uint8x8_t raw8 = vld1_u8(code + i);
        const uint16x8_t u16 = vmovl_u8(raw8);
        const float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
        const float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));

        const float32x4_t q0 = vld1q_f32(query + i);
        const float32x4_t x0 = vfmaq_f32(vld1q_f32(offsets + i), c0, vld1q_f32(scales + i));
        acc_dot = vfmaq_f32(acc_dot, q0, x0);
        acc_nq = vfmaq_f32(acc_nq, q0, q0);
        acc_nx = vfmaq_f32(acc_nx, x0, x0);

        const float32x4_t q1 = vld1q_f32(query + i + 4);
        const float32x4_t x1 = vfmaq_f32(vld1q_f32(offsets + i + 4), c1, vld1q_f32(scales + i + 4));
        acc_dot = vfmaq_f32(acc_dot, q1, x1);
        acc_nq = vfmaq_f32(acc_nq, q1, q1);
        acc_nx = vfmaq_f32(acc_nx, x1, x1);
    }

    float dot = vaddvq_f32(acc_dot);
    float nq = vaddvq_f32(acc_nq);
    float nx = vaddvq_f32(acc_nx);
    for (; i < dims; ++i) {
        const float q = query[i];
        const float x = offsets[i] + static_cast<float>(code[i]) * scales[i];
        dot += q * x;
        nq += q * q;
        nx += x * x;
    }
    return Sq8CosineTriple{dot, nq, nx};
}

#endif // VORTEX_Q_ARCH_ARM64

} // namespace

// ============================================================================
// Part 1: ScalarQuantizer (SQ8) Implementation
// ============================================================================

Status ScalarQuantizer::create(const ScalarQuantizerConfig& config, ScalarQuantizer& out) {
    if (config.dimensions == 0 || config.dimensions > MAX_VECTOR_DIMENSIONS) {
        return Status::InvalidArgument("ScalarQuantizer dimensions out of range");
    }
    if (config.mode != ScalarQuantizationMode::Symmetric &&
        config.mode != ScalarQuantizationMode::Asymmetric) {
        return Status::InvalidArgument("Invalid ScalarQuantizationMode");
    }
    if (!std::isfinite(config.quantile) || config.quantile <= 0.5f || config.quantile > 1.0f) {
        return Status::InvalidArgument("ScalarQuantizer quantile must be in (0.5, 1.0]");
    }

    out = ScalarQuantizer{};
    out.config_ = config;
    out.trained_ = false;
    return Status::OK();
}

Status ScalarQuantizer::finalize_parameters(
    const std::vector<float>& mins,
    const std::vector<float>& maxs) {
    const uint32_t dims = config_.dimensions;
    if (mins.size() != dims || maxs.size() != dims) {
        return Status::InvalidArgument("Bounds size mismatch");
    }

    scales_.assign(dims, 0.0f);
    inv_scales_.assign(dims, 0.0f);
    offsets_.assign(dims, 0.0f);

    if (config_.mode == ScalarQuantizationMode::Symmetric) {
        for (uint32_t d = 0; d < dims; ++d) {
            const float abs_max = (std::max)(std::abs(mins[d]), std::abs(maxs[d]));
            if (abs_max > 0.0f) {
                const float s = abs_max / 127.0f;
                scales_[d] = s;
                inv_scales_[d] = 1.0f / s;
                offsets_[d] = -128.0f * s;
            } else {
                scales_[d] = 0.0f;
                inv_scales_[d] = 0.0f;
                offsets_[d] = 0.0f;
            }
        }
    } else {
        for (uint32_t d = 0; d < dims; ++d) {
            const float span = maxs[d] - mins[d];
            offsets_[d] = mins[d];
            if (span > 0.0f) {
                const float s = span / 255.0f;
                scales_[d] = s;
                inv_scales_[d] = 1.0f / s;
            } else {
                scales_[d] = 0.0f;
                inv_scales_[d] = 0.0f;
            }
        }
    }

    trained_ = true;
    return Status::OK();
}

Status ScalarQuantizer::set_uniform_range(float min_val, float max_val) {
    if (config_.dimensions == 0) {
        return Status::InvalidArgument("ScalarQuantizer not initialized via create()");
    }
    if (!std::isfinite(min_val) || !std::isfinite(max_val) || max_val < min_val) {
        return Status::InvalidArgument("Invalid uniform range bounds");
    }
    std::vector<float> mins(config_.dimensions, min_val);
    std::vector<float> maxs(config_.dimensions, max_val);
    return finalize_parameters(mins, maxs);
}

Status ScalarQuantizer::train(std::span<const float> flat_vectors, size_t vector_count) {
    if (config_.dimensions == 0) {
        return Status::InvalidArgument("ScalarQuantizer not initialized via create()");
    }
    if (vector_count == 0) {
        return Status::InvalidArgument("Cannot train ScalarQuantizer on zero vectors");
    }
    const uint32_t dims = config_.dimensions;
    size_t expected = 0;
    if (mul_overflow_size(vector_count, dims, expected) || flat_vectors.size() < expected) {
        return Status::InvalidArgument("Flat vector buffer smaller than vector_count * dimensions");
    }

    for (size_t i = 0; i < expected; ++i) {
        if (!std::isfinite(flat_vectors[i])) {
            return Status::InvalidArgument("Training vector contains NaN or Inf");
        }
    }

    std::vector<float> mins(dims, (std::numeric_limits<float>::max)());
    std::vector<float> maxs(dims, (std::numeric_limits<float>::lowest)());

    if (config_.quantile >= 1.0f || vector_count < 4) {
        if (config_.per_dimension) {
            for (size_t row = 0; row < vector_count; ++row) {
                const float* v = flat_vectors.data() + row * dims;
                for (uint32_t d = 0; d < dims; ++d) {
                    if (v[d] < mins[d]) mins[d] = v[d];
                    if (v[d] > maxs[d]) maxs[d] = v[d];
                }
            }
        } else {
            float g_min = (std::numeric_limits<float>::max)();
            float g_max = (std::numeric_limits<float>::lowest)();
            for (size_t i = 0; i < expected; ++i) {
                if (flat_vectors[i] < g_min) g_min = flat_vectors[i];
                if (flat_vectors[i] > g_max) g_max = flat_vectors[i];
            }
            std::fill(mins.begin(), mins.end(), g_min);
            std::fill(maxs.begin(), maxs.end(), g_max);
        }
    } else {
        // Outlier-resistant quantile clipping
        if (config_.per_dimension) {
            std::vector<float> col(vector_count);
            for (uint32_t d = 0; d < dims; ++d) {
                if (config_.mode == ScalarQuantizationMode::Symmetric) {
                    for (size_t row = 0; row < vector_count; ++row) {
                        col[row] = std::abs(flat_vectors[row * dims + d]);
                    }
                    const size_t q_idx = static_cast<size_t>(
                        std::floor(static_cast<double>(config_.quantile) *
                                   static_cast<double>(vector_count - 1)));
                    std::nth_element(col.begin(), col.begin() + static_cast<std::ptrdiff_t>(q_idx), col.end());
                    const float bound = col[q_idx];
                    mins[d] = -bound;
                    maxs[d] = bound;
                } else {
                    for (size_t row = 0; row < vector_count; ++row) {
                        col[row] = flat_vectors[row * dims + d];
                    }
                    const double tail = (1.0 - static_cast<double>(config_.quantile)) * 0.5;
                    const size_t lo_idx = static_cast<size_t>(
                        std::floor(tail * static_cast<double>(vector_count - 1)));
                    const size_t hi_idx = static_cast<size_t>(
                        std::ceil((1.0 - tail) * static_cast<double>(vector_count - 1)));
                    std::nth_element(col.begin(), col.begin() + static_cast<std::ptrdiff_t>(lo_idx), col.end());
                    mins[d] = col[lo_idx];
                    std::nth_element(col.begin(), col.begin() + static_cast<std::ptrdiff_t>(hi_idx), col.end());
                    maxs[d] = col[hi_idx];
                    if (maxs[d] < mins[d]) {
                        std::swap(mins[d], maxs[d]);
                    }
                }
            }
        } else {
            std::vector<float> vals(expected);
            if (config_.mode == ScalarQuantizationMode::Symmetric) {
                for (size_t i = 0; i < expected; ++i) {
                    vals[i] = std::abs(flat_vectors[i]);
                }
                const size_t q_idx = static_cast<size_t>(
                    std::floor(static_cast<double>(config_.quantile) *
                               static_cast<double>(expected - 1)));
                std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(q_idx), vals.end());
                const float bound = vals[q_idx];
                std::fill(mins.begin(), mins.end(), -bound);
                std::fill(maxs.begin(), maxs.end(), bound);
            } else {
                std::copy(flat_vectors.begin(), flat_vectors.begin() + static_cast<std::ptrdiff_t>(expected),
                          vals.begin());
                const double tail = (1.0 - static_cast<double>(config_.quantile)) * 0.5;
                const size_t lo_idx = static_cast<size_t>(
                    std::floor(tail * static_cast<double>(expected - 1)));
                const size_t hi_idx = static_cast<size_t>(
                    std::ceil((1.0 - tail) * static_cast<double>(expected - 1)));
                std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(lo_idx), vals.end());
                const float lo = vals[lo_idx];
                std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(hi_idx), vals.end());
                const float hi = vals[hi_idx];
                std::fill(mins.begin(), mins.end(), (std::min)(lo, hi));
                std::fill(maxs.begin(), maxs.end(), (std::max)(lo, hi));
            }
        }
    }

    return finalize_parameters(mins, maxs);
}

Status ScalarQuantizer::train(const VectorTable& table) {
    std::vector<float> flat;
    size_t count = 0;
    Status s = extract_fp32_matrix(table, config_.dimensions, flat, count);
    if (!s.ok()) {
        return s;
    }
    return train(flat, count);
}

Status ScalarQuantizer::train(const MMapVectorTable& table) {
    if (!table.is_open()) {
        return Status::InvalidArgument("MMapVectorTable is not open");
    }
    std::vector<float> flat;
    size_t count = 0;
    Status s = extract_fp32_matrix(table, config_.dimensions, flat, count);
    if (!s.ok()) {
        return s;
    }
    return train(flat, count);
}

Status ScalarQuantizer::encode(VectorSpan vec, std::span<uint8_t> out_code) const {
    if (!trained_) {
        return Status::InvalidArgument("ScalarQuantizer must be trained before encode()");
    }
    if (vec.empty() || vec.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Input vector dimension mismatch");
    }
    if (out_code.size() < config_.dimensions) {
        return Status::InvalidArgument("Output SQ8 code buffer too small");
    }

    const uint32_t dims = config_.dimensions;
    const bool is_fp32 = (vec.precision() == VectorPrecision::FP32);
    const float* fp32_ptr = is_fp32 ? vec.as_fp32().data() : nullptr;

    if (config_.mode == ScalarQuantizationMode::Symmetric) {
        for (uint32_t d = 0; d < dims; ++d) {
            const float val = is_fp32 ? fp32_ptr[d] : vec.at(d);
            if (!std::isfinite(val)) {
                return Status::InvalidArgument("Input vector contains NaN or Inf");
            }
            const float inv = inv_scales_[d];
            if (inv == 0.0f) {
                out_code[d] = 128u;
            } else {
                const float q = (std::clamp)(std::round(val * inv), -127.0f, 127.0f);
                out_code[d] = static_cast<uint8_t>(static_cast<int>(q) + 128);
            }
        }
    } else {
        for (uint32_t d = 0; d < dims; ++d) {
            const float val = is_fp32 ? fp32_ptr[d] : vec.at(d);
            if (!std::isfinite(val)) {
                return Status::InvalidArgument("Input vector contains NaN or Inf");
            }
            const float inv = inv_scales_[d];
            if (inv == 0.0f) {
                out_code[d] = 0u;
            } else {
                const float q = (std::clamp)(std::round((val - offsets_[d]) * inv), 0.0f, 255.0f);
                out_code[d] = static_cast<uint8_t>(static_cast<int>(q));
            }
        }
    }

    return Status::OK();
}

Status ScalarQuantizer::encode_batch(
    const VectorTable& table,
    std::vector<uint8_t>& out_codes) const {
    if (!trained_) {
        return Status::InvalidArgument("ScalarQuantizer must be trained before encode_batch()");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Table dimensions do not match ScalarQuantizer");
    }
    size_t total = 0;
    if (mul_overflow_size(table.count(), config_.dimensions, total)) {
        return Status::OutOfMemory("SQ8 batch code buffer overflow");
    }
    out_codes.resize(total);
    for (size_t i = 0; i < table.count(); ++i) {
        Status s = encode(
            table.get_by_slot(i),
            std::span<uint8_t>(out_codes.data() + i * config_.dimensions, config_.dimensions));
        if (!s.ok()) {
            out_codes.clear();
            return s;
        }
    }
    return Status::OK();
}

Status ScalarQuantizer::encode_batch(
    const MMapVectorTable& table,
    std::vector<uint8_t>& out_codes) const {
    if (!trained_) {
        return Status::InvalidArgument("ScalarQuantizer must be trained before encode_batch()");
    }
    if (!table.is_open()) {
        return Status::InvalidArgument("MMapVectorTable is not open");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("MMapVectorTable dimensions do not match ScalarQuantizer");
    }
    size_t total = 0;
    if (mul_overflow_size(table.count(), config_.dimensions, total)) {
        return Status::OutOfMemory("SQ8 batch code buffer overflow");
    }
    out_codes.resize(total);
    for (size_t i = 0; i < table.count(); ++i) {
        Status s = encode(
            table.get_by_slot(i),
            std::span<uint8_t>(out_codes.data() + i * config_.dimensions, config_.dimensions));
        if (!s.ok()) {
            out_codes.clear();
            return s;
        }
    }
    return Status::OK();
}

Status ScalarQuantizer::decode(std::span<const uint8_t> code, std::span<float> out_vec) const {
    if (!trained_) {
        return Status::InvalidArgument("ScalarQuantizer must be trained before decode()");
    }
    const uint32_t dims = config_.dimensions;
    if (code.size() < dims || out_vec.size() < dims) {
        return Status::InvalidArgument("Buffer too small for SQ8 decode()");
    }
    for (uint32_t d = 0; d < dims; ++d) {
        out_vec[d] = offsets_[d] + static_cast<float>(code[d]) * scales_[d];
    }
    return Status::OK();
}

float ScalarQuantizer::asymmetric_l2_squared(
    const float* query,
    const uint8_t* code,
    SimdBackend backend) const noexcept {
    if (!trained_ || query == nullptr || code == nullptr || config_.dimensions == 0) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(
        backend == SimdBackend::Auto ? config_.simd_backend : backend);
    const size_t dims = config_.dimensions;

    switch (resolved) {
#if VORTEX_Q_ARCH_X86_64
        case SimdBackend::AVX2_FMA:
            return sq8_l2_sq_avx2_fma(query, code, scales_.data(), offsets_.data(), dims);
        case SimdBackend::AVX2:
            return sq8_l2_sq_avx2(query, code, scales_.data(), offsets_.data(), dims);
        case SimdBackend::SSE2:
            return sq8_l2_sq_sse2(query, code, scales_.data(), offsets_.data(), dims);
#elif VORTEX_Q_ARCH_ARM64
        case SimdBackend::NEON:
            return sq8_l2_sq_neon(query, code, scales_.data(), offsets_.data(), dims);
#endif
        case SimdBackend::Scalar:
        default:
            return sq8_l2_sq_scalar(query, code, scales_.data(), offsets_.data(), dims);
    }
}

float ScalarQuantizer::asymmetric_dot_product(
    const float* query,
    const uint8_t* code,
    SimdBackend backend) const noexcept {
    if (!trained_ || query == nullptr || code == nullptr || config_.dimensions == 0) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(
        backend == SimdBackend::Auto ? config_.simd_backend : backend);
    const size_t dims = config_.dimensions;

    switch (resolved) {
#if VORTEX_Q_ARCH_X86_64
        case SimdBackend::AVX2_FMA:
            return sq8_dot_avx2_fma(query, code, scales_.data(), offsets_.data(), dims);
        case SimdBackend::AVX2:
            return sq8_dot_avx2(query, code, scales_.data(), offsets_.data(), dims);
        case SimdBackend::SSE2:
            return sq8_dot_sse2(query, code, scales_.data(), offsets_.data(), dims);
#elif VORTEX_Q_ARCH_ARM64
        case SimdBackend::NEON:
            return sq8_dot_neon(query, code, scales_.data(), offsets_.data(), dims);
#endif
        case SimdBackend::Scalar:
        default:
            return sq8_dot_scalar(query, code, scales_.data(), offsets_.data(), dims);
    }
}

float ScalarQuantizer::asymmetric_cosine_distance(
    const float* query,
    const uint8_t* code,
    SimdBackend backend) const noexcept {
    if (!trained_ || query == nullptr || code == nullptr || config_.dimensions == 0) {
        return 1.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(
        backend == SimdBackend::Auto ? config_.simd_backend : backend);
    const size_t dims = config_.dimensions;

    Sq8CosineTriple t{};
    switch (resolved) {
#if VORTEX_Q_ARCH_X86_64
        case SimdBackend::AVX2_FMA:
            t = sq8_cosine_avx2_fma(query, code, scales_.data(), offsets_.data(), dims);
            break;
        case SimdBackend::AVX2:
            t = sq8_cosine_avx2(query, code, scales_.data(), offsets_.data(), dims);
            break;
        case SimdBackend::SSE2:
            t = sq8_cosine_sse2(query, code, scales_.data(), offsets_.data(), dims);
            break;
#elif VORTEX_Q_ARCH_ARM64
        case SimdBackend::NEON:
            t = sq8_cosine_neon(query, code, scales_.data(), offsets_.data(), dims);
            break;
#endif
        case SimdBackend::Scalar:
        default:
            t = sq8_cosine_scalar(query, code, scales_.data(), offsets_.data(), dims);
            break;
    }
    return finalize_sq8_cosine_distance(t);
}

float ScalarQuantizer::asymmetric_distance(
    VectorSpan query,
    std::span<const uint8_t> code,
    MetricType metric,
    bool squared_l2,
    SimdBackend backend) const noexcept {
    if (!trained_ || query.empty() || query.dimensions() != config_.dimensions ||
        code.size() < config_.dimensions) {
        return (std::numeric_limits<float>::infinity)();
    }

    std::vector<float> fp32_tmp;
    const float* q_ptr = nullptr;
    if (query.precision() == VectorPrecision::FP32) {
        q_ptr = query.as_fp32().data();
    } else {
        fp32_tmp.resize(config_.dimensions);
        for (uint32_t d = 0; d < config_.dimensions; ++d) {
            fp32_tmp[d] = query.at(d);
        }
        q_ptr = fp32_tmp.data();
    }

    switch (metric) {
        case MetricType::L2Distance: {
            const float l2sq = (std::max)(0.0f, asymmetric_l2_squared(q_ptr, code.data(), backend));
            return squared_l2 ? l2sq : std::sqrt(l2sq);
        }
        case MetricType::DotProduct:
            return -asymmetric_dot_product(q_ptr, code.data(), backend);
        case MetricType::CosineSimilarity:
            return asymmetric_cosine_distance(q_ptr, code.data(), backend);
        default:
            return (std::numeric_limits<float>::infinity)();
    }
}

float ScalarQuantizer::symmetric_l2_squared(
    const uint8_t* code_a,
    const uint8_t* code_b) const noexcept {
    if (!trained_ || code_a == nullptr || code_b == nullptr) {
        return 0.0f;
    }
    double acc = 0.0;
    for (uint32_t d = 0; d < config_.dimensions; ++d) {
        const double diff =
            (static_cast<double>(code_a[d]) - static_cast<double>(code_b[d])) *
            static_cast<double>(scales_[d]);
        acc += diff * diff;
    }
    return static_cast<float>(acc);
}

float ScalarQuantizer::symmetric_dot_product(
    const uint8_t* code_a,
    const uint8_t* code_b) const noexcept {
    if (!trained_ || code_a == nullptr || code_b == nullptr) {
        return 0.0f;
    }
    double acc = 0.0;
    for (uint32_t d = 0; d < config_.dimensions; ++d) {
        const double xa = static_cast<double>(offsets_[d]) +
                          static_cast<double>(code_a[d]) * static_cast<double>(scales_[d]);
        const double xb = static_cast<double>(offsets_[d]) +
                          static_cast<double>(code_b[d]) * static_cast<double>(scales_[d]);
        acc += xa * xb;
    }
    return static_cast<float>(acc);
}

Status ScalarQuantizer::serialize(std::vector<uint8_t>& out) const {
    if (!trained_) {
        return Status::InvalidArgument("Cannot serialize an untrained ScalarQuantizer");
    }
    out.clear();
    // Header (20 bytes): magic(4) | version(4) | dims(4) | mode(1) | per_dim(1) | reserved(2) | quantile(4)
    // Body: scales(D*4) | offsets(D*4)
    // Trailer (4 bytes): masked CRC32-C over header + body
    const size_t total = 20 + static_cast<size_t>(config_.dimensions) * 8 + 4;
    out.reserve(total);

    append_u32(out, SQ8_CODEC_MAGIC);
    append_u32(out, SQ8_FORMAT_VERSION);
    append_u32(out, config_.dimensions);
    append_u8(out, static_cast<uint8_t>(config_.mode));
    append_u8(out, config_.per_dimension ? 1u : 0u);
    append_u8(out, 0u);
    append_u8(out, 0u);
    append_f32(out, config_.quantile);

    for (uint32_t d = 0; d < config_.dimensions; ++d) {
        append_f32(out, scales_[d]);
    }
    for (uint32_t d = 0; d < config_.dimensions; ++d) {
        append_f32(out, offsets_[d]);
    }

    const uint32_t crc = CRC32C::mask(CRC32C::calculate(out.data(), out.size()));
    append_u32(out, crc);
    return Status::OK();
}

Status ScalarQuantizer::deserialize(std::span<const uint8_t> bytes, ScalarQuantizer& out) {
    if (bytes.size() < 24) {
        return Status::Corruption("Serialized ScalarQuantizer truncated");
    }
    const uint32_t magic = get_u32_le(bytes.data());
    const uint32_t version = get_u32_le(bytes.data() + 4);
    if (magic != SQ8_CODEC_MAGIC) {
        return Status::Corruption("Invalid ScalarQuantizer magic");
    }
    if (version != SQ8_FORMAT_VERSION) {
        return Status::Corruption("Unsupported ScalarQuantizer format version");
    }

    const uint32_t dims = get_u32_le(bytes.data() + 8);
    if (dims == 0 || dims > MAX_VECTOR_DIMENSIONS) {
        return Status::Corruption("Invalid ScalarQuantizer dimensions");
    }

    const size_t expected = 20 + static_cast<size_t>(dims) * 8 + 4;
    if (bytes.size() != expected) {
        return Status::Corruption("Serialized ScalarQuantizer byte length mismatch");
    }

    const uint32_t stored_crc = get_u32_le(bytes.data() + expected - 4);
    const uint32_t computed_crc = CRC32C::calculate(bytes.data(), expected - 4);
    if (CRC32C::unmask(stored_crc) != computed_crc) {
        return Status::Corruption("ScalarQuantizer CRC32-C checksum mismatch");
    }

    const uint8_t raw_mode = bytes[12];
    if (raw_mode > 1u) {
        return Status::Corruption("Invalid ScalarQuantizationMode in serialized stream");
    }

    ScalarQuantizerConfig cfg{};
    cfg.dimensions = dims;
    cfg.mode = static_cast<ScalarQuantizationMode>(raw_mode);
    cfg.per_dimension = (bytes[13] != 0u);
    cfg.quantile = get_f32_le(bytes.data() + 16);

    ScalarQuantizer sq;
    Status s = ScalarQuantizer::create(cfg, sq);
    if (!s.ok()) {
        return Status::Corruption("Invalid ScalarQuantizer config in serialized stream");
    }

    sq.scales_.resize(dims);
    sq.inv_scales_.resize(dims);
    sq.offsets_.resize(dims);

    const uint8_t* ptr = bytes.data() + 20;
    for (uint32_t d = 0; d < dims; ++d) {
        const float sc = get_f32_le(ptr + static_cast<size_t>(d) * 4);
        if (!std::isfinite(sc) || sc < 0.0f) {
            return Status::Corruption("Corrupted SQ8 scale parameter");
        }
        sq.scales_[d] = sc;
        sq.inv_scales_[d] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    ptr += static_cast<size_t>(dims) * 4;
    for (uint32_t d = 0; d < dims; ++d) {
        const float off = get_f32_le(ptr + static_cast<size_t>(d) * 4);
        if (!std::isfinite(off)) {
            return Status::Corruption("Corrupted SQ8 offset parameter");
        }
        sq.offsets_[d] = off;
    }

    sq.trained_ = true;
    out = std::move(sq);
    return Status::OK();
}

// ============================================================================
// Part 1B: ScalarQuantizedTable Implementation
// ============================================================================

Status ScalarQuantizedTable::create(
    ScalarQuantizer trained_quantizer,
    ScalarQuantizedTable& out,
    size_t reserve_capacity) {
    if (!trained_quantizer.is_trained()) {
        return Status::InvalidArgument("ScalarQuantizedTable requires a trained ScalarQuantizer");
    }
    ScalarQuantizedTable tbl;
    tbl.quantizer_ = std::move(trained_quantizer);
    if (reserve_capacity > 0) {
        tbl.reserve(reserve_capacity);
    }
    out = std::move(tbl);
    return Status::OK();
}

Status ScalarQuantizedTable::build_from(
    const VectorTable& table,
    const ScalarQuantizerConfig& config,
    ScalarQuantizedTable& out) {
    ScalarQuantizerConfig cfg = config;
    if (cfg.dimensions == 0) {
        cfg.dimensions = table.dimensions();
    }
    ScalarQuantizer sq;
    Status s = ScalarQuantizer::create(cfg, sq);
    if (!s.ok()) return s;
    s = sq.train(table);
    if (!s.ok()) return s;

    ScalarQuantizedTable tbl;
    s = ScalarQuantizedTable::create(std::move(sq), tbl, table.count());
    if (!s.ok()) return s;

    for (size_t i = 0; i < table.count(); ++i) {
        s = tbl.append(table.id_at(i), table.get_by_slot(i), table.timestamp_at(i));
        if (!s.ok()) return s;
    }

    out = std::move(tbl);
    return Status::OK();
}

Status ScalarQuantizedTable::build_from(
    const MMapVectorTable& table,
    const ScalarQuantizerConfig& config,
    ScalarQuantizedTable& out) {
    if (!table.is_open()) {
        return Status::InvalidArgument("MMapVectorTable is not open");
    }
    ScalarQuantizerConfig cfg = config;
    if (cfg.dimensions == 0) {
        cfg.dimensions = table.dimensions();
    }
    ScalarQuantizer sq;
    Status s = ScalarQuantizer::create(cfg, sq);
    if (!s.ok()) return s;
    s = sq.train(table);
    if (!s.ok()) return s;

    ScalarQuantizedTable tbl;
    s = ScalarQuantizedTable::create(std::move(sq), tbl, table.count());
    if (!s.ok()) return s;

    for (size_t i = 0; i < table.count(); ++i) {
        s = tbl.append(table.id_at(i), table.get_by_slot(i), table.timestamp_at(i));
        if (!s.ok()) return s;
    }

    out = std::move(tbl);
    return Status::OK();
}

void ScalarQuantizedTable::reserve(size_t new_capacity) {
    const size_t cs = quantizer_.code_size();
    codes_.reserve(new_capacity * cs);
    ids_.reserve(new_capacity);
    timestamps_.reserve(new_capacity);
    id_to_slot_.reserve(new_capacity);
}

Status ScalarQuantizedTable::append(
    VectorId id,
    VectorSpan vec,
    Timestamp timestamp,
    size_t* out_slot) {
    if (!quantizer_.is_trained()) {
        return Status::InvalidArgument("ScalarQuantizedTable is not initialized");
    }
    if (id_to_slot_.find(id) != id_to_slot_.end()) {
        return Status::AlreadyExists("Duplicate VectorId in ScalarQuantizedTable");
    }
    const size_t cs = quantizer_.code_size();
    const size_t old_size = codes_.size();
    codes_.resize(old_size + cs);

    Status s = quantizer_.encode(vec, std::span<uint8_t>(codes_.data() + old_size, cs));
    if (!s.ok()) {
        codes_.resize(old_size);
        return s;
    }

    const size_t slot = ids_.size();
    ids_.push_back(id);
    timestamps_.push_back(timestamp);
    id_to_slot_.emplace(id, slot);
    if (out_slot != nullptr) {
        *out_slot = slot;
    }
    return Status::OK();
}

Status ScalarQuantizedTable::append_code(
    VectorId id,
    std::span<const uint8_t> code,
    Timestamp timestamp,
    size_t* out_slot) {
    if (!quantizer_.is_trained()) {
        return Status::InvalidArgument("ScalarQuantizedTable is not initialized");
    }
    if (code.size() != quantizer_.code_size()) {
        return Status::InvalidArgument("SQ8 code length mismatch");
    }
    if (id_to_slot_.find(id) != id_to_slot_.end()) {
        return Status::AlreadyExists("Duplicate VectorId in ScalarQuantizedTable");
    }
    const size_t slot = ids_.size();
    codes_.insert(codes_.end(), code.begin(), code.end());
    ids_.push_back(id);
    timestamps_.push_back(timestamp);
    id_to_slot_.emplace(id, slot);
    if (out_slot != nullptr) {
        *out_slot = slot;
    }
    return Status::OK();
}

bool ScalarQuantizedTable::contains(VectorId id) const noexcept {
    return id_to_slot_.find(id) != id_to_slot_.end();
}

Status ScalarQuantizedTable::find_slot(VectorId id, size_t& out_slot) const noexcept {
    const auto it = id_to_slot_.find(id);
    if (it == id_to_slot_.end()) {
        return Status::NotFound("VectorId not found in ScalarQuantizedTable");
    }
    out_slot = it->second;
    return Status::OK();
}

std::span<const uint8_t> ScalarQuantizedTable::code_at(size_t slot) const noexcept {
    if (slot >= ids_.size()) {
        return {};
    }
    const size_t cs = quantizer_.code_size();
    return std::span<const uint8_t>(codes_.data() + slot * cs, cs);
}

Status ScalarQuantizedTable::code_by_id(
    VectorId id,
    std::span<const uint8_t>& out) const noexcept {
    size_t slot = 0;
    Status s = find_slot(id, slot);
    if (!s.ok()) return s;
    out = code_at(slot);
    return Status::OK();
}

Status ScalarQuantizedTable::reconstruct(size_t slot, std::span<float> out) const {
    if (slot >= ids_.size()) {
        return Status::InvalidArgument("Slot index out of range");
    }
    return quantizer_.decode(code_at(slot), out);
}

Status ScalarQuantizedTable::reconstruct_by_id(VectorId id, std::span<float> out) const {
    size_t slot = 0;
    Status s = find_slot(id, slot);
    if (!s.ok()) return s;
    return reconstruct(slot, out);
}

Status ScalarQuantizedTable::search(
    VectorSpan query,
    size_t k,
    MetricType metric,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) const {
    out_results.clear();
    if (!quantizer_.is_trained()) {
        return Status::InvalidArgument("ScalarQuantizedTable is not initialized");
    }
    if (!is_valid_metric(metric)) {
        return Status::InvalidArgument("Invalid MetricType");
    }
    if (query.empty() || query.dimensions() != quantizer_.dimensions()) {
        return Status::InvalidArgument("Query vector dimensions mismatch");
    }
    if (k == 0 || ids_.empty()) {
        return Status::OK();
    }

    const uint32_t dims = quantizer_.dimensions();
    std::vector<float> q_buf;
    const float* q_ptr = nullptr;
    if (query.precision() == VectorPrecision::FP32) {
        q_ptr = query.as_fp32().data();
    } else {
        q_buf.resize(dims);
        Status s = query.copy_as_fp32(q_buf);
        if (!s.ok()) return s;
        q_ptr = q_buf.data();
    }
    for (uint32_t d = 0; d < dims; ++d) {
        if (!std::isfinite(q_ptr[d])) {
            return Status::InvalidArgument("Query vector contains NaN or Inf");
        }
    }

    const SimdBackend resolved = resolve_simd_backend(
        backend == SimdBackend::Auto ? quantizer_.config().simd_backend : backend);

    const size_t n = ids_.size();
    const size_t limit = (std::min)(k, n);
    std::priority_queue<VectorSearchResult, std::vector<VectorSearchResult>, SearchResultWorstFirst> heap;

    for (size_t i = 0; i < n; ++i) {
        const uint8_t* c = codes_.data() + i * dims;
        float dist = 0.0f;
        switch (metric) {
            case MetricType::L2Distance:
                dist = (std::max)(0.0f, quantizer_.asymmetric_l2_squared(q_ptr, c, resolved));
                break;
            case MetricType::DotProduct:
                dist = -quantizer_.asymmetric_dot_product(q_ptr, c, resolved);
                break;
            case MetricType::CosineSimilarity:
                dist = quantizer_.asymmetric_cosine_distance(q_ptr, c, resolved);
                break;
        }
        const VectorSearchResult cand{ids_[i], i, dist};
        if (heap.size() < limit) {
            heap.push(cand);
        } else if (SearchResultBestFirst{}(cand, heap.top())) {
            heap.pop();
            heap.push(cand);
        }
    }

    out_results.resize(heap.size());
    for (size_t idx = heap.size(); idx > 0; --idx) {
        VectorSearchResult r = heap.top();
        heap.pop();
        if (metric == MetricType::L2Distance) {
            r.distance = std::sqrt(r.distance);
        }
        out_results[idx - 1] = r;
    }
    return Status::OK();
}

namespace {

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

} // namespace

Status ScalarQuantizedTable::search_and_rerank(
    VectorSpan query,
    size_t k,
    size_t oversample_factor,
    MetricType metric,
    const VectorTable& exact_table,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) const {
    if (oversample_factor == 0) {
        return Status::InvalidArgument("oversample_factor must be >= 1");
    }
    if (exact_table.dimensions() != quantizer_.dimensions()) {
        return Status::InvalidArgument("Exact table dimensions mismatch");
    }
    size_t candidate_k = 0;
    if (mul_overflow_size(k, oversample_factor, candidate_k)) {
        candidate_k = ids_.size();
    }
    std::vector<VectorSearchResult> shortlist;
    Status s = search(query, candidate_k, metric, shortlist, backend);
    if (!s.ok()) return s;
    return rerank_candidates(query, k, metric, exact_table, shortlist, out_results, backend);
}

Status ScalarQuantizedTable::search_and_rerank(
    VectorSpan query,
    size_t k,
    size_t oversample_factor,
    MetricType metric,
    const MMapVectorTable& exact_table,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) const {
    if (oversample_factor == 0) {
        return Status::InvalidArgument("oversample_factor must be >= 1");
    }
    if (!exact_table.is_open()) {
        return Status::InvalidArgument("Exact MMapVectorTable is not open");
    }
    if (exact_table.dimensions() != quantizer_.dimensions()) {
        return Status::InvalidArgument("Exact table dimensions mismatch");
    }
    size_t candidate_k = 0;
    if (mul_overflow_size(k, oversample_factor, candidate_k)) {
        candidate_k = ids_.size();
    }
    std::vector<VectorSearchResult> shortlist;
    Status s = search(query, candidate_k, metric, shortlist, backend);
    if (!s.ok()) return s;
    return rerank_candidates(query, k, metric, exact_table, shortlist, out_results, backend);
}

QuantizationStats ScalarQuantizedTable::stats() const noexcept {
    return compute_quantization_stats(
        ids_.size(),
        quantizer_.dimensions(),
        quantizer_.code_size(),
        quantizer_.metadata_bytes());
}

Status ScalarQuantizedTable::save(const std::filesystem::path& path) const {
    if (!quantizer_.is_trained()) {
        return Status::InvalidArgument("Cannot save an uninitialized ScalarQuantizedTable");
    }
    std::vector<uint8_t> sq_bytes;
    Status s = quantizer_.serialize(sq_bytes);
    if (!s.ok()) return s;

    // File layout (.vtxsq8):
    // [8B magic "VTXSQ801" | 4B version | 4B sq_blob_len | 8B vector_count |
    //  sq_blob | codes (count * dims) | ids (count * 8B) | timestamps (count * 8B) |
    //  4B masked CRC32-C]
    std::vector<uint8_t> file_buf;
    const size_t total = 24 + sq_bytes.size() + codes_.size() + ids_.size() * 16 + 4;
    file_buf.reserve(total);

    append_u64(file_buf, SQ8_TABLE_MAGIC);
    append_u32(file_buf, SQ8_FORMAT_VERSION);
    append_u32(file_buf, static_cast<uint32_t>(sq_bytes.size()));
    append_u64(file_buf, static_cast<uint64_t>(ids_.size()));

    file_buf.insert(file_buf.end(), sq_bytes.begin(), sq_bytes.end());
    file_buf.insert(file_buf.end(), codes_.begin(), codes_.end());
    for (VectorId id : ids_) {
        append_u64(file_buf, id);
    }
    for (Timestamp ts : timestamps_) {
        append_u64(file_buf, ts);
    }

    const uint32_t crc = CRC32C::mask(CRC32C::calculate(file_buf.data(), file_buf.size()));
    append_u32(file_buf, crc);
    return atomic_write_file(path, file_buf);
}

Status ScalarQuantizedTable::load(
    const std::filesystem::path& path,
    ScalarQuantizedTable& out,
    bool verify_checksum) {
    std::vector<uint8_t> bytes;
    Status s = read_entire_file(path, bytes);
    if (!s.ok()) return s;

    if (bytes.size() < 28) {
        return Status::Corruption("SQ8 table file truncated");
    }
    if (get_u64_le(bytes.data()) != SQ8_TABLE_MAGIC) {
        return Status::Corruption("Invalid SQ8 table file magic");
    }
    if (get_u32_le(bytes.data() + 8) != SQ8_FORMAT_VERSION) {
        return Status::Corruption("Unsupported SQ8 table format version");
    }
    if (verify_checksum) {
        const uint32_t stored_crc = get_u32_le(bytes.data() + bytes.size() - 4);
        const uint32_t computed_crc = CRC32C::calculate(bytes.data(), bytes.size() - 4);
        if (CRC32C::unmask(stored_crc) != computed_crc) {
            return Status::Corruption("SQ8 table file CRC32-C checksum mismatch");
        }
    }

    const uint32_t sq_len = get_u32_le(bytes.data() + 12);
    const uint64_t vec_count64 = get_u64_le(bytes.data() + 16);
    if (24ull + sq_len + 4ull > bytes.size()) {
        return Status::Corruption("SQ8 quantizer header length out of bounds");
    }

    ScalarQuantizer sq;
    s = ScalarQuantizer::deserialize(
        std::span<const uint8_t>(bytes.data() + 24, sq_len), sq);
    if (!s.ok()) return s;

    const size_t count = static_cast<size_t>(vec_count64);
    size_t codes_bytes = 0;
    size_t meta_bytes = 0;
    size_t body_bytes = 0;
    size_t expected_size = 0;
    if (mul_overflow_size(count, sq.code_size(), codes_bytes) ||
        mul_overflow_size(count, 16, meta_bytes) ||
        add_overflow_size(codes_bytes, meta_bytes, body_bytes) ||
        add_overflow_size(24 + static_cast<size_t>(sq_len) + 4, body_bytes, expected_size)) {
        return Status::Corruption("SQ8 table count overflow");
    }
    if (bytes.size() != expected_size) {
        return Status::Corruption("SQ8 table file size mismatch");
    }

    ScalarQuantizedTable tbl;
    s = ScalarQuantizedTable::create(std::move(sq), tbl, count);
    if (!s.ok()) return s;

    size_t off = 24 + static_cast<size_t>(sq_len);
    tbl.codes_.assign(bytes.begin() + static_cast<std::ptrdiff_t>(off),
                      bytes.begin() + static_cast<std::ptrdiff_t>(off + codes_bytes));
    off += codes_bytes;

    tbl.ids_.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const VectorId id = get_u64_le(bytes.data() + off + i * 8);
        tbl.ids_[i] = id;
        if (!tbl.id_to_slot_.emplace(id, i).second) {
            return Status::Corruption("Duplicate VectorId detected in SQ8 table file");
        }
    }
    off += count * 8;

    tbl.timestamps_.resize(count);
    for (size_t i = 0; i < count; ++i) {
        tbl.timestamps_[i] = get_u64_le(bytes.data() + off + i * 8);
    }

    out = std::move(tbl);
    return Status::OK();
}

// ============================================================================
// Part 2: ProductQuantizer (PQ) Implementation
// ============================================================================

Status ProductQuantizer::validate_config(const ProductQuantizerConfig& config) const {
    if (config.dimensions == 0 || config.dimensions > MAX_VECTOR_DIMENSIONS) {
        return Status::InvalidArgument("ProductQuantizer dimensions out of range");
    }
    if (config.num_subspaces == 0 || config.num_subspaces > config.dimensions) {
        return Status::InvalidArgument("ProductQuantizer num_subspaces out of range");
    }
    if ((config.dimensions % config.num_subspaces) != 0) {
        return Status::InvalidArgument("ProductQuantizer dimensions must be divisible by num_subspaces");
    }
    if (config.bits_per_code != 4u && config.bits_per_code != 8u) {
        return Status::InvalidArgument("ProductQuantizer bits_per_code must be 4 or 8");
    }
    if (config.max_kmeans_iterations == 0) {
        return Status::InvalidArgument("ProductQuantizer max_kmeans_iterations must be >= 1");
    }
    if (!std::isfinite(config.convergence_tolerance) || config.convergence_tolerance < 0.0f) {
        return Status::InvalidArgument("ProductQuantizer convergence_tolerance must be finite and >= 0");
    }
    if (config.max_training_samples == 0) {
        return Status::InvalidArgument("ProductQuantizer max_training_samples must be >= 1");
    }
    return Status::OK();
}

Status ProductQuantizer::create(const ProductQuantizerConfig& config, ProductQuantizer& out) {
    ProductQuantizer pq;
    Status s = pq.validate_config(config);
    if (!s.ok()) return s;

    pq.config_ = config;
    pq.subspace_dim_ = config.dimensions / config.num_subspaces;
    pq.centroids_per_subspace_ = (1u << config.bits_per_code);
    pq.code_size_ = (config.bits_per_code == 8u)
        ? static_cast<size_t>(config.num_subspaces)
        : static_cast<size_t>((config.num_subspaces + 1u) / 2u);
    pq.trained_ = false;
    out = std::move(pq);
    return Status::OK();
}

void ProductQuantizer::recompute_centroid_norms() {
    const uint32_t M = config_.num_subspaces;
    const uint32_t Ks = centroids_per_subspace_;
    const uint32_t ds = subspace_dim_;
    const SimdBackend resolved = resolve_simd_backend(config_.simd_backend);

    centroid_norm_sq_.resize(static_cast<size_t>(M) * Ks);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < Ks; ++k) {
            const float* c = centroids_.data() +
                             (static_cast<size_t>(m) * Ks + k) * ds;
            centroid_norm_sq_[static_cast<size_t>(m) * Ks + k] =
                l2_norm_squared_fp32(c, ds, resolved);
        }
    }
}

Status ProductQuantizer::train(
    std::span<const float> flat_vectors,
    size_t vector_count,
    ProductQuantizerTrainingStats* out_stats) {
    Status s = validate_config(config_);
    if (!s.ok()) return s;
    if (vector_count == 0) {
        return Status::InvalidArgument("Cannot train ProductQuantizer on zero vectors");
    }

    const uint32_t D = config_.dimensions;
    const uint32_t M = config_.num_subspaces;
    const uint32_t ds = subspace_dim_;
    const uint32_t Ks = centroids_per_subspace_;

    size_t expected = 0;
    if (mul_overflow_size(vector_count, D, expected) || flat_vectors.size() < expected) {
        return Status::InvalidArgument("Flat vector buffer smaller than vector_count * dimensions");
    }
    for (size_t i = 0; i < expected; ++i) {
        if (!std::isfinite(flat_vectors[i])) {
            return Status::InvalidArgument("Training vector contains NaN or Inf");
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const SimdBackend resolved = resolve_simd_backend(config_.simd_backend);
    SplitMix64 rng(config_.seed);

    // Deterministic subsampling when vector_count exceeds max_training_samples
    const size_t sample_count = (std::min)(vector_count, static_cast<size_t>(config_.max_training_samples));
    std::vector<size_t> sample_indices(sample_count);
    if (sample_count == vector_count) {
        for (size_t i = 0; i < sample_count; ++i) {
            sample_indices[i] = i;
        }
    } else {
        // Reservoir sampling (Algorithm R) — O(N) time, O(sample_count) memory
        for (size_t i = 0; i < sample_count; ++i) {
            sample_indices[i] = i;
        }
        for (size_t i = sample_count; i < vector_count; ++i) {
            const size_t j = rng.next_index(i + 1);
            if (j < sample_count) {
                sample_indices[j] = i;
            }
        }
    }

    centroids_.assign(static_cast<size_t>(M) * Ks * ds, 0.0f);
    sdc_tables_.clear();

    std::vector<float> sub_data(sample_count * ds);
    std::vector<double> min_dist_sq(sample_count);
    std::vector<double> accum(static_cast<size_t>(Ks) * ds);
    std::vector<size_t> counts(Ks);
    std::vector<double> cluster_inertia(Ks);

    const double tol_sq = static_cast<double>(config_.convergence_tolerance) *
                          static_cast<double>(config_.convergence_tolerance);
    uint32_t total_iters = 0;
    uint32_t total_reassigned = 0;
    double total_mse_sum = 0.0;

    for (uint32_t m = 0; m < M; ++m) {
        const size_t dim_offset = static_cast<size_t>(m) * ds;
        for (size_t i = 0; i < sample_count; ++i) {
            const float* src = flat_vectors.data() + sample_indices[i] * D + dim_offset;
            std::memcpy(sub_data.data() + i * ds, src, static_cast<size_t>(ds) * sizeof(float));
        }

        float* sub_centroids = centroids_.data() + static_cast<size_t>(m) * Ks * ds;

        // ---- Step A: K-Means++ Deterministic Initialization ----
        const size_t first_idx = rng.next_index(sample_count);
        std::memcpy(sub_centroids, sub_data.data() + first_idx * ds, static_cast<size_t>(ds) * sizeof(float));

        for (size_t i = 0; i < sample_count; ++i) {
            const float d2 = fast_subspace_l2_sq(sub_data.data() + i * ds, sub_centroids, ds, resolved);
            min_dist_sq[i] = static_cast<double>((std::max)(0.0f, d2));
        }

        for (uint32_t k = 1; k < Ks; ++k) {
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

            float* ck = sub_centroids + static_cast<size_t>(k) * ds;
            std::memcpy(ck, sub_data.data() + chosen * ds, static_cast<size_t>(ds) * sizeof(float));

            if (total_weight > 0.0) {
                for (size_t i = 0; i < sample_count; ++i) {
                    const float d2 = fast_subspace_l2_sq(sub_data.data() + i * ds, ck, ds, resolved);
                    const double d2d = static_cast<double>((std::max)(0.0f, d2));
                    if (d2d < min_dist_sq[i]) {
                        min_dist_sq[i] = d2d;
                    }
                }
            }
        }

        // ---- Step B: Lloyd's Iterative Refinement ----
        double subspace_distortion = 0.0;
        for (uint32_t iter = 0; iter < config_.max_kmeans_iterations; ++iter) {
            ++total_iters;
            std::fill(accum.begin(), accum.end(), 0.0);
            std::fill(counts.begin(), counts.end(), 0u);
            std::fill(cluster_inertia.begin(), cluster_inertia.end(), 0.0);
            subspace_distortion = 0.0;

            for (size_t i = 0; i < sample_count; ++i) {
                const float* x = sub_data.data() + i * ds;
                uint32_t best_k = 0;
                float best_d2 = fast_subspace_l2_sq(x, sub_centroids, ds, resolved);
                for (uint32_t k = 1; k < Ks; ++k) {
                    const float d2 = fast_subspace_l2_sq(
                        x, sub_centroids + static_cast<size_t>(k) * ds, ds, resolved);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_k = k;
                    }
                }
                ++counts[best_k];
                const double d2_clamped = static_cast<double>((std::max)(0.0f, best_d2));
                cluster_inertia[best_k] += d2_clamped;
                subspace_distortion += d2_clamped;

                double* acc_k = accum.data() + static_cast<size_t>(best_k) * ds;
                for (uint32_t d = 0; d < ds; ++d) {
                    acc_k[d] += static_cast<double>(x[d]);
                }
            }

            // Update non-empty centroids and track max squared centroid shift
            double max_shift_sq = 0.0;
            for (uint32_t k = 0; k < Ks; ++k) {
                if (counts[k] == 0) {
                    continue;
                }
                const double inv_cnt = 1.0 / static_cast<double>(counts[k]);
                float* ck = sub_centroids + static_cast<size_t>(k) * ds;
                const double* acc_k = accum.data() + static_cast<size_t>(k) * ds;
                double shift_sq = 0.0;
                for (uint32_t d = 0; d < ds; ++d) {
                    const float updated = static_cast<float>(acc_k[d] * inv_cnt);
                    const double diff = static_cast<double>(updated) - static_cast<double>(ck[d]);
                    shift_sq += diff * diff;
                    ck[d] = updated;
                }
                if (shift_sq > max_shift_sq) {
                    max_shift_sq = shift_sq;
                }
            }

            // Faiss-style empty-cluster splitting heuristic (only split clusters with >=2 samples & >0 inertia)
            for (uint32_t k = 0; k < Ks; ++k) {
                if (counts[k] != 0) {
                    continue;
                }
                uint32_t donor = Ks;
                double best_score = 0.0;
                for (uint32_t j = 0; j < Ks; ++j) {
                    if (counts[j] >= 2 && cluster_inertia[j] > best_score) {
                        best_score = cluster_inertia[j];
                        donor = j;
                    }
                }
                if (donor == Ks) {
                    break; // Remaining points are already exact or fewer than Ks
                }

                float* c_empty = sub_centroids + static_cast<size_t>(k) * ds;
                float* c_donor = sub_centroids + static_cast<size_t>(donor) * ds;
                for (uint32_t d = 0; d < ds; ++d) {
                    const float base = c_donor[d];
                    const float eps = (std::max)(std::abs(base) * 1e-3f, 1e-4f);
                    const float sign = ((d + k) & 1u) == 0u ? 1.0f : -1.0f;
                    c_empty[d] = base + sign * eps;
                    c_donor[d] = base - sign * eps;
                }
                counts[donor] /= 2;
                counts[k] = 1;
                cluster_inertia[donor] *= 0.5;
                ++total_reassigned;
                max_shift_sq = (std::max)(max_shift_sq, tol_sq + 1.0);
            }

            if (max_shift_sq <= tol_sq) {
                break;
            }
        }

        total_mse_sum += subspace_distortion / static_cast<double>(sample_count);
    }

    trained_ = true;
    recompute_centroid_norms();

    if (out_stats != nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        out_stats->samples_used = sample_count;
        out_stats->subspaces_trained = M;
        out_stats->total_kmeans_iterations = total_iters;
        out_stats->empty_clusters_reassigned = total_reassigned;
        out_stats->avg_reconstruction_mse = total_mse_sum / static_cast<double>(D);
        out_stats->training_time_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    return Status::OK();
}

Status ProductQuantizer::train(
    const VectorTable& table,
    ProductQuantizerTrainingStats* out_stats) {
    std::vector<float> flat;
    size_t count = 0;
    Status s = extract_fp32_matrix(table, config_.dimensions, flat, count);
    if (!s.ok()) return s;
    return train(flat, count, out_stats);
}

Status ProductQuantizer::train(
    const MMapVectorTable& table,
    ProductQuantizerTrainingStats* out_stats) {
    if (!table.is_open()) {
        return Status::InvalidArgument("MMapVectorTable is not open");
    }
    std::vector<float> flat;
    size_t count = 0;
    Status s = extract_fp32_matrix(table, config_.dimensions, flat, count);
    if (!s.ok()) return s;
    return train(flat, count, out_stats);
}

void ProductQuantizer::encode_fp32_buffer(
    const float* vec,
    uint8_t* out_code,
    SimdBackend backend) const noexcept {
    const uint32_t M = config_.num_subspaces;
    const uint32_t ds = subspace_dim_;
    const uint32_t Ks = centroids_per_subspace_;

    if (config_.bits_per_code == 4u) {
        std::memset(out_code, 0, code_size_);
    }

    for (uint32_t m = 0; m < M; ++m) {
        const float* sub = vec + static_cast<size_t>(m) * ds;
        const float* sub_centroids = centroids_.data() + static_cast<size_t>(m) * Ks * ds;

        uint32_t best_k = 0;
        float best_d2 = fast_subspace_l2_sq(sub, sub_centroids, ds, backend);
        for (uint32_t k = 1; k < Ks; ++k) {
            const float d2 = fast_subspace_l2_sq(
                sub, sub_centroids + static_cast<size_t>(k) * ds, ds, backend);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = k;
            }
        }

        if (config_.bits_per_code == 8u) {
            out_code[m] = static_cast<uint8_t>(best_k);
        } else {
            const size_t byte_idx = static_cast<size_t>(m >> 1);
            if ((m & 1u) == 0u) {
                out_code[byte_idx] = static_cast<uint8_t>(best_k & 0x0Fu);
            } else {
                out_code[byte_idx] |= static_cast<uint8_t>((best_k & 0x0Fu) << 4);
            }
        }
    }
}

Status ProductQuantizer::encode(VectorSpan vec, std::span<uint8_t> out_code) const {
    if (!trained_) {
        return Status::InvalidArgument("ProductQuantizer must be trained before encode()");
    }
    if (vec.empty() || vec.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Input vector dimensions mismatch");
    }
    if (out_code.size() < code_size_) {
        return Status::InvalidArgument("Output PQ code buffer too small");
    }

    std::vector<float> tmp;
    const float* ptr = nullptr;
    if (vec.precision() == VectorPrecision::FP32) {
        ptr = vec.as_fp32().data();
    } else {
        tmp.resize(config_.dimensions);
        Status s = vec.copy_as_fp32(tmp);
        if (!s.ok()) return s;
        ptr = tmp.data();
    }
    for (uint32_t d = 0; d < config_.dimensions; ++d) {
        if (!std::isfinite(ptr[d])) {
            return Status::InvalidArgument("Input vector contains NaN or Inf");
        }
    }

    const SimdBackend resolved = resolve_simd_backend(config_.simd_backend);
    encode_fp32_buffer(ptr, out_code.data(), resolved);
    return Status::OK();
}

Status ProductQuantizer::encode_residual(
    VectorSpan vec,
    VectorSpan coarse_centroid,
    std::span<uint8_t> out_code) const {
    if (!trained_) {
        return Status::InvalidArgument("ProductQuantizer must be trained before encode_residual()");
    }
    if (vec.empty() || coarse_centroid.empty() ||
        vec.dimensions() != config_.dimensions ||
        coarse_centroid.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Residual vector or coarse centroid dimensions mismatch");
    }
    if (out_code.size() < code_size_) {
        return Status::InvalidArgument("Output PQ code buffer too small");
    }

    std::vector<float> residual(config_.dimensions);
    for (uint32_t d = 0; d < config_.dimensions; ++d) {
        const float r = vec.at(d) - coarse_centroid.at(d);
        if (!std::isfinite(r)) {
            return Status::InvalidArgument("Residual vector contains NaN or Inf");
        }
        residual[d] = r;
    }

    const SimdBackend resolved = resolve_simd_backend(config_.simd_backend);
    encode_fp32_buffer(residual.data(), out_code.data(), resolved);
    return Status::OK();
}

Status ProductQuantizer::encode_batch(
    const VectorTable& table,
    std::vector<uint8_t>& out_codes) const {
    if (!trained_) {
        return Status::InvalidArgument("ProductQuantizer must be trained before encode_batch()");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Table dimensions do not match ProductQuantizer");
    }
    size_t total = 0;
    if (mul_overflow_size(table.count(), code_size_, total)) {
        return Status::OutOfMemory("PQ batch code buffer overflow");
    }
    out_codes.resize(total);
    for (size_t i = 0; i < table.count(); ++i) {
        Status s = encode(
            table.get_by_slot(i),
            std::span<uint8_t>(out_codes.data() + i * code_size_, code_size_));
        if (!s.ok()) {
            out_codes.clear();
            return s;
        }
    }
    return Status::OK();
}

Status ProductQuantizer::encode_batch(
    const MMapVectorTable& table,
    std::vector<uint8_t>& out_codes) const {
    if (!trained_) {
        return Status::InvalidArgument("ProductQuantizer must be trained before encode_batch()");
    }
    if (!table.is_open()) {
        return Status::InvalidArgument("MMapVectorTable is not open");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("MMapVectorTable dimensions do not match ProductQuantizer");
    }
    size_t total = 0;
    if (mul_overflow_size(table.count(), code_size_, total)) {
        return Status::OutOfMemory("PQ batch code buffer overflow");
    }
    out_codes.resize(total);
    for (size_t i = 0; i < table.count(); ++i) {
        Status s = encode(
            table.get_by_slot(i),
            std::span<uint8_t>(out_codes.data() + i * code_size_, code_size_));
        if (!s.ok()) {
            out_codes.clear();
            return s;
        }
    }
    return Status::OK();
}

Status ProductQuantizer::decode(std::span<const uint8_t> code, std::span<float> out_vec) const {
    if (!trained_) {
        return Status::InvalidArgument("ProductQuantizer must be trained before decode()");
    }
    if (code.size() < code_size_ || out_vec.size() < config_.dimensions) {
        return Status::InvalidArgument("Buffer too small for PQ decode()");
    }

    const uint32_t M = config_.num_subspaces;
    const uint32_t ds = subspace_dim_;
    const uint32_t Ks = centroids_per_subspace_;

    for (uint32_t m = 0; m < M; ++m) {
        uint32_t k = 0;
        if (config_.bits_per_code == 8u) {
            k = code[m];
        } else {
            const uint8_t byte = code[m >> 1];
            k = ((m & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
        }
        const float* src = centroids_.data() + (static_cast<size_t>(m) * Ks + k) * ds;
        std::memcpy(out_vec.data() + static_cast<size_t>(m) * ds,
                    src,
                    static_cast<size_t>(ds) * sizeof(float));
    }
    return Status::OK();
}

Status ProductQuantizer::decode_residual(
    std::span<const uint8_t> code,
    VectorSpan coarse_centroid,
    std::span<float> out_vec) const {
    if (coarse_centroid.empty() || coarse_centroid.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Coarse centroid dimensions mismatch");
    }
    Status s = decode(code, out_vec);
    if (!s.ok()) return s;
    for (uint32_t d = 0; d < config_.dimensions; ++d) {
        out_vec[d] += coarse_centroid.at(d);
    }
    return Status::OK();
}

Status ProductQuantizer::build_distance_table(
    VectorSpan query,
    MetricType metric,
    PqDistanceTable& out_table,
    SimdBackend backend) const {
    if (!trained_) {
        return Status::InvalidArgument("ProductQuantizer must be trained before build_distance_table()");
    }
    if (!is_valid_metric(metric)) {
        return Status::InvalidArgument("Invalid MetricType");
    }
    if (query.empty() || query.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Query vector dimensions mismatch");
    }

    const uint32_t D = config_.dimensions;
    const uint32_t M = config_.num_subspaces;
    const uint32_t ds = subspace_dim_;
    const uint32_t Ks = centroids_per_subspace_;
    const SimdBackend resolved = resolve_simd_backend(
        backend == SimdBackend::Auto ? config_.simd_backend : backend);

    std::vector<float> q_buf(D);
    Status s = query.copy_as_fp32(q_buf);
    if (!s.ok()) return s;
    for (uint32_t d = 0; d < D; ++d) {
        if (!std::isfinite(q_buf[d])) {
            return Status::InvalidArgument("Query vector contains NaN or Inf");
        }
    }

    out_table.metric = metric;
    out_table.num_subspaces = M;
    out_table.centroids_per_subspace = Ks;
    out_table.bits_per_code = config_.bits_per_code;
    out_table.query_is_zero = false;
    out_table.values.resize(static_cast<size_t>(M) * Ks);
    out_table.centroid_norm_sq.clear();

    if (metric == MetricType::CosineSimilarity) {
        const float q_norm = normalize_l2(std::span<float>(q_buf), resolved);
        if (q_norm <= 0.0f) {
            out_table.query_is_zero = true;
            std::fill(out_table.values.begin(), out_table.values.end(), 0.0f);
            out_table.centroid_norm_sq = centroid_norm_sq_;
            return Status::OK();
        }
        out_table.centroid_norm_sq = centroid_norm_sq_;
    }

    for (uint32_t m = 0; m < M; ++m) {
        const float* q_sub = q_buf.data() + static_cast<size_t>(m) * ds;
        const float* c_sub_base = centroids_.data() + static_cast<size_t>(m) * Ks * ds;
        float* lut_row = out_table.values.data() + static_cast<size_t>(m) * Ks;

        if (metric == MetricType::L2Distance) {
            for (uint32_t k = 0; k < Ks; ++k) {
                lut_row[k] = (std::max)(
                    0.0f, l2_squared_fp32(q_sub, c_sub_base + static_cast<size_t>(k) * ds, ds, resolved));
            }
        } else if (metric == MetricType::DotProduct) {
            for (uint32_t k = 0; k < Ks; ++k) {
                lut_row[k] = -dot_product_fp32(q_sub, c_sub_base + static_cast<size_t>(k) * ds, ds, resolved);
            }
        } else {
            for (uint32_t k = 0; k < Ks; ++k) {
                lut_row[k] = dot_product_fp32(q_sub, c_sub_base + static_cast<size_t>(k) * ds, ds, resolved);
            }
        }
    }

    return Status::OK();
}

float ProductQuantizer::asymmetric_distance_with_table(
    const PqDistanceTable& table,
    const uint8_t* code,
    bool squared_l2) const noexcept {
    if (!table.valid() || code == nullptr) {
        return (std::numeric_limits<float>::infinity)();
    }

    const size_t M = table.num_subspaces;
    const size_t Ks = table.centroids_per_subspace;
    const float* lut = table.values.data();

    if (table.metric == MetricType::CosineSimilarity) {
        if (table.query_is_zero) {
            return 1.0f;
        }
        const float* norm_lut = table.centroid_norm_sq.data();
        float dot = 0.0f;
        float norm_sq = 0.0f;

        if (table.bits_per_code == 8u) {
            size_t m = 0;
            for (; m + 4 <= M; m += 4) {
                const size_t i0 = (m + 0) * Ks + code[m + 0];
                const size_t i1 = (m + 1) * Ks + code[m + 1];
                const size_t i2 = (m + 2) * Ks + code[m + 2];
                const size_t i3 = (m + 3) * Ks + code[m + 3];
                dot += (lut[i0] + lut[i1]) + (lut[i2] + lut[i3]);
                norm_sq += (norm_lut[i0] + norm_lut[i1]) + (norm_lut[i2] + norm_lut[i3]);
            }
            for (; m < M; ++m) {
                const size_t idx = m * Ks + code[m];
                dot += lut[idx];
                norm_sq += norm_lut[idx];
            }
        } else {
            const size_t pairs = M >> 1;
            for (size_t p = 0; p < pairs; ++p) {
                const uint8_t b = code[p];
                const size_t m0 = p << 1;
                const size_t i0 = m0 * Ks + (b & 0x0Fu);
                const size_t i1 = (m0 + 1) * Ks + ((b >> 4) & 0x0Fu);
                dot += lut[i0] + lut[i1];
                norm_sq += norm_lut[i0] + norm_lut[i1];
            }
            if ((M & 1u) != 0u) {
                const size_t idx = (M - 1) * Ks + (code[pairs] & 0x0Fu);
                dot += lut[idx];
                norm_sq += norm_lut[idx];
            }
        }

        if (norm_sq <= 0.0f || !std::isfinite(norm_sq)) {
            return 1.0f;
        }
        const double sim = (std::clamp)(
            static_cast<double>(dot) / std::sqrt(static_cast<double>(norm_sq)), -1.0, 1.0);
        const float dist = static_cast<float>(1.0 - sim);
        return (std::clamp)(dist, 0.0f, 2.0f);
    }

    // L2Distance or DotProduct: pure 4-way unrolled O(M) table lookup summation
    float sum = 0.0f;
    if (table.bits_per_code == 8u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        size_t m = 0;
        for (; m + 4 <= M; m += 4) {
            s0 += lut[(m + 0) * Ks + code[m + 0]];
            s1 += lut[(m + 1) * Ks + code[m + 1]];
            s2 += lut[(m + 2) * Ks + code[m + 2]];
            s3 += lut[(m + 3) * Ks + code[m + 3]];
        }
        sum = (s0 + s1) + (s2 + s3);
        for (; m < M; ++m) {
            sum += lut[m * Ks + code[m]];
        }
    } else {
        const size_t pairs = M >> 1;
        for (size_t p = 0; p < pairs; ++p) {
            const uint8_t b = code[p];
            const size_t m0 = p << 1;
            sum += lut[m0 * Ks + (b & 0x0Fu)] + lut[(m0 + 1) * Ks + ((b >> 4) & 0x0Fu)];
        }
        if ((M & 1u) != 0u) {
            sum += lut[(M - 1) * Ks + (code[pairs] & 0x0Fu)];
        }
    }

    if (table.metric == MetricType::L2Distance) {
        const float l2sq = (std::max)(0.0f, sum);
        return squared_l2 ? l2sq : std::sqrt(l2sq);
    }
    return sum; // DotProduct LUT already stores negative dot product
}

Status ProductQuantizer::asymmetric_distance(
    VectorSpan query,
    std::span<const uint8_t> code,
    MetricType metric,
    float& out_distance,
    bool squared_l2,
    SimdBackend backend) const {
    if (code.size() < code_size_) {
        return Status::InvalidArgument("PQ code buffer too small");
    }
    PqDistanceTable table;
    Status s = build_distance_table(query, metric, table, backend);
    if (!s.ok()) return s;
    out_distance = asymmetric_distance_with_table(table, code.data(), squared_l2);
    return Status::OK();
}

Status ProductQuantizer::precompute_sdc_tables() {
    if (!trained_) {
        return Status::InvalidArgument("ProductQuantizer must be trained before precompute_sdc_tables()");
    }
    const size_t M = config_.num_subspaces;
    const size_t Ks = centroids_per_subspace_;
    const size_t ds = subspace_dim_;
    const SimdBackend resolved = resolve_simd_backend(config_.simd_backend);

    sdc_tables_.assign(M * Ks * Ks, 0.0f);
    for (size_t m = 0; m < M; ++m) {
        const float* c_base = centroids_.data() + m * Ks * ds;
        float* t_base = sdc_tables_.data() + m * Ks * Ks;
        for (size_t a = 0; a < Ks; ++a) {
            t_base[a * Ks + a] = 0.0f;
            for (size_t b = a + 1; b < Ks; ++b) {
                const float d2 = (std::max)(
                    0.0f, l2_squared_fp32(c_base + a * ds, c_base + b * ds, ds, resolved));
                t_base[a * Ks + b] = d2;
                t_base[b * Ks + a] = d2;
            }
        }
    }
    return Status::OK();
}

float ProductQuantizer::symmetric_l2_squared(
    const uint8_t* code_a,
    const uint8_t* code_b) const noexcept {
    if (!trained_ || sdc_tables_.empty() || code_a == nullptr || code_b == nullptr) {
        return (std::numeric_limits<float>::infinity)();
    }
    const size_t M = config_.num_subspaces;
    const size_t Ks = centroids_per_subspace_;
    const size_t stride = Ks * Ks;
    float sum = 0.0f;

    if (config_.bits_per_code == 8u) {
        for (size_t m = 0; m < M; ++m) {
            sum += sdc_tables_[m * stride + static_cast<size_t>(code_a[m]) * Ks + code_b[m]];
        }
    } else {
        for (size_t m = 0; m < M; ++m) {
            const uint8_t ba = code_a[m >> 1];
            const uint8_t bb = code_b[m >> 1];
            const size_t ka = ((m & 1u) == 0u) ? (ba & 0x0Fu) : ((ba >> 4) & 0x0Fu);
            const size_t kb = ((m & 1u) == 0u) ? (bb & 0x0Fu) : ((bb >> 4) & 0x0Fu);
            sum += sdc_tables_[m * stride + ka * Ks + kb];
        }
    }
    return sum;
}

std::span<const float> ProductQuantizer::centroid(
    uint32_t subspace,
    uint32_t centroid_idx) const noexcept {
    if (!trained_ || subspace >= config_.num_subspaces || centroid_idx >= centroids_per_subspace_) {
        return {};
    }
    const size_t offset =
        (static_cast<size_t>(subspace) * centroids_per_subspace_ + centroid_idx) * subspace_dim_;
    return std::span<const float>(centroids_.data() + offset, subspace_dim_);
}

Status ProductQuantizer::serialize(std::vector<uint8_t>& out) const {
    if (!trained_) {
        return Status::InvalidArgument("Cannot serialize an untrained ProductQuantizer");
    }
    out.clear();
    // Header (32 bytes):
    //   magic(4) | version(4) | dims(4) | num_subspaces(4) |
    //   bits_per_code(4) | max_iters(4) | tol(4) | reserved(4)
    // Body: centroids (M * Ks * ds * 4 bytes)
    // Trailer (4 bytes): masked CRC32-C
    const size_t total = 32 + centroids_.size() * sizeof(float) + 4;
    out.reserve(total);

    append_u32(out, PQ_CODEC_MAGIC);
    append_u32(out, PQ_FORMAT_VERSION);
    append_u32(out, config_.dimensions);
    append_u32(out, config_.num_subspaces);
    append_u32(out, config_.bits_per_code);
    append_u32(out, config_.max_kmeans_iterations);
    append_f32(out, config_.convergence_tolerance);
    append_u32(out, 0u);

    for (float v : centroids_) {
        append_f32(out, v);
    }

    const uint32_t crc = CRC32C::mask(CRC32C::calculate(out.data(), out.size()));
    append_u32(out, crc);
    return Status::OK();
}

Status ProductQuantizer::deserialize(std::span<const uint8_t> bytes, ProductQuantizer& out) {
    if (bytes.size() < 36) {
        return Status::Corruption("Serialized ProductQuantizer truncated");
    }
    if (get_u32_le(bytes.data()) != PQ_CODEC_MAGIC) {
        return Status::Corruption("Invalid ProductQuantizer magic");
    }
    if (get_u32_le(bytes.data() + 4) != PQ_FORMAT_VERSION) {
        return Status::Corruption("Unsupported ProductQuantizer format version");
    }

    ProductQuantizerConfig cfg{};
    cfg.dimensions = get_u32_le(bytes.data() + 8);
    cfg.num_subspaces = get_u32_le(bytes.data() + 12);
    cfg.bits_per_code = get_u32_le(bytes.data() + 16);
    cfg.max_kmeans_iterations = get_u32_le(bytes.data() + 20);
    cfg.convergence_tolerance = get_f32_le(bytes.data() + 24);

    ProductQuantizer pq;
    Status s = ProductQuantizer::create(cfg, pq);
    if (!s.ok()) {
        return Status::Corruption("Invalid ProductQuantizer config in serialized stream");
    }

    size_t centroid_floats = 0;
    size_t centroid_bytes = 0;
    if (mul_overflow_size(static_cast<size_t>(pq.centroids_per_subspace_), cfg.dimensions, centroid_floats) ||
        mul_overflow_size(centroid_floats, sizeof(float), centroid_bytes)) {
        return Status::Corruption("ProductQuantizer codebook size overflow");
    }

    const size_t expected = 32 + centroid_bytes + 4;
    if (bytes.size() != expected) {
        return Status::Corruption("Serialized ProductQuantizer byte length mismatch");
    }

    const uint32_t stored_crc = get_u32_le(bytes.data() + expected - 4);
    const uint32_t computed_crc = CRC32C::calculate(bytes.data(), expected - 4);
    if (CRC32C::unmask(stored_crc) != computed_crc) {
        return Status::Corruption("ProductQuantizer CRC32-C checksum mismatch");
    }

    pq.centroids_.resize(centroid_floats);
    const uint8_t* ptr = bytes.data() + 32;
    for (size_t i = 0; i < centroid_floats; ++i) {
        const float val = get_f32_le(ptr + i * 4);
        if (!std::isfinite(val)) {
            return Status::Corruption("Non-finite centroid value in serialized ProductQuantizer");
        }
        pq.centroids_[i] = val;
    }

    pq.trained_ = true;
    pq.recompute_centroid_norms();
    out = std::move(pq);
    return Status::OK();
}

// ============================================================================
// Part 2B: ProductQuantizedTable Implementation
// ============================================================================

Status ProductQuantizedTable::create(
    ProductQuantizer trained_pq,
    ProductQuantizedTable& out,
    size_t reserve_capacity) {
    if (!trained_pq.is_trained()) {
        return Status::InvalidArgument("ProductQuantizedTable requires a trained ProductQuantizer");
    }
    ProductQuantizedTable tbl;
    tbl.quantizer_ = std::move(trained_pq);
    if (reserve_capacity > 0) {
        tbl.reserve(reserve_capacity);
    }
    out = std::move(tbl);
    return Status::OK();
}

Status ProductQuantizedTable::build_from(
    const VectorTable& table,
    const ProductQuantizerConfig& config,
    ProductQuantizedTable& out,
    ProductQuantizerTrainingStats* out_train_stats) {
    ProductQuantizerConfig cfg = config;
    if (cfg.dimensions == 0) {
        cfg.dimensions = table.dimensions();
    }
    ProductQuantizer pq;
    Status s = ProductQuantizer::create(cfg, pq);
    if (!s.ok()) return s;
    s = pq.train(table, out_train_stats);
    if (!s.ok()) return s;

    ProductQuantizedTable tbl;
    s = ProductQuantizedTable::create(std::move(pq), tbl, table.count());
    if (!s.ok()) return s;

    for (size_t i = 0; i < table.count(); ++i) {
        s = tbl.append(table.id_at(i), table.get_by_slot(i), table.timestamp_at(i));
        if (!s.ok()) return s;
    }

    out = std::move(tbl);
    return Status::OK();
}

Status ProductQuantizedTable::build_from(
    const MMapVectorTable& table,
    const ProductQuantizerConfig& config,
    ProductQuantizedTable& out,
    ProductQuantizerTrainingStats* out_train_stats) {
    if (!table.is_open()) {
        return Status::InvalidArgument("MMapVectorTable is not open");
    }
    ProductQuantizerConfig cfg = config;
    if (cfg.dimensions == 0) {
        cfg.dimensions = table.dimensions();
    }
    ProductQuantizer pq;
    Status s = ProductQuantizer::create(cfg, pq);
    if (!s.ok()) return s;
    s = pq.train(table, out_train_stats);
    if (!s.ok()) return s;

    ProductQuantizedTable tbl;
    s = ProductQuantizedTable::create(std::move(pq), tbl, table.count());
    if (!s.ok()) return s;

    for (size_t i = 0; i < table.count(); ++i) {
        s = tbl.append(table.id_at(i), table.get_by_slot(i), table.timestamp_at(i));
        if (!s.ok()) return s;
    }

    out = std::move(tbl);
    return Status::OK();
}

void ProductQuantizedTable::reserve(size_t new_capacity) {
    codes_.reserve(new_capacity * quantizer_.code_size());
    ids_.reserve(new_capacity);
    timestamps_.reserve(new_capacity);
    id_to_slot_.reserve(new_capacity);
}

Status ProductQuantizedTable::append(
    VectorId id,
    VectorSpan vec,
    Timestamp timestamp,
    size_t* out_slot) {
    if (!quantizer_.is_trained()) {
        return Status::InvalidArgument("ProductQuantizedTable is not initialized");
    }
    if (id_to_slot_.find(id) != id_to_slot_.end()) {
        return Status::AlreadyExists("Duplicate VectorId in ProductQuantizedTable");
    }
    const size_t cs = quantizer_.code_size();
    const size_t old_size = codes_.size();
    codes_.resize(old_size + cs);

    Status s = quantizer_.encode(vec, std::span<uint8_t>(codes_.data() + old_size, cs));
    if (!s.ok()) {
        codes_.resize(old_size);
        return s;
    }

    const size_t slot = ids_.size();
    ids_.push_back(id);
    timestamps_.push_back(timestamp);
    id_to_slot_.emplace(id, slot);
    if (out_slot != nullptr) {
        *out_slot = slot;
    }
    return Status::OK();
}

Status ProductQuantizedTable::append_code(
    VectorId id,
    std::span<const uint8_t> code,
    Timestamp timestamp,
    size_t* out_slot) {
    if (!quantizer_.is_trained()) {
        return Status::InvalidArgument("ProductQuantizedTable is not initialized");
    }
    if (code.size() != quantizer_.code_size()) {
        return Status::InvalidArgument("PQ code length mismatch");
    }
    if (id_to_slot_.find(id) != id_to_slot_.end()) {
        return Status::AlreadyExists("Duplicate VectorId in ProductQuantizedTable");
    }
    const size_t slot = ids_.size();
    codes_.insert(codes_.end(), code.begin(), code.end());
    ids_.push_back(id);
    timestamps_.push_back(timestamp);
    id_to_slot_.emplace(id, slot);
    if (out_slot != nullptr) {
        *out_slot = slot;
    }
    return Status::OK();
}

bool ProductQuantizedTable::contains(VectorId id) const noexcept {
    return id_to_slot_.find(id) != id_to_slot_.end();
}

Status ProductQuantizedTable::find_slot(VectorId id, size_t& out_slot) const noexcept {
    const auto it = id_to_slot_.find(id);
    if (it == id_to_slot_.end()) {
        return Status::NotFound("VectorId not found in ProductQuantizedTable");
    }
    out_slot = it->second;
    return Status::OK();
}

std::span<const uint8_t> ProductQuantizedTable::code_at(size_t slot) const noexcept {
    if (slot >= ids_.size()) {
        return {};
    }
    const size_t cs = quantizer_.code_size();
    return std::span<const uint8_t>(codes_.data() + slot * cs, cs);
}

Status ProductQuantizedTable::code_by_id(
    VectorId id,
    std::span<const uint8_t>& out) const noexcept {
    size_t slot = 0;
    Status s = find_slot(id, slot);
    if (!s.ok()) return s;
    out = code_at(slot);
    return Status::OK();
}

Status ProductQuantizedTable::reconstruct(size_t slot, std::span<float> out) const {
    if (slot >= ids_.size()) {
        return Status::InvalidArgument("Slot index out of range");
    }
    return quantizer_.decode(code_at(slot), out);
}

Status ProductQuantizedTable::reconstruct_by_id(VectorId id, std::span<float> out) const {
    size_t slot = 0;
    Status s = find_slot(id, slot);
    if (!s.ok()) return s;
    return reconstruct(slot, out);
}

Status ProductQuantizedTable::search(
    VectorSpan query,
    size_t k,
    MetricType metric,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) const {
    out_results.clear();
    if (!quantizer_.is_trained()) {
        return Status::InvalidArgument("ProductQuantizedTable is not initialized");
    }
    if (!is_valid_metric(metric)) {
        return Status::InvalidArgument("Invalid MetricType");
    }
    if (query.empty() || query.dimensions() != quantizer_.dimensions()) {
        return Status::InvalidArgument("Query vector dimensions mismatch");
    }
    if (k == 0 || ids_.empty()) {
        return Status::OK();
    }

    PqDistanceTable lut;
    Status s = quantizer_.build_distance_table(query, metric, lut, backend);
    if (!s.ok()) return s;

    const size_t n = ids_.size();
    const size_t cs = quantizer_.code_size();
    const size_t limit = (std::min)(k, n);
    std::priority_queue<VectorSearchResult, std::vector<VectorSearchResult>, SearchResultWorstFirst> heap;

    const bool use_squared_l2 = (metric == MetricType::L2Distance);
    for (size_t i = 0; i < n; ++i) {
        const float dist = quantizer_.asymmetric_distance_with_table(
            lut, codes_.data() + i * cs, use_squared_l2);
        const VectorSearchResult cand{ids_[i], i, dist};
        if (heap.size() < limit) {
            heap.push(cand);
        } else if (SearchResultBestFirst{}(cand, heap.top())) {
            heap.pop();
            heap.push(cand);
        }
    }

    out_results.resize(heap.size());
    for (size_t idx = heap.size(); idx > 0; --idx) {
        VectorSearchResult r = heap.top();
        heap.pop();
        if (use_squared_l2) {
            r.distance = std::sqrt((std::max)(0.0f, r.distance));
        }
        out_results[idx - 1] = r;
    }
    return Status::OK();
}

Status ProductQuantizedTable::search_and_rerank(
    VectorSpan query,
    size_t k,
    size_t oversample_factor,
    MetricType metric,
    const VectorTable& exact_table,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) const {
    if (oversample_factor == 0) {
        return Status::InvalidArgument("oversample_factor must be >= 1");
    }
    if (exact_table.dimensions() != quantizer_.dimensions()) {
        return Status::InvalidArgument("Exact table dimensions mismatch");
    }
    size_t candidate_k = 0;
    if (mul_overflow_size(k, oversample_factor, candidate_k)) {
        candidate_k = ids_.size();
    }
    std::vector<VectorSearchResult> shortlist;
    Status s = search(query, candidate_k, metric, shortlist, backend);
    if (!s.ok()) return s;
    return rerank_candidates(query, k, metric, exact_table, shortlist, out_results, backend);
}

Status ProductQuantizedTable::search_and_rerank(
    VectorSpan query,
    size_t k,
    size_t oversample_factor,
    MetricType metric,
    const MMapVectorTable& exact_table,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) const {
    if (oversample_factor == 0) {
        return Status::InvalidArgument("oversample_factor must be >= 1");
    }
    if (!exact_table.is_open()) {
        return Status::InvalidArgument("Exact MMapVectorTable is not open");
    }
    if (exact_table.dimensions() != quantizer_.dimensions()) {
        return Status::InvalidArgument("Exact table dimensions mismatch");
    }
    size_t candidate_k = 0;
    if (mul_overflow_size(k, oversample_factor, candidate_k)) {
        candidate_k = ids_.size();
    }
    std::vector<VectorSearchResult> shortlist;
    Status s = search(query, candidate_k, metric, shortlist, backend);
    if (!s.ok()) return s;
    return rerank_candidates(query, k, metric, exact_table, shortlist, out_results, backend);
}

QuantizationStats ProductQuantizedTable::stats() const noexcept {
    return compute_quantization_stats(
        ids_.size(),
        quantizer_.dimensions(),
        quantizer_.code_size(),
        quantizer_.codebook_bytes());
}

Status ProductQuantizedTable::save(const std::filesystem::path& path) const {
    if (!quantizer_.is_trained()) {
        return Status::InvalidArgument("Cannot save an uninitialized ProductQuantizedTable");
    }
    std::vector<uint8_t> pq_bytes;
    Status s = quantizer_.serialize(pq_bytes);
    if (!s.ok()) return s;

    // File layout (.vtxpq):
    // [8B magic "VTXPQ001" | 4B version | 4B pq_blob_len | 8B vector_count |
    //  pq_blob | codes (count * code_size) | ids (count * 8B) | timestamps (count * 8B) |
    //  4B masked CRC32-C]
    std::vector<uint8_t> file_buf;
    const size_t total = 24 + pq_bytes.size() + codes_.size() + ids_.size() * 16 + 4;
    file_buf.reserve(total);

    append_u64(file_buf, PQ_TABLE_MAGIC);
    append_u32(file_buf, PQ_FORMAT_VERSION);
    append_u32(file_buf, static_cast<uint32_t>(pq_bytes.size()));
    append_u64(file_buf, static_cast<uint64_t>(ids_.size()));

    file_buf.insert(file_buf.end(), pq_bytes.begin(), pq_bytes.end());
    file_buf.insert(file_buf.end(), codes_.begin(), codes_.end());
    for (VectorId id : ids_) {
        append_u64(file_buf, id);
    }
    for (Timestamp ts : timestamps_) {
        append_u64(file_buf, ts);
    }

    const uint32_t crc = CRC32C::mask(CRC32C::calculate(file_buf.data(), file_buf.size()));
    append_u32(file_buf, crc);
    return atomic_write_file(path, file_buf);
}

Status ProductQuantizedTable::load(
    const std::filesystem::path& path,
    ProductQuantizedTable& out,
    bool verify_checksum) {
    std::vector<uint8_t> bytes;
    Status s = read_entire_file(path, bytes);
    if (!s.ok()) return s;

    if (bytes.size() < 28) {
        return Status::Corruption("PQ table file truncated");
    }
    if (get_u64_le(bytes.data()) != PQ_TABLE_MAGIC) {
        return Status::Corruption("Invalid PQ table file magic");
    }
    if (get_u32_le(bytes.data() + 8) != PQ_FORMAT_VERSION) {
        return Status::Corruption("Unsupported PQ table format version");
    }
    if (verify_checksum) {
        const uint32_t stored_crc = get_u32_le(bytes.data() + bytes.size() - 4);
        const uint32_t computed_crc = CRC32C::calculate(bytes.data(), bytes.size() - 4);
        if (CRC32C::unmask(stored_crc) != computed_crc) {
            return Status::Corruption("PQ table file CRC32-C checksum mismatch");
        }
    }

    const uint32_t pq_len = get_u32_le(bytes.data() + 12);
    const uint64_t vec_count64 = get_u64_le(bytes.data() + 16);
    if (24ull + pq_len + 4ull > bytes.size()) {
        return Status::Corruption("PQ quantizer header length out of bounds");
    }

    ProductQuantizer pq;
    s = ProductQuantizer::deserialize(
        std::span<const uint8_t>(bytes.data() + 24, pq_len), pq);
    if (!s.ok()) return s;

    const size_t count = static_cast<size_t>(vec_count64);
    size_t codes_bytes = 0;
    size_t meta_bytes = 0;
    size_t body_bytes = 0;
    size_t expected_size = 0;
    if (mul_overflow_size(count, pq.code_size(), codes_bytes) ||
        mul_overflow_size(count, 16, meta_bytes) ||
        add_overflow_size(codes_bytes, meta_bytes, body_bytes) ||
        add_overflow_size(24 + static_cast<size_t>(pq_len) + 4, body_bytes, expected_size)) {
        return Status::Corruption("PQ table count overflow");
    }
    if (bytes.size() != expected_size) {
        return Status::Corruption("PQ table file size mismatch");
    }

    ProductQuantizedTable tbl;
    s = ProductQuantizedTable::create(std::move(pq), tbl, count);
    if (!s.ok()) return s;

    size_t off = 24 + static_cast<size_t>(pq_len);
    tbl.codes_.assign(bytes.begin() + static_cast<std::ptrdiff_t>(off),
                      bytes.begin() + static_cast<std::ptrdiff_t>(off + codes_bytes));
    off += codes_bytes;

    tbl.ids_.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const VectorId id = get_u64_le(bytes.data() + off + i * 8);
        tbl.ids_[i] = id;
        if (!tbl.id_to_slot_.emplace(id, i).second) {
            return Status::Corruption("Duplicate VectorId detected in PQ table file");
        }
    }
    off += count * 8;

    tbl.timestamps_.resize(count);
    for (size_t i = 0; i < count; ++i) {
        tbl.timestamps_[i] = get_u64_le(bytes.data() + off + i * 8);
    }

    out = std::move(tbl);
    return Status::OK();
}

} // namespace vortex
