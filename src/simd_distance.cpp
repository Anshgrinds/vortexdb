#include "vortex/simd_distance.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>

#if defined(__x86_64__) || defined(_M_X64)
    #define VORTEX_ARCH_X86_64 1
    #include <immintrin.h>
    #if defined(_MSC_VER)
        #include <intrin.h>
    #else
        #include <cpuid.h>
    #endif
#else
    #define VORTEX_ARCH_X86_64 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
    #define VORTEX_ARCH_ARM64 1
    #include <arm_neon.h>
#else
    #define VORTEX_ARCH_ARM64 0
#endif

#if defined(_MSC_VER)
    #define VORTEX_TARGET_SSE2
    #define VORTEX_TARGET_AVX2
    #define VORTEX_TARGET_AVX2_FMA
    #define VORTEX_TARGET_AVX2_FMA_F16C
#elif defined(__GNUC__) || defined(__clang__)
    #if VORTEX_ARCH_X86_64
        #define VORTEX_TARGET_SSE2 __attribute__((target("sse2")))
        #define VORTEX_TARGET_AVX2 __attribute__((target("avx2")))
        #define VORTEX_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
        #define VORTEX_TARGET_AVX2_FMA_F16C __attribute__((target("avx2,fma,f16c")))
    #else
        #define VORTEX_TARGET_SSE2
        #define VORTEX_TARGET_AVX2
        #define VORTEX_TARGET_AVX2_FMA
        #define VORTEX_TARGET_AVX2_FMA_F16C
    #endif
#else
    #define VORTEX_TARGET_SSE2
    #define VORTEX_TARGET_AVX2
    #define VORTEX_TARGET_AVX2_FMA
    #define VORTEX_TARGET_AVX2_FMA_F16C
#endif

namespace vortex {

namespace {

// ============================================================================
// Runtime CPU Feature Probing (CPUID + OS XSAVE Verification)
// ============================================================================

CpuSimdFeatures probe_cpu_features() noexcept {
    CpuSimdFeatures f{};

#if VORTEX_ARCH_X86_64
    auto query_cpuid = [](int leaf, int subleaf, int regs[4]) noexcept {
    #if defined(_MSC_VER)
        __cpuidex(regs, leaf, subleaf);
    #else
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid_count(static_cast<unsigned int>(leaf),
                      static_cast<unsigned int>(subleaf),
                      eax, ebx, ecx, edx);
        regs[0] = static_cast<int>(eax);
        regs[1] = static_cast<int>(ebx);
        regs[2] = static_cast<int>(ecx);
        regs[3] = static_cast<int>(edx);
    #endif
    };

    auto read_xcr0 = []() noexcept -> uint64_t {
    #if defined(_MSC_VER)
        return _xgetbv(0);
    #else
        unsigned int eax = 0;
        unsigned int edx = 0;
        // Official XGETBV opcode (0F 01 D0): avoids requiring -mxsave compiler flag.
        __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
        return (static_cast<uint64_t>(edx) << 32) | static_cast<uint64_t>(eax);
    #endif
    };

    int info[4] = {0, 0, 0, 0};
    query_cpuid(0, 0, info);
    const int max_leaf = info[0];

    if (max_leaf >= 1) {
        query_cpuid(1, 0, info);
        const uint32_t ecx1 = static_cast<uint32_t>(info[2]);
        const uint32_t edx1 = static_cast<uint32_t>(info[3]);

        f.sse2 = (edx1 & (1u << 26)) != 0u;

        const bool osxsave = (ecx1 & (1u << 27)) != 0u;
        const bool avx_cpu = (ecx1 & (1u << 28)) != 0u;
        const bool fma_cpu = (ecx1 & (1u << 12)) != 0u;
        const bool f16c_cpu = (ecx1 & (1u << 29)) != 0u;

        bool os_avx_enabled = false;
        if (osxsave && avx_cpu) {
            const uint64_t xcr0 = read_xcr0();
            // Bits 1 (XMM) and 2 (YMM) must both be enabled by OS context switch.
            os_avx_enabled = (xcr0 & 0x6ull) == 0x6ull;
        }

        if (os_avx_enabled && max_leaf >= 7) {
            query_cpuid(7, 0, info);
            const uint32_t ebx7 = static_cast<uint32_t>(info[1]);
            f.avx2 = (ebx7 & (1u << 5)) != 0u;
            f.fma = f.avx2 && fma_cpu;
            f.f16c = f.avx2 && f16c_cpu;
        }
    }
#elif VORTEX_ARCH_ARM64
    f.neon = true;
#endif

    return f;
}

struct CosineTriple {
    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
};

[[nodiscard]] inline float finalize_cosine_similarity(const CosineTriple& t) noexcept {
    const double denom_sq = static_cast<double>(t.norm_a) * static_cast<double>(t.norm_b);
    if (denom_sq <= 0.0 || !std::isfinite(denom_sq)) {
        return 0.0f;
    }
    const double sim = static_cast<double>(t.dot) / std::sqrt(denom_sq);
    if (sim > 1.0) return 1.0f;
    if (sim < -1.0) return -1.0f;
    return static_cast<float>(sim);
}

[[nodiscard]] inline float clamp_cosine_distance(float similarity) noexcept {
    const float dist = 1.0f - similarity;
    if (dist < 0.0f) return 0.0f;
    if (dist > 2.0f) return 2.0f;
    return dist;
}

// ============================================================================
// Portable Scalar Reference Kernels (4-way unrolled for ILP)
// ============================================================================

float l2_sq_fp32_scalar(const float* a, const float* b, size_t n) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float d0 = a[i] - b[i];
        const float d1 = a[i + 1] - b[i + 1];
        const float d2 = a[i + 2] - b[i + 2];
        const float d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        const float d = a[i] - b[i];
        total += d * d;
    }
    return total;
}

float dot_fp32_scalar(const float* a, const float* b, size_t n) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

CosineTriple cosine_fp32_scalar(const float* a, const float* b, size_t n) noexcept {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float x = a[i];
        const float y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return {dot, na, nb};
}

float norm_sq_fp32_scalar(const float* a, size_t n) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * a[i];
        s1 += a[i + 1] * a[i + 1];
        s2 += a[i + 2] * a[i + 2];
        s3 += a[i + 3] * a[i + 3];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        total += a[i] * a[i];
    }
    return total;
}

float l2_sq_fp16_scalar(const Float16* a, const Float16* b, size_t n) noexcept {
    float total = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = float16_to_float32(a[i]) - float16_to_float32(b[i]);
        total += d * d;
    }
    return total;
}

float dot_fp16_scalar(const Float16* a, const Float16* b, size_t n) noexcept {
    float total = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        total += float16_to_float32(a[i]) * float16_to_float32(b[i]);
    }
    return total;
}

CosineTriple cosine_fp16_scalar(const Float16* a, const Float16* b, size_t n) noexcept {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float x = float16_to_float32(a[i]);
        const float y = float16_to_float32(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return {dot, na, nb};
}

float l2_sq_fp32_fp16_scalar(const float* a, const Float16* b, size_t n) noexcept {
    float total = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = a[i] - float16_to_float32(b[i]);
        total += d * d;
    }
    return total;
}

float dot_fp32_fp16_scalar(const float* a, const Float16* b, size_t n) noexcept {
    float total = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        total += a[i] * float16_to_float32(b[i]);
    }
    return total;
}

CosineTriple cosine_fp32_fp16_scalar(const float* a, const Float16* b, size_t n) noexcept {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float x = a[i];
        const float y = float16_to_float32(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return {dot, na, nb};
}

// ============================================================================
// x86-64 SSE2, AVX2, AVX2+FMA, and AVX2+FMA+F16C Vectorized Kernels
// ============================================================================
#if VORTEX_ARCH_X86_64

VORTEX_TARGET_SSE2
inline float hsum_sse2(__m128 v) noexcept {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

VORTEX_TARGET_AVX2
inline float hsum_avx2(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

// --- SSE2 (128-bit, 4x unrolled = 16 floats/iter) ---

VORTEX_TARGET_SSE2
float l2_sq_fp32_sse2(const float* a, const float* b, size_t n) noexcept {
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps();
    __m128 acc3 = _mm_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128 d0 = _mm_sub_ps(_mm_loadu_ps(a + i),      _mm_loadu_ps(b + i));
        __m128 d1 = _mm_sub_ps(_mm_loadu_ps(a + i + 4),  _mm_loadu_ps(b + i + 4));
        __m128 d2 = _mm_sub_ps(_mm_loadu_ps(a + i + 8),  _mm_loadu_ps(b + i + 8));
        __m128 d3 = _mm_sub_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(d0, d0));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(d1, d1));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(d2, d2));
        acc3 = _mm_add_ps(acc3, _mm_mul_ps(d3, d3));
    }
    __m128 acc = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    for (; i + 4 <= n; i += 4) {
        __m128 d = _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
        acc = _mm_add_ps(acc, _mm_mul_ps(d, d));
    }
    float total = hsum_sse2(acc);
    for (; i < n; ++i) {
        const float d = a[i] - b[i];
        total += d * d;
    }
    return total;
}

VORTEX_TARGET_SSE2
float dot_fp32_sse2(const float* a, const float* b, size_t n) noexcept {
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps();
    __m128 acc3 = _mm_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i),      _mm_loadu_ps(b + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4),  _mm_loadu_ps(b + i + 4)));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_loadu_ps(a + i + 8),  _mm_loadu_ps(b + i + 8)));
        acc3 = _mm_add_ps(acc3, _mm_mul_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12)));
    }
    __m128 acc = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    for (; i + 4 <= n; i += 4) {
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    float total = hsum_sse2(acc);
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

VORTEX_TARGET_SSE2
CosineTriple cosine_fp32_sse2(const float* a, const float* b, size_t n) noexcept {
    __m128 dot0 = _mm_setzero_ps(), dot1 = _mm_setzero_ps();
    __m128 na0 = _mm_setzero_ps(),  na1 = _mm_setzero_ps();
    __m128 nb0 = _mm_setzero_ps(),  nb1 = _mm_setzero_ps();

    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128 x0 = _mm_loadu_ps(a + i);
        __m128 y0 = _mm_loadu_ps(b + i);
        __m128 x1 = _mm_loadu_ps(a + i + 4);
        __m128 y1 = _mm_loadu_ps(b + i + 4);
        dot0 = _mm_add_ps(dot0, _mm_mul_ps(x0, y0));
        na0  = _mm_add_ps(na0,  _mm_mul_ps(x0, x0));
        nb0  = _mm_add_ps(nb0,  _mm_mul_ps(y0, y0));
        dot1 = _mm_add_ps(dot1, _mm_mul_ps(x1, y1));
        na1  = _mm_add_ps(na1,  _mm_mul_ps(x1, x1));
        nb1  = _mm_add_ps(nb1,  _mm_mul_ps(y1, y1));
    }
    __m128 dot = _mm_add_ps(dot0, dot1);
    __m128 na = _mm_add_ps(na0, na1);
    __m128 nb = _mm_add_ps(nb0, nb1);

    for (; i + 4 <= n; i += 4) {
        __m128 x = _mm_loadu_ps(a + i);
        __m128 y = _mm_loadu_ps(b + i);
        dot = _mm_add_ps(dot, _mm_mul_ps(x, y));
        na  = _mm_add_ps(na,  _mm_mul_ps(x, x));
        nb  = _mm_add_ps(nb,  _mm_mul_ps(y, y));
    }

    CosineTriple out{hsum_sse2(dot), hsum_sse2(na), hsum_sse2(nb)};
    for (; i < n; ++i) {
        const float x = a[i];
        const float y = b[i];
        out.dot += x * y;
        out.norm_a += x * x;
        out.norm_b += y * y;
    }
    return out;
}

VORTEX_TARGET_SSE2
float norm_sq_fp32_sse2(const float* a, size_t n) noexcept {
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128 x0 = _mm_loadu_ps(a + i);
        __m128 x1 = _mm_loadu_ps(a + i + 4);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(x0, x0));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(x1, x1));
    }
    __m128 acc = _mm_add_ps(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        __m128 x = _mm_loadu_ps(a + i);
        acc = _mm_add_ps(acc, _mm_mul_ps(x, x));
    }
    float total = hsum_sse2(acc);
    for (; i < n; ++i) {
        total += a[i] * a[i];
    }
    return total;
}

// --- AVX2 (256-bit, no FMA, 4x unrolled = 32 floats/iter) ---

VORTEX_TARGET_AVX2
float l2_sq_fp32_avx2(const float* a, const float* b, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, d1));
        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(d2, d2));
        acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(d3, d3));
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(d, d));
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        const float d = a[i] - b[i];
        total += d * d;
    }
    return total;
}

VORTEX_TARGET_AVX2
float dot_fp32_avx2(const float* a, const float* b, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8)));
        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
        acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

VORTEX_TARGET_AVX2
CosineTriple cosine_fp32_avx2(const float* a, const float* b, size_t n) noexcept {
    __m256 dot0 = _mm256_setzero_ps(), dot1 = _mm256_setzero_ps();
    __m256 na0 = _mm256_setzero_ps(),  na1 = _mm256_setzero_ps();
    __m256 nb0 = _mm256_setzero_ps(),  nb1 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(a + i);
        __m256 y0 = _mm256_loadu_ps(b + i);
        __m256 x1 = _mm256_loadu_ps(a + i + 8);
        __m256 y1 = _mm256_loadu_ps(b + i + 8);
        dot0 = _mm256_add_ps(dot0, _mm256_mul_ps(x0, y0));
        na0  = _mm256_add_ps(na0,  _mm256_mul_ps(x0, x0));
        nb0  = _mm256_add_ps(nb0,  _mm256_mul_ps(y0, y0));
        dot1 = _mm256_add_ps(dot1, _mm256_mul_ps(x1, y1));
        na1  = _mm256_add_ps(na1,  _mm256_mul_ps(x1, x1));
        nb1  = _mm256_add_ps(nb1,  _mm256_mul_ps(y1, y1));
    }
    __m256 dot = _mm256_add_ps(dot0, dot1);
    __m256 na = _mm256_add_ps(na0, na1);
    __m256 nb = _mm256_add_ps(nb0, nb1);

    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        __m256 y = _mm256_loadu_ps(b + i);
        dot = _mm256_add_ps(dot, _mm256_mul_ps(x, y));
        na  = _mm256_add_ps(na,  _mm256_mul_ps(x, x));
        nb  = _mm256_add_ps(nb,  _mm256_mul_ps(y, y));
    }

    CosineTriple out{hsum_avx2(dot), hsum_avx2(na), hsum_avx2(nb)};
    for (; i < n; ++i) {
        const float x = a[i];
        const float y = b[i];
        out.dot += x * y;
        out.norm_a += x * x;
        out.norm_b += y * y;
    }
    return out;
}

VORTEX_TARGET_AVX2
float norm_sq_fp32_avx2(const float* a, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(a + i);
        __m256 x1 = _mm256_loadu_ps(a + i + 8);
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(x0, x0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(x1, x1));
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(x, x));
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        total += a[i] * a[i];
    }
    return total;
}

// --- AVX2 + FMA3 (256-bit fused multiply-add, 4x unrolled = 32 floats/iter) ---

VORTEX_TARGET_AVX2_FMA
float l2_sq_fp32_avx2_fma(const float* a, const float* b, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        const float d = a[i] - b[i];
        total += d * d;
    }
    return total;
}

VORTEX_TARGET_AVX2_FMA
float dot_fp32_avx2_fma(const float* a, const float* b, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

VORTEX_TARGET_AVX2_FMA
CosineTriple cosine_fp32_avx2_fma(const float* a, const float* b, size_t n) noexcept {
    __m256 dot0 = _mm256_setzero_ps(), dot1 = _mm256_setzero_ps();
    __m256 na0 = _mm256_setzero_ps(),  na1 = _mm256_setzero_ps();
    __m256 nb0 = _mm256_setzero_ps(),  nb1 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(a + i);
        __m256 y0 = _mm256_loadu_ps(b + i);
        __m256 x1 = _mm256_loadu_ps(a + i + 8);
        __m256 y1 = _mm256_loadu_ps(b + i + 8);
        dot0 = _mm256_fmadd_ps(x0, y0, dot0);
        na0  = _mm256_fmadd_ps(x0, x0, na0);
        nb0  = _mm256_fmadd_ps(y0, y0, nb0);
        dot1 = _mm256_fmadd_ps(x1, y1, dot1);
        na1  = _mm256_fmadd_ps(x1, x1, na1);
        nb1  = _mm256_fmadd_ps(y1, y1, nb1);
    }
    __m256 dot = _mm256_add_ps(dot0, dot1);
    __m256 na = _mm256_add_ps(na0, na1);
    __m256 nb = _mm256_add_ps(nb0, nb1);

    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        __m256 y = _mm256_loadu_ps(b + i);
        dot = _mm256_fmadd_ps(x, y, dot);
        na  = _mm256_fmadd_ps(x, x, na);
        nb  = _mm256_fmadd_ps(y, y, nb);
    }

    CosineTriple out{hsum_avx2(dot), hsum_avx2(na), hsum_avx2(nb)};
    for (; i < n; ++i) {
        const float x = a[i];
        const float y = b[i];
        out.dot += x * y;
        out.norm_a += x * x;
        out.norm_b += y * y;
    }
    return out;
}

VORTEX_TARGET_AVX2_FMA
float norm_sq_fp32_avx2_fma(const float* a, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(a + i);
        __m256 x1 = _mm256_loadu_ps(a + i + 8);
        acc0 = _mm256_fmadd_ps(x0, x0, acc0);
        acc1 = _mm256_fmadd_ps(x1, x1, acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        acc = _mm256_fmadd_ps(x, x, acc);
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        total += a[i] * a[i];
    }
    return total;
}

// --- AVX2 + FMA3 + F16C Hardware FP16 Vectorized Kernels ---

VORTEX_TARGET_AVX2_FMA_F16C
float l2_sq_fp16_avx2_f16c(const Float16* a, const Float16* b, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 x0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256 y0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256 x1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 8)));
        __m256 y1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8)));
        __m256 d0 = _mm256_sub_ps(x0, y0);
        __m256 d1 = _mm256_sub_ps(x1, y1);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256 y = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256 d = _mm256_sub_ps(x, y);
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        const float d = float16_to_float32(a[i]) - float16_to_float32(b[i]);
        total += d * d;
    }
    return total;
}

VORTEX_TARGET_AVX2_FMA_F16C
float dot_fp16_avx2_f16c(const Float16* a, const Float16* b, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 x0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256 y0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256 x1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 8)));
        __m256 y1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8)));
        acc0 = _mm256_fmadd_ps(x0, y0, acc0);
        acc1 = _mm256_fmadd_ps(x1, y1, acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256 y = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        acc = _mm256_fmadd_ps(x, y, acc);
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        total += float16_to_float32(a[i]) * float16_to_float32(b[i]);
    }
    return total;
}

VORTEX_TARGET_AVX2_FMA_F16C
CosineTriple cosine_fp16_avx2_f16c(const Float16* a, const Float16* b, size_t n) noexcept {
    __m256 dot = _mm256_setzero_ps();
    __m256 na = _mm256_setzero_ps();
    __m256 nb = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256 y = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        dot = _mm256_fmadd_ps(x, y, dot);
        na  = _mm256_fmadd_ps(x, x, na);
        nb  = _mm256_fmadd_ps(y, y, nb);
    }
    CosineTriple out{hsum_avx2(dot), hsum_avx2(na), hsum_avx2(nb)};
    for (; i < n; ++i) {
        const float x = float16_to_float32(a[i]);
        const float y = float16_to_float32(b[i]);
        out.dot += x * y;
        out.norm_a += x * x;
        out.norm_b += y * y;
    }
    return out;
}

VORTEX_TARGET_AVX2_FMA_F16C
float l2_sq_fp32_fp16_avx2_f16c(const float* a, const Float16* b, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(a + i);
        __m256 y0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256 x1 = _mm256_loadu_ps(a + i + 8);
        __m256 y1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8)));
        __m256 d0 = _mm256_sub_ps(x0, y0);
        __m256 d1 = _mm256_sub_ps(x1, y1);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        __m256 y = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256 d = _mm256_sub_ps(x, y);
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        const float d = a[i] - float16_to_float32(b[i]);
        total += d * d;
    }
    return total;
}

VORTEX_TARGET_AVX2_FMA_F16C
float dot_fp32_fp16_avx2_f16c(const float* a, const Float16* b, size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(a + i);
        __m256 y0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256 x1 = _mm256_loadu_ps(a + i + 8);
        __m256 y1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8)));
        acc0 = _mm256_fmadd_ps(x0, y0, acc0);
        acc1 = _mm256_fmadd_ps(x1, y1, acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        __m256 y = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        acc = _mm256_fmadd_ps(x, y, acc);
    }
    float total = hsum_avx2(acc);
    for (; i < n; ++i) {
        total += a[i] * float16_to_float32(b[i]);
    }
    return total;
}

VORTEX_TARGET_AVX2_FMA_F16C
CosineTriple cosine_fp32_fp16_avx2_f16c(const float* a, const Float16* b, size_t n) noexcept {
    __m256 dot = _mm256_setzero_ps();
    __m256 na = _mm256_setzero_ps();
    __m256 nb = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        __m256 y = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        dot = _mm256_fmadd_ps(x, y, dot);
        na  = _mm256_fmadd_ps(x, x, na);
        nb  = _mm256_fmadd_ps(y, y, nb);
    }
    CosineTriple out{hsum_avx2(dot), hsum_avx2(na), hsum_avx2(nb)};
    for (; i < n; ++i) {
        const float x = a[i];
        const float y = float16_to_float32(b[i]);
        out.dot += x * y;
        out.norm_a += x * x;
        out.norm_b += y * y;
    }
    return out;
}

VORTEX_TARGET_SSE2
void scale_fp32_sse2(float* a, size_t n, float factor) noexcept {
    const __m128 vf = _mm_set1_ps(factor);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm_storeu_ps(a + i, _mm_mul_ps(_mm_loadu_ps(a + i), vf));
    }
    for (; i < n; ++i) {
        a[i] *= factor;
    }
}

VORTEX_TARGET_AVX2
void scale_fp32_avx2(float* a, size_t n, float factor) noexcept {
    const __m256 vf = _mm256_set1_ps(factor);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vf));
    }
    for (; i < n; ++i) {
        a[i] *= factor;
    }
}

#endif // VORTEX_ARCH_X86_64

// ============================================================================
// ARM64 / Apple Silicon NEON Vectorized Kernels (128-bit FMA, 4x unrolled)
// ============================================================================
#if VORTEX_ARCH_ARM64

float l2_sq_fp32_neon(const float* a, const float* b, size_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i),      vld1q_f32(b + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
        acc2 = vfmaq_f32(acc2, d2, d2);
        acc3 = vfmaq_f32(acc3, d3, d3);
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        acc = vfmaq_f32(acc, d, d);
    }
    float total = vaddvq_f32(acc);
    for (; i < n; ++i) {
        const float d = a[i] - b[i];
        total += d * d;
    }
    return total;
}

float dot_fp32_neon(const float* a, const float* b, size_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float total = vaddvq_f32(acc);
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

CosineTriple cosine_fp32_neon(const float* a, const float* b, size_t n) noexcept {
    float32x4_t dot0 = vdupq_n_f32(0.0f), dot1 = vdupq_n_f32(0.0f);
    float32x4_t na0  = vdupq_n_f32(0.0f), na1  = vdupq_n_f32(0.0f);
    float32x4_t nb0  = vdupq_n_f32(0.0f), nb1  = vdupq_n_f32(0.0f);

    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t x0 = vld1q_f32(a + i);
        float32x4_t y0 = vld1q_f32(b + i);
        float32x4_t x1 = vld1q_f32(a + i + 4);
        float32x4_t y1 = vld1q_f32(b + i + 4);
        dot0 = vfmaq_f32(dot0, x0, y0);
        na0  = vfmaq_f32(na0,  x0, x0);
        nb0  = vfmaq_f32(nb0,  y0, y0);
        dot1 = vfmaq_f32(dot1, x1, y1);
        na1  = vfmaq_f32(na1,  x1, x1);
        nb1  = vfmaq_f32(nb1,  y1, y1);
    }
    float32x4_t dot = vaddq_f32(dot0, dot1);
    float32x4_t na  = vaddq_f32(na0, na1);
    float32x4_t nb  = vaddq_f32(nb0, nb1);

    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(a + i);
        float32x4_t y = vld1q_f32(b + i);
        dot = vfmaq_f32(dot, x, y);
        na  = vfmaq_f32(na,  x, x);
        nb  = vfmaq_f32(nb,  y, y);
    }

    CosineTriple out{vaddvq_f32(dot), vaddvq_f32(na), vaddvq_f32(nb)};
    for (; i < n; ++i) {
        const float x = a[i];
        const float y = b[i];
        out.dot += x * y;
        out.norm_a += x * x;
        out.norm_b += y * y;
    }
    return out;
}

float norm_sq_fp32_neon(const float* a, size_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t x0 = vld1q_f32(a + i);
        float32x4_t x1 = vld1q_f32(a + i + 4);
        acc0 = vfmaq_f32(acc0, x0, x0);
        acc1 = vfmaq_f32(acc1, x1, x1);
    }
    float32x4_t acc = vaddq_f32(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(a + i);
        acc = vfmaq_f32(acc, x, x);
    }
    float total = vaddvq_f32(acc);
    for (; i < n; ++i) {
        total += a[i] * a[i];
    }
    return total;
}

inline float32x4_t load_fp16x4_as_f32_neon(const Float16* src) noexcept {
    alignas(16) float buf[4] = {
        float16_to_float32(src[0]),
        float16_to_float32(src[1]),
        float16_to_float32(src[2]),
        float16_to_float32(src[3])
    };
    return vld1q_f32(buf);
}

float l2_sq_fp16_neon(const Float16* a, const Float16* b, size_t n) noexcept {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vsubq_f32(load_fp16x4_as_f32_neon(a + i), load_fp16x4_as_f32_neon(b + i));
        acc = vfmaq_f32(acc, d, d);
    }
    float total = vaddvq_f32(acc);
    for (; i < n; ++i) {
        const float d = float16_to_float32(a[i]) - float16_to_float32(b[i]);
        total += d * d;
    }
    return total;
}

float dot_fp16_neon(const Float16* a, const Float16* b, size_t n) noexcept {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, load_fp16x4_as_f32_neon(a + i), load_fp16x4_as_f32_neon(b + i));
    }
    float total = vaddvq_f32(acc);
    for (; i < n; ++i) {
        total += float16_to_float32(a[i]) * float16_to_float32(b[i]);
    }
    return total;
}

CosineTriple cosine_fp16_neon(const Float16* a, const Float16* b, size_t n) noexcept {
    float32x4_t dot = vdupq_n_f32(0.0f);
    float32x4_t na = vdupq_n_f32(0.0f);
    float32x4_t nb = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = load_fp16x4_as_f32_neon(a + i);
        float32x4_t y = load_fp16x4_as_f32_neon(b + i);
        dot = vfmaq_f32(dot, x, y);
        na  = vfmaq_f32(na,  x, x);
        nb  = vfmaq_f32(nb,  y, y);
    }
    CosineTriple out{vaddvq_f32(dot), vaddvq_f32(na), vaddvq_f32(nb)};
    for (; i < n; ++i) {
        const float x = float16_to_float32(a[i]);
        const float y = float16_to_float32(b[i]);
        out.dot += x * y;
        out.norm_a += x * x;
        out.norm_b += y * y;
    }
    return out;
}

float l2_sq_fp32_fp16_neon(const float* a, const Float16* b, size_t n) noexcept {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(a + i), load_fp16x4_as_f32_neon(b + i));
        acc = vfmaq_f32(acc, d, d);
    }
    float total = vaddvq_f32(acc);
    for (; i < n; ++i) {
        const float d = a[i] - float16_to_float32(b[i]);
        total += d * d;
    }
    return total;
}

float dot_fp32_fp16_neon(const float* a, const Float16* b, size_t n) noexcept {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), load_fp16x4_as_f32_neon(b + i));
    }
    float total = vaddvq_f32(acc);
    for (; i < n; ++i) {
        total += a[i] * float16_to_float32(b[i]);
    }
    return total;
}

CosineTriple cosine_fp32_fp16_neon(const float* a, const Float16* b, size_t n) noexcept {
    float32x4_t dot = vdupq_n_f32(0.0f);
    float32x4_t na = vdupq_n_f32(0.0f);
    float32x4_t nb = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(a + i);
        float32x4_t y = load_fp16x4_as_f32_neon(b + i);
        dot = vfmaq_f32(dot, x, y);
        na  = vfmaq_f32(na,  x, x);
        nb  = vfmaq_f32(nb,  y, y);
    }
    CosineTriple out{vaddvq_f32(dot), vaddvq_f32(na), vaddvq_f32(nb)};
    for (; i < n; ++i) {
        const float x = a[i];
        const float y = float16_to_float32(b[i]);
        out.dot += x * y;
        out.norm_a += x * x;
        out.norm_b += y * y;
    }
    return out;
}

void scale_fp32_neon(float* a, size_t n, float factor) noexcept {
    const float32x4_t vf = vdupq_n_f32(factor);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(a + i, vmulq_f32(vld1q_f32(a + i), vf));
    }
    for (; i < n; ++i) {
        a[i] *= factor;
    }
}

#endif // VORTEX_ARCH_ARM64

// ============================================================================
// Internal Shared Top-K Exact Search Helper (Table-Agnostic)
// ============================================================================

struct WorstFirstCompare {
    bool operator()(const VectorSearchResult& lhs, const VectorSearchResult& rhs) const noexcept {
        if (lhs.distance != rhs.distance) {
            return lhs.distance < rhs.distance; // Max-heap: largest distance on top
        }
        return lhs.id < rhs.id; // Deterministic tie-break: larger ID evicted first
    }
};

struct BestFirstCompare {
    bool operator()(const VectorSearchResult& lhs, const VectorSearchResult& rhs) const noexcept {
        if (lhs.distance != rhs.distance) {
            return lhs.distance < rhs.distance;
        }
        return lhs.id < rhs.id;
    }
};

[[nodiscard]] inline bool is_valid_metric(MetricType metric) noexcept {
    return metric == MetricType::L2Distance ||
           metric == MetricType::CosineSimilarity ||
           metric == MetricType::DotProduct;
}

template <typename TableT>
Status compute_batch_impl(
    const TableT& table,
    VectorSpan query,
    MetricType metric,
    std::vector<float>& out_distances,
    bool squared_l2,
    SimdBackend backend) {
    if (query.empty()) {
        return Status::InvalidArgument("Query vector cannot be empty");
    }
    if (!is_valid_metric(metric)) {
        return Status::InvalidArgument("Unsupported MetricType");
    }
    if (table.dimensions() == 0) {
        out_distances.clear();
        return Status::OK();
    }
    if (query.dimensions() != table.dimensions()) {
        return Status::InvalidArgument("Query vector dimension does not match table dimensions");
    }

    const SimdBackend resolved = resolve_simd_backend(backend);
    const size_t n = table.count();
    out_distances.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out_distances[i] = compute_distance(
            query, table.get_by_slot(i), metric, squared_l2, resolved);
    }
    return Status::OK();
}

template <typename TableT>
Status exact_knn_impl(
    const TableT& table,
    VectorSpan query,
    size_t k,
    MetricType metric,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) {
    out_results.clear();
    if (query.empty()) {
        return Status::InvalidArgument("Query vector cannot be empty");
    }
    if (!is_valid_metric(metric)) {
        return Status::InvalidArgument("Unsupported MetricType");
    }
    if (k == 0 || table.count() == 0) {
        if (table.dimensions() != 0 && query.dimensions() != table.dimensions()) {
            return Status::InvalidArgument("Query vector dimension does not match table dimensions");
        }
        return Status::OK();
    }
    if (query.dimensions() != table.dimensions()) {
        return Status::InvalidArgument("Query vector dimension does not match table dimensions");
    }

    const SimdBackend resolved = resolve_simd_backend(backend);
    const size_t n = table.count();
    const size_t top_k = (std::min)(k, n);
    // Avoid sqrt during heap selection for L2 (monotonic transform), apply sqrt once to top-k.
    const bool use_squared_l2 = (metric == MetricType::L2Distance);

    std::priority_queue<VectorSearchResult, std::vector<VectorSearchResult>, WorstFirstCompare> heap;

    for (size_t slot = 0; slot < n; ++slot) {
        const float dist = compute_distance(
            query, table.get_by_slot(slot), metric, use_squared_l2, resolved);
        const VectorId vid = table.id_at(slot);

        if (heap.size() < top_k) {
            heap.push(VectorSearchResult{vid, slot, dist});
        } else {
            const VectorSearchResult& worst = heap.top();
            if (dist < worst.distance || (dist == worst.distance && vid < worst.id)) {
                heap.pop();
                heap.push(VectorSearchResult{vid, slot, dist});
            }
        }
    }

    out_results.reserve(heap.size());
    while (!heap.empty()) {
        VectorSearchResult hit = heap.top();
        heap.pop();
        if (use_squared_l2) {
            hit.distance = std::sqrt((std::max)(0.0f, hit.distance));
        }
        out_results.push_back(hit);
    }

    std::sort(out_results.begin(), out_results.end(), BestFirstCompare{});
    return Status::OK();
}

} // namespace

// ============================================================================
// Public CPU Feature & Backend Resolution API
// ============================================================================

const CpuSimdFeatures& detect_cpu_simd_features() noexcept {
    static const CpuSimdFeatures kFeatures = probe_cpu_features();
    return kFeatures;
}

SimdBackend active_simd_backend() noexcept {
    const CpuSimdFeatures& f = detect_cpu_simd_features();
#if VORTEX_ARCH_X86_64
    if (f.avx2 && f.fma) return SimdBackend::AVX2_FMA;
    if (f.avx2)          return SimdBackend::AVX2;
    if (f.sse2)          return SimdBackend::SSE2;
#elif VORTEX_ARCH_ARM64
    if (f.neon)          return SimdBackend::NEON;
#else
    (void)f;
#endif
    return SimdBackend::Scalar;
}

bool is_backend_supported(SimdBackend backend) noexcept {
    const CpuSimdFeatures& f = detect_cpu_simd_features();
    switch (backend) {
        case SimdBackend::Auto:
        case SimdBackend::Scalar:
            return true;
        case SimdBackend::SSE2:
            return VORTEX_ARCH_X86_64 && f.sse2;
        case SimdBackend::AVX2:
            return VORTEX_ARCH_X86_64 && f.avx2;
        case SimdBackend::AVX2_FMA:
            return VORTEX_ARCH_X86_64 && f.avx2 && f.fma;
        case SimdBackend::NEON:
            return VORTEX_ARCH_ARM64 && f.neon;
        default:
            return false;
    }
}

SimdBackend resolve_simd_backend(SimdBackend requested) noexcept {
    if (requested == SimdBackend::Auto) {
        return active_simd_backend();
    }
    if (is_backend_supported(requested)) {
        return requested;
    }
    return active_simd_backend();
}

// ============================================================================
// Raw Pointer FP32 Dispatchers
// ============================================================================

float l2_squared_fp32(const float* a, const float* b, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr || b == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
    switch (resolved) {
#if VORTEX_ARCH_X86_64
        case SimdBackend::AVX2_FMA: return l2_sq_fp32_avx2_fma(a, b, dimensions);
        case SimdBackend::AVX2:     return l2_sq_fp32_avx2(a, b, dimensions);
        case SimdBackend::SSE2:     return l2_sq_fp32_sse2(a, b, dimensions);
#elif VORTEX_ARCH_ARM64
        case SimdBackend::NEON:     return l2_sq_fp32_neon(a, b, dimensions);
#endif
        case SimdBackend::Scalar:
        default:                    return l2_sq_fp32_scalar(a, b, dimensions);
    }
}

float l2_distance_fp32(const float* a, const float* b, size_t dimensions, SimdBackend backend) noexcept {
    const float sq = l2_squared_fp32(a, b, dimensions, backend);
    return std::sqrt((std::max)(0.0f, sq));
}

float dot_product_fp32(const float* a, const float* b, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr || b == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
    switch (resolved) {
#if VORTEX_ARCH_X86_64
        case SimdBackend::AVX2_FMA: return dot_fp32_avx2_fma(a, b, dimensions);
        case SimdBackend::AVX2:     return dot_fp32_avx2(a, b, dimensions);
        case SimdBackend::SSE2:     return dot_fp32_sse2(a, b, dimensions);
#elif VORTEX_ARCH_ARM64
        case SimdBackend::NEON:     return dot_fp32_neon(a, b, dimensions);
#endif
        case SimdBackend::Scalar:
        default:                    return dot_fp32_scalar(a, b, dimensions);
    }
}

float inner_product_distance_fp32(
    const float* a, const float* b, size_t dimensions, SimdBackend backend) noexcept {
    return -dot_product_fp32(a, b, dimensions, backend);
}

float cosine_similarity_fp32(
    const float* a, const float* b, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr || b == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
    CosineTriple t{};
    switch (resolved) {
#if VORTEX_ARCH_X86_64
        case SimdBackend::AVX2_FMA: t = cosine_fp32_avx2_fma(a, b, dimensions); break;
        case SimdBackend::AVX2:     t = cosine_fp32_avx2(a, b, dimensions); break;
        case SimdBackend::SSE2:     t = cosine_fp32_sse2(a, b, dimensions); break;
#elif VORTEX_ARCH_ARM64
        case SimdBackend::NEON:     t = cosine_fp32_neon(a, b, dimensions); break;
#endif
        case SimdBackend::Scalar:
        default:                    t = cosine_fp32_scalar(a, b, dimensions); break;
    }
    return finalize_cosine_similarity(t);
}

float cosine_distance_fp32(
    const float* a, const float* b, size_t dimensions, SimdBackend backend) noexcept {
    return clamp_cosine_distance(cosine_similarity_fp32(a, b, dimensions, backend));
}

float l2_norm_squared_fp32(const float* a, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
    switch (resolved) {
#if VORTEX_ARCH_X86_64
        case SimdBackend::AVX2_FMA: return norm_sq_fp32_avx2_fma(a, dimensions);
        case SimdBackend::AVX2:     return norm_sq_fp32_avx2(a, dimensions);
        case SimdBackend::SSE2:     return norm_sq_fp32_sse2(a, dimensions);
#elif VORTEX_ARCH_ARM64
        case SimdBackend::NEON:     return norm_sq_fp32_neon(a, dimensions);
#endif
        case SimdBackend::Scalar:
        default:                    return norm_sq_fp32_scalar(a, dimensions);
    }
}

float l2_norm_fp32(const float* a, size_t dimensions, SimdBackend backend) noexcept {
    return std::sqrt((std::max)(0.0f, l2_norm_squared_fp32(a, dimensions, backend)));
}

// ============================================================================
// Raw Pointer FP16 & Mixed FP32 x FP16 Dispatchers
// ============================================================================

float l2_squared_fp16(const Float16* a, const Float16* b, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr || b == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
#if VORTEX_ARCH_X86_64
    if ((resolved == SimdBackend::AVX2_FMA || resolved == SimdBackend::AVX2) &&
        detect_cpu_simd_features().f16c && detect_cpu_simd_features().fma) {
        return l2_sq_fp16_avx2_f16c(a, b, dimensions);
    }
#elif VORTEX_ARCH_ARM64
    if (resolved == SimdBackend::NEON) {
        return l2_sq_fp16_neon(a, b, dimensions);
    }
#else
    (void)resolved;
#endif
    return l2_sq_fp16_scalar(a, b, dimensions);
}

float dot_product_fp16(const Float16* a, const Float16* b, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr || b == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
#if VORTEX_ARCH_X86_64
    if ((resolved == SimdBackend::AVX2_FMA || resolved == SimdBackend::AVX2) &&
        detect_cpu_simd_features().f16c && detect_cpu_simd_features().fma) {
        return dot_fp16_avx2_f16c(a, b, dimensions);
    }
#elif VORTEX_ARCH_ARM64
    if (resolved == SimdBackend::NEON) {
        return dot_fp16_neon(a, b, dimensions);
    }
#else
    (void)resolved;
#endif
    return dot_fp16_scalar(a, b, dimensions);
}

float cosine_similarity_fp16(
    const Float16* a, const Float16* b, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr || b == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
    CosineTriple t{};
#if VORTEX_ARCH_X86_64
    if ((resolved == SimdBackend::AVX2_FMA || resolved == SimdBackend::AVX2) &&
        detect_cpu_simd_features().f16c && detect_cpu_simd_features().fma) {
        t = cosine_fp16_avx2_f16c(a, b, dimensions);
        return finalize_cosine_similarity(t);
    }
#elif VORTEX_ARCH_ARM64
    if (resolved == SimdBackend::NEON) {
        t = cosine_fp16_neon(a, b, dimensions);
        return finalize_cosine_similarity(t);
    }
#else
    (void)resolved;
#endif
    t = cosine_fp16_scalar(a, b, dimensions);
    return finalize_cosine_similarity(t);
}

float l2_squared_fp32_fp16(
    const float* a, const Float16* b, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr || b == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
#if VORTEX_ARCH_X86_64
    if ((resolved == SimdBackend::AVX2_FMA || resolved == SimdBackend::AVX2) &&
        detect_cpu_simd_features().f16c && detect_cpu_simd_features().fma) {
        return l2_sq_fp32_fp16_avx2_f16c(a, b, dimensions);
    }
#elif VORTEX_ARCH_ARM64
    if (resolved == SimdBackend::NEON) {
        return l2_sq_fp32_fp16_neon(a, b, dimensions);
    }
#else
    (void)resolved;
#endif
    return l2_sq_fp32_fp16_scalar(a, b, dimensions);
}

float dot_product_fp32_fp16(
    const float* a, const Float16* b, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr || b == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
#if VORTEX_ARCH_X86_64
    if ((resolved == SimdBackend::AVX2_FMA || resolved == SimdBackend::AVX2) &&
        detect_cpu_simd_features().f16c && detect_cpu_simd_features().fma) {
        return dot_fp32_fp16_avx2_f16c(a, b, dimensions);
    }
#elif VORTEX_ARCH_ARM64
    if (resolved == SimdBackend::NEON) {
        return dot_fp32_fp16_neon(a, b, dimensions);
    }
#else
    (void)resolved;
#endif
    return dot_fp32_fp16_scalar(a, b, dimensions);
}

float cosine_similarity_fp32_fp16(
    const float* a, const Float16* b, size_t dimensions, SimdBackend backend) noexcept {
    if (dimensions == 0 || a == nullptr || b == nullptr) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
    CosineTriple t{};
#if VORTEX_ARCH_X86_64
    if ((resolved == SimdBackend::AVX2_FMA || resolved == SimdBackend::AVX2) &&
        detect_cpu_simd_features().f16c && detect_cpu_simd_features().fma) {
        t = cosine_fp32_fp16_avx2_f16c(a, b, dimensions);
        return finalize_cosine_similarity(t);
    }
#elif VORTEX_ARCH_ARM64
    if (resolved == SimdBackend::NEON) {
        t = cosine_fp32_fp16_neon(a, b, dimensions);
        return finalize_cosine_similarity(t);
    }
#else
    (void)resolved;
#endif
    t = cosine_fp32_fp16_scalar(a, b, dimensions);
    return finalize_cosine_similarity(t);
}

// ============================================================================
// Unified VectorSpan Distance & Normalization API
// ============================================================================

float l2_squared_distance(VectorSpan a, VectorSpan b, SimdBackend backend) noexcept {
    if (a.empty() || b.empty() || a.dimensions() != b.dimensions()) {
        return 0.0f;
    }
    const size_t n = a.dimensions();
    const bool a_fp32 = (a.precision() == VectorPrecision::FP32);
    const bool b_fp32 = (b.precision() == VectorPrecision::FP32);

    if (a_fp32 && b_fp32) {
        return l2_squared_fp32(a.as_fp32().data(), b.as_fp32().data(), n, backend);
    }
    if (!a_fp32 && !b_fp32) {
        return l2_squared_fp16(a.as_fp16().data(), b.as_fp16().data(), n, backend);
    }
    if (a_fp32) {
        return l2_squared_fp32_fp16(a.as_fp32().data(), b.as_fp16().data(), n, backend);
    }
    return l2_squared_fp32_fp16(b.as_fp32().data(), a.as_fp16().data(), n, backend);
}

float l2_distance(VectorSpan a, VectorSpan b, SimdBackend backend) noexcept {
    return std::sqrt((std::max)(0.0f, l2_squared_distance(a, b, backend)));
}

float dot_product(VectorSpan a, VectorSpan b, SimdBackend backend) noexcept {
    if (a.empty() || b.empty() || a.dimensions() != b.dimensions()) {
        return 0.0f;
    }
    const size_t n = a.dimensions();
    const bool a_fp32 = (a.precision() == VectorPrecision::FP32);
    const bool b_fp32 = (b.precision() == VectorPrecision::FP32);

    if (a_fp32 && b_fp32) {
        return dot_product_fp32(a.as_fp32().data(), b.as_fp32().data(), n, backend);
    }
    if (!a_fp32 && !b_fp32) {
        return dot_product_fp16(a.as_fp16().data(), b.as_fp16().data(), n, backend);
    }
    if (a_fp32) {
        return dot_product_fp32_fp16(a.as_fp32().data(), b.as_fp16().data(), n, backend);
    }
    return dot_product_fp32_fp16(b.as_fp32().data(), a.as_fp16().data(), n, backend);
}

float inner_product_distance(VectorSpan a, VectorSpan b, SimdBackend backend) noexcept {
    return -dot_product(a, b, backend);
}

float cosine_similarity(VectorSpan a, VectorSpan b, SimdBackend backend) noexcept {
    if (a.empty() || b.empty() || a.dimensions() != b.dimensions()) {
        return 0.0f;
    }
    const size_t n = a.dimensions();
    const bool a_fp32 = (a.precision() == VectorPrecision::FP32);
    const bool b_fp32 = (b.precision() == VectorPrecision::FP32);

    if (a_fp32 && b_fp32) {
        return cosine_similarity_fp32(a.as_fp32().data(), b.as_fp32().data(), n, backend);
    }
    if (!a_fp32 && !b_fp32) {
        return cosine_similarity_fp16(a.as_fp16().data(), b.as_fp16().data(), n, backend);
    }
    if (a_fp32) {
        return cosine_similarity_fp32_fp16(a.as_fp32().data(), b.as_fp16().data(), n, backend);
    }
    return cosine_similarity_fp32_fp16(b.as_fp32().data(), a.as_fp16().data(), n, backend);
}

float cosine_distance(VectorSpan a, VectorSpan b, SimdBackend backend) noexcept {
    return clamp_cosine_distance(cosine_similarity(a, b, backend));
}

float l2_norm_squared(VectorSpan a, SimdBackend backend) noexcept {
    if (a.empty()) {
        return 0.0f;
    }
    if (a.precision() == VectorPrecision::FP32) {
        return l2_norm_squared_fp32(a.as_fp32().data(), a.dimensions(), backend);
    }
    return dot_product_fp16(a.as_fp16().data(), a.as_fp16().data(), a.dimensions(), backend);
}

float l2_norm(VectorSpan a, SimdBackend backend) noexcept {
    return std::sqrt((std::max)(0.0f, l2_norm_squared(a, backend)));
}

float normalize_l2(std::span<float> values, SimdBackend backend) noexcept {
    if (values.empty()) {
        return 0.0f;
    }
    const SimdBackend resolved = resolve_simd_backend(backend);
    const float norm = l2_norm_fp32(values.data(), values.size(), resolved);
    if (norm <= 0.0f || !std::isfinite(norm)) {
        return 0.0f;
    }
    const float inv = 1.0f / norm;
    switch (resolved) {
#if VORTEX_ARCH_X86_64
        case SimdBackend::AVX2_FMA:
        case SimdBackend::AVX2:
            scale_fp32_avx2(values.data(), values.size(), inv);
            break;
        case SimdBackend::SSE2:
            scale_fp32_sse2(values.data(), values.size(), inv);
            break;
#elif VORTEX_ARCH_ARM64
        case SimdBackend::NEON:
            scale_fp32_neon(values.data(), values.size(), inv);
            break;
#endif
        case SimdBackend::Scalar:
        default:
            for (float& v : values) {
                v *= inv;
            }
            break;
    }
    return norm;
}

float normalize_l2(MutableVectorSpan vec, SimdBackend backend) noexcept {
    if (vec.empty()) {
        return 0.0f;
    }
    if (vec.precision() == VectorPrecision::FP32) {
        return normalize_l2(vec.as_fp32(), backend);
    }
    const float norm = l2_norm(vec.as_const(), backend);
    if (norm <= 0.0f || !std::isfinite(norm)) {
        return 0.0f;
    }
    const float inv = 1.0f / norm;
    auto elems = vec.as_fp16();
    for (Float16& h : elems) {
        h = float32_to_float16(float16_to_float32(h) * inv);
    }
    return norm;
}

float compute_distance(
    VectorSpan a,
    VectorSpan b,
    MetricType metric,
    bool squared_l2,
    SimdBackend backend) noexcept {
    switch (metric) {
        case MetricType::L2Distance:
            return squared_l2
                ? l2_squared_distance(a, b, backend)
                : l2_distance(a, b, backend);
        case MetricType::CosineSimilarity:
            return cosine_distance(a, b, backend);
        case MetricType::DotProduct:
            return inner_product_distance(a, b, backend);
        default:
            return 0.0f;
    }
}

Status compute_distance_checked(
    VectorSpan a,
    VectorSpan b,
    MetricType metric,
    float& out_distance,
    bool squared_l2,
    SimdBackend backend) {
    if (a.empty() || b.empty()) {
        return Status::InvalidArgument("Input vectors cannot be empty");
    }
    if (a.dimensions() != b.dimensions()) {
        return Status::InvalidArgument("Vector dimensions must match");
    }
    if (metric != MetricType::L2Distance &&
        metric != MetricType::CosineSimilarity &&
        metric != MetricType::DotProduct) {
        return Status::InvalidArgument("Unsupported MetricType");
    }
    out_distance = compute_distance(a, b, metric, squared_l2, backend);
    return Status::OK();
}

// ============================================================================
// Batch Scanning & Exact Top-K Nearest Neighbor Search
// ============================================================================

Status compute_distances_batch(
    const VectorTable& table,
    VectorSpan query,
    MetricType metric,
    std::vector<float>& out_distances,
    bool squared_l2,
    SimdBackend backend) {
    return compute_batch_impl(table, query, metric, out_distances, squared_l2, backend);
}

Status compute_distances_batch(
    const MMapVectorTable& table,
    VectorSpan query,
    MetricType metric,
    std::vector<float>& out_distances,
    bool squared_l2,
    SimdBackend backend) {
    if (!table.is_open()) {
        return Status::InvalidArgument("MMapVectorTable is not open");
    }
    return compute_batch_impl(table, query, metric, out_distances, squared_l2, backend);
}

Status exact_knn_search(
    const VectorTable& table,
    VectorSpan query,
    size_t k,
    MetricType metric,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) {
    return exact_knn_impl(table, query, k, metric, out_results, backend);
}

Status exact_knn_search(
    const MMapVectorTable& table,
    VectorSpan query,
    size_t k,
    MetricType metric,
    std::vector<VectorSearchResult>& out_results,
    SimdBackend backend) {
    if (!table.is_open()) {
        return Status::InvalidArgument("MMapVectorTable is not open");
    }
    return exact_knn_impl(table, query, k, metric, out_results, backend);
}

} // namespace vortex
