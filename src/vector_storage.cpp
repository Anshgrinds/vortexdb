#include "vortex/vector_storage.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <utility>

namespace vortex {

namespace {

inline bool is_valid_precision(uint8_t raw) noexcept {
    return raw == static_cast<uint8_t>(VectorPrecision::FP32) ||
           raw == static_cast<uint8_t>(VectorPrecision::FP16);
}

inline bool is_valid_dimensions(uint32_t dims) noexcept {
    return dims > 0 && dims <= MAX_VECTOR_DIMENSIONS;
}

[[maybe_unused]] inline void put_u16_le(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

[[maybe_unused]] inline void put_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

[[maybe_unused]] inline void put_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (size_t i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

[[maybe_unused]] inline uint16_t get_u16_le(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(src[0]) |
        (static_cast<uint16_t>(src[1]) << 8));
}

[[maybe_unused]] inline uint32_t get_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

[[maybe_unused]] inline uint64_t get_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0;
    for (size_t i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

inline void* alloc_aligned_zeroed(size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    void* ptr = ::operator new(bytes, std::align_val_t{VECTOR_SIMD_ALIGNMENT}, std::nothrow);
    if (ptr != nullptr) {
        std::memset(ptr, 0, bytes);
    }
    return ptr;
}

inline void free_aligned(void* ptr) noexcept {
    if (ptr != nullptr) {
        ::operator delete(ptr, std::align_val_t{VECTOR_SIMD_ALIGNMENT});
    }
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

} // namespace

// ============================================================================
// IEEE-754 Binary16 <-> Binary32 Conversion (Exact Round-to-Nearest-Even)
// ============================================================================

Float16 float32_to_float16(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x007FFFFFu;

    // Case 1: NaN or Infinity
    if (exp == 0xFFu) {
        if (frac == 0u) {
            return static_cast<Float16>(sign | 0x7C00u);  // +/- Inf
        }
        uint32_t payload = frac >> 13;
        if (payload == 0u) {
            payload = 1u;  // Preserve NaN-ness (never turn NaN into Inf)
        }
        return static_cast<Float16>(sign | 0x7E00u | payload);  // Quiet NaN
    }

    // Case 2: Signed Zero (or FP32 subnormal, which always underflows FP16 to signed zero)
    if (exp == 0u) {
        return static_cast<Float16>(sign);
    }

    // Rebias exponent from FP32 (bias 127) to FP16 (bias 15)
    const int32_t fp16_exp = static_cast<int32_t>(exp) - 127 + 15;

    // Case 3: Overflow to +/- Infinity
    if (fp16_exp >= 31) {
        return static_cast<Float16>(sign | 0x7C00u);
    }

    // Case 4: Subnormal or Underflow (fp16_exp <= 0)
    if (fp16_exp <= 0) {
        // Values strictly below 2^-25 (and exact 2^-25 ties to even 0) underflow to +/-0.0.
        if (fp16_exp < -10) {
            return static_cast<Float16>(sign);
        }

        // Implicit leading 1 bit restored (24-bit significand).
        // shift is in [14, 24], strictly safe in 32-bit unsigned arithmetic.
        const uint32_t sig = 0x00800000u | frac;
        const uint32_t shift = static_cast<uint32_t>(14 - fp16_exp);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = sig & mask;
        uint32_t mant = sig >> shift;

        // Round-to-nearest-ties-to-even.
        // Note: if subnormal rounds up to 0x0400, that bit pattern is the exact
        // smallest normal FP16 (exp=1, mant=0), so OR-ing with sign is exact.
        if (rem > half || (rem == half && (mant & 1u) != 0u)) {
            ++mant;
        }
        return static_cast<Float16>(sign | mant);
    }

    // Case 5: Normal FP16 value (1 <= fp16_exp <= 30)
    const uint32_t rem = frac & 0x1FFFu;
    uint32_t mant = frac >> 13;
    int32_t final_exp = fp16_exp;

    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
        ++mant;
        if (mant == 0x0400u) {
            mant = 0u;
            ++final_exp;
            if (final_exp >= 31) {
                return static_cast<Float16>(sign | 0x7C00u);  // Rounded to +/- Inf
            }
        }
    }

    return static_cast<Float16>(sign | (static_cast<uint32_t>(final_exp) << 10) | mant);
}

float float16_to_float32(Float16 h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t frac = static_cast<uint32_t>(h) & 0x03FFu;

    // Case 1: Zero or Subnormal
    if (exp == 0u) {
        if (frac == 0u) {
            return std::bit_cast<float>(sign);  // +/- 0.0f
        }
        // Normalize 10-bit subnormal significand using C++20 countl_zero.
        const uint32_t msb = 31u - static_cast<uint32_t>(std::countl_zero(frac));  // in [0, 9]
        const uint32_t fp32_exp = (103u + msb) << 23;
        const uint32_t fp32_frac = ((frac << (10u - msb)) & 0x03FFu) << 13;
        return std::bit_cast<float>(sign | fp32_exp | fp32_frac);
    }

    // Case 2: Infinity or NaN
    if (exp == 0x1Fu) {
        if (frac == 0u) {
            return std::bit_cast<float>(sign | 0x7F800000u);  // +/- Inf
        }
        return std::bit_cast<float>(sign | 0x7FC00000u | (frac << 13));  // Quiet NaN
    }

    // Case 3: Normal number
    const uint32_t fp32_exp = (exp + 112u) << 23;
    const uint32_t fp32_frac = frac << 13;
    return std::bit_cast<float>(sign | fp32_exp | fp32_frac);
}

void convert_fp32_to_fp16(std::span<const float> src, std::span<Float16> dst) noexcept {
    const size_t n = (std::min)(src.size(), dst.size());
    for (size_t i = 0; i < n; ++i) {
        dst[i] = float32_to_float16(src[i]);
    }
}

void convert_fp16_to_fp32(std::span<const Float16> src, std::span<float> dst) noexcept {
    const size_t n = (std::min)(src.size(), dst.size());
    for (size_t i = 0; i < n; ++i) {
        dst[i] = float16_to_float32(src[i]);
    }
}

Status convert_fp32_to_fp16_checked(std::span<const float> src, std::span<Float16> dst) {
    if (src.size() != dst.size()) {
        return Status::InvalidArgument("FP32->FP16 conversion length mismatch");
    }
    convert_fp32_to_fp16(src, dst);
    return Status::OK();
}

Status convert_fp16_to_fp32_checked(std::span<const Float16> src, std::span<float> dst) {
    if (src.size() != dst.size()) {
        return Status::InvalidArgument("FP16->FP32 conversion length mismatch");
    }
    convert_fp16_to_fp32(src, dst);
    return Status::OK();
}

// ============================================================================
// VectorSpan Implementation
// ============================================================================

bool VectorSpan::is_aligned(size_t alignment) const noexcept {
    if (data_ == nullptr || alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return false;
    }
    return (reinterpret_cast<uintptr_t>(data_) & (alignment - 1)) == 0;
}

float VectorSpan::at(size_t index) const noexcept {
    if (data_ == nullptr || index >= dimensions_) {
        return 0.0f;
    }
    if (precision_ == VectorPrecision::FP32) {
        return static_cast<const float*>(data_)[index];
    }
    return float16_to_float32(static_cast<const Float16*>(data_)[index]);
}

VectorSpan VectorSpan::subspan(size_t offset, size_t count) const noexcept {
    if (data_ == nullptr || offset >= dimensions_ || count == 0) {
        return VectorSpan(static_cast<const void*>(nullptr), 0, precision_);
    }
    const size_t clamped = (std::min)(count, static_cast<size_t>(dimensions_) - offset);
    const auto* base = static_cast<const uint8_t*>(data_);
    const size_t byte_offset = offset * vector_element_size(precision_);
    return VectorSpan(base + byte_offset, static_cast<uint32_t>(clamped), precision_);
}

Status VectorSpan::copy_as_fp32(std::span<float> dst) const {
    if (dst.size() != dimensions_) {
        return Status::InvalidArgument("Destination span size does not match vector dimensions");
    }
    if (dimensions_ == 0) {
        return Status::OK();
    }
    if (data_ == nullptr) {
        return Status::InvalidArgument("Cannot copy from null VectorSpan");
    }
    if (precision_ == VectorPrecision::FP32) {
        std::memcpy(dst.data(), data_, static_cast<size_t>(dimensions_) * sizeof(float));
    } else {
        convert_fp16_to_fp32(as_fp16(), dst);
    }
    return Status::OK();
}

Status VectorSpan::copy_as_fp16(std::span<Float16> dst) const {
    if (dst.size() != dimensions_) {
        return Status::InvalidArgument("Destination span size does not match vector dimensions");
    }
    if (dimensions_ == 0) {
        return Status::OK();
    }
    if (data_ == nullptr) {
        return Status::InvalidArgument("Cannot copy from null VectorSpan");
    }
    if (precision_ == VectorPrecision::FP16) {
        std::memcpy(dst.data(), data_, static_cast<size_t>(dimensions_) * sizeof(Float16));
    } else {
        convert_fp32_to_fp16(as_fp32(), dst);
    }
    return Status::OK();
}

float VectorSpan::l2_norm_squared() const noexcept {
    if (empty()) {
        return 0.0f;
    }
    double sum = 0.0;
    if (precision_ == VectorPrecision::FP32) {
        const auto* ptr = static_cast<const float*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            const double v = static_cast<double>(ptr[i]);
            sum += v * v;
        }
    } else {
        const auto* ptr = static_cast<const Float16*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            const double v = static_cast<double>(float16_to_float32(ptr[i]));
            sum += v * v;
        }
    }
    return static_cast<float>(sum);
}

float VectorSpan::l2_norm() const noexcept {
    if (empty()) {
        return 0.0f;
    }
    double sum = 0.0;
    if (precision_ == VectorPrecision::FP32) {
        const auto* ptr = static_cast<const float*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            const double v = static_cast<double>(ptr[i]);
            sum += v * v;
        }
    } else {
        const auto* ptr = static_cast<const Float16*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            const double v = static_cast<double>(float16_to_float32(ptr[i]));
            sum += v * v;
        }
    }
    return static_cast<float>(std::sqrt(sum));
}

bool VectorSpan::is_finite() const noexcept {
    if (data_ == nullptr) {
        return dimensions_ == 0;
    }
    if (precision_ == VectorPrecision::FP32) {
        const auto* ptr = static_cast<const float*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            if (!std::isfinite(ptr[i])) {
                return false;
            }
        }
    } else {
        const auto* ptr = static_cast<const Float16*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            // In FP16, exponent == 0x1F encodes Inf or NaN.
            if ((ptr[i] & 0x7C00u) == 0x7C00u) {
                return false;
            }
        }
    }
    return true;
}

uint32_t VectorSpan::checksum() const noexcept {
    if (empty()) {
        return 0;
    }
    return CRC32C::calculate(data_, byte_size());
}

// ============================================================================
// MutableVectorSpan Implementation
// ============================================================================

void MutableVectorSpan::set(size_t index, float value) noexcept {
    if (data_ == nullptr || index >= dimensions_) {
        return;
    }
    if (precision_ == VectorPrecision::FP32) {
        static_cast<float*>(data_)[index] = value;
    } else {
        static_cast<Float16*>(data_)[index] = float32_to_float16(value);
    }
}

void MutableVectorSpan::fill(float value) noexcept {
    if (empty()) {
        return;
    }
    if (precision_ == VectorPrecision::FP32) {
        auto* ptr = static_cast<float*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            ptr[i] = value;
        }
    } else {
        const Float16 encoded = float32_to_float16(value);
        auto* ptr = static_cast<Float16*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            ptr[i] = encoded;
        }
    }
}

Status MutableVectorSpan::copy_from(VectorSpan source) {
    if (source.dimensions() != dimensions_) {
        return Status::InvalidArgument("Vector dimension mismatch during copy_from");
    }
    if (dimensions_ == 0) {
        return Status::OK();
    }
    if (data_ == nullptr || source.raw_data() == nullptr) {
        return Status::InvalidArgument("Cannot copy with null vector pointer");
    }
    if (precision_ == VectorPrecision::FP32) {
        return source.copy_as_fp32(as_fp32());
    }
    return source.copy_as_fp16(as_fp16());
}

Status MutableVectorSpan::normalize_in_place() {
    if (empty()) {
        return Status::InvalidArgument("Cannot normalize an empty vector");
    }
    if (!as_const().is_finite()) {
        return Status::InvalidArgument("Cannot normalize a vector containing NaN or Inf");
    }

    double sum_sq = 0.0;
    if (precision_ == VectorPrecision::FP32) {
        auto* ptr = static_cast<float*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            const double v = static_cast<double>(ptr[i]);
            sum_sq += v * v;
        }
        const double norm = std::sqrt(sum_sq);
        if (norm == 0.0 || !std::isfinite(norm)) {
            return Status::InvalidArgument("Cannot normalize a zero-norm vector");
        }
        const double inv = 1.0 / norm;
        for (uint32_t i = 0; i < dimensions_; ++i) {
            ptr[i] = static_cast<float>(static_cast<double>(ptr[i]) * inv);
        }
    } else {
        auto* ptr = static_cast<Float16*>(data_);
        for (uint32_t i = 0; i < dimensions_; ++i) {
            const double v = static_cast<double>(float16_to_float32(ptr[i]));
            sum_sq += v * v;
        }
        const double norm = std::sqrt(sum_sq);
        if (norm == 0.0 || !std::isfinite(norm)) {
            return Status::InvalidArgument("Cannot normalize a zero-norm vector");
        }
        const double inv = 1.0 / norm;
        for (uint32_t i = 0; i < dimensions_; ++i) {
            const float scaled = static_cast<float>(
                static_cast<double>(float16_to_float32(ptr[i])) * inv);
            ptr[i] = float32_to_float16(scaled);
        }
    }
    return Status::OK();
}

// ============================================================================
// EmbeddingVector Implementation
// ============================================================================

EmbeddingVector::~EmbeddingVector() noexcept {
    clear();
}

EmbeddingVector::EmbeddingVector(const EmbeddingVector& other) {
    if (other.data_ != nullptr && other.allocated_bytes_ > 0) {
        void* mem = alloc_aligned_zeroed(other.allocated_bytes_);
        if (mem == nullptr) {
            throw std::bad_alloc();
        }
        std::memcpy(mem, other.data_, other.byte_size());
        data_ = mem;
        allocated_bytes_ = other.allocated_bytes_;
        dimensions_ = other.dimensions_;
        precision_ = other.precision_;
        id_ = other.id_;
        timestamp_ = other.timestamp_;
    } else {
        precision_ = other.precision_;
        id_ = other.id_;
        timestamp_ = other.timestamp_;
    }
}

EmbeddingVector& EmbeddingVector::operator=(const EmbeddingVector& other) {
    if (this == &other) {
        return *this;
    }
    EmbeddingVector copy(other);
    *this = std::move(copy);
    return *this;
}

EmbeddingVector::EmbeddingVector(EmbeddingVector&& other) noexcept
    : data_(other.data_),
      allocated_bytes_(other.allocated_bytes_),
      dimensions_(other.dimensions_),
      precision_(other.precision_),
      id_(other.id_),
      timestamp_(other.timestamp_) {
    other.data_ = nullptr;
    other.allocated_bytes_ = 0;
    other.dimensions_ = 0;
    other.precision_ = VectorPrecision::FP32;
    other.id_ = 0;
    other.timestamp_ = 0;
}

EmbeddingVector& EmbeddingVector::operator=(EmbeddingVector&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    clear();
    data_ = other.data_;
    allocated_bytes_ = other.allocated_bytes_;
    dimensions_ = other.dimensions_;
    precision_ = other.precision_;
    id_ = other.id_;
    timestamp_ = other.timestamp_;

    other.data_ = nullptr;
    other.allocated_bytes_ = 0;
    other.dimensions_ = 0;
    other.precision_ = VectorPrecision::FP32;
    other.id_ = 0;
    other.timestamp_ = 0;
    return *this;
}

void EmbeddingVector::clear() noexcept {
    free_aligned(data_);
    data_ = nullptr;
    allocated_bytes_ = 0;
    dimensions_ = 0;
    precision_ = VectorPrecision::FP32;
    id_ = 0;
    timestamp_ = 0;
}

Status EmbeddingVector::allocate_buffer(uint32_t dimensions, VectorPrecision precision) {
    if (!is_valid_dimensions(dimensions)) {
        return Status::InvalidArgument("Vector dimensions must be in [1, MAX_VECTOR_DIMENSIONS]");
    }
    if (!is_valid_precision(static_cast<uint8_t>(precision))) {
        return Status::InvalidArgument("Unsupported VectorPrecision");
    }

    const size_t alloc_bytes = vector_aligned_stride(dimensions, precision, VECTOR_SIMD_ALIGNMENT);
    void* mem = alloc_aligned_zeroed(alloc_bytes);
    if (mem == nullptr) {
        return Status::OutOfMemory("Failed to allocate 64-byte aligned EmbeddingVector buffer");
    }

    free_aligned(data_);
    data_ = mem;
    allocated_bytes_ = alloc_bytes;
    dimensions_ = dimensions;
    precision_ = precision;
    return Status::OK();
}

Status EmbeddingVector::create(
    uint32_t dimensions,
    VectorPrecision precision,
    EmbeddingVector& out,
    VectorId id,
    Timestamp timestamp) {
    EmbeddingVector tmp;
    Status st = tmp.allocate_buffer(dimensions, precision);
    if (!st.ok()) {
        return st;
    }
    tmp.id_ = id;
    tmp.timestamp_ = timestamp;
    out = std::move(tmp);
    return Status::OK();
}

Status EmbeddingVector::from_fp32(
    std::span<const float> values,
    EmbeddingVector& out,
    VectorId id,
    Timestamp timestamp) {
    if (values.empty() || values.size() > MAX_VECTOR_DIMENSIONS) {
        return Status::InvalidArgument("FP32 vector dimensions out of range");
    }
    EmbeddingVector tmp;
    Status st = tmp.allocate_buffer(static_cast<uint32_t>(values.size()), VectorPrecision::FP32);
    if (!st.ok()) {
        return st;
    }
    std::memcpy(tmp.data_, values.data(), values.size() * sizeof(float));
    tmp.id_ = id;
    tmp.timestamp_ = timestamp;
    out = std::move(tmp);
    return Status::OK();
}

Status EmbeddingVector::from_fp16(
    std::span<const Float16> values,
    EmbeddingVector& out,
    VectorId id,
    Timestamp timestamp) {
    if (values.empty() || values.size() > MAX_VECTOR_DIMENSIONS) {
        return Status::InvalidArgument("FP16 vector dimensions out of range");
    }
    EmbeddingVector tmp;
    Status st = tmp.allocate_buffer(static_cast<uint32_t>(values.size()), VectorPrecision::FP16);
    if (!st.ok()) {
        return st;
    }
    std::memcpy(tmp.data_, values.data(), values.size() * sizeof(Float16));
    tmp.id_ = id;
    tmp.timestamp_ = timestamp;
    out = std::move(tmp);
    return Status::OK();
}

Status EmbeddingVector::from_span(
    VectorSpan source,
    VectorPrecision target_precision,
    EmbeddingVector& out,
    VectorId id,
    Timestamp timestamp) {
    if (source.empty()) {
        return Status::InvalidArgument("Cannot construct EmbeddingVector from empty VectorSpan");
    }
    EmbeddingVector tmp;
    Status st = tmp.allocate_buffer(source.dimensions(), target_precision);
    if (!st.ok()) {
        return st;
    }
    st = tmp.mutable_view().copy_from(source);
    if (!st.ok()) {
        return st;
    }
    tmp.id_ = id;
    tmp.timestamp_ = timestamp;
    out = std::move(tmp);
    return Status::OK();
}

Status EmbeddingVector::allocate_in_arena(
    ArenaAllocator& arena,
    uint32_t dimensions,
    VectorPrecision precision,
    MutableVectorSpan& out) {
    if (!is_valid_dimensions(dimensions)) {
        return Status::InvalidArgument("Arena vector dimensions out of range");
    }
    if (!is_valid_precision(static_cast<uint8_t>(precision))) {
        return Status::InvalidArgument("Unsupported VectorPrecision");
    }
    const size_t stride = vector_aligned_stride(dimensions, precision, VECTOR_SIMD_ALIGNMENT);
    void* mem = arena.allocate(stride, VECTOR_SIMD_ALIGNMENT);
    if (mem == nullptr) {
        return Status::OutOfMemory("ArenaAllocator failed to allocate aligned vector tensor");
    }
    std::memset(mem, 0, stride);
    out = MutableVectorSpan(mem, dimensions, precision);
    return Status::OK();
}

Status EmbeddingVector::store_in_arena(
    ArenaAllocator& arena,
    VectorSpan source,
    VectorPrecision target_precision,
    VectorSpan& out) {
    if (source.empty()) {
        return Status::InvalidArgument("Cannot store empty VectorSpan in ArenaAllocator");
    }
    MutableVectorSpan dst;
    Status st = allocate_in_arena(arena, source.dimensions(), target_precision, dst);
    if (!st.ok()) {
        return st;
    }
    st = dst.copy_from(source);
    if (!st.ok()) {
        return st;
    }
    out = dst.as_const();
    return Status::OK();
}

Status EmbeddingVector::to_fp16(EmbeddingVector& out) const {
    if (empty()) {
        return Status::InvalidArgument("Cannot convert empty EmbeddingVector to FP16");
    }
    return from_span(view(), VectorPrecision::FP16, out, id_, timestamp_);
}

Status EmbeddingVector::to_fp32(EmbeddingVector& out) const {
    if (empty()) {
        return Status::InvalidArgument("Cannot convert empty EmbeddingVector to FP32");
    }
    return from_span(view(), VectorPrecision::FP32, out, id_, timestamp_);
}

// ============================================================================
// Binary Payload Serialization (WAL / MemTable / SSTable Integration)
// ============================================================================

Status encode_vector_payload(VectorSpan vec, std::string& out, bool normalized_flag) {
    if (vec.empty() || !is_valid_dimensions(vec.dimensions())) {
        return Status::InvalidArgument("Cannot encode empty or oversized VectorSpan");
    }

    const size_t payload_bytes = vec.byte_size();
    const size_t total_bytes = VECTOR_RECORD_HEADER_SIZE + payload_bytes;

    std::string buf(total_bytes, '\0');
    auto* raw = reinterpret_cast<uint8_t*>(buf.data());

    // Header [0..11]: Magic(4), Version(1), Precision(1), Flags(1), Reserved(1), Dimensions(4)
    put_u32_le(raw + 0, VECTOR_RECORD_MAGIC);
    raw[4] = VECTOR_RECORD_VERSION;
    raw[5] = static_cast<uint8_t>(vec.precision());
    raw[6] = normalized_flag ? 0x01u : 0x00u;
    raw[7] = 0u;
    put_u32_le(raw + 8, vec.dimensions());

    // Payload [16..16+payload_bytes) in explicit little-endian element order
    uint8_t* payload_dst = raw + VECTOR_RECORD_HEADER_SIZE;
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(payload_dst, vec.raw_data(), payload_bytes);
    } else {
        if (vec.precision() == VectorPrecision::FP32) {
            const auto fp32 = vec.as_fp32();
            for (size_t i = 0; i < fp32.size(); ++i) {
                put_u32_le(payload_dst + i * 4, std::bit_cast<uint32_t>(fp32[i]));
            }
        } else {
            const auto fp16 = vec.as_fp16();
            for (size_t i = 0; i < fp16.size(); ++i) {
                put_u16_le(payload_dst + i * 2, fp16[i]);
            }
        }
    }

    // Masked CRC32-C over header bytes [0..11] + payload bytes
    uint32_t crc = CRC32C::calculate(raw, 12);
    crc = CRC32C::calculate(payload_dst, payload_bytes, crc);
    put_u32_le(raw + 12, CRC32C::mask(crc));

    out = std::move(buf);
    return Status::OK();
}

Status inspect_vector_payload(
    std::string_view bytes, VectorRecordHeader& out_header, bool verify_checksum) {
    if (bytes.size() < VECTOR_RECORD_HEADER_SIZE) {
        return Status::Corruption("Vector payload truncated below 16-byte header");
    }
    const auto* raw = reinterpret_cast<const uint8_t*>(bytes.data());

    const uint32_t magic = get_u32_le(raw + 0);
    if (magic != VECTOR_RECORD_MAGIC) {
        return Status::Corruption("Invalid vector payload magic");
    }

    const uint8_t version = raw[4];
    if (version != VECTOR_RECORD_VERSION) {
        return Status::Corruption("Unsupported vector payload version");
    }

    const uint8_t prec_raw = raw[5];
    if (!is_valid_precision(prec_raw)) {
        return Status::Corruption("Invalid vector payload precision tag");
    }
    const auto precision = static_cast<VectorPrecision>(prec_raw);

    const uint8_t flags = raw[6];
    const uint8_t reserved = raw[7];
    if (reserved != 0u) {
        return Status::Corruption("Non-zero reserved byte in vector payload header");
    }

    const uint32_t dims = get_u32_le(raw + 8);
    if (!is_valid_dimensions(dims)) {
        return Status::Corruption("Invalid dimensions in vector payload header");
    }

    const size_t expected_payload = vector_payload_bytes(dims, precision);
    if (bytes.size() != VECTOR_RECORD_HEADER_SIZE + expected_payload) {
        return Status::Corruption("Vector payload byte length does not match header dimensions");
    }

    const uint32_t stored_masked_crc = get_u32_le(raw + 12);
    if (verify_checksum) {
        uint32_t computed = CRC32C::calculate(raw, 12);
        computed = CRC32C::calculate(raw + VECTOR_RECORD_HEADER_SIZE, expected_payload, computed);
        if (CRC32C::unmask(stored_masked_crc) != computed) {
            return Status::Corruption("Vector payload CRC32-C checksum mismatch");
        }
    }

    out_header.magic = magic;
    out_header.version = version;
    out_header.precision = precision;
    out_header.flags = flags;
    out_header.reserved = reserved;
    out_header.dimensions = dims;
    out_header.masked_crc = stored_masked_crc;
    return Status::OK();
}

Status decode_vector_payload(
    std::string_view bytes,
    EmbeddingVector& out,
    bool verify_checksum,
    VectorId id,
    Timestamp timestamp) {
    VectorRecordHeader hdr{};
    Status st = inspect_vector_payload(bytes, hdr, verify_checksum);
    if (!st.ok()) {
        return st;
    }

    EmbeddingVector tmp;
    st = EmbeddingVector::create(hdr.dimensions, hdr.precision, tmp, id, timestamp);
    if (!st.ok()) {
        return st;
    }

    const auto* payload_src = reinterpret_cast<const uint8_t*>(bytes.data()) + VECTOR_RECORD_HEADER_SIZE;
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(tmp.raw_data(), payload_src, tmp.byte_size());
    } else {
        if (hdr.precision == VectorPrecision::FP32) {
            auto dst = tmp.as_fp32();
            for (size_t i = 0; i < dst.size(); ++i) {
                dst[i] = std::bit_cast<float>(get_u32_le(payload_src + i * 4));
            }
        } else {
            auto dst = tmp.as_fp16();
            for (size_t i = 0; i < dst.size(); ++i) {
                dst[i] = get_u16_le(payload_src + i * 2);
            }
        }
    }

    out = std::move(tmp);
    return Status::OK();
}

// ============================================================================
// VectorTable Implementation (Contiguous 64-Byte Stride-Aligned Dense Slab)
// ============================================================================

VectorTable::~VectorTable() noexcept {
    clear();
}

VectorTable::VectorTable(VectorTable&& other) noexcept
    : slab_(other.slab_),
      count_(other.count_),
      capacity_(other.capacity_),
      dimensions_(other.dimensions_),
      precision_(other.precision_),
      stride_bytes_(other.stride_bytes_),
      ids_(std::move(other.ids_)),
      timestamps_(std::move(other.timestamps_)),
      id_to_slot_(std::move(other.id_to_slot_)) {
    other.slab_ = nullptr;
    other.count_ = 0;
    other.capacity_ = 0;
    other.dimensions_ = 0;
    other.precision_ = VectorPrecision::FP32;
    other.stride_bytes_ = 0;
}

VectorTable& VectorTable::operator=(VectorTable&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    clear();
    slab_ = other.slab_;
    count_ = other.count_;
    capacity_ = other.capacity_;
    dimensions_ = other.dimensions_;
    precision_ = other.precision_;
    stride_bytes_ = other.stride_bytes_;
    ids_ = std::move(other.ids_);
    timestamps_ = std::move(other.timestamps_);
    id_to_slot_ = std::move(other.id_to_slot_);

    other.slab_ = nullptr;
    other.count_ = 0;
    other.capacity_ = 0;
    other.dimensions_ = 0;
    other.precision_ = VectorPrecision::FP32;
    other.stride_bytes_ = 0;
    return *this;
}

void VectorTable::free_slab() noexcept {
    free_aligned(slab_);
    slab_ = nullptr;
    capacity_ = 0;
}

void VectorTable::clear() noexcept {
    free_slab();
    count_ = 0;
    dimensions_ = 0;
    precision_ = VectorPrecision::FP32;
    stride_bytes_ = 0;
    ids_.clear();
    timestamps_.clear();
    id_to_slot_.clear();
}

Status VectorTable::create(
    uint32_t dimensions,
    VectorPrecision precision,
    VectorTable& out,
    size_t reserve_capacity) {
    if (!is_valid_dimensions(dimensions)) {
        return Status::InvalidArgument("VectorTable dimensions must be in [1, MAX_VECTOR_DIMENSIONS]");
    }
    if (!is_valid_precision(static_cast<uint8_t>(precision))) {
        return Status::InvalidArgument("Unsupported VectorPrecision for VectorTable");
    }

    VectorTable tmp;
    tmp.dimensions_ = dimensions;
    tmp.precision_ = precision;
    tmp.stride_bytes_ = vector_aligned_stride(dimensions, precision, VECTOR_SIMD_ALIGNMENT);
    if (reserve_capacity > 0) {
        Status st = tmp.reserve(reserve_capacity);
        if (!st.ok()) {
            return st;
        }
    }
    out = std::move(tmp);
    return Status::OK();
}

Status VectorTable::grow_to(size_t new_capacity) {
    if (new_capacity <= capacity_) {
        return Status::OK();
    }
    if (stride_bytes_ == 0) {
        return Status::InvalidArgument("VectorTable is uninitialized");
    }

    size_t new_bytes = 0;
    if (mul_overflow_size(new_capacity, stride_bytes_, new_bytes)) {
        return Status::OutOfMemory("VectorTable slab byte size overflow");
    }

    auto* new_slab = static_cast<uint8_t*>(alloc_aligned_zeroed(new_bytes));
    if (new_slab == nullptr) {
        return Status::OutOfMemory("Failed to grow 64-byte aligned VectorTable slab");
    }

    if (slab_ != nullptr && count_ > 0) {
        std::memcpy(new_slab, slab_, count_ * stride_bytes_);
    }

    free_aligned(slab_);
    slab_ = new_slab;
    capacity_ = new_capacity;
    return Status::OK();
}

Status VectorTable::reserve(size_t new_capacity) {
    if (stride_bytes_ == 0) {
        return Status::InvalidArgument("VectorTable is uninitialized");
    }
    if (new_capacity <= capacity_) {
        return Status::OK();
    }
    Status st = grow_to(new_capacity);
    if (!st.ok()) {
        return st;
    }
    ids_.reserve(new_capacity);
    timestamps_.reserve(new_capacity);
    id_to_slot_.reserve(new_capacity);
    return Status::OK();
}

Status VectorTable::append(
    VectorId id,
    VectorSpan vec,
    Timestamp timestamp,
    size_t* out_slot) {
    if (stride_bytes_ == 0) {
        return Status::InvalidArgument("VectorTable is uninitialized");
    }
    if (vec.dimensions() != dimensions_ || vec.raw_data() == nullptr) {
        return Status::InvalidArgument("Appended vector dimensions do not match VectorTable");
    }
    if (id_to_slot_.find(id) != id_to_slot_.end()) {
        return Status::AlreadyExists("VectorId already exists in VectorTable");
    }

    if (count_ == capacity_) {
        const size_t next_cap = (capacity_ == 0) ? 16 : (capacity_ * 2);
        Status st = grow_to(next_cap);
        if (!st.ok()) {
            return st;
        }
    }

    const size_t slot = count_;
    uint8_t* row_ptr = slab_ + slot * stride_bytes_;
    // Ensure tail padding stays zeroed (slab is zeroed on allocation, zero explicitly for safety)
    const size_t payload = vector_payload_bytes(dimensions_, precision_);
    if (stride_bytes_ > payload) {
        std::memset(row_ptr + payload, 0, stride_bytes_ - payload);
    }

    MutableVectorSpan dst(row_ptr, dimensions_, precision_);
    Status st = dst.copy_from(vec);
    if (!st.ok()) {
        return st;
    }

    ids_.push_back(id);
    timestamps_.push_back(timestamp);
    id_to_slot_.emplace(id, slot);
    ++count_;
    if (out_slot != nullptr) {
        *out_slot = slot;
    }
    return Status::OK();
}

Status VectorTable::update(VectorId id, VectorSpan vec, Timestamp timestamp) {
    if (stride_bytes_ == 0) {
        return Status::InvalidArgument("VectorTable is uninitialized");
    }
    if (vec.dimensions() != dimensions_ || vec.raw_data() == nullptr) {
        return Status::InvalidArgument("Updated vector dimensions do not match VectorTable");
    }
    const auto it = id_to_slot_.find(id);
    if (it == id_to_slot_.end()) {
        return Status::NotFound("VectorId not found in VectorTable");
    }

    const size_t slot = it->second;
    MutableVectorSpan dst = mutable_by_slot(slot);
    Status st = dst.copy_from(vec);
    if (!st.ok()) {
        return st;
    }
    timestamps_[slot] = timestamp;
    return Status::OK();
}

bool VectorTable::contains(VectorId id) const noexcept {
    return id_to_slot_.find(id) != id_to_slot_.end();
}

Status VectorTable::find_slot(VectorId id, size_t& out_slot) const noexcept {
    const auto it = id_to_slot_.find(id);
    if (it == id_to_slot_.end()) {
        return Status::NotFound("VectorId not found in VectorTable");
    }
    out_slot = it->second;
    return Status::OK();
}

Status VectorTable::get(VectorId id, VectorSpan& out) const noexcept {
    const auto it = id_to_slot_.find(id);
    if (it == id_to_slot_.end()) {
        return Status::NotFound("VectorId not found in VectorTable");
    }
    out = get_by_slot(it->second);
    return Status::OK();
}

VectorSpan VectorTable::get_by_slot(size_t slot) const noexcept {
    if (slab_ == nullptr || slot >= count_) {
        return VectorSpan{};
    }
    return VectorSpan(slab_ + slot * stride_bytes_, dimensions_, precision_);
}

MutableVectorSpan VectorTable::mutable_by_slot(size_t slot) noexcept {
    if (slab_ == nullptr || slot >= count_) {
        return MutableVectorSpan{};
    }
    return MutableVectorSpan(slab_ + slot * stride_bytes_, dimensions_, precision_);
}

Status VectorTable::convert_precision(VectorPrecision target_precision, VectorTable& out) const {
    if (stride_bytes_ == 0) {
        return Status::InvalidArgument("Cannot convert an uninitialized VectorTable");
    }
    VectorTable converted;
    Status st = VectorTable::create(dimensions_, target_precision, converted, count_);
    if (!st.ok()) {
        return st;
    }
    for (size_t i = 0; i < count_; ++i) {
        st = converted.append(ids_[i], get_by_slot(i), timestamps_[i]);
        if (!st.ok()) {
            return st;
        }
    }
    out = std::move(converted);
    return Status::OK();
}

VectorStorageStats VectorTable::stats() const noexcept {
    VectorStorageStats s{};
    s.vector_count = count_;
    s.dimensions = dimensions_;
    s.precision = precision_;
    s.row_payload_bytes = vector_payload_bytes(dimensions_, precision_);
    s.row_stride_bytes = stride_bytes_;
    s.total_payload_bytes = count_ * s.row_payload_bytes;
    s.total_allocated_bytes = capacity_ * stride_bytes_;
    s.fp32_baseline_bytes = count_ * vector_payload_bytes(dimensions_, VectorPrecision::FP32);
    if (s.fp32_baseline_bytes > 0) {
        s.ram_savings_ratio =
            1.0 - (static_cast<double>(s.total_payload_bytes) /
                   static_cast<double>(s.fp32_baseline_bytes));
    }
    return s;
}

Status VectorTable::save(const std::filesystem::path& path) const {
    if (stride_bytes_ == 0) {
        return Status::InvalidArgument("Cannot save an uninitialized VectorTable");
    }

    size_t slab_bytes = 0;
    size_t ids_bytes = 0;
    if (mul_overflow_size(count_, stride_bytes_, slab_bytes) ||
        mul_overflow_size(count_, sizeof(VectorId), ids_bytes)) {
        return Status::OutOfMemory("VectorTable file size overflow");
    }
    const size_t timestamps_bytes = ids_bytes;  // sizeof(Timestamp) == sizeof(VectorId) == 8

    const uint64_t slab_offset = VECTOR_TABLE_HEADER_SIZE;
    const uint64_t ids_offset = slab_offset + static_cast<uint64_t>(slab_bytes);
    const uint64_t ts_offset = ids_offset + static_cast<uint64_t>(ids_bytes);

    // Prepare 64-byte binary header:
    // [0..7]   Magic ("VTXVEC01")
    // [8..11]  Version (1)
    // [12..15] Dimensions (uint32_t)
    // [16]     Precision (uint8_t)
    // [17..19] Reserved (0)
    // [20..23] Stride bytes (uint32_t)
    // [24..31] Vector count (uint64_t)
    // [32..39] Slab byte offset (uint64_t, always 64)
    // [40..47] IDs byte offset (uint64_t)
    // [48..55] Timestamps byte offset (uint64_t)
    // [56..59] Reserved (0)
    // [60..63] Masked CRC32-C over header[0..59] + body[64..EOF)
    std::array<uint8_t, VECTOR_TABLE_HEADER_SIZE> header{};
    put_u64_le(header.data() + 0, VECTOR_TABLE_MAGIC);
    put_u32_le(header.data() + 8, VECTOR_TABLE_VERSION);
    put_u32_le(header.data() + 12, dimensions_);
    header[16] = static_cast<uint8_t>(precision_);
    put_u32_le(header.data() + 20, static_cast<uint32_t>(stride_bytes_));
    put_u64_le(header.data() + 24, static_cast<uint64_t>(count_));
    put_u64_le(header.data() + 32, slab_offset);
    put_u64_le(header.data() + 40, ids_offset);
    put_u64_le(header.data() + 48, ts_offset);

    // Encode IDs and timestamps in explicit little-endian byte buffers
    std::vector<uint8_t> ids_buf(ids_bytes);
    std::vector<uint8_t> ts_buf(timestamps_bytes);
    for (size_t i = 0; i < count_; ++i) {
        put_u64_le(ids_buf.data() + i * 8, ids_[i]);
        put_u64_le(ts_buf.data() + i * 8, timestamps_[i]);
    }

    // Prepare endian-safe slab bytes (zero-copy pointer on little-endian platforms)
    const uint8_t* slab_write_ptr = slab_;
    std::vector<uint8_t> slab_le_buf;
    if constexpr (std::endian::native != std::endian::little) {
        slab_le_buf.assign(slab_bytes, 0);
        for (size_t slot = 0; slot < count_; ++slot) {
            uint8_t* dst_row = slab_le_buf.data() + slot * stride_bytes_;
            const VectorSpan v = get_by_slot(slot);
            if (precision_ == VectorPrecision::FP32) {
                const auto s = v.as_fp32();
                for (size_t d = 0; d < s.size(); ++d) {
                    put_u32_le(dst_row + d * 4, std::bit_cast<uint32_t>(s[d]));
                }
            } else {
                const auto s = v.as_fp16();
                for (size_t d = 0; d < s.size(); ++d) {
                    put_u16_le(dst_row + d * 2, s[d]);
                }
            }
        }
        slab_write_ptr = slab_le_buf.data();
    }

    // Compute streaming CRC32-C across header[0..59], slab, ids, and timestamps
    uint32_t crc = CRC32C::calculate(header.data(), 60);
    if (slab_bytes > 0) {
        crc = CRC32C::calculate(slab_write_ptr, slab_bytes, crc);
    }
    if (ids_bytes > 0) {
        crc = CRC32C::calculate(ids_buf.data(), ids_bytes, crc);
        crc = CRC32C::calculate(ts_buf.data(), timestamps_bytes, crc);
    }
    put_u32_le(header.data() + 60, CRC32C::mask(crc));

    // Write atomically via sibling .tmp file + rename
    std::filesystem::path tmp_path = path;
    tmp_path += ".tmp";

    if (path.has_parent_path()) {
        std::error_code dir_ec;
        std::filesystem::create_directories(path.parent_path(), dir_ec);
    }

    auto cleanup_tmp = [&tmp_path]() {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    };

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return Status::IOError("Failed to open temporary VectorTable file for writing");
        }

        ofs.write(reinterpret_cast<const char*>(header.data()),
                  static_cast<std::streamsize>(header.size()));
        if (slab_bytes > 0) {
            ofs.write(reinterpret_cast<const char*>(slab_write_ptr),
                      static_cast<std::streamsize>(slab_bytes));
        }
        if (ids_bytes > 0) {
            ofs.write(reinterpret_cast<const char*>(ids_buf.data()),
                      static_cast<std::streamsize>(ids_bytes));
            ofs.write(reinterpret_cast<const char*>(ts_buf.data()),
                      static_cast<std::streamsize>(timestamps_bytes));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            cleanup_tmp();
            return Status::IOError("Failed while writing VectorTable file to disk");
        }
    }

    std::error_code rename_ec;
    std::filesystem::rename(tmp_path, path, rename_ec);
    if (rename_ec) {
        cleanup_tmp();
        return Status::IOError("Failed to finalize VectorTable file: " + rename_ec.message());
    }
    return Status::OK();
}

// ============================================================================
// MMapVectorTable Implementation (Zero-Copy Memory-Mapped Reader)
// ============================================================================

MMapVectorTable::MMapVectorTable(MMapVectorTable&& other) noexcept
    : file_(std::move(other.file_)),
      dimensions_(other.dimensions_),
      precision_(other.precision_),
      count_(other.count_),
      stride_bytes_(other.stride_bytes_),
      slab_offset_(other.slab_offset_),
      ids_offset_(other.ids_offset_),
      timestamps_offset_(other.timestamps_offset_),
      id_to_slot_(std::move(other.id_to_slot_)) {
    other.dimensions_ = 0;
    other.precision_ = VectorPrecision::FP32;
    other.count_ = 0;
    other.stride_bytes_ = 0;
    other.slab_offset_ = VECTOR_TABLE_HEADER_SIZE;
    other.ids_offset_ = 0;
    other.timestamps_offset_ = 0;
}

MMapVectorTable& MMapVectorTable::operator=(MMapVectorTable&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    close();
    file_ = std::move(other.file_);
    dimensions_ = other.dimensions_;
    precision_ = other.precision_;
    count_ = other.count_;
    stride_bytes_ = other.stride_bytes_;
    slab_offset_ = other.slab_offset_;
    ids_offset_ = other.ids_offset_;
    timestamps_offset_ = other.timestamps_offset_;
    id_to_slot_ = std::move(other.id_to_slot_);

    other.dimensions_ = 0;
    other.precision_ = VectorPrecision::FP32;
    other.count_ = 0;
    other.stride_bytes_ = 0;
    other.slab_offset_ = VECTOR_TABLE_HEADER_SIZE;
    other.ids_offset_ = 0;
    other.timestamps_offset_ = 0;
    return *this;
}

void MMapVectorTable::close() noexcept {
    file_.close();
    dimensions_ = 0;
    precision_ = VectorPrecision::FP32;
    count_ = 0;
    stride_bytes_ = 0;
    slab_offset_ = VECTOR_TABLE_HEADER_SIZE;
    ids_offset_ = 0;
    timestamps_offset_ = 0;
    id_to_slot_.clear();
}

Status MMapVectorTable::open(
    const std::filesystem::path& path,
    bool verify_checksum,
    MMapAdvice advice) {
    close();

    MMapFile mapped;
    Status st = mapped.open(path, MMapAccess::ReadOnly);
    if (!st.ok()) {
        return st;
    }
    if (mapped.size() < VECTOR_TABLE_HEADER_SIZE) {
        return Status::Corruption("VectorTable file smaller than 64-byte header");
    }

    const auto* raw = static_cast<const uint8_t*>(mapped.data());

    const uint64_t magic = get_u64_le(raw + 0);
    if (magic != VECTOR_TABLE_MAGIC) {
        return Status::Corruption("Invalid VectorTable file magic");
    }

    const uint32_t version = get_u32_le(raw + 8);
    if (version != VECTOR_TABLE_VERSION) {
        return Status::Corruption("Unsupported VectorTable file version");
    }

    const uint32_t dims = get_u32_le(raw + 12);
    if (!is_valid_dimensions(dims)) {
        return Status::Corruption("Invalid dimensions in VectorTable header");
    }

    const uint8_t prec_raw = raw[16];
    if (!is_valid_precision(prec_raw)) {
        return Status::Corruption("Invalid precision tag in VectorTable header");
    }
    const auto precision = static_cast<VectorPrecision>(prec_raw);

    const uint32_t stride = get_u32_le(raw + 20);
    const size_t min_stride = vector_payload_bytes(dims, precision);
    if (stride < min_stride || (stride % VECTOR_SIMD_ALIGNMENT) != 0) {
        return Status::Corruption("Invalid or unaligned stride in VectorTable header");
    }

    const uint64_t count_u64 = get_u64_le(raw + 24);
    const uint64_t slab_off_u64 = get_u64_le(raw + 32);
    const uint64_t ids_off_u64 = get_u64_le(raw + 40);
    const uint64_t ts_off_u64 = get_u64_le(raw + 48);

    if (slab_off_u64 != VECTOR_TABLE_HEADER_SIZE) {
        return Status::Corruption("Unexpected VectorTable slab offset");
    }
    if (count_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return Status::Corruption("VectorTable count exceeds addressable memory");
    }
    const size_t count = static_cast<size_t>(count_u64);

    size_t slab_bytes = 0;
    size_t ids_bytes = 0;
    size_t expected_ids_off = 0;
    size_t expected_ts_off = 0;
    size_t expected_total = 0;

    if (mul_overflow_size(count, static_cast<size_t>(stride), slab_bytes) ||
        mul_overflow_size(count, sizeof(VectorId), ids_bytes) ||
        add_overflow_size(VECTOR_TABLE_HEADER_SIZE, slab_bytes, expected_ids_off) ||
        add_overflow_size(expected_ids_off, ids_bytes, expected_ts_off) ||
        add_overflow_size(expected_ts_off, ids_bytes, expected_total)) {
        return Status::Corruption("VectorTable offset arithmetic overflow");
    }

    if (ids_off_u64 != static_cast<uint64_t>(expected_ids_off) ||
        ts_off_u64 != static_cast<uint64_t>(expected_ts_off) ||
        mapped.size() != expected_total) {
        return Status::Corruption("VectorTable file size/offset mismatch (truncated or corrupt)");
    }

    if (verify_checksum) {
        const uint32_t stored_masked_crc = get_u32_le(raw + 60);
        uint32_t computed = CRC32C::calculate(raw, 60);
        if (mapped.size() > VECTOR_TABLE_HEADER_SIZE) {
            computed = CRC32C::calculate(
                raw + VECTOR_TABLE_HEADER_SIZE,
                mapped.size() - VECTOR_TABLE_HEADER_SIZE,
                computed);
        }
        if (CRC32C::unmask(stored_masked_crc) != computed) {
            return Status::Corruption("VectorTable file CRC32-C checksum mismatch");
        }
    }

    std::unordered_map<VectorId, size_t> index;
    index.reserve(count);
    const uint8_t* ids_ptr = raw + expected_ids_off;
    for (size_t i = 0; i < count; ++i) {
        const VectorId id = get_u64_le(ids_ptr + i * 8);
        if (!index.emplace(id, i).second) {
            return Status::Corruption("Duplicate VectorId detected in VectorTable file");
        }
    }

    (void)mapped.advise(advice);

    file_ = std::move(mapped);
    dimensions_ = dims;
    precision_ = precision;
    count_ = count;
    stride_bytes_ = static_cast<size_t>(stride);
    slab_offset_ = VECTOR_TABLE_HEADER_SIZE;
    ids_offset_ = expected_ids_off;
    timestamps_offset_ = expected_ts_off;
    id_to_slot_ = std::move(index);
    return Status::OK();
}

VectorSpan MMapVectorTable::get_by_slot(size_t slot) const noexcept {
    if (!file_.is_open() || slot >= count_) {
        return VectorSpan{};
    }
    const auto* raw = static_cast<const uint8_t*>(file_.data());
    return VectorSpan(raw + slab_offset_ + slot * stride_bytes_, dimensions_, precision_);
}

Status MMapVectorTable::get(VectorId id, VectorSpan& out) const noexcept {
    const auto it = id_to_slot_.find(id);
    if (it == id_to_slot_.end()) {
        return Status::NotFound("VectorId not found in MMapVectorTable");
    }
    out = get_by_slot(it->second);
    return Status::OK();
}

bool MMapVectorTable::contains(VectorId id) const noexcept {
    return id_to_slot_.find(id) != id_to_slot_.end();
}

VectorId MMapVectorTable::id_at(size_t slot) const noexcept {
    if (!file_.is_open() || slot >= count_) {
        return 0;
    }
    const auto* raw = static_cast<const uint8_t*>(file_.data());
    return get_u64_le(raw + ids_offset_ + slot * 8);
}

Timestamp MMapVectorTable::timestamp_at(size_t slot) const noexcept {
    if (!file_.is_open() || slot >= count_) {
        return 0;
    }
    const auto* raw = static_cast<const uint8_t*>(file_.data());
    return get_u64_le(raw + timestamps_offset_ + slot * 8);
}

Status MMapVectorTable::load_to_memory(VectorTable& out) const {
    if (!file_.is_open()) {
        return Status::InvalidArgument("MMapVectorTable is not open");
    }
    VectorTable loaded;
    Status st = VectorTable::create(dimensions_, precision_, loaded, count_);
    if (!st.ok()) {
        return st;
    }
    for (size_t i = 0; i < count_; ++i) {
        st = loaded.append(id_at(i), get_by_slot(i), timestamp_at(i));
        if (!st.ok()) {
            return st;
        }
    }
    out = std::move(loaded);
    return Status::OK();
}

VectorStorageStats MMapVectorTable::stats() const noexcept {
    VectorStorageStats s{};
    s.vector_count = count_;
    s.dimensions = dimensions_;
    s.precision = precision_;
    s.row_payload_bytes = vector_payload_bytes(dimensions_, precision_);
    s.row_stride_bytes = stride_bytes_;
    s.total_payload_bytes = count_ * s.row_payload_bytes;
    s.total_allocated_bytes = count_ * stride_bytes_;
    s.fp32_baseline_bytes = count_ * vector_payload_bytes(dimensions_, VectorPrecision::FP32);
    if (s.fp32_baseline_bytes > 0) {
        s.ram_savings_ratio =
            1.0 - (static_cast<double>(s.total_payload_bytes) /
                   static_cast<double>(s.fp32_baseline_bytes));
    }
    return s;
}

} // namespace vortex
