#pragma once

#include "arena.hpp"
#include "crc32c.hpp"
#include "mmap.hpp"
#include "types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace vortex {

// ============================================================================
// Core Vector Storage Types & Constants (Day 15)
// ============================================================================

/// Unique 64-bit identifier for a stored embedding vector.
using VectorId = uint64_t;

/// IEEE-754 binary16 (half-precision) storage unit:
/// [1 sign bit | 5 exponent bits (bias 15) | 10 significand bits].
using Float16 = uint16_t;

/// Cache-line & SIMD alignment (64 bytes, AVX2 / AVX-512 / NEON ready).
inline constexpr size_t VECTOR_SIMD_ALIGNMENT = CACHE_LINE_SIZE;

/// Maximum supported fixed dimension for a single embedding vector.
inline constexpr uint32_t MAX_VECTOR_DIMENSIONS = 65535;

/// Binary payload magic for LSM/WAL embedded vector records ("VTXV").
inline constexpr uint32_t VECTOR_RECORD_MAGIC = 0x56545856u;
inline constexpr uint8_t VECTOR_RECORD_VERSION = 1u;
inline constexpr size_t VECTOR_RECORD_HEADER_SIZE = 16;

/// Binary file magic for contiguous memory-mapped vector tables ("VTXVEC01").
inline constexpr uint64_t VECTOR_TABLE_MAGIC = 0x3130434556585456ull;
inline constexpr uint32_t VECTOR_TABLE_VERSION = 1u;
inline constexpr size_t VECTOR_TABLE_HEADER_SIZE = 64;

/**
 * @brief Element storage precision for fixed-dimension vector embeddings.
 */
enum class VectorPrecision : uint8_t {
    FP32 = 0,  ///< IEEE-754 single-precision float (4 bytes/dim).
    FP16 = 1   ///< IEEE-754 half-precision float16 (2 bytes/dim, 50% RAM savings).
};

[[nodiscard]] inline constexpr size_t vector_element_size(VectorPrecision precision) noexcept {
    return (precision == VectorPrecision::FP16) ? sizeof(Float16) : sizeof(float);
}

[[nodiscard]] inline constexpr const char* vector_precision_name(VectorPrecision precision) noexcept {
    return (precision == VectorPrecision::FP16) ? "FP16" : "FP32";
}

[[nodiscard]] inline constexpr size_t vector_payload_bytes(
    uint32_t dimensions, VectorPrecision precision) noexcept {
    return static_cast<size_t>(dimensions) * vector_element_size(precision);
}

[[nodiscard]] inline constexpr size_t vector_aligned_stride(
    uint32_t dimensions,
    VectorPrecision precision,
    size_t alignment = VECTOR_SIMD_ALIGNMENT) noexcept {
    const size_t raw = vector_payload_bytes(dimensions, precision);
    if (raw == 0 || alignment <= 1) {
        return raw;
    }
    return (raw + (alignment - 1)) & ~(alignment - 1);
}

// ============================================================================
// IEEE-754 Binary16 (FP16) <-> Binary32 (FP32) Conversion Routines
// ============================================================================

/**
 * @brief Convert IEEE-754 binary32 float to binary16 using exact
 *        round-to-nearest-ties-to-even semantics.
 *
 * Properly handles +/-0.0, normal values, subnormals, overflow to +/-Inf,
 * underflow to +/-0.0, and quiet NaN payload preservation.
 */
[[nodiscard]] Float16 float32_to_float16(float value) noexcept;

/**
 * @brief Convert IEEE-754 binary16 back to exact IEEE-754 binary32 float.
 *
 * Properly reconstructs +/-0.0, subnormals, normal numbers, +/-Inf, and NaN.
 */
[[nodiscard]] float float16_to_float32(Float16 bits) noexcept;

/**
 * @brief Bulk-convert FP32 elements into FP16 (caller ensures dst.size() >= src.size()).
 */
void convert_fp32_to_fp16(std::span<const float> src, std::span<Float16> dst) noexcept;

/**
 * @brief Bulk-convert FP16 elements into FP32 (caller ensures dst.size() >= src.size()).
 */
void convert_fp16_to_fp32(std::span<const Float16> src, std::span<float> dst) noexcept;

/**
 * @brief Bounds-checked bulk FP32 -> FP16 conversion.
 */
[[nodiscard]] Status convert_fp32_to_fp16_checked(
    std::span<const float> src, std::span<Float16> dst);

/**
 * @brief Bounds-checked bulk FP16 -> FP32 conversion.
 */
[[nodiscard]] Status convert_fp16_to_fp32_checked(
    std::span<const Float16> src, std::span<float> dst);

// ============================================================================
// Non-Owning Fixed-Dimension Tensor Views (VectorSpan / MutableVectorSpan)
// ============================================================================

/**
 * @brief Non-owning, read-only view over a contiguous fixed-dimension vector
 *        in either FP32 or FP16 precision.
 *
 * Designed for zero-copy traversal across ArenaAllocator slabs, MMapVectorTable
 * pages, EmbeddingVector buffers, and upcoming SIMD distance kernels (Day 16).
 */
class VectorSpan {
public:
    constexpr VectorSpan() noexcept = default;

    constexpr VectorSpan(const float* data, uint32_t dimensions) noexcept
        : data_(data), dimensions_(dimensions), precision_(VectorPrecision::FP32) {}

    constexpr VectorSpan(const Float16* data, uint32_t dimensions) noexcept
        : data_(data), dimensions_(dimensions), precision_(VectorPrecision::FP16) {}

    explicit constexpr VectorSpan(std::span<const float> values) noexcept
        : data_(values.data()),
          dimensions_(static_cast<uint32_t>(values.size())),
          precision_(VectorPrecision::FP32) {}

    explicit constexpr VectorSpan(std::span<const Float16> values) noexcept
        : data_(values.data()),
          dimensions_(static_cast<uint32_t>(values.size())),
          precision_(VectorPrecision::FP16) {}

    constexpr VectorSpan(const void* raw_data, uint32_t dimensions, VectorPrecision precision) noexcept
        : data_(raw_data), dimensions_(dimensions), precision_(precision) {}

    [[nodiscard]] constexpr uint32_t dimensions() const noexcept { return dimensions_; }
    [[nodiscard]] constexpr size_t size() const noexcept { return dimensions_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return dimensions_ == 0 || data_ == nullptr; }
    [[nodiscard]] constexpr VectorPrecision precision() const noexcept { return precision_; }
    [[nodiscard]] constexpr size_t byte_size() const noexcept {
        return vector_payload_bytes(dimensions_, precision_);
    }
    [[nodiscard]] constexpr const void* raw_data() const noexcept { return data_; }

    [[nodiscard]] bool is_aligned(size_t alignment = VECTOR_SIMD_ALIGNMENT) const noexcept;

    [[nodiscard]] std::span<const float> as_fp32() const noexcept {
        if (precision_ != VectorPrecision::FP32 || data_ == nullptr) {
            return {};
        }
        return std::span<const float>(static_cast<const float*>(data_), dimensions_);
    }

    [[nodiscard]] std::span<const Float16> as_fp16() const noexcept {
        if (precision_ != VectorPrecision::FP16 || data_ == nullptr) {
            return {};
        }
        return std::span<const Float16>(static_cast<const Float16*>(data_), dimensions_);
    }

    /// Read element i as FP32 (direct read for FP32, exact decode for FP16).
    [[nodiscard]] float at(size_t index) const noexcept;
    [[nodiscard]] float operator[](size_t index) const noexcept { return at(index); }

    /// Slice a contiguous sub-vector view (useful for Day 17 Product Quantization subspaces).
    [[nodiscard]] VectorSpan subspan(size_t offset, size_t count) const noexcept;

    /// Copy elements into an FP32 buffer (exact widening if this view is FP16).
    [[nodiscard]] Status copy_as_fp32(std::span<float> dst) const;

    /// Copy elements into an FP16 buffer (round-to-nearest-even if this view is FP32).
    [[nodiscard]] Status copy_as_fp16(std::span<Float16> dst) const;

    /// Compute squared Euclidean norm using double accumulation to avoid drift/overflow.
    [[nodiscard]] float l2_norm_squared() const noexcept;

    /// Compute Euclidean L2 norm.
    [[nodiscard]] float l2_norm() const noexcept;

    /// Returns true iff every element is finite (neither NaN nor +/-Inf).
    [[nodiscard]] bool is_finite() const noexcept;

    /// Compute CRC32-C checksum over the raw tensor payload bytes.
    [[nodiscard]] uint32_t checksum() const noexcept;

private:
    const void* data_ = nullptr;
    uint32_t dimensions_ = 0;
    VectorPrecision precision_ = VectorPrecision::FP32;
};

/**
 * @brief Non-owning mutable view over a contiguous fixed-dimension vector buffer.
 */
class MutableVectorSpan {
public:
    constexpr MutableVectorSpan() noexcept = default;

    constexpr MutableVectorSpan(float* data, uint32_t dimensions) noexcept
        : data_(data), dimensions_(dimensions), precision_(VectorPrecision::FP32) {}

    constexpr MutableVectorSpan(Float16* data, uint32_t dimensions) noexcept
        : data_(data), dimensions_(dimensions), precision_(VectorPrecision::FP16) {}

    explicit constexpr MutableVectorSpan(std::span<float> values) noexcept
        : data_(values.data()),
          dimensions_(static_cast<uint32_t>(values.size())),
          precision_(VectorPrecision::FP32) {}

    explicit constexpr MutableVectorSpan(std::span<Float16> values) noexcept
        : data_(values.data()),
          dimensions_(static_cast<uint32_t>(values.size())),
          precision_(VectorPrecision::FP16) {}

    constexpr MutableVectorSpan(void* raw_data, uint32_t dimensions, VectorPrecision precision) noexcept
        : data_(raw_data), dimensions_(dimensions), precision_(precision) {}

    [[nodiscard]] constexpr uint32_t dimensions() const noexcept { return dimensions_; }
    [[nodiscard]] constexpr size_t size() const noexcept { return dimensions_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return dimensions_ == 0 || data_ == nullptr; }
    [[nodiscard]] constexpr VectorPrecision precision() const noexcept { return precision_; }
    [[nodiscard]] constexpr size_t byte_size() const noexcept {
        return vector_payload_bytes(dimensions_, precision_);
    }
    [[nodiscard]] constexpr void* raw_data() const noexcept { return data_; }

    [[nodiscard]] std::span<float> as_fp32() const noexcept {
        if (precision_ != VectorPrecision::FP32 || data_ == nullptr) {
            return {};
        }
        return std::span<float>(static_cast<float*>(data_), dimensions_);
    }

    [[nodiscard]] std::span<Float16> as_fp16() const noexcept {
        if (precision_ != VectorPrecision::FP16 || data_ == nullptr) {
            return {};
        }
        return std::span<Float16>(static_cast<Float16*>(data_), dimensions_);
    }

    [[nodiscard]] constexpr VectorSpan as_const() const noexcept {
        return VectorSpan(data_, dimensions_, precision_);
    }

    constexpr operator VectorSpan() const noexcept { return as_const(); }

    [[nodiscard]] float at(size_t index) const noexcept { return as_const().at(index); }
    void set(size_t index, float value) noexcept;
    void fill(float value) noexcept;

    /// Copy elements from source VectorSpan (supports transparent FP32 <-> FP16 conversion).
    [[nodiscard]] Status copy_from(VectorSpan source);

    /// In-place L2 unit normalization (returns InvalidArgument for zero-norm or non-finite vectors).
    [[nodiscard]] Status normalize_in_place();

private:
    void* data_ = nullptr;
    uint32_t dimensions_ = 0;
    VectorPrecision precision_ = VectorPrecision::FP32;
};

// ============================================================================
// Owning 64-Byte Aligned Fixed-Dimension EmbeddingVector
// ============================================================================

/**
 * @brief Owning, 64-byte SIMD-aligned fixed-dimension vector container supporting
 *        both FP32 (full precision) and FP16 (50% RAM conservation) storage.
 *
 * Memory layout invariants:
 * - Backing storage is 64-byte aligned (cache-line & AVX2/AVX-512 aligned).
 * - Allocated size is rounded up to a 64-byte multiple with zero-filled tail padding,
 *   allowing future SIMD kernels to safely perform full-width aligned vector loads.
 */
class EmbeddingVector {
public:
    EmbeddingVector() noexcept = default;
    ~EmbeddingVector() noexcept;

    EmbeddingVector(const EmbeddingVector& other);
    EmbeddingVector& operator=(const EmbeddingVector& other);

    EmbeddingVector(EmbeddingVector&& other) noexcept;
    EmbeddingVector& operator=(EmbeddingVector&& other) noexcept;

    /// Construct a zero-initialized vector of fixed dimensions and precision.
    [[nodiscard]] static Status create(
        uint32_t dimensions,
        VectorPrecision precision,
        EmbeddingVector& out,
        VectorId id = 0,
        Timestamp timestamp = 0);

    /// Construct an owning FP32 EmbeddingVector from float elements.
    [[nodiscard]] static Status from_fp32(
        std::span<const float> values,
        EmbeddingVector& out,
        VectorId id = 0,
        Timestamp timestamp = 0);

    /// Construct an owning FP16 EmbeddingVector from float16 elements.
    [[nodiscard]] static Status from_fp16(
        std::span<const Float16> values,
        EmbeddingVector& out,
        VectorId id = 0,
        Timestamp timestamp = 0);

    /// Construct an owning EmbeddingVector from any VectorSpan with target precision.
    [[nodiscard]] static Status from_span(
        VectorSpan source,
        VectorPrecision target_precision,
        EmbeddingVector& out,
        VectorId id = 0,
        Timestamp timestamp = 0);

    /// Allocate a 64-byte aligned, tail-zeroed fixed-dimension tensor inside an ArenaAllocator.
    [[nodiscard]] static Status allocate_in_arena(
        ArenaAllocator& arena,
        uint32_t dimensions,
        VectorPrecision precision,
        MutableVectorSpan& out);

    /// Store/convert a VectorSpan directly into an ArenaAllocator with 64-byte alignment.
    [[nodiscard]] static Status store_in_arena(
        ArenaAllocator& arena,
        VectorSpan source,
        VectorPrecision target_precision,
        VectorSpan& out);

    [[nodiscard]] VectorId id() const noexcept { return id_; }
    void set_id(VectorId id) noexcept { id_ = id; }

    [[nodiscard]] Timestamp timestamp() const noexcept { return timestamp_; }
    void set_timestamp(Timestamp ts) noexcept { timestamp_ = ts; }

    [[nodiscard]] uint32_t dimensions() const noexcept { return dimensions_; }
    [[nodiscard]] size_t size() const noexcept { return dimensions_; }
    [[nodiscard]] bool empty() const noexcept { return dimensions_ == 0 || data_ == nullptr; }
    [[nodiscard]] VectorPrecision precision() const noexcept { return precision_; }

    /// Exact logical payload bytes (4*dims for FP32, 2*dims for FP16).
    [[nodiscard]] size_t byte_size() const noexcept {
        return vector_payload_bytes(dimensions_, precision_);
    }

    /// Actual 64-byte aligned & padded allocation footprint in bytes.
    [[nodiscard]] size_t allocated_bytes() const noexcept { return allocated_bytes_; }

    [[nodiscard]] const void* raw_data() const noexcept { return data_; }
    [[nodiscard]] void* raw_data() noexcept { return data_; }

    [[nodiscard]] VectorSpan view() const noexcept {
        return VectorSpan(data_, dimensions_, precision_);
    }
    [[nodiscard]] MutableVectorSpan mutable_view() noexcept {
        return MutableVectorSpan(data_, dimensions_, precision_);
    }

    [[nodiscard]] std::span<const float> as_fp32() const noexcept { return view().as_fp32(); }
    [[nodiscard]] std::span<float> as_fp32() noexcept { return mutable_view().as_fp32(); }

    [[nodiscard]] std::span<const Float16> as_fp16() const noexcept { return view().as_fp16(); }
    [[nodiscard]] std::span<Float16> as_fp16() noexcept { return mutable_view().as_fp16(); }

    [[nodiscard]] float at(size_t index) const noexcept { return view().at(index); }
    [[nodiscard]] float operator[](size_t index) const noexcept { return at(index); }
    void set(size_t index, float value) noexcept { mutable_view().set(index, value); }

    [[nodiscard]] float l2_norm() const noexcept { return view().l2_norm(); }
    [[nodiscard]] float l2_norm_squared() const noexcept { return view().l2_norm_squared(); }
    [[nodiscard]] bool is_finite() const noexcept { return view().is_finite(); }
    [[nodiscard]] bool is_aligned(size_t alignment = VECTOR_SIMD_ALIGNMENT) const noexcept {
        return view().is_aligned(alignment);
    }

    /// Convert to an FP16 EmbeddingVector (50% payload RAM footprint).
    [[nodiscard]] Status to_fp16(EmbeddingVector& out) const;

    /// Convert to an FP32 EmbeddingVector (full precision).
    [[nodiscard]] Status to_fp32(EmbeddingVector& out) const;

    /// Normalize vector to unit L2 length in-place.
    [[nodiscard]] Status normalize() { return mutable_view().normalize_in_place(); }

    /// Release backing storage and reset to empty state.
    void clear() noexcept;

private:
    Status allocate_buffer(uint32_t dimensions, VectorPrecision precision);

    void* data_ = nullptr;
    size_t allocated_bytes_ = 0;
    uint32_t dimensions_ = 0;
    VectorPrecision precision_ = VectorPrecision::FP32;
    VectorId id_ = 0;
    Timestamp timestamp_ = 0;
};

// ============================================================================
// Binary Payload Serialization (WAL / MemTable / SSTable Integration)
// ============================================================================

struct VectorRecordHeader {
    uint32_t magic = VECTOR_RECORD_MAGIC;
    uint8_t version = VECTOR_RECORD_VERSION;
    VectorPrecision precision = VectorPrecision::FP32;
    uint8_t flags = 0;  ///< Bit 0: unit-normalized vector flag.
    uint8_t reserved = 0;
    uint32_t dimensions = 0;
    uint32_t masked_crc = 0;

    [[nodiscard]] bool is_normalized() const noexcept { return (flags & 0x01u) != 0; }
};

/// Encode a VectorSpan into an endian-safe, CRC32-C protected binary payload.
[[nodiscard]] Status encode_vector_payload(
    VectorSpan vec, std::string& out, bool normalized_flag = false);

/// Inspect and optionally CRC32-C verify an encoded vector payload without copying elements.
[[nodiscard]] Status inspect_vector_payload(
    std::string_view bytes, VectorRecordHeader& out_header, bool verify_checksum = true);

/// Decode and CRC32-C verify a binary vector payload into an aligned EmbeddingVector.
[[nodiscard]] Status decode_vector_payload(
    std::string_view bytes,
    EmbeddingVector& out,
    bool verify_checksum = true,
    VectorId id = 0,
    Timestamp timestamp = 0);

// ============================================================================
// Contiguous Dense Vector Storage Table & Memory-Mapped Reader
// ============================================================================

/**
 * @brief Memory footprint and compression telemetry for a VectorTable.
 */
struct VectorStorageStats {
    size_t vector_count = 0;
    uint32_t dimensions = 0;
    VectorPrecision precision = VectorPrecision::FP32;
    size_t row_payload_bytes = 0;     ///< Exact unpadded element bytes per vector.
    size_t row_stride_bytes = 0;      ///< 64-byte SIMD-aligned stride per vector.
    size_t total_payload_bytes = 0;   ///< vector_count * row_payload_bytes.
    size_t total_allocated_bytes = 0; ///< Total aligned slab bytes allocated.
    size_t fp32_baseline_bytes = 0;   ///< Equivalent unpadded FP32 payload bytes.
    double ram_savings_ratio = 0.0;   ///< 1.0 - (total_payload_bytes / fp32_baseline_bytes).
};

/**
 * @brief Contiguous, 64-byte stride-aligned fixed-dimension vector storage table.
 *
 * Every stored vector row starts on a 64-byte boundary with zero-filled tail padding,
 * enabling cache-friendly linear scans, O(1) slot/ID access, transparent FP32 <-> FP16
 * precision conversion, and zero-copy memory-mapped persistence (.vtxvec format).
 */
class VectorTable {
public:
    VectorTable() noexcept = default;
    ~VectorTable() noexcept;

    VectorTable(const VectorTable&) = delete;
    VectorTable& operator=(const VectorTable&) = delete;

    VectorTable(VectorTable&& other) noexcept;
    VectorTable& operator=(VectorTable&& other) noexcept;

    /// Initialize an empty fixed-dimension vector table.
    [[nodiscard]] static Status create(
        uint32_t dimensions,
        VectorPrecision precision,
        VectorTable& out,
        size_t reserve_capacity = 0);

    /// Reserve capacity for at least new_capacity vectors without losing alignment.
    [[nodiscard]] Status reserve(size_t new_capacity);

    /// Append a vector with unique VectorId (auto-converts FP32 <-> FP16 to table precision).
    [[nodiscard]] Status append(
        VectorId id,
        VectorSpan vec,
        Timestamp timestamp = 0,
        size_t* out_slot = nullptr);

    /// Append an EmbeddingVector using its stored id and timestamp.
    [[nodiscard]] Status append(const EmbeddingVector& vec, size_t* out_slot = nullptr) {
        return append(vec.id(), vec.view(), vec.timestamp(), out_slot);
    }

    /// Update an existing vector in-place by VectorId (or return NotFound).
    [[nodiscard]] Status update(VectorId id, VectorSpan vec, Timestamp timestamp = 0);

    [[nodiscard]] bool contains(VectorId id) const noexcept;
    [[nodiscard]] Status find_slot(VectorId id, size_t& out_slot) const noexcept;

    /// O(1) zero-copy lookup by VectorId.
    [[nodiscard]] Status get(VectorId id, VectorSpan& out) const noexcept;

    /// O(1) zero-copy lookup by dense slot index [0, count()).
    [[nodiscard]] VectorSpan get_by_slot(size_t slot) const noexcept;
    [[nodiscard]] MutableVectorSpan mutable_by_slot(size_t slot) noexcept;

    [[nodiscard]] VectorId id_at(size_t slot) const noexcept { return ids_[slot]; }
    [[nodiscard]] Timestamp timestamp_at(size_t slot) const noexcept { return timestamps_[slot]; }

    [[nodiscard]] uint32_t dimensions() const noexcept { return dimensions_; }
    [[nodiscard]] VectorPrecision precision() const noexcept { return precision_; }
    [[nodiscard]] size_t count() const noexcept { return count_; }
    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0; }
    [[nodiscard]] size_t stride_bytes() const noexcept { return stride_bytes_; }

    /// Raw pointer to contiguous 64-byte aligned tensor slab.
    [[nodiscard]] const void* raw_slab() const noexcept { return slab_; }

    /// Convert the entire table into a new VectorTable with target precision (e.g. FP32 -> FP16).
    [[nodiscard]] Status convert_precision(VectorPrecision target_precision, VectorTable& out) const;

    /// Collect detailed RAM footprint & compression ratio statistics.
    [[nodiscard]] VectorStorageStats stats() const noexcept;

    /// Persist table to disk in 64-byte aligned, CRC32-C checksummed binary format (.vtxvec).
    [[nodiscard]] Status save(const std::filesystem::path& path) const;

    /// Release all allocated slab memory and metadata.
    void clear() noexcept;

private:
    Status grow_to(size_t new_capacity);
    void free_slab() noexcept;

    uint8_t* slab_ = nullptr;
    size_t count_ = 0;
    size_t capacity_ = 0;
    uint32_t dimensions_ = 0;
    VectorPrecision precision_ = VectorPrecision::FP32;
    size_t stride_bytes_ = 0;
    std::vector<VectorId> ids_;
    std::vector<Timestamp> timestamps_;
    std::unordered_map<VectorId, size_t> id_to_slot_;
};

/**
 * @brief Zero-copy memory-mapped reader for persisted .vtxvec VectorTable files.
 *
 * Backed by VortexDB's cross-platform MMapFile. Because both the file header (64B)
 * and row strides are multiples of 64 bytes, every VectorSpan returned by get_by_slot()
 * or get() is directly 64-byte SIMD-aligned in virtual memory with zero heap copies.
 */
class MMapVectorTable {
public:
    MMapVectorTable() noexcept = default;
    ~MMapVectorTable() = default;

    MMapVectorTable(const MMapVectorTable&) = delete;
    MMapVectorTable& operator=(const MMapVectorTable&) = delete;

    MMapVectorTable(MMapVectorTable&& other) noexcept;
    MMapVectorTable& operator=(MMapVectorTable&& other) noexcept;

    /// Open and validate a persisted .vtxvec file (with optional full CRC32-C verification).
    [[nodiscard]] Status open(
        const std::filesystem::path& path,
        bool verify_checksum = true,
        MMapAdvice advice = MMapAdvice::Random);

    void close() noexcept;

    [[nodiscard]] bool is_open() const noexcept { return file_.is_open(); }
    [[nodiscard]] uint32_t dimensions() const noexcept { return dimensions_; }
    [[nodiscard]] VectorPrecision precision() const noexcept { return precision_; }
    [[nodiscard]] size_t count() const noexcept { return count_; }
    [[nodiscard]] size_t stride_bytes() const noexcept { return stride_bytes_; }

    /// Zero-copy O(1) lookup directly into mmap'd memory by slot index.
    [[nodiscard]] VectorSpan get_by_slot(size_t slot) const noexcept;

    /// Zero-copy O(1) lookup by VectorId.
    [[nodiscard]] Status get(VectorId id, VectorSpan& out) const noexcept;

    [[nodiscard]] bool contains(VectorId id) const noexcept;
    [[nodiscard]] VectorId id_at(size_t slot) const noexcept;
    [[nodiscard]] Timestamp timestamp_at(size_t slot) const noexcept;

    /// Materialize this memory-mapped table into an owned mutable in-memory VectorTable.
    [[nodiscard]] Status load_to_memory(VectorTable& out) const;

    [[nodiscard]] VectorStorageStats stats() const noexcept;

private:
    MMapFile file_;
    uint32_t dimensions_ = 0;
    VectorPrecision precision_ = VectorPrecision::FP32;
    size_t count_ = 0;
    size_t stride_bytes_ = 0;
    size_t slab_offset_ = VECTOR_TABLE_HEADER_SIZE;
    size_t ids_offset_ = 0;
    size_t timestamps_offset_ = 0;
    std::unordered_map<VectorId, size_t> id_to_slot_;
};

} // namespace vortex
