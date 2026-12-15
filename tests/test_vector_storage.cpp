#include "vortex/vortex.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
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
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day15_vector_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

bool approx_eq_f(float a, float b, float eps = 1e-5f) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    const float diff = std::abs(a - b);
    const float scale = (std::max)(1.0f, (std::max)(std::abs(a), std::abs(b)));
    return diff <= eps * scale;
}

std::vector<float> make_deterministic_embedding(uint32_t dims, uint64_t seed) {
    std::vector<float> out(dims);
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull;
    for (uint32_t i = 0; i < dims; ++i) {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBull;
        x ^= x >> 31;
        // Map to [-1.0, 1.0]
        const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
        out[i] = static_cast<float>(u * 2.0 - 1.0);
    }
    return out;
}

// ============================================================================
// Test 1: Exhaustive All-65536 FP16 Roundtrip & IEEE-754 Rounding Edges
// ============================================================================
void test_fp16_exhaustive_roundtrip_and_ieee754_edges() {
    using namespace vortex;

    // 1. Exhaustively validate EVERY SINGLE possible 16-bit IEEE-754 binary16 bit pattern!
    size_t normal_count = 0;
    size_t subnormal_count = 0;
    size_t nan_count = 0;
    size_t inf_count = 0;

    for (uint32_t raw = 0; raw <= 0xFFFFu; ++raw) {
        const auto h = static_cast<Float16>(raw);
        const uint32_t exp = (raw >> 10) & 0x1Fu;
        const uint32_t frac = raw & 0x03FFu;
        const bool is_neg = (raw & 0x8000u) != 0u;

        const float f = float16_to_float32(h);
        const Float16 back = float32_to_float16(f);

        if (exp == 0x1Fu) {
            if (frac == 0u) {
                ++inf_count;
                VORTEX_CHECK(std::isinf(f));
                VORTEX_CHECK(std::signbit(f) == is_neg);
                VORTEX_CHECK(back == h);
            } else {
                ++nan_count;
                VORTEX_CHECK(std::isnan(f));
                // Must remain NaN after roundtrip (exp == 0x1F, frac != 0)
                VORTEX_CHECK(((back >> 10) & 0x1Fu) == 0x1Fu);
                VORTEX_CHECK((back & 0x03FFu) != 0u);
            }
        } else {
            VORTEX_CHECK(std::isfinite(f));
            VORTEX_CHECK(std::signbit(f) == is_neg);
            // Bit-exact roundtrip for every finite FP16 (zeros, subnormals, normals)!
            VORTEX_CHECK(back == h);
            if (exp == 0u && frac != 0u) {
                ++subnormal_count;
            } else if (exp != 0u) {
                ++normal_count;
            }
        }
    }

    VORTEX_CHECK(inf_count == 2);
    VORTEX_CHECK(nan_count == 2046);
    VORTEX_CHECK(subnormal_count == 2046);
    VORTEX_CHECK(normal_count == 61440);

    // 2. Spot-check canonical IEEE-754 binary16 encodings
    VORTEX_CHECK(float32_to_float16(0.0f) == 0x0000u);
    VORTEX_CHECK(float32_to_float16(-0.0f) == 0x8000u);
    VORTEX_CHECK(float32_to_float16(1.0f) == 0x3C00u);
    VORTEX_CHECK(float32_to_float16(-2.0f) == 0xC000u);
    VORTEX_CHECK(float32_to_float16(65504.0f) == 0x7BFFu);   // Max finite FP16
    VORTEX_CHECK(float32_to_float16(-65504.0f) == 0xFBFFu);  // Min finite FP16

    // 3. Exact round-to-nearest-ties-to-even boundaries
    // Halfway between 65504 (odd mantissa 0x3FF) and 65536 is 65520 -> rounds to even +Inf!
    VORTEX_CHECK(float32_to_float16(65519.0f) == 0x7BFFu);
    VORTEX_CHECK(float32_to_float16(65520.0f) == 0x7C00u);
    VORTEX_CHECK(float32_to_float16(-65520.0f) == 0xFC00u);
    VORTEX_CHECK(float32_to_float16(1e20f) == 0x7C00u);

    // Ties to even around 1.0 (ULP in [1,2) is 2^-10, halfway is 2^-11):
    // 1.0 + 2^-11 -> mantissa 0 is even -> stays 0x3C00
    const float one_plus_half_ulp = 1.0f + std::ldexp(1.0f, -11);
    VORTEX_CHECK(float32_to_float16(one_plus_half_ulp) == 0x3C00u);
    // 1.0 + 3*2^-11 -> mantissa 1 is odd -> rounds up to 0x3C02
    const float one_plus_one_half_ulp = 1.0f + 3.0f * std::ldexp(1.0f, -11);
    VORTEX_CHECK(float32_to_float16(one_plus_one_half_ulp) == 0x3C02u);

    // Subnormal boundaries:
    // Smallest positive subnormal = 2^-24 (0x0001)
    VORTEX_CHECK(float32_to_float16(std::ldexp(1.0f, -24)) == 0x0001u);
    // Exact 2^-25 is halfway to 0 (even) -> rounds to +0.0
    VORTEX_CHECK(float32_to_float16(std::ldexp(1.0f, -25)) == 0x0000u);
    VORTEX_CHECK(float32_to_float16(-std::ldexp(1.0f, -25)) == 0x8000u);
    // Strictly above 2^-25 -> rounds up to 0x0001
    VORTEX_CHECK(float32_to_float16(std::ldexp(1.0f, -25) * 1.01f) == 0x0001u);
    // Subnormal-to-normal carry: 1023.5 * 2^-24 rounds to smallest normal 2^-14 (0x0400)
    VORTEX_CHECK(float32_to_float16(1023.5f * std::ldexp(1.0f, -24)) == 0x0400u);
    // Tiny FP32 subnormal underflows cleanly to signed zero
    VORTEX_CHECK(float32_to_float16(std::numeric_limits<float>::denorm_min()) == 0x0000u);
    VORTEX_CHECK(float32_to_float16(-std::numeric_limits<float>::denorm_min()) == 0x8000u);

    // 4. Bulk checked conversions
    std::vector<float> src = {-3.5f, -0.25f, 0.0f, 0.5f, 1.25f, 42.0f};
    std::vector<Float16> half_buf(src.size());
    std::vector<float> wrong_len(src.size() - 1);
    VORTEX_CHECK(!convert_fp32_to_fp16_checked(src, std::span<Float16>(half_buf.data(), 2)).ok());
    VORTEX_CHECK(convert_fp32_to_fp16_checked(src, half_buf).ok());
    VORTEX_CHECK(!convert_fp16_to_fp32_checked(half_buf, wrong_len).ok());

    std::vector<float> restored(src.size());
    VORTEX_CHECK(convert_fp16_to_fp32_checked(half_buf, restored).ok());
    for (size_t i = 0; i < src.size(); ++i) {
        VORTEX_CHECK(restored[i] == src[i]);  // All exact dyadic rationals
    }

    std::cout << "  [PASS] test_fp16_exhaustive_roundtrip_and_ieee754_edges\n";
}

// ============================================================================
// Test 2: VectorSpan & 64-Byte Aligned EmbeddingVector Operations
// ============================================================================
void test_vector_span_and_embedding_vector_alignment() {
    using namespace vortex;

    const std::vector<uint32_t> test_dims = {1, 3, 7, 15, 16, 17, 128, 384, 768, 1536};
    for (uint32_t dims : test_dims) {
        const auto raw = make_deterministic_embedding(dims, dims + 42);

        EmbeddingVector v32;
        VORTEX_CHECK(EmbeddingVector::from_fp32(raw, v32, /*id=*/dims * 10ull, /*ts=*/1000ull + dims).ok());
        VORTEX_CHECK(v32.dimensions() == dims);
        VORTEX_CHECK(v32.precision() == VectorPrecision::FP32);
        VORTEX_CHECK(v32.id() == dims * 10ull);
        VORTEX_CHECK(v32.timestamp() == 1000ull + dims);
        VORTEX_CHECK(v32.is_aligned(VECTOR_SIMD_ALIGNMENT));
        VORTEX_CHECK((v32.allocated_bytes() % VECTOR_SIMD_ALIGNMENT) == 0);
        VORTEX_CHECK(v32.byte_size() == static_cast<size_t>(dims) * sizeof(float));
        VORTEX_CHECK(v32.is_finite());

        // Verify tail padding beyond byte_size() is strictly zeroed for safe SIMD loads
        const auto* tail_bytes = static_cast<const uint8_t*>(v32.raw_data());
        for (size_t b = v32.byte_size(); b < v32.allocated_bytes(); ++b) {
            VORTEX_CHECK(tail_bytes[b] == 0u);
        }

        // Convert FP32 -> FP16: verify exact 50% logical RAM conservation
        EmbeddingVector v16;
        VORTEX_CHECK(v32.to_fp16(v16).ok());
        VORTEX_CHECK(v16.dimensions() == dims);
        VORTEX_CHECK(v16.precision() == VectorPrecision::FP16);
        VORTEX_CHECK(v16.id() == v32.id());
        VORTEX_CHECK(v16.timestamp() == v32.timestamp());
        VORTEX_CHECK(v16.is_aligned(VECTOR_SIMD_ALIGNMENT));
        VORTEX_CHECK(v16.byte_size() * 2 == v32.byte_size());
        VORTEX_CHECK((v16.allocated_bytes() % VECTOR_SIMD_ALIGNMENT) == 0);

        for (uint32_t i = 0; i < dims; ++i) {
            VORTEX_CHECK(approx_eq_f(v32[i], raw[i], 0.0f));
            VORTEX_CHECK(std::abs(v16[i] - v32[i]) <= 1e-3f);
        }

        // Subspan slicing (used by Day 17 Product Quantization)
        if (dims >= 16) {
            const VectorSpan sub = v16.view().subspan(4, 8);
            VORTEX_CHECK(sub.dimensions() == 8);
            VORTEX_CHECK(sub.precision() == VectorPrecision::FP16);
            for (size_t i = 0; i < 8; ++i) {
                VORTEX_CHECK(sub[i] == v16[4 + i]);
            }
        }
    }

    // Normalization (FP32 and FP16)
    std::vector<float> vals = {3.0f, 4.0f, 0.0f, 0.0f};
    EmbeddingVector vnorm;
    VORTEX_CHECK(EmbeddingVector::from_fp32(vals, vnorm).ok());
    VORTEX_CHECK(approx_eq_f(vnorm.l2_norm(), 5.0f, 1e-6f));
    VORTEX_CHECK(vnorm.normalize().ok());
    VORTEX_CHECK(approx_eq_f(vnorm.l2_norm(), 1.0f, 1e-6f));
    VORTEX_CHECK(approx_eq_f(vnorm[0], 0.6f, 1e-6f));
    VORTEX_CHECK(approx_eq_f(vnorm[1], 0.8f, 1e-6f));

    EmbeddingVector vnorm16;
    VORTEX_CHECK(EmbeddingVector::from_span(VectorSpan(vals), VectorPrecision::FP16, vnorm16).ok());
    VORTEX_CHECK(vnorm16.normalize().ok());
    VORTEX_CHECK(approx_eq_f(vnorm16.l2_norm(), 1.0f, 2e-3f));

    // Copy & Move semantics
    EmbeddingVector copy_vec(vnorm);
    VORTEX_CHECK(copy_vec.dimensions() == vnorm.dimensions());
    VORTEX_CHECK(copy_vec.raw_data() != vnorm.raw_data());
    VORTEX_CHECK(copy_vec.view().checksum() == vnorm.view().checksum());

    EmbeddingVector moved_vec(std::move(copy_vec));
    VORTEX_CHECK(copy_vec.empty());
    VORTEX_CHECK(moved_vec.dimensions() == 4);
    VORTEX_CHECK(moved_vec.is_aligned(64));

    // Error handling
    EmbeddingVector invalid_vec;
    VORTEX_CHECK(EmbeddingVector::create(0, VectorPrecision::FP32, invalid_vec).code() ==
                 StatusCode::InvalidArgument);
    VORTEX_CHECK(EmbeddingVector::create(MAX_VECTOR_DIMENSIONS + 1, VectorPrecision::FP32, invalid_vec).code() ==
                 StatusCode::InvalidArgument);

    EmbeddingVector zero_vec;
    VORTEX_CHECK(EmbeddingVector::create(8, VectorPrecision::FP32, zero_vec).ok());
    VORTEX_CHECK(zero_vec.normalize().code() == StatusCode::InvalidArgument);

    zero_vec.set(0, std::numeric_limits<float>::quiet_NaN());
    VORTEX_CHECK(!zero_vec.is_finite());
    VORTEX_CHECK(zero_vec.normalize().code() == StatusCode::InvalidArgument);

    std::cout << "  [PASS] test_vector_span_and_embedding_vector_alignment\n";
}

// ============================================================================
// Test 3: ArenaAllocator Zero-Copy Aligned Tensor Placement
// ============================================================================
void test_arena_allocator_vector_placement() {
    using namespace vortex;

    ArenaAllocator arena(64 * 1024);
    constexpr uint32_t kDims = 153;  // Deliberately non-multiple of 16 to test stride padding
    constexpr size_t kCount = 200;

    std::vector<VectorSpan> arena_views;
    arena_views.reserve(kCount);

    for (size_t i = 0; i < kCount; ++i) {
        const auto vals = make_deterministic_embedding(kDims, i + 777);
        const VectorPrecision target_prec =
            (i % 2 == 0) ? VectorPrecision::FP32 : VectorPrecision::FP16;

        VectorSpan placed;
        VORTEX_CHECK(EmbeddingVector::store_in_arena(
            arena, VectorSpan(vals), target_prec, placed).ok());
        VORTEX_CHECK(placed.dimensions() == kDims);
        VORTEX_CHECK(placed.precision() == target_prec);
        VORTEX_CHECK(placed.is_aligned(VECTOR_SIMD_ALIGNMENT));

        for (uint32_t d = 0; d < kDims; ++d) {
            const float tol = (target_prec == VectorPrecision::FP32) ? 0.0f : 1e-3f;
            VORTEX_CHECK(std::abs(placed[d] - vals[d]) <= tol);
        }
        arena_views.push_back(placed);
    }

    // Verify earlier arena views were never overwritten by later bump allocations
    const auto first_expected = make_deterministic_embedding(kDims, 777);
    for (uint32_t d = 0; d < kDims; ++d) {
        VORTEX_CHECK(arena_views[0][d] == first_expected[d]);
    }

    arena.reset();
    VORTEX_CHECK(arena.bytes_used() == 0);

    std::cout << "  [PASS] test_arena_allocator_vector_placement\n";
}

// ============================================================================
// Test 4: Binary Payload Codec + LSM MemTable / SSTable Integration
// ============================================================================
void test_binary_payload_and_lsm_integration() {
    using namespace vortex;

    const auto dir = fresh_test_dir("lsm_integration");
    const auto sst_path = dir / "vectors_L0.sst";

    constexpr uint32_t kDims = 384;
    const auto raw_fp32 = make_deterministic_embedding(kDims, 101);
    const auto raw_fp16 = make_deterministic_embedding(kDims, 202);

    EmbeddingVector v_fp32;
    VORTEX_CHECK(EmbeddingVector::from_fp32(raw_fp32, v_fp32, 1, 1000).ok());
    VORTEX_CHECK(v_fp32.normalize().ok());

    EmbeddingVector v_fp16;
    VORTEX_CHECK(EmbeddingVector::from_span(VectorSpan(raw_fp16), VectorPrecision::FP16, v_fp16, 2, 2000).ok());

    std::string enc_fp32;
    std::string enc_fp16;
    VORTEX_CHECK(encode_vector_payload(v_fp32.view(), enc_fp32, /*normalized_flag=*/true).ok());
    VORTEX_CHECK(encode_vector_payload(v_fp16.view(), enc_fp16, /*normalized_flag=*/false).ok());
    VORTEX_CHECK(enc_fp32.size() == VECTOR_RECORD_HEADER_SIZE + kDims * 4);
    VORTEX_CHECK(enc_fp16.size() == VECTOR_RECORD_HEADER_SIZE + kDims * 2);

    // Store directly inside VortexDB SkipListMemTable and flush into SSTable
    SkipListMemTable memtable;
    VORTEX_CHECK(memtable.put(1, 1000, enc_fp32, 1).ok());
    VORTEX_CHECK(memtable.put(2, 2000, enc_fp16, 2).ok());

    SSTableBuilder builder(sst_path);
    VORTEX_CHECK(builder.open().ok());
    VORTEX_CHECK(builder.write_from_memtable(memtable).ok());
    VORTEX_CHECK(builder.finish().ok());

    std::unique_ptr<SSTableReader> reader;
    VORTEX_CHECK(SSTableReader::open(sst_path, reader).ok());

    std::string stored_32;
    std::string stored_16;
    bool deleted = false;
    VORTEX_CHECK(reader->get(1, 1000, stored_32, &deleted).ok());
    VORTEX_CHECK(!deleted);
    VORTEX_CHECK(reader->get(2, 2000, stored_16, &deleted).ok());
    VORTEX_CHECK(!deleted);

    VectorRecordHeader hdr32{};
    VORTEX_CHECK(inspect_vector_payload(stored_32, hdr32, true).ok());
    VORTEX_CHECK(hdr32.precision == VectorPrecision::FP32);
    VORTEX_CHECK(hdr32.dimensions == kDims);
    VORTEX_CHECK(hdr32.is_normalized());

    EmbeddingVector dec32;
    EmbeddingVector dec16;
    VORTEX_CHECK(decode_vector_payload(stored_32, dec32, true, 1, 1000).ok());
    VORTEX_CHECK(decode_vector_payload(stored_16, dec16, true, 2, 2000).ok());
    VORTEX_CHECK(dec32.view().checksum() == v_fp32.view().checksum());
    VORTEX_CHECK(dec16.view().checksum() == v_fp16.view().checksum());

    // Corruption checks
    std::string bitflipped = stored_16;
    bitflipped[VECTOR_RECORD_HEADER_SIZE + 5] ^= static_cast<char>(0x20);
    EmbeddingVector bad_out;
    VORTEX_CHECK(decode_vector_payload(bitflipped, bad_out, true).code() == StatusCode::Corruption);

    std::string truncated = stored_32.substr(0, stored_32.size() - 4);
    VORTEX_CHECK(decode_vector_payload(truncated, bad_out, true).code() == StatusCode::Corruption);

    std::string bad_magic = stored_32;
    bad_magic[0] = 'X';
    VORTEX_CHECK(inspect_vector_payload(bad_magic, hdr32, true).code() == StatusCode::Corruption);

    reader.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::cout << "  [PASS] test_binary_payload_and_lsm_integration\n";
}

// ============================================================================
// Test 5: VectorTable, 50% FP16 RAM Conservation & Zero-Copy MMapVectorTable
// ============================================================================
void test_vector_table_fp16_ram_savings_and_mmap_persistence() {
    using namespace vortex;

    const auto dir = fresh_test_dir("table_mmap");
    const auto fp32_path = dir / "embeddings_fp32.vtxvec";
    const auto fp16_path = dir / "embeddings_fp16.vtxvec";
    const auto empty_path = dir / "embeddings_empty.vtxvec";

    constexpr uint32_t kDims = 768;
    constexpr size_t kVectors = 512;

    VectorTable fp32_table;
    VORTEX_CHECK(VectorTable::create(kDims, VectorPrecision::FP32, fp32_table, 32).ok());

    for (size_t i = 0; i < kVectors; ++i) {
        const auto emb = make_deterministic_embedding(kDims, i + 5000);
        size_t slot = 999999;
        VORTEX_CHECK(fp32_table.append(10000ull + i, VectorSpan(emb), 1700000000ull + i, &slot).ok());
        VORTEX_CHECK(slot == i);
    }

    // Duplicate ID and dimension mismatch enforcement
    const auto dup_emb = make_deterministic_embedding(kDims, 1);
    VORTEX_CHECK(fp32_table.append(10000ull, VectorSpan(dup_emb)).code() == StatusCode::AlreadyExists);
    const auto wrong_dim = make_deterministic_embedding(128, 1);
    VORTEX_CHECK(fp32_table.append(999999ull, VectorSpan(wrong_dim)).code() == StatusCode::InvalidArgument);

    // In-place update verification
    const auto updated_emb = make_deterministic_embedding(kDims, 99999);
    VORTEX_CHECK(fp32_table.update(10005ull, VectorSpan(updated_emb), 1800000005ull).ok());
    VORTEX_CHECK(fp32_table.update(7777777ull, VectorSpan(updated_emb)).code() == StatusCode::NotFound);

    // Every dense row must be 64-byte SIMD-aligned
    for (size_t i = 0; i < kVectors; ++i) {
        VORTEX_CHECK(fp32_table.get_by_slot(i).is_aligned(VECTOR_SIMD_ALIGNMENT));
    }

    // Convert FP32 VectorTable -> FP16 VectorTable and prove exact 50% RAM savings
    VectorTable fp16_table;
    VORTEX_CHECK(fp32_table.convert_precision(VectorPrecision::FP16, fp16_table).ok());

    const VectorStorageStats st32 = fp32_table.stats();
    const VectorStorageStats st16 = fp16_table.stats();
    VORTEX_CHECK(st32.vector_count == kVectors);
    VORTEX_CHECK(st16.vector_count == kVectors);
    VORTEX_CHECK(st16.total_payload_bytes * 2 == st32.total_payload_bytes);
    VORTEX_CHECK(st16.row_stride_bytes * 2 == st32.row_stride_bytes);
    VORTEX_CHECK(std::abs(st16.ram_savings_ratio - 0.5) < 1e-12);

    // Verify element accuracy across entire FP16 converted table
    for (size_t i = 0; i < kVectors; ++i) {
        const VectorSpan v32 = fp32_table.get_by_slot(i);
        const VectorSpan v16 = fp16_table.get_by_slot(i);
        VORTEX_CHECK(v16.is_aligned(VECTOR_SIMD_ALIGNMENT));
        for (uint32_t d = 0; d < kDims; ++d) {
            VORTEX_CHECK(std::abs(v16[d] - v32[d]) <= 1e-3f);
        }
    }

    // Persist both tables and open zero-copy via MMapVectorTable
    VORTEX_CHECK(fp32_table.save(fp32_path).ok());
    VORTEX_CHECK(fp16_table.save(fp16_path).ok());

    MMapVectorTable mmap16;
    VORTEX_CHECK(mmap16.open(fp16_path, /*verify_checksum=*/true, MMapAdvice::Sequential).ok());
    VORTEX_CHECK(mmap16.is_open());
    VORTEX_CHECK(mmap16.count() == kVectors);
    VORTEX_CHECK(mmap16.dimensions() == kDims);
    VORTEX_CHECK(mmap16.precision() == VectorPrecision::FP16);

    for (size_t i = 0; i < kVectors; ++i) {
        const VectorSpan mapped_v = mmap16.get_by_slot(i);
        const VectorSpan orig_v = fp16_table.get_by_slot(i);
        // Zero-copy mmap view MUST be 64-byte SIMD-aligned right inside OS page cache!
        VORTEX_CHECK(mapped_v.is_aligned(VECTOR_SIMD_ALIGNMENT));
        VORTEX_CHECK(mapped_v.checksum() == orig_v.checksum());
        VORTEX_CHECK(mmap16.id_at(i) == fp16_table.id_at(i));
        VORTEX_CHECK(mmap16.timestamp_at(i) == fp16_table.timestamp_at(i));
    }

    VectorSpan by_id;
    VORTEX_CHECK(mmap16.get(10005ull, by_id).ok());
    VORTEX_CHECK(by_id.checksum() == fp16_table.get_by_slot(5).checksum());
    VORTEX_CHECK(mmap16.get(8888888ull, by_id).code() == StatusCode::NotFound);

    // Load back into mutable VectorTable
    VectorTable reloaded;
    VORTEX_CHECK(mmap16.load_to_memory(reloaded).ok());
    VORTEX_CHECK(reloaded.count() == kVectors);
    VORTEX_CHECK(reloaded.get_by_slot(5).checksum() == fp16_table.get_by_slot(5).checksum());

    // Move semantics on MMapVectorTable
    MMapVectorTable moved_mmap(std::move(mmap16));
    VORTEX_CHECK(!mmap16.is_open());
    VORTEX_CHECK(mmap16.count() == 0);
    VORTEX_CHECK(moved_mmap.is_open());
    VORTEX_CHECK(moved_mmap.count() == kVectors);
    moved_mmap.close();

    // Empty table persistence & open
    VectorTable empty_tbl;
    VORTEX_CHECK(VectorTable::create(64, VectorPrecision::FP16, empty_tbl).ok());
    VORTEX_CHECK(empty_tbl.save(empty_path).ok());
    MMapVectorTable mmap_empty;
    VORTEX_CHECK(mmap_empty.open(empty_path, true).ok());
    VORTEX_CHECK(mmap_empty.count() == 0);
    VORTEX_CHECK(mmap_empty.dimensions() == 64);
    VORTEX_CHECK(mmap_empty.get_by_slot(0).empty());
    mmap_empty.close();

    // Disk bitflip corruption detection on MMapVectorTable
    {
        std::fstream fs(fp16_path, std::ios::in | std::ios::out | std::ios::binary);
        VORTEX_CHECK(fs.is_open());
        fs.seekg(128);
        char b = 0;
        fs.read(&b, 1);
        b ^= static_cast<char>(0x40);
        fs.seekp(128);
        fs.write(&b, 1);
        fs.flush();
    }
    MMapVectorTable corrupt_mmap;
    VORTEX_CHECK(corrupt_mmap.open(fp16_path, /*verify_checksum=*/true).code() == StatusCode::Corruption);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::cout << "  [PASS] test_vector_table_fp16_ram_savings_and_mmap_persistence\n";
}

// ============================================================================
// Test 6: High-Dimensional FP16 Quantization Throughput Benchmark
// ============================================================================
void test_high_dimensional_fp16_conversion_throughput() {
    using namespace vortex;

    constexpr uint32_t kDims = 384;
    constexpr size_t kVectors = 10000;  // 3.84M floats (~15.36 MB FP32 -> 7.68 MB FP16)
    constexpr size_t kTotalElements = static_cast<size_t>(kDims) * kVectors;

    std::vector<float> fp32_src(kTotalElements);
    for (size_t i = 0; i < kTotalElements; ++i) {
        // Synthetic smooth embedding values in [-1.0, 1.0]
        fp32_src[i] = static_cast<float>(static_cast<int>(i % 2001) - 1000) * 0.001f;
    }
    std::vector<Float16> fp16_dst(kTotalElements);
    std::vector<float> fp32_back(kTotalElements);

    const auto t0 = std::chrono::steady_clock::now();
    convert_fp32_to_fp16(fp32_src, fp16_dst);
    const auto t1 = std::chrono::steady_clock::now();
    convert_fp16_to_fp32(fp16_dst, fp32_back);
    const auto t2 = std::chrono::steady_clock::now();

    float max_err = 0.0f;
    for (size_t i = 0; i < kTotalElements; ++i) {
        const float err = std::abs(fp32_back[i] - fp32_src[i]);
        if (err > max_err) {
            max_err = err;
        }
    }
    VORTEX_CHECK(max_err <= 1e-3f);

    const double encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::cout << "  [PASS] test_high_dimensional_fp16_conversion_throughput ("
              << kVectors << "x" << kDims << " = " << kTotalElements << " floats; "
              << std::fixed << std::setprecision(2)
              << "FP32->FP16=" << encode_ms << "ms, FP16->FP32=" << decode_ms
              << "ms, max_err=" << std::setprecision(6) << max_err << ")\n";
}

} // namespace

int main() {
    std::cout << "=== VortexDB Day 15: Vector Embedding Storage Format Tests ===\n";
    test_fp16_exhaustive_roundtrip_and_ieee754_edges();
    test_vector_span_and_embedding_vector_alignment();
    test_arena_allocator_vector_placement();
    test_binary_payload_and_lsm_integration();
    test_vector_table_fp16_ram_savings_and_mmap_persistence();
    test_high_dimensional_fp16_conversion_throughput();
    std::cout << "=== All Day 15 Vector Storage Tests PASSED! ===\n";
    return 0;
}
