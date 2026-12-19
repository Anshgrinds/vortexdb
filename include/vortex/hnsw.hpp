#pragma once

#include "crc32c.hpp"
#include "simd_distance.hpp"
#include "types.hpp"
#include "vector_storage.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace vortex {

// ============================================================================
// HNSW (Hierarchical Navigable Small World) Graph Constants (Day 19)
// ============================================================================

/// Binary file magic for persisted HNSW graph indices ("VTXHNSW1").
inline constexpr uint64_t HNSW_INDEX_MAGIC = 0x3157534E48585456ull;
inline constexpr uint32_t HNSW_FORMAT_VERSION = 1u;

/// Hard upper bound on probabilistic layer height to prevent pathological memory usage.
inline constexpr int32_t HNSW_MAX_LEVEL_CAP = 32;

/// Sentinel internal node identifier indicating an uninitialized / invalid node.
inline constexpr uint32_t HNSW_INVALID_NODE = (std::numeric_limits<uint32_t>::max)();

// ============================================================================
// HNSW Configuration, Search Parameters & Small-World Graph Telemetry
// ============================================================================

/**
 * @brief Configuration for VortexDB's Hierarchical Navigable Small World (HNSW) graph.
 *
 * Implements Malkov & Yashunin (2018) multi-layer proximity graph construction:
 * - Exponentially decaying probabilistic layer assignment: l = floor(-ln(U) * m_L),
 *   where m_L = 1 / ln(max_m) by default.
 * - Separate bi-directional degree budgets: `max_m` on upper layers (l >= 1) and
 *   `max_m0` (default `2 * max_m`) on dense base layer 0.
 * - Relative Neighborhood Graph (RNG) diversity heuristic (`SELECT-NEIGHBORS-HEURISTIC`)
 *   preserving angular diversity and small-world clustering across clustered manifolds.
 */
struct HnswConfig {
    uint32_t dimensions = 0;
    uint32_t max_m = 16;                    ///< Max links per node on layers >= 1 (M in paper).
    uint32_t max_m0 = 0;                    ///< Max links per node on layer 0 (0 => 2 * max_m).
    uint32_t ef_construction = 200;         ///< Dynamic candidate beam width during insertion.
    uint32_t default_ef_search = 64;        ///< Default dynamic candidate beam width during search.
    MetricType metric = MetricType::L2Distance;
    /// Internal vector storage precision (FP32 or FP16 for 50% RAM reduction via F16C SIMD).
    VectorPrecision storage_precision = VectorPrecision::FP32;
    /// Enable RNG diversity edge heuristic (Algorithm 4) vs simple closest-M (Algorithm 3).
    bool use_heuristic = true;
    /// Optional Algorithm 4 candidate extension (evaluates 1-hop neighbors for sparse/clustered data).
    bool extend_candidates = false;
    /// Optional Algorithm 4 pruned-edge backfill to preserve degree & avoid isolated pockets.
    bool keep_pruned_connections = true;
    /// Level multiplier m_L (0.0 => canonical 1.0 / ln(max_m)).
    double level_multiplier = 0.0;
    /// Deterministic SplitMix64 seed for reproducible probabilistic layer assignment.
    uint64_t seed = 0x564F525445584853ull;  ///< "VORTEXHS".
    SimdBackend simd_backend = SimdBackend::Auto;
};

/**
 * @brief Per-query search tuning parameters for HnswIndex::search().
 */
struct HnswSearchParams {
    /// Dynamic beam width on layer 0 (0 => config().default_ef_search; clamped to >= k).
    uint32_t ef_search = 0;
    /// Optional SIMD backend override (Auto => inherit index config backend).
    SimdBackend simd_backend = SimdBackend::Auto;
    /// When true, include soft-deleted nodes in returned results (default false).
    bool include_deleted = false;
};

/**
 * @brief Per-query graph traversal telemetry.
 */
struct HnswSearchTrace {
    int32_t entry_level = -1;
    uint32_t hops_upper_layers = 0;
    uint32_t hops_layer0 = 0;
    size_t nodes_visited = 0;
    size_t distance_computations = 0;
    double search_time_us = 0.0;
};

/**
 * @brief Structural topology & small-world network telemetry for HnswIndex.
 *
 * Measures hierarchical layer distribution, per-layer degree statistics,
 * Watts-Strogatz local clustering coefficient on layer 0, sampled BFS shortest
 * path length (small-world logarithmic diameter), reachability from the entry
 * point, and strict degree / deduplication invariants.
 */
struct HnswGraphMetrics {
    size_t total_nodes = 0;
    size_t active_nodes = 0;
    size_t deleted_nodes = 0;
    int32_t max_level = -1;
    uint32_t entry_point = HNSW_INVALID_NODE;
    std::vector<size_t> nodes_per_level;
    std::vector<double> avg_degree_per_level;
    std::vector<size_t> max_degree_per_level;
    /// Mean local clustering coefficient on layer 0 in [0.0, 1.0].
    double layer0_clustering_coefficient = 0.0;
    /// Sampled average BFS shortest-path hop count across layer 0.
    double avg_shortest_path_length = 0.0;
    /// Number of nodes unreachable from `entry_point` via layer-0 directed traversal.
    size_t unreachable_from_entry_point = 0;
    /// True iff all degree caps, bounds, non-self-loop, and unique-neighbor invariants hold.
    bool degree_invariants_valid = true;
    size_t vector_storage_bytes = 0;
    size_t graph_links_bytes = 0;
    size_t total_memory_bytes = 0;
};

// ============================================================================
// HnswIndex — Multi-Layer Hierarchical Navigable Small World Graph (v1)
// ============================================================================

/**
 * @brief Production multi-layer HNSW proximity graph index in modern C++20.
 *
 * Key engineering characteristics:
 * - Cache-friendly flat contiguous Layer-0 adjacency array (`max_m0` slots/node)
 *   minimizing pointer chasing on the hot search layer.
 * - Sparse upper-layer adjacency allocated exclusively for promoted nodes (`level >= 1`).
 * - Backed by VortexDB's 64-byte SIMD-aligned `VectorTable` (FP32 or FP16) and
 *   runtime-dispatched AVX2+FMA / F16C / SSE2 / ARM64 NEON distance kernels.
 * - Thread-safe concurrent `search()` via a pooled, generation-stamped `VisitedList`
 *   (O(1) reset, zero per-query heap allocations after warmup).
 * - Soft-deletion (`mark_deleted` / `unmark_deleted`) and geometric re-insertion `update()`
 *   that preserve graph navigability across deleted bridges.
 * - Atomic, endian-safe, CRC32-C checksummed `.vtxhnsw` persistence.
 *
 * Note: In returned `VectorSearchResult`, `slot` holds the internal HNSW node ID.
 */
class HnswIndex {
public:
    HnswIndex() noexcept;
    ~HnswIndex() noexcept;

    HnswIndex(const HnswIndex&) = delete;
    HnswIndex& operator=(const HnswIndex&) = delete;

    HnswIndex(HnswIndex&& other) noexcept;
    HnswIndex& operator=(HnswIndex&& other) noexcept;

    /// Validate configuration and initialize an empty HNSW graph index.
    [[nodiscard]] static Status create(
        const HnswConfig& config,
        HnswIndex& out,
        size_t reserve_capacity = 0);

    /// Build an HNSW index directly from all rows of an in-memory VectorTable.
    [[nodiscard]] static Status build_from(
        const VectorTable& table,
        const HnswConfig& config,
        HnswIndex& out);

    /// Build an HNSW index directly from all rows of a zero-copy MMapVectorTable.
    [[nodiscard]] static Status build_from(
        const MMapVectorTable& table,
        const HnswConfig& config,
        HnswIndex& out);

    /// Pre-allocate contiguous vector & Layer-0 adjacency capacity.
    [[nodiscard]] Status reserve(size_t new_capacity);

    /// Insert a single vector with probabilistic layer assignment and heuristic edge linking.
    [[nodiscard]] Status insert(
        VectorId id,
        VectorSpan vec,
        Timestamp timestamp = 0,
        uint32_t* out_internal_id = nullptr);

    /// Batch-insert all rows from an in-memory VectorTable.
    [[nodiscard]] Status insert_batch(const VectorTable& table);

    /// Batch-insert all rows from a zero-copy MMapVectorTable.
    [[nodiscard]] Status insert_batch(const MMapVectorTable& table);

    /// Soft-delete a vector by external VectorId (retains node as traversal bridge).
    [[nodiscard]] Status mark_deleted(VectorId id);

    /// Restore a previously soft-deleted vector by external VectorId.
    [[nodiscard]] Status unmark_deleted(VectorId id);

    /// Update an existing VectorId by soft-deleting its previous node and inserting
    /// a freshly linked node at its new geometric neighborhood.
    [[nodiscard]] Status update(
        VectorId id,
        VectorSpan vec,
        Timestamp timestamp = 0,
        uint32_t* out_internal_id = nullptr);

    /// Multi-layer greedy descent + layer-0 ef-beam top-k nearest neighbor search.
    /// Thread-safe for concurrent readers when no writer is mutating the graph.
    [[nodiscard]] Status search(
        VectorSpan query,
        size_t k,
        std::vector<VectorSearchResult>& out_results,
        const HnswSearchParams& params = {},
        HnswSearchTrace* out_trace = nullptr) const;

    // -- Graph Introspection & Small-World Diagnostics --

    [[nodiscard]] bool contains(VectorId id) const noexcept;
    [[nodiscard]] bool is_deleted(VectorId id) const noexcept;
    [[nodiscard]] bool is_node_deleted(uint32_t internal_id) const noexcept;
    [[nodiscard]] Status find_internal_id(VectorId id, uint32_t& out_internal_id) const noexcept;
    [[nodiscard]] Status get_vector(VectorId id, VectorSpan& out) const noexcept;
    [[nodiscard]] VectorSpan get_vector_by_node(uint32_t internal_id) const noexcept;
    [[nodiscard]] VectorId id_of_node(uint32_t internal_id) const noexcept;
    [[nodiscard]] Timestamp timestamp_of_node(uint32_t internal_id) const noexcept;

    [[nodiscard]] int32_t node_level(uint32_t internal_id) const noexcept;
    [[nodiscard]] Status node_level_by_id(VectorId id, int32_t& out_level) const noexcept;

    /// Direct read-only view of neighbor internal node IDs at `level` for `internal_id`.
    [[nodiscard]] std::span<const uint32_t> neighbors(
        uint32_t internal_id,
        int32_t level) const noexcept;

    [[nodiscard]] const HnswConfig& config() const noexcept { return config_; }
    [[nodiscard]] uint32_t dimensions() const noexcept { return config_.dimensions; }
    [[nodiscard]] uint32_t max_m() const noexcept { return max_m_; }
    [[nodiscard]] uint32_t max_m0() const noexcept { return max_m0_; }
    [[nodiscard]] double level_multiplier() const noexcept { return level_multiplier_; }
    [[nodiscard]] size_t total_nodes() const noexcept { return node_levels_.size(); }
    [[nodiscard]] size_t active_count() const noexcept { return node_levels_.size() - deleted_count_; }
    [[nodiscard]] size_t deleted_count() const noexcept { return deleted_count_; }
    [[nodiscard]] bool empty() const noexcept { return active_count() == 0; }
    [[nodiscard]] int32_t max_level() const noexcept { return max_level_; }
    [[nodiscard]] uint32_t entry_point() const noexcept { return entry_point_; }

    /// Compute full topology, degree invariants, Watts-Strogatz clustering coefficient,
    /// sampled BFS shortest-path length, and memory footprint telemetry.
    [[nodiscard]] HnswGraphMetrics compute_graph_metrics(size_t bfs_samples = 64) const;

    /// Atomically persist HNSW config, vectors, levels, deleted flags, and adjacency (.vtxhnsw).
    [[nodiscard]] Status save(const std::filesystem::path& path) const;

    /// Load and CRC32-C verify a persisted .vtxhnsw graph file.
    [[nodiscard]] static Status load(
        const std::filesystem::path& path,
        HnswIndex& out,
        bool verify_checksum = true);

private:
    friend class HnswBeamSearcher;

    struct UpperLinks {
        std::vector<uint32_t> links;   ///< Flattened [level * max_m_] neighbor IDs.
        std::vector<uint16_t> counts;  ///< Per-upper-layer neighbor counts [level].
    };

    struct Candidate {
        float distance = 0.0f;
        uint32_t node = 0;
    };

    class VisitedListPool;

    static Status validate_config(const HnswConfig& config);
    int32_t sample_random_level() noexcept;

    float eval_internal_distance(
        VectorSpan query,
        uint32_t node_id,
        SimdBackend resolved) const noexcept;

    float eval_node_distance(
        uint32_t node_a,
        uint32_t node_b,
        SimdBackend resolved) const noexcept;

    uint32_t* mutable_neighbor_ptr(uint32_t node_id, int32_t level) noexcept;
    uint16_t& mutable_neighbor_count(uint32_t node_id, int32_t level) noexcept;

    /// Greedy 1-beam descent from `start_level` down to `stop_level + 1`.
    uint32_t greedy_descent(
        VectorSpan query,
        uint32_t start_node,
        int32_t start_level,
        int32_t stop_level,
        SimdBackend resolved,
        float& in_out_dist,
        HnswSearchTrace* trace = nullptr) const noexcept;

    /// Dynamic ef-beam layer search (Algorithm 2: SEARCH-LAYER).
    void search_layer(
        VectorSpan query,
        uint32_t entry_node,
        float entry_dist,
        uint32_t ef,
        int32_t level,
        bool filter_deleted,
        SimdBackend resolved,
        std::vector<Candidate>& out_candidates,
        HnswSearchTrace* trace = nullptr) const;

    /// Select up to `max_links` neighbors via Algorithm 3 (Simple) or Algorithm 4 (Heuristic).
    void select_neighbors(
        uint32_t owner_node,
        std::vector<Candidate>& candidates,
        uint32_t max_links,
        int32_t level,
        bool allow_extend,
        SimdBackend resolved,
        std::vector<uint32_t>& out_selected) const;

    /// Connect newly inserted node at `level` bidirectionally with heuristic shrink.
    void connect_node_at_level(
        uint32_t new_node,
        std::vector<Candidate>& layer_candidates,
        int32_t level,
        SimdBackend resolved);

    /// Internal insertion engine used by both insert() and update().
    Status insert_internal(
        VectorId external_id,
        VectorSpan vec,
        Timestamp timestamp,
        uint32_t& out_internal_id);

    HnswConfig config_{};
    uint32_t max_m_ = 16;
    uint32_t max_m0_ = 32;
    double level_multiplier_ = 0.0;
    uint64_t rng_state_ = 0;

    /// Dense 64-byte aligned vector storage indexed by internal_id [0, total_nodes).
    VectorTable vectors_;
    std::vector<VectorId> node_ids_;
    std::vector<Timestamp> node_timestamps_;
    std::vector<uint8_t> deleted_;
    std::vector<uint16_t> node_levels_;

    /// Flat cache-aligned Layer-0 adjacency: slot `u * max_m0_ + j`.
    std::vector<uint32_t> level0_links_;
    std::vector<uint16_t> level0_counts_;
    /// Sparse upper-layer adjacency for promoted nodes (empty when node_levels_[u] == 0).
    std::vector<UpperLinks> upper_links_;

    /// Active/latest external VectorId -> internal_id mapping.
    std::unordered_map<VectorId, uint32_t> id_to_node_;

    uint32_t entry_point_ = HNSW_INVALID_NODE;
    int32_t max_level_ = -1;
    size_t deleted_count_ = 0;

    /// Thread-safe pool of generation-stamped visited bitmaps for O(1)-reset concurrent search.
    mutable std::unique_ptr<VisitedListPool> visited_pool_;
};

} // namespace vortex
