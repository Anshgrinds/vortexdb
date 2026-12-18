#include "vortex/hnsw.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <utility>

namespace vortex {

namespace {

// ============================================================================
// Portable Little-Endian Serialization & Math Helpers
// ============================================================================

inline void put_u16_le(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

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

inline uint16_t get_u16_le(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(src[0]) |
        (static_cast<uint16_t>(src[1]) << 8));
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

inline double get_f64_le(const uint8_t* src) noexcept {
    return std::bit_cast<double>(get_u64_le(src));
}

inline void append_u8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

inline void append_u16(std::vector<uint8_t>& buf, uint16_t v) {
    uint8_t tmp[2];
    put_u16_le(tmp, v);
    buf.insert(buf.end(), tmp, tmp + 2);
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
    append_u32(buf, std::bit_cast<uint32_t>(v));
}

inline void append_f64(std::vector<uint8_t>& buf, double v) {
    append_u64(buf, std::bit_cast<uint64_t>(v));
}

inline bool is_valid_metric(MetricType metric) noexcept {
    return metric == MetricType::L2Distance ||
           metric == MetricType::CosineSimilarity ||
           metric == MetricType::DotProduct;
}

inline bool is_valid_precision(VectorPrecision p) noexcept {
    return p == VectorPrecision::FP32 || p == VectorPrecision::FP16;
}

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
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
            return Status::IOError("Failed while writing HNSW index file: " + tmp_path.string());
        }
    }

    if (std::filesystem::exists(path, ec)) {
        std::filesystem::remove(path, ec);
    }
    ec.clear();
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return Status::IOError("Failed to atomically rename HNSW index file: " + path.string());
    }
    return Status::OK();
}

Status read_entire_file(const std::filesystem::path& path, std::vector<uint8_t>& out_bytes) {
    out_bytes.clear();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return Status::NotFound("HNSW index file not found: " + path.string());
    }
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::IOError("Failed to query HNSW file size: " + ec.message());
    }
    out_bytes.resize(static_cast<size_t>(sz));
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::IOError("Failed to open HNSW file for reading: " + path.string());
    }
    if (!out_bytes.empty()) {
        ifs.read(reinterpret_cast<char*>(out_bytes.data()),
                 static_cast<std::streamsize>(out_bytes.size()));
        if (!ifs.good()) {
            return Status::IOError("Failed to read complete HNSW file: " + path.string());
        }
    }
    return Status::OK();
}

} // namespace

// ============================================================================
// Generation-Stamped VisitedListPool (Thread-Safe Concurrent Reader Pool)
// ============================================================================

class HnswIndex::VisitedListPool {
public:
    struct VisitedList {
        std::vector<uint32_t> marks;
        uint32_t generation = 0;

        void reset(size_t required_nodes) {
            if (marks.size() < required_nodes) {
                marks.resize(required_nodes, 0u);
            }
            ++generation;
            if (generation == 0u) {
                std::fill(marks.begin(), marks.end(), 0u);
                generation = 1u;
            }
        }

        [[nodiscard]] bool is_visited(uint32_t node) const noexcept {
            return marks[node] == generation;
        }

        void mark(uint32_t node) noexcept {
            marks[node] = generation;
        }
    };

    class Guard {
    public:
        Guard(VisitedListPool& pool, std::unique_ptr<VisitedList> list) noexcept
            : pool_(&pool), list_(std::move(list)) {}

        ~Guard() noexcept {
            if (pool_ != nullptr && list_ != nullptr) {
                pool_->release(std::move(list_));
            }
        }

        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;

        [[nodiscard]] bool is_visited(uint32_t node) const noexcept {
            return list_->is_visited(node);
        }

        void mark(uint32_t node) noexcept {
            list_->mark(node);
        }

    private:
        VisitedListPool* pool_;
        std::unique_ptr<VisitedList> list_;
    };

    Guard acquire(size_t required_nodes) {
        std::unique_ptr<VisitedList> list;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!pool_.empty()) {
                list = std::move(pool_.back());
                pool_.pop_back();
            }
        }
        if (!list) {
            list = std::make_unique<VisitedList>();
        }
        list->reset(required_nodes);
        return Guard(*this, std::move(list));
    }

    void release(std::unique_ptr<VisitedList> list) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        pool_.push_back(std::move(list));
    }

private:
    std::mutex mutex_;
    std::vector<std::unique_ptr<VisitedList>> pool_;
};

// ============================================================================
// HnswIndex Constructors / Lifecycle
// ============================================================================

HnswIndex::HnswIndex() noexcept = default;
HnswIndex::~HnswIndex() noexcept = default;
HnswIndex::HnswIndex(HnswIndex&& other) noexcept = default;
HnswIndex& HnswIndex::operator=(HnswIndex&& other) noexcept = default;

Status HnswIndex::validate_config(const HnswConfig& config) {
    if (config.dimensions == 0 || config.dimensions > MAX_VECTOR_DIMENSIONS) {
        return Status::InvalidArgument("HnswIndex dimensions out of range");
    }
    if (config.max_m < 2u || config.max_m > 512u) {
        return Status::InvalidArgument("HnswIndex max_m must be in [2, 512]");
    }
    const uint32_t effective_m0 = (config.max_m0 == 0u) ? (config.max_m * 2u) : config.max_m0;
    if (effective_m0 < config.max_m || effective_m0 > 2048u) {
        return Status::InvalidArgument("HnswIndex max_m0 must be in [max_m, 2048]");
    }
    if (config.ef_construction == 0u) {
        return Status::InvalidArgument("HnswIndex ef_construction must be >= 1");
    }
    if (config.default_ef_search == 0u) {
        return Status::InvalidArgument("HnswIndex default_ef_search must be >= 1");
    }
    if (!is_valid_metric(config.metric)) {
        return Status::InvalidArgument("HnswIndex invalid MetricType");
    }
    if (!is_valid_precision(config.storage_precision)) {
        return Status::InvalidArgument("HnswIndex invalid storage_precision");
    }
    if (!std::isfinite(config.level_multiplier) || config.level_multiplier < 0.0) {
        return Status::InvalidArgument("HnswIndex level_multiplier must be finite and >= 0");
    }
    return Status::OK();
}

Status HnswIndex::create(
    const HnswConfig& config,
    HnswIndex& out,
    size_t reserve_capacity) {
    Status s = validate_config(config);
    if (!s.ok()) return s;

    HnswIndex idx;
    idx.config_ = config;
    idx.max_m_ = config.max_m;
    idx.max_m0_ = (config.max_m0 == 0u) ? (config.max_m * 2u) : config.max_m0;
    idx.level_multiplier_ = (config.level_multiplier > 0.0)
        ? config.level_multiplier
        : (1.0 / std::log(static_cast<double>(config.max_m)));
    idx.rng_state_ = config.seed;
    idx.entry_point_ = HNSW_INVALID_NODE;
    idx.max_level_ = -1;
    idx.deleted_count_ = 0;
    idx.visited_pool_ = std::make_unique<VisitedListPool>();

    s = VectorTable::create(
        config.dimensions, config.storage_precision, idx.vectors_, reserve_capacity);
    if (!s.ok()) return s;

    if (reserve_capacity > 0) {
        s = idx.reserve(reserve_capacity);
        if (!s.ok()) return s;
    }

    out = std::move(idx);
    return Status::OK();
}

Status HnswIndex::build_from(
    const VectorTable& table,
    const HnswConfig& config,
    HnswIndex& out) {
    if (table.dimensions() != config.dimensions) {
        return Status::InvalidArgument("VectorTable dimensions mismatch with HnswConfig");
    }
    HnswIndex idx;
    Status s = create(config, idx, table.count());
    if (!s.ok()) return s;
    s = idx.insert_batch(table);
    if (!s.ok()) return s;
    out = std::move(idx);
    return Status::OK();
}

Status HnswIndex::build_from(
    const MMapVectorTable& table,
    const HnswConfig& config,
    HnswIndex& out) {
    if (table.dimensions() != config.dimensions) {
        return Status::InvalidArgument("MMapVectorTable dimensions mismatch with HnswConfig");
    }
    HnswIndex idx;
    Status s = create(config, idx, table.count());
    if (!s.ok()) return s;
    s = idx.insert_batch(table);
    if (!s.ok()) return s;
    out = std::move(idx);
    return Status::OK();
}

Status HnswIndex::reserve(size_t new_capacity) {
    if (config_.dimensions == 0) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    Status s = vectors_.reserve(new_capacity);
    if (!s.ok()) return s;
    node_ids_.reserve(new_capacity);
    node_timestamps_.reserve(new_capacity);
    deleted_.reserve(new_capacity);
    node_levels_.reserve(new_capacity);
    level0_counts_.reserve(new_capacity);
    level0_links_.reserve(new_capacity * static_cast<size_t>(max_m0_));
    upper_links_.reserve(new_capacity);
    id_to_node_.reserve(new_capacity);
    return Status::OK();
}

// ============================================================================
// Core Graph Primitives: Level Sampling, Distances, Descent & Layer Search
// ============================================================================

int32_t HnswIndex::sample_random_level() noexcept {
    // Draw uniform double strictly inside (0.0, 1.0) so -std::log(u) is always finite >= 0.
    const uint64_t r = splitmix64_next(rng_state_);
    const double u = (static_cast<double>(r >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    const double raw = -std::log(u) * level_multiplier_;
    if (raw <= 0.0) {
        return 0;
    }
    const int32_t lvl = static_cast<int32_t>(std::floor(raw));
    return (lvl > HNSW_MAX_LEVEL_CAP) ? HNSW_MAX_LEVEL_CAP : lvl;
}

float HnswIndex::eval_internal_distance(
    VectorSpan query,
    uint32_t node_id,
    SimdBackend resolved) const noexcept {
    const VectorSpan target = vectors_.get_by_slot(static_cast<size_t>(node_id));
    switch (config_.metric) {
        case MetricType::L2Distance:
            return (std::max)(0.0f, l2_squared_distance(query, target, resolved));
        case MetricType::CosineSimilarity:
            return cosine_distance(query, target, resolved);
        case MetricType::DotProduct:
            return inner_product_distance(query, target, resolved);
        default:
            return (std::max)(0.0f, l2_squared_distance(query, target, resolved));
    }
}

float HnswIndex::eval_node_distance(
    uint32_t node_a,
    uint32_t node_b,
    SimdBackend resolved) const noexcept {
    return eval_internal_distance(
        vectors_.get_by_slot(static_cast<size_t>(node_a)), node_b, resolved);
}

uint32_t* HnswIndex::mutable_neighbor_ptr(uint32_t node_id, int32_t level) noexcept {
    if (level == 0) {
        return level0_links_.data() + static_cast<size_t>(node_id) * static_cast<size_t>(max_m0_);
    }
    return upper_links_[node_id].links.data() +
           static_cast<size_t>(level - 1) * static_cast<size_t>(max_m_);
}

uint16_t& HnswIndex::mutable_neighbor_count(uint32_t node_id, int32_t level) noexcept {
    if (level == 0) {
        return level0_counts_[node_id];
    }
    return upper_links_[node_id].counts[static_cast<size_t>(level - 1)];
}

std::span<const uint32_t> HnswIndex::neighbors(
    uint32_t internal_id,
    int32_t level) const noexcept {
    if (internal_id >= node_levels_.size() || level < 0 ||
        level > static_cast<int32_t>(node_levels_[internal_id])) {
        return {};
    }
    if (level == 0) {
        return std::span<const uint32_t>(
            level0_links_.data() + static_cast<size_t>(internal_id) * static_cast<size_t>(max_m0_),
            level0_counts_[internal_id]);
    }
    const UpperLinks& ul = upper_links_[internal_id];
    const size_t idx = static_cast<size_t>(level - 1);
    return std::span<const uint32_t>(
        ul.links.data() + idx * static_cast<size_t>(max_m_),
        ul.counts[idx]);
}

uint32_t HnswIndex::greedy_descent(
    VectorSpan query,
    uint32_t start_node,
    int32_t start_level,
    int32_t stop_level,
    SimdBackend resolved,
    float& in_out_dist,
    HnswSearchTrace* trace) const noexcept {
    uint32_t curr = start_node;
    float curr_dist = in_out_dist;

    for (int32_t lc = start_level; lc > stop_level; --lc) {
        bool improved = true;
        while (improved) {
            improved = false;
            const std::span<const uint32_t> nbrs = neighbors(curr, lc);
            for (uint32_t nb : nbrs) {
                const float d = eval_internal_distance(query, nb, resolved);
                if (trace != nullptr) {
                    ++trace->distance_computations;
                }
                if (d < curr_dist || (d == curr_dist && nb < curr)) {
                    curr_dist = d;
                    curr = nb;
                    improved = true;
                    if (trace != nullptr) {
                        ++trace->hops_upper_layers;
                    }
                }
            }
        }
    }

    in_out_dist = curr_dist;
    return curr;
}

void HnswIndex::search_layer(
    VectorSpan query,
    uint32_t entry_node,
    float entry_dist,
    uint32_t ef,
    int32_t level,
    bool filter_deleted,
    SimdBackend resolved,
    std::vector<Candidate>& out_candidates,
    HnswSearchTrace* trace) const {
    out_candidates.clear();
    if (ef == 0 || entry_node == HNSW_INVALID_NODE) {
        return;
    }

    struct CloserFirst {
        bool operator()(const Candidate& a, const Candidate& b) const noexcept {
            if (a.distance != b.distance) {
                return a.distance < b.distance;
            }
            return a.node < b.node;
        }
    };
    struct MinHeapCmp {
        bool operator()(const Candidate& a, const Candidate& b) const noexcept {
            return CloserFirst{}(b, a); // closest candidate sits on top()
        }
    };
    struct MaxHeapCmp {
        bool operator()(const Candidate& a, const Candidate& b) const noexcept {
            return CloserFirst{}(a, b); // farthest result sits on top()
        }
    };

    auto visited = visited_pool_->acquire(node_levels_.size());
    visited.mark(entry_node);

    std::priority_queue<Candidate, std::vector<Candidate>, MinHeapCmp> candidates;
    std::priority_queue<Candidate, std::vector<Candidate>, MaxHeapCmp> results;

    const Candidate entry_cand{entry_dist, entry_node};
    candidates.push(entry_cand);
    if (!filter_deleted || deleted_[entry_node] == 0u) {
        results.push(entry_cand);
    }

    size_t visited_cnt = 1;
    uint32_t hops = 0;

    while (!candidates.empty()) {
        const Candidate curr = candidates.top();
        candidates.pop();

        // Early stop: if even the worst accepted result is strictly closer than the
        // closest remaining candidate, no further hop can improve the ef-beam.
        if (!results.empty() && results.size() >= ef && CloserFirst{}(results.top(), curr)) {
            break;
        }

        ++hops;
        const std::span<const uint32_t> nbrs = neighbors(curr.node, level);
        for (uint32_t nb : nbrs) {
            if (visited.is_visited(nb)) {
                continue;
            }
            visited.mark(nb);
            ++visited_cnt;

            const float d = eval_internal_distance(query, nb, resolved);
            if (trace != nullptr) {
                ++trace->distance_computations;
            }

            const Candidate cand{d, nb};
            const bool within_beam =
                (results.size() < ef) || CloserFirst{}(cand, results.top());
            if (within_beam) {
                candidates.push(cand);
                if (!filter_deleted || deleted_[nb] == 0u) {
                    results.push(cand);
                    if (results.size() > ef) {
                        results.pop();
                    }
                }
            }
        }
    }

    if (trace != nullptr) {
        trace->nodes_visited += visited_cnt;
        if (level == 0) {
            trace->hops_layer0 += hops;
        } else {
            trace->hops_upper_layers += hops;
        }
    }

    out_candidates.resize(results.size());
    for (size_t i = results.size(); i > 0; --i) {
        out_candidates[i - 1] = results.top();
        results.pop();
    }
}

void HnswIndex::select_neighbors(
    uint32_t owner_node,
    std::vector<Candidate>& candidates,
    uint32_t max_links,
    int32_t level,
    bool allow_extend,
    SimdBackend resolved,
    std::vector<uint32_t>& out_selected) const {
    out_selected.clear();
    if (candidates.empty() || max_links == 0) {
        return;
    }

    auto closer_first = [](const Candidate& a, const Candidate& b) noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.node < b.node;
    };

    // Optional Algorithm 4 candidate extension: explore 1-hop neighbors of candidates
    // to improve connectivity across clustered / disconnected regions.
    std::vector<Candidate> working;
    if (config_.use_heuristic && allow_extend && config_.extend_candidates) {
        auto seen = visited_pool_->acquire(node_levels_.size());
        seen.mark(owner_node);
        working.reserve(candidates.size() * 2);
        for (const auto& c : candidates) {
            if (!seen.is_visited(c.node)) {
                seen.mark(c.node);
                working.push_back(c);
            }
        }
        const size_t base_count = working.size();
        const VectorSpan owner_vec = vectors_.get_by_slot(static_cast<size_t>(owner_node));
        for (size_t i = 0; i < base_count; ++i) {
            const std::span<const uint32_t> nbrs = neighbors(working[i].node, level);
            for (uint32_t nb : nbrs) {
                if (!seen.is_visited(nb)) {
                    seen.mark(nb);
                    working.push_back(Candidate{
                        eval_internal_distance(owner_vec, nb, resolved), nb});
                }
            }
        }
    } else {
        working.reserve(candidates.size());
        for (const auto& c : candidates) {
            if (c.node != owner_node) {
                working.push_back(c);
            }
        }
    }

    std::sort(working.begin(), working.end(), closer_first);

    // Deduplicate identical node IDs preserving smallest distance
    if (working.size() > 1) {
        std::vector<Candidate> unique_work;
        unique_work.reserve(working.size());
        auto seen = visited_pool_->acquire(node_levels_.size());
        seen.mark(owner_node);
        for (const auto& c : working) {
            if (!seen.is_visited(c.node)) {
                seen.mark(c.node);
                unique_work.push_back(c);
            }
        }
        working.swap(unique_work);
    }

    // Algorithm 3: Simple closest-M selection
    if (!config_.use_heuristic) {
        const size_t take = (std::min)(static_cast<size_t>(max_links), working.size());
        out_selected.reserve(take);
        for (size_t i = 0; i < take; ++i) {
            out_selected.push_back(working[i].node);
        }
        return;
    }

    // Algorithm 4: Relative Neighborhood Graph (RNG) Diversity Heuristic
    // Accept candidate e iff e is closer to owner_node than to every already-selected
    // neighbor r (preserves long-range bridges & angular small-world clustering).
    out_selected.reserve(max_links);
    std::vector<uint32_t> discarded;
    if (config_.keep_pruned_connections) {
        discarded.reserve(working.size());
    }

    for (const auto& cand : working) {
        if (out_selected.size() >= max_links) {
            break;
        }
        bool good = true;
        for (uint32_t existing : out_selected) {
            const float dist_er = eval_node_distance(cand.node, existing, resolved);
            if (dist_er < cand.distance) {
                good = false;
                break;
            }
        }
        if (good) {
            out_selected.push_back(cand.node);
        } else if (config_.keep_pruned_connections) {
            discarded.push_back(cand.node);
        }
    }

    // Optional backfill of discarded candidates closest-first up to max_links
    if (config_.keep_pruned_connections && out_selected.size() < max_links) {
        for (uint32_t d_node : discarded) {
            if (out_selected.size() >= max_links) {
                break;
            }
            out_selected.push_back(d_node);
        }
    }
}

void HnswIndex::connect_node_at_level(
    uint32_t new_node,
    std::vector<Candidate>& layer_candidates,
    int32_t level,
    SimdBackend resolved) {
    const uint32_t max_links = (level == 0) ? max_m0_ : max_m_;
    // Standard HNSW: select up to M outgoing links during insertion (both L0 and L1+),
    // while reverse links on layer 0 may grow up to M_max0 = 2*M before heuristic shrink.
    const uint32_t select_cap = max_m_;

    std::vector<uint32_t> selected;
    select_neighbors(
        new_node, layer_candidates, select_cap, level, /*allow_extend=*/true, resolved, selected);

    // Write new_node's outgoing adjacency list at `level`
    uint32_t* new_ptr = mutable_neighbor_ptr(new_node, level);
    uint16_t& new_cnt = mutable_neighbor_count(new_node, level);
    new_cnt = static_cast<uint16_t>(selected.size());
    if (!selected.empty()) {
        std::memcpy(new_ptr, selected.data(), selected.size() * sizeof(uint32_t));
    }

    // Add bidirectional reverse links + heuristic shrink if any neighbor overflows max_links
    std::vector<Candidate> shrink_cands;
    std::vector<uint32_t> shrunk;
    for (uint32_t nb : selected) {
        uint32_t* nb_ptr = mutable_neighbor_ptr(nb, level);
        uint16_t& nb_cnt = mutable_neighbor_count(nb, level);

        // Defensive deduplication
        bool already_linked = false;
        for (uint16_t i = 0; i < nb_cnt; ++i) {
            if (nb_ptr[i] == new_node) {
                already_linked = true;
                break;
            }
        }
        if (already_linked) {
            continue;
        }

        if (static_cast<uint32_t>(nb_cnt) < max_links) {
            nb_ptr[nb_cnt] = new_node;
            ++nb_cnt;
        } else {
            // Re-evaluate all existing neighbors + new_node with respect to `nb`
            shrink_cands.clear();
            shrink_cands.reserve(static_cast<size_t>(nb_cnt) + 1);
            const VectorSpan nb_vec = vectors_.get_by_slot(static_cast<size_t>(nb));
            for (uint16_t i = 0; i < nb_cnt; ++i) {
                const uint32_t existing = nb_ptr[i];
                shrink_cands.push_back(Candidate{
                    eval_internal_distance(nb_vec, existing, resolved), existing});
            }
            shrink_cands.push_back(Candidate{
                eval_internal_distance(nb_vec, new_node, resolved), new_node});

            select_neighbors(
                nb, shrink_cands, max_links, level, /*allow_extend=*/false, resolved, shrunk);

            nb_cnt = static_cast<uint16_t>(shrunk.size());
            if (!shrunk.empty()) {
                std::memcpy(nb_ptr, shrunk.data(), shrunk.size() * sizeof(uint32_t));
            }
        }
    }
}

// ============================================================================
// Public Mutation APIs: insert, insert_batch, mark_deleted, unmark, update
// ============================================================================

Status HnswIndex::insert_internal(
    VectorId external_id,
    VectorSpan vec,
    Timestamp timestamp,
    uint32_t& out_internal_id) {
    if (config_.dimensions == 0 || !visited_pool_) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    if (vec.empty() || vec.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Vector dimensions mismatch");
    }
    if (!vec.is_finite()) {
        return Status::InvalidArgument("Vector contains NaN or Inf");
    }
    if (node_levels_.size() >= static_cast<size_t>(HNSW_INVALID_NODE - 1u)) {
        return Status::OutOfMemory("HnswIndex maximum internal node capacity reached");
    }

    const uint32_t new_node = static_cast<uint32_t>(node_levels_.size());
    Status s = vectors_.append(static_cast<VectorId>(new_node), vec, timestamp, nullptr);
    if (!s.ok()) return s;

    const int32_t level = sample_random_level();

    node_ids_.push_back(external_id);
    node_timestamps_.push_back(timestamp);
    deleted_.push_back(0u);
    node_levels_.push_back(static_cast<uint16_t>(level));
    level0_counts_.push_back(0u);
    level0_links_.resize(static_cast<size_t>(new_node + 1) * static_cast<size_t>(max_m0_), 0u);

    UpperLinks ul{};
    if (level > 0) {
        ul.links.assign(static_cast<size_t>(level) * static_cast<size_t>(max_m_), 0u);
        ul.counts.assign(static_cast<size_t>(level), 0u);
    }
    upper_links_.push_back(std::move(ul));

    // First node initializes the hierarchy entry point
    if (entry_point_ == HNSW_INVALID_NODE) {
        entry_point_ = new_node;
        max_level_ = level;
        out_internal_id = new_node;
        return Status::OK();
    }

    const SimdBackend resolved = resolve_simd_backend(config_.simd_backend);
    const VectorSpan new_vec = vectors_.get_by_slot(static_cast<size_t>(new_node));

    uint32_t curr_node = entry_point_;
    float curr_dist = eval_internal_distance(new_vec, curr_node, resolved);

    // Phase 1: Greedy top-down descent through upper layers [max_level_, level + 1]
    if (max_level_ > level) {
        curr_node = greedy_descent(
            new_vec, curr_node, max_level_, level, resolved, curr_dist, nullptr);
    }

    // Phase 2: Candidate discovery + heuristic linking from min(level, max_level_) down to 0
    const int32_t top_connect = (std::min)(level, max_level_);
    std::vector<Candidate> layer_candidates;
    for (int32_t lc = top_connect; lc >= 0; --lc) {
        search_layer(
            new_vec,
            curr_node,
            curr_dist,
            config_.ef_construction,
            lc,
            /*filter_deleted=*/false,
            resolved,
            layer_candidates,
            nullptr);

        connect_node_at_level(new_node, layer_candidates, lc, resolved);

        if (!layer_candidates.empty()) {
            curr_node = layer_candidates[0].node;
            curr_dist = layer_candidates[0].distance;
        }
    }

    // Phase 3: Promote global entry point when the new node sets a higher level
    if (level > max_level_) {
        entry_point_ = new_node;
        max_level_ = level;
    }

    out_internal_id = new_node;
    return Status::OK();
}

Status HnswIndex::insert(
    VectorId id,
    VectorSpan vec,
    Timestamp timestamp,
    uint32_t* out_internal_id) {
    if (config_.dimensions == 0) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    const auto it = id_to_node_.find(id);
    if (it != id_to_node_.end() && deleted_[it->second] == 0u) {
        return Status::AlreadyExists("VectorId already exists in HnswIndex");
    }

    uint32_t internal_id = HNSW_INVALID_NODE;
    Status s = insert_internal(id, vec, timestamp, internal_id);
    if (!s.ok()) return s;

    id_to_node_[id] = internal_id;
    if (out_internal_id != nullptr) {
        *out_internal_id = internal_id;
    }
    return Status::OK();
}

Status HnswIndex::insert_batch(const VectorTable& table) {
    if (config_.dimensions == 0) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("VectorTable dimensions mismatch");
    }
    Status s = reserve(node_levels_.size() + table.count());
    if (!s.ok()) return s;
    for (size_t i = 0; i < table.count(); ++i) {
        s = insert(table.id_at(i), table.get_by_slot(i), table.timestamp_at(i));
        if (!s.ok()) return s;
    }
    return Status::OK();
}

Status HnswIndex::insert_batch(const MMapVectorTable& table) {
    if (config_.dimensions == 0) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    if (table.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("MMapVectorTable dimensions mismatch");
    }
    Status s = reserve(node_levels_.size() + table.count());
    if (!s.ok()) return s;
    for (size_t i = 0; i < table.count(); ++i) {
        s = insert(table.id_at(i), table.get_by_slot(i), table.timestamp_at(i));
        if (!s.ok()) return s;
    }
    return Status::OK();
}

Status HnswIndex::mark_deleted(VectorId id) {
    const auto it = id_to_node_.find(id);
    if (it == id_to_node_.end()) {
        return Status::NotFound("VectorId not found in HnswIndex");
    }
    const uint32_t node = it->second;
    if (deleted_[node] != 0u) {
        return Status::NotFound("VectorId is already deleted in HnswIndex");
    }
    deleted_[node] = 1u;
    ++deleted_count_;
    return Status::OK();
}

Status HnswIndex::unmark_deleted(VectorId id) {
    const auto it = id_to_node_.find(id);
    if (it == id_to_node_.end()) {
        return Status::NotFound("VectorId not found in HnswIndex");
    }
    const uint32_t node = it->second;
    if (deleted_[node] == 0u) {
        return Status::OK();
    }
    deleted_[node] = 0u;
    --deleted_count_;
    return Status::OK();
}

Status HnswIndex::update(
    VectorId id,
    VectorSpan vec,
    Timestamp timestamp,
    uint32_t* out_internal_id) {
    if (config_.dimensions == 0) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    const auto it = id_to_node_.find(id);
    if (it == id_to_node_.end() || deleted_[it->second] != 0u) {
        return Status::NotFound("Active VectorId not found in HnswIndex");
    }

    // Validate new vector before mutating old node state
    if (vec.empty() || vec.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Vector dimensions mismatch");
    }
    if (!vec.is_finite()) {
        return Status::InvalidArgument("Vector contains NaN or Inf");
    }

    const uint32_t old_node = it->second;
    uint32_t new_node = HNSW_INVALID_NODE;
    Status s = insert_internal(id, vec, timestamp, new_node);
    if (!s.ok()) return s;

    // Soft-delete previous node cleanly after new node is fully linked
    deleted_[old_node] = 1u;
    ++deleted_count_;
    id_to_node_[id] = new_node;

    if (out_internal_id != nullptr) {
        *out_internal_id = new_node;
    }
    return Status::OK();
}

// ============================================================================
// Multi-Layer Search (Concurrent-Reader Safe via VisitedListPool)
// ============================================================================

Status HnswIndex::search(
    VectorSpan query,
    size_t k,
    std::vector<VectorSearchResult>& out_results,
    const HnswSearchParams& params,
    HnswSearchTrace* out_trace) const {
    out_results.clear();
    if (out_trace != nullptr) {
        *out_trace = HnswSearchTrace{};
        out_trace->entry_level = max_level_;
    }

    if (config_.dimensions == 0 || !visited_pool_) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    if (query.empty() || query.dimensions() != config_.dimensions) {
        return Status::InvalidArgument("Query vector dimensions mismatch");
    }
    if (!query.is_finite()) {
        return Status::InvalidArgument("Query vector contains NaN or Inf");
    }
    if (k == 0 || entry_point_ == HNSW_INVALID_NODE ||
        (!params.include_deleted && active_count() == 0)) {
        return Status::OK();
    }

    const auto t0 = std::chrono::steady_clock::now();
    const SimdBackend resolved = resolve_simd_backend(
        params.simd_backend == SimdBackend::Auto ? config_.simd_backend : params.simd_backend);

    const uint32_t requested_ef = (params.ef_search == 0u)
        ? config_.default_ef_search
        : params.ef_search;
    const uint32_t effective_ef = static_cast<uint32_t>(
        (std::max)(static_cast<size_t>(requested_ef), k));

    uint32_t curr = entry_point_;
    float curr_dist = eval_internal_distance(query, curr, resolved);
    if (out_trace != nullptr) {
        ++out_trace->distance_computations;
    }

    // Phase 1: Greedy 1-beam descent from max_level_ down to layer 1
    if (max_level_ > 0) {
        curr = greedy_descent(query, curr, max_level_, 0, resolved, curr_dist, out_trace);
    }

    // Phase 2: Dynamic ef-beam search on dense base layer 0
    std::vector<Candidate> layer0_hits;
    search_layer(
        query,
        curr,
        curr_dist,
        effective_ef,
        /*level=*/0,
        /*filter_deleted=*/!params.include_deleted,
        resolved,
        layer0_hits,
        out_trace);

    const size_t limit = (std::min)(k, layer0_hits.size());
    out_results.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
        const Candidate& c = layer0_hits[i];
        float final_dist = c.distance;
        if (config_.metric == MetricType::L2Distance) {
            final_dist = std::sqrt((std::max)(0.0f, final_dist));
        }
        out_results.push_back(VectorSearchResult{
            node_ids_[c.node],
            static_cast<size_t>(c.node),
            final_dist
        });
    }

    // Canonical deterministic tie-break on external VectorId when distances tie exactly
    std::stable_sort(
        out_results.begin(),
        out_results.end(),
        [](const VectorSearchResult& a, const VectorSearchResult& b) noexcept {
            if (a.distance != b.distance) {
                return a.distance < b.distance;
            }
            return a.id < b.id;
        });

    if (out_trace != nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        out_trace->search_time_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    return Status::OK();
}

// ============================================================================
// Graph Introspection & Small-World Metrics
// ============================================================================

bool HnswIndex::contains(VectorId id) const noexcept {
    const auto it = id_to_node_.find(id);
    return it != id_to_node_.end() && deleted_[it->second] == 0u;
}

bool HnswIndex::is_deleted(VectorId id) const noexcept {
    const auto it = id_to_node_.find(id);
    return it != id_to_node_.end() && deleted_[it->second] != 0u;
}

bool HnswIndex::is_node_deleted(uint32_t internal_id) const noexcept {
    if (internal_id >= deleted_.size()) {
        return false;
    }
    return deleted_[internal_id] != 0u;
}

Status HnswIndex::find_internal_id(VectorId id, uint32_t& out_internal_id) const noexcept {
    const auto it = id_to_node_.find(id);
    if (it == id_to_node_.end() || deleted_[it->second] != 0u) {
        return Status::NotFound("Active VectorId not found in HnswIndex");
    }
    out_internal_id = it->second;
    return Status::OK();
}

Status HnswIndex::get_vector(VectorId id, VectorSpan& out) const noexcept {
    uint32_t node = HNSW_INVALID_NODE;
    Status s = find_internal_id(id, node);
    if (!s.ok()) return s;
    out = vectors_.get_by_slot(static_cast<size_t>(node));
    return Status::OK();
}

VectorSpan HnswIndex::get_vector_by_node(uint32_t internal_id) const noexcept {
    if (internal_id >= node_levels_.size()) {
        return {};
    }
    return vectors_.get_by_slot(static_cast<size_t>(internal_id));
}

VectorId HnswIndex::id_of_node(uint32_t internal_id) const noexcept {
    if (internal_id >= node_ids_.size()) {
        return 0;
    }
    return node_ids_[internal_id];
}

Timestamp HnswIndex::timestamp_of_node(uint32_t internal_id) const noexcept {
    if (internal_id >= node_timestamps_.size()) {
        return 0;
    }
    return node_timestamps_[internal_id];
}

int32_t HnswIndex::node_level(uint32_t internal_id) const noexcept {
    if (internal_id >= node_levels_.size()) {
        return -1;
    }
    return static_cast<int32_t>(node_levels_[internal_id]);
}

Status HnswIndex::node_level_by_id(VectorId id, int32_t& out_level) const noexcept {
    uint32_t node = HNSW_INVALID_NODE;
    Status s = find_internal_id(id, node);
    if (!s.ok()) return s;
    out_level = static_cast<int32_t>(node_levels_[node]);
    return Status::OK();
}

HnswGraphMetrics HnswIndex::compute_graph_metrics(size_t bfs_samples) const {
    HnswGraphMetrics m{};
    const size_t n = node_levels_.size();
    m.total_nodes = n;
    m.deleted_nodes = deleted_count_;
    m.active_nodes = n - deleted_count_;
    m.max_level = max_level_;
    m.entry_point = entry_point_;
    m.degree_invariants_valid = true;

    const VectorStorageStats vst = vectors_.stats();
    m.vector_storage_bytes = vst.total_allocated_bytes;

    size_t links_bytes = level0_links_.size() * sizeof(uint32_t) +
                         level0_counts_.size() * sizeof(uint16_t);
    for (const auto& ul : upper_links_) {
        links_bytes += ul.links.size() * sizeof(uint32_t) +
                       ul.counts.size() * sizeof(uint16_t);
    }
    m.graph_links_bytes = links_bytes;
    m.total_memory_bytes = m.vector_storage_bytes + m.graph_links_bytes +
                           node_ids_.size() * sizeof(VectorId) +
                           node_timestamps_.size() * sizeof(Timestamp) +
                           node_levels_.size() * sizeof(uint16_t) +
                           deleted_.size() * sizeof(uint8_t);

    if (n == 0 || max_level_ < 0) {
        return m;
    }

    const size_t num_levels = static_cast<size_t>(max_level_) + 1;
    m.nodes_per_level.assign(num_levels, 0);
    m.avg_degree_per_level.assign(num_levels, 0.0);
    m.max_degree_per_level.assign(num_levels, 0);
    std::vector<size_t> degree_sums(num_levels, 0);

    // 1. Per-layer statistics & strict degree/uniqueness invariant check
    std::vector<uint32_t> dup_stamp(n, 0u);
    uint32_t stamp_gen = 0;

    for (uint32_t u = 0; u < static_cast<uint32_t>(n); ++u) {
        const int32_t u_lvl = static_cast<int32_t>(node_levels_[u]);
        for (int32_t l = 0; l <= u_lvl; ++l) {
            const size_t lu = static_cast<size_t>(l);
            ++m.nodes_per_level[lu];

            const std::span<const uint32_t> nbrs = neighbors(u, l);
            const size_t deg = nbrs.size();
            degree_sums[lu] += deg;
            if (deg > m.max_degree_per_level[lu]) {
                m.max_degree_per_level[lu] = deg;
            }

            const size_t cap = (l == 0) ? static_cast<size_t>(max_m0_) : static_cast<size_t>(max_m_);
            if (deg > cap) {
                m.degree_invariants_valid = false;
            }

            ++stamp_gen;
            if (stamp_gen == 0u) {
                std::fill(dup_stamp.begin(), dup_stamp.end(), 0u);
                stamp_gen = 1u;
            }
            for (uint32_t nb : nbrs) {
                if (nb >= static_cast<uint32_t>(n) || nb == u ||
                    static_cast<int32_t>(node_levels_[nb]) < l ||
                    dup_stamp[nb] == stamp_gen) {
                    m.degree_invariants_valid = false;
                } else {
                    dup_stamp[nb] = stamp_gen;
                }
            }
        }
    }

    for (size_t l = 0; l < num_levels; ++l) {
        if (m.nodes_per_level[l] > 0) {
            m.avg_degree_per_level[l] =
                static_cast<double>(degree_sums[l]) / static_cast<double>(m.nodes_per_level[l]);
        }
    }

    // 2. Exact Watts-Strogatz Local Clustering Coefficient on Layer 0
    // C_u = |{(v, w) in N(u) x N(u), v != w, w in N(v)}| / (k_u * (k_u - 1))
    std::vector<uint32_t> nb_stamp(n, 0u);
    double clustering_sum = 0.0;
    size_t clustering_nodes = 0;

    for (uint32_t u = 0; u < static_cast<uint32_t>(n); ++u) {
        const std::span<const uint32_t> nbrs = neighbors(u, 0);
        const size_t k = nbrs.size();
        if (k < 2) {
            continue;
        }
        const uint32_t tag = u + 1u;
        for (uint32_t v : nbrs) {
            nb_stamp[v] = tag;
        }
        size_t triangles = 0;
        for (uint32_t v : nbrs) {
            const std::span<const uint32_t> v_nbrs = neighbors(v, 0);
            for (uint32_t w : v_nbrs) {
                if (w != v && nb_stamp[w] == tag) {
                    ++triangles;
                }
            }
        }
        const double possible = static_cast<double>(k) * static_cast<double>(k - 1);
        clustering_sum += static_cast<double>(triangles) / possible;
        ++clustering_nodes;
    }
    if (clustering_nodes > 0) {
        m.layer0_clustering_coefficient = clustering_sum / static_cast<double>(clustering_nodes);
    }

    // 3. Reachability from entry_point on Layer 0 + Sampled BFS Shortest Path Length
    std::vector<int32_t> dist_buf(n, -1);
    std::vector<uint32_t> bfs_queue;
    bfs_queue.reserve(n);

    auto run_bfs = [&](uint32_t src, size_t& out_reached, uint64_t& out_hop_sum) {
        std::fill(dist_buf.begin(), dist_buf.end(), -1);
        bfs_queue.clear();
        dist_buf[src] = 0;
        bfs_queue.push_back(src);
        size_t head = 0;
        uint64_t hop_sum = 0;
        while (head < bfs_queue.size()) {
            const uint32_t cur = bfs_queue[head++];
            const int32_t next_d = dist_buf[cur] + 1;
            const std::span<const uint32_t> nbrs = neighbors(cur, 0);
            for (uint32_t nb : nbrs) {
                if (dist_buf[nb] == -1) {
                    dist_buf[nb] = next_d;
                    hop_sum += static_cast<uint64_t>(next_d);
                    bfs_queue.push_back(nb);
                }
            }
        }
        out_reached = bfs_queue.size();
        out_hop_sum = hop_sum;
    };

    if (entry_point_ < static_cast<uint32_t>(n)) {
        size_t reached = 0;
        uint64_t hops = 0;
        run_bfs(entry_point_, reached, hops);
        m.unreachable_from_entry_point = n - reached;
    }

    if (n > 1 && bfs_samples > 0) {
        const size_t num_src = (std::min)(bfs_samples, n);
        const size_t stride = (std::max)(static_cast<size_t>(1), n / num_src);
        uint64_t total_hops = 0;
        uint64_t total_pairs = 0;
        size_t sampled = 0;
        for (size_t src = 0; src < n && sampled < num_src; src += stride, ++sampled) {
            size_t reached = 0;
            uint64_t hops = 0;
            run_bfs(static_cast<uint32_t>(src), reached, hops);
            if (reached > 1) {
                total_hops += hops;
                total_pairs += static_cast<uint64_t>(reached - 1);
            }
        }
        if (total_pairs > 0) {
            m.avg_shortest_path_length =
                static_cast<double>(total_hops) / static_cast<double>(total_pairs);
        }
    }

    return m;
}

// ============================================================================
// Atomic CRC32-C Binary Persistence (.vtxhnsw)
// ============================================================================

Status HnswIndex::save(const std::filesystem::path& path) const {
    if (config_.dimensions == 0) {
        return Status::InvalidArgument("Cannot save an uninitialized HnswIndex");
    }

    const size_t n = node_levels_.size();
    const uint32_t D = config_.dimensions;
    const size_t vec_bytes = vector_payload_bytes(D, config_.storage_precision);

    std::vector<uint8_t> buf;
    buf.reserve(84 + n * (19 + vec_bytes + static_cast<size_t>(max_m0_) * 4));

    // 80-byte fixed header
    append_u64(buf, HNSW_INDEX_MAGIC);
    append_u32(buf, HNSW_FORMAT_VERSION);
    append_u32(buf, config_.dimensions);
    append_u32(buf, max_m_);
    append_u32(buf, max_m0_);
    append_u32(buf, config_.ef_construction);
    append_u32(buf, config_.default_ef_search);
    append_u8(buf, static_cast<uint8_t>(config_.metric));
    append_u8(buf, static_cast<uint8_t>(config_.storage_precision));
    const uint8_t flags = static_cast<uint8_t>(
        (config_.use_heuristic ? 0x01u : 0x00u) |
        (config_.extend_candidates ? 0x02u : 0x00u) |
        (config_.keep_pruned_connections ? 0x04u : 0x00u));
    append_u8(buf, flags);
    append_u8(buf, 0u);
    append_u32(buf, static_cast<uint32_t>(max_level_));
    append_u32(buf, entry_point_);
    append_u32(buf, static_cast<uint32_t>(n));
    append_f64(buf, level_multiplier_);
    append_u64(buf, config_.seed);
    append_u64(buf, rng_state_);
    append_u64(buf, static_cast<uint64_t>(deleted_count_));

    // Per-node payload + multi-layer adjacency lists
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
        append_u64(buf, node_ids_[i]);
        append_u64(buf, node_timestamps_[i]);
        append_u8(buf, deleted_[i]);
        append_u16(buf, node_levels_[i]);

        const VectorSpan v = vectors_.get_by_slot(static_cast<size_t>(i));
        if (config_.storage_precision == VectorPrecision::FP32) {
            const std::span<const float> fp32 = v.as_fp32();
            for (uint32_t d = 0; d < D; ++d) {
                append_f32(buf, fp32[d]);
            }
        } else {
            const std::span<const Float16> fp16 = v.as_fp16();
            for (uint32_t d = 0; d < D; ++d) {
                append_u16(buf, fp16[d]);
            }
        }

        const int32_t lvl = static_cast<int32_t>(node_levels_[i]);
        for (int32_t l = 0; l <= lvl; ++l) {
            const std::span<const uint32_t> nbrs = neighbors(i, l);
            append_u16(buf, static_cast<uint16_t>(nbrs.size()));
            for (uint32_t nb : nbrs) {
                append_u32(buf, nb);
            }
        }
    }

    const uint32_t crc = CRC32C::calculate(buf.data(), buf.size());
    append_u32(buf, CRC32C::mask(crc));

    return atomic_write_file(path, buf);
}

Status HnswIndex::load(
    const std::filesystem::path& path,
    HnswIndex& out,
    bool verify_checksum) {
    std::vector<uint8_t> bytes;
    Status s = read_entire_file(path, bytes);
    if (!s.ok()) return s;

    if (bytes.size() < 84) {
        return Status::Corruption("HNSW index file too small");
    }

    const size_t payload_len = bytes.size() - 4;
    if (verify_checksum) {
        const uint32_t stored_crc = CRC32C::unmask(get_u32_le(bytes.data() + payload_len));
        const uint32_t actual_crc = CRC32C::calculate(bytes.data(), payload_len);
        if (stored_crc != actual_crc) {
            return Status::Corruption("HNSW index file CRC32-C checksum mismatch");
        }
    }

    const uint64_t magic = get_u64_le(bytes.data() + 0);
    const uint32_t version = get_u32_le(bytes.data() + 8);
    if (magic != HNSW_INDEX_MAGIC) {
        return Status::Corruption("Invalid HNSW index file magic");
    }
    if (version != HNSW_FORMAT_VERSION) {
        return Status::Corruption("Unsupported HNSW index format version");
    }

    HnswConfig cfg{};
    cfg.dimensions = get_u32_le(bytes.data() + 12);
    cfg.max_m = get_u32_le(bytes.data() + 16);
    cfg.max_m0 = get_u32_le(bytes.data() + 20);
    cfg.ef_construction = get_u32_le(bytes.data() + 24);
    cfg.default_ef_search = get_u32_le(bytes.data() + 28);
    cfg.metric = static_cast<MetricType>(bytes[32]);
    cfg.storage_precision = static_cast<VectorPrecision>(bytes[33]);
    const uint8_t flags = bytes[34];
    cfg.use_heuristic = ((flags & 0x01u) != 0u);
    cfg.extend_candidates = ((flags & 0x02u) != 0u);
    cfg.keep_pruned_connections = ((flags & 0x04u) != 0u);

    const int32_t stored_max_level = static_cast<int32_t>(get_u32_le(bytes.data() + 36));
    const uint32_t stored_entry_point = get_u32_le(bytes.data() + 40);
    const uint32_t total_nodes = get_u32_le(bytes.data() + 44);
    cfg.level_multiplier = get_f64_le(bytes.data() + 48);
    cfg.seed = get_u64_le(bytes.data() + 56);
    const uint64_t stored_rng_state = get_u64_le(bytes.data() + 64);
    const uint64_t stored_deleted_count = get_u64_le(bytes.data() + 72);

    if (cfg.level_multiplier <= 0.0 || !std::isfinite(cfg.level_multiplier)) {
        return Status::Corruption("Corrupted HNSW level_multiplier");
    }
    s = validate_config(cfg);
    if (!s.ok()) {
        return Status::Corruption("Corrupted HNSW config: " + s.to_string());
    }
    if (total_nodes == 0) {
        if (stored_entry_point != HNSW_INVALID_NODE || stored_max_level != -1 ||
            stored_deleted_count != 0) {
            return Status::Corruption("Corrupted empty HNSW header invariants");
        }
    } else {
        if (stored_entry_point >= total_nodes ||
            stored_max_level < 0 || stored_max_level > HNSW_MAX_LEVEL_CAP ||
            stored_deleted_count > total_nodes) {
            return Status::Corruption("Corrupted HNSW header node/level invariants");
        }
    }

    const size_t vec_bytes = vector_payload_bytes(cfg.dimensions, cfg.storage_precision);
    const size_t min_node_bytes = 19 + vec_bytes + 2;
    if (total_nodes > 0 && static_cast<size_t>(total_nodes) > (payload_len - 80) / min_node_bytes) {
        return Status::Corruption("Truncated HNSW file for declared node count");
    }

    HnswIndex idx;
    s = HnswIndex::create(cfg, idx, total_nodes);
    if (!s.ok()) {
        return Status::Corruption("Corrupted HNSW config: " + s.to_string());
    }
    idx.rng_state_ = stored_rng_state;
    idx.entry_point_ = stored_entry_point;
    idx.max_level_ = stored_max_level;

    idx.node_ids_.resize(total_nodes);
    idx.node_timestamps_.resize(total_nodes);
    idx.deleted_.resize(total_nodes);
    idx.node_levels_.resize(total_nodes);
    idx.level0_counts_.assign(total_nodes, 0u);
    idx.level0_links_.assign(static_cast<size_t>(total_nodes) * static_cast<size_t>(idx.max_m0_), 0u);
    idx.upper_links_.resize(total_nodes);

    std::vector<float> fp32_buf;
    std::vector<Float16> fp16_buf;
    if (cfg.storage_precision == VectorPrecision::FP32) {
        fp32_buf.resize(cfg.dimensions);
    } else {
        fp16_buf.resize(cfg.dimensions);
    }

    size_t off = 80;
    size_t actual_deleted = 0;
    int32_t observed_max_level = -1;

    for (uint32_t i = 0; i < total_nodes; ++i) {
        if (19 > payload_len - off) {
            return Status::Corruption("Truncated HNSW node header");
        }
        const VectorId ext_id = get_u64_le(bytes.data() + off);
        off += 8;
        const Timestamp ts = get_u64_le(bytes.data() + off);
        off += 8;
        const uint8_t del = bytes[off++];
        if (del > 1u) {
            return Status::Corruption("Invalid HNSW deleted flag");
        }
        const uint16_t lvl = get_u16_le(bytes.data() + off);
        off += 2;
        if (static_cast<int32_t>(lvl) > HNSW_MAX_LEVEL_CAP) {
            return Status::Corruption("HNSW node level exceeds HNSW_MAX_LEVEL_CAP");
        }

        if (vec_bytes > payload_len - off) {
            return Status::Corruption("Truncated HNSW node vector payload");
        }
        VectorSpan span;
        if (cfg.storage_precision == VectorPrecision::FP32) {
            for (uint32_t d = 0; d < cfg.dimensions; ++d) {
                fp32_buf[d] = get_f32_le(bytes.data() + off + static_cast<size_t>(d) * 4);
            }
            span = VectorSpan(fp32_buf.data(), cfg.dimensions);
        } else {
            for (uint32_t d = 0; d < cfg.dimensions; ++d) {
                fp16_buf[d] = get_u16_le(bytes.data() + off + static_cast<size_t>(d) * 2);
            }
            span = VectorSpan(fp16_buf.data(), cfg.dimensions);
        }
        off += vec_bytes;

        if (!span.is_finite()) {
            return Status::Corruption("HNSW persisted vector contains NaN or Inf");
        }
        s = idx.vectors_.append(static_cast<VectorId>(i), span, ts);
        if (!s.ok()) {
            return Status::Corruption("Failed to restore HNSW vector table: " + s.to_string());
        }

        idx.node_ids_[i] = ext_id;
        idx.node_timestamps_[i] = ts;
        idx.deleted_[i] = del;
        idx.node_levels_[i] = lvl;
        if (del != 0u) {
            ++actual_deleted;
        }
        if (static_cast<int32_t>(lvl) > observed_max_level) {
            observed_max_level = static_cast<int32_t>(lvl);
        }

        if (lvl > 0) {
            idx.upper_links_[i].links.assign(
                static_cast<size_t>(lvl) * static_cast<size_t>(idx.max_m_), 0u);
            idx.upper_links_[i].counts.assign(static_cast<size_t>(lvl), 0u);
        }

        for (int32_t l = 0; l <= static_cast<int32_t>(lvl); ++l) {
            if (2 > payload_len - off) {
                return Status::Corruption("Truncated HNSW neighbor count");
            }
            const uint16_t deg = get_u16_le(bytes.data() + off);
            off += 2;
            const uint32_t cap = (l == 0) ? idx.max_m0_ : idx.max_m_;
            if (deg > cap) {
                return Status::Corruption("HNSW neighbor degree exceeds layer cap");
            }
            const size_t deg_bytes = static_cast<size_t>(deg) * 4;
            if (deg_bytes > payload_len - off) {
                return Status::Corruption("Truncated HNSW neighbor list");
            }
            uint32_t* dst_ptr = idx.mutable_neighbor_ptr(i, l);
            idx.mutable_neighbor_count(i, l) = deg;
            for (uint16_t j = 0; j < deg; ++j) {
                const uint32_t nb = get_u32_le(bytes.data() + off + static_cast<size_t>(j) * 4);
                if (nb >= total_nodes || nb == i) {
                    return Status::Corruption("HNSW neighbor ID out of range or self-loop");
                }
                dst_ptr[j] = nb;
            }
            off += deg_bytes;
        }
    }

    if (off != payload_len || actual_deleted != stored_deleted_count ||
        observed_max_level != stored_max_level ||
        (total_nodes > 0 &&
         static_cast<int32_t>(idx.node_levels_[stored_entry_point]) != stored_max_level)) {
        return Status::Corruption("HNSW file trailing bytes or header count mismatch");
    }

    // Validate cross-node level consistency for every persisted edge
    for (uint32_t i = 0; i < total_nodes; ++i) {
        const int32_t lvl = static_cast<int32_t>(idx.node_levels_[i]);
        for (int32_t l = 1; l <= lvl; ++l) {
            for (uint32_t nb : idx.neighbors(i, l)) {
                if (static_cast<int32_t>(idx.node_levels_[nb]) < l) {
                    return Status::Corruption("HNSW upper-layer edge references lower-level node");
                }
            }
        }
    }

    // Rebuild active/latest external VectorId -> internal node index map
    idx.id_to_node_.reserve(total_nodes);
    for (uint32_t i = 0; i < total_nodes; ++i) {
        if (idx.deleted_[i] == 0u) {
            auto [it, inserted] = idx.id_to_node_.emplace(idx.node_ids_[i], i);
            if (!inserted) {
                return Status::Corruption("Duplicate live VectorId detected in HNSW file");
            }
        }
    }
    for (uint32_t i = 0; i < total_nodes; ++i) {
        if (idx.deleted_[i] != 0u) {
            const auto it = idx.id_to_node_.find(idx.node_ids_[i]);
            if (it == idx.id_to_node_.end() || idx.deleted_[it->second] != 0u) {
                idx.id_to_node_[idx.node_ids_[i]] = i;
            }
        }
    }

    idx.deleted_count_ = actual_deleted;
    out = std::move(idx);
    return Status::OK();
}

} // namespace vortex
