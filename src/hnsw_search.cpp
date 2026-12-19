#include "vortex/hnsw_search.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <queue>
#include <sstream>
#include <thread>
#include <utility>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace vortex {

namespace {

// ============================================================================
// Portable Software Prefetching, Endian Helpers & Deterministic RNG
// ============================================================================

inline void prefetch_l1(const void* ptr) noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void)ptr;
#endif
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline int32_t read_i32_le(const uint8_t* p) noexcept {
    return std::bit_cast<int32_t>(read_u32_le(p));
}

inline void write_i32_le(uint8_t* p, int32_t v) noexcept {
    write_u32_le(p, std::bit_cast<uint32_t>(v));
}

inline float read_f32_le(const uint8_t* p) noexcept {
    return std::bit_cast<float>(read_u32_le(p));
}

inline void write_f32_le(uint8_t* p, float v) noexcept {
    write_u32_le(p, std::bit_cast<uint32_t>(v));
}

struct DeterministicRng {
    uint64_t state;
    explicit DeterministicRng(uint64_t seed) noexcept : state(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    /// Uniform double strictly inside (0.0, 1.0).
    double next_unit_open() noexcept {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    /// Standard Gaussian N(0, 1) via portable Box-Muller transform.
    float next_normal() noexcept {
        const double u1 = next_unit_open();
        const double u2 = next_unit_open();
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2));
    }
};

struct BeamCandidate {
    float distance = 0.0f;
    uint32_t node = 0;
};

struct BeamCloserFirst {
    bool operator()(const BeamCandidate& a, const BeamCandidate& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.node < b.node;
    }
};

struct BeamMinHeapCmp {
    bool operator()(const BeamCandidate& a, const BeamCandidate& b) const noexcept {
        return BeamCloserFirst{}(b, a); // closest candidate sits on top()
    }
};

struct BeamMaxHeapCmp {
    bool operator()(const BeamCandidate& a, const BeamCandidate& b) const noexcept {
        return BeamCloserFirst{}(a, b); // farthest result sits on top()
    }
};

inline float finalize_metric_distance(MetricType metric, float internal_dist) noexcept {
    if (metric == MetricType::L2Distance) {
        return std::sqrt((std::max)(0.0f, internal_dist));
    }
    return internal_dist;
}

inline double compute_percentile(std::vector<double> sorted_values, double p) noexcept {
    if (sorted_values.empty()) {
        return 0.0;
    }
    std::sort(sorted_values.begin(), sorted_values.end());
    if (sorted_values.size() == 1) {
        return sorted_values[0];
    }
    const double clamped = (std::min)(1.0, (std::max)(0.0, p));
    const double idx = clamped * static_cast<double>(sorted_values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]);
}

Status ensure_parent_dir(const std::filesystem::path& path) {
    if (!path.has_parent_path()) {
        return Status::OK();
    }
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
        return Status::IOError("Failed to create parent directory: " + ec.message());
    }
    return Status::OK();
}

template <typename ExactTableT>
Status rerank_search_results(
    const HnswBeamSearcher& searcher,
    const HnswIndex& index,
    const ExactTableT& exact_vectors,
    VectorSpan query,
    size_t k,
    size_t rerank_candidates,
    std::vector<VectorSearchResult>& out_results,
    const HnswBeamSearchOptions& options,
    HnswBeamTrace* out_trace) {
    out_results.clear();
    if (index.dimensions() == 0) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    if (exact_vectors.dimensions() != index.dimensions()) {
        return Status::InvalidArgument("Exact vector table dimensions mismatch with HnswIndex");
    }
    if (query.empty() || query.dimensions() != index.dimensions()) {
        return Status::InvalidArgument("Query vector dimensions mismatch");
    }
    if (!query.is_finite()) {
        return Status::InvalidArgument("Query vector contains NaN or Inf");
    }
    if (k == 0) {
        return Status::OK();
    }

    const size_t fetch_k = (std::max)(k, rerank_candidates);
    HnswBeamSearchOptions widened = options;
    const uint32_t base_ef = (widened.ef_search == 0u)
        ? index.config().default_ef_search
        : widened.ef_search;
    widened.ef_search = static_cast<uint32_t>((std::max)(static_cast<size_t>(base_ef), fetch_k));

    std::vector<VectorSearchResult> shortlist;
    Status s = searcher.search(index, query, fetch_k, shortlist, widened, out_trace);
    if (!s.ok()) {
        return s;
    }

    const SimdBackend resolved = resolve_simd_backend(
        options.simd_backend == SimdBackend::Auto ? index.config().simd_backend : options.simd_backend);
    const MetricType metric = index.config().metric;

    out_results.reserve(shortlist.size());
    for (const auto& cand : shortlist) {
        VectorSpan exact_vec;
        Status gs = exact_vectors.get(cand.id, exact_vec);
        if (!gs.ok()) {
            return gs;
        }
        const float exact_dist = compute_distance(query, exact_vec, metric, /*squared_l2=*/false, resolved);
        out_results.push_back(VectorSearchResult{cand.id, cand.slot, exact_dist});
    }

    std::stable_sort(
        out_results.begin(),
        out_results.end(),
        [](const VectorSearchResult& a, const VectorSearchResult& b) noexcept {
            if (a.distance != b.distance) {
                return a.distance < b.distance;
            }
            return a.id < b.id;
        });

    if (out_results.size() > k) {
        out_results.resize(k);
    }
    return Status::OK();
}

} // namespace

// ============================================================================
// Thread-Safe Generation-Stamped VisitedPool for HnswBeamSearcher
// ============================================================================

class HnswBeamSearcher::VisitedPool {
public:
    struct VisitedBuffer {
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
        Guard(VisitedPool& pool, std::unique_ptr<VisitedBuffer> buf) noexcept
            : pool_(&pool), buf_(std::move(buf)) {}

        ~Guard() noexcept {
            if (pool_ != nullptr && buf_ != nullptr) {
                pool_->release(std::move(buf_));
            }
        }

        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;

        [[nodiscard]] bool is_visited(uint32_t node) const noexcept {
            return buf_->is_visited(node);
        }

        void mark(uint32_t node) noexcept {
            buf_->mark(node);
        }

        void reset(size_t required_nodes) {
            buf_->reset(required_nodes);
        }

    private:
        VisitedPool* pool_;
        std::unique_ptr<VisitedBuffer> buf_;
    };

    Guard acquire(size_t required_nodes) {
        std::unique_ptr<VisitedBuffer> buf;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!pool_.empty()) {
                buf = std::move(pool_.back());
                pool_.pop_back();
            }
        }
        if (!buf) {
            buf = std::make_unique<VisitedBuffer>();
        }
        buf->reset(required_nodes);
        return Guard(*this, std::move(buf));
    }

    void release(std::unique_ptr<VisitedBuffer> buf) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        pool_.push_back(std::move(buf));
    }

private:
    std::mutex mutex_;
    std::vector<std::unique_ptr<VisitedBuffer>> pool_;
};

// ============================================================================
// HnswBeamSearcher Lifecycle & Core Multi-Layer Greedy Beam Search
// ============================================================================

HnswBeamSearcher::HnswBeamSearcher()
    : visited_pool_(std::make_unique<VisitedPool>()) {}

HnswBeamSearcher::~HnswBeamSearcher() noexcept = default;
HnswBeamSearcher::HnswBeamSearcher(HnswBeamSearcher&& other) noexcept = default;
HnswBeamSearcher& HnswBeamSearcher::operator=(HnswBeamSearcher&& other) noexcept = default;

Status HnswBeamSearcher::execute_search_impl(
    const HnswIndex& index,
    VectorSpan query,
    size_t k,
    const HnswFilterPredicate* predicate,
    std::vector<VectorSearchResult>& out_results,
    const HnswBeamSearchOptions& options,
    HnswBeamTrace* out_trace) const {
    out_results.clear();
    if (out_trace != nullptr) {
        *out_trace = HnswBeamTrace{};
        out_trace->entry_level = index.max_level_;
        out_trace->initial_entry_node = index.entry_point_;
    }

    if (index.config_.dimensions == 0 || !visited_pool_) {
        return Status::InvalidArgument("HnswIndex or HnswBeamSearcher is not initialized");
    }
    if (query.empty() || query.dimensions() != index.config_.dimensions) {
        return Status::InvalidArgument("Query vector dimensions mismatch");
    }
    if (!query.is_finite()) {
        return Status::InvalidArgument("Query vector contains NaN or Inf");
    }
    if (options.min_improvement_ratio < 0.0f || !std::isfinite(options.min_improvement_ratio)) {
        return Status::InvalidArgument("min_improvement_ratio must be finite and >= 0");
    }

    const size_t total_nodes = index.node_levels_.size();
    if (k == 0 || total_nodes == 0 || index.entry_point_ == HNSW_INVALID_NODE ||
        (!options.include_deleted && index.active_count() == 0)) {
        return Status::OK();
    }

    const auto t_start = std::chrono::steady_clock::now();
    const SimdBackend resolved = resolve_simd_backend(
        options.simd_backend == SimdBackend::Auto ? index.config_.simd_backend : options.simd_backend);
    const MetricType metric = index.config_.metric;

    const uint32_t requested_ef = (options.ef_search == 0u)
        ? index.config_.default_ef_search
        : options.ef_search;
    const uint32_t base_ef = static_cast<uint32_t>(
        (std::max)(static_cast<size_t>(requested_ef), k));
    const uint32_t ef_upper = (std::max)(1u, options.ef_upper);
    const size_t eval_budget = options.max_distance_computations;

    size_t total_evals = 0;
    size_t total_prefetches = 0;
    bool budget_hit = false;

    auto eval_dist = [&](uint32_t node, float& out_dist) noexcept -> bool {
        if (eval_budget > 0 && total_evals >= eval_budget) {
            budget_hit = true;
            return false;
        }
        out_dist = index.eval_internal_distance(query, node, resolved);
        ++total_evals;
        return true;
    };

    auto maybe_prefetch_node = [&](uint32_t node, bool prefetch_l0_links) noexcept {
        if (!options.enable_prefetch) {
            return;
        }
        const VectorSpan v = index.vectors_.get_by_slot(static_cast<size_t>(node));
        prefetch_l1(v.raw_data());
        ++total_prefetches;
        if (prefetch_l0_links) {
            prefetch_l1(index.level0_links_.data() +
                        static_cast<size_t>(node) * static_cast<size_t>(index.max_m0_));
            ++total_prefetches;
        }
    };

    // Acquire a pooled visited tracker reused across upper multi-beam (if any) and Layer 0.
    auto visited = visited_pool_->acquire(total_nodes);

    // Seed initial entry point
    float entry_dist = 0.0f;
    if (!eval_dist(index.entry_point_, entry_dist)) {
        if (out_trace != nullptr) {
            out_trace->stopped_by_budget = true;
        }
        return Status::OK();
    }

    // Collect valid deduplicated custom entry points (if provided)
    std::vector<uint32_t> custom_seeds;
    if (!options.custom_entry_points.empty()) {
        custom_seeds.reserve(options.custom_entry_points.size());
        for (uint32_t seed_node : options.custom_entry_points) {
            if (seed_node < static_cast<uint32_t>(total_nodes) &&
                seed_node != index.entry_point_) {
                if (std::find(custom_seeds.begin(), custom_seeds.end(), seed_node) ==
                    custom_seeds.end()) {
                    custom_seeds.push_back(seed_node);
                }
            }
        }
    }

    // ========================================================================
    // Phase 1: Multi-Layer Entry-Point Routing (max_level_ -> ... -> 1)
    // ========================================================================
    std::vector<BeamCandidate> layer0_seeds;
    uint32_t upper_hops_total = 0;
    size_t upper_visited_total = 0;

    if (index.max_level_ > 0) {
        if (ef_upper == 1u) {
            // Canonical 1-beam greedy hill-climbing descent with per-layer telemetry
            uint32_t curr = index.entry_point_;
            float curr_dist = entry_dist;

            for (int32_t lc = index.max_level_; lc >= 1 && !budget_hit; --lc) {
                HnswLayerRouteStep step{};
                step.level = lc;
                step.entry_node = curr;
                step.entry_distance = finalize_metric_distance(metric, curr_dist);
                step.nodes_visited = 1;
                const size_t evals_before = total_evals;

                // Evaluate any custom seed that resides on this upper layer
                for (uint32_t cs : custom_seeds) {
                    if (static_cast<int32_t>(index.node_levels_[cs]) >= lc) {
                        float cs_dist = 0.0f;
                        if (!eval_dist(cs, cs_dist)) {
                            break;
                        }
                        ++step.nodes_visited;
                        if (cs_dist < curr_dist || (cs_dist == curr_dist && cs < curr)) {
                            curr = cs;
                            curr_dist = cs_dist;
                            ++step.hops;
                        }
                    }
                }

                bool improved = !budget_hit;
                while (improved && !budget_hit) {
                    improved = false;
                    const std::span<const uint32_t> nbrs = index.neighbors(curr, lc);
                    const size_t deg = nbrs.size();
                    for (size_t i = 0; i < deg; ++i) {
                        if (i + 1 < deg) {
                            maybe_prefetch_node(nbrs[i + 1], false);
                        }
                        const uint32_t nb = nbrs[i];
                        float d = 0.0f;
                        if (!eval_dist(nb, d)) {
                            break;
                        }
                        ++step.nodes_visited;
                        if (d < curr_dist || (d == curr_dist && nb < curr)) {
                            curr_dist = d;
                            curr = nb;
                            improved = true;
                            ++step.hops;
                        }
                    }
                }

                step.exit_node = curr;
                step.exit_distance = finalize_metric_distance(metric, curr_dist);
                step.distance_computations = total_evals - evals_before;
                upper_hops_total += step.hops;
                upper_visited_total += step.nodes_visited;
                if (out_trace != nullptr) {
                    out_trace->layer_steps.push_back(step);
                }
            }

            layer0_seeds.push_back(BeamCandidate{curr_dist, curr});
        } else {
            // Multi-beam upper-layer routing (ef_upper > 1): carries up to ef_upper
            // distinct promising entry points downward through upper layers to escape
            // local minima on multi-cluster or anisotropic manifolds.
            std::vector<BeamCandidate> active_beam;
            active_beam.push_back(BeamCandidate{entry_dist, index.entry_point_});

            for (int32_t lc = index.max_level_; lc >= 1 && !budget_hit; --lc) {
                visited.reset(total_nodes);
                std::priority_queue<BeamCandidate, std::vector<BeamCandidate>, BeamMinHeapCmp> cands;
                std::priority_queue<BeamCandidate, std::vector<BeamCandidate>, BeamMaxHeapCmp> best;

                HnswLayerRouteStep step{};
                step.level = lc;
                step.entry_node = active_beam.front().node;
                step.entry_distance = finalize_metric_distance(metric, active_beam.front().distance);
                const size_t evals_before = total_evals;

                for (const auto& seed : active_beam) {
                    if (!visited.is_visited(seed.node)) {
                        visited.mark(seed.node);
                        ++step.nodes_visited;
                        cands.push(seed);
                        best.push(seed);
                        if (best.size() > ef_upper) {
                            best.pop();
                        }
                    }
                }
                for (uint32_t cs : custom_seeds) {
                    if (static_cast<int32_t>(index.node_levels_[cs]) >= lc &&
                        !visited.is_visited(cs)) {
                        visited.mark(cs);
                        float cs_dist = 0.0f;
                        if (!eval_dist(cs, cs_dist)) {
                            break;
                        }
                        ++step.nodes_visited;
                        const BeamCandidate cand{cs_dist, cs};
                        cands.push(cand);
                        best.push(cand);
                        if (best.size() > ef_upper) {
                            best.pop();
                        }
                    }
                }

                while (!cands.empty() && !budget_hit) {
                    const BeamCandidate curr = cands.top();
                    cands.pop();
                    if (best.size() >= ef_upper && BeamCloserFirst{}(best.top(), curr)) {
                        break;
                    }
                    ++step.hops;
                    const std::span<const uint32_t> nbrs = index.neighbors(curr.node, lc);
                    const size_t deg = nbrs.size();
                    for (size_t i = 0; i < deg; ++i) {
                        if (i + 1 < deg && !visited.is_visited(nbrs[i + 1])) {
                            maybe_prefetch_node(nbrs[i + 1], false);
                        }
                        const uint32_t nb = nbrs[i];
                        if (visited.is_visited(nb)) {
                            continue;
                        }
                        visited.mark(nb);
                        ++step.nodes_visited;

                        float d = 0.0f;
                        if (!eval_dist(nb, d)) {
                            break;
                        }
                        const BeamCandidate cand{d, nb};
                        if (best.size() < ef_upper || BeamCloserFirst{}(cand, best.top())) {
                            cands.push(cand);
                            best.push(cand);
                            if (best.size() > ef_upper) {
                                best.pop();
                            }
                        }
                    }
                }

                active_beam.resize(best.size());
                for (size_t i = best.size(); i > 0; --i) {
                    active_beam[i - 1] = best.top();
                    best.pop();
                }

                step.exit_node = active_beam.front().node;
                step.exit_distance = finalize_metric_distance(metric, active_beam.front().distance);
                step.distance_computations = total_evals - evals_before;
                upper_hops_total += step.hops;
                upper_visited_total += step.nodes_visited;
                if (out_trace != nullptr) {
                    out_trace->layer_steps.push_back(step);
                }
            }

            layer0_seeds = std::move(active_beam);
        }
    } else {
        layer0_seeds.push_back(BeamCandidate{entry_dist, index.entry_point_});
    }

    const auto t_after_upper = std::chrono::steady_clock::now();

    // ========================================================================
    // Phase 2: Prefetched Layer-0 Dynamic Greedy Beam Search
    // ========================================================================
    visited.reset(total_nodes);
    std::priority_queue<BeamCandidate, std::vector<BeamCandidate>, BeamMinHeapCmp> candidates;
    std::priority_queue<BeamCandidate, std::vector<BeamCandidate>, BeamMaxHeapCmp> results;
    std::priority_queue<BeamCandidate, std::vector<BeamCandidate>, BeamMaxHeapCmp> top_k_tracker;

    uint32_t current_ef = base_ef;
    const uint32_t max_filter_ef = [&]() -> uint32_t {
        if (predicate == nullptr) {
            return base_ef;
        }
        const size_t cap_nodes = options.include_deleted ? total_nodes : index.active_count();
        const size_t desired = (options.max_filter_ef_expansion > 0u)
            ? static_cast<size_t>(options.max_filter_ef_expansion)
            : (std::min)(cap_nodes, static_cast<size_t>(base_ef) * 8u);
        return static_cast<uint32_t>((std::max)(static_cast<size_t>(base_ef), desired));
    }();

    size_t predicate_evals = 0;
    size_t predicate_passes = 0;
    bool expanded_for_filter = false;
    bool stopped_by_patience = false;

    auto passes_node_filters = [&](uint32_t node) -> bool {
        if (!options.include_deleted && index.deleted_[node] != 0u) {
            return false;
        }
        if (predicate != nullptr) {
            ++predicate_evals;
            if (!(*predicate)(index.node_ids_[node], index.node_timestamps_[node], node)) {
                return false;
            }
            ++predicate_passes;
        }
        return true;
    };

    auto push_accepted_result = [&](const BeamCandidate& cand) {
        results.push(cand);
        while (results.size() > current_ef) {
            results.pop();
        }
        if (options.patience_hops > 0u) {
            top_k_tracker.push(cand);
            if (top_k_tracker.size() > k) {
                top_k_tracker.pop();
            }
        }
    };

    HnswLayerRouteStep l0_step{};
    l0_step.level = 0;
    l0_step.entry_node = layer0_seeds.front().node;
    l0_step.entry_distance = finalize_metric_distance(metric, layer0_seeds.front().distance);
    const size_t l0_evals_before = total_evals;

    // Seed Layer 0 with upper-layer exit nodes
    for (const auto& seed : layer0_seeds) {
        if (!visited.is_visited(seed.node)) {
            visited.mark(seed.node);
            ++l0_step.nodes_visited;
            candidates.push(seed);
            if (passes_node_filters(seed.node)) {
                push_accepted_result(seed);
            }
        }
    }

    // Also inject any custom entry points directly on Layer 0 (even if level == 0)
    for (uint32_t cs : custom_seeds) {
        if (budget_hit) {
            break;
        }
        if (!visited.is_visited(cs)) {
            visited.mark(cs);
            ++l0_step.nodes_visited;
            float cs_dist = 0.0f;
            if (!eval_dist(cs, cs_dist)) {
                break;
            }
            const BeamCandidate cand{cs_dist, cs};
            candidates.push(cand);
            if (passes_node_filters(cs)) {
                push_accepted_result(cand);
            }
        }
    }

    uint32_t stagnant_hops = 0;
    float prev_kth_dist = (std::numeric_limits<float>::infinity)();
    if (options.patience_hops > 0u && top_k_tracker.size() >= k) {
        prev_kth_dist = top_k_tracker.top().distance;
    }

    while (!candidates.empty() && !budget_hit) {
        const BeamCandidate curr = candidates.top();
        candidates.pop();

        // Standard exact ef early-stopping condition
        if (!results.empty() && results.size() >= current_ef &&
            BeamCloserFirst{}(results.top(), curr)) {
            break;
        }

        ++l0_step.hops;

        const std::span<const uint32_t> nbrs = index.neighbors(curr.node, 0);
        const size_t deg = nbrs.size();
        for (size_t i = 0; i < deg; ++i) {
            // Prefetch 1–2 neighbors ahead so vector data & adjacency lines land in L1
            if (i + 1 < deg) {
                const uint32_t next_nb = nbrs[i + 1];
                if (!visited.is_visited(next_nb)) {
                    maybe_prefetch_node(next_nb, true);
                }
            }

            const uint32_t nb = nbrs[i];
            if (visited.is_visited(nb)) {
                continue;
            }
            visited.mark(nb);
            ++l0_step.nodes_visited;

            float d = 0.0f;
            if (!eval_dist(nb, d)) {
                break;
            }

            const BeamCandidate cand{d, nb};
            const bool within_beam =
                (results.size() < current_ef) || BeamCloserFirst{}(cand, results.top());
            if (within_beam) {
                candidates.push(cand);
                if (passes_node_filters(nb)) {
                    push_accepted_result(cand);
                }
            }
        }

        // Adaptive beam widening when predicate selectivity is low
        if (predicate != nullptr && predicate_evals >= 16u && current_ef < max_filter_ef) {
            const double pass_rate =
                static_cast<double>(predicate_passes) / static_cast<double>(predicate_evals);
            if (pass_rate < 0.5) {
                const double clamped_rate = (std::max)(0.05, pass_rate);
                const uint32_t target_ef = static_cast<uint32_t>((std::min)(
                    static_cast<double>(max_filter_ef),
                    std::ceil(static_cast<double>(base_ef) / clamped_rate)));
                if (target_ef > current_ef) {
                    current_ef = target_ef;
                    expanded_for_filter = true;
                }
            }
        }

        // Optional convergence patience early-stop once top-k is populated
        if (options.patience_hops > 0u && top_k_tracker.size() >= k) {
            const float new_kth = top_k_tracker.top().distance;
            if (!std::isfinite(prev_kth_dist)) {
                prev_kth_dist = new_kth;
                stagnant_hops = 0;
            } else {
                const float scale = (std::max)(1.0f, std::abs(prev_kth_dist));
                const float delta = prev_kth_dist - new_kth;
                if (delta > options.min_improvement_ratio * scale) {
                    prev_kth_dist = new_kth;
                    stagnant_hops = 0;
                } else {
                    ++stagnant_hops;
                    if (stagnant_hops >= options.patience_hops) {
                        stopped_by_patience = true;
                        break;
                    }
                }
            }
        }
    }

    // Drain accepted results sorted closest-first
    std::vector<BeamCandidate> ordered(results.size());
    for (size_t i = results.size(); i > 0; --i) {
        ordered[i - 1] = results.top();
        results.pop();
    }

    const size_t limit = (std::min)(k, ordered.size());
    out_results.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
        const BeamCandidate& c = ordered[i];
        out_results.push_back(VectorSearchResult{
            index.node_ids_[c.node],
            static_cast<size_t>(c.node),
            finalize_metric_distance(metric, c.distance)
        });
    }

    std::stable_sort(
        out_results.begin(),
        out_results.end(),
        [](const VectorSearchResult& a, const VectorSearchResult& b) noexcept {
            if (a.distance != b.distance) {
                return a.distance < b.distance;
            }
            return a.id < b.id;
        });

    const auto t_end = std::chrono::steady_clock::now();

    if (out_trace != nullptr) {
        l0_step.exit_node = ordered.empty() ? l0_step.entry_node : ordered.front().node;
        l0_step.exit_distance = ordered.empty()
            ? l0_step.entry_distance
            : finalize_metric_distance(metric, ordered.front().distance);
        l0_step.distance_computations = total_evals - l0_evals_before;

        out_trace->layer0_entry_node = l0_step.entry_node;
        out_trace->effective_ef_used = current_ef;
        out_trace->hops_upper_layers = upper_hops_total;
        out_trace->hops_layer0 = l0_step.hops;
        out_trace->nodes_visited = upper_visited_total + l0_step.nodes_visited;
        out_trace->distance_computations = total_evals;
        out_trace->prefetch_hints_issued = total_prefetches;
        out_trace->predicate_evaluated = predicate_evals;
        out_trace->predicate_passed = predicate_passes;
        out_trace->stopped_by_patience = stopped_by_patience;
        out_trace->stopped_by_budget = budget_hit;
        out_trace->expanded_beam_for_filter = expanded_for_filter;
        out_trace->upper_descent_time_us =
            std::chrono::duration<double, std::micro>(t_after_upper - t_start).count();
        out_trace->layer0_beam_time_us =
            std::chrono::duration<double, std::micro>(t_end - t_after_upper).count();
        out_trace->total_time_us =
            std::chrono::duration<double, std::micro>(t_end - t_start).count();
        out_trace->layer_steps.push_back(l0_step);
    }

    return Status::OK();
}

Status HnswBeamSearcher::search(
    const HnswIndex& index,
    VectorSpan query,
    size_t k,
    std::vector<VectorSearchResult>& out_results,
    const HnswBeamSearchOptions& options,
    HnswBeamTrace* out_trace) const {
    return execute_search_impl(index, query, k, nullptr, out_results, options, out_trace);
}

Status HnswBeamSearcher::search_filtered(
    const HnswIndex& index,
    VectorSpan query,
    size_t k,
    const HnswFilterPredicate& predicate,
    std::vector<VectorSearchResult>& out_results,
    const HnswBeamSearchOptions& options,
    HnswBeamTrace* out_trace) const {
    const HnswFilterPredicate* pred_ptr = predicate ? &predicate : nullptr;
    return execute_search_impl(index, query, k, pred_ptr, out_results, options, out_trace);
}

Status HnswBeamSearcher::search_radius(
    const HnswIndex& index,
    VectorSpan query,
    float max_radius,
    std::vector<VectorSearchResult>& out_results,
    const HnswBeamSearchOptions& options,
    size_t max_results,
    HnswBeamTrace* out_trace) const {
    out_results.clear();
    if (out_trace != nullptr) {
        *out_trace = HnswBeamTrace{};
        out_trace->entry_level = index.max_level_;
        out_trace->initial_entry_node = index.entry_point_;
    }
    if (index.config_.dimensions == 0 || !visited_pool_) {
        return Status::InvalidArgument("HnswIndex or HnswBeamSearcher is not initialized");
    }
    if (query.empty() || query.dimensions() != index.config_.dimensions) {
        return Status::InvalidArgument("Query vector dimensions mismatch");
    }
    if (!query.is_finite()) {
        return Status::InvalidArgument("Query vector contains NaN or Inf");
    }
    if (!std::isfinite(max_radius)) {
        return Status::InvalidArgument("max_radius must be finite");
    }
    if (index.config_.metric == MetricType::L2Distance && max_radius < 0.0f) {
        return Status::InvalidArgument("max_radius must be >= 0 for L2Distance");
    }

    const size_t total_nodes = index.node_levels_.size();
    if (total_nodes == 0 || index.entry_point_ == HNSW_INVALID_NODE ||
        (!options.include_deleted && index.active_count() == 0)) {
        return Status::OK();
    }

    const auto t_start = std::chrono::steady_clock::now();
    const SimdBackend resolved = resolve_simd_backend(
        options.simd_backend == SimdBackend::Auto ? index.config_.simd_backend : options.simd_backend);
    const MetricType metric = index.config_.metric;
    const float internal_radius = (metric == MetricType::L2Distance)
        ? (max_radius * max_radius)
        : max_radius;
    const uint32_t beam_ef = (std::max)(
        32u,
        (options.ef_search == 0u) ? index.config_.default_ef_search : options.ef_search);
    const size_t eval_budget = options.max_distance_computations;

    size_t total_evals = 0;
    size_t total_prefetches = 0;
    bool budget_hit = false;

    auto eval_dist = [&](uint32_t node, float& out_d) noexcept -> bool {
        if (eval_budget > 0 && total_evals >= eval_budget) {
            budget_hit = true;
            return false;
        }
        out_d = index.eval_internal_distance(query, node, resolved);
        ++total_evals;
        return true;
    };

    uint32_t curr = index.entry_point_;
    float curr_dist = 0.0f;
    if (!eval_dist(curr, curr_dist)) {
        if (out_trace != nullptr) {
            out_trace->stopped_by_budget = true;
        }
        return Status::OK();
    }

    uint32_t upper_hops = 0;
    size_t upper_visited = 0;
    for (int32_t lc = index.max_level_; lc >= 1 && !budget_hit; --lc) {
        HnswLayerRouteStep step{};
        step.level = lc;
        step.entry_node = curr;
        step.entry_distance = finalize_metric_distance(metric, curr_dist);
        step.nodes_visited = 1;
        const size_t evals_before = total_evals;

        bool improved = true;
        while (improved && !budget_hit) {
            improved = false;
            const std::span<const uint32_t> nbrs = index.neighbors(curr, lc);
            for (uint32_t nb : nbrs) {
                float d = 0.0f;
                if (!eval_dist(nb, d)) {
                    break;
                }
                ++step.nodes_visited;
                if (d < curr_dist || (d == curr_dist && nb < curr)) {
                    curr_dist = d;
                    curr = nb;
                    improved = true;
                    ++step.hops;
                }
            }
        }
        step.exit_node = curr;
        step.exit_distance = finalize_metric_distance(metric, curr_dist);
        step.distance_computations = total_evals - evals_before;
        upper_hops += step.hops;
        upper_visited += step.nodes_visited;
        if (out_trace != nullptr) {
            out_trace->layer_steps.push_back(step);
        }
    }

    const auto t_after_upper = std::chrono::steady_clock::now();

    auto visited = visited_pool_->acquire(total_nodes);
    visited.mark(curr);

    std::priority_queue<BeamCandidate, std::vector<BeamCandidate>, BeamMinHeapCmp> candidates;
    std::priority_queue<BeamCandidate, std::vector<BeamCandidate>, BeamMaxHeapCmp> guide_beam;
    std::vector<BeamCandidate> in_radius;

    const BeamCandidate entry_cand{curr_dist, curr};
    candidates.push(entry_cand);
    guide_beam.push(entry_cand);
    if (curr_dist <= internal_radius &&
        (options.include_deleted || index.deleted_[curr] == 0u)) {
        in_radius.push_back(entry_cand);
    }

    HnswLayerRouteStep l0_step{};
    l0_step.level = 0;
    l0_step.entry_node = curr;
    l0_step.entry_distance = finalize_metric_distance(metric, curr_dist);
    l0_step.nodes_visited = 1;
    const size_t l0_evals_before = total_evals;

    while (!candidates.empty() && !budget_hit) {
        const BeamCandidate cur = candidates.top();
        candidates.pop();

        // Keep exploring while either within the radius ball OR within the guide beam
        const bool outside_radius = cur.distance > internal_radius;
        const bool outside_beam =
            (guide_beam.size() >= beam_ef) && BeamCloserFirst{}(guide_beam.top(), cur);
        if (outside_radius && outside_beam) {
            break;
        }

        ++l0_step.hops;
        const std::span<const uint32_t> nbrs = index.neighbors(cur.node, 0);
        const size_t deg = nbrs.size();
        for (size_t i = 0; i < deg; ++i) {
            if (options.enable_prefetch && i + 1 < deg && !visited.is_visited(nbrs[i + 1])) {
                prefetch_l1(index.vectors_.get_by_slot(static_cast<size_t>(nbrs[i + 1])).raw_data());
                ++total_prefetches;
            }
            const uint32_t nb = nbrs[i];
            if (visited.is_visited(nb)) {
                continue;
            }
            visited.mark(nb);
            ++l0_step.nodes_visited;

            float d = 0.0f;
            if (!eval_dist(nb, d)) {
                break;
            }

            const BeamCandidate cand{d, nb};
            const bool inside = (d <= internal_radius);
            const bool helps_beam =
                (guide_beam.size() < beam_ef) || BeamCloserFirst{}(cand, guide_beam.top());

            if (inside && (options.include_deleted || index.deleted_[nb] == 0u)) {
                in_radius.push_back(cand);
            }
            if (inside || helps_beam) {
                candidates.push(cand);
                if (helps_beam) {
                    guide_beam.push(cand);
                    if (guide_beam.size() > beam_ef) {
                        guide_beam.pop();
                    }
                }
            }
        }
    }

    out_results.reserve(in_radius.size());
    for (const auto& c : in_radius) {
        const float final_d = finalize_metric_distance(metric, c.distance);
        if (final_d <= max_radius) {
            out_results.push_back(VectorSearchResult{
                index.node_ids_[c.node],
                static_cast<size_t>(c.node),
                final_d
            });
        }
    }

    std::stable_sort(
        out_results.begin(),
        out_results.end(),
        [](const VectorSearchResult& a, const VectorSearchResult& b) noexcept {
            if (a.distance != b.distance) {
                return a.distance < b.distance;
            }
            return a.id < b.id;
        });

    if (max_results > 0 && out_results.size() > max_results) {
        out_results.resize(max_results);
    }

    const auto t_end = std::chrono::steady_clock::now();
    if (out_trace != nullptr) {
        l0_step.exit_node = out_results.empty()
            ? l0_step.entry_node
            : static_cast<uint32_t>(out_results.front().slot);
        l0_step.exit_distance = out_results.empty()
            ? l0_step.entry_distance
            : out_results.front().distance;
        l0_step.distance_computations = total_evals - l0_evals_before;

        out_trace->layer0_entry_node = l0_step.entry_node;
        out_trace->effective_ef_used = beam_ef;
        out_trace->hops_upper_layers = upper_hops;
        out_trace->hops_layer0 = l0_step.hops;
        out_trace->nodes_visited = upper_visited + l0_step.nodes_visited;
        out_trace->distance_computations = total_evals;
        out_trace->prefetch_hints_issued = total_prefetches;
        out_trace->stopped_by_budget = budget_hit;
        out_trace->upper_descent_time_us =
            std::chrono::duration<double, std::micro>(t_after_upper - t_start).count();
        out_trace->layer0_beam_time_us =
            std::chrono::duration<double, std::micro>(t_end - t_after_upper).count();
        out_trace->total_time_us =
            std::chrono::duration<double, std::micro>(t_end - t_start).count();
        out_trace->layer_steps.push_back(l0_step);
    }

    return Status::OK();
}

Status HnswBeamSearcher::search_and_rerank(
    const HnswIndex& index,
    const VectorTable& exact_vectors,
    VectorSpan query,
    size_t k,
    size_t rerank_candidates,
    std::vector<VectorSearchResult>& out_results,
    const HnswBeamSearchOptions& options,
    HnswBeamTrace* out_trace) const {
    return rerank_search_results(
        *this, index, exact_vectors, query, k, rerank_candidates, out_results, options, out_trace);
}

Status HnswBeamSearcher::search_and_rerank(
    const HnswIndex& index,
    const MMapVectorTable& exact_vectors,
    VectorSpan query,
    size_t k,
    size_t rerank_candidates,
    std::vector<VectorSearchResult>& out_results,
    const HnswBeamSearchOptions& options,
    HnswBeamTrace* out_trace) const {
    return rerank_search_results(
        *this, index, exact_vectors, query, k, rerank_candidates, out_results, options, out_trace);
}

Status HnswBeamSearcher::search_batch(
    const HnswIndex& index,
    const VectorTable& queries,
    size_t k,
    std::vector<std::vector<VectorSearchResult>>& out_results,
    const HnswBeamSearchOptions& options,
    size_t num_threads,
    HnswBatchSearchStats* out_stats) const {
    out_results.clear();
    if (out_stats != nullptr) {
        *out_stats = HnswBatchSearchStats{};
    }
    if (index.dimensions() == 0) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    if (queries.count() == 0) {
        return Status::OK();
    }
    if (queries.dimensions() != index.dimensions()) {
        return Status::InvalidArgument("Query VectorTable dimensions mismatch with HnswIndex");
    }

    const size_t q_count = queries.count();
    const size_t threads = (std::max)(
        size_t{1},
        (std::min)(q_count, num_threads == 0 ? size_t{1} : num_threads));

    out_results.resize(q_count);
    std::vector<HnswBeamTrace> traces(out_stats != nullptr ? q_count : 0);

    std::atomic<size_t> next_idx{0};
    std::mutex err_mu;
    Status first_error = Status::OK();

    const auto wall_t0 = std::chrono::steady_clock::now();

    auto worker = [&]() {
        while (true) {
            const size_t qi = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (qi >= q_count) {
                break;
            }
            HnswBeamTrace* tr = (out_stats != nullptr) ? &traces[qi] : nullptr;
            Status s = search(index, queries.get_by_slot(qi), k, out_results[qi], options, tr);
            if (!s.ok()) {
                std::lock_guard<std::mutex> lock(err_mu);
                if (first_error.ok()) {
                    first_error = std::move(s);
                }
                return;
            }
        }
    };

    if (threads == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(threads);
        for (size_t t = 0; t < threads; ++t) {
            pool.emplace_back(worker);
        }
        for (auto& th : pool) {
            th.join();
        }
    }

    const auto wall_t1 = std::chrono::steady_clock::now();
    if (!first_error.ok()) {
        out_results.clear();
        return first_error;
    }

    if (out_stats != nullptr) {
        const double wall_ms =
            std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
        std::vector<double> latencies;
        latencies.reserve(q_count);
        double lat_sum = 0.0;
        double hops_u = 0.0;
        double hops_0 = 0.0;
        double visited_sum = 0.0;
        double eval_sum = 0.0;

        for (const auto& tr : traces) {
            latencies.push_back(tr.total_time_us);
            lat_sum += tr.total_time_us;
            hops_u += static_cast<double>(tr.hops_upper_layers);
            hops_0 += static_cast<double>(tr.hops_layer0);
            visited_sum += static_cast<double>(tr.nodes_visited);
            eval_sum += static_cast<double>(tr.distance_computations);
        }

        const double denom = static_cast<double>(q_count);
        out_stats->query_count = q_count;
        out_stats->threads_used = threads;
        out_stats->total_wall_time_ms = wall_ms;
        out_stats->qps = (wall_ms > 0.0) ? (denom / (wall_ms / 1000.0)) : 0.0;
        out_stats->mean_latency_us = lat_sum / denom;
        out_stats->p50_latency_us = compute_percentile(latencies, 0.50);
        out_stats->p95_latency_us = compute_percentile(latencies, 0.95);
        out_stats->p99_latency_us = compute_percentile(latencies, 0.99);
        out_stats->avg_hops_upper = hops_u / denom;
        out_stats->avg_hops_layer0 = hops_0 / denom;
        out_stats->avg_nodes_visited = visited_sum / denom;
        out_stats->avg_distance_computations = eval_sum / denom;
    }

    return Status::OK();
}

// ============================================================================
// Standard ANN Benchmark Dataset I/O (.fvecs / .ivecs SIFT & GloVe Text)
// ============================================================================

Status load_fvecs(
    const std::filesystem::path& path,
    VectorTable& out_table,
    size_t max_vectors,
    VectorPrecision target_precision) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return Status::NotFound("fvecs file not found: " + path.string());
    }
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::IOError("Failed to stat fvecs file: " + ec.message());
    }
    if (file_size < 4) {
        return Status::Corruption("fvecs file too small to contain dimension header");
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::IOError("Failed to open fvecs file: " + path.string());
    }

    uint8_t dim_bytes[4];
    ifs.read(reinterpret_cast<char*>(dim_bytes), 4);
    if (!ifs.good()) {
        return Status::IOError("Failed to read fvecs dimension header");
    }
    const int32_t dim_i32 = read_i32_le(dim_bytes);
    if (dim_i32 <= 0 || static_cast<uint32_t>(dim_i32) > MAX_VECTOR_DIMENSIONS) {
        return Status::Corruption("Invalid fvecs vector dimension");
    }
    const uint32_t dims = static_cast<uint32_t>(dim_i32);
    const uint64_t record_bytes = 4ull + static_cast<uint64_t>(dims) * 4ull;
    if (file_size % record_bytes != 0ull) {
        return Status::Corruption("Truncated or misaligned fvecs file size");
    }

    const size_t total_records = static_cast<size_t>(file_size / record_bytes);
    const size_t to_read = (max_vectors > 0 && max_vectors < total_records)
        ? max_vectors
        : total_records;

    VectorTable tbl;
    Status s = VectorTable::create(dims, target_precision, tbl, to_read);
    if (!s.ok()) {
        return s;
    }

    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> rec_buf(static_cast<size_t>(record_bytes));
    std::vector<float> vec_buf(dims);

    for (size_t row = 0; row < to_read; ++row) {
        ifs.read(reinterpret_cast<char*>(rec_buf.data()),
                 static_cast<std::streamsize>(rec_buf.size()));
        if (!ifs.good()) {
            return Status::Corruption("Unexpected EOF while reading fvecs record");
        }
        const int32_t row_dim = read_i32_le(rec_buf.data());
        if (row_dim != dim_i32) {
            return Status::Corruption("Inconsistent dimension across fvecs records");
        }
        for (uint32_t d = 0; d < dims; ++d) {
            const float val = read_f32_le(rec_buf.data() + 4 + static_cast<size_t>(d) * 4);
            if (!std::isfinite(val)) {
                return Status::Corruption("Non-finite float detected in fvecs record");
            }
            vec_buf[d] = val;
        }
        s = tbl.append(static_cast<VectorId>(row), VectorSpan(vec_buf.data(), dims), 0);
        if (!s.ok()) {
            return s;
        }
    }

    out_table = std::move(tbl);
    return Status::OK();
}

Status save_fvecs(
    const std::filesystem::path& path,
    const VectorTable& table) {
    if (table.dimensions() == 0 || table.empty()) {
        return Status::InvalidArgument("Cannot save empty VectorTable to fvecs");
    }
    Status s = ensure_parent_dir(path);
    if (!s.ok()) {
        return s;
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::IOError("Failed to open fvecs file for writing: " + path.string());
    }

    const uint32_t dims = table.dimensions();
    std::vector<uint8_t> rec_buf(4 + static_cast<size_t>(dims) * 4);
    std::vector<float> fp32_tmp(dims);
    write_i32_le(rec_buf.data(), static_cast<int32_t>(dims));

    for (size_t i = 0; i < table.count(); ++i) {
        const VectorSpan v = table.get_by_slot(i);
        s = v.copy_as_fp32(fp32_tmp);
        if (!s.ok()) {
            return s;
        }
        for (uint32_t d = 0; d < dims; ++d) {
            write_f32_le(rec_buf.data() + 4 + static_cast<size_t>(d) * 4, fp32_tmp[d]);
        }
        ofs.write(reinterpret_cast<const char*>(rec_buf.data()),
                  static_cast<std::streamsize>(rec_buf.size()));
        if (!ofs.good()) {
            return Status::IOError("Failed writing fvecs record");
        }
    }
    ofs.flush();
    return ofs.good() ? Status::OK() : Status::IOError("Failed flushing fvecs file");
}

Status load_ivecs(
    const std::filesystem::path& path,
    std::vector<std::vector<VectorId>>& out_ground_truth,
    size_t max_queries) {
    out_ground_truth.clear();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return Status::NotFound("ivecs file not found: " + path.string());
    }
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::IOError("Failed to stat ivecs file: " + ec.message());
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::IOError("Failed to open ivecs file: " + path.string());
    }

    uint64_t consumed = 0;
    while (consumed < file_size) {
        if (max_queries > 0 && out_ground_truth.size() >= max_queries) {
            break;
        }
        if (file_size - consumed < 4) {
            return Status::Corruption("Truncated ivecs record header");
        }
        uint8_t k_bytes[4];
        ifs.read(reinterpret_cast<char*>(k_bytes), 4);
        if (!ifs.good()) {
            return Status::Corruption("Unexpected EOF reading ivecs k header");
        }
        consumed += 4;
        const int32_t k_i32 = read_i32_le(k_bytes);
        if (k_i32 < 0) {
            return Status::Corruption("Negative neighbor count in ivecs file");
        }
        const uint64_t payload_bytes = static_cast<uint64_t>(k_i32) * 4ull;
        if (payload_bytes > file_size - consumed) {
            return Status::Corruption("Truncated ivecs neighbor payload");
        }

        std::vector<uint8_t> raw(static_cast<size_t>(payload_bytes));
        if (!raw.empty()) {
            ifs.read(reinterpret_cast<char*>(raw.data()),
                     static_cast<std::streamsize>(raw.size()));
            if (!ifs.good()) {
                return Status::Corruption("Unexpected EOF reading ivecs payload");
            }
        }
        consumed += payload_bytes;

        std::vector<VectorId> row;
        row.reserve(static_cast<size_t>(k_i32));
        for (int32_t j = 0; j < k_i32; ++j) {
            const int32_t id = read_i32_le(raw.data() + static_cast<size_t>(j) * 4);
            if (id < 0) {
                return Status::Corruption("Negative neighbor ID in ivecs file");
            }
            row.push_back(static_cast<VectorId>(id));
        }
        out_ground_truth.push_back(std::move(row));
    }

    return Status::OK();
}

Status save_ivecs(
    const std::filesystem::path& path,
    const std::vector<std::vector<VectorId>>& ground_truth) {
    Status s = ensure_parent_dir(path);
    if (!s.ok()) {
        return s;
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::IOError("Failed to open ivecs file for writing: " + path.string());
    }

    std::vector<uint8_t> buf;
    for (const auto& row : ground_truth) {
        if (row.size() > static_cast<size_t>((std::numeric_limits<int32_t>::max)())) {
            return Status::InvalidArgument("ivecs row length overflows int32_t");
        }
        buf.resize(4 + row.size() * 4);
        write_i32_le(buf.data(), static_cast<int32_t>(row.size()));
        for (size_t j = 0; j < row.size(); ++j) {
            if (row[j] > static_cast<VectorId>((std::numeric_limits<int32_t>::max)())) {
                return Status::InvalidArgument("VectorId exceeds int32_t range for ivecs format");
            }
            write_i32_le(buf.data() + 4 + j * 4, static_cast<int32_t>(row[j]));
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size()));
        if (!ofs.good()) {
            return Status::IOError("Failed writing ivecs record");
        }
    }
    ofs.flush();
    return ofs.good() ? Status::OK() : Status::IOError("Failed flushing ivecs file");
}

Status load_glove_txt(
    const std::filesystem::path& path,
    VectorTable& out_table,
    std::vector<std::string>* out_tokens,
    size_t max_vectors,
    bool unit_normalize,
    VectorPrecision target_precision) {
    if (out_tokens != nullptr) {
        out_tokens->clear();
    }
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return Status::NotFound("GloVe file not found: " + path.string());
    }

    std::ifstream ifs(path);
    if (!ifs) {
        return Status::IOError("Failed to open GloVe text file: " + path.string());
    }

    VectorTable tbl;
    bool initialized = false;
    uint32_t expected_dims = 0;
    std::vector<float> vals;
    std::string line;
    size_t row_idx = 0;

    while (std::getline(ifs, line)) {
        if (max_vectors > 0 && row_idx >= max_vectors) {
            break;
        }
        if (line.empty()) {
            continue;
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }

        std::istringstream iss(line);
        std::string token;
        if (!(iss >> token)) {
            continue;
        }

        vals.clear();
        std::string field;
        while (iss >> field) {
            try {
                size_t consumed_chars = 0;
                const float v = std::stof(field, &consumed_chars);
                if (consumed_chars != field.size() || !std::isfinite(v)) {
                    return Status::Corruption("Invalid non-finite float in GloVe file");
                }
                vals.push_back(v);
            } catch (...) {
                return Status::Corruption("Malformed float field in GloVe file");
            }
        }

        if (vals.empty() || vals.size() > MAX_VECTOR_DIMENSIONS) {
            return Status::Corruption("Invalid GloVe embedding dimensionality");
        }
        if (!initialized) {
            expected_dims = static_cast<uint32_t>(vals.size());
            Status s = VectorTable::create(
                expected_dims, target_precision, tbl, max_vectors > 0 ? max_vectors : 256);
            if (!s.ok()) {
                return s;
            }
            initialized = true;
        } else if (vals.size() != static_cast<size_t>(expected_dims)) {
            return Status::Corruption("Inconsistent embedding dimensions in GloVe file");
        }

        if (unit_normalize) {
            const float norm = normalize_l2(std::span<float>(vals.data(), vals.size()));
            if (norm <= 0.0f) {
                return Status::Corruption("Zero-norm vector encountered while normalizing GloVe file");
            }
        }

        Status s = tbl.append(
            static_cast<VectorId>(row_idx),
            VectorSpan(vals.data(), expected_dims),
            0);
        if (!s.ok()) {
            return s;
        }
        if (out_tokens != nullptr) {
            out_tokens->push_back(std::move(token));
        }
        ++row_idx;
    }

    if (!initialized) {
        return Status::Corruption("GloVe file contains no valid embedding rows");
    }

    out_table = std::move(tbl);
    return Status::OK();
}

Status save_glove_txt(
    const std::filesystem::path& path,
    const VectorTable& table,
    const std::vector<std::string>* tokens) {
    if (table.dimensions() == 0 || table.empty()) {
        return Status::InvalidArgument("Cannot save empty VectorTable to GloVe text");
    }
    if (tokens != nullptr && tokens->size() != table.count()) {
        return Status::InvalidArgument("tokens vector size mismatch with VectorTable");
    }
    Status s = ensure_parent_dir(path);
    if (!s.ok()) {
        return s;
    }

    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs) {
        return Status::IOError("Failed to open GloVe text file for writing: " + path.string());
    }
    ofs << std::setprecision(7);

    const uint32_t dims = table.dimensions();
    std::vector<float> fp32_tmp(dims);
    for (size_t i = 0; i < table.count(); ++i) {
        const VectorSpan v = table.get_by_slot(i);
        s = v.copy_as_fp32(fp32_tmp);
        if (!s.ok()) {
            return s;
        }
        if (tokens != nullptr) {
            ofs << (*tokens)[i];
        } else {
            ofs << "tok_" << table.id_at(i);
        }
        for (uint32_t d = 0; d < dims; ++d) {
            ofs << ' ' << fp32_tmp[d];
        }
        ofs << '\n';
        if (!ofs.good()) {
            return Status::IOError("Failed writing GloVe row");
        }
    }
    ofs.flush();
    return ofs.good() ? Status::OK() : Status::IOError("Failed flushing GloVe file");
}

// ============================================================================
// Deterministic SIFT-128 & GloVe-100 Manifold Generators
// ============================================================================

Status generate_sift_like_dataset(
    const SiftDatasetSpec& spec,
    VectorTable& out_base,
    VectorTable& out_queries) {
    if (spec.dimensions == 0 || spec.dimensions > MAX_VECTOR_DIMENSIONS) {
        return Status::InvalidArgument("SiftDatasetSpec dimensions out of range");
    }
    if (spec.num_base == 0 || spec.num_clusters == 0) {
        return Status::InvalidArgument("SiftDatasetSpec num_base and num_clusters must be >= 1");
    }

    DeterministicRng rng(spec.seed);
    const uint32_t D = spec.dimensions;
    const size_t C = spec.num_clusters;

    // Visual-word centroids modeled after SIFT orientation histograms (peaked, non-negative)
    std::vector<std::vector<float>> centroids(C, std::vector<float>(D, 0.0f));
    std::vector<double> cdf(C, 0.0);
    double weight_sum = 0.0;

    for (size_t c = 0; c < C; ++c) {
        double sq_norm = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            const double u = rng.next_unit_open();
            const float val = static_cast<float>(std::pow(u, 2.2) * 180.0);
            centroids[c][d] = val;
            sq_norm += static_cast<double>(val) * static_cast<double>(val);
        }
        // Rescale descriptors near canonical SIFT norm (~512.0)
        const double inv = (sq_norm > 0.0) ? (512.0 / std::sqrt(sq_norm)) : 1.0;
        for (uint32_t d = 0; d < D; ++d) {
            centroids[c][d] = static_cast<float>(
                (std::min)(240.0, centroids[c][d] * inv));
        }

        // Zipfian visual-word frequency distribution
        const double w = 1.0 / std::pow(static_cast<double>(c) + 3.0, 0.65);
        weight_sum += w;
        cdf[c] = weight_sum;
    }
    for (size_t c = 0; c < C; ++c) {
        cdf[c] /= weight_sum;
    }

    auto sample_cluster = [&]() noexcept -> size_t {
        const double u = rng.next_unit_open();
        const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        if (it == cdf.end()) {
            return C - 1;
        }
        return static_cast<size_t>(it - cdf.begin());
    };

    VectorTable base_tbl;
    Status s = VectorTable::create(D, VectorPrecision::FP32, base_tbl, spec.num_base);
    if (!s.ok()) return s;

    std::vector<float> buf(D);
    for (size_t i = 0; i < spec.num_base; ++i) {
        const size_t c = (i < C) ? i : sample_cluster();
        for (uint32_t d = 0; d < D; ++d) {
            const float raw = centroids[c][d] + rng.next_normal() * spec.intra_cluster_std;
            const float clamped = (std::min)(255.0f, (std::max)(0.0f, raw));
            buf[d] = std::round(clamped);
        }
        s = base_tbl.append(
            static_cast<VectorId>(i),
            VectorSpan(buf.data(), D),
            static_cast<Timestamp>(1730000000ull + i));
        if (!s.ok()) return s;
    }

    VectorTable query_tbl;
    s = VectorTable::create(D, VectorPrecision::FP32, query_tbl, spec.num_queries);
    if (!s.ok()) return s;

    for (size_t q = 0; q < spec.num_queries; ++q) {
        const size_t anchor = static_cast<size_t>(rng.next_u64() % spec.num_base);
        const VectorSpan anchor_v = base_tbl.get_by_slot(anchor);
        for (uint32_t d = 0; d < D; ++d) {
            const float raw = anchor_v[d] + rng.next_normal() * spec.query_noise_std;
            const float clamped = (std::min)(255.0f, (std::max)(0.0f, raw));
            buf[d] = std::round(clamped);
        }
        s = query_tbl.append(
            static_cast<VectorId>(q),
            VectorSpan(buf.data(), D),
            static_cast<Timestamp>(q));
        if (!s.ok()) return s;
    }

    out_base = std::move(base_tbl);
    out_queries = std::move(query_tbl);
    return Status::OK();
}

Status generate_glove_like_dataset(
    const GloveDatasetSpec& spec,
    VectorTable& out_base,
    VectorTable& out_queries) {
    if (spec.dimensions == 0 || spec.dimensions > MAX_VECTOR_DIMENSIONS) {
        return Status::InvalidArgument("GloveDatasetSpec dimensions out of range");
    }
    if (spec.num_base == 0 || spec.num_topics == 0) {
        return Status::InvalidArgument("GloveDatasetSpec num_base and num_topics must be >= 1");
    }

    DeterministicRng rng(spec.seed);
    const uint32_t D = spec.dimensions;
    const size_t T = spec.num_topics;

    // Anisotropic singular-value spectrum (mimics real GloVe principal-component decay)
    std::vector<float> axis_scale(D, 1.0f);
    for (uint32_t d = 0; d < D; ++d) {
        axis_scale[d] = static_cast<float>(
            std::pow(static_cast<double>(d) + 1.0, -static_cast<double>(spec.spectrum_decay)));
    }

    std::vector<std::vector<float>> topics(T, std::vector<float>(D, 0.0f));
    std::vector<double> cdf(T, 0.0);
    double weight_sum = 0.0;
    for (size_t t = 0; t < T; ++t) {
        for (uint32_t d = 0; d < D; ++d) {
            topics[t][d] = rng.next_normal() * axis_scale[d];
        }
        (void)normalize_l2(std::span<float>(topics[t].data(), D));

        const double w = 1.0 / std::pow(static_cast<double>(t) + 2.0, 0.70);
        weight_sum += w;
        cdf[t] = weight_sum;
    }
    for (size_t t = 0; t < T; ++t) {
        cdf[t] /= weight_sum;
    }

    auto sample_topic = [&]() noexcept -> size_t {
        const double u = rng.next_unit_open();
        const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        if (it == cdf.end()) {
            return T - 1;
        }
        return static_cast<size_t>(it - cdf.begin());
    };

    VectorTable base_tbl;
    Status s = VectorTable::create(D, VectorPrecision::FP32, base_tbl, spec.num_base);
    if (!s.ok()) return s;

    std::vector<float> buf(D);
    for (size_t i = 0; i < spec.num_base; ++i) {
        const size_t t1 = (i < T) ? i : sample_topic();
        const size_t t2 = sample_topic();
        for (uint32_t d = 0; d < D; ++d) {
            buf[d] = 0.88f * topics[t1][d] + 0.12f * topics[t2][d] +
                     rng.next_normal() * spec.intra_topic_std * axis_scale[d];
        }
        if (spec.unit_normalize) {
            if (normalize_l2(std::span<float>(buf.data(), D)) <= 0.0f) {
                buf[0] = 1.0f;
            }
        }
        s = base_tbl.append(
            static_cast<VectorId>(i),
            VectorSpan(buf.data(), D),
            static_cast<Timestamp>(1731000000ull + i));
        if (!s.ok()) return s;
    }

    VectorTable query_tbl;
    s = VectorTable::create(D, VectorPrecision::FP32, query_tbl, spec.num_queries);
    if (!s.ok()) return s;

    for (size_t q = 0; q < spec.num_queries; ++q) {
        const size_t anchor = static_cast<size_t>(rng.next_u64() % spec.num_base);
        const size_t secondary = sample_topic();
        const VectorSpan anchor_v = base_tbl.get_by_slot(anchor);
        for (uint32_t d = 0; d < D; ++d) {
            buf[d] = 0.85f * anchor_v[d] + 0.15f * topics[secondary][d] +
                     rng.next_normal() * spec.query_noise_std * axis_scale[d];
        }
        if (spec.unit_normalize) {
            if (normalize_l2(std::span<float>(buf.data(), D)) <= 0.0f) {
                buf[0] = 1.0f;
            }
        }
        s = query_tbl.append(
            static_cast<VectorId>(q),
            VectorSpan(buf.data(), D),
            static_cast<Timestamp>(q));
        if (!s.ok()) return s;
    }

    out_base = std::move(base_tbl);
    out_queries = std::move(query_tbl);
    return Status::OK();
}

// ============================================================================
// Recall@k Evaluation & efSearch Pareto Benchmark Suite
// ============================================================================

Status compute_exact_ground_truth(
    const VectorTable& base_table,
    const VectorTable& queries,
    size_t k,
    MetricType metric,
    std::vector<GroundTruthRow>& out_truth,
    SimdBackend backend) {
    out_truth.clear();
    if (base_table.dimensions() == 0 || queries.dimensions() != base_table.dimensions()) {
        return Status::InvalidArgument("Base and query VectorTable dimensions mismatch");
    }
    if (k == 0) {
        return Status::InvalidArgument("k must be >= 1 for ground truth evaluation");
    }

    out_truth.resize(queries.count());
    std::vector<VectorSearchResult> hits;
    for (size_t qi = 0; qi < queries.count(); ++qi) {
        Status s = exact_knn_search(base_table, queries.get_by_slot(qi), k, metric, hits, backend);
        if (!s.ok()) {
            out_truth.clear();
            return s;
        }
        GroundTruthRow& row = out_truth[qi];
        row.ids.reserve(hits.size());
        row.distances.reserve(hits.size());
        for (const auto& h : hits) {
            row.ids.push_back(h.id);
            row.distances.push_back(h.distance);
        }
    }
    return Status::OK();
}

double evaluate_recall_at_k(
    const GroundTruthRow& truth,
    const std::vector<VectorSearchResult>& approx,
    size_t k,
    float distance_tie_eps) noexcept {
    const size_t effective_k = (std::min)(k, truth.ids.size());
    if (effective_k == 0) {
        return 1.0;
    }
    const size_t check_n = (std::min)(effective_k, approx.size());
    const float kth_truth_dist =
        (!truth.distances.empty() && effective_k <= truth.distances.size())
            ? truth.distances[effective_k - 1]
            : -(std::numeric_limits<float>::infinity)();

    size_t hits = 0;
    for (size_t i = 0; i < check_n; ++i) {
        const VectorId id = approx[i].id;
        bool duplicate = false;
        for (size_t prev = 0; prev < i; ++prev) {
            if (approx[prev].id == id) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            continue;
        }
        bool matched = false;
        for (size_t j = 0; j < effective_k; ++j) {
            if (truth.ids[j] == id) {
                matched = true;
                break;
            }
        }
        if (!matched && std::isfinite(kth_truth_dist) &&
            approx[i].distance <= kth_truth_dist + distance_tie_eps) {
            matched = true;
        }
        if (matched) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(effective_k);
}

double evaluate_recall_at_k_ids(
    const std::vector<VectorId>& truth_ids,
    const std::vector<VectorSearchResult>& approx,
    size_t k) noexcept {
    const size_t effective_k = (std::min)(k, truth_ids.size());
    if (effective_k == 0) {
        return 1.0;
    }
    const size_t check_n = (std::min)(effective_k, approx.size());
    size_t hits = 0;
    for (size_t i = 0; i < check_n; ++i) {
        const VectorId id = approx[i].id;
        bool duplicate = false;
        for (size_t prev = 0; prev < i; ++prev) {
            if (approx[prev].id == id) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            continue;
        }
        for (size_t j = 0; j < effective_k; ++j) {
            if (id == truth_ids[j]) {
                ++hits;
                break;
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(effective_k);
}

double evaluate_distance_ratio(
    const GroundTruthRow& truth,
    const std::vector<VectorSearchResult>& approx,
    size_t k,
    MetricType metric) noexcept {
    const size_t n = (std::min)(k, (std::min)(truth.distances.size(), approx.size()));
    if (n == 0) {
        return 1.0;
    }
    if (metric == MetricType::DotProduct) {
        // DotProduct distances can cross 0; report 1.0 + mean normalized gap
        double gap_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double scale = (std::max)(1.0, std::abs(static_cast<double>(truth.distances[i])));
            const double diff = (std::max)(
                0.0, static_cast<double>(approx[i].distance) - static_cast<double>(truth.distances[i]));
            gap_sum += 1.0 + (diff / scale);
        }
        return gap_sum / static_cast<double>(n);
    }

    double ratio_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double gt_d = static_cast<double>(truth.distances[i]);
        const double ap_d = static_cast<double>(approx[i].distance);
        if (gt_d <= 1e-6) {
            ratio_sum += (ap_d <= 1e-6) ? 1.0 : (1.0 + ap_d);
        } else {
            ratio_sum += (std::max)(1.0, ap_d / gt_d);
        }
    }
    return ratio_sum / static_cast<double>(n);
}

Status run_hnsw_recall_benchmark(
    const HnswBeamSearcher& searcher,
    const HnswIndex& index,
    const VectorTable& queries,
    const std::vector<GroundTruthRow>& ground_truth,
    size_t k,
    const std::vector<uint32_t>& ef_values,
    const std::string& dataset_name,
    HnswBenchmarkReport& out_report,
    const HnswBeamSearchOptions& base_options,
    size_t num_threads) {
    out_report = HnswBenchmarkReport{};
    if (index.dimensions() == 0) {
        return Status::InvalidArgument("HnswIndex is not initialized");
    }
    if (queries.empty() || queries.dimensions() != index.dimensions()) {
        return Status::InvalidArgument("Invalid queries VectorTable for benchmark");
    }
    if (ground_truth.size() != queries.count()) {
        return Status::InvalidArgument("ground_truth size must match queries.count()");
    }
    if (k == 0 || ef_values.empty()) {
        return Status::InvalidArgument("k and ef_values must be non-empty");
    }

    out_report.dataset_name = dataset_name;
    out_report.metric = index.config().metric;
    out_report.dimensions = index.dimensions();
    out_report.base_count = index.active_count();
    out_report.query_count = queries.count();
    out_report.k = k;
    out_report.max_m = index.max_m();
    out_report.ef_construction = index.config().ef_construction;
    out_report.points.reserve(ef_values.size());

    const size_t q_count = queries.count();
    std::vector<std::vector<VectorSearchResult>> batch_out;

    for (uint32_t ef : ef_values) {
        HnswBeamSearchOptions opts = base_options;
        opts.ef_search = ef;

        HnswBatchSearchStats stats{};
        Status s = searcher.search_batch(index, queries, k, batch_out, opts, num_threads, &stats);
        if (!s.ok()) {
            return s;
        }

        double recall1_sum = 0.0;
        double recallk_sum = 0.0;
        double dist_ratio_sum = 0.0;

        for (size_t qi = 0; qi < q_count; ++qi) {
            recall1_sum += evaluate_recall_at_k(ground_truth[qi], batch_out[qi], 1);
            recallk_sum += evaluate_recall_at_k(ground_truth[qi], batch_out[qi], k);
            dist_ratio_sum += evaluate_distance_ratio(
                ground_truth[qi], batch_out[qi], k, index.config().metric);
        }

        const double denom = static_cast<double>(q_count);
        HnswRecallSweepPoint pt{};
        pt.ef_search = static_cast<uint32_t>((std::max)(static_cast<size_t>(ef), k));
        pt.k = k;
        pt.recall_at_1 = recall1_sum / denom;
        pt.recall_at_k = recallk_sum / denom;
        pt.mean_distance_ratio = dist_ratio_sum / denom;
        pt.qps = stats.qps;
        pt.mean_latency_us = stats.mean_latency_us;
        pt.p50_latency_us = stats.p50_latency_us;
        pt.p95_latency_us = stats.p95_latency_us;
        pt.p99_latency_us = stats.p99_latency_us;
        pt.avg_hops_upper = stats.avg_hops_upper;
        pt.avg_hops_layer0 = stats.avg_hops_layer0;
        pt.avg_nodes_visited = stats.avg_nodes_visited;
        pt.avg_distance_computations = stats.avg_distance_computations;
        pt.eval_pruning_speedup = (stats.avg_distance_computations > 0.0)
            ? (static_cast<double>(index.active_count()) / stats.avg_distance_computations)
            : 1.0;

        out_report.points.push_back(pt);
    }

    return Status::OK();
}

std::string format_hnsw_benchmark_report(const HnswBenchmarkReport& report) {
    std::ostringstream oss;
    oss << "=== HNSW Greedy Beam Search Recall@" << report.k << " Benchmark: "
        << report.dataset_name << " ===\n"
        << "  Dataset : N=" << report.base_count
        << ", D=" << report.dimensions
        << ", Q=" << report.query_count
        << ", Metric=" << metric_type_name(report.metric)
        << ", M=" << report.max_m
        << ", efC=" << report.ef_construction;
    if (report.build_time_ms > 0.0) {
        oss << ", Build=" << std::fixed << std::setprecision(1) << report.build_time_ms << " ms";
    }
    oss << "\n"
        << "  efSearch | Recall@1 | Recall@" << std::left << std::setw(2) << report.k
        << " | DistRatio |   AvgEvals | Pruning |  Mean(us) |   p99(us) |      QPS\n"
        << "  ---------+----------+-----------+-----------+------------+---------+-----------+-----------+---------\n";

    oss << std::right << std::fixed;
    for (const auto& pt : report.points) {
        oss << "  " << std::setw(8) << pt.ef_search
            << " | " << std::setw(8) << std::setprecision(4) << pt.recall_at_1
            << " | " << std::setw(9) << std::setprecision(4) << pt.recall_at_k
            << " | " << std::setw(9) << std::setprecision(4) << pt.mean_distance_ratio
            << " | " << std::setw(10) << std::setprecision(1) << pt.avg_distance_computations
            << " | " << std::setw(6) << std::setprecision(2) << pt.eval_pruning_speedup << "x"
            << " | " << std::setw(9) << std::setprecision(1) << pt.mean_latency_us
            << " | " << std::setw(9) << std::setprecision(1) << pt.p99_latency_us
            << " | " << std::setw(8) << std::setprecision(0) << pt.qps
            << "\n";
    }
    return oss.str();
}

} // namespace vortex
