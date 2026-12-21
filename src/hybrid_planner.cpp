#include "vortex/hybrid_planner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <thread>
#include <unordered_set>
#include <utility>

namespace vortex {

namespace {

using SteadyClock = std::chrono::steady_clock;

[[nodiscard]] bool is_valid_metric_type(MetricType metric) noexcept {
    return metric == MetricType::L2Distance ||
           metric == MetricType::CosineSimilarity ||
           metric == MetricType::DotProduct;
}

[[nodiscard]] bool is_valid_strategy(HybridExecutionStrategy strategy) noexcept {
    switch (strategy) {
        case HybridExecutionStrategy::Auto:
        case HybridExecutionStrategy::PreFilterExactScan:
        case HybridExecutionStrategy::FilteredHnswBeam:
        case HybridExecutionStrategy::PostFilterHnsw:
        case HybridExecutionStrategy::FilteredIvfPq:
        case HybridExecutionStrategy::TimeSeriesDrivenJoin:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] bool is_valid_score_mode(HybridScoreMode mode) noexcept {
    switch (mode) {
        case HybridScoreMode::VectorDistanceOnly:
        case HybridScoreMode::TemporalDecayFusion:
        case HybridScoreMode::MetricWeightFusion:
        case HybridScoreMode::ReciprocalRankFusion:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] std::vector<uint64_t> unique_sorted_series(std::span<const uint64_t> series_ids) {
    std::vector<uint64_t> result(series_ids.begin(), series_ids.end());
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

struct ByTimeOrder {
    bool operator()(const TemporalVectorEntry& a, const TemporalVectorEntry& b) const noexcept {
        if (a.timestamp != b.timestamp) {
            return a.timestamp < b.timestamp;
        }
        return a.vector_id < b.vector_id;
    }
};

struct BySeriesTimeOrder {
    bool operator()(const TemporalVectorEntry& a, const TemporalVectorEntry& b) const noexcept {
        if (a.series_id != b.series_id) {
            return a.series_id < b.series_id;
        }
        if (a.timestamp != b.timestamp) {
            return a.timestamp < b.timestamp;
        }
        return a.vector_id < b.vector_id;
    }
};

struct DistanceResultBetterFirst {
    bool operator()(const HybridSearchResult& a, const HybridSearchResult& b) const noexcept {
        if (a.vector_distance != b.vector_distance) {
            return a.vector_distance < b.vector_distance;
        }
        return a.vector_id < b.vector_id;
    }
};

struct DistanceResultWorstFirst {
    bool operator()(const HybridSearchResult& a, const HybridSearchResult& b) const noexcept {
        return DistanceResultBetterFirst{}(a, b);
    }
};

struct HybridScoreBetterFirst {
    bool operator()(const HybridSearchResult& a, const HybridSearchResult& b) const noexcept {
        if (a.hybrid_score != b.hybrid_score) {
            return a.hybrid_score < b.hybrid_score;
        }
        if (a.vector_distance != b.vector_distance) {
            return a.vector_distance < b.vector_distance;
        }
        return a.vector_id < b.vector_id;
    }
};

[[nodiscard]] bool passes_tag_and_custom_filters(
    const HybridQuery& query,
    const TemporalVectorEntry& meta) {
    if ((meta.tag_bits & query.required_tag_mask) != query.required_tag_mask) {
        return false;
    }
    if ((meta.tag_bits & query.excluded_tag_mask) != 0u) {
        return false;
    }
    if (query.custom_predicate &&
        !query.custom_predicate(meta.vector_id, meta.series_id, meta.timestamp, meta.tag_bits)) {
        return false;
    }
    return true;
}

[[nodiscard]] bool series_in_sorted_list(
    uint64_t series_id,
    const std::vector<uint64_t>& sorted_series) noexcept {
    if (sorted_series.empty()) {
        return true;
    }
    return std::binary_search(sorted_series.begin(), sorted_series.end(), series_id);
}

[[nodiscard]] size_t effective_candidate_target(const HybridQuery& query, const HybridQueryPlan& plan) noexcept {
    size_t target = query.top_k;
    if (query.scoring.mode != HybridScoreMode::VectorDistanceOnly) {
        target = (std::max)(target * 4u, static_cast<size_t>(64));
    }
    if (plan.planned_rerank_candidates > target) {
        target = plan.planned_rerank_candidates;
    }
    if (plan.total_active_vectors > 0) {
        target = (std::min)(target, plan.total_active_vectors);
    }
    return target;
}

} // namespace

// ============================================================================
// Name Helpers
// ============================================================================

const char* hybrid_strategy_name(HybridExecutionStrategy strategy) noexcept {
    switch (strategy) {
        case HybridExecutionStrategy::Auto:                 return "Auto";
        case HybridExecutionStrategy::PreFilterExactScan:   return "PreFilterExactScan";
        case HybridExecutionStrategy::FilteredHnswBeam:     return "FilteredHnswBeam";
        case HybridExecutionStrategy::PostFilterHnsw:       return "PostFilterHnsw";
        case HybridExecutionStrategy::FilteredIvfPq:        return "FilteredIvfPq";
        case HybridExecutionStrategy::TimeSeriesDrivenJoin: return "TimeSeriesDrivenJoin";
        default:                                            return "Unknown";
    }
}

const char* hybrid_score_mode_name(HybridScoreMode mode) noexcept {
    switch (mode) {
        case HybridScoreMode::VectorDistanceOnly:   return "VectorDistanceOnly";
        case HybridScoreMode::TemporalDecayFusion:  return "TemporalDecayFusion";
        case HybridScoreMode::MetricWeightFusion:   return "MetricWeightFusion";
        case HybridScoreMode::ReciprocalRankFusion: return "ReciprocalRankFusion";
        default:                                    return "Unknown";
    }
}

// ============================================================================
// TemporalIndex Implementation
// ============================================================================

void TemporalIndex::clear() {
    std::lock_guard<std::mutex> lock(sort_mutex_);
    id_to_entry_.clear();
    by_time_.clear();
    by_series_time_.clear();
    distinct_series_.clear();
    min_timestamp_ = 0;
    max_timestamp_ = 0;
    dirty_.store(false, std::memory_order_release);
}

void TemporalIndex::reserve(size_t capacity) {
    std::lock_guard<std::mutex> lock(sort_mutex_);
    id_to_entry_.reserve(capacity);
    by_time_.reserve(capacity);
    by_series_time_.reserve(capacity);
}

void TemporalIndex::upsert(const TemporalVectorEntry& entry) {
    std::lock_guard<std::mutex> lock(sort_mutex_);
    id_to_entry_[entry.vector_id] = entry;
    dirty_.store(true, std::memory_order_release);
}

bool TemporalIndex::remove(VectorId id) {
    std::lock_guard<std::mutex> lock(sort_mutex_);
    const size_t erased = id_to_entry_.erase(id);
    if (erased > 0) {
        dirty_.store(true, std::memory_order_release);
        return true;
    }
    return false;
}

Status TemporalIndex::set_metadata(VectorId id, uint64_t series_id, uint64_t tag_bits) {
    std::lock_guard<std::mutex> lock(sort_mutex_);
    auto it = id_to_entry_.find(id);
    if (it == id_to_entry_.end()) {
        return Status::NotFound("VectorId not found in TemporalIndex");
    }
    it->second.series_id = series_id;
    it->second.tag_bits = tag_bits;
    dirty_.store(true, std::memory_order_release);
    return Status::OK();
}

Status TemporalIndex::build_from(
    const VectorTable& table,
    const SeriesMapper& series_mapper,
    const TagMapper& tag_mapper) {
    std::lock_guard<std::mutex> lock(sort_mutex_);
    id_to_entry_.clear();
    const size_t n = table.count();
    id_to_entry_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const VectorId id = table.id_at(i);
        const Timestamp ts = table.timestamp_at(i);
        TemporalVectorEntry entry{};
        entry.timestamp = ts;
        entry.series_id = series_mapper ? series_mapper(id, ts) : 0u;
        entry.vector_id = id;
        entry.storage_slot = static_cast<uint32_t>(i);
        entry.tag_bits = tag_mapper ? tag_mapper(id, ts) : 0u;
        id_to_entry_[id] = entry;
    }
    rebuild_sorted_locked();
    return Status::OK();
}

Status TemporalIndex::build_from(
    const MMapVectorTable& table,
    const SeriesMapper& series_mapper,
    const TagMapper& tag_mapper) {
    std::lock_guard<std::mutex> lock(sort_mutex_);
    id_to_entry_.clear();
    const size_t n = table.count();
    id_to_entry_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const VectorId id = table.id_at(i);
        const Timestamp ts = table.timestamp_at(i);
        TemporalVectorEntry entry{};
        entry.timestamp = ts;
        entry.series_id = series_mapper ? series_mapper(id, ts) : 0u;
        entry.vector_id = id;
        entry.storage_slot = static_cast<uint32_t>(i);
        entry.tag_bits = tag_mapper ? tag_mapper(id, ts) : 0u;
        id_to_entry_[id] = entry;
    }
    rebuild_sorted_locked();
    return Status::OK();
}

Status TemporalIndex::build_from(
    const HnswIndex& index,
    const SeriesMapper& series_mapper,
    const TagMapper& tag_mapper) {
    std::lock_guard<std::mutex> lock(sort_mutex_);
    id_to_entry_.clear();
    const size_t total = index.total_nodes();
    id_to_entry_.reserve(index.active_count());
    for (size_t u = 0; u < total; ++u) {
        const uint32_t node = static_cast<uint32_t>(u);
        if (index.is_node_deleted(node)) {
            continue;
        }
        const VectorId id = index.id_of_node(node);
        const Timestamp ts = index.timestamp_of_node(node);
        TemporalVectorEntry entry{};
        entry.timestamp = ts;
        entry.series_id = series_mapper ? series_mapper(id, ts) : 0u;
        entry.vector_id = id;
        entry.storage_slot = node;
        entry.tag_bits = tag_mapper ? tag_mapper(id, ts) : 0u;
        id_to_entry_[id] = entry;
    }
    rebuild_sorted_locked();
    return Status::OK();
}

Status TemporalIndex::build_from(
    const IvfPqIndex& index,
    const SeriesMapper& series_mapper,
    const TagMapper& tag_mapper) {
    std::lock_guard<std::mutex> lock(sort_mutex_);
    id_to_entry_.clear();
    id_to_entry_.reserve(index.count());
    const uint32_t nlists = index.num_lists();
    for (uint32_t list_id = 0; list_id < nlists; ++list_id) {
        const auto ids = index.list_ids(list_id);
        const auto timestamps = index.list_timestamps(list_id);
        const size_t sz = (std::min)(ids.size(), timestamps.size());
        for (size_t i = 0; i < sz; ++i) {
            const VectorId id = ids[i];
            const Timestamp ts = timestamps[i];
            TemporalVectorEntry entry{};
            entry.timestamp = ts;
            entry.series_id = series_mapper ? series_mapper(id, ts) : 0u;
            entry.vector_id = id;
            entry.storage_slot = list_id;
            entry.tag_bits = tag_mapper ? tag_mapper(id, ts) : 0u;
            id_to_entry_[id] = entry;
        }
    }
    rebuild_sorted_locked();
    return Status::OK();
}

void TemporalIndex::rebuild_sorted_locked() const {
    by_time_.clear();
    by_time_.reserve(id_to_entry_.size());
    for (const auto& kv : id_to_entry_) {
        by_time_.push_back(kv.second);
    }
    std::sort(by_time_.begin(), by_time_.end(), ByTimeOrder{});

    by_series_time_ = by_time_;
    std::sort(by_series_time_.begin(), by_series_time_.end(), BySeriesTimeOrder{});

    distinct_series_.clear();
    if (!by_series_time_.empty()) {
        min_timestamp_ = by_time_.front().timestamp;
        max_timestamp_ = by_time_.back().timestamp;
        uint64_t prev_sid = by_series_time_.front().series_id;
        distinct_series_.push_back(prev_sid);
        for (size_t i = 1; i < by_series_time_.size(); ++i) {
            if (by_series_time_[i].series_id != prev_sid) {
                prev_sid = by_series_time_[i].series_id;
                distinct_series_.push_back(prev_sid);
            }
        }
    } else {
        min_timestamp_ = 0;
        max_timestamp_ = 0;
    }

    dirty_.store(false, std::memory_order_release);
}

void TemporalIndex::ensure_sorted() const {
    if (!dirty_.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(sort_mutex_);
    if (dirty_.load(std::memory_order_relaxed)) {
        rebuild_sorted_locked();
    }
}

size_t TemporalIndex::count_in_window(
    const TemporalWindow& window,
    std::span<const uint64_t> series_ids) const {
    ensure_sorted();
    Timestamp lo = 0;
    Timestamp hi = 0;
    if (!window.normalize(lo, hi) || by_time_.empty()) {
        return 0;
    }

    if (series_ids.empty()) {
        if (hi < min_timestamp_ || lo > max_timestamp_) {
            return 0;
        }
        const TemporalVectorEntry lo_key{lo, 0u, 0u, 0u, 0u};
        const TemporalVectorEntry hi_key{hi, 0u, (std::numeric_limits<VectorId>::max)(), 0u, 0u};
        const auto it_lo = std::lower_bound(by_time_.begin(), by_time_.end(), lo_key, ByTimeOrder{});
        const auto it_hi = std::upper_bound(it_lo, by_time_.end(), hi_key, ByTimeOrder{});
        return static_cast<size_t>(std::distance(it_lo, it_hi));
    }

    const std::vector<uint64_t> uniq_series = unique_sorted_series(series_ids);
    size_t total = 0;
    for (uint64_t sid : uniq_series) {
        const TemporalVectorEntry lo_key{lo, sid, 0u, 0u, 0u};
        const TemporalVectorEntry hi_key{hi, sid, (std::numeric_limits<VectorId>::max)(), 0u, 0u};
        const auto it_lo = std::lower_bound(
            by_series_time_.begin(), by_series_time_.end(), lo_key, BySeriesTimeOrder{});
        const auto it_hi = std::upper_bound(
            it_lo, by_series_time_.end(), hi_key, BySeriesTimeOrder{});
        total += static_cast<size_t>(std::distance(it_lo, it_hi));
    }
    return total;
}

void TemporalIndex::collect_in_window(
    const TemporalWindow& window,
    std::span<const uint64_t> series_ids,
    std::vector<TemporalVectorEntry>& out,
    size_t max_entries) const {
    out.clear();
    ensure_sorted();
    Timestamp lo = 0;
    Timestamp hi = 0;
    if (!window.normalize(lo, hi) || by_time_.empty()) {
        return;
    }

    if (series_ids.empty()) {
        if (hi < min_timestamp_ || lo > max_timestamp_) {
            return;
        }
        const TemporalVectorEntry lo_key{lo, 0u, 0u, 0u, 0u};
        const TemporalVectorEntry hi_key{hi, 0u, (std::numeric_limits<VectorId>::max)(), 0u, 0u};
        const auto it_lo = std::lower_bound(by_time_.begin(), by_time_.end(), lo_key, ByTimeOrder{});
        const auto it_hi = std::upper_bound(it_lo, by_time_.end(), hi_key, ByTimeOrder{});
        const size_t avail = static_cast<size_t>(std::distance(it_lo, it_hi));
        const size_t take = (max_entries > 0 && max_entries < avail) ? max_entries : avail;
        out.assign(it_lo, it_lo + static_cast<std::ptrdiff_t>(take));
        return;
    }

    const std::vector<uint64_t> uniq_series = unique_sorted_series(series_ids);
    for (uint64_t sid : uniq_series) {
        const TemporalVectorEntry lo_key{lo, sid, 0u, 0u, 0u};
        const TemporalVectorEntry hi_key{hi, sid, (std::numeric_limits<VectorId>::max)(), 0u, 0u};
        const auto it_lo = std::lower_bound(
            by_series_time_.begin(), by_series_time_.end(), lo_key, BySeriesTimeOrder{});
        const auto it_hi = std::upper_bound(
            it_lo, by_series_time_.end(), hi_key, BySeriesTimeOrder{});
        for (auto it = it_lo; it != it_hi; ++it) {
            out.push_back(*it);
            if (max_entries > 0 && out.size() >= max_entries) {
                return;
            }
        }
    }
}

void TemporalIndex::collect_in_windows(
    std::span<const TemporalWindow> disjoint_windows,
    std::span<const uint64_t> series_ids,
    std::vector<TemporalVectorEntry>& out) const {
    out.clear();
    ensure_sorted();
    if (disjoint_windows.empty() || by_time_.empty()) {
        return;
    }

    std::unordered_set<VectorId> seen;
    std::vector<TemporalVectorEntry> chunk;
    for (const auto& win : disjoint_windows) {
        collect_in_window(win, series_ids, chunk, 0);
        for (const auto& entry : chunk) {
            if (seen.insert(entry.vector_id).second) {
                out.push_back(entry);
            }
        }
    }
}

void TemporalIndex::sample_in_window(
    const TemporalWindow& window,
    std::span<const uint64_t> series_ids,
    size_t max_samples,
    std::vector<TemporalVectorEntry>& out) const {
    out.clear();
    if (max_samples == 0) {
        return;
    }
    ensure_sorted();
    Timestamp lo = 0;
    Timestamp hi = 0;
    if (!window.normalize(lo, hi) || by_time_.empty()) {
        return;
    }

    if (series_ids.empty()) {
        if (hi < min_timestamp_ || lo > max_timestamp_) {
            return;
        }
        const TemporalVectorEntry lo_key{lo, 0u, 0u, 0u, 0u};
        const TemporalVectorEntry hi_key{hi, 0u, (std::numeric_limits<VectorId>::max)(), 0u, 0u};
        const auto it_lo = std::lower_bound(by_time_.begin(), by_time_.end(), lo_key, ByTimeOrder{});
        const auto it_hi = std::upper_bound(it_lo, by_time_.end(), hi_key, ByTimeOrder{});
        const size_t n = static_cast<size_t>(std::distance(it_lo, it_hi));
        if (n == 0) {
            return;
        }
        const size_t count = (std::min)(max_samples, n);
        out.reserve(count);
        if (count == 1) {
            out.push_back(*(it_lo + static_cast<std::ptrdiff_t>(n / 2)));
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            const size_t offset = (i * (n - 1)) / (count - 1);
            out.push_back(*(it_lo + static_cast<std::ptrdiff_t>(offset)));
        }
        return;
    }

    const std::vector<uint64_t> uniq_series = unique_sorted_series(series_ids);
    struct Slice {
        std::vector<TemporalVectorEntry>::const_iterator lo_it;
        size_t count;
    };
    std::vector<Slice> slices;
    size_t total = 0;
    for (uint64_t sid : uniq_series) {
        const TemporalVectorEntry lo_key{lo, sid, 0u, 0u, 0u};
        const TemporalVectorEntry hi_key{hi, sid, (std::numeric_limits<VectorId>::max)(), 0u, 0u};
        const auto it_lo = std::lower_bound(
            by_series_time_.begin(), by_series_time_.end(), lo_key, BySeriesTimeOrder{});
        const auto it_hi = std::upper_bound(
            it_lo, by_series_time_.end(), hi_key, BySeriesTimeOrder{});
        const size_t cnt = static_cast<size_t>(std::distance(it_lo, it_hi));
        if (cnt > 0) {
            slices.push_back(Slice{it_lo, cnt});
            total += cnt;
        }
    }
    if (total == 0) {
        return;
    }

    const size_t count = (std::min)(max_samples, total);
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t global_idx = (count == 1) ? (total / 2) : ((i * (total - 1)) / (count - 1));
        size_t rem = global_idx;
        for (const auto& s : slices) {
            if (rem < s.count) {
                out.push_back(*(s.lo_it + static_cast<std::ptrdiff_t>(rem)));
                break;
            }
            rem -= s.count;
        }
    }
}

void TemporalIndex::find_by_series_timestamp(
    uint64_t series_id,
    Timestamp ts,
    std::vector<TemporalVectorEntry>& out) const {
    out.clear();
    ensure_sorted();
    if (by_series_time_.empty()) {
        return;
    }
    const TemporalVectorEntry lo_key{ts, series_id, 0u, 0u, 0u};
    const TemporalVectorEntry hi_key{ts, series_id, (std::numeric_limits<VectorId>::max)(), 0u, 0u};
    const auto it_lo = std::lower_bound(
        by_series_time_.begin(), by_series_time_.end(), lo_key, BySeriesTimeOrder{});
    const auto it_hi = std::upper_bound(
        it_lo, by_series_time_.end(), hi_key, BySeriesTimeOrder{});
    out.assign(it_lo, it_hi);
}

bool TemporalIndex::find_metadata(VectorId id, TemporalVectorEntry& out) const noexcept {
    auto it = id_to_entry_.find(id);
    if (it == id_to_entry_.end()) {
        return false;
    }
    out = it->second;
    return true;
}

std::vector<uint64_t> TemporalIndex::distinct_series_ids() const {
    ensure_sorted();
    return distinct_series_;
}

size_t TemporalIndex::size() const noexcept {
    return id_to_entry_.size();
}

TemporalIndexStats TemporalIndex::stats() const {
    ensure_sorted();
    TemporalIndexStats st{};
    st.total_entries = by_time_.size();
    st.distinct_series = distinct_series_.size();
    st.min_timestamp = min_timestamp_;
    st.max_timestamp = max_timestamp_;
    st.is_sorted = !dirty_.load(std::memory_order_acquire);
    return st;
}

// ============================================================================
// HybridQueryPlanner — Lifecycle, Source Introspection & Metadata
// ============================================================================

HybridQueryPlanner::HybridQueryPlanner(
    HybridPlannerSources sources,
    HybridCostModel cost_model)
    : sources_(sources),
      cost_model_(cost_model) {
    (void)rebuild_temporal_index();
}

Status HybridQueryPlanner::rebuild_temporal_index(
    const SeriesMapper& series_mapper,
    const TagMapper& tag_mapper) {
    temporal_index_.clear();
    if (sources_.hnsw_index != nullptr) {
        return temporal_index_.build_from(*sources_.hnsw_index, series_mapper, tag_mapper);
    }
    if (sources_.vector_table != nullptr) {
        return temporal_index_.build_from(*sources_.vector_table, series_mapper, tag_mapper);
    }
    if (sources_.mmap_vector_table != nullptr && sources_.mmap_vector_table->is_open()) {
        return temporal_index_.build_from(*sources_.mmap_vector_table, series_mapper, tag_mapper);
    }
    if (sources_.ivf_pq_index != nullptr && sources_.ivf_pq_index->is_trained()) {
        return temporal_index_.build_from(*sources_.ivf_pq_index, series_mapper, tag_mapper);
    }
    return Status::OK();
}

Status HybridQueryPlanner::register_vector_metadata(
    VectorId id,
    uint64_t series_id,
    uint64_t tag_bits) {
    return temporal_index_.set_metadata(id, series_id, tag_bits);
}

void HybridQueryPlanner::upsert_temporal_entry(const TemporalVectorEntry& entry) {
    temporal_index_.upsert(entry);
}

bool HybridQueryPlanner::remove_temporal_entry(VectorId id) {
    return temporal_index_.remove(id);
}

uint32_t HybridQueryPlanner::vector_dimensions() const noexcept {
    if (sources_.hnsw_index != nullptr) {
        return sources_.hnsw_index->dimensions();
    }
    if (sources_.vector_table != nullptr) {
        return sources_.vector_table->dimensions();
    }
    if (sources_.mmap_vector_table != nullptr && sources_.mmap_vector_table->is_open()) {
        return sources_.mmap_vector_table->dimensions();
    }
    if (sources_.ivf_pq_index != nullptr) {
        return sources_.ivf_pq_index->dimensions();
    }
    return 0u;
}

MetricType HybridQueryPlanner::default_metric() const noexcept {
    if (sources_.hnsw_index != nullptr) {
        return sources_.hnsw_index->config().metric;
    }
    if (sources_.ivf_pq_index != nullptr) {
        return sources_.ivf_pq_index->config().metric;
    }
    return MetricType::L2Distance;
}

bool HybridQueryPlanner::has_exact_vector_access() const noexcept {
    return sources_.vector_table != nullptr ||
           (sources_.mmap_vector_table != nullptr && sources_.mmap_vector_table->is_open()) ||
           sources_.hnsw_index != nullptr;
}

bool HybridQueryPlanner::ActiveRollupFilterState::match(
    uint64_t series_id,
    Timestamp ts,
    double& out_rollup_val) const noexcept {
    if (!active) {
        return true;
    }
    const auto it = windows_by_series.find(series_id);
    if (it == windows_by_series.end() || it->second.empty()) {
        return false;
    }
    const auto& wins = it->second;
    // Binary search for the last window with start_ts <= ts (windows are sorted & disjoint)
    size_t lo = 0;
    size_t hi = wins.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (wins[mid].start_ts <= ts) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) {
        return false;
    }
    const auto& w = wins[lo - 1];
    if (ts >= w.start_ts && ts <= w.end_ts) {
        out_rollup_val = w.aggregate_value;
        return true;
    }
    return false;
}

// ============================================================================
// Validation & Helper Lookups
// ============================================================================

Status HybridQueryPlanner::validate_query(const HybridQuery& query) const {
    const uint32_t dims = vector_dimensions();
    if (dims == 0u) {
        return Status::InvalidArgument(
            "HybridQueryPlanner requires at least one initialized vector source");
    }
    if (query.query_vector.empty()) {
        return Status::InvalidArgument("HybridQuery query_vector must not be empty");
    }
    if (query.query_vector.dimensions() != dims) {
        return Status::InvalidArgument("HybridQuery query_vector dimensions mismatch");
    }
    if (!query.query_vector.is_finite()) {
        return Status::InvalidArgument("HybridQuery query_vector contains NaN or Inf");
    }

    const MetricType effective_metric = query.override_metric ? query.metric : default_metric();
    if (!is_valid_metric_type(effective_metric)) {
        return Status::InvalidArgument("Invalid MetricType in HybridQuery");
    }
    if (!is_valid_strategy(query.strategy)) {
        return Status::InvalidArgument("Invalid HybridExecutionStrategy");
    }
    if (!is_valid_score_mode(query.scoring.mode)) {
        return Status::InvalidArgument("Invalid HybridScoreMode");
    }
    if (std::isnan(query.max_distance)) {
        return Status::InvalidArgument("HybridQuery max_distance must not be NaN");
    }

    if (query.metric_filter.enabled) {
        if (sources_.query_engine == nullptr) {
            return Status::InvalidArgument(
                "MetricValuePredicate requires an attached QueryEngine");
        }
        if (query.metric_filter.has_min_value && query.metric_filter.has_max_value &&
            query.metric_filter.min_value > query.metric_filter.max_value) {
            return Status::InvalidArgument(
                "MetricValuePredicate min_value cannot exceed max_value");
        }
    }

    if (query.rollup_filter.enabled) {
        if (sources_.rollup_engine == nullptr) {
            return Status::InvalidArgument(
                "RollupWindowPredicate requires an attached RollupEngine");
        }
        Status rs = query.rollup_filter.rollup.validate();
        if (!rs.ok()) {
            return rs;
        }
        if (query.rollup_filter.has_min_aggregate && query.rollup_filter.has_max_aggregate &&
            query.rollup_filter.min_aggregate > query.rollup_filter.max_aggregate) {
            return Status::InvalidArgument(
                "RollupWindowPredicate min_aggregate cannot exceed max_aggregate");
        }
    }

    if (query.scoring.mode == HybridScoreMode::TemporalDecayFusion) {
        if (std::isnan(query.scoring.temporal_weight) ||
            query.scoring.temporal_weight < 0.0 || query.scoring.temporal_weight > 1.0) {
            return Status::InvalidArgument("temporal_weight must be in [0.0, 1.0]");
        }
        if (!(query.scoring.decay_half_life > 0.0) || !std::isfinite(query.scoring.decay_half_life)) {
            return Status::InvalidArgument("decay_half_life must be finite and > 0");
        }
    } else if (query.scoring.mode == HybridScoreMode::MetricWeightFusion) {
        if (std::isnan(query.scoring.metric_weight) ||
            query.scoring.metric_weight < 0.0 || query.scoring.metric_weight > 1.0) {
            return Status::InvalidArgument("metric_weight must be in [0.0, 1.0]");
        }
    } else if (query.scoring.mode == HybridScoreMode::ReciprocalRankFusion) {
        if (!(query.scoring.rrf_k > 0.0) || !std::isfinite(query.scoring.rrf_k)) {
            return Status::InvalidArgument("rrf_k must be finite and > 0");
        }
    }

    // Explicit strategy compatibility validation
    if (query.strategy == HybridExecutionStrategy::PreFilterExactScan) {
        if (!has_exact_vector_access()) {
            return Status::InvalidArgument(
                "PreFilterExactScan requires VectorTable, MMapVectorTable, or HnswIndex");
        }
    } else if (query.strategy == HybridExecutionStrategy::FilteredHnswBeam ||
               query.strategy == HybridExecutionStrategy::PostFilterHnsw) {
        if (sources_.hnsw_index == nullptr) {
            return Status::InvalidArgument(
                "HNSW strategy requires an attached HnswIndex");
        }
        if (effective_metric != sources_.hnsw_index->config().metric) {
            return Status::InvalidArgument(
                "HNSW strategy metric does not match HnswIndex configured metric");
        }
    } else if (query.strategy == HybridExecutionStrategy::FilteredIvfPq) {
        if (sources_.ivf_pq_index == nullptr || !sources_.ivf_pq_index->is_trained()) {
            return Status::InvalidArgument(
                "FilteredIvfPq requires a trained IvfPqIndex");
        }
    } else if (query.strategy == HybridExecutionStrategy::TimeSeriesDrivenJoin) {
        if (sources_.query_engine == nullptr) {
            return Status::InvalidArgument(
                "TimeSeriesDrivenJoin requires an attached QueryEngine");
        }
        if (!has_exact_vector_access()) {
            return Status::InvalidArgument(
                "TimeSeriesDrivenJoin requires an exact vector source for SIMD ranking");
        }
    }

    return Status::OK();
}

bool HybridQueryPlanner::fetch_exact_vector(
    VectorId id,
    uint32_t slot_hint,
    VectorSpan& out_span,
    size_t& out_resolved_slot) const noexcept {
    // 1. Prefer in-memory FP32/FP16 VectorTable
    if (sources_.vector_table != nullptr) {
        const VectorTable& vt = *sources_.vector_table;
        if (slot_hint < vt.count() && vt.id_at(slot_hint) == id) {
            out_span = vt.get_by_slot(slot_hint);
            out_resolved_slot = slot_hint;
            return !out_span.empty();
        }
        size_t slot = 0;
        if (vt.find_slot(id, slot).ok()) {
            out_span = vt.get_by_slot(slot);
            out_resolved_slot = slot;
            return !out_span.empty();
        }
    }

    // 2. Fallback to zero-copy MMapVectorTable
    if (sources_.mmap_vector_table != nullptr && sources_.mmap_vector_table->is_open()) {
        const MMapVectorTable& mt = *sources_.mmap_vector_table;
        if (slot_hint < mt.count() && mt.id_at(slot_hint) == id) {
            out_span = mt.get_by_slot(slot_hint);
            out_resolved_slot = slot_hint;
            return !out_span.empty();
        }
        if (mt.get(id, out_span).ok()) {
            out_resolved_slot = slot_hint;
            return !out_span.empty();
        }
    }

    // 3. Fallback to HnswIndex internal aligned VectorTable (skipping soft-deleted nodes)
    if (sources_.hnsw_index != nullptr) {
        const HnswIndex& hi = *sources_.hnsw_index;
        if (slot_hint < hi.total_nodes() &&
            !hi.is_node_deleted(slot_hint) &&
            hi.id_of_node(slot_hint) == id) {
            out_span = hi.get_vector_by_node(slot_hint);
            out_resolved_slot = slot_hint;
            return !out_span.empty();
        }
        uint32_t node = HNSW_INVALID_NODE;
        if (hi.find_internal_id(id, node).ok() && !hi.is_node_deleted(node)) {
            out_span = hi.get_vector_by_node(node);
            out_resolved_slot = node;
            return !out_span.empty();
        }
    }

    return false;
}

bool HybridQueryPlanner::decode_lsm_metric(
    std::string_view raw,
    ValueEncoding encoding,
    const std::function<bool(std::string_view, double&)>& custom_decoder,
    double& out_value) const {
    switch (encoding) {
        case ValueEncoding::Float64LE:
            return decode_float64_le(raw, out_value);
        case ValueEncoding::Float32LE:
            return decode_float32_le(raw, out_value);
        case ValueEncoding::AsciiDecimal:
            return decode_ascii_double(raw, out_value);
        case ValueEncoding::Custom:
            return custom_decoder ? custom_decoder(raw, out_value) : false;
        default:
            return false;
    }
}

Status HybridQueryPlanner::evaluate_rollup_windows(
    const HybridQuery& query,
    ActiveRollupFilterState& out_state) const {
    out_state = ActiveRollupFilterState{};
    if (!query.rollup_filter.enabled) {
        return Status::OK();
    }
    out_state.active = true;

    const TemporalIndexStats tstats = temporal_index_.stats();
    Timestamp range_lo = tstats.min_timestamp;
    Timestamp range_hi = tstats.max_timestamp;
    if (query.has_time_window) {
        if (!query.time_window.normalize(range_lo, range_hi)) {
            return Status::OK();
        }
    } else if (tstats.total_entries == 0) {
        return Status::OK();
    }

    std::vector<uint64_t> target_series = query.series_ids.empty()
        ? temporal_index_.distinct_series_ids()
        : unique_sorted_series(query.series_ids);
    if (target_series.empty()) {
        return Status::OK();
    }

    RollupQueryOptions rq{};
    rq.rollup = query.rollup_filter.rollup;
    rq.read_options = query.rollup_filter.read_options;
    rq.encoding = query.rollup_filter.encoding;
    rq.custom_decoder = query.rollup_filter.custom_decoder;
    rq.align_to_range_start = query.rollup_filter.align_to_range_start;
    rq.start_inclusive = true;
    rq.end_inclusive = true;

    std::vector<RollupBucket> buckets;
    RollupTrace rtrace{};
    Status s = sources_.rollup_engine->rollup_multi_series(
        target_series, range_lo, range_hi, rq, buckets, &rtrace);
    if (!s.ok()) {
        return s;
    }

    out_state.buckets_evaluated = buckets.size();

    // Collect qualifying buckets per series, clamped to [range_lo, range_hi],
    // converting half-open [window_start, window_end) to inclusive [lo, hi].
    std::unordered_map<uint64_t, std::vector<QualifyingRollupWindow>> raw_by_series;
    constexpr Timestamp kMaxTs = (std::numeric_limits<Timestamp>::max)();

    for (const auto& b : buckets) {
        const double val = b.metric(query.rollup_filter.metric);
        if (!query.rollup_filter.matches(val)) {
            continue;
        }
        Timestamp w_lo = (std::max)(b.window_start, range_lo);
        Timestamp w_hi = (b.window_end == kMaxTs)
            ? kMaxTs
            : (b.window_end > 0 ? b.window_end - 1 : 0);
        w_hi = (std::min)(w_hi, range_hi);
        if (w_lo > w_hi) {
            continue;
        }
        raw_by_series[b.series_id].push_back(
            QualifyingRollupWindow{b.series_id, w_lo, w_hi, val});
        ++out_state.windows_matched;
    }

    // Merge overlapping sliding rollup windows per series into sorted disjoint intervals
    // while retaining the strongest aggregate value over merged intervals.
    for (auto& kv : raw_by_series) {
        auto& vec = kv.second;
        std::sort(vec.begin(), vec.end(),
            [](const QualifyingRollupWindow& a, const QualifyingRollupWindow& b) {
                if (a.start_ts != b.start_ts) return a.start_ts < b.start_ts;
                return a.end_ts < b.end_ts;
            });

        std::vector<QualifyingRollupWindow> merged;
        merged.reserve(vec.size());
        for (const auto& w : vec) {
            if (merged.empty() || w.start_ts > merged.back().end_ts) {
                merged.push_back(w);
            } else {
                if (w.end_ts > merged.back().end_ts) {
                    merged.back().end_ts = w.end_ts;
                }
                if (query.scoring.prefer_higher_metric) {
                    merged.back().aggregate_value =
                        (std::max)(merged.back().aggregate_value, w.aggregate_value);
                } else {
                    merged.back().aggregate_value =
                        (std::min)(merged.back().aggregate_value, w.aggregate_value);
                }
            }
        }
        out_state.windows_by_series.emplace(kv.first, std::move(merged));
    }

    return Status::OK();
}

// ============================================================================
// Cost-Based Query Optimizer (explain)
// ============================================================================

Status HybridQueryPlanner::explain(
    const HybridQuery& query,
    HybridQueryPlan& out_plan) const {
    out_plan = HybridQueryPlan{};

    Status vs = validate_query(query);
    if (!vs.ok()) {
        return vs;
    }

    temporal_index_.ensure_sorted();

    const uint32_t dims = vector_dimensions();
    const MetricType effective_metric = query.override_metric ? query.metric : default_metric();
    const size_t total_active = temporal_index_.size();

    out_plan.effective_metric = effective_metric;
    out_plan.dimensions = dims;
    out_plan.total_active_vectors = total_active;
    out_plan.uses_lsm_metric_filter = query.metric_filter.enabled;
    out_plan.uses_rollup_window_filter = query.rollup_filter.enabled;

    TemporalWindow eff_window{};
    if (query.has_time_window) {
        eff_window = query.time_window;
    }

    Timestamp norm_lo = 0;
    Timestamp norm_hi = 0;
    const bool valid_interval = eff_window.normalize(norm_lo, norm_hi);
    const size_t temporal_cands =
        (valid_interval && total_active > 0)
            ? temporal_index_.count_in_window(eff_window, query.series_ids)
            : 0u;

    out_plan.temporal_candidate_count = temporal_cands;

    // Short-circuit immediately on empty index, empty window, or top_k == 0
    if (query.top_k == 0 || total_active == 0 || temporal_cands == 0) {
        out_plan.temporal_selectivity = 0.0;
        out_plan.estimated_combined_selectivity = 0.0;
        out_plan.short_circuit_empty = true;
        out_plan.chosen_strategy = (query.strategy == HybridExecutionStrategy::Auto)
            ? HybridExecutionStrategy::PreFilterExactScan
            : query.strategy;
        out_plan.chosen_cost = 0.0;
        if (query.top_k == 0) {
            out_plan.rationale = "Short-circuit: top_k == 0 (zero work required)";
        } else if (total_active == 0) {
            out_plan.rationale = "Short-circuit: vector index is empty";
        } else {
            out_plan.rationale =
                "Short-circuit: 0 indexed vectors fall inside temporal/series window";
        }
        return Status::OK();
    }

    const double temporal_sel =
        (std::min)(1.0, static_cast<double>(temporal_cands) / static_cast<double>(total_active));
    double combined_sel = temporal_sel;

    const bool has_extra_meta_filter =
        (query.required_tag_mask != 0u) ||
        (query.excluded_tag_mask != 0u) ||
        static_cast<bool>(query.custom_predicate);
    if (has_extra_meta_filter) {
        combined_sel *= cost_model_.tag_filter_default_selectivity;
    }
    if (query.metric_filter.enabled || query.rollup_filter.enabled) {
        combined_sel *= cost_model_.metric_filter_default_selectivity;
    }
    const double min_sel = 1.0 / static_cast<double>(total_active);
    combined_sel = (std::max)(min_sel, (std::min)(1.0, combined_sel));

    out_plan.temporal_selectivity = temporal_sel;
    out_plan.estimated_combined_selectivity = combined_sel;

    const double c_dist = static_cast<double>(dims) * cost_model_.dist_eval_cost_per_dim;
    const double log2_n = std::log2(static_cast<double>(total_active) + 1.0);
    const double log2_k = std::log2(static_cast<double>(query.top_k) + 2.0);

    // Determine whether two-stage exact re-ranking is beneficial (e.g., FP16 HNSW + FP32 VectorTable,
    // or IVF-PQ + exact table)
    const bool has_external_exact_table =
        sources_.vector_table != nullptr ||
        (sources_.mmap_vector_table != nullptr && sources_.mmap_vector_table->is_open());
    const bool hnsw_is_fp16_with_fp32_table =
        sources_.hnsw_index != nullptr &&
        sources_.hnsw_index->config().storage_precision == VectorPrecision::FP16 &&
        sources_.vector_table != nullptr &&
        sources_.vector_table->precision() == VectorPrecision::FP32;

    const size_t base_k_for_scoring =
        (query.scoring.mode != HybridScoreMode::VectorDistanceOnly)
            ? (std::max)(query.top_k * 4u, static_cast<size_t>(64))
            : query.top_k;

    const uint32_t base_ef = [&]() -> uint32_t {
        uint32_t ef = query.ef_search;
        if (ef == 0u && sources_.hnsw_index != nullptr) {
            ef = sources_.hnsw_index->config().default_ef_search;
        }
        if (ef == 0u) {
            ef = 64u;
        }
        return static_cast<uint32_t>((std::max)(static_cast<size_t>(ef), base_k_for_scoring));
    }();

    const uint32_t planned_filtered_ef = static_cast<uint32_t>((std::min)(
        static_cast<double>(total_active),
        (std::max)(
            static_cast<double>(base_ef),
            std::ceil(static_cast<double>(base_k_for_scoring) /
                      (std::max)(combined_sel, 0.02) * 1.35))));

    const size_t planned_post_oversample = static_cast<size_t>((std::min)(
        static_cast<double>(total_active),
        (std::max)(
            static_cast<double>(base_k_for_scoring),
            std::ceil(static_cast<double>(base_k_for_scoring) /
                      (std::max)(combined_sel, 0.5) *
                      (std::max)(1.0, query.post_filter_oversample_factor)))));

    uint32_t planned_nprobe = 0u;
    if (sources_.ivf_pq_index != nullptr && sources_.ivf_pq_index->is_trained()) {
        const uint32_t nlists = sources_.ivf_pq_index->num_lists();
        const uint32_t def_nprobe = query.ivf_nprobe > 0u
            ? query.ivf_nprobe
            : sources_.ivf_pq_index->config().default_nprobe;
        const double adaptive_mult =
            (query.ivf_nprobe > 0u)
                ? 1.0
                : (1.0 / (std::max)(0.25, std::sqrt(combined_sel)));
        planned_nprobe = static_cast<uint32_t>((std::min)(
            static_cast<double>(nlists),
            (std::max)(1.0, std::ceil(static_cast<double>(def_nprobe) * adaptive_mult))));
    }

    size_t planned_rerank = query.rerank_candidates;
    if (planned_rerank == 0u && has_external_exact_table &&
        (hnsw_is_fp16_with_fp32_table || sources_.hnsw_index == nullptr)) {
        planned_rerank = (std::min)(total_active, (std::max)(base_k_for_scoring * 4u, static_cast<size_t>(32)));
    }

    out_plan.planned_ef_search = planned_filtered_ef;
    out_plan.planned_ivf_nprobe = planned_nprobe;
    out_plan.planned_oversample_k = planned_post_oversample;
    out_plan.planned_rerank_candidates = planned_rerank;

    // ------------------------------------------------------------------------
    // Evaluate all 5 physical execution strategies
    // ------------------------------------------------------------------------
    std::vector<StrategyCostEstimate> estimates;
    estimates.reserve(5);

    // 1. PreFilterExactScan
    {
        StrategyCostEstimate est{};
        est.strategy = HybridExecutionStrategy::PreFilterExactScan;
        if (!has_exact_vector_access()) {
            est.eligible = false;
            est.note = "No exact vector storage (VectorTable/MMapVectorTable/HnswIndex) attached";
        } else {
            est.eligible = true;
            est.estimated_distance_evals = temporal_cands;
            double cost = log2_n * 4.0 +
                          static_cast<double>(temporal_cands) * (c_dist + 1.5 * log2_k);
            if (query.metric_filter.enabled) {
                cost += static_cast<double>(temporal_cands) * cost_model_.lsm_point_lookup_cost;
            }
            if (temporal_cands <= cost_model_.pre_filter_exact_threshold &&
                !query.metric_filter.enabled) {
                // Slight exactness preference inside the L1/L2 sweet-spot threshold
                cost *= 0.80;
            }
            est.estimated_cost = cost;
            est.note = "Exact 100%-recall SIMD scan over " +
                       std::to_string(temporal_cands) + " temporal candidates";
        }
        estimates.push_back(std::move(est));
    }

    // 2. FilteredHnswBeam
    {
        StrategyCostEstimate est{};
        est.strategy = HybridExecutionStrategy::FilteredHnswBeam;
        if (sources_.hnsw_index == nullptr) {
            est.eligible = false;
            est.note = "No HnswIndex attached";
        } else if (effective_metric != sources_.hnsw_index->config().metric) {
            est.eligible = false;
            est.note = std::string("HNSW metric mismatch (") +
                       metric_type_name(sources_.hnsw_index->config().metric) + " != " +
                       metric_type_name(effective_metric) + ")";
        } else {
            est.eligible = true;
            const double M = (std::max)(2.0, static_cast<double>(sources_.hnsw_index->max_m()));
            const double log_m_n = std::log(static_cast<double>(total_active) + 1.0) / std::log(M);
            const double upper_evals = log_m_n * M * 0.75;
            const double l0_evals =
                static_cast<double>(planned_filtered_ef) * (std::min)(M * 0.45, 5.5);
            const double raw_evals =
                (std::min)(static_cast<double>(total_active), upper_evals + l0_evals);

            const double cutoff = cost_model_.pre_filter_selectivity_cutoff;
            const double bridge_mult =
                (combined_sel < cutoff)
                    ? (1.0 + cost_model_.hnsw_bridge_penalty_scale *
                                 (cutoff - combined_sel) / (std::max)(combined_sel, 0.01))
                    : (1.0 + 0.14 * (1.0 - combined_sel));

            est.estimated_distance_evals = static_cast<size_t>((std::min)(
                static_cast<double>(total_active), raw_evals * (std::min)(bridge_mult, 3.0)));
            double cost = raw_evals * bridge_mult * c_dist * 1.10;
            if (query.metric_filter.enabled) {
                cost += raw_evals * cost_model_.lsm_point_lookup_cost;
            }
            if (hnsw_is_fp16_with_fp32_table && planned_rerank > 0) {
                cost += static_cast<double>(planned_rerank) * c_dist;
            }
            est.estimated_cost = cost;
            est.note = "Predicate-pushed HNSW beam (ef=" +
                       std::to_string(planned_filtered_ef) + ", selectivity=" +
                       std::to_string(static_cast<int>(combined_sel * 100.0)) + "%)";
        }
        estimates.push_back(std::move(est));
    }

    // 3. PostFilterHnsw
    {
        StrategyCostEstimate est{};
        est.strategy = HybridExecutionStrategy::PostFilterHnsw;
        if (sources_.hnsw_index == nullptr) {
            est.eligible = false;
            est.note = "No HnswIndex attached";
        } else if (effective_metric != sources_.hnsw_index->config().metric) {
            est.eligible = false;
            est.note = std::string("HNSW metric mismatch (") +
                       metric_type_name(sources_.hnsw_index->config().metric) + " != " +
                       metric_type_name(effective_metric) + ")";
        } else {
            est.eligible = true;
            const double M = (std::max)(2.0, static_cast<double>(sources_.hnsw_index->max_m()));
            const double log_m_n = std::log(static_cast<double>(total_active) + 1.0) / std::log(M);
            const uint32_t post_ef = static_cast<uint32_t>((std::max)(
                static_cast<size_t>(base_ef), planned_post_oversample));
            const double upper_evals = log_m_n * M * 0.75;
            const double l0_evals =
                static_cast<double>(post_ef) * (std::min)(M * 0.40, 4.8);
            const double raw_evals =
                (std::min)(static_cast<double>(total_active), upper_evals + l0_evals);

            const double post_cut = cost_model_.post_filter_selectivity_cutoff;
            const double starvation_mult =
                (combined_sel < post_cut)
                    ? (1.0 + 3.0 * (post_cut - combined_sel) / (std::max)(combined_sel, 0.05))
                    : 0.96; // zero inline predicate overhead when window covers >= 85%

            est.estimated_distance_evals = static_cast<size_t>(raw_evals);
            double cost = raw_evals * starvation_mult * c_dist;
            if (query.metric_filter.enabled) {
                cost += static_cast<double>(planned_post_oversample) *
                        cost_model_.lsm_point_lookup_cost;
            }
            est.estimated_cost = cost;
            est.note = "Unfiltered HNSW (oversample=" +
                       std::to_string(planned_post_oversample) + ") + post-filter";
        }
        estimates.push_back(std::move(est));
    }

    // 4. FilteredIvfPq
    {
        StrategyCostEstimate est{};
        est.strategy = HybridExecutionStrategy::FilteredIvfPq;
        if (sources_.ivf_pq_index == nullptr || !sources_.ivf_pq_index->is_trained()) {
            est.eligible = false;
            est.note = "No trained IvfPqIndex attached";
        } else {
            est.eligible = true;
            const auto& ivf = *sources_.ivf_pq_index;
            const double nlists = static_cast<double>(ivf.num_lists());
            const double m_pq = static_cast<double>(ivf.product_quantizer().num_subspaces());
            const double probed_frac = static_cast<double>(planned_nprobe) / (std::max)(1.0, nlists);
            const double scanned_raw = static_cast<double>(total_active) * probed_frac;
            const double adc_evals = scanned_raw * temporal_sel;

            est.estimated_distance_evals =
                static_cast<size_t>(nlists + adc_evals +
                    static_cast<double>(has_external_exact_table ? planned_rerank : 0u));
            double cost = nlists * c_dist +
                          adc_evals * (m_pq * cost_model_.ivf_adc_cost_per_subspace) +
                          scanned_raw * 0.5;
            if (has_external_exact_table && planned_rerank > 0) {
                cost += static_cast<double>(planned_rerank) * c_dist;
            }
            if (query.metric_filter.enabled) {
                cost += adc_evals * cost_model_.lsm_point_lookup_cost;
            }
            est.estimated_cost = cost;
            est.note = "Voronoi probing (nprobe=" + std::to_string(planned_nprobe) + "/" +
                       std::to_string(ivf.num_lists()) + ") + filtered PQ ADC";
        }
        estimates.push_back(std::move(est));
    }

    // 5. TimeSeriesDrivenJoin
    {
        StrategyCostEstimate est{};
        est.strategy = HybridExecutionStrategy::TimeSeriesDrivenJoin;
        if (sources_.query_engine == nullptr) {
            est.eligible = false;
            est.note = "No LSM QueryEngine attached";
        } else if (!has_exact_vector_access()) {
            est.eligible = false;
            est.note = "No exact vector storage attached for correlated SIMD scoring";
        } else if (!query.metric_filter.enabled && !query.rollup_filter.enabled) {
            est.eligible = false;
            est.note = "No LSM metric/rollup predicate active (pure temporal index scan suffices)";
        } else if (query.metric_filter.enabled && !query.metric_filter.require_metric_match) {
            est.eligible = false;
            est.note = "Left-join metric filter (require_metric_match=false) requires vector-first scan";
        } else {
            est.eligible = true;
            const double surviving =
                (std::max)(1.0, static_cast<double>(temporal_cands) *
                                    cost_model_.metric_filter_default_selectivity);
            est.estimated_distance_evals = static_cast<size_t>(surviving);
            // Sequential LSM MergeIterator scan + O(|S| + |W|) sort-merge join beats
            // random LSM point lookups inside vector-first loops.
            const double scan_cost =
                static_cast<double>(temporal_cands) * cost_model_.lsm_range_scan_cost_per_entry;
            const double vec_cost = surviving * (c_dist + 1.5 * log2_k);
            est.estimated_cost = scan_cost + vec_cost;
            est.note = "MVCC-pinned LSM range scan + sort-merge temporal join -> exact SIMD k-NN";
        }
        estimates.push_back(std::move(est));
    }

    // Choose strategy (honoring explicit caller override or minimizing cost in Auto mode)
    const StrategyCostEstimate* chosen = nullptr;
    if (query.strategy != HybridExecutionStrategy::Auto) {
        for (const auto& est : estimates) {
            if (est.strategy == query.strategy) {
                chosen = &est;
                break;
            }
        }
        if (chosen == nullptr || !chosen->eligible) {
            return Status::InvalidArgument(
                std::string("Requested strategy ") + hybrid_strategy_name(query.strategy) +
                " is not eligible" + (chosen ? (": " + chosen->note) : ""));
        }
        out_plan.rationale =
            std::string("Caller forced ") + hybrid_strategy_name(chosen->strategy) +
            " (" + chosen->note + ")";
    } else {
        for (const auto& est : estimates) {
            if (!est.eligible) {
                continue;
            }
            if (chosen == nullptr || est.estimated_cost < chosen->estimated_cost) {
                chosen = &est;
            }
        }
        if (chosen == nullptr) {
            return Status::InvalidArgument(
                "No eligible execution strategy available for this HybridQuery");
        }
        std::ostringstream oss;
        oss << "CBO selected " << hybrid_strategy_name(chosen->strategy)
            << " (selectivity=" << std::fixed << std::setprecision(1)
            << (combined_sel * 100.0) << "%, temporal_cands=" << temporal_cands
            << "/" << total_active << ", est_cost=" << std::setprecision(1)
            << chosen->estimated_cost << "): " << chosen->note;
        out_plan.rationale = oss.str();
    }

    out_plan.chosen_strategy = chosen->strategy;
    out_plan.chosen_cost = chosen->estimated_cost;
    out_plan.uses_exact_rerank =
        has_external_exact_table &&
        planned_rerank > 0 &&
        (chosen->strategy == HybridExecutionStrategy::FilteredIvfPq ||
         ((chosen->strategy == HybridExecutionStrategy::FilteredHnswBeam ||
           chosen->strategy == HybridExecutionStrategy::PostFilterHnsw) &&
          hnsw_is_fp16_with_fp32_table));
    out_plan.candidate_plans = std::move(estimates);
    return Status::OK();
}

// ============================================================================
// Strategy 1: PreFilterExactScan (O(log N) TemporalIndex + Exact SIMD k-NN)
// ============================================================================

Status HybridQueryPlanner::execute_pre_filter_exact(
    const HybridQuery& query,
    const HybridQueryPlan& plan,
    const ReadSnapshot* lsm_snapshot,
    const ActiveRollupFilterState& rollup_state,
    SimdBackend resolved_simd,
    std::vector<HybridSearchResult>& out_candidates,
    HybridQueryTrace& trace) const {
    out_candidates.clear();
    const auto t_ts_start = SteadyClock::now();

    TemporalWindow eff_window{};
    if (query.has_time_window) {
        eff_window = query.time_window;
    }

    std::vector<TemporalVectorEntry> temporal_entries;
    if (rollup_state.active) {
        std::unordered_set<VectorId> seen;
        std::vector<TemporalVectorEntry> chunk;
        for (const auto& kv : rollup_state.windows_by_series) {
            const uint64_t sid = kv.first;
            const std::array<uint64_t, 1> single_sid = {sid};
            for (const auto& w : kv.second) {
                const TemporalWindow tw{w.start_ts, w.end_ts, true, true};
                temporal_index_.collect_in_window(tw, single_sid, chunk, 0);
                for (const auto& e : chunk) {
                    if (seen.insert(e.vector_id).second) {
                        temporal_entries.push_back(e);
                    }
                }
            }
        }
    } else {
        temporal_index_.collect_in_window(eff_window, query.series_ids, temporal_entries, 0);
    }

    const auto t_ts_end = SteadyClock::now();
    trace.ts_filter_time_us +=
        std::chrono::duration<double, std::micro>(t_ts_end - t_ts_start).count();
    trace.temporal_candidates_checked += temporal_entries.size();

    if (temporal_entries.empty()) {
        return Status::OK();
    }

    const auto t_vec_start = SteadyClock::now();
    const bool use_sq_l2 = (plan.effective_metric == MetricType::L2Distance);
    const bool has_dist_cap = std::isfinite(query.max_distance);
    const float max_dist_internal =
        (has_dist_cap && use_sq_l2)
            ? (query.max_distance >= 0.0f ? query.max_distance * query.max_distance : -1.0f)
            : query.max_distance;

    const bool keep_all_for_fusion = (query.scoring.mode != HybridScoreMode::VectorDistanceOnly);
    const size_t heap_cap = keep_all_for_fusion
        ? temporal_entries.size()
        : (std::min)(query.top_k, temporal_entries.size());

    std::priority_queue<
        HybridSearchResult,
        std::vector<HybridSearchResult>,
        DistanceResultWorstFirst> heap;

    std::string lsm_raw;
    for (const auto& entry : temporal_entries) {
        if (!passes_tag_and_custom_filters(query, entry)) {
            continue;
        }

        double rollup_val = 0.0;
        bool has_rollup = false;
        if (rollup_state.active) {
            if (!rollup_state.match(entry.series_id, entry.timestamp, rollup_val)) {
                continue;
            }
            has_rollup = true;
        }

        double metric_val = 0.0;
        bool has_metric = false;
        if (query.metric_filter.enabled && lsm_snapshot != nullptr) {
            ++trace.lsm_point_lookups;
            Status gs = sources_.query_engine->get_with_snapshot(
                *lsm_snapshot,
                UserKey{entry.series_id, entry.timestamp},
                lsm_raw,
                query.metric_filter.read_options);
            if (gs.ok()) {
                if (!decode_lsm_metric(
                        lsm_raw,
                        query.metric_filter.encoding,
                        query.metric_filter.custom_decoder,
                        metric_val) ||
                    !query.metric_filter.matches(metric_val)) {
                    continue;
                }
                has_metric = true;
            } else if (gs.code() == StatusCode::NotFound) {
                if (query.metric_filter.require_metric_match) {
                    continue;
                }
            } else {
                return gs;
            }
        }

        VectorSpan vec{};
        size_t resolved_slot = entry.storage_slot;
        if (!fetch_exact_vector(entry.vector_id, entry.storage_slot, vec, resolved_slot)) {
            continue;
        }

        const float dist = compute_distance(
            query.query_vector, vec, plan.effective_metric, use_sq_l2, resolved_simd);
        ++trace.distance_computations;
        ++trace.vector_candidates_evaluated;

        if (has_dist_cap && dist > max_dist_internal) {
            continue;
        }

        HybridSearchResult cand{};
        cand.vector_id = entry.vector_id;
        cand.series_id = entry.series_id;
        cand.timestamp = entry.timestamp;
        cand.tag_bits = entry.tag_bits;
        cand.vector_distance = dist;
        cand.hybrid_score = static_cast<double>(dist);
        cand.has_metric_value = has_metric;
        cand.metric_value = metric_val;
        cand.has_rollup_value = has_rollup;
        cand.rollup_value = rollup_val;
        cand.storage_slot = resolved_slot;

        if (heap.size() < heap_cap) {
            heap.push(cand);
        } else if (DistanceResultBetterFirst{}(cand, heap.top())) {
            heap.pop();
            heap.push(cand);
        }
    }

    out_candidates.resize(heap.size());
    for (size_t i = heap.size(); i > 0; --i) {
        HybridSearchResult r = heap.top();
        heap.pop();
        if (use_sq_l2) {
            r.vector_distance = std::sqrt((std::max)(0.0f, r.vector_distance));
            r.hybrid_score = static_cast<double>(r.vector_distance);
        }
        out_candidates[i - 1] = r;
    }

    const auto t_vec_end = SteadyClock::now();
    trace.vector_search_time_us +=
        std::chrono::duration<double, std::micro>(t_vec_end - t_vec_start).count();
    return Status::OK();
}

// ============================================================================
// Strategy 2: FilteredHnswBeam (Predicate Pushdown + Warm Temporal Entry Seeds)
// ============================================================================

Status HybridQueryPlanner::execute_filtered_hnsw(
    const HybridQuery& query,
    const HybridQueryPlan& plan,
    const ReadSnapshot* lsm_snapshot,
    const ActiveRollupFilterState& rollup_state,
    SimdBackend resolved_simd,
    std::vector<HybridSearchResult>& out_candidates,
    HybridQueryTrace& trace) const {
    out_candidates.clear();
    const HnswIndex& hnsw = *sources_.hnsw_index;

    const auto t_ts_start = SteadyClock::now();
    TemporalWindow eff_window{};
    if (query.has_time_window) {
        eff_window = query.time_window;
    }
    const std::vector<uint64_t> sorted_series = unique_sorted_series(query.series_ids);

    // Sample warm in-window HNSW internal node IDs as Layer-0 custom entry seeds
    HnswBeamSearchOptions beam_opts{};
    beam_opts.ef_search = plan.planned_ef_search;
    beam_opts.ef_upper = (std::max)(1u, query.ef_upper);
    beam_opts.enable_prefetch = true;
    beam_opts.simd_backend = resolved_simd;

    if (query.temporal_entry_seeds > 0u) {
        std::vector<TemporalVectorEntry> sampled;
        temporal_index_.sample_in_window(
            eff_window, query.series_ids, query.temporal_entry_seeds, sampled);
        for (const auto& s : sampled) {
            uint32_t node = HNSW_INVALID_NODE;
            if (s.storage_slot < hnsw.total_nodes() &&
                !hnsw.is_node_deleted(s.storage_slot) &&
                hnsw.id_of_node(s.storage_slot) == s.vector_id) {
                node = s.storage_slot;
            } else if (!hnsw.find_internal_id(s.vector_id, node).ok() ||
                       hnsw.is_node_deleted(node)) {
                node = HNSW_INVALID_NODE;
            }
            if (node != HNSW_INVALID_NODE) {
                beam_opts.custom_entry_points.push_back(node);
            }
        }
    }
    const auto t_ts_end = SteadyClock::now();
    trace.ts_filter_time_us +=
        std::chrono::duration<double, std::micro>(t_ts_end - t_ts_start).count();

    // Per-query cache for LSM metric values already verified inside predicate pushdown
    std::unordered_map<VectorId, double> verified_metrics;
    std::unordered_map<VectorId, double> verified_rollups;
    std::string lsm_raw;
    Status lsm_error = Status::OK();

    HnswFilterPredicate pred = [&](VectorId vid, Timestamp ts, uint32_t) -> bool {
        if (!lsm_error.ok()) {
            return false;
        }
        if (query.has_time_window && !eff_window.contains(ts)) {
            return false;
        }

        TemporalVectorEntry meta{};
        const bool has_meta = temporal_index_.find_metadata(vid, meta);
        if (!has_meta) {
            meta.vector_id = vid;
            meta.timestamp = ts;
            meta.series_id = 0u;
            meta.tag_bits = 0u;
        }

        if (!series_in_sorted_list(meta.series_id, sorted_series)) {
            return false;
        }
        if (!passes_tag_and_custom_filters(query, meta)) {
            return false;
        }

        if (rollup_state.active) {
            double rval = 0.0;
            if (!rollup_state.match(meta.series_id, ts, rval)) {
                return false;
            }
            verified_rollups[vid] = rval;
        }

        if (query.metric_filter.enabled && lsm_snapshot != nullptr) {
            ++trace.lsm_point_lookups;
            Status gs = sources_.query_engine->get_with_snapshot(
                *lsm_snapshot,
                UserKey{meta.series_id, ts},
                lsm_raw,
                query.metric_filter.read_options);
            if (gs.ok()) {
                double mval = 0.0;
                if (!decode_lsm_metric(
                        lsm_raw,
                        query.metric_filter.encoding,
                        query.metric_filter.custom_decoder,
                        mval) ||
                    !query.metric_filter.matches(mval)) {
                    return false;
                }
                verified_metrics[vid] = mval;
            } else if (gs.code() == StatusCode::NotFound) {
                if (query.metric_filter.require_metric_match) {
                    return false;
                }
            } else {
                lsm_error = gs;
                return false;
            }
        }

        return true;
    };

    const size_t target_k = effective_candidate_target(query, plan);
    std::vector<VectorSearchResult> raw_hits;
    HnswBeamTrace btrace{};

    const auto t_vec_start = SteadyClock::now();
    Status s = beam_searcher_.search_filtered(
        hnsw, query.query_vector, target_k, pred, raw_hits, beam_opts, &btrace);
    const auto t_vec_end = SteadyClock::now();

    if (!lsm_error.ok()) {
        return lsm_error;
    }
    if (!s.ok()) {
        return s;
    }

    trace.has_hnsw_trace = true;
    trace.hnsw_trace = btrace;
    trace.distance_computations += btrace.distance_computations;
    trace.vector_candidates_evaluated += btrace.nodes_visited;
    trace.temporal_candidates_checked += btrace.predicate_evaluated;
    trace.vector_search_time_us +=
        std::chrono::duration<double, std::micro>(t_vec_end - t_vec_start).count();

    const bool has_dist_cap = std::isfinite(query.max_distance);
    out_candidates.reserve(raw_hits.size());
    for (const auto& hit : raw_hits) {
        if (has_dist_cap && hit.distance > query.max_distance) {
            continue;
        }
        TemporalVectorEntry meta{};
        if (!temporal_index_.find_metadata(hit.id, meta)) {
            meta.vector_id = hit.id;
            meta.timestamp = hnsw.timestamp_of_node(static_cast<uint32_t>(hit.slot));
        }

        HybridSearchResult res{};
        res.vector_id = hit.id;
        res.series_id = meta.series_id;
        res.timestamp = meta.timestamp;
        res.tag_bits = meta.tag_bits;
        res.vector_distance = hit.distance;
        res.hybrid_score = static_cast<double>(hit.distance);
        res.storage_slot = hit.slot;

        auto mit = verified_metrics.find(hit.id);
        if (mit != verified_metrics.end()) {
            res.has_metric_value = true;
            res.metric_value = mit->second;
        }
        auto rit = verified_rollups.find(hit.id);
        if (rit != verified_rollups.end()) {
            res.has_rollup_value = true;
            res.rollup_value = rit->second;
        }
        out_candidates.push_back(res);
    }

    return Status::OK();
}

// ============================================================================
// Strategy 3: PostFilterHnsw (Unfiltered Oversampled HNSW + Post-Filter)
// ============================================================================

Status HybridQueryPlanner::execute_post_filter_hnsw(
    const HybridQuery& query,
    const HybridQueryPlan& plan,
    const ReadSnapshot* lsm_snapshot,
    const ActiveRollupFilterState& rollup_state,
    SimdBackend resolved_simd,
    std::vector<HybridSearchResult>& out_candidates,
    HybridQueryTrace& trace) const {
    out_candidates.clear();
    const HnswIndex& hnsw = *sources_.hnsw_index;

    const size_t target_k = effective_candidate_target(query, plan);
    const size_t oversample_k = (std::min)(
        hnsw.active_count(),
        (std::max)(target_k, plan.planned_oversample_k));

    HnswBeamSearchOptions beam_opts{};
    beam_opts.ef_search = static_cast<uint32_t>((std::max)(
        static_cast<size_t>(query.ef_search > 0u ? query.ef_search : hnsw.config().default_ef_search),
        oversample_k));
    beam_opts.ef_upper = (std::max)(1u, query.ef_upper);
    beam_opts.enable_prefetch = true;
    beam_opts.simd_backend = resolved_simd;

    std::vector<VectorSearchResult> raw_hits;
    HnswBeamTrace btrace{};

    const auto t_vec_start = SteadyClock::now();
    Status s = beam_searcher_.search(
        hnsw, query.query_vector, oversample_k, raw_hits, beam_opts, &btrace);
    const auto t_vec_end = SteadyClock::now();
    if (!s.ok()) {
        return s;
    }

    trace.has_hnsw_trace = true;
    trace.hnsw_trace = btrace;
    trace.distance_computations += btrace.distance_computations;
    trace.vector_candidates_evaluated += btrace.nodes_visited;
    trace.vector_search_time_us +=
        std::chrono::duration<double, std::micro>(t_vec_end - t_vec_start).count();

    const auto t_ts_start = SteadyClock::now();
    TemporalWindow eff_window{};
    if (query.has_time_window) {
        eff_window = query.time_window;
    }
    const std::vector<uint64_t> sorted_series = unique_sorted_series(query.series_ids);
    const bool has_dist_cap = std::isfinite(query.max_distance);

    std::string lsm_raw;
    for (const auto& hit : raw_hits) {
        ++trace.temporal_candidates_checked;
        if (has_dist_cap && hit.distance > query.max_distance) {
            continue;
        }

        TemporalVectorEntry meta{};
        if (!temporal_index_.find_metadata(hit.id, meta)) {
            meta.vector_id = hit.id;
            meta.timestamp = hnsw.timestamp_of_node(static_cast<uint32_t>(hit.slot));
        }

        if (query.has_time_window && !eff_window.contains(meta.timestamp)) {
            continue;
        }
        if (!series_in_sorted_list(meta.series_id, sorted_series)) {
            continue;
        }
        if (!passes_tag_and_custom_filters(query, meta)) {
            continue;
        }

        double rollup_val = 0.0;
        bool has_rollup = false;
        if (rollup_state.active) {
            if (!rollup_state.match(meta.series_id, meta.timestamp, rollup_val)) {
                continue;
            }
            has_rollup = true;
        }

        double metric_val = 0.0;
        bool has_metric = false;
        if (query.metric_filter.enabled && lsm_snapshot != nullptr) {
            ++trace.lsm_point_lookups;
            Status gs = sources_.query_engine->get_with_snapshot(
                *lsm_snapshot,
                UserKey{meta.series_id, meta.timestamp},
                lsm_raw,
                query.metric_filter.read_options);
            if (gs.ok()) {
                if (!decode_lsm_metric(
                        lsm_raw,
                        query.metric_filter.encoding,
                        query.metric_filter.custom_decoder,
                        metric_val) ||
                    !query.metric_filter.matches(metric_val)) {
                    continue;
                }
                has_metric = true;
            } else if (gs.code() == StatusCode::NotFound) {
                if (query.metric_filter.require_metric_match) {
                    continue;
                }
            } else {
                return gs;
            }
        }

        HybridSearchResult res{};
        res.vector_id = hit.id;
        res.series_id = meta.series_id;
        res.timestamp = meta.timestamp;
        res.tag_bits = meta.tag_bits;
        res.vector_distance = hit.distance;
        res.hybrid_score = static_cast<double>(hit.distance);
        res.has_metric_value = has_metric;
        res.metric_value = metric_val;
        res.has_rollup_value = has_rollup;
        res.rollup_value = rollup_val;
        res.storage_slot = hit.slot;
        out_candidates.push_back(res);

        if (out_candidates.size() >= target_k) {
            break;
        }
    }

    const auto t_ts_end = SteadyClock::now();
    trace.ts_filter_time_us +=
        std::chrono::duration<double, std::micro>(t_ts_end - t_ts_start).count();
    return Status::OK();
}

// ============================================================================
// Strategy 4: FilteredIvfPq (Voronoi Cell Probing + Predicate-Filtered PQ ADC)
// ============================================================================

Status HybridQueryPlanner::execute_filtered_ivf_pq(
    const HybridQuery& query,
    const HybridQueryPlan& plan,
    const ReadSnapshot* lsm_snapshot,
    const ActiveRollupFilterState& rollup_state,
    SimdBackend resolved_simd,
    std::vector<HybridSearchResult>& out_candidates,
    HybridQueryTrace& trace) const {
    out_candidates.clear();
    const IvfPqIndex& ivf = *sources_.ivf_pq_index;

    TemporalWindow eff_window{};
    if (query.has_time_window) {
        eff_window = query.time_window;
    }
    const std::vector<uint64_t> sorted_series = unique_sorted_series(query.series_ids);

    std::unordered_map<VectorId, double> verified_metrics;
    std::unordered_map<VectorId, double> verified_rollups;
    std::string lsm_raw;
    Status lsm_error = Status::OK();

    IvfPqFilterPredicate pred = [&](VectorId vid, Timestamp ts, uint32_t) -> bool {
        ++trace.temporal_candidates_checked;
        if (!lsm_error.ok()) {
            return false;
        }
        if (query.has_time_window && !eff_window.contains(ts)) {
            return false;
        }

        TemporalVectorEntry meta{};
        if (!temporal_index_.find_metadata(vid, meta)) {
            meta.vector_id = vid;
            meta.timestamp = ts;
        }

        if (!series_in_sorted_list(meta.series_id, sorted_series)) {
            return false;
        }
        if (!passes_tag_and_custom_filters(query, meta)) {
            return false;
        }

        if (rollup_state.active) {
            double rval = 0.0;
            if (!rollup_state.match(meta.series_id, ts, rval)) {
                return false;
            }
            verified_rollups[vid] = rval;
        }

        if (query.metric_filter.enabled && lsm_snapshot != nullptr) {
            ++trace.lsm_point_lookups;
            Status gs = sources_.query_engine->get_with_snapshot(
                *lsm_snapshot,
                UserKey{meta.series_id, ts},
                lsm_raw,
                query.metric_filter.read_options);
            if (gs.ok()) {
                double mval = 0.0;
                if (!decode_lsm_metric(
                        lsm_raw,
                        query.metric_filter.encoding,
                        query.metric_filter.custom_decoder,
                        mval) ||
                    !query.metric_filter.matches(mval)) {
                    return false;
                }
                verified_metrics[vid] = mval;
            } else if (gs.code() == StatusCode::NotFound) {
                if (query.metric_filter.require_metric_match) {
                    return false;
                }
            } else {
                lsm_error = gs;
                return false;
            }
        }
        return true;
    };

    IvfPqSearchParams params{};
    params.nprobe = plan.planned_ivf_nprobe;
    params.simd_backend = resolved_simd;
    params.override_metric = true;
    params.metric = plan.effective_metric;

    const size_t target_k = effective_candidate_target(query, plan);
    std::vector<VectorSearchResult> raw_hits;
    IvfPqSearchTrace itrace{};

    const auto t_vec_start = SteadyClock::now();
    Status s = ivf.search_filtered(
        query.query_vector, target_k, pred, raw_hits, params, &itrace);
    const auto t_vec_end = SteadyClock::now();

    if (!lsm_error.ok()) {
        return lsm_error;
    }
    if (!s.ok()) {
        return s;
    }

    trace.has_ivf_trace = true;
    trace.ivf_trace = itrace;
    trace.distance_computations += itrace.candidates_evaluated + ivf.num_lists();
    trace.vector_candidates_evaluated += itrace.candidates_evaluated;
    trace.vector_search_time_us +=
        std::chrono::duration<double, std::micro>(t_vec_end - t_vec_start).count();

    const bool has_dist_cap = std::isfinite(query.max_distance);
    const bool will_rerank = plan.uses_exact_rerank && has_exact_vector_access();

    out_candidates.reserve(raw_hits.size());
    for (const auto& hit : raw_hits) {
        // Defer max_distance pruning until after exact SIMD re-ranking when re-ranking is enabled
        if (has_dist_cap && !will_rerank && hit.distance > query.max_distance) {
            continue;
        }
        TemporalVectorEntry meta{};
        if (!temporal_index_.find_metadata(hit.id, meta)) {
            meta.vector_id = hit.id;
            (void)ivf.timestamp_by_id(hit.id, meta.timestamp);
        }

        HybridSearchResult res{};
        res.vector_id = hit.id;
        res.series_id = meta.series_id;
        res.timestamp = meta.timestamp;
        res.tag_bits = meta.tag_bits;
        res.vector_distance = hit.distance;
        res.hybrid_score = static_cast<double>(hit.distance);
        res.storage_slot = hit.slot;

        auto mit = verified_metrics.find(hit.id);
        if (mit != verified_metrics.end()) {
            res.has_metric_value = true;
            res.metric_value = mit->second;
        }
        auto rit = verified_rollups.find(hit.id);
        if (rit != verified_rollups.end()) {
            res.has_rollup_value = true;
            res.rollup_value = rit->second;
        }
        out_candidates.push_back(res);
    }

    return Status::OK();
}

// ============================================================================
// Strategy 5: TimeSeriesDrivenJoin (MVCC LSM Scan -> Sort-Merge Temporal Join)
// ============================================================================

Status HybridQueryPlanner::execute_ts_driven_join(
    const HybridQuery& query,
    const HybridQueryPlan& plan,
    const ReadSnapshot& lsm_snapshot,
    const ActiveRollupFilterState& rollup_state,
    SimdBackend resolved_simd,
    std::vector<HybridSearchResult>& out_candidates,
    HybridQueryTrace& trace) const {
    out_candidates.clear();

    // If only rollup_filter is enabled (without metric_filter), execute via
    // rollup-pruned exact temporal scan directly.
    if (!query.metric_filter.enabled) {
        return execute_pre_filter_exact(
            query, plan, &lsm_snapshot, rollup_state, resolved_simd, out_candidates, trace);
    }

    const auto t_ts_start = SteadyClock::now();
    const TemporalIndexStats tstats = temporal_index_.stats();
    Timestamp lo = tstats.min_timestamp;
    Timestamp hi = tstats.max_timestamp;
    if (query.has_time_window) {
        if (!query.time_window.normalize(lo, hi)) {
            return Status::OK();
        }
    } else if (tstats.total_entries == 0) {
        return Status::OK();
    }

    std::vector<uint64_t> target_series = query.series_ids.empty()
        ? temporal_index_.distinct_series_ids()
        : unique_sorted_series(query.series_ids);

    struct JoinedCandidate {
        TemporalVectorEntry entry{};
        double metric_value = 0.0;
        bool has_rollup = false;
        double rollup_value = 0.0;
    };
    std::vector<JoinedCandidate> joined;
    std::vector<TemporalVectorEntry> matched_vecs;

    ScanOptions scan_opts{};
    scan_opts.read_options = query.metric_filter.read_options;
    scan_opts.start_inclusive = true;
    scan_opts.end_inclusive = true;

    for (uint64_t sid : target_series) {
        // When rollup_filter is active, scan ONLY the qualifying rollup intervals for this series!
        std::vector<std::pair<Timestamp, Timestamp>> scan_intervals;
        if (rollup_state.active) {
            auto rit = rollup_state.windows_by_series.find(sid);
            if (rit == rollup_state.windows_by_series.end() || rit->second.empty()) {
                continue;
            }
            for (const auto& w : rit->second) {
                scan_intervals.emplace_back(w.start_ts, w.end_ts);
            }
        } else {
            scan_intervals.emplace_back(lo, hi);
        }

        for (const auto& interval : scan_intervals) {
            ScanIterator iter = sources_.query_engine->new_scan_iterator_with_snapshot(
                lsm_snapshot,
                UserKey{sid, interval.first},
                UserKey{sid, interval.second},
                scan_opts);

            for (; iter.valid(); iter.next()) {
                ++trace.lsm_points_scanned;
                double mval = 0.0;
                if (!decode_lsm_metric(
                        iter.value(),
                        query.metric_filter.encoding,
                        query.metric_filter.custom_decoder,
                        mval) ||
                    !query.metric_filter.matches(mval)) {
                    continue;
                }

                const UserKey uk = iter.key();
                double rval = 0.0;
                bool has_rollup = false;
                if (rollup_state.active) {
                    if (!rollup_state.match(uk.series_id, uk.timestamp, rval)) {
                        continue;
                    }
                    has_rollup = true;
                }

                temporal_index_.find_by_series_timestamp(uk.series_id, uk.timestamp, matched_vecs);
                for (const auto& entry : matched_vecs) {
                    ++trace.temporal_candidates_checked;
                    if (!passes_tag_and_custom_filters(query, entry)) {
                        continue;
                    }
                    joined.push_back(JoinedCandidate{entry, mval, has_rollup, rval});
                }
            }
            if (!iter.status().ok()) {
                return iter.status();
            }
        }
    }

    const auto t_ts_end = SteadyClock::now();
    trace.ts_filter_time_us +=
        std::chrono::duration<double, std::micro>(t_ts_end - t_ts_start).count();

    if (joined.empty()) {
        return Status::OK();
    }

    // Score joined candidates via SIMD exact distance
    const auto t_vec_start = SteadyClock::now();
    const bool use_sq_l2 = (plan.effective_metric == MetricType::L2Distance);
    const bool has_dist_cap = std::isfinite(query.max_distance);
    const float max_dist_internal =
        (has_dist_cap && use_sq_l2)
            ? (query.max_distance >= 0.0f ? query.max_distance * query.max_distance : -1.0f)
            : query.max_distance;

    const bool keep_all_for_fusion = (query.scoring.mode != HybridScoreMode::VectorDistanceOnly);
    const size_t heap_cap = keep_all_for_fusion
        ? joined.size()
        : (std::min)(query.top_k, joined.size());

    std::priority_queue<
        HybridSearchResult,
        std::vector<HybridSearchResult>,
        DistanceResultWorstFirst> heap;

    for (const auto& jc : joined) {
        VectorSpan vec{};
        size_t resolved_slot = jc.entry.storage_slot;
        if (!fetch_exact_vector(jc.entry.vector_id, jc.entry.storage_slot, vec, resolved_slot)) {
            continue;
        }

        const float dist = compute_distance(
            query.query_vector, vec, plan.effective_metric, use_sq_l2, resolved_simd);
        ++trace.distance_computations;
        ++trace.vector_candidates_evaluated;

        if (has_dist_cap && dist > max_dist_internal) {
            continue;
        }

        HybridSearchResult res{};
        res.vector_id = jc.entry.vector_id;
        res.series_id = jc.entry.series_id;
        res.timestamp = jc.entry.timestamp;
        res.tag_bits = jc.entry.tag_bits;
        res.vector_distance = dist;
        res.hybrid_score = static_cast<double>(dist);
        res.has_metric_value = true;
        res.metric_value = jc.metric_value;
        res.has_rollup_value = jc.has_rollup;
        res.rollup_value = jc.rollup_value;
        res.storage_slot = resolved_slot;

        if (heap.size() < heap_cap) {
            heap.push(res);
        } else if (DistanceResultBetterFirst{}(res, heap.top())) {
            heap.pop();
            heap.push(res);
        }
    }

    out_candidates.resize(heap.size());
    for (size_t i = heap.size(); i > 0; --i) {
        HybridSearchResult r = heap.top();
        heap.pop();
        if (use_sq_l2) {
            r.vector_distance = std::sqrt((std::max)(0.0f, r.vector_distance));
            r.hybrid_score = static_cast<double>(r.vector_distance);
        }
        out_candidates[i - 1] = r;
    }

    const auto t_vec_end = SteadyClock::now();
    trace.vector_search_time_us +=
        std::chrono::duration<double, std::micro>(t_vec_end - t_vec_start).count();
    return Status::OK();
}

// ============================================================================
// Exact SIMD Re-Ranking, LSM Enrichment & Multi-Signal Score Fusion
// ============================================================================

void HybridQueryPlanner::apply_exact_rerank_if_needed(
    const HybridQuery& query,
    const HybridQueryPlan& plan,
    SimdBackend resolved_simd,
    std::vector<HybridSearchResult>& candidates,
    HybridQueryTrace& trace) const {
    if (!plan.uses_exact_rerank || candidates.empty() || !has_exact_vector_access()) {
        return;
    }

    const auto t_start = SteadyClock::now();
    const bool has_dist_cap = std::isfinite(query.max_distance);

    std::vector<HybridSearchResult> reranked;
    reranked.reserve(candidates.size());

    for (auto& cand : candidates) {
        VectorSpan vec{};
        size_t resolved_slot = cand.storage_slot;
        if (fetch_exact_vector(
                cand.vector_id, static_cast<uint32_t>(cand.storage_slot), vec, resolved_slot)) {
            const float exact_dist = compute_distance(
                query.query_vector, vec, plan.effective_metric, false, resolved_simd);
            ++trace.rerank_evaluations;
            ++trace.distance_computations;
            cand.vector_distance = exact_dist;
            cand.hybrid_score = static_cast<double>(exact_dist);
            cand.storage_slot = resolved_slot;
        }
        if (!has_dist_cap || cand.vector_distance <= query.max_distance) {
            reranked.push_back(cand);
        }
    }

    std::sort(reranked.begin(), reranked.end(), DistanceResultBetterFirst{});
    candidates = std::move(reranked);

    const auto t_end = SteadyClock::now();
    trace.rerank_time_us +=
        std::chrono::duration<double, std::micro>(t_end - t_start).count();
}

void HybridQueryPlanner::enrich_and_score_results(
    const HybridQuery& query,
    const HybridQueryPlan& plan,
    const ReadSnapshot* lsm_snapshot,
    std::vector<HybridSearchResult>& candidates,
    HybridQueryTrace& trace) const {
    if (candidates.empty()) {
        return;
    }

    const bool need_lsm_enrichment =
        (query.metric_filter.attach_metric_value ||
         query.scoring.mode == HybridScoreMode::MetricWeightFusion) &&
        sources_.query_engine != nullptr &&
        lsm_snapshot != nullptr;

    // For VectorDistanceOnly, truncate to top_k BEFORE optional LSM enrichment so we do
    // at most k point lookups instead of enriching discarded shortlist items.
    if (query.scoring.mode == HybridScoreMode::VectorDistanceOnly) {
        std::sort(candidates.begin(), candidates.end(), DistanceResultBetterFirst{});
        if (candidates.size() > query.top_k) {
            candidates.resize(query.top_k);
        }
        if (need_lsm_enrichment) {
            std::string raw;
            for (auto& c : candidates) {
                if (!c.has_metric_value) {
                    ++trace.lsm_point_lookups;
                    Status gs = sources_.query_engine->get_with_snapshot(
                        *lsm_snapshot,
                        UserKey{c.series_id, c.timestamp},
                        raw,
                        query.metric_filter.read_options);
                    double mval = 0.0;
                    if (gs.ok() && decode_lsm_metric(
                            raw,
                            query.metric_filter.encoding,
                            query.metric_filter.custom_decoder,
                            mval)) {
                        c.has_metric_value = true;
                        c.metric_value = mval;
                    }
                }
                c.hybrid_score = static_cast<double>(c.vector_distance);
            }
        }
        return;
    }

    // For multi-signal fusion modes, enrich all shortlist candidates first so metric-based
    // ranking has exact telemetry values before final top-k selection.
    if (need_lsm_enrichment) {
        std::string raw;
        for (auto& c : candidates) {
            if (!c.has_metric_value) {
                ++trace.lsm_point_lookups;
                Status gs = sources_.query_engine->get_with_snapshot(
                    *lsm_snapshot,
                    UserKey{c.series_id, c.timestamp},
                    raw,
                    query.metric_filter.read_options);
                double mval = 0.0;
                if (gs.ok() && decode_lsm_metric(
                        raw,
                        query.metric_filter.encoding,
                        query.metric_filter.custom_decoder,
                        mval)) {
                    c.has_metric_value = true;
                    c.metric_value = mval;
                }
            }
        }
    }

    // Compute distance range for clean min-max normalization across all 3 metrics
    double min_d = (std::numeric_limits<double>::infinity)();
    double max_d = -(std::numeric_limits<double>::infinity)();
    for (const auto& c : candidates) {
        const double d = static_cast<double>(c.vector_distance);
        if (d < min_d) min_d = d;
        if (d > max_d) max_d = d;
    }
    const double d_span = max_d - min_d;

    const auto norm_dist = [&](float dist) -> double {
        const double d = static_cast<double>(dist);
        if (query.scoring.distance_scale > 0.0) {
            return (d - (std::min)(0.0, min_d)) / query.scoring.distance_scale;
        }
        if (d_span <= 1e-12) {
            return 0.0;
        }
        return (d - min_d) / d_span;
    };

    const Timestamp ref_ts = [&]() -> Timestamp {
        if (query.scoring.use_custom_reference_ts) {
            return query.scoring.reference_ts;
        }
        if (query.has_time_window &&
            query.time_window.end_ts != (std::numeric_limits<Timestamp>::max)()) {
            return query.time_window.end_ts;
        }
        return temporal_index_.stats().max_timestamp;
    }();

    if (query.scoring.mode == HybridScoreMode::TemporalDecayFusion) {
        constexpr double kLn2 = 0.693147180559945309417232121458;
        const double w_t = query.scoring.temporal_weight;
        const double inv_hl = kLn2 / query.scoring.decay_half_life;
        for (auto& c : candidates) {
            const double dt = (ref_ts >= c.timestamp)
                ? static_cast<double>(ref_ts - c.timestamp)
                : static_cast<double>(c.timestamp - ref_ts);
            const double time_penalty = 1.0 - std::exp(-dt * inv_hl);
            c.hybrid_score = (1.0 - w_t) * norm_dist(c.vector_distance) + w_t * time_penalty;
        }
    } else if (query.scoring.mode == HybridScoreMode::MetricWeightFusion) {
        double min_m = (std::numeric_limits<double>::infinity)();
        double max_m = -(std::numeric_limits<double>::infinity)();
        bool any_m = false;
        for (const auto& c : candidates) {
            if (c.has_metric_value) {
                any_m = true;
                if (c.metric_value < min_m) min_m = c.metric_value;
                if (c.metric_value > max_m) max_m = c.metric_value;
            }
        }
        const double m_span = any_m ? (max_m - min_m) : 0.0;
        const double w_m = query.scoring.metric_weight;

        for (auto& c : candidates) {
            double m_penalty = 1.0;
            if (c.has_metric_value) {
                if (m_span <= 1e-12) {
                    m_penalty = 0.0;
                } else {
                    const double norm_m = (c.metric_value - min_m) / m_span;
                    m_penalty = query.scoring.prefer_higher_metric ? (1.0 - norm_m) : norm_m;
                }
            }
            c.hybrid_score = (1.0 - w_m) * norm_dist(c.vector_distance) + w_m * m_penalty;
        }
    } else if (query.scoring.mode == HybridScoreMode::ReciprocalRankFusion) {
        const size_t n = candidates.size();
        std::vector<size_t> vec_order(n);
        std::iota(vec_order.begin(), vec_order.end(), 0);
        std::sort(vec_order.begin(), vec_order.end(), [&](size_t a, size_t b) {
            return DistanceResultBetterFirst{}(candidates[a], candidates[b]);
        });

        bool use_metric_secondary = false;
        for (const auto& c : candidates) {
            if (c.has_metric_value) {
                use_metric_secondary = true;
                break;
            }
        }

        std::vector<size_t> sec_order(n);
        std::iota(sec_order.begin(), sec_order.end(), 0);
        if (use_metric_secondary) {
            std::sort(sec_order.begin(), sec_order.end(), [&](size_t a, size_t b) {
                const auto& ca = candidates[a];
                const auto& cb = candidates[b];
                if (ca.has_metric_value != cb.has_metric_value) {
                    return ca.has_metric_value;
                }
                if (ca.has_metric_value && ca.metric_value != cb.metric_value) {
                    return query.scoring.prefer_higher_metric
                        ? (ca.metric_value > cb.metric_value)
                        : (ca.metric_value < cb.metric_value);
                }
                return ca.vector_id < cb.vector_id;
            });
        } else {
            std::sort(sec_order.begin(), sec_order.end(), [&](size_t a, size_t b) {
                const Timestamp ta = candidates[a].timestamp;
                const Timestamp tb = candidates[b].timestamp;
                const Timestamp da = (ref_ts >= ta) ? (ref_ts - ta) : (ta - ref_ts);
                const Timestamp db = (ref_ts >= tb) ? (ref_ts - tb) : (tb - ref_ts);
                if (da != db) return da < db;
                return candidates[a].vector_id < candidates[b].vector_id;
            });
        }

        std::vector<size_t> vec_rank(n, 1);
        std::vector<size_t> sec_rank(n, 1);
        for (size_t i = 0; i < n; ++i) {
            vec_rank[vec_order[i]] = i + 1;
            sec_rank[sec_order[i]] = i + 1;
        }

        const double k_rrf = query.scoring.rrf_k;
        const double max_rrf = 2.0 / (k_rrf + 1.0);
        for (size_t i = 0; i < n; ++i) {
            const double rrf =
                (1.0 / (k_rrf + static_cast<double>(vec_rank[i]))) +
                (1.0 / (k_rrf + static_cast<double>(sec_rank[i])));
            candidates[i].hybrid_score = 1.0 - (rrf / max_rrf);
        }
    }

    (void)plan;
    std::sort(candidates.begin(), candidates.end(), HybridScoreBetterFirst{});
    if (candidates.size() > query.top_k) {
        candidates.resize(query.top_k);
    }
}

// ============================================================================
// Main Execution Entrypoint & Parallel Batch Runner
// ============================================================================

Status HybridQueryPlanner::execute(
    const HybridQuery& query,
    std::vector<HybridSearchResult>& out_results,
    HybridQueryTrace* out_trace) const {
    out_results.clear();
    const auto t_total_start = SteadyClock::now();

    HybridQueryTrace trace{};

    // Step 1: Cost-Based Optimization
    const auto t_plan_start = SteadyClock::now();
    Status s = explain(query, trace.plan);
    const auto t_plan_end = SteadyClock::now();
    trace.plan_time_us =
        std::chrono::duration<double, std::micro>(t_plan_end - t_plan_start).count();
    if (!s.ok()) {
        return s;
    }

    trace.actual_strategy = trace.plan.chosen_strategy;

    // Short-circuit empty temporal window / empty index / top_k == 0
    if (trace.plan.short_circuit_empty) {
        trace.short_circuited_empty = true;
        trace.candidate_pruning_ratio =
            (trace.plan.total_active_vectors > 0) ? 1.0 : 0.0;
        const auto t_end = SteadyClock::now();
        trace.total_time_us =
            std::chrono::duration<double, std::micro>(t_end - t_total_start).count();
        record_stats(trace);
        if (out_trace != nullptr) {
            *out_trace = std::move(trace);
        }
        return Status::OK();
    }

    // Step 2: Evaluate RollupWindowPredicate (if active) to extract qualifying anomaly intervals
    ActiveRollupFilterState rollup_state{};
    if (query.rollup_filter.enabled) {
        const auto t_r_start = SteadyClock::now();
        s = evaluate_rollup_windows(query, rollup_state);
        const auto t_r_end = SteadyClock::now();
        trace.ts_filter_time_us +=
            std::chrono::duration<double, std::micro>(t_r_end - t_r_start).count();
        if (!s.ok()) {
            return s;
        }
        trace.rollup_buckets_evaluated = rollup_state.buckets_evaluated;
        trace.rollup_windows_matched = rollup_state.windows_matched;

        if (rollup_state.windows_matched == 0) {
            trace.short_circuited_empty = true;
            trace.candidate_pruning_ratio = 1.0;
            const auto t_end = SteadyClock::now();
            trace.total_time_us =
                std::chrono::duration<double, std::micro>(t_end - t_total_start).count();
            record_stats(trace);
            if (out_trace != nullptr) {
                *out_trace = std::move(trace);
            }
            return Status::OK();
        }
    }

    // Step 3: Capture single consistent MVCC ReadSnapshot when LSM telemetry is involved
    std::unique_ptr<ReadSnapshot> lsm_snapshot;
    if (sources_.query_engine != nullptr &&
        (query.metric_filter.enabled ||
         query.metric_filter.attach_metric_value ||
         query.scoring.mode == HybridScoreMode::MetricWeightFusion)) {
        lsm_snapshot = std::make_unique<ReadSnapshot>(
            sources_.query_engine->capture_snapshot(
                query.metric_filter.read_options.snapshot_sequence,
                query.metric_filter.read_options.pin_snapshot_sequence));
    }

    const SimdBackend resolved_simd = resolve_simd_backend(query.simd_backend);

    // Step 4: Dispatch chosen physical execution plan
    std::vector<HybridSearchResult> candidates;
    switch (trace.plan.chosen_strategy) {
        case HybridExecutionStrategy::PreFilterExactScan:
            s = execute_pre_filter_exact(
                query, trace.plan, lsm_snapshot.get(), rollup_state, resolved_simd, candidates, trace);
            break;
        case HybridExecutionStrategy::FilteredHnswBeam:
            s = execute_filtered_hnsw(
                query, trace.plan, lsm_snapshot.get(), rollup_state, resolved_simd, candidates, trace);
            break;
        case HybridExecutionStrategy::PostFilterHnsw:
            s = execute_post_filter_hnsw(
                query, trace.plan, lsm_snapshot.get(), rollup_state, resolved_simd, candidates, trace);
            break;
        case HybridExecutionStrategy::FilteredIvfPq:
            s = execute_filtered_ivf_pq(
                query, trace.plan, lsm_snapshot.get(), rollup_state, resolved_simd, candidates, trace);
            break;
        case HybridExecutionStrategy::TimeSeriesDrivenJoin:
            if (lsm_snapshot == nullptr) {
                lsm_snapshot = std::make_unique<ReadSnapshot>(
                    sources_.query_engine->capture_snapshot(
                        query.metric_filter.read_options.snapshot_sequence,
                        query.metric_filter.read_options.pin_snapshot_sequence));
            }
            s = execute_ts_driven_join(
                query, trace.plan, *lsm_snapshot, rollup_state, resolved_simd, candidates, trace);
            break;
        default:
            return Status::InvalidArgument("Unexpected resolved strategy");
    }
    if (!s.ok()) {
        return s;
    }

    // Step 5: Exact fallback if an approximate strategy returned fewer than min(top_k, temporal_cands)
    // candidates and exact vector access is available (guards against post-filter starvation or
    // disconnected filtered HNSW subgraphs).
    const bool is_approximate =
        (trace.plan.chosen_strategy == HybridExecutionStrategy::FilteredHnswBeam ||
         trace.plan.chosen_strategy == HybridExecutionStrategy::PostFilterHnsw ||
         trace.plan.chosen_strategy == HybridExecutionStrategy::FilteredIvfPq);
    const size_t min_expected = (std::min)(query.top_k, trace.plan.temporal_candidate_count);
    if (is_approximate &&
        query.allow_fallback_to_exact &&
        has_exact_vector_access() &&
        candidates.size() < min_expected &&
        !std::isfinite(query.max_distance)) {
        trace.fallback_triggered = true;
        trace.actual_strategy = HybridExecutionStrategy::PreFilterExactScan;
        candidates.clear();
        s = execute_pre_filter_exact(
            query, trace.plan, lsm_snapshot.get(), rollup_state, resolved_simd, candidates, trace);
        if (!s.ok()) {
            return s;
        }
    } else {
        // Step 6: Optional two-stage exact SIMD re-ranking (e.g. FP16 HNSW -> FP32, IVF-PQ -> exact)
        apply_exact_rerank_if_needed(query, trace.plan, resolved_simd, candidates, trace);
    }

    // Step 7: Optional LSM enrichment & multi-signal hybrid score fusion + top-k truncation
    enrich_and_score_results(query, trace.plan, lsm_snapshot.get(), candidates, trace);

    out_results = std::move(candidates);
    trace.results_returned = out_results.size();
    if (trace.plan.total_active_vectors > 0) {
        const double eval_ratio =
            static_cast<double>(trace.distance_computations) /
            static_cast<double>(trace.plan.total_active_vectors);
        trace.candidate_pruning_ratio = (std::max)(0.0, 1.0 - eval_ratio);
    }

    const auto t_total_end = SteadyClock::now();
    trace.total_time_us =
        std::chrono::duration<double, std::micro>(t_total_end - t_total_start).count();

    record_stats(trace);
    if (out_trace != nullptr) {
        *out_trace = std::move(trace);
    }
    return Status::OK();
}

Status HybridQueryPlanner::execute_batch(
    std::span<const HybridQuery> queries,
    std::vector<std::vector<HybridSearchResult>>& out_results,
    size_t num_threads,
    std::vector<HybridQueryTrace>* out_traces) const {
    const size_t n = queries.size();
    out_results.assign(n, {});
    if (out_traces != nullptr) {
        out_traces->assign(n, HybridQueryTrace{});
    }
    if (n == 0) {
        return Status::OK();
    }

    // Ensure TemporalIndex is sorted once before spawning reader threads
    temporal_index_.ensure_sorted();

    const size_t workers = (std::max)(static_cast<size_t>(1), (std::min)(num_threads, n));
    if (workers == 1) {
        for (size_t i = 0; i < n; ++i) {
            Status s = execute(
                queries[i],
                out_results[i],
                out_traces != nullptr ? &(*out_traces)[i] : nullptr);
            if (!s.ok()) {
                return s;
            }
        }
        return Status::OK();
    }

    std::atomic<size_t> next_idx{0};
    std::mutex err_mutex;
    Status first_error = Status::OK();
    std::atomic<bool> failed{false};

    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (size_t t = 0; t < workers; ++t) {
        pool.emplace_back([&]() {
            while (!failed.load(std::memory_order_acquire)) {
                const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) {
                    break;
                }
                Status s = execute(
                    queries[idx],
                    out_results[idx],
                    out_traces != nullptr ? &(*out_traces)[idx] : nullptr);
                if (!s.ok()) {
                    std::lock_guard<std::mutex> lock(err_mutex);
                    if (first_error.ok()) {
                        first_error = s;
                    }
                    failed.store(true, std::memory_order_release);
                    break;
                }
            }
        });
    }

    for (auto& th : pool) {
        th.join();
    }
    return first_error;
}

void HybridQueryPlanner::record_stats(const HybridQueryTrace& trace) const noexcept {
    stats_.queries_executed.fetch_add(1, std::memory_order_relaxed);
    stats_.total_distance_computations.fetch_add(
        trace.distance_computations, std::memory_order_relaxed);
    stats_.total_latency_ns.fetch_add(
        static_cast<uint64_t>(trace.total_time_us * 1000.0), std::memory_order_relaxed);

    if (trace.short_circuited_empty) {
        stats_.short_circuit_empty_executions.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (trace.fallback_triggered) {
        stats_.fallback_executions.fetch_add(1, std::memory_order_relaxed);
    }

    switch (trace.actual_strategy) {
        case HybridExecutionStrategy::PreFilterExactScan:
            stats_.pre_filter_executions.fetch_add(1, std::memory_order_relaxed);
            break;
        case HybridExecutionStrategy::FilteredHnswBeam:
            stats_.filtered_hnsw_executions.fetch_add(1, std::memory_order_relaxed);
            break;
        case HybridExecutionStrategy::PostFilterHnsw:
            stats_.post_filter_hnsw_executions.fetch_add(1, std::memory_order_relaxed);
            break;
        case HybridExecutionStrategy::FilteredIvfPq:
            stats_.filtered_ivf_pq_executions.fetch_add(1, std::memory_order_relaxed);
            break;
        case HybridExecutionStrategy::TimeSeriesDrivenJoin:
            stats_.ts_driven_join_executions.fetch_add(1, std::memory_order_relaxed);
            break;
        default:
            break;
    }
}

HybridPlannerStats HybridQueryPlanner::stats() const noexcept {
    HybridPlannerStats st{};
    st.queries_executed = stats_.queries_executed.load(std::memory_order_relaxed);
    st.pre_filter_executions = stats_.pre_filter_executions.load(std::memory_order_relaxed);
    st.filtered_hnsw_executions = stats_.filtered_hnsw_executions.load(std::memory_order_relaxed);
    st.post_filter_hnsw_executions = stats_.post_filter_hnsw_executions.load(std::memory_order_relaxed);
    st.filtered_ivf_pq_executions = stats_.filtered_ivf_pq_executions.load(std::memory_order_relaxed);
    st.ts_driven_join_executions = stats_.ts_driven_join_executions.load(std::memory_order_relaxed);
    st.short_circuit_empty_executions = stats_.short_circuit_empty_executions.load(std::memory_order_relaxed);
    st.fallback_executions = stats_.fallback_executions.load(std::memory_order_relaxed);
    st.total_distance_computations = stats_.total_distance_computations.load(std::memory_order_relaxed);
    st.total_latency_ns = stats_.total_latency_ns.load(std::memory_order_relaxed);
    return st;
}

void HybridQueryPlanner::reset_stats() noexcept {
    stats_.queries_executed.store(0, std::memory_order_relaxed);
    stats_.pre_filter_executions.store(0, std::memory_order_relaxed);
    stats_.filtered_hnsw_executions.store(0, std::memory_order_relaxed);
    stats_.post_filter_hnsw_executions.store(0, std::memory_order_relaxed);
    stats_.filtered_ivf_pq_executions.store(0, std::memory_order_relaxed);
    stats_.ts_driven_join_executions.store(0, std::memory_order_relaxed);
    stats_.short_circuit_empty_executions.store(0, std::memory_order_relaxed);
    stats_.fallback_executions.store(0, std::memory_order_relaxed);
    stats_.total_distance_computations.store(0, std::memory_order_relaxed);
    stats_.total_latency_ns.store(0, std::memory_order_relaxed);
}

// ============================================================================
// EXPLAIN / EXPLAIN ANALYZE Formatters & Selectivity Sweep Benchmark
// ============================================================================

std::string format_hybrid_plan(const HybridQueryPlan& plan) {
    std::ostringstream oss;
    oss << "=== VortexDB Hybrid Query Plan (EXPLAIN) ===\n"
        << "  Strategy:         " << hybrid_strategy_name(plan.chosen_strategy) << "\n"
        << "  Metric / Dims:    " << metric_type_name(plan.effective_metric)
        << " (" << plan.dimensions << "-D)\n"
        << "  Active Vectors:   " << plan.total_active_vectors
        << " | Temporal Candidates: " << plan.temporal_candidate_count
        << " (" << std::fixed << std::setprecision(2)
        << (plan.temporal_selectivity * 100.0) << "%)\n"
        << "  Est. Selectivity: " << std::setprecision(2)
        << (plan.estimated_combined_selectivity * 100.0) << "%"
        << " | Exact Rerank: " << (plan.uses_exact_rerank ? "yes" : "no")
        << " | Short-Circuit Empty: " << (plan.short_circuit_empty ? "yes" : "no") << "\n"
        << "  Rationale:        " << plan.rationale << "\n";

    if (!plan.candidate_plans.empty()) {
        oss << "  Candidate Cost Table:\n"
            << "    " << std::left << std::setw(22) << "Strategy"
            << std::setw(10) << "Eligible"
            << std::right << std::setw(14) << "Est.Cost"
            << std::setw(12) << "Est.Evals" << "  Notes\n";
        for (const auto& c : plan.candidate_plans) {
            oss << "    " << std::left << std::setw(22) << hybrid_strategy_name(c.strategy)
                << std::setw(10) << (c.eligible ? "yes" : "no");
            if (c.eligible) {
                oss << std::right << std::setw(14) << std::fixed << std::setprecision(1)
                    << c.estimated_cost
                    << std::setw(12) << c.estimated_distance_evals;
            } else {
                oss << std::right << std::setw(14) << "-"
                    << std::setw(12) << "-";
            }
            oss << "  " << c.note << "\n";
        }
    }
    return oss.str();
}

std::string format_hybrid_trace(const HybridQueryTrace& trace) {
    std::ostringstream oss;
    oss << format_hybrid_plan(trace.plan)
        << "--- Execution Telemetry (EXPLAIN ANALYZE) ---\n"
        << "  Actual Strategy:  " << hybrid_strategy_name(trace.actual_strategy)
        << (trace.fallback_triggered ? " [FALLBACK]" : "")
        << (trace.short_circuited_empty ? " [SHORT-CIRCUIT]" : "") << "\n"
        << "  Results Returned: " << trace.results_returned
        << " | Distance Evals: " << trace.distance_computations
        << " | Pruning: " << std::fixed << std::setprecision(1)
        << (trace.candidate_pruning_ratio * 100.0) << "%\n"
        << "  LSM Scans/Gets:   " << trace.lsm_points_scanned << " / " << trace.lsm_point_lookups
        << " | Rollup Buckets/Matched: " << trace.rollup_buckets_evaluated
        << " / " << trace.rollup_windows_matched << "\n"
        << "  Latency (us):     total=" << std::setprecision(1) << trace.total_time_us
        << " (plan=" << trace.plan_time_us
        << ", ts=" << trace.ts_filter_time_us
        << ", vec=" << trace.vector_search_time_us
        << ", rerank=" << trace.rerank_time_us << ")\n";
    return oss.str();
}

Status run_hybrid_selectivity_benchmark(
    const HybridQueryPlanner& planner,
    const VectorTable& queries,
    size_t k,
    const std::vector<double>& selectivities,
    HybridSelectivityBenchmarkReport& out_report,
    uint32_t ef_search) {
    out_report = HybridSelectivityBenchmarkReport{};
    if (queries.empty() || k == 0 || selectivities.empty()) {
        return Status::InvalidArgument("Benchmark requires non-empty queries, k > 0, and selectivities");
    }
    if (!planner.has_exact_vector_access()) {
        return Status::InvalidArgument("Benchmark requires exact vector access for ground truth");
    }

    const TemporalIndexStats tstats = planner.temporal_index().stats();
    if (tstats.total_entries == 0) {
        return Status::InvalidArgument("Planner TemporalIndex is empty");
    }

    out_report.base_count = tstats.total_entries;
    out_report.query_count = queries.count();
    out_report.k = k;
    out_report.dimensions = planner.vector_dimensions();
    out_report.metric = planner.default_metric();

    const Timestamp ts_span = tstats.max_timestamp - tstats.min_timestamp;
    const bool has_hnsw = (planner.sources().hnsw_index != nullptr);

    for (double target_sel : selectivities) {
        const double sel = (std::max)(0.001, (std::min)(1.0, target_sel));
        const Timestamp win_width = (sel >= 1.0)
            ? ts_span
            : static_cast<Timestamp>(static_cast<double>(ts_span) * sel);

        HybridSelectivityBenchmarkRow row{};
        row.target_selectivity = sel;

        double actual_sel_sum = 0.0;
        double auto_recall_sum = 0.0;
        double auto_lat_sum = 0.0;
        double auto_evals_sum = 0.0;

        double pre_lat_sum = 0.0;
        double pre_evals_sum = 0.0;

        double fhnsw_recall_sum = 0.0;
        double fhnsw_lat_sum = 0.0;
        double fhnsw_evals_sum = 0.0;

        double post_recall_sum = 0.0;
        double post_lat_sum = 0.0;
        double post_complete_sum = 0.0;

        std::unordered_map<HybridExecutionStrategy, size_t> auto_strategy_votes;

        for (size_t qi = 0; qi < queries.count(); ++qi) {
            // Slide window deterministically across the timeline for unbiased sampling
            const Timestamp max_offset = (ts_span > win_width) ? (ts_span - win_width) : 0;
            const Timestamp offset = (queries.count() > 1 && max_offset > 0)
                ? static_cast<Timestamp>(
                      (static_cast<double>(qi) / static_cast<double>(queries.count() - 1)) *
                      static_cast<double>(max_offset))
                : 0;
            const Timestamp w_start = tstats.min_timestamp + offset;
            const Timestamp w_end = (sel >= 1.0) ? tstats.max_timestamp : (w_start + win_width);

            HybridQuery base_q = HybridQuery::anomaly_window(
                queries.get_by_slot(qi), k, w_start, w_end);
            base_q.ef_search = ef_search;

            // 1. Exact PreFilter ground truth
            std::vector<HybridSearchResult> gt_res;
            HybridQueryTrace gt_trace{};
            HybridQuery pre_q = base_q;
            pre_q.strategy = HybridExecutionStrategy::PreFilterExactScan;
            Status s = planner.execute(pre_q, gt_res, &gt_trace);
            if (!s.ok()) {
                return s;
            }
            actual_sel_sum += gt_trace.plan.temporal_selectivity;
            pre_lat_sum += gt_trace.total_time_us;
            pre_evals_sum += static_cast<double>(gt_trace.distance_computations);

            const size_t denom = (std::min)(k, gt_res.size());
            const auto calc_recall = [&](const std::vector<HybridSearchResult>& approx) -> double {
                if (denom == 0) {
                    return approx.empty() ? 1.0 : 0.0;
                }
                const float kth_dist = gt_res[denom - 1].vector_distance;
                std::unordered_set<VectorId> gt_ids;
                gt_ids.reserve(denom * 2);
                for (size_t i = 0; i < denom; ++i) {
                    gt_ids.insert(gt_res[i].vector_id);
                }
                size_t hits = 0;
                const size_t lim = (std::min)(denom, approx.size());
                for (size_t i = 0; i < lim; ++i) {
                    if (gt_ids.count(approx[i].vector_id) > 0 ||
                        approx[i].vector_distance <= kth_dist + 1e-4f) {
                        ++hits;
                    }
                }
                return static_cast<double>(hits) / static_cast<double>(denom);
            };

            // 2. CBO Auto
            std::vector<HybridSearchResult> auto_res;
            HybridQueryTrace auto_trace{};
            HybridQuery auto_q = base_q;
            auto_q.strategy = HybridExecutionStrategy::Auto;
            s = planner.execute(auto_q, auto_res, &auto_trace);
            if (!s.ok()) {
                return s;
            }
            auto_strategy_votes[auto_trace.plan.chosen_strategy]++;
            auto_recall_sum += calc_recall(auto_res);
            auto_lat_sum += auto_trace.total_time_us;
            auto_evals_sum += static_cast<double>(auto_trace.distance_computations);

            // 3. Fixed FilteredHnswBeam & 4. Fixed PostFilterHnsw (no fallback, showing true starvation)
            if (has_hnsw) {
                std::vector<HybridSearchResult> fh_res;
                HybridQueryTrace fh_trace{};
                HybridQuery fh_q = base_q;
                fh_q.strategy = HybridExecutionStrategy::FilteredHnswBeam;
                fh_q.allow_fallback_to_exact = false;
                s = planner.execute(fh_q, fh_res, &fh_trace);
                if (!s.ok()) {
                    return s;
                }
                fhnsw_recall_sum += calc_recall(fh_res);
                fhnsw_lat_sum += fh_trace.total_time_us;
                fhnsw_evals_sum += static_cast<double>(fh_trace.distance_computations);

                std::vector<HybridSearchResult> pf_res;
                HybridQueryTrace pf_trace{};
                HybridQuery pf_q = base_q;
                pf_q.strategy = HybridExecutionStrategy::PostFilterHnsw;
                pf_q.allow_fallback_to_exact = false;
                pf_q.post_filter_oversample_factor = 2.0;
                s = planner.execute(pf_q, pf_res, &pf_trace);
                if (!s.ok()) {
                    return s;
                }
                post_recall_sum += calc_recall(pf_res);
                post_lat_sum += pf_trace.total_time_us;
                post_complete_sum += (denom == 0)
                    ? 1.0
                    : static_cast<double>((std::min)(denom, pf_res.size())) /
                          static_cast<double>(denom);
            }
        }

        const double nq = static_cast<double>(queries.count());
        row.actual_selectivity = actual_sel_sum / nq;

        // Dominant CBO strategy across queries in this selectivity band
        size_t best_votes = 0;
        for (const auto& kv : auto_strategy_votes) {
            if (kv.second > best_votes) {
                best_votes = kv.second;
                row.auto_strategy = kv.first;
            }
        }

        row.auto_recall_at_k = auto_recall_sum / nq;
        row.auto_mean_latency_us = auto_lat_sum / nq;
        row.auto_avg_dist_evals = auto_evals_sum / nq;
        row.prefilter_mean_latency_us = pre_lat_sum / nq;
        row.prefilter_avg_dist_evals = pre_evals_sum / nq;

        if (has_hnsw) {
            row.filtered_hnsw_recall_at_k = fhnsw_recall_sum / nq;
            row.filtered_hnsw_mean_latency_us = fhnsw_lat_sum / nq;
            row.filtered_hnsw_avg_dist_evals = fhnsw_evals_sum / nq;
            row.postfilter_recall_at_k = post_recall_sum / nq;
            row.postfilter_mean_latency_us = post_lat_sum / nq;
            row.postfilter_hit_completeness = post_complete_sum / nq;
        }

        out_report.rows.push_back(row);
    }

    return Status::OK();
}

std::string format_hybrid_benchmark_report(const HybridSelectivityBenchmarkReport& report) {
    std::ostringstream oss;
    oss << "=== VortexDB Hybrid Query Planner Selectivity Sweep ===\n"
        << "Base=" << report.base_count
        << " | Queries=" << report.query_count
        << " | Dim=" << report.dimensions
        << " | k=" << report.k
        << " | Metric=" << metric_type_name(report.metric) << "\n"
        << std::left << std::setw(8) << "Sel%"
        << std::setw(20) << "CBO Strategy"
        << std::right << std::setw(10) << "AutoR@k"
        << std::setw(11) << "AutoEvals"
        << std::setw(11) << "PreEvals"
        << std::setw(11) << "FHnswR@k"
        << std::setw(11) << "PostR@k"
        << std::setw(11) << "PostFill%\n"
        << std::string(93, '-') << "\n";

    for (const auto& r : report.rows) {
        oss << std::left << std::fixed
            << std::setw(8) << (std::to_string(static_cast<int>(std::round(r.actual_selectivity * 100.0))) + "%")
            << std::setw(20) << hybrid_strategy_name(r.auto_strategy)
            << std::right
            << std::setw(10) << std::setprecision(4) << r.auto_recall_at_k
            << std::setw(11) << std::setprecision(1) << r.auto_avg_dist_evals
            << std::setw(11) << std::setprecision(1) << r.prefilter_avg_dist_evals
            << std::setw(11) << std::setprecision(4) << r.filtered_hnsw_recall_at_k
            << std::setw(11) << std::setprecision(4) << r.postfilter_recall_at_k
            << std::setw(10) << std::setprecision(1) << (r.postfilter_hit_completeness * 100.0) << "%\n";
    }
    return oss.str();
}

} // namespace vortex
