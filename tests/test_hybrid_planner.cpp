#include "vortex/vortex.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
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
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day21_hybrid_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

bool approx_eq(double a, double b, double tol = 1e-4) {
    if (std::isnan(a) || std::isnan(b)) {
        return false;
    }
    return std::abs(a - b) <= tol;
}

struct TestRng {
    uint64_t state;
    explicit TestRng(uint64_t seed) noexcept : state(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    float next_float(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + static_cast<float>(u) * (hi - lo);
    }
};

// Build a clustered temporal dataset: N vectors with evenly spaced timestamps
// [ts_base, ts_base + (N - 1) * ts_step] across `num_series` sensors.
void build_temporal_vector_dataset(
    uint32_t dims,
    size_t count,
    size_t num_clusters,
    size_t num_series,
    vortex::Timestamp ts_base,
    vortex::Timestamp ts_step,
    uint64_t seed,
    vortex::VectorTable& out_table,
    std::vector<uint64_t>& out_series,
    std::vector<uint64_t>& out_tags,
    bool unit_normalize = false) {
    using namespace vortex;
    VORTEX_CHECK(VectorTable::create(dims, VectorPrecision::FP32, out_table, count).ok());
    out_series.resize(count);
    out_tags.resize(count);

    TestRng rng(seed);
    std::vector<std::vector<float>> centers(num_clusters, std::vector<float>(dims, 0.0f));
    for (size_t c = 0; c < num_clusters; ++c) {
        for (uint32_t d = 0; d < dims; ++d) {
            centers[c][d] = rng.next_float(-2.0f, 2.0f);
        }
    }

    std::vector<float> buf(dims, 0.0f);
    for (size_t i = 0; i < count; ++i) {
        const size_t c = static_cast<size_t>(rng.next_u64() % num_clusters);
        for (uint32_t d = 0; d < dims; ++d) {
            buf[d] = centers[c][d] + rng.next_float(-0.35f, 0.35f);
        }
        if (unit_normalize) {
            normalize_l2(std::span<float>(buf));
        }
        const VectorId id = 1000u + static_cast<VectorId>(i);
        const Timestamp ts = ts_base + static_cast<Timestamp>(i) * ts_step;
        VORTEX_CHECK(out_table.append(id, VectorSpan(buf), ts).ok());
        out_series[i] = 1u + (i % num_series);
        // Tag bit 0: anomaly candidate (every 3rd), Tag bit 1: calibrated (every 2nd), Tag bit 2: flagged (every 10th)
        uint64_t tags = 0;
        if (i % 3 == 0) tags |= 0x1ull;
        if (i % 2 == 0) tags |= 0x2ull;
        if (i % 10 == 0) tags |= 0x4ull;
        out_tags[i] = tags;
    }
}

double compute_hybrid_recall(
    const std::vector<vortex::HybridSearchResult>& exact,
    const std::vector<vortex::HybridSearchResult>& approx,
    size_t k) {
    const size_t denom = (std::min)(k, exact.size());
    if (denom == 0) {
        return approx.empty() ? 1.0 : 0.0;
    }
    const float kth_dist = exact[denom - 1].vector_distance;
    std::unordered_set<vortex::VectorId> gt_ids;
    for (size_t i = 0; i < denom; ++i) {
        gt_ids.insert(exact[i].vector_id);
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
}

// ============================================================================
// Test 1: TemporalIndex, Anomaly Window Exact Oracle, Tags & MMap Support
// ============================================================================
void test_temporal_index_and_anomaly_window_exact_oracle() {
    using namespace vortex;
    std::cout << "[TEST 1] TemporalIndex & anomaly window exact oracle (L2/Cosine/Dot + MMap)..."
              << std::endl;

    const auto dir = fresh_test_dir("exact_oracle");

    VectorTable table;
    std::vector<uint64_t> series;
    std::vector<uint64_t> tags;
    build_temporal_vector_dataset(
        /*dims=*/32, /*count=*/600, /*clusters=*/12, /*series=*/4,
        /*ts_base=*/1000, /*ts_step=*/10, /*seed=*/2101, table, series, tags);

    // Persist to .vtxvec and open zero-copy MMapVectorTable
    const auto vec_path = dir / "telemetry_embeddings.vtxvec";
    VORTEX_CHECK(table.save(vec_path).ok());
    MMapVectorTable mmap_table;
    VORTEX_CHECK(mmap_table.open(vec_path, true).ok());

    HybridPlannerSources sources{};
    sources.mmap_vector_table = &mmap_table;
    HybridQueryPlanner planner(sources);
    VORTEX_CHECK(planner.rebuild_temporal_index(
        [&](VectorId id, Timestamp) { return series[static_cast<size_t>(id - 1000u)]; },
        [&](VectorId id, Timestamp) { return tags[static_cast<size_t>(id - 1000u)]; }).ok());

    // Verify TemporalIndex O(log N) boundary semantics (inclusive vs exclusive)
    const TemporalIndexStats tstats = planner.temporal_index().stats();
    VORTEX_CHECK(tstats.total_entries == 600);
    VORTEX_CHECK(tstats.distinct_series == 4);
    VORTEX_CHECK(tstats.min_timestamp == 1000);
    VORTEX_CHECK(tstats.max_timestamp == 1000 + 599 * 10);

    // [2000, 2990] contains exactly 100 vectors (ts = 2000, 2010, ..., 2990)
    VORTEX_CHECK(planner.temporal_index().count_in_window(TemporalWindow{2000, 2990, true, true}) == 100);
    // (2000, 2990) excludes both endpoints -> 98 vectors
    VORTEX_CHECK(planner.temporal_index().count_in_window(TemporalWindow{2000, 2990, false, false}) == 98);
    // Single series 2 inside [2000, 2990] -> 25 vectors
    const std::vector<uint64_t> sid2 = {2};
    VORTEX_CHECK(planner.temporal_index().count_in_window(TemporalWindow{2000, 2990, true, true}, sid2) == 25);
    // Duplicate series IDs must not double-count
    const std::vector<uint64_t> dup_sid2 = {2, 2, 2};
    VORTEX_CHECK(planner.temporal_index().count_in_window(TemporalWindow{2000, 2990, true, true}, dup_sid2) == 25);
    // Inverted / empty window -> 0
    VORTEX_CHECK(planner.temporal_index().count_in_window(TemporalWindow{3000, 2000, true, true}) == 0);
    VORTEX_CHECK(planner.temporal_index().count_in_window(TemporalWindow{2000, 2000, false, true}) == 0);

    // Build an anomaly signature vector from slot 150 (ts = 2500, series = 3) with slight perturbation
    std::vector<float> sig(32);
    const VectorSpan anchor = table.get_by_slot(150);
    for (uint32_t d = 0; d < 32; ++d) {
        sig[d] = anchor[d] + 0.02f;
    }

    // Verify exact oracle parity across ALL 3 metrics with temporal + series + tag + radius filters
    for (MetricType m : {MetricType::L2Distance, MetricType::CosineSimilarity, MetricType::DotProduct}) {
        HybridQuery q = HybridQuery::anomaly_window(VectorSpan(sig), 8, 2000, 3500);
        q.override_metric = true;
        q.metric = m;
        q.series_ids = {1, 3};
        q.required_tag_mask = 0x1ull;  // bit 0 required
        q.excluded_tag_mask = 0x4ull;  // bit 2 excluded

        std::vector<HybridSearchResult> res;
        HybridQueryTrace trace{};
        VORTEX_CHECK(planner.execute(q, res, &trace).ok());
        VORTEX_CHECK(!res.empty());
        VORTEX_CHECK(trace.actual_strategy == HybridExecutionStrategy::PreFilterExactScan);

        // Independent brute-force oracle
        std::vector<std::pair<float, VectorId>> expected;
        for (size_t i = 0; i < table.count(); ++i) {
            const Timestamp ts = table.timestamp_at(i);
            const uint64_t sid = series[i];
            const uint64_t tg = tags[i];
            if (ts < 2000 || ts > 3500) continue;
            if (sid != 1 && sid != 3) continue;
            if ((tg & 0x1ull) != 0x1ull || (tg & 0x4ull) != 0ull) continue;
            const float d = compute_distance(VectorSpan(sig), table.get_by_slot(i), m);
            expected.emplace_back(d, table.id_at(i));
        }
        std::sort(expected.begin(), expected.end());
        if (expected.size() > 8) expected.resize(8);

        VORTEX_CHECK(res.size() == expected.size());
        for (size_t i = 0; i < res.size(); ++i) {
            VORTEX_CHECK(res[i].vector_id == expected[i].second);
            VORTEX_CHECK(approx_eq(res[i].vector_distance, expected[i].first, 1e-4));
            VORTEX_CHECK(res[i].timestamp >= 2000 && res[i].timestamp <= 3500);
            VORTEX_CHECK(res[i].series_id == 1 || res[i].series_id == 3);
            VORTEX_CHECK((res[i].tag_bits & 0x1ull) == 0x1ull);
            VORTEX_CHECK((res[i].tag_bits & 0x4ull) == 0ull);
        }
    }

    // Verify max_distance threshold filtering + custom_predicate
    {
        HybridQuery q = HybridQuery::anomaly_window(VectorSpan(sig), 10, 2000, 3500);
        q.override_metric = true;
        q.metric = MetricType::L2Distance;
        q.max_distance = 0.5f;
        q.custom_predicate = [](VectorId id, uint64_t, Timestamp, uint64_t) {
            return (id % 2u) == 0u;
        };
        std::vector<HybridSearchResult> res;
        VORTEX_CHECK(planner.execute(q, res).ok());
        VORTEX_CHECK(!res.empty()); // anchor id=1150 is even and distance ~0.113 < 0.5
        VORTEX_CHECK(res[0].vector_id == 1150u);
        for (const auto& r : res) {
            VORTEX_CHECK(r.vector_distance <= 0.5f + 1e-5f);
            VORTEX_CHECK((r.vector_id % 2u) == 0u);
        }
    }

    // Verify incremental upsert / remove on TemporalIndex
    {
        VORTEX_CHECK(planner.remove_temporal_entry(1150u));
        VORTEX_CHECK(!planner.remove_temporal_entry(1150u));
        VORTEX_CHECK(planner.temporal_index().size() == 599);

        TemporalVectorEntry readded{2500, 3, 1150u, 150u, 0x3ull};
        planner.upsert_temporal_entry(readded);
        VORTEX_CHECK(planner.temporal_index().size() == 600);
    }

    std::cout << "  [PASS] Exact oracle verified across L2/Cosine/DotProduct & MMapVectorTable."
              << std::endl;
}

// ============================================================================
// Test 2: Cost-Based Optimizer (CBO) Phase Transitions, Metric Mismatch & EXPLAIN
// ============================================================================
void test_cost_based_optimizer_plan_transitions_and_explain() {
    using namespace vortex;
    std::cout << "[TEST 2] Cost-Based Optimizer strategy transitions & EXPLAIN..." << std::endl;

    VectorTable table;
    std::vector<uint64_t> series;
    std::vector<uint64_t> tags;
    build_temporal_vector_dataset(
        /*dims=*/64, /*count=*/2400, /*clusters=*/30, /*series=*/4,
        /*ts_base=*/1000, /*ts_step=*/1000, /*seed=*/2102, table, series, tags);

    HnswConfig hcfg{};
    hcfg.dimensions = 64;
    hcfg.max_m = 12;
    hcfg.max_m0 = 24;
    hcfg.ef_construction = 100;
    hcfg.default_ef_search = 64;
    hcfg.metric = MetricType::L2Distance;
    hcfg.seed = 2102;

    HnswIndex hnsw;
    VORTEX_CHECK(HnswIndex::build_from(table, hcfg, hnsw).ok());

    HybridPlannerSources sources{};
    sources.hnsw_index = &hnsw;
    sources.vector_table = &table;
    HybridQueryPlanner planner(sources);

    const VectorSpan qvec = table.get_by_slot(1200);

    // 1. Empty window short-circuit (0 distance evaluations!)
    {
        HybridQuery q = HybridQuery::anomaly_window(qvec, 10, 99'000'000, 100'000'000);
        HybridQueryPlan plan{};
        VORTEX_CHECK(planner.explain(q, plan).ok());
        VORTEX_CHECK(plan.short_circuit_empty);
        VORTEX_CHECK(plan.temporal_candidate_count == 0);

        std::vector<HybridSearchResult> res;
        HybridQueryTrace trace{};
        VORTEX_CHECK(planner.execute(q, res, &trace).ok());
        VORTEX_CHECK(res.empty());
        VORTEX_CHECK(trace.short_circuited_empty);
        VORTEX_CHECK(trace.distance_computations == 0);
    }

    // 2. Tight window (~2.5% = 60 vectors) -> CBO selects PreFilterExactScan
    {
        HybridQuery q = HybridQuery::anomaly_window(qvec, 10, 1'170'000, 1'229'000);
        HybridQueryPlan plan{};
        VORTEX_CHECK(planner.explain(q, plan).ok());
        VORTEX_CHECK(plan.chosen_strategy == HybridExecutionStrategy::PreFilterExactScan);
        VORTEX_CHECK(plan.temporal_candidate_count == 60);
        VORTEX_CHECK(plan.candidate_plans.size() == 5);

        std::vector<HybridSearchResult> res;
        HybridQueryTrace trace{};
        VORTEX_CHECK(planner.execute(q, res, &trace).ok());
        VORTEX_CHECK(res.size() == 10);
        VORTEX_CHECK(res[0].vector_id == table.id_at(1200));
        VORTEX_CHECK(trace.distance_computations == 60);

        const std::string explain_txt = format_hybrid_plan(plan);
        const std::string trace_txt = format_hybrid_trace(trace);
        VORTEX_CHECK(explain_txt.find("PreFilterExactScan") != std::string::npos);
        VORTEX_CHECK(trace_txt.find("EXPLAIN ANALYZE") != std::string::npos);
    }

    // 3. Mid-selectivity window (~40% = 960 vectors) -> CBO selects FilteredHnswBeam
    {
        HybridQuery q = HybridQuery::anomaly_window(qvec, 10, 720'000, 1'679'000);
        HybridQueryPlan plan{};
        VORTEX_CHECK(planner.explain(q, plan).ok());
        VORTEX_CHECK(plan.chosen_strategy == HybridExecutionStrategy::FilteredHnswBeam);

        std::vector<HybridSearchResult> auto_res;
        HybridQueryTrace auto_trace{};
        VORTEX_CHECK(planner.execute(q, auto_res, &auto_trace).ok());
        VORTEX_CHECK(auto_res.size() == 10);
        for (const auto& r : auto_res) {
            VORTEX_CHECK(r.timestamp >= 720'000 && r.timestamp <= 1'679'000);
        }

        // Compare against exact oracle
        HybridQuery exact_q = q;
        exact_q.strategy = HybridExecutionStrategy::PreFilterExactScan;
        std::vector<HybridSearchResult> exact_res;
        VORTEX_CHECK(planner.execute(exact_q, exact_res).ok());
        const double recall = compute_hybrid_recall(exact_res, auto_res, 10);
        VORTEX_CHECK(recall >= 0.90);
    }

    // 4. Broad window (~95% = 2280 vectors) -> CBO selects PostFilterHnsw
    {
        HybridQuery q = HybridQuery::anomaly_window(qvec, 10, 61'000, 2'340'000);
        HybridQueryPlan plan{};
        VORTEX_CHECK(planner.explain(q, plan).ok());
        VORTEX_CHECK(plan.chosen_strategy == HybridExecutionStrategy::PostFilterHnsw);

        std::vector<HybridSearchResult> auto_res;
        HybridQueryTrace auto_trace{};
        VORTEX_CHECK(planner.execute(q, auto_res, &auto_trace).ok());
        VORTEX_CHECK(auto_res.size() == 10);
        VORTEX_CHECK(auto_res[0].vector_id == table.id_at(1200));
        VORTEX_CHECK(!auto_trace.fallback_triggered);
        VORTEX_CHECK(auto_trace.distance_computations < 1500); // much faster than scanning 2280
    }

    // 5. Metric mismatch (HNSW is L2, query overrides to CosineSimilarity) -> safely routes to PreFilterExactScan
    {
        HybridQuery q = HybridQuery::anomaly_window(qvec, 10, 1000, 2'400'000);
        q.override_metric = true;
        q.metric = MetricType::CosineSimilarity;
        HybridQueryPlan plan{};
        VORTEX_CHECK(planner.explain(q, plan).ok());
        VORTEX_CHECK(plan.chosen_strategy == HybridExecutionStrategy::PreFilterExactScan);
        bool saw_hnsw_ineligible = false;
        for (const auto& c : plan.candidate_plans) {
            if (c.strategy == HybridExecutionStrategy::FilteredHnswBeam) {
                VORTEX_CHECK(!c.eligible);
                VORTEX_CHECK(c.note.find("mismatch") != std::string::npos);
                saw_hnsw_ineligible = true;
            }
        }
        VORTEX_CHECK(saw_hnsw_ineligible);
    }

    std::cout << "  [PASS] CBO transitions (Empty -> PreFilter -> FilteredHnsw -> PostFilter + MetricMismatch) verified."
              << std::endl;
}

// ============================================================================
// Test 3: Post-Filter Starvation, Exact Fallback & FP16 -> FP32 SIMD Re-Ranking
// ============================================================================
void test_filtered_hnsw_postfilter_starvation_and_exact_fallback() {
    using namespace vortex;
    std::cout << "[TEST 3] Post-filter starvation fallback & FP16->FP32 two-stage re-ranking..."
              << std::endl;

    VectorTable fp32_table;
    std::vector<uint64_t> series;
    std::vector<uint64_t> tags;
    build_temporal_vector_dataset(
        /*dims=*/64, /*count=*/1500, /*clusters=*/20, /*series=*/3,
        /*ts_base=*/1000, /*ts_step=*/10, /*seed=*/2103, fp32_table, series, tags);

    // Build compact FP16 HNSW graph while keeping FP32 VectorTable for exact re-ranking
    HnswConfig hcfg{};
    hcfg.dimensions = 64;
    hcfg.max_m = 12;
    hcfg.max_m0 = 24;
    hcfg.ef_construction = 100;
    hcfg.default_ef_search = 64;
    hcfg.metric = MetricType::L2Distance;
    hcfg.storage_precision = VectorPrecision::FP16;
    hcfg.seed = 2103;

    HnswIndex fp16_hnsw;
    VORTEX_CHECK(HnswIndex::build_from(fp32_table, hcfg, fp16_hnsw).ok());

    HybridPlannerSources sources{};
    sources.hnsw_index = &fp16_hnsw;
    sources.vector_table = &fp32_table;
    HybridQueryPlanner planner(sources);

    // Pick a query vector far in time from the narrow target window [1000, 1290] (30 vectors = 2%)
    // so unfiltered HNSW top-20 hits mostly fall outside [1000, 1290].
    const VectorSpan far_q = fp32_table.get_by_slot(1400);

    // 1. Forced PostFilterHnsw WITHOUT fallback (tight oversample) -> experiences starvation (< 10 hits)
    HybridQuery starved_q = HybridQuery::anomaly_window(far_q, 10, 1000, 1290);
    starved_q.strategy = HybridExecutionStrategy::PostFilterHnsw;
    starved_q.post_filter_oversample_factor = 1.25;
    starved_q.allow_fallback_to_exact = false;

    std::vector<HybridSearchResult> starved_res;
    HybridQueryTrace starved_trace{};
    VORTEX_CHECK(planner.execute(starved_q, starved_res, &starved_trace).ok());
    VORTEX_CHECK(!starved_trace.fallback_triggered);
    VORTEX_CHECK(starved_res.size() < 10);

    // 2. Same forced PostFilterHnsw WITH fallback enabled -> detects starvation and recovers 100% exact top-10!
    HybridQuery fallback_q = starved_q;
    fallback_q.allow_fallback_to_exact = true;

    std::vector<HybridSearchResult> fb_res;
    HybridQueryTrace fb_trace{};
    VORTEX_CHECK(planner.execute(fallback_q, fb_res, &fb_trace).ok());
    VORTEX_CHECK(fb_trace.fallback_triggered);
    VORTEX_CHECK(fb_trace.actual_strategy == HybridExecutionStrategy::PreFilterExactScan);
    VORTEX_CHECK(fb_res.size() == 10);

    // Compare against exact oracle
    HybridQuery exact_q = starved_q;
    exact_q.strategy = HybridExecutionStrategy::PreFilterExactScan;
    std::vector<HybridSearchResult> exact_res;
    VORTEX_CHECK(planner.execute(exact_q, exact_res).ok());
    VORTEX_CHECK(compute_hybrid_recall(exact_res, fb_res, 10) >= 0.999);

    // 3. Verify automatic two-stage FP16 HNSW -> FP32 exact SIMD re-ranking on mid-selectivity window
    HybridQuery rerank_q = HybridQuery::anomaly_window(far_q, 10, 5000, 14500);
    rerank_q.strategy = HybridExecutionStrategy::FilteredHnswBeam;
    rerank_q.rerank_candidates = 40;
    std::vector<HybridSearchResult> rr_res;
    HybridQueryTrace rr_trace{};
    VORTEX_CHECK(planner.execute(rerank_q, rr_res, &rr_trace).ok());
    VORTEX_CHECK(rr_trace.plan.uses_exact_rerank);
    VORTEX_CHECK(rr_trace.rerank_evaluations > 0);
    VORTEX_CHECK(rr_res.size() == 10);

    // Returned distances must match exact FP32 L2 distance (not FP16 quantized distance)
    for (const auto& r : rr_res) {
        VectorSpan fp32_v{};
        VORTEX_CHECK(fp32_table.get(r.vector_id, fp32_v).ok());
        const float exact_d = compute_distance(far_q, fp32_v, MetricType::L2Distance);
        VORTEX_CHECK(approx_eq(r.vector_distance, exact_d, 1e-4));
    }

    std::cout << "  [PASS] Starved PostFilter (" << starved_res.size()
              << "/10) recovered to 10/10 exact via fallback; FP16->FP32 re-ranking verified."
              << std::endl;
}

// ============================================================================
// Test 4: Filtered IVF-PQ Probing + Zero-Copy MMapVectorTable Re-Ranking
// ============================================================================
void test_filtered_ivf_pq_and_mmap_exact_reranking() {
    using namespace vortex;
    std::cout << "[TEST 4] Filtered IVF-PQ Voronoi probing + MMap exact re-ranking..."
              << std::endl;

    const auto dir = fresh_test_dir("ivf_pq_hybrid");

    VectorTable table;
    std::vector<uint64_t> series;
    std::vector<uint64_t> tags;
    build_temporal_vector_dataset(
        /*dims=*/32, /*count=*/1200, /*clusters=*/16, /*series=*/4,
        /*ts_base=*/10000, /*ts_step=*/100, /*seed=*/2104, table, series, tags,
        /*unit_normalize=*/true);

    const auto vec_path = dir / "ivf_base.vtxvec";
    VORTEX_CHECK(table.save(vec_path).ok());
    MMapVectorTable mmap_table;
    VORTEX_CHECK(mmap_table.open(vec_path, true).ok());

    IvfPqConfig icfg{};
    icfg.dimensions = 32;
    icfg.num_lists = 16;
    icfg.num_subspaces = 8;
    icfg.bits_per_code = 8;
    icfg.metric = MetricType::L2Distance;
    icfg.by_residual = true;
    icfg.default_nprobe = 6;
    icfg.seed = 2104;

    IvfPqIndex ivf;
    VORTEX_CHECK(IvfPqIndex::build_from(table, icfg, ivf).ok());

    HybridPlannerSources sources{};
    sources.ivf_pq_index = &ivf;
    sources.mmap_vector_table = &mmap_table;
    HybridQueryPlanner planner(sources);
    VORTEX_CHECK(planner.rebuild_temporal_index(
        [&](VectorId id, Timestamp) { return series[static_cast<size_t>(id - 1000u)]; },
        [&](VectorId id, Timestamp) { return tags[static_cast<size_t>(id - 1000u)]; }).ok());

    // Broad window (50% = 600 vectors) with L2 and Cosine metrics via FilteredIvfPq
    for (MetricType m : {MetricType::L2Distance, MetricType::CosineSimilarity}) {
        double recall_sum = 0.0;
        const size_t nq = 10;
        for (size_t qi = 0; qi < nq; ++qi) {
            const VectorSpan qv = table.get_by_slot(300 + qi * 45);
            HybridQuery q = HybridQuery::anomaly_window(qv, 10, 40000, 99900);
            q.override_metric = true;
            q.metric = m;
            q.series_ids = {1, 2};
            q.strategy = HybridExecutionStrategy::FilteredIvfPq;
            q.ivf_nprobe = 10;
            q.rerank_candidates = 40;

            std::vector<HybridSearchResult> ivf_res;
            HybridQueryTrace ivf_trace{};
            VORTEX_CHECK(planner.execute(q, ivf_res, &ivf_trace).ok());
            VORTEX_CHECK(ivf_trace.has_ivf_trace);
            VORTEX_CHECK(ivf_trace.plan.uses_exact_rerank);
            VORTEX_CHECK(ivf_res.size() == 10);
            for (const auto& r : ivf_res) {
                VORTEX_CHECK(r.timestamp >= 40000 && r.timestamp <= 99900);
                VORTEX_CHECK(r.series_id == 1 || r.series_id == 2);
            }

            HybridQuery exact_q = q;
            exact_q.strategy = HybridExecutionStrategy::PreFilterExactScan;
            std::vector<HybridSearchResult> exact_res;
            VORTEX_CHECK(planner.execute(exact_q, exact_res).ok());
            recall_sum += compute_hybrid_recall(exact_res, ivf_res, 10);
        }
        const double avg_recall = recall_sum / static_cast<double>(nq);
        VORTEX_CHECK(avg_recall >= 0.80);
    }

    // Verify CBO automatically picks FilteredIvfPq on wide window when only IVF-PQ + MMap attached
    {
        HybridQuery q = HybridQuery::anomaly_window(table.get_by_slot(500), 10, 10000, 129900);
        HybridQueryPlan plan{};
        VORTEX_CHECK(planner.explain(q, plan).ok());
        VORTEX_CHECK(plan.chosen_strategy == HybridExecutionStrategy::FilteredIvfPq);
    }

    std::cout << "  [PASS] Filtered IVF-PQ + MMap exact re-ranking verified for L2 & Cosine."
              << std::endl;
}

// ============================================================================
// Test 5: Full LSM QueryEngine Join, MVCC Time-Travel & Rollup Anomaly Windows
// ============================================================================
void test_lsm_query_engine_join_mvcc_and_rollup_anomaly_windows() {
    using namespace vortex;
    std::cout << "[TEST 5] LSM QueryEngine Join, MVCC snapshots & Rollup anomaly windows..."
              << std::endl;

    const auto dir = fresh_test_dir("lsm_rollup_join");

    // Set up Phase 1-2 LSM stack: BlockCache + CompactionEngine + Active MemTable + QueryEngine + RollupEngine
    BlockCacheOptions cache_opts{};
    cache_opts.capacity_bytes = 2ULL * 1024ULL * 1024ULL;
    cache_opts.num_shards = 4;
    cache_opts.policy = EvictionPolicy::TwoQ;
    auto block_cache = std::make_shared<BlockCache>(cache_opts);

    CompactionOptions comp_opts{};
    comp_opts.data_dir = dir;
    comp_opts.strategy = CompactionStrategy::Levelled;
    comp_opts.num_levels = 3;
    comp_opts.l0_compaction_trigger = 100;
    comp_opts.enable_background_compaction = false;
    comp_opts.sstable_options.block_size = 1024;
    comp_opts.sstable_options.index_block_size = 1024;
    comp_opts.sstable_options.enable_bloom_filter = true;
    comp_opts.sstable_options.block_cache = block_cache;
    CompactionEngine compaction(comp_opts);

    auto active_mem = std::make_shared<SkipListMemTable>();
    SkipListMemTable sst_mem;

    // Create 2 sensor series (series 1 and series 2), 100 timestamps each: ts = 1000..10900 step 100.
    // - Series 1 spikes during [5000, 5900] with telemetry = 92.0..96.5 (normal ~25.0).
    // - Series 2 spikes during [7000, 7900] with telemetry = 95.0..99.5 (normal ~22.0).
    // Each (series, timestamp) also has a 32-D vibration signature embedding.
    VectorTable vec_table;
    VORTEX_CHECK(VectorTable::create(32, VectorPrecision::FP32, vec_table, 200).ok());

    std::vector<float> anomaly_sig(32, 0.0f);
    for (uint32_t d = 0; d < 32; ++d) {
        anomaly_sig[d] = (d % 2 == 0) ? 1.5f : -0.75f;
    }

    TestRng rng(2105);
    std::vector<uint64_t> vec_series;
    uint64_t seq = 1;
    VectorId next_vid = 1;

    for (uint64_t sid = 1; sid <= 2; ++sid) {
        for (size_t i = 0; i < 100; ++i) {
            const Timestamp ts = 1000 + static_cast<Timestamp>(i) * 100;
            const bool is_s1_spike = (sid == 1 && ts >= 5000 && ts <= 5900);
            const bool is_s2_spike = (sid == 2 && ts >= 7000 && ts <= 7900);
            const bool is_spike = is_s1_spike || is_s2_spike;

            const double telemetry = is_spike
                ? (92.0 + static_cast<double>(i % 10) * 0.6)
                : (22.0 + static_cast<double>(i % 5) * 0.5);

            // Split older half into L1 SSTable, newer half into Active MemTable
            if (i < 55) {
                VORTEX_CHECK(sst_mem.put(sid, ts, encode_float64_le(telemetry), seq++).ok());
            } else {
                VORTEX_CHECK(active_mem->put(sid, ts, encode_float64_le(telemetry), seq++).ok());
            }

            std::vector<float> emb(32, 0.0f);
            for (uint32_t d = 0; d < 32; ++d) {
                // Plant close anomaly vectors both inside and outside spike windows to verify
                // LSM metric / rollup filtering truly filters out non-spiking false positives!
                const bool plant_near = (ts == 2000 || ts == 5400 || ts == 5500 || ts == 7400);
                emb[d] = plant_near
                    ? (anomaly_sig[d] + rng.next_float(-0.08f, 0.08f))
                    : rng.next_float(-2.0f, 2.0f);
            }
            VORTEX_CHECK(vec_table.append(next_vid++, VectorSpan(emb), ts).ok());
            vec_series.push_back(sid);
        }
    }

    const uint64_t snap_before_overwrite = seq - 1;
    VORTEX_CHECK(compaction.ingest_memtable(sst_mem).ok());
    VORTEX_CHECK(compaction.compact_level(0, nullptr, true).ok());

    // Overwrite Series 1 @ ts=5400 in Active MemTable from 94.4 -> 18.0 at newer sequence
    // to verify MVCC snapshot isolation inside HybridQueryPlanner!
    VORTEX_CHECK(active_mem->put(1, 5400, encode_float64_le(18.0), seq++).ok());

    QueryEngineSources qsources{};
    qsources.compaction_engine = &compaction;
    qsources.block_cache = block_cache;
    qsources.active_memtable = active_mem;
    QueryEngine query_engine(qsources);
    RollupEngine rollup_engine(&query_engine);

    HnswConfig hcfg{};
    hcfg.dimensions = 32;
    hcfg.max_m = 12;
    hcfg.max_m0 = 24;
    hcfg.ef_construction = 80;
    hcfg.default_ef_search = 64;
    hcfg.metric = MetricType::L2Distance;
    hcfg.seed = 2105;
    HnswIndex hnsw;
    VORTEX_CHECK(HnswIndex::build_from(vec_table, hcfg, hnsw).ok());

    HybridPlannerSources hsources{};
    hsources.hnsw_index = &hnsw;
    hsources.vector_table = &vec_table;
    hsources.query_engine = &query_engine;
    hsources.rollup_engine = &rollup_engine;

    HybridQueryPlanner planner(hsources);
    VORTEX_CHECK(planner.rebuild_temporal_index(
        [&](VectorId id, Timestamp) { return vec_series[static_cast<size_t>(id - 1u)]; }).ok());

    // Subtest A: MetricValuePredicate -> CBO auto-picks TimeSeriesDrivenJoin + MVCC time-travel
    {
        HybridQuery latest_q = HybridQuery::series_window(VectorSpan(anomaly_sig), 5, 1, 1000, 10900);
        latest_q.metric_filter.enabled = true;
        latest_q.metric_filter.encoding = ValueEncoding::Float64LE;
        latest_q.metric_filter.has_min_value = true;
        latest_q.metric_filter.min_value = 85.0;

        HybridQueryPlan plan{};
        VORTEX_CHECK(planner.explain(latest_q, plan).ok());
        VORTEX_CHECK(plan.chosen_strategy == HybridExecutionStrategy::TimeSeriesDrivenJoin);

        std::vector<HybridSearchResult> latest_res;
        HybridQueryTrace latest_trace{};
        VORTEX_CHECK(planner.execute(latest_q, latest_res, &latest_trace).ok());
        VORTEX_CHECK(latest_trace.actual_strategy == HybridExecutionStrategy::TimeSeriesDrivenJoin);
        VORTEX_CHECK(latest_trace.lsm_points_scanned > 0);
        VORTEX_CHECK(latest_res.size() == 5);
        // ts=5500 is closest surviving spike on series 1 (ts=5400 was overwritten to 18.0; ts=2000 has val ~22.0)
        VORTEX_CHECK(latest_res[0].timestamp == 5500);
        for (const auto& r : latest_res) {
            VORTEX_CHECK(r.series_id == 1);
            VORTEX_CHECK(r.timestamp != 5400);
            VORTEX_CHECK(r.timestamp >= 5000 && r.timestamp <= 5900);
            VORTEX_CHECK(r.has_metric_value && r.metric_value >= 85.0);
        }

        // Now time-travel to `snap_before_overwrite`: ts=5400 STILL had 94.4 >= 85.0!
        HybridQuery mvcc_q = latest_q;
        mvcc_q.metric_filter.read_options.snapshot_sequence = snap_before_overwrite;
        std::vector<HybridSearchResult> mvcc_res;
        VORTEX_CHECK(planner.execute(mvcc_q, mvcc_res).ok());
        bool found_5400 = false;
        for (const auto& r : mvcc_res) {
            if (r.timestamp == 5400) {
                found_5400 = true;
                VORTEX_CHECK(r.has_metric_value && r.metric_value >= 90.0);
            }
        }
        VORTEX_CHECK(found_5400);
    }

    // Subtest B: Sliding-Window RollupWindowPredicate across BOTH series (zero cross-series bleed!)
    {
        HybridQuery rq = HybridQuery::anomaly_window(VectorSpan(anomaly_sig), 10, 1000, 10900);
        rq.rollup_filter.enabled = true;
        rq.rollup_filter.rollup = RollupOptions::sliding(/*window_size=*/1000, /*slide_interval=*/500);
        rq.rollup_filter.metric = AggregationType::Avg;
        rq.rollup_filter.encoding = ValueEncoding::Float64LE;
        rq.rollup_filter.has_min_aggregate = true;
        rq.rollup_filter.min_aggregate = 70.0;

        std::vector<HybridSearchResult> rres;
        HybridQueryTrace rtrace{};
        VORTEX_CHECK(planner.execute(rq, rres, &rtrace).ok());
        VORTEX_CHECK(rtrace.rollup_buckets_evaluated > 0);
        VORTEX_CHECK(rtrace.rollup_windows_matched > 0);
        VORTEX_CHECK(rres.size() == 10);

        bool saw_s1 = false;
        bool saw_s2 = false;
        for (const auto& r : rres) {
            VORTEX_CHECK(r.has_rollup_value && r.rollup_value >= 70.0);
            if (r.series_id == 1) {
                saw_s1 = true;
                // Must lie inside series 1's sliding high-AVG zone (never series 2's 7000..7900 zone)
                VORTEX_CHECK(r.timestamp >= 4500 && r.timestamp <= 6400);
            } else {
                VORTEX_CHECK(r.series_id == 2);
                saw_s2 = true;
                // Must lie inside series 2's sliding high-AVG zone (never series 1's 5000..5900 zone)
                VORTEX_CHECK(r.timestamp >= 6500 && r.timestamp <= 8400);
            }
        }
        VORTEX_CHECK(saw_s1 && saw_s2);
    }

    // Subtest C: Left-join metric enrichment without filtering (at most top_k LSM point lookups)
    {
        HybridQuery eq = HybridQuery::series_window(VectorSpan(anomaly_sig), 4, 1, 1000, 10900);
        eq.metric_filter.enabled = false;
        eq.metric_filter.attach_metric_value = true;
        eq.metric_filter.encoding = ValueEncoding::Float64LE;

        std::vector<HybridSearchResult> eres;
        HybridQueryTrace etrace{};
        VORTEX_CHECK(planner.execute(eq, eres, &etrace).ok());
        VORTEX_CHECK(eres.size() == 4);
        VORTEX_CHECK(etrace.lsm_point_lookups <= 4);
        for (const auto& r : eres) {
            VORTEX_CHECK(r.has_metric_value);
        }
    }

    std::cout << "  [PASS] LSM TimeSeriesDrivenJoin, MVCC snapshot isolation & sliding Rollup windows verified."
              << std::endl;
}

// ============================================================================
// Test 6: Multi-Signal Score Fusion (Temporal Decay, Metric Weight, RRF) & Batch
// ============================================================================
void test_hybrid_score_fusion_modes_and_parallel_batch() {
    using namespace vortex;
    std::cout << "[TEST 6] Hybrid score fusion modes & parallel execute_batch consistency..."
              << std::endl;

    auto active_mem = std::make_shared<SkipListMemTable>();
    VectorTable table;
    VORTEX_CHECK(VectorTable::create(8, VectorPrecision::FP32, table, 20).ok());

    const std::vector<float> target = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // Plant two vectors at IDENTICAL vector distance from `target`:
    // - id=1: old timestamp (ts=1000), low severity metric (20.0)
    // - id=2: recent timestamp (ts=10000), high severity metric (98.0)
    // - id=3: slightly closer vector distance, very old (ts=100), low severity (15.0)
    const std::vector<float> v_old    = {0.90f, 0.10f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> v_recent = {0.90f, -0.10f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> v_close  = {0.95f, 0.02f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> v_far    = {-1.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    VORTEX_CHECK(table.append(1, VectorSpan(v_old), 1000).ok());
    VORTEX_CHECK(table.append(2, VectorSpan(v_recent), 10000).ok());
    VORTEX_CHECK(table.append(3, VectorSpan(v_close), 100).ok());
    VORTEX_CHECK(table.append(4, VectorSpan(v_far), 9500).ok());

    VORTEX_CHECK(active_mem->put(1, 1000, encode_float64_le(20.0), 1).ok());
    VORTEX_CHECK(active_mem->put(1, 10000, encode_float64_le(98.0), 2).ok());
    VORTEX_CHECK(active_mem->put(1, 100, encode_float64_le(15.0), 3).ok());
    VORTEX_CHECK(active_mem->put(1, 9500, encode_float64_le(90.0), 4).ok());

    QueryEngineSources qsrc{};
    qsrc.active_memtable = active_mem;
    QueryEngine qe(qsrc);

    HybridPlannerSources hsrc{};
    hsrc.vector_table = &table;
    hsrc.query_engine = &qe;
    HybridQueryPlanner planner(hsrc);
    VORTEX_CHECK(planner.rebuild_temporal_index(
        [](VectorId, Timestamp) { return 1u; }).ok());

    // 1. VectorDistanceOnly -> id=3 (closest) wins
    {
        HybridQuery q = HybridQuery::anomaly_window(VectorSpan(target), 4, 0, 12000);
        q.scoring.mode = HybridScoreMode::VectorDistanceOnly;
        std::vector<HybridSearchResult> res;
        VORTEX_CHECK(planner.execute(q, res).ok());
        VORTEX_CHECK(res.size() == 4);
        VORTEX_CHECK(res[0].vector_id == 3);
    }

    // 2. TemporalDecayFusion -> strong recency weight promotes recent id=2 over old id=3 and old id=1
    {
        HybridQuery q = HybridQuery::anomaly_window(VectorSpan(target), 4, 0, 12000);
        q.scoring.mode = HybridScoreMode::TemporalDecayFusion;
        q.scoring.temporal_weight = 0.50;
        q.scoring.decay_half_life = 2000.0;
        q.scoring.use_custom_reference_ts = true;
        q.scoring.reference_ts = 10000;
        std::vector<HybridSearchResult> res;
        VORTEX_CHECK(planner.execute(q, res).ok());
        VORTEX_CHECK(res.size() == 4);
        VORTEX_CHECK(res[0].vector_id == 2);
        VORTEX_CHECK(res[0].hybrid_score < res[1].hybrid_score);
    }

    // 3. MetricWeightFusion -> high severity metric (98.0) promotes id=2 to #1; flipping prefer_higher_metric promotes id=3 (15.0)
    {
        HybridQuery q = HybridQuery::anomaly_window(VectorSpan(target), 4, 0, 12000);
        q.metric_filter.attach_metric_value = true;
        q.scoring.mode = HybridScoreMode::MetricWeightFusion;
        q.scoring.metric_weight = 0.50;
        q.scoring.prefer_higher_metric = true;
        std::vector<HybridSearchResult> high_res;
        VORTEX_CHECK(planner.execute(q, high_res).ok());
        VORTEX_CHECK(high_res[0].vector_id == 2);
        VORTEX_CHECK(high_res[0].has_metric_value && approx_eq(high_res[0].metric_value, 98.0));

        q.scoring.prefer_higher_metric = false;
        std::vector<HybridSearchResult> low_res;
        VORTEX_CHECK(planner.execute(q, low_res).ok());
        VORTEX_CHECK(low_res[0].vector_id == 3);
    }

    // 4. ReciprocalRankFusion -> scores strictly in [0.0, 1.0), sorted ascending
    {
        HybridQuery q = HybridQuery::anomaly_window(VectorSpan(target), 4, 0, 12000);
        q.metric_filter.attach_metric_value = true;
        q.scoring.mode = HybridScoreMode::ReciprocalRankFusion;
        q.scoring.rrf_k = 60.0;
        std::vector<HybridSearchResult> rrf_res;
        VORTEX_CHECK(planner.execute(q, rrf_res).ok());
        VORTEX_CHECK(rrf_res.size() == 4);
        for (size_t i = 0; i < rrf_res.size(); ++i) {
            VORTEX_CHECK(rrf_res[i].hybrid_score >= 0.0 && rrf_res[i].hybrid_score < 1.0);
            if (i > 0) {
                VORTEX_CHECK(rrf_res[i].hybrid_score >= rrf_res[i - 1].hybrid_score - 1e-12);
            }
        }
        // id=2 is #2/#3 in vector distance and #1 in metric -> wins RRF consensus!
        VORTEX_CHECK(rrf_res[0].vector_id == 2);
    }

    // 5. Parallel execute_batch determinism across 4 threads vs 1 thread
    {
        VectorTable batch_table;
        std::vector<uint64_t> bseries;
        std::vector<uint64_t> btags;
        build_temporal_vector_dataset(
            32, 800, 16, 4, 1000, 50, 2106, batch_table, bseries, btags);

        HnswConfig hcfg{};
        hcfg.dimensions = 32;
        hcfg.max_m = 10;
        hcfg.max_m0 = 20;
        hcfg.ef_construction = 64;
        hcfg.default_ef_search = 48;
        hcfg.metric = MetricType::L2Distance;
        hcfg.seed = 2106;
        HnswIndex bhnsw;
        VORTEX_CHECK(HnswIndex::build_from(batch_table, hcfg, bhnsw).ok());

        HybridPlannerSources bsrc{};
        bsrc.hnsw_index = &bhnsw;
        bsrc.vector_table = &batch_table;
        HybridQueryPlanner bplanner(bsrc);
        VORTEX_CHECK(bplanner.rebuild_temporal_index(
            [&](VectorId id, Timestamp) { return bseries[static_cast<size_t>(id - 1000u)]; }).ok());

        std::vector<HybridQuery> queries;
        queries.reserve(32);
        for (size_t i = 0; i < 32; ++i) {
            const Timestamp w_lo = 1000 + static_cast<Timestamp>((i * 17) % 500) * 50;
            const Timestamp w_hi = w_lo + static_cast<Timestamp>((i % 4 == 0) ? 2000 : 18000);
            queries.push_back(HybridQuery::anomaly_window(
                batch_table.get_by_slot((i * 23) % 800), 8, w_lo, w_hi));
        }

        bplanner.reset_stats();
        std::vector<std::vector<HybridSearchResult>> single_res;
        std::vector<HybridQueryTrace> single_traces;
        VORTEX_CHECK(bplanner.execute_batch(queries, single_res, 1, &single_traces).ok());

        std::vector<std::vector<HybridSearchResult>> multi_res;
        std::vector<HybridQueryTrace> multi_traces;
        VORTEX_CHECK(bplanner.execute_batch(queries, multi_res, 4, &multi_traces).ok());

        VORTEX_CHECK(single_res.size() == multi_res.size());
        for (size_t i = 0; i < queries.size(); ++i) {
            VORTEX_CHECK(single_res[i].size() == multi_res[i].size());
            VORTEX_CHECK(single_traces[i].plan.chosen_strategy ==
                         multi_traces[i].plan.chosen_strategy);
            for (size_t j = 0; j < single_res[i].size(); ++j) {
                VORTEX_CHECK(single_res[i][j].vector_id == multi_res[i][j].vector_id);
                VORTEX_CHECK(approx_eq(single_res[i][j].vector_distance,
                                       multi_res[i][j].vector_distance, 1e-5));
            }
        }

        const HybridPlannerStats st = bplanner.stats();
        VORTEX_CHECK(st.queries_executed == 64);
        VORTEX_CHECK(st.total_distance_computations > 0);
        VORTEX_CHECK(st.avg_latency_us() >= 0.0);
    }

    std::cout << "  [PASS] All 4 score fusion modes & 4-thread parallel execute_batch verified."
              << std::endl;
}

// ============================================================================
// Test 7: Selectivity Sweep Benchmark (CBO vs PreFilter/FilteredHNSW/PostFilter)
//         & Comprehensive Error Handling
// ============================================================================
void test_hybrid_selectivity_benchmark_and_error_handling() {
    using namespace vortex;
    std::cout << "[TEST 7] Selectivity sweep benchmark & error-handling edge cases..."
              << std::endl;

    VectorTable base;
    std::vector<uint64_t> series;
    std::vector<uint64_t> tags;
    build_temporal_vector_dataset(
        /*dims=*/64, /*count=*/2000, /*clusters=*/32, /*series=*/4,
        /*ts_base=*/1000, /*ts_step=*/100, /*seed=*/2107, base, series, tags);

    // Build 25 held-out noisy anomaly query vectors
    VectorTable queries;
    VORTEX_CHECK(VectorTable::create(64, VectorPrecision::FP32, queries, 25).ok());
    TestRng rng(992107);
    std::vector<float> qbuf(64);
    for (size_t qi = 0; qi < 25; ++qi) {
        const VectorSpan src = base.get_by_slot((qi * 79) % base.count());
        for (uint32_t d = 0; d < 64; ++d) {
            qbuf[d] = src[d] + rng.next_float(-0.20f, 0.20f);
        }
        VORTEX_CHECK(queries.append(qi, VectorSpan(qbuf)).ok());
    }

    HnswConfig hcfg{};
    hcfg.dimensions = 64;
    hcfg.max_m = 12;
    hcfg.max_m0 = 24;
    hcfg.ef_construction = 96;
    hcfg.default_ef_search = 64;
    hcfg.metric = MetricType::L2Distance;
    hcfg.seed = 2107;

    HnswIndex hnsw;
    VORTEX_CHECK(HnswIndex::build_from(base, hcfg, hnsw).ok());

    HybridPlannerSources sources{};
    sources.hnsw_index = &hnsw;
    sources.vector_table = &base;
    HybridQueryPlanner planner(sources);

    HybridSelectivityBenchmarkReport report{};
    const std::vector<double> sels = {0.02, 0.10, 0.35, 0.75, 1.00};
    VORTEX_CHECK(run_hybrid_selectivity_benchmark(planner, queries, 10, sels, report, 64).ok());
    VORTEX_CHECK(report.rows.size() == sels.size());

    std::cout << format_hybrid_benchmark_report(report);

    // Verify CBO adapts cleanly across selectivity bands and sustains high Recall@10 everywhere
    VORTEX_CHECK(report.rows.front().auto_strategy == HybridExecutionStrategy::PreFilterExactScan);
    VORTEX_CHECK(report.rows.front().auto_recall_at_k >= 0.999);
    VORTEX_CHECK(report.rows[2].auto_strategy == HybridExecutionStrategy::FilteredHnswBeam);
    VORTEX_CHECK(report.rows.back().auto_strategy == HybridExecutionStrategy::PostFilterHnsw);

    for (const auto& r : report.rows) {
        VORTEX_CHECK(r.auto_recall_at_k >= 0.90);
    }
    // At 100% selectivity, CBO PostFilterHnsw uses substantially fewer distance evals than PreFilterExactScan
    VORTEX_CHECK(report.rows.back().auto_avg_dist_evals <
                 report.rows.back().prefilter_avg_dist_evals * 0.75);

    // ---- Comprehensive Error-Handling & Edge Cases ----
    std::vector<HybridSearchResult> res;
    HybridQueryPlan plan{};

    // 1. Planner with no vector sources
    {
        HybridQueryPlanner empty_planner(HybridPlannerSources{});
        HybridQuery q = HybridQuery::anomaly_window(queries.get_by_slot(0), 5, 0, 10000);
        VORTEX_CHECK(empty_planner.execute(q, res).code() == StatusCode::InvalidArgument);
    }

    // 2. Empty query vector & dimension mismatch
    {
        HybridQuery q{};
        VORTEX_CHECK(planner.explain(q, plan).code() == StatusCode::InvalidArgument);

        std::vector<float> bad_dim(16, 1.0f);
        q.query_vector = VectorSpan(bad_dim);
        VORTEX_CHECK(planner.explain(q, plan).code() == StatusCode::InvalidArgument);
    }

    // 3. Non-finite query vector & NaN max_distance
    {
        std::vector<float> nan_vec(64, 0.0f);
        nan_vec[7] = std::numeric_limits<float>::quiet_NaN();
        HybridQuery q = HybridQuery::anomaly_window(VectorSpan(nan_vec), 5, 1000, 5000);
        VORTEX_CHECK(planner.execute(q, res).code() == StatusCode::InvalidArgument);

        HybridQuery q2 = HybridQuery::anomaly_window(queries.get_by_slot(0), 5, 1000, 5000);
        q2.max_distance = std::numeric_limits<float>::quiet_NaN();
        VORTEX_CHECK(planner.execute(q2, res).code() == StatusCode::InvalidArgument);
    }

    // 4. MetricValuePredicate / RollupWindowPredicate without attached engines
    {
        HybridQuery q = HybridQuery::anomaly_window(queries.get_by_slot(0), 5, 1000, 5000);
        q.metric_filter.enabled = true;
        VORTEX_CHECK(planner.explain(q, plan).code() == StatusCode::InvalidArgument);

        HybridQuery q2 = HybridQuery::anomaly_window(queries.get_by_slot(0), 5, 1000, 5000);
        q2.rollup_filter.enabled = true;
        q2.rollup_filter.rollup = RollupOptions::tumbling(1000);
        VORTEX_CHECK(planner.explain(q2, plan).code() == StatusCode::InvalidArgument);
    }

    // 5. Invalid scoring config
    {
        HybridQuery q = HybridQuery::anomaly_window(queries.get_by_slot(0), 5, 1000, 5000);
        q.scoring.mode = HybridScoreMode::TemporalDecayFusion;
        q.scoring.temporal_weight = 1.5;
        VORTEX_CHECK(planner.explain(q, plan).code() == StatusCode::InvalidArgument);

        q.scoring.temporal_weight = 0.2;
        q.scoring.decay_half_life = 0.0;
        VORTEX_CHECK(planner.explain(q, plan).code() == StatusCode::InvalidArgument);

        HybridQuery q_rrf = HybridQuery::anomaly_window(queries.get_by_slot(0), 5, 1000, 5000);
        q_rrf.scoring.mode = HybridScoreMode::ReciprocalRankFusion;
        q_rrf.scoring.rrf_k = -10.0;
        VORTEX_CHECK(planner.explain(q_rrf, plan).code() == StatusCode::InvalidArgument);
    }

    // 6. Forced ineligible strategies
    {
        HybridQuery q = HybridQuery::anomaly_window(queries.get_by_slot(0), 5, 1000, 5000);
        q.strategy = HybridExecutionStrategy::FilteredIvfPq;
        VORTEX_CHECK(planner.explain(q, plan).code() == StatusCode::InvalidArgument);

        q.strategy = HybridExecutionStrategy::TimeSeriesDrivenJoin;
        VORTEX_CHECK(planner.explain(q, plan).code() == StatusCode::InvalidArgument);

        q.strategy = HybridExecutionStrategy::FilteredHnswBeam;
        q.override_metric = true;
        q.metric = MetricType::DotProduct; // mismatch with L2 HNSW
        VORTEX_CHECK(planner.explain(q, plan).code() == StatusCode::InvalidArgument);
    }

    // 7. top_k == 0 returns OK with empty results and zero distance evals
    {
        HybridQuery q = HybridQuery::anomaly_window(queries.get_by_slot(0), 0, 1000, 50000);
        HybridQueryTrace tr{};
        VORTEX_CHECK(planner.execute(q, res, &tr).ok());
        VORTEX_CHECK(res.empty());
        VORTEX_CHECK(tr.short_circuited_empty);
        VORTEX_CHECK(tr.distance_computations == 0);
    }

    std::cout << "  [PASS] Selectivity sweep & all error-handling cases verified." << std::endl;
}

} // namespace

int main() {
    std::cout << "=======================================================\n"
              << " VortexDB Day 21: Hybrid Query Planner Test Suite\n"
              << "=======================================================\n";

    test_temporal_index_and_anomaly_window_exact_oracle();
    test_cost_based_optimizer_plan_transitions_and_explain();
    test_filtered_hnsw_postfilter_starvation_and_exact_fallback();
    test_filtered_ivf_pq_and_mmap_exact_reranking();
    test_lsm_query_engine_join_mvcc_and_rollup_anomaly_windows();
    test_hybrid_score_fusion_modes_and_parallel_batch();
    test_hybrid_selectivity_benchmark_and_error_handling();

    std::cout << "=======================================================\n"
              << " [ALL PASS] Day 21 Hybrid Query Planner Verified!\n"
              << "=======================================================\n";
    return 0;
}
