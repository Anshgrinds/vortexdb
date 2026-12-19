#include "vortex/vortex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day20_beam_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

bool approx_eq(float a, float b, float rel_tol = 1e-4f, float abs_tol = 1e-4f) {
    if (std::isnan(a) || std::isnan(b)) {
        return false;
    }
    const float diff = std::abs(a - b);
    const float scale = (std::max)(std::abs(a), std::abs(b));
    return diff <= (std::max)(abs_tol, rel_tol * scale);
}

// ============================================================================
// Test 1: Multi-Layer Entry-Point Routing Trace, Monotonicity & Multi-Beam
// ============================================================================
void test_multilayer_routing_trace_and_greedy_descent() {
    using namespace vortex;

    SiftDatasetSpec spec{};
    spec.dimensions = 64;
    spec.num_base = 1000;
    spec.num_queries = 30;
    spec.num_clusters = 25;
    spec.seed = 2001;

    VectorTable base;
    VectorTable queries;
    VORTEX_CHECK(generate_sift_like_dataset(spec, base, queries).ok());

    HnswConfig cfg{};
    cfg.dimensions = spec.dimensions;
    cfg.max_m = 8; // yields >= 3 layers across 1,000 nodes
    cfg.max_m0 = 16;
    cfg.ef_construction = 80;
    cfg.default_ef_search = 64;
    cfg.metric = MetricType::L2Distance;
    cfg.use_heuristic = true;
    cfg.seed = 2002;

    HnswIndex graph;
    VORTEX_CHECK(HnswIndex::build_from(base, cfg, graph).ok());
    VORTEX_CHECK(graph.max_level() >= 2);

    HnswBeamSearcher searcher;
    size_t total_upper_hops = 0;

    for (size_t qi = 0; qi < queries.count(); ++qi) {
        const VectorSpan q = queries.get_by_slot(qi);
        std::vector<VectorSearchResult> res_greedy;
        HnswBeamTrace trace{};
        HnswBeamSearchOptions opts{};
        opts.ef_search = 64;
        opts.ef_upper = 1;
        opts.enable_prefetch = true;

        VORTEX_CHECK(searcher.search(graph, q, 10, res_greedy, opts, &trace).ok());
        VORTEX_CHECK(res_greedy.size() == 10);

        // Verify complete descending layer sequence: max_level -> ... -> 1 -> 0
        VORTEX_CHECK(trace.entry_level == graph.max_level());
        VORTEX_CHECK(trace.initial_entry_node == graph.entry_point());
        VORTEX_CHECK(trace.layer_steps.size() == static_cast<size_t>(graph.max_level()) + 1);
        VORTEX_CHECK(trace.distance_computations > 0);
        VORTEX_CHECK(trace.prefetch_hints_issued > 0);
        VORTEX_CHECK(trace.hops_layer0 > 0);

        for (size_t si = 0; si < trace.layer_steps.size(); ++si) {
            const auto& step = trace.layer_steps[si];
            const int32_t expected_lvl = graph.max_level() - static_cast<int32_t>(si);
            VORTEX_CHECK(step.level == expected_lvl);
            // Distance is monotonically non-increasing within each layer
            VORTEX_CHECK(step.exit_distance <= step.entry_distance + 1e-4f);
            // Exit node of layer l feeds directly as entry node of layer l - 1
            if (si > 0) {
                VORTEX_CHECK(step.entry_node == trace.layer_steps[si - 1].exit_node);
                VORTEX_CHECK(approx_eq(step.entry_distance, trace.layer_steps[si - 1].exit_distance, 1e-4f, 1e-4f));
            }
        }
        VORTEX_CHECK(trace.layer0_entry_node == trace.layer_steps.back().entry_node);
        total_upper_hops += trace.hops_upper_layers;

        // Verify exact parity with Day 19 HnswIndex::search for canonical ef_upper = 1
        std::vector<VectorSearchResult> ref_res;
        HnswSearchParams ref_p{};
        ref_p.ef_search = 64;
        VORTEX_CHECK(graph.search(q, 10, ref_res, ref_p).ok());
        VORTEX_CHECK(res_greedy.size() == ref_res.size());
        for (size_t i = 0; i < res_greedy.size(); ++i) {
            VORTEX_CHECK(res_greedy[i].id == ref_res[i].id);
            VORTEX_CHECK(approx_eq(res_greedy[i].distance, ref_res[i].distance, 1e-5f, 1e-5f));
        }

        // Exercise multi-beam upper-layer routing (ef_upper = 4) + custom entry points
        HnswBeamSearchOptions multi_opts{};
        multi_opts.ef_search = 64;
        multi_opts.ef_upper = 4;
        multi_opts.custom_entry_points = {0u, 17u, 99u, 999999u /* out of range safely ignored */};
        std::vector<VectorSearchResult> res_multi;
        HnswBeamTrace multi_trace{};
        VORTEX_CHECK(searcher.search(graph, q, 10, res_multi, multi_opts, &multi_trace).ok());
        VORTEX_CHECK(res_multi.size() == 10);
        VORTEX_CHECK(multi_trace.layer_steps.size() == static_cast<size_t>(graph.max_level()) + 1);
        for (const auto& step : multi_trace.layer_steps) {
            VORTEX_CHECK(step.exit_distance <= step.entry_distance + 1e-4f);
        }
    }

    VORTEX_CHECK(total_upper_hops > 0);
    std::cout << "  [PASS] test_multilayer_routing_trace_and_greedy_descent ("
              << "max_level=" << graph.max_level()
              << ", avg_upper_hops=" << std::fixed << std::setprecision(2)
              << (static_cast<double>(total_upper_hops) / static_cast<double>(queries.count()))
              << ")" << std::endl;
}

// ============================================================================
// Test 2: Adaptive Patience Early-Stop, Hard Eval Budget & Radius Search
// ============================================================================
void test_adaptive_beam_patience_budget_and_radius_search() {
    using namespace vortex;

    SiftDatasetSpec spec{};
    spec.dimensions = 48;
    spec.num_base = 800;
    spec.num_queries = 25;
    spec.num_clusters = 20;
    spec.seed = 2003;

    VectorTable base;
    VectorTable queries;
    VORTEX_CHECK(generate_sift_like_dataset(spec, base, queries).ok());

    HnswConfig cfg{};
    cfg.dimensions = spec.dimensions;
    cfg.max_m = 12;
    cfg.ef_construction = 96;
    cfg.default_ef_search = 128;
    cfg.metric = MetricType::L2Distance;
    cfg.seed = 2004;

    HnswIndex graph;
    VORTEX_CHECK(HnswIndex::build_from(base, cfg, graph).ok());

    std::vector<GroundTruthRow> gt;
    VORTEX_CHECK(compute_exact_ground_truth(base, queries, 10, MetricType::L2Distance, gt).ok());

    HnswBeamSearcher searcher;

    // 2A. Hard distance-evaluation budget strictly caps work for p99 latency SLOs
    constexpr size_t budget = 60;
    size_t budget_triggers = 0;
    for (size_t qi = 0; qi < queries.count(); ++qi) {
        HnswBeamSearchOptions b_opts{};
        b_opts.ef_search = 200;
        b_opts.max_distance_computations = budget;
        std::vector<VectorSearchResult> res;
        HnswBeamTrace tr{};
        VORTEX_CHECK(searcher.search(graph, queries.get_by_slot(qi), 10, res, b_opts, &tr).ok());
        VORTEX_CHECK(tr.distance_computations <= budget);
        VORTEX_CHECK(!res.empty());
        if (tr.stopped_by_budget) {
            ++budget_triggers;
        }
    }
    VORTEX_CHECK(budget_triggers > 0);

    // 2B. Patience-based convergence early-stop cuts evaluations while keeping high Recall@10
    double full_evals = 0.0;
    double patience_evals = 0.0;
    double patience_recall = 0.0;
    size_t patience_triggers = 0;
    for (size_t qi = 0; qi < queries.count(); ++qi) {
        HnswBeamSearchOptions full_opts{};
        full_opts.ef_search = 160;
        std::vector<VectorSearchResult> r_full;
        HnswBeamTrace tr_full{};
        VORTEX_CHECK(searcher.search(graph, queries.get_by_slot(qi), 10, r_full, full_opts, &tr_full).ok());
        full_evals += static_cast<double>(tr_full.distance_computations);

        HnswBeamSearchOptions pat_opts{};
        pat_opts.ef_search = 160;
        pat_opts.patience_hops = 6;
        pat_opts.min_improvement_ratio = 1e-4f;
        std::vector<VectorSearchResult> r_pat;
        HnswBeamTrace tr_pat{};
        VORTEX_CHECK(searcher.search(graph, queries.get_by_slot(qi), 10, r_pat, pat_opts, &tr_pat).ok());
        patience_evals += static_cast<double>(tr_pat.distance_computations);
        patience_recall += evaluate_recall_at_k(gt[qi], r_pat, 10);
        if (tr_pat.stopped_by_patience) {
            ++patience_triggers;
        }
    }
    patience_recall /= static_cast<double>(queries.count());
    VORTEX_CHECK(patience_triggers > 0);
    VORTEX_CHECK(patience_evals < full_evals);
    VORTEX_CHECK(patience_recall >= 0.90);

    // 2C. Radius / range search against exact brute-force distance scan oracle
    double radius_recall_sum = 0.0;
    size_t non_empty_radius_queries = 0;
    for (size_t qi = 0; qi < 15; ++qi) {
        const VectorSpan q = queries.get_by_slot(qi);
        // Set radius equal to the exact 8th nearest neighbor distance (+ tiny epsilon)
        const float radius = gt[qi].distances[7] + 1e-3f;

        // Exact oracle set of all vectors within radius
        std::unordered_set<VectorId> exact_in_radius;
        for (size_t i = 0; i < base.count(); ++i) {
            const float d = compute_distance(q, base.get_by_slot(i), MetricType::L2Distance);
            if (d <= radius) {
                exact_in_radius.insert(base.id_at(i));
            }
        }
        VORTEX_CHECK(exact_in_radius.size() >= 8);

        HnswBeamSearchOptions r_opts{};
        r_opts.ef_search = 96;
        std::vector<VectorSearchResult> rad_hits;
        HnswBeamTrace tr_rad{};
        VORTEX_CHECK(searcher.search_radius(graph, q, radius, rad_hits, r_opts, 0, &tr_rad).ok());

        size_t matched = 0;
        for (size_t i = 0; i < rad_hits.size(); ++i) {
            VORTEX_CHECK(rad_hits[i].distance <= radius + 1e-5f);
            if (i > 0) {
                VORTEX_CHECK(rad_hits[i - 1].distance <= rad_hits[i].distance + 1e-6f);
            }
            if (exact_in_radius.find(rad_hits[i].id) != exact_in_radius.end()) {
                ++matched;
            }
        }
        radius_recall_sum += static_cast<double>(matched) / static_cast<double>(exact_in_radius.size());
        ++non_empty_radius_queries;

        // Verify max_results cap works
        std::vector<VectorSearchResult> capped;
        VORTEX_CHECK(searcher.search_radius(graph, q, radius, capped, r_opts, 3).ok());
        VORTEX_CHECK(capped.size() <= 3);
    }
    const double avg_rad_recall = radius_recall_sum / static_cast<double>(non_empty_radius_queries);
    VORTEX_CHECK(avg_rad_recall >= 0.90);

    std::cout << "  [PASS] test_adaptive_beam_patience_budget_and_radius_search ("
              << "patience_evals=" << std::fixed << std::setprecision(1)
              << (patience_evals / static_cast<double>(queries.count()))
              << " vs full=" << (full_evals / static_cast<double>(queries.count()))
              << ", patience_recall@10=" << std::setprecision(3) << patience_recall
              << ", radius_recall=" << avg_rad_recall << ")" << std::endl;
}

// ============================================================================
// Test 3: Predicate-Filtered Beam Search (Adaptive Widening) & FP16 Re-Ranking
// ============================================================================
void test_filtered_beam_search_and_fp16_reranking() {
    using namespace vortex;

    GloveDatasetSpec spec{};
    spec.dimensions = 64;
    spec.num_base = 800;
    spec.num_queries = 24;
    spec.num_topics = 24;
    spec.seed = 2005;

    VectorTable base_fp32;
    VectorTable queries;
    VORTEX_CHECK(generate_glove_like_dataset(spec, base_fp32, queries).ok());

    const auto dir = fresh_test_dir("fp16_rerank");
    const auto mmap_path = dir / "exact_fp32.vtxvec";
    VORTEX_CHECK(base_fp32.save(mmap_path).ok());
    MMapVectorTable mmap_fp32;
    VORTEX_CHECK(mmap_fp32.open(mmap_path, true).ok());

    // Build compact FP16 HNSW graph (50% vector RAM savings)
    HnswConfig cfg{};
    cfg.dimensions = spec.dimensions;
    cfg.max_m = 12;
    cfg.ef_construction = 96;
    cfg.default_ef_search = 64;
    cfg.metric = MetricType::CosineSimilarity;
    cfg.storage_precision = VectorPrecision::FP16;
    cfg.seed = 2006;

    HnswIndex graph_fp16;
    VORTEX_CHECK(HnswIndex::build_from(base_fp32, cfg, graph_fp16).ok());

    HnswBeamSearcher searcher;

    // 3A. Timestamp window predicate (~15% selectivity: timestamps [1731000200, 1731000319])
    const Timestamp ts_min = 1731000200ull;
    const Timestamp ts_max = 1731000319ull; // 120 matching rows out of 800 (15%)
    const HnswFilterPredicate ts_pred = TimestampRangeFilter{ts_min, ts_max};

    // Build filtered exact ground truth table
    VectorTable filtered_base;
    VORTEX_CHECK(VectorTable::create(spec.dimensions, VectorPrecision::FP32, filtered_base, 128).ok());
    for (size_t i = 0; i < base_fp32.count(); ++i) {
        const Timestamp ts = base_fp32.timestamp_at(i);
        if (ts >= ts_min && ts <= ts_max) {
            VORTEX_CHECK(filtered_base.append(
                base_fp32.id_at(i), base_fp32.get_by_slot(i), ts).ok());
        }
    }
    VORTEX_CHECK(filtered_base.count() == 120);

    double filtered_recall = 0.0;
    size_t widened_count = 0;
    for (size_t qi = 0; qi < queries.count(); ++qi) {
        const VectorSpan q = queries.get_by_slot(qi);
        std::vector<VectorSearchResult> exact_hits;
        VORTEX_CHECK(exact_knn_search(filtered_base, q, 10, MetricType::CosineSimilarity, exact_hits).ok());
        GroundTruthRow gt_row;
        for (const auto& h : exact_hits) {
            gt_row.ids.push_back(h.id);
            gt_row.distances.push_back(h.distance);
        }

        HnswBeamSearchOptions f_opts{};
        f_opts.ef_search = 24; // deliberately small base ef to trigger adaptive widening
        std::vector<VectorSearchResult> hits;
        HnswBeamTrace tr{};
        VORTEX_CHECK(searcher.search_filtered(graph_fp16, q, 10, ts_pred, hits, f_opts, &tr).ok());
        VORTEX_CHECK(hits.size() == 10);
        VORTEX_CHECK(tr.predicate_evaluated > 0);
        VORTEX_CHECK(tr.predicate_passed >= 10);
        if (tr.expanded_beam_for_filter) {
            ++widened_count;
        }
        // Strictly zero non-matching vectors leaked
        for (const auto& h : hits) {
            const Timestamp ts = graph_fp16.timestamp_of_node(static_cast<uint32_t>(h.slot));
            VORTEX_CHECK(ts >= ts_min && ts <= ts_max);
        }
        filtered_recall += evaluate_recall_at_k(gt_row, hits, 10);
    }
    filtered_recall /= static_cast<double>(queries.count());
    VORTEX_CHECK(widened_count > 0);
    VORTEX_CHECK(filtered_recall >= 0.88);

    // 3B. Two-stage exact FP32 re-ranking over both VectorTable and zero-copy MMapVectorTable
    std::vector<GroundTruthRow> exact_gt;
    VORTEX_CHECK(compute_exact_ground_truth(
        base_fp32, queries, 10, MetricType::CosineSimilarity, exact_gt).ok());

    double rerank_recall = 0.0;
    for (size_t qi = 0; qi < queries.count(); ++qi) {
        const VectorSpan q = queries.get_by_slot(qi);
        std::vector<VectorSearchResult> rr_mem;
        std::vector<VectorSearchResult> rr_mmap;
        HnswBeamSearchOptions opts{};
        opts.ef_search = 64;
        VORTEX_CHECK(searcher.search_and_rerank(graph_fp16, base_fp32, q, 10, 40, rr_mem, opts).ok());
        VORTEX_CHECK(searcher.search_and_rerank(graph_fp16, mmap_fp32, q, 10, 40, rr_mmap, opts).ok());
        VORTEX_CHECK(rr_mem.size() == 10);
        VORTEX_CHECK(rr_mmap.size() == 10);

        for (size_t i = 0; i < 10; ++i) {
            VORTEX_CHECK(rr_mem[i].id == rr_mmap[i].id);
            VORTEX_CHECK(approx_eq(rr_mem[i].distance, rr_mmap[i].distance, 1e-6f, 1e-6f));
            VectorSpan exact_v;
            VORTEX_CHECK(base_fp32.get(rr_mem[i].id, exact_v).ok());
            const float expected_d = compute_distance(q, exact_v, MetricType::CosineSimilarity);
            VORTEX_CHECK(approx_eq(rr_mem[i].distance, expected_d, 1e-5f, 1e-5f));
        }
        rerank_recall += evaluate_recall_at_k(exact_gt[qi], rr_mem, 10);
    }
    rerank_recall /= static_cast<double>(queries.count());
    VORTEX_CHECK(rerank_recall >= 0.94);

    std::cout << "  [PASS] test_filtered_beam_search_and_fp16_reranking ("
              << "15%-filter recall@10=" << std::fixed << std::setprecision(3) << filtered_recall
              << ", widened=" << widened_count << "/" << queries.count()
              << ", FP16->FP32 rerank recall@10=" << rerank_recall << ")" << std::endl;
}

// ============================================================================
// Test 4: Standard TexMex .fvecs/.ivecs & Stanford GloVe .txt Dataset I/O
// ============================================================================
void test_fvecs_ivecs_and_glove_dataset_io() {
    using namespace vortex;

    const auto dir = fresh_test_dir("dataset_io");

    // 4A. TexMex .fvecs & .ivecs round-trip + partial max_vectors + corruption checks
    SiftDatasetSpec s_spec{};
    s_spec.dimensions = 32;
    s_spec.num_base = 64;
    s_spec.num_queries = 10;
    s_spec.num_clusters = 8;
    s_spec.seed = 2007;

    VectorTable base;
    VectorTable queries;
    VORTEX_CHECK(generate_sift_like_dataset(s_spec, base, queries).ok());

    std::vector<GroundTruthRow> gt_rows;
    VORTEX_CHECK(compute_exact_ground_truth(base, queries, 5, MetricType::L2Distance, gt_rows).ok());
    std::vector<std::vector<VectorId>> gt_ids;
    for (const auto& r : gt_rows) {
        gt_ids.push_back(r.ids);
    }

    const auto fvecs_path = dir / "sift_mini.fvecs";
    const auto ivecs_path = dir / "sift_mini_gt.ivecs";
    VORTEX_CHECK(save_fvecs(fvecs_path, base).ok());
    VORTEX_CHECK(save_ivecs(ivecs_path, gt_ids).ok());

    VectorTable loaded_base;
    VORTEX_CHECK(load_fvecs(fvecs_path, loaded_base).ok());
    VORTEX_CHECK(loaded_base.count() == base.count());
    VORTEX_CHECK(loaded_base.dimensions() == base.dimensions());
    for (size_t i = 0; i < base.count(); ++i) {
        VORTEX_CHECK(loaded_base.id_at(i) == static_cast<VectorId>(i));
        const VectorSpan a = base.get_by_slot(i);
        const VectorSpan b = loaded_base.get_by_slot(i);
        for (uint32_t d = 0; d < base.dimensions(); ++d) {
            VORTEX_CHECK(a[d] == b[d]);
        }
    }

    // max_vectors cap
    VectorTable partial_base;
    VORTEX_CHECK(load_fvecs(fvecs_path, partial_base, 12, VectorPrecision::FP16).ok());
    VORTEX_CHECK(partial_base.count() == 12);
    VORTEX_CHECK(partial_base.precision() == VectorPrecision::FP16);

    // .ivecs round-trip
    std::vector<std::vector<VectorId>> loaded_gt;
    VORTEX_CHECK(load_ivecs(ivecs_path, loaded_gt).ok());
    VORTEX_CHECK(loaded_gt.size() == gt_ids.size());
    for (size_t q = 0; q < gt_ids.size(); ++q) {
        VORTEX_CHECK(loaded_gt[q] == gt_ids[q]);
    }

    // Truncated .fvecs and .ivecs corruption detection
    {
        const auto bad_fvecs = dir / "truncated.fvecs";
        std::ofstream ofs(bad_fvecs, std::ios::binary | std::ios::trunc);
        const uint8_t raw[8] = {16u, 0u, 0u, 0u, 0u, 0u, 0x80u, 0x3Fu}; // dim=16, only 1 float
        ofs.write(reinterpret_cast<const char*>(raw), 8);
        ofs.close();
        VectorTable bad_tbl;
        VORTEX_CHECK(load_fvecs(bad_fvecs, bad_tbl).code() == StatusCode::Corruption);
    }
    {
        const auto bad_ivecs = dir / "truncated.ivecs";
        std::ofstream ofs(bad_ivecs, std::ios::binary | std::ios::trunc);
        const uint8_t raw[8] = {10u, 0u, 0u, 0u, 1u, 0u, 0u, 0u}; // k=10, only 1 id
        ofs.write(reinterpret_cast<const char*>(raw), 8);
        ofs.close();
        std::vector<std::vector<VectorId>> bad_gt;
        VORTEX_CHECK(load_ivecs(bad_ivecs, bad_gt).code() == StatusCode::Corruption);
    }

    // 4B. Stanford GloVe text format round-trip + normalization + malformed line detection
    const auto glove_path = dir / "glove_mini.txt";
    std::vector<std::string> tokens;
    tokens.reserve(base.count());
    for (size_t i = 0; i < base.count(); ++i) {
        tokens.push_back("word_" + std::to_string(i));
    }
    VORTEX_CHECK(save_glove_txt(glove_path, base, &tokens).ok());

    VectorTable loaded_glove;
    std::vector<std::string> loaded_tokens;
    VORTEX_CHECK(load_glove_txt(glove_path, loaded_glove, &loaded_tokens, 0, /*unit_normalize=*/true).ok());
    VORTEX_CHECK(loaded_glove.count() == base.count());
    VORTEX_CHECK(loaded_tokens == tokens);
    for (size_t i = 0; i < loaded_glove.count(); ++i) {
        VORTEX_CHECK(approx_eq(loaded_glove.get_by_slot(i).l2_norm(), 1.0f, 1e-4f, 1e-4f));
    }

    {
        const auto bad_glove = dir / "bad_glove.txt";
        std::ofstream ofs(bad_glove, std::ios::trunc);
        ofs << "alpha 1.0 2.0 3.0\n";
        ofs << "beta 1.0 2.0\n"; // mismatched dimensionality
        ofs.close();
        VectorTable bad_tbl;
        VORTEX_CHECK(load_glove_txt(bad_glove, bad_tbl).code() == StatusCode::Corruption);
    }

    std::cout << "  [PASS] test_fvecs_ivecs_and_glove_dataset_io" << std::endl;
}

// ============================================================================
// Test 5: SIFT-128D (L2) Recall@10 Benchmark Suite via .fvecs/.ivecs Pipeline
// ============================================================================
void test_sift128_l2_recall_at_k_benchmark_sweep() {
    using namespace vortex;

    const auto dir = fresh_test_dir("sift128");

    SiftDatasetSpec spec{};
    spec.dimensions = 128;
    spec.num_base = 2000;
    spec.num_queries = 50;
    spec.num_clusters = 40;
    spec.intra_cluster_std = 14.0f;
    spec.query_noise_std = 16.0f;
    spec.seed = 2008;

    VectorTable gen_base;
    VectorTable gen_queries;
    VORTEX_CHECK(generate_sift_like_dataset(spec, gen_base, gen_queries).ok());

    // Round-trip through canonical TexMex .fvecs + .ivecs format to test full pipeline
    const auto base_fvecs = dir / "sift128_base.fvecs";
    const auto query_fvecs = dir / "sift128_query.fvecs";
    const auto gt_ivecs = dir / "sift128_gt.ivecs";
    VORTEX_CHECK(save_fvecs(base_fvecs, gen_base).ok());
    VORTEX_CHECK(save_fvecs(query_fvecs, gen_queries).ok());

    VectorTable base;
    VectorTable queries;
    VORTEX_CHECK(load_fvecs(base_fvecs, base).ok());
    VORTEX_CHECK(load_fvecs(query_fvecs, queries).ok());

    constexpr size_t k = 10;
    std::vector<GroundTruthRow> gt;
    VORTEX_CHECK(compute_exact_ground_truth(base, queries, k, MetricType::L2Distance, gt).ok());

    std::vector<std::vector<VectorId>> gt_ids;
    gt_ids.reserve(gt.size());
    for (const auto& r : gt) {
        gt_ids.push_back(r.ids);
    }
    VORTEX_CHECK(save_ivecs(gt_ivecs, gt_ids).ok());
    std::vector<std::vector<VectorId>> loaded_ivecs_gt;
    VORTEX_CHECK(load_ivecs(gt_ivecs, loaded_ivecs_gt).ok());
    VORTEX_CHECK(loaded_ivecs_gt.size() == queries.count());

    HnswConfig cfg{};
    cfg.dimensions = spec.dimensions;
    cfg.max_m = 12;
    cfg.ef_construction = 96;
    cfg.default_ef_search = 64;
    cfg.metric = MetricType::L2Distance;
    cfg.use_heuristic = true;
    cfg.keep_pruned_connections = true;
    cfg.seed = 2009;

    const auto t0 = std::chrono::steady_clock::now();
    HnswIndex index;
    VORTEX_CHECK(HnswIndex::build_from(base, cfg, index).ok());
    const auto t1 = std::chrono::steady_clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    HnswBeamSearcher searcher;
    const std::vector<uint32_t> ef_sweep = {10, 20, 40, 80, 140};
    HnswBenchmarkReport report;
    VORTEX_CHECK(run_hnsw_recall_benchmark(
        searcher, index, queries, gt, k, ef_sweep, "SIFT-128D (L2)", report).ok());
    report.build_time_ms = build_ms;

    VORTEX_CHECK(report.points.size() == ef_sweep.size());
    // Recall@10 progresses cleanly and hits high accuracy with strong pruning vs brute force
    VORTEX_CHECK(report.points.back().recall_at_k >= report.points.front().recall_at_k);
    VORTEX_CHECK(report.points.back().recall_at_k >= 0.94);
    VORTEX_CHECK(report.points.back().recall_at_1 >= 0.94);
    VORTEX_CHECK(report.points.back().mean_distance_ratio <= 1.02);
    // At moderate ef=40, search evaluates far fewer than N vectors
    VORTEX_CHECK(report.points[2].eval_pruning_speedup >= 2.0);
    VORTEX_CHECK(report.points[2].p50_latency_us <= report.points[2].p99_latency_us + 1e-6);

    // Cross-verify plain .ivecs Recall@k helper on the best ef point
    std::vector<std::vector<VectorSearchResult>> best_out;
    HnswBeamSearchOptions best_opts{};
    best_opts.ef_search = ef_sweep.back();
    VORTEX_CHECK(searcher.search_batch(index, queries, k, best_out, best_opts, 1).ok());
    double ivecs_recall = 0.0;
    for (size_t qi = 0; qi < queries.count(); ++qi) {
        ivecs_recall += evaluate_recall_at_k_ids(loaded_ivecs_gt[qi], best_out[qi], k);
    }
    ivecs_recall /= static_cast<double>(queries.count());
    VORTEX_CHECK(ivecs_recall >= 0.94);

    const std::string table = format_hnsw_benchmark_report(report);
    VORTEX_CHECK(table.find("SIFT-128D (L2)") != std::string::npos);
    std::cout << "\n" << table;
    std::cout << "  [PASS] test_sift128_l2_recall_at_k_benchmark_sweep" << std::endl;
}

// ============================================================================
// Test 6: GloVe-100D (Cosine) Recall@10 Benchmark Suite
// ============================================================================
void test_glove100_cosine_recall_at_k_benchmark_sweep() {
    using namespace vortex;

    GloveDatasetSpec spec{};
    spec.dimensions = 100;
    spec.num_base = 2000;
    spec.num_queries = 50;
    spec.num_topics = 48;
    spec.intra_topic_std = 0.22f;
    spec.query_noise_std = 0.24f;
    spec.unit_normalize = true;
    spec.seed = 2010;

    VectorTable base;
    VectorTable queries;
    VORTEX_CHECK(generate_glove_like_dataset(spec, base, queries).ok());

    constexpr size_t k = 10;
    std::vector<GroundTruthRow> gt;
    VORTEX_CHECK(compute_exact_ground_truth(
        base, queries, k, MetricType::CosineSimilarity, gt).ok());

    HnswConfig cfg{};
    cfg.dimensions = spec.dimensions;
    cfg.max_m = 12;
    cfg.ef_construction = 96;
    cfg.default_ef_search = 64;
    cfg.metric = MetricType::CosineSimilarity;
    cfg.use_heuristic = true;
    cfg.keep_pruned_connections = true;
    cfg.seed = 2011;

    const auto t0 = std::chrono::steady_clock::now();
    HnswIndex index;
    VORTEX_CHECK(HnswIndex::build_from(base, cfg, index).ok());
    const auto t1 = std::chrono::steady_clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    HnswBeamSearcher searcher;
    const std::vector<uint32_t> ef_sweep = {10, 20, 40, 80, 140};
    HnswBenchmarkReport report;
    VORTEX_CHECK(run_hnsw_recall_benchmark(
        searcher, index, queries, gt, k, ef_sweep, "GloVe-100D (Cosine)", report).ok());
    report.build_time_ms = build_ms;

    VORTEX_CHECK(report.points.size() == ef_sweep.size());
    VORTEX_CHECK(report.points.back().recall_at_k >= report.points.front().recall_at_k);
    VORTEX_CHECK(report.points.back().recall_at_k >= 0.92);
    VORTEX_CHECK(report.points.back().recall_at_1 >= 0.92);
    VORTEX_CHECK(report.points.back().mean_distance_ratio <= 1.03);
    VORTEX_CHECK(report.points[2].eval_pruning_speedup >= 1.8);

    const std::string table = format_hnsw_benchmark_report(report);
    VORTEX_CHECK(table.find("GloVe-100D (Cosine)") != std::string::npos);
    std::cout << "\n" << table;
    std::cout << "  [PASS] test_glove100_cosine_recall_at_k_benchmark_sweep" << std::endl;
}

// ============================================================================
// Test 7: Parallel Batch Search Determinism & Error-Handling Edge Cases
// ============================================================================
void test_parallel_batch_search_consistency_and_edge_cases() {
    using namespace vortex;

    SiftDatasetSpec spec{};
    spec.dimensions = 32;
    spec.num_base = 600;
    spec.num_queries = 64;
    spec.num_clusters = 16;
    spec.seed = 2012;

    VectorTable base;
    VectorTable queries;
    VORTEX_CHECK(generate_sift_like_dataset(spec, base, queries).ok());

    HnswConfig cfg{};
    cfg.dimensions = spec.dimensions;
    cfg.max_m = 12;
    cfg.ef_construction = 80;
    cfg.default_ef_search = 48;
    cfg.seed = 2013;

    HnswIndex index;
    VORTEX_CHECK(HnswIndex::build_from(base, cfg, index).ok());

    HnswBeamSearcher searcher;
    HnswBeamSearchOptions opts{};
    opts.ef_search = 64;
    opts.ef_upper = 2;

    std::vector<std::vector<VectorSearchResult>> single_res;
    std::vector<std::vector<VectorSearchResult>> multi_res;
    HnswBatchSearchStats stats1{};
    HnswBatchSearchStats stats4{};

    VORTEX_CHECK(searcher.search_batch(index, queries, 10, single_res, opts, 1, &stats1).ok());
    VORTEX_CHECK(searcher.search_batch(index, queries, 10, multi_res, opts, 4, &stats4).ok());

    VORTEX_CHECK(single_res.size() == queries.count());
    VORTEX_CHECK(multi_res.size() == queries.count());
    VORTEX_CHECK(stats1.query_count == queries.count());
    VORTEX_CHECK(stats4.query_count == queries.count());
    VORTEX_CHECK(stats4.threads_used == 4);
    VORTEX_CHECK(stats4.p50_latency_us <= stats4.p95_latency_us + 1e-6);
    VORTEX_CHECK(stats4.p95_latency_us <= stats4.p99_latency_us + 1e-6);
    VORTEX_CHECK(stats4.qps > 0.0);

    // Exact bit-identical results across 1-thread vs 4-thread parallel execution
    for (size_t qi = 0; qi < queries.count(); ++qi) {
        VORTEX_CHECK(single_res[qi].size() == multi_res[qi].size());
        for (size_t i = 0; i < single_res[qi].size(); ++i) {
            VORTEX_CHECK(single_res[qi][i].id == multi_res[qi][i].id);
            VORTEX_CHECK(single_res[qi][i].slot == multi_res[qi][i].slot);
            VORTEX_CHECK(single_res[qi][i].distance == multi_res[qi][i].distance);
        }
    }

    // Edge cases & error handling
    HnswIndex uninit;
    std::vector<VectorSearchResult> out;
    VORTEX_CHECK(searcher.search(uninit, queries.get_by_slot(0), 5, out).code() == StatusCode::InvalidArgument);

    std::vector<float> bad_dim(8, 1.0f);
    VORTEX_CHECK(searcher.search(index, VectorSpan(bad_dim.data(), 8), 5, out).code() == StatusCode::InvalidArgument);

    std::vector<float> nan_q(spec.dimensions, 1.0f);
    nan_q[3] = std::numeric_limits<float>::quiet_NaN();
    VORTEX_CHECK(searcher.search(index, VectorSpan(nan_q.data(), spec.dimensions), 5, out).code() == StatusCode::InvalidArgument);

    VORTEX_CHECK(searcher.search(index, queries.get_by_slot(0), 0, out).ok());
    VORTEX_CHECK(out.empty());

    VORTEX_CHECK(searcher.search_radius(index, queries.get_by_slot(0), -1.0f, out).code() == StatusCode::InvalidArgument);

    HnswBeamSearchOptions bad_opts{};
    bad_opts.min_improvement_ratio = -0.5f;
    VORTEX_CHECK(searcher.search(index, queries.get_by_slot(0), 5, out, bad_opts).code() == StatusCode::InvalidArgument);

    // Empty index search returns OK with empty hits
    HnswIndex empty_idx;
    VORTEX_CHECK(HnswIndex::create(cfg, empty_idx).ok());
    VORTEX_CHECK(searcher.search(empty_idx, queries.get_by_slot(0), 5, out).ok());
    VORTEX_CHECK(out.empty());
    VORTEX_CHECK(searcher.search_radius(empty_idx, queries.get_by_slot(0), 100.0f, out).ok());
    VORTEX_CHECK(out.empty());

    std::cout << "  [PASS] test_parallel_batch_search_consistency_and_edge_cases ("
              << "4-thread QPS=" << std::fixed << std::setprecision(0) << stats4.qps
              << ", p50=" << std::setprecision(1) << stats4.p50_latency_us << " us"
              << ", p99=" << stats4.p99_latency_us << " us)" << std::endl;
}

} // namespace

int main() {
    std::cout << "=== VortexDB Day 20: HNSW Greedy Beam Search & SIFT/GloVe Benchmarks ===" << std::endl;
    test_multilayer_routing_trace_and_greedy_descent();
    test_adaptive_beam_patience_budget_and_radius_search();
    test_filtered_beam_search_and_fp16_reranking();
    test_fvecs_ivecs_and_glove_dataset_io();
    test_sift128_l2_recall_at_k_benchmark_sweep();
    test_glove100_cosine_recall_at_k_benchmark_sweep();
    test_parallel_batch_search_consistency_and_edge_cases();
    std::cout << "[OK] All Day 20 HNSW Greedy Beam Search tests passed!" << std::endl;
    return 0;
}
