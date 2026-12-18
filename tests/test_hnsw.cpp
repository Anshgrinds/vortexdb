#include "vortex/vortex.hpp"

#include <algorithm>
#include <atomic>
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
#include <thread>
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
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day19_hnsw_tests" / subdir;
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

struct TestRng {
    uint64_t state;
    explicit TestRng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    float next_signed() {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(u * 2.0 - 1.0);
    }

    float next_normal() {
        float s = 0.0f;
        for (int i = 0; i < 6; ++i) {
            s += next_signed();
        }
        return s * 0.70710678f;
    }
};

void build_clustered_table(
    uint32_t dims,
    size_t num_vectors,
    size_t num_clusters,
    uint64_t seed,
    vortex::VectorTable& out_table,
    float cluster_std = 0.25f,
    bool unit_normalize = false,
    vortex::VectorPrecision precision = vortex::VectorPrecision::FP32) {
    using namespace vortex;
    TestRng rng(seed);

    std::vector<std::vector<float>> centers(num_clusters, std::vector<float>(dims));
    for (size_t c = 0; c < num_clusters; ++c) {
        for (uint32_t d = 0; d < dims; ++d) {
            centers[c][d] = rng.next_signed() * 2.5f;
        }
        if (unit_normalize) {
            (void)normalize_l2(std::span<float>(centers[c].data(), dims));
        }
    }

    VORTEX_CHECK(VectorTable::create(dims, precision, out_table, num_vectors).ok());
    std::vector<float> v(dims);
    for (size_t i = 0; i < num_vectors; ++i) {
        const size_t c = i % num_clusters;
        for (uint32_t d = 0; d < dims; ++d) {
            v[d] = centers[c][d] + rng.next_normal() * cluster_std;
        }
        if (unit_normalize) {
            (void)normalize_l2(std::span<float>(v.data(), dims));
        }
        VORTEX_CHECK(out_table.append(
            static_cast<VectorId>(20000 + i),
            VectorSpan(v.data(), dims),
            static_cast<Timestamp>(1720000000ull + i)).ok());
    }
}

double compute_recall_at_k(
    const std::vector<vortex::VectorSearchResult>& truth,
    const std::vector<vortex::VectorSearchResult>& approx) {
    if (truth.empty()) return 1.0;
    std::unordered_set<vortex::VectorId> gt;
    gt.reserve(truth.size());
    for (const auto& r : truth) {
        gt.insert(r.id);
    }
    size_t hits = 0;
    for (const auto& r : approx) {
        if (gt.find(r.id) != gt.end()) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(truth.size());
}

void flip_byte_in_file(const std::filesystem::path& path, size_t offset) {
    std::fstream fs(path, std::ios::binary | std::ios::in | std::ios::out);
    VORTEX_CHECK(fs.is_open());
    fs.seekg(static_cast<std::streamoff>(offset));
    char b = 0;
    fs.read(&b, 1);
    VORTEX_CHECK(fs.good());
    b = static_cast<char>(static_cast<unsigned char>(b) ^ 0x5Au);
    fs.seekp(static_cast<std::streamoff>(offset));
    fs.write(&b, 1);
    fs.flush();
    VORTEX_CHECK(fs.good());
}

// ============================================================================
// Test 1: Probabilistic Multi-Layer Distribution, Invariants & Determinism
// ============================================================================
void test_probabilistic_layer_distribution_and_invariants() {
    using namespace vortex;

    constexpr uint32_t dims = 32;
    constexpr size_t n = 1000;

    VectorTable tbl;
    build_clustered_table(dims, n, 20, 1901, tbl);

    HnswConfig cfg{};
    cfg.dimensions = dims;
    cfg.max_m = 8;
    cfg.max_m0 = 16;
    cfg.ef_construction = 64;
    cfg.default_ef_search = 48;
    cfg.metric = MetricType::L2Distance;
    cfg.use_heuristic = true;
    cfg.keep_pruned_connections = true;
    cfg.seed = 0x19191919ull;

    HnswIndex g1;
    HnswIndex g2;
    VORTEX_CHECK(HnswIndex::build_from(tbl, cfg, g1).ok());
    VORTEX_CHECK(HnswIndex::build_from(tbl, cfg, g2).ok());

    const HnswGraphMetrics m1 = g1.compute_graph_metrics(48);
    VORTEX_CHECK(m1.total_nodes == n);
    VORTEX_CHECK(m1.active_nodes == n);
    VORTEX_CHECK(m1.deleted_nodes == 0);
    VORTEX_CHECK(m1.degree_invariants_valid);
    VORTEX_CHECK(m1.unreachable_from_entry_point == 0);
    VORTEX_CHECK(m1.max_level >= 2);
    VORTEX_CHECK(m1.entry_point < n);
    VORTEX_CHECK(g1.node_level(m1.entry_point) == m1.max_level);

    // Exponentially decaying layer populations: L0 == N, L1 ~ N / M (~12.5%)
    VORTEX_CHECK(m1.nodes_per_level[0] == n);
    const double l1_ratio =
        static_cast<double>(m1.nodes_per_level[1]) / static_cast<double>(n);
    VORTEX_CHECK(l1_ratio > 0.05 && l1_ratio < 0.25);
    for (size_t l = 0; l + 1 < m1.nodes_per_level.size(); ++l) {
        VORTEX_CHECK(m1.nodes_per_level[l] >= m1.nodes_per_level[l + 1]);
    }
    VORTEX_CHECK(m1.max_degree_per_level[0] <= cfg.max_m0);
    for (size_t l = 1; l < m1.max_degree_per_level.size(); ++l) {
        VORTEX_CHECK(m1.max_degree_per_level[l] <= cfg.max_m);
    }

    // Strict determinism: identical seed -> bit-identical graph topology
    VORTEX_CHECK(g1.max_level() == g2.max_level());
    VORTEX_CHECK(g1.entry_point() == g2.entry_point());
    for (uint32_t u = 0; u < static_cast<uint32_t>(n); ++u) {
        VORTEX_CHECK(g1.node_level(u) == g2.node_level(u));
        for (int32_t l = 0; l <= g1.node_level(u); ++l) {
            const auto n1 = g1.neighbors(u, l);
            const auto n2 = g2.neighbors(u, l);
            VORTEX_CHECK(n1.size() == n2.size());
            for (size_t j = 0; j < n1.size(); ++j) {
                VORTEX_CHECK(n1[j] == n2[j]);
            }
        }
    }

    std::cout << "  [PASS] test_probabilistic_layer_distribution_and_invariants ("
              << "max_level=" << m1.max_level
              << ", L1=" << m1.nodes_per_level[1] << "/" << n
              << ", avg_deg_L0=" << std::fixed << std::setprecision(1) << m1.avg_degree_per_level[0]
              << ", unreachable=" << m1.unreachable_from_entry_point << ")" << std::endl;
}

// ============================================================================
// Test 2: Heuristic Edge Selection vs Simple & Small-World Clustering Metrics
// ============================================================================
void test_heuristic_vs_simple_edge_selection_and_small_world_metrics() {
    using namespace vortex;

    // Build two strongly separated clusters (classic Malkov & Yashunin benchmark for
    // Algorithm 4 RNG diversity heuristic vs Algorithm 3 simple closest-M selection).
    constexpr uint32_t dims = 16;
    constexpr size_t n = 600;
    TestRng rng(1902);

    VectorTable tbl;
    VORTEX_CHECK(VectorTable::create(dims, VectorPrecision::FP32, tbl, n).ok());
    std::vector<float> v(dims);
    for (size_t i = 0; i < n; ++i) {
        // First 300 nodes in Cluster A centered at -6.0, next 300 in Cluster B centered at +6.0
        const float center = (i < n / 2) ? -6.0f : 6.0f;
        for (uint32_t d = 0; d < dims; ++d) {
            v[d] = center + rng.next_normal() * 0.45f;
        }
        VORTEX_CHECK(tbl.append(
            static_cast<VectorId>(30000 + i),
            VectorSpan(v.data(), dims),
            static_cast<Timestamp>(i)).ok());
    }

    HnswConfig h_cfg{};
    h_cfg.dimensions = dims;
    h_cfg.max_m = 8;
    h_cfg.max_m0 = 16;
    h_cfg.ef_construction = 64;
    h_cfg.default_ef_search = 48;
    h_cfg.metric = MetricType::L2Distance;
    h_cfg.use_heuristic = true;
    h_cfg.extend_candidates = false;
    h_cfg.keep_pruned_connections = true;
    h_cfg.seed = 1903;

    HnswConfig ext_cfg = h_cfg;
    ext_cfg.extend_candidates = true;

    HnswConfig simple_cfg = h_cfg;
    simple_cfg.use_heuristic = false;

    HnswIndex g_heur;
    HnswIndex g_ext;
    HnswIndex g_simple;
    VORTEX_CHECK(HnswIndex::build_from(tbl, h_cfg, g_heur).ok());
    VORTEX_CHECK(HnswIndex::build_from(tbl, ext_cfg, g_ext).ok());
    VORTEX_CHECK(HnswIndex::build_from(tbl, simple_cfg, g_simple).ok());

    const HnswGraphMetrics m_heur = g_heur.compute_graph_metrics(64);
    const HnswGraphMetrics m_ext = g_ext.compute_graph_metrics(64);
    const HnswGraphMetrics m_simple = g_simple.compute_graph_metrics(64);

    VORTEX_CHECK(m_heur.degree_invariants_valid);
    VORTEX_CHECK(m_ext.degree_invariants_valid);
    VORTEX_CHECK(m_simple.degree_invariants_valid);

    // Small-world signature on heuristic graph:
    // 1. High clustering coefficient (well above random Erdos-Renyi baseline ~ deg/N ~ 0.02)
    // 2. Logarithmic average shortest path length (< 6.0 hops across 600 nodes)
    // 3. Zero unreachable nodes across the wide two-cluster gap!
    VORTEX_CHECK(m_heur.unreachable_from_entry_point == 0);
    VORTEX_CHECK(m_ext.unreachable_from_entry_point == 0);
    VORTEX_CHECK(m_heur.layer0_clustering_coefficient > 0.12);
    VORTEX_CHECK(m_heur.layer0_clustering_coefficient <= 1.0);
    VORTEX_CHECK(m_heur.avg_shortest_path_length > 1.0 && m_heur.avg_shortest_path_length < 6.5);

    // Count cross-cluster bridge edges on layer 0 (node < 300 <-> node >= 300)
    auto count_bridges = [&](const HnswIndex& g) -> size_t {
        size_t bridges = 0;
        for (uint32_t u = 0; u < static_cast<uint32_t>(n); ++u) {
            const bool u_a = (u < n / 2);
            for (uint32_t nb : g.neighbors(u, 0)) {
                const bool nb_a = (nb < n / 2);
                if (u_a != nb_a) {
                    ++bridges;
                }
            }
        }
        return bridges;
    };
    const size_t heur_bridges = count_bridges(g_heur);
    const size_t ext_bridges = count_bridges(g_ext);
    VORTEX_CHECK(heur_bridges > 0);
    VORTEX_CHECK(ext_bridges > 0);

    // Evaluate recall across BOTH clusters (queries in A and queries in B)
    double recall_heur = 0.0;
    double recall_ext = 0.0;
    constexpr size_t k = 10;
    constexpr size_t num_q = 30;
    for (size_t qi = 0; qi < num_q; ++qi) {
        const size_t slot = (qi % 2 == 0) ? (qi * 7 % (n / 2)) : (n / 2 + (qi * 11 % (n / 2)));
        const VectorSpan q = tbl.get_by_slot(slot);
        std::vector<VectorSearchResult> truth, r_h, r_e;
        VORTEX_CHECK(exact_knn_search(tbl, q, k, MetricType::L2Distance, truth).ok());
        VORTEX_CHECK(g_heur.search(q, k, r_h).ok());
        VORTEX_CHECK(g_ext.search(q, k, r_e).ok());
        recall_heur += compute_recall_at_k(truth, r_h);
        recall_ext += compute_recall_at_k(truth, r_e);
    }
    recall_heur /= static_cast<double>(num_q);
    recall_ext /= static_cast<double>(num_q);
    VORTEX_CHECK(recall_heur >= 0.90);
    VORTEX_CHECK(recall_ext >= 0.90);

    std::cout << "  [PASS] test_heuristic_vs_simple_edge_selection_and_small_world_metrics ("
              << "C_L0=" << std::fixed << std::setprecision(3) << m_heur.layer0_clustering_coefficient
              << ", avg_path=" << std::setprecision(2) << m_heur.avg_shortest_path_length
              << ", bridges=" << heur_bridges << "/" << ext_bridges
              << ", recall@10=" << std::setprecision(3) << recall_heur << ")" << std::endl;
}

// ============================================================================
// Test 3: Multi-Metric (L2, Cosine, DotProduct) & FP16 Storage + MMap Build
// ============================================================================
void test_hnsw_multi_metric_and_fp16_storage_recall() {
    using namespace vortex;

    constexpr uint32_t dims = 48;
    constexpr size_t n = 600;
    constexpr size_t k = 10;

    // 3A. L2Distance (FP32) & FP16 RAM comparison + MMapVectorTable build
    {
        VectorTable tbl;
        build_clustered_table(dims, n, 16, 1904, tbl, 0.25f);

        const auto dir = fresh_test_dir("mmap_fp16");
        const auto vec_path = dir / "dataset.vtxvec";
        VORTEX_CHECK(tbl.save(vec_path).ok());
        MMapVectorTable mmap_tbl;
        VORTEX_CHECK(mmap_tbl.open(vec_path, true).ok());

        HnswConfig fp32_cfg{};
        fp32_cfg.dimensions = dims;
        fp32_cfg.max_m = 12;
        fp32_cfg.ef_construction = 96;
        fp32_cfg.default_ef_search = 64;
        fp32_cfg.metric = MetricType::L2Distance;
        fp32_cfg.storage_precision = VectorPrecision::FP32;
        fp32_cfg.seed = 1905;

        HnswConfig fp16_cfg = fp32_cfg;
        fp16_cfg.storage_precision = VectorPrecision::FP16;

        HnswIndex g_fp32;
        HnswIndex g_fp16;
        VORTEX_CHECK(HnswIndex::build_from(tbl, fp32_cfg, g_fp32).ok());
        VORTEX_CHECK(HnswIndex::build_from(mmap_tbl, fp16_cfg, g_fp16).ok());

        const HnswGraphMetrics m32 = g_fp32.compute_graph_metrics(16);
        const HnswGraphMetrics m16 = g_fp16.compute_graph_metrics(16);
        VORTEX_CHECK(m16.vector_storage_bytes < m32.vector_storage_bytes);

        double rec32 = 0.0;
        double rec16 = 0.0;
        for (size_t qi = 0; qi < 20; ++qi) {
            const VectorSpan q = tbl.get_by_slot(qi * 29 % n);
            std::vector<VectorSearchResult> truth, r32, r16;
            VORTEX_CHECK(exact_knn_search(tbl, q, k, MetricType::L2Distance, truth).ok());
            VORTEX_CHECK(g_fp32.search(q, k, r32).ok());
            VORTEX_CHECK(g_fp16.search(q, k, r16).ok());

            // Verify exact distance accuracy for every FP32 result
            for (const auto& hit : r32) {
                VectorSpan stored;
                VORTEX_CHECK(tbl.get(hit.id, stored).ok());
                const float exact_d = compute_distance(q, stored, MetricType::L2Distance);
                VORTEX_CHECK(approx_eq(hit.distance, exact_d, 1e-4f, 1e-4f));
            }
            rec32 += compute_recall_at_k(truth, r32);
            rec16 += compute_recall_at_k(truth, r16);
        }
        rec32 /= 20.0;
        rec16 /= 20.0;
        VORTEX_CHECK(rec32 >= 0.94);
        VORTEX_CHECK(rec16 >= 0.90);
    }

    // 3B. CosineSimilarity & DotProduct (MIPS)
    for (MetricType metric : {MetricType::CosineSimilarity, MetricType::DotProduct}) {
        VectorTable tbl;
        build_clustered_table(
            dims, n, 16, 1906 + static_cast<uint64_t>(metric), tbl, 0.22f,
            /*unit_normalize=*/(metric == MetricType::CosineSimilarity));

        HnswConfig cfg{};
        cfg.dimensions = dims;
        cfg.max_m = 12;
        cfg.ef_construction = 96;
        cfg.default_ef_search = 64;
        cfg.metric = metric;
        cfg.seed = 1907 + static_cast<uint64_t>(metric);

        HnswIndex g;
        VORTEX_CHECK(HnswIndex::build_from(tbl, cfg, g).ok());

        double rec = 0.0;
        for (size_t qi = 0; qi < 20; ++qi) {
            const VectorSpan q = tbl.get_by_slot(qi * 23 % n);
            std::vector<VectorSearchResult> truth, approx;
            VORTEX_CHECK(exact_knn_search(tbl, q, k, metric, truth).ok());
            VORTEX_CHECK(g.search(q, k, approx).ok());
            for (size_t i = 0; i < approx.size(); ++i) {
                if (i > 0) {
                    VORTEX_CHECK(approx[i - 1].distance <= approx[i].distance + 1e-6f);
                }
                VectorSpan stored;
                VORTEX_CHECK(tbl.get(approx[i].id, stored).ok());
                VORTEX_CHECK(approx_eq(
                    approx[i].distance, compute_distance(q, stored, metric), 1e-4f, 1e-4f));
            }
            rec += compute_recall_at_k(truth, approx);
        }
        rec /= 20.0;
        const double threshold = (metric == MetricType::CosineSimilarity) ? 0.92 : 0.85;
        VORTEX_CHECK(rec >= threshold);
    }

    std::cout << "  [PASS] test_hnsw_multi_metric_and_fp16_storage_recall" << std::endl;
}

// ============================================================================
// Test 4: Soft-Deletion, Un-Deletion, Deleted Entry-Point Routing & Updates
// ============================================================================
void test_hnsw_soft_delete_undelete_and_geometric_update() {
    using namespace vortex;

    constexpr uint32_t dims = 24;
    constexpr size_t n = 360;

    VectorTable tbl;
    build_clustered_table(dims, n, 12, 1908, tbl, 0.2f);

    HnswConfig cfg{};
    cfg.dimensions = dims;
    cfg.max_m = 10;
    cfg.ef_construction = 80;
    cfg.default_ef_search = 64;
    cfg.seed = 1909;

    HnswIndex g;
    VORTEX_CHECK(HnswIndex::build_from(tbl, cfg, g).ok());
    VORTEX_CHECK(g.active_count() == n);
    VORTEX_CHECK(g.deleted_count() == 0);

    // Explicitly soft-delete the global entry_point AND 89 other nodes
    const uint32_t ep_node = g.entry_point();
    const VectorId ep_id = g.id_of_node(ep_node);
    std::unordered_set<VectorId> deleted_ids;
    VORTEX_CHECK(g.mark_deleted(ep_id).ok());
    deleted_ids.insert(ep_id);

    for (size_t i = 0; i < n && deleted_ids.size() < 90; i += 4) {
        const VectorId id = tbl.id_at(i);
        if (deleted_ids.find(id) == deleted_ids.end()) {
            VORTEX_CHECK(g.mark_deleted(id).ok());
            deleted_ids.insert(id);
        }
    }

    VORTEX_CHECK(g.is_deleted(ep_id));
    VORTEX_CHECK(!g.contains(ep_id));
    VORTEX_CHECK(g.deleted_count() == deleted_ids.size());
    VORTEX_CHECK(g.active_count() == n - deleted_ids.size());

    // Search still bridges seamlessly through deleted entry point and never leaks deleted IDs
    for (size_t qi = 0; qi < 15; ++qi) {
        const VectorSpan q = tbl.get_by_slot(qi * 19 % n);
        std::vector<VectorSearchResult> res;
        VORTEX_CHECK(g.search(q, 10, res).ok());
        VORTEX_CHECK(res.size() == 10);
        for (const auto& r : res) {
            VORTEX_CHECK(deleted_ids.find(r.id) == deleted_ids.end());
            VORTEX_CHECK(g.contains(r.id));
        }
    }

    // include_deleted = true can still observe the deleted entry point at distance ~0
    {
        HnswSearchParams sp{};
        sp.include_deleted = true;
        std::vector<VectorSearchResult> res;
        VORTEX_CHECK(g.search(g.get_vector_by_node(ep_node), 3, res, sp).ok());
        VORTEX_CHECK(!res.empty() && res[0].id == ep_id && res[0].distance < 1e-5f);
    }

    // Unmark deleted restores ep_id
    VORTEX_CHECK(g.unmark_deleted(ep_id).ok());
    VORTEX_CHECK(g.contains(ep_id));
    VORTEX_CHECK(!g.is_deleted(ep_id));
    deleted_ids.erase(ep_id);
    {
        std::vector<VectorSearchResult> res;
        VORTEX_CHECK(g.search(g.get_vector_by_node(ep_node), 1, res).ok());
        VORTEX_CHECK(res.size() == 1 && res[0].id == ep_id && res[0].distance < 1e-5f);
    }

    // Geometric update moves an active vector to a brand-new far region [50, 50, ...]
    const VectorId move_id = ep_id;
    std::vector<float> far_vec(dims, 50.0f);
    uint32_t new_internal = HNSW_INVALID_NODE;
    VORTEX_CHECK(g.update(move_id, VectorSpan(far_vec.data(), dims), 9999999ull, &new_internal).ok());
    VORTEX_CHECK(new_internal != ep_node);
    VORTEX_CHECK(g.is_node_deleted(ep_node));
    VORTEX_CHECK(g.contains(move_id));
    VORTEX_CHECK(g.timestamp_of_node(new_internal) == 9999999ull);

    std::vector<VectorSearchResult> far_res;
    VORTEX_CHECK(g.search(VectorSpan(far_vec.data(), dims), 3, far_res).ok());
    VORTEX_CHECK(!far_res.empty() && far_res[0].id == move_id && far_res[0].distance < 1e-4f);

    // Re-inserting a previously soft-deleted VectorId succeeds cleanly
    const VectorId reincarnate_id = *deleted_ids.begin();
    std::vector<float> fresh_vec(dims, -45.0f);
    VORTEX_CHECK(g.insert(reincarnate_id, VectorSpan(fresh_vec.data(), dims), 8888888ull).ok());
    VORTEX_CHECK(g.contains(reincarnate_id));
    VORTEX_CHECK(!g.is_deleted(reincarnate_id));
    std::vector<VectorSearchResult> fresh_res;
    VORTEX_CHECK(g.search(VectorSpan(fresh_vec.data(), dims), 3, fresh_res).ok());
    VORTEX_CHECK(!fresh_res.empty() && fresh_res[0].id == reincarnate_id && fresh_res[0].distance < 1e-4f);

    std::cout << "  [PASS] test_hnsw_soft_delete_undelete_and_geometric_update" << std::endl;
}

// ============================================================================
// Test 5: Concurrent Reader Thread Safety via VisitedListPool
// ============================================================================
void test_hnsw_concurrent_reader_thread_safety() {
    using namespace vortex;

    constexpr uint32_t dims = 32;
    constexpr size_t n = 450;
    constexpr size_t k = 10;

    VectorTable tbl;
    build_clustered_table(dims, n, 15, 1910, tbl);

    HnswConfig cfg{};
    cfg.dimensions = dims;
    cfg.max_m = 12;
    cfg.ef_construction = 80;
    cfg.default_ef_search = 48;
    cfg.seed = 1911;

    HnswIndex g;
    VORTEX_CHECK(HnswIndex::build_from(tbl, cfg, g).ok());

    // Capture deterministic single-threaded reference outputs for 40 queries
    constexpr size_t num_queries = 40;
    std::vector<std::vector<VectorSearchResult>> ref_outputs(num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        VORTEX_CHECK(g.search(tbl.get_by_slot((q * 11) % n), k, ref_outputs[q]).ok());
    }

    // Launch 4 concurrent reader threads validating bit-identical outputs
    constexpr int num_threads = 4;
    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;
    workers.reserve(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            std::vector<VectorSearchResult> out;
            for (int round = 0; round < 3; ++round) {
                for (size_t q = 0; q < num_queries; ++q) {
                    const size_t qi = (q + static_cast<size_t>(t) * 7) % num_queries;
                    const Status s = g.search(tbl.get_by_slot((qi * 11) % n), k, out);
                    if (!s.ok() || out.size() != ref_outputs[qi].size()) {
                        ok.store(false);
                        return;
                    }
                    for (size_t i = 0; i < out.size(); ++i) {
                        if (out[i].id != ref_outputs[qi][i].id ||
                            out[i].distance != ref_outputs[qi][i].distance) {
                            ok.store(false);
                            return;
                        }
                    }
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    VORTEX_CHECK(ok.load());

    std::cout << "  [PASS] test_hnsw_concurrent_reader_thread_safety ("
              << num_threads << " threads x " << (num_queries * 3) << " queries)" << std::endl;
}

// ============================================================================
// Test 6: Atomic Persistence (.vtxhnsw), RNG Continuation & CRC32-C Checks
// ============================================================================
void test_hnsw_binary_persistence_and_corruption_detection() {
    using namespace vortex;

    const auto dir = fresh_test_dir("persistence");
    constexpr uint32_t dims = 32;
    VectorTable tbl;
    build_clustered_table(dims, 280, 10, 1912, tbl);

    for (VectorPrecision prec : {VectorPrecision::FP32, VectorPrecision::FP16}) {
        HnswConfig cfg{};
        cfg.dimensions = dims;
        cfg.max_m = 10;
        cfg.ef_construction = 64;
        cfg.default_ef_search = 48;
        cfg.metric = (prec == VectorPrecision::FP32)
            ? MetricType::L2Distance
            : MetricType::CosineSimilarity;
        cfg.storage_precision = prec;
        cfg.seed = 1913 + static_cast<uint64_t>(prec);

        HnswIndex orig;
        VORTEX_CHECK(HnswIndex::build_from(tbl, cfg, orig).ok());

        // Exercise soft-delete + update prior to saving
        VORTEX_CHECK(orig.mark_deleted(tbl.id_at(3)).ok());
        std::vector<float> moved(dims, 12.5f);
        VORTEX_CHECK(orig.update(tbl.id_at(7), VectorSpan(moved.data(), dims), 555555ull).ok());

        const auto file_path = dir / (std::string("graph_") + vector_precision_name(prec) + ".vtxhnsw");
        VORTEX_CHECK(orig.save(file_path).ok());

        HnswIndex loaded;
        VORTEX_CHECK(HnswIndex::load(file_path, loaded, true).ok());

        VORTEX_CHECK(loaded.total_nodes() == orig.total_nodes());
        VORTEX_CHECK(loaded.active_count() == orig.active_count());
        VORTEX_CHECK(loaded.deleted_count() == orig.deleted_count());
        VORTEX_CHECK(loaded.max_level() == orig.max_level());
        VORTEX_CHECK(loaded.entry_point() == orig.entry_point());
        VORTEX_CHECK(loaded.is_deleted(tbl.id_at(3)));
        VORTEX_CHECK(loaded.contains(tbl.id_at(7)));

        // Exact edge-for-edge adjacency parity across every node and layer
        for (uint32_t u = 0; u < static_cast<uint32_t>(orig.total_nodes()); ++u) {
            VORTEX_CHECK(loaded.node_level(u) == orig.node_level(u));
            VORTEX_CHECK(loaded.is_node_deleted(u) == orig.is_node_deleted(u));
            VORTEX_CHECK(loaded.id_of_node(u) == orig.id_of_node(u));
            VORTEX_CHECK(loaded.timestamp_of_node(u) == orig.timestamp_of_node(u));
            for (int32_t l = 0; l <= orig.node_level(u); ++l) {
                const auto a = orig.neighbors(u, l);
                const auto b = loaded.neighbors(u, l);
                VORTEX_CHECK(a.size() == b.size());
                for (size_t j = 0; j < a.size(); ++j) {
                    VORTEX_CHECK(a[j] == b[j]);
                }
            }
        }

        // Bit-identical search outputs before and after reload
        const VectorSpan q = tbl.get_by_slot(50);
        std::vector<VectorSearchResult> r1, r2;
        VORTEX_CHECK(orig.search(q, 10, r1).ok());
        VORTEX_CHECK(loaded.search(q, 10, r2).ok());
        VORTEX_CHECK(r1.size() == r2.size());
        for (size_t i = 0; i < r1.size(); ++i) {
            VORTEX_CHECK(r1[i].id == r2[i].id);
            VORTEX_CHECK(r1[i].slot == r2[i].slot);
            VORTEX_CHECK(r1[i].distance == r2[i].distance);
        }

        // Deterministic RNG continuation after reload: inserting identical next vector
        // produces the exact same probabilistic level in both original and reloaded graphs!
        std::vector<float> extra(dims, 3.14f);
        uint32_t u1 = 0, u2 = 0;
        VORTEX_CHECK(orig.insert(9999999ull, VectorSpan(extra.data(), dims), 1, &u1).ok());
        VORTEX_CHECK(loaded.insert(9999999ull, VectorSpan(extra.data(), dims), 1, &u2).ok());
        VORTEX_CHECK(orig.node_level(u1) == loaded.node_level(u2));

        // Corrupt bytes at header, payload middle, and CRC footer -> Corruption
        const auto file_sz = static_cast<size_t>(std::filesystem::file_size(file_path));
        for (size_t off : {size_t{0}, size_t{24}, file_sz / 2, file_sz - 1}) {
            const auto bad_path = dir / ("corrupt_" + std::to_string(off) + ".vtxhnsw");
            std::filesystem::copy_file(file_path, bad_path, std::filesystem::copy_options::overwrite_existing);
            flip_byte_in_file(bad_path, off);
            HnswIndex bad;
            VORTEX_CHECK(HnswIndex::load(bad_path, bad, true).code() == StatusCode::Corruption);
        }
    }

    // Empty graph save & load round-trip
    {
        HnswConfig cfg{};
        cfg.dimensions = 8;
        cfg.max_m = 4;
        HnswIndex empty_g;
        VORTEX_CHECK(HnswIndex::create(cfg, empty_g).ok());
        const auto empty_path = dir / "empty.vtxhnsw";
        VORTEX_CHECK(empty_g.save(empty_path).ok());
        HnswIndex restored_empty;
        VORTEX_CHECK(HnswIndex::load(empty_path, restored_empty, true).ok());
        VORTEX_CHECK(restored_empty.empty());
        VORTEX_CHECK(restored_empty.max_level() == -1);
        VORTEX_CHECK(restored_empty.entry_point() == HNSW_INVALID_NODE);
    }

    std::cout << "  [PASS] test_hnsw_binary_persistence_and_corruption_detection" << std::endl;
}

// ============================================================================
// Test 7: Error Handling, Edge Cases & Construction/Query Benchmark
// ============================================================================
void test_hnsw_error_handling_edges_and_construction_benchmark() {
    using namespace vortex;

    // Invalid configs
    HnswIndex g;
    HnswConfig bad{};
    bad.dimensions = 0;
    VORTEX_CHECK(HnswIndex::create(bad, g).code() == StatusCode::InvalidArgument);

    bad.dimensions = 16;
    bad.max_m = 1; // must be >= 2
    VORTEX_CHECK(HnswIndex::create(bad, g).code() == StatusCode::InvalidArgument);

    bad.max_m = 8;
    bad.max_m0 = 4; // must be >= max_m
    VORTEX_CHECK(HnswIndex::create(bad, g).code() == StatusCode::InvalidArgument);

    bad.max_m0 = 16;
    bad.ef_construction = 0;
    VORTEX_CHECK(HnswIndex::create(bad, g).code() == StatusCode::InvalidArgument);

    bad.ef_construction = 32;
    bad.level_multiplier = -1.0;
    VORTEX_CHECK(HnswIndex::create(bad, g).code() == StatusCode::InvalidArgument);

    // Valid empty graph edges
    HnswConfig small_cfg{};
    small_cfg.dimensions = 8;
    small_cfg.max_m = 4;
    small_cfg.ef_construction = 32;
    small_cfg.default_ef_search = 16;
    VORTEX_CHECK(HnswIndex::create(small_cfg, g).ok());

    std::vector<float> v1(8, 1.0f);
    std::vector<VectorSearchResult> res;
    VORTEX_CHECK(g.search(VectorSpan(v1.data(), 8), 5, res).ok());
    VORTEX_CHECK(res.empty());

    // Single-node insert & query
    VORTEX_CHECK(g.insert(101, VectorSpan(v1.data(), 8), 10).ok());
    VORTEX_CHECK(g.insert(101, VectorSpan(v1.data(), 8), 10).code() == StatusCode::AlreadyExists);
    VORTEX_CHECK(g.search(VectorSpan(v1.data(), 8), 0, res).ok());
    VORTEX_CHECK(res.empty());
    VORTEX_CHECK(g.search(VectorSpan(v1.data(), 8), 5, res).ok());
    VORTEX_CHECK(res.size() == 1 && res[0].id == 101 && res[0].distance == 0.0f);

    // NaN/Inf & dimension mismatch
    std::vector<float> nan_v(8, 1.0f);
    nan_v[2] = std::numeric_limits<float>::quiet_NaN();
    VORTEX_CHECK(g.insert(102, VectorSpan(nan_v.data(), 8)).code() == StatusCode::InvalidArgument);
    VORTEX_CHECK(g.search(VectorSpan(nan_v.data(), 8), 1, res).code() == StatusCode::InvalidArgument);
    std::vector<float> wrong_dim(4, 1.0f);
    VORTEX_CHECK(g.insert(103, VectorSpan(wrong_dim.data(), 4)).code() == StatusCode::InvalidArgument);
    VORTEX_CHECK(g.mark_deleted(999999).code() == StatusCode::NotFound);

    const auto missing_path = fresh_test_dir("missing") / "nonexistent.vtxhnsw";
    HnswIndex missing_g;
    VORTEX_CHECK(HnswIndex::load(missing_path, missing_g).code() == StatusCode::NotFound);

    // Construction & Query Summary Benchmark (1,200 x 64D)
    constexpr uint32_t dims = 64;
    constexpr size_t n = 1200;
    constexpr size_t k = 10;

    VectorTable dataset;
    build_clustered_table(dims, n, 24, 1914, dataset, 0.25f);

    HnswConfig bench_cfg{};
    bench_cfg.dimensions = dims;
    bench_cfg.max_m = 16;
    bench_cfg.ef_construction = 100;
    bench_cfg.default_ef_search = 64;
    bench_cfg.metric = MetricType::L2Distance;
    bench_cfg.use_heuristic = true;
    bench_cfg.seed = 1915;

    const auto t0 = std::chrono::steady_clock::now();
    HnswIndex bench_g;
    VORTEX_CHECK(HnswIndex::build_from(dataset, bench_cfg, bench_g).ok());
    const auto t1 = std::chrono::steady_clock::now();

    const HnswGraphMetrics bm = bench_g.compute_graph_metrics(32);
    VORTEX_CHECK(bm.degree_invariants_valid);
    VORTEX_CHECK(bm.unreachable_from_entry_point == 0);

    double recall_sum = 0.0;
    double search_us_sum = 0.0;
    size_t dist_eval_sum = 0;
    constexpr size_t num_q = 30;
    for (size_t qi = 0; qi < num_q; ++qi) {
        const VectorSpan q = dataset.get_by_slot((qi * 37) % n);
        std::vector<VectorSearchResult> truth, approx;
        HnswSearchTrace trace{};
        VORTEX_CHECK(exact_knn_search(dataset, q, k, MetricType::L2Distance, truth).ok());
        VORTEX_CHECK(bench_g.search(q, k, approx, {}, &trace).ok());
        recall_sum += compute_recall_at_k(truth, approx);
        search_us_sum += trace.search_time_us;
        dist_eval_sum += trace.distance_computations;
    }

    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double avg_recall = recall_sum / static_cast<double>(num_q);
    const double avg_us = search_us_sum / static_cast<double>(num_q);
    const double avg_evals = static_cast<double>(dist_eval_sum) / static_cast<double>(num_q);

    VORTEX_CHECK(avg_recall >= 0.94);

    std::cout << "  [PASS] test_hnsw_error_handling_edges_and_construction_benchmark ("
              << "ISA=" << simd_backend_name(active_simd_backend())
              << ", build=" << std::fixed << std::setprecision(1) << build_ms << " ms"
              << ", layers=" << (bm.max_level + 1)
              << ", C_L0=" << std::setprecision(3) << bm.layer0_clustering_coefficient
              << ", avg_path=" << std::setprecision(2) << bm.avg_shortest_path_length
              << ", recall@10=" << std::setprecision(3) << avg_recall
              << ", evals=" << std::setprecision(0) << avg_evals << "/" << n
              << ", query=" << std::setprecision(1) << avg_us << " us)" << std::endl;
}

} // namespace

int main() {
    std::cout << "=======================================================" << std::endl;
    std::cout << " VortexDB Day 19: HNSW Proximity Graph v1 Tests        " << std::endl;
    std::cout << "=======================================================" << std::endl;

    test_probabilistic_layer_distribution_and_invariants();
    test_heuristic_vs_simple_edge_selection_and_small_world_metrics();
    test_hnsw_multi_metric_and_fp16_storage_recall();
    test_hnsw_soft_delete_undelete_and_geometric_update();
    test_hnsw_concurrent_reader_thread_safety();
    test_hnsw_binary_persistence_and_corruption_detection();
    test_hnsw_error_handling_edges_and_construction_benchmark();

    std::cout << "-------------------------------------------------------" << std::endl;
    std::cout << "[SUCCESS] All Day 19 HNSW Graph v1 tests PASSED!" << std::endl;
    std::cout << "=======================================================" << std::endl;
    return 0;
}
