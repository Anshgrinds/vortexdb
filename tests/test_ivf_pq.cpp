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
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day18_ivf_pq_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

bool approx_eq(float a, float b, float rel_tol = 1e-3f, float abs_tol = 1e-3f) {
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
    float cluster_std = 0.20f,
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
            static_cast<VectorId>(10000 + i),
            VectorSpan(v.data(), dims),
            static_cast<Timestamp>(1710000000ull + i)).ok());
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
    b = static_cast<char>(static_cast<unsigned char>(b) ^ 0xA5u);
    fs.seekp(static_cast<std::streamoff>(offset));
    fs.write(&b, 1);
    fs.flush();
    VORTEX_CHECK(fs.good());
}

// ============================================================================
// Test 1: CoarseQuantizer Voronoi Clustering, Determinism & Serialization
// ============================================================================
void test_coarse_quantizer_voronoi_clustering_and_pruning() {
    using namespace vortex;

    constexpr uint32_t dims = 32;
    constexpr size_t num_vectors = 640;
    constexpr uint32_t num_lists = 16;

    VectorTable tbl;
    build_clustered_table(dims, num_vectors, num_lists, 1801, tbl, 0.12f);

    CoarseQuantizerConfig cfg{};
    cfg.dimensions = dims;
    cfg.num_lists = num_lists;
    cfg.metric = MetricType::L2Distance;
    cfg.max_kmeans_iterations = 25;
    cfg.seed = 0x18181818ull;

    CoarseQuantizer cq1;
    CoarseQuantizer cq2;
    VORTEX_CHECK(CoarseQuantizer::create(cfg, cq1).ok());
    VORTEX_CHECK(CoarseQuantizer::create(cfg, cq2).ok());

    CoarseQuantizerTrainingStats st1{};
    CoarseQuantizerTrainingStats st2{};
    VORTEX_CHECK(cq1.train(tbl, &st1).ok());
    VORTEX_CHECK(cq2.train(tbl, &st2).ok());
    VORTEX_CHECK(cq1.is_trained());
    VORTEX_CHECK(st1.samples_used == num_vectors);
    VORTEX_CHECK(st1.num_lists == num_lists);
    VORTEX_CHECK(st1.iterations_run >= 1);
    VORTEX_CHECK(st1.imbalance_factor >= 1.0 && st1.imbalance_factor < 1.6);

    // Determinism: identical seeds yield bit-identical centroids
    VORTEX_CHECK(cq1.raw_centroids().size() == cq2.raw_centroids().size());
    for (size_t i = 0; i < cq1.raw_centroids().size(); ++i) {
        VORTEX_CHECK(cq1.raw_centroids()[i] == cq2.raw_centroids()[i]);
    }

    // Verify assign_batch matches brute-force nearest centroid for every vector
    std::vector<uint32_t> batch_ids;
    VORTEX_CHECK(cq1.assign_batch(tbl, batch_ids).ok());
    VORTEX_CHECK(batch_ids.size() == num_vectors);

    for (size_t i = 0; i < num_vectors; ++i) {
        const VectorSpan v = tbl.get_by_slot(i);
        uint32_t single_id = 0;
        float single_dist = 0.0f;
        VORTEX_CHECK(cq1.assign(v, single_id, &single_dist).ok());
        VORTEX_CHECK(single_id == batch_ids[i]);

        uint32_t oracle_id = 0;
        float oracle_dist = (std::numeric_limits<float>::max)();
        for (uint32_t c = 0; c < num_lists; ++c) {
            const float d = l2_squared_distance(v, VectorSpan(cq1.centroid(c)));
            if (d < oracle_dist) {
                oracle_dist = d;
                oracle_id = c;
            }
        }
        VORTEX_CHECK(single_id == oracle_id);
        VORTEX_CHECK(approx_eq(single_dist, oracle_dist, 1e-4f, 1e-4f));
    }

    // Verify find_nearest_cells returns ascending top-nprobe cells
    std::vector<CoarseCellHit> hits;
    VORTEX_CHECK(cq1.find_nearest_cells(tbl.get_by_slot(5), 5, hits).ok());
    VORTEX_CHECK(hits.size() == 5);
    VORTEX_CHECK(hits[0].list_id == batch_ids[5]);
    for (size_t i = 1; i < hits.size(); ++i) {
        VORTEX_CHECK(hits[i - 1].distance <= hits[i].distance);
    }

    // Spherical K-Means for CosineSimilarity produces unit-norm centroids
    VectorTable unit_tbl;
    build_clustered_table(dims, 320, 8, 1802, unit_tbl, 0.08f, /*unit_normalize=*/true);
    CoarseQuantizerConfig cos_cfg = cfg;
    cos_cfg.num_lists = 8;
    cos_cfg.metric = MetricType::CosineSimilarity;
    CoarseQuantizer cos_cq;
    VORTEX_CHECK(CoarseQuantizer::create(cos_cfg, cos_cq).ok());
    VORTEX_CHECK(cos_cq.train(unit_tbl).ok());
    for (uint32_t c = 0; c < 8; ++c) {
        const float n2 = cos_cq.centroid_norm_squared(c);
        VORTEX_CHECK(approx_eq(n2, 1.0f, 1e-3f, 1e-3f));
    }

    // Standalone CoarseQuantizer serialize/deserialize + CRC corruption detection
    std::vector<uint8_t> blob;
    VORTEX_CHECK(cq1.serialize(blob).ok());
    CoarseQuantizer restored;
    VORTEX_CHECK(CoarseQuantizer::deserialize(blob, restored).ok());
    VORTEX_CHECK(restored.is_trained());
    VORTEX_CHECK(restored.raw_centroids().size() == cq1.raw_centroids().size());
    for (size_t i = 0; i < cq1.raw_centroids().size(); ++i) {
        VORTEX_CHECK(restored.raw_centroids()[i] == cq1.raw_centroids()[i]);
    }
    blob[blob.size() / 2] ^= 0x40u;
    CoarseQuantizer corrupt;
    VORTEX_CHECK(CoarseQuantizer::deserialize(blob, corrupt).code() == StatusCode::Corruption);

    std::cout << "  [PASS] test_coarse_quantizer_voronoi_clustering_and_pruning"
              << " (imbalance=" << std::fixed << std::setprecision(2) << st1.imbalance_factor
              << ", iters=" << st1.iterations_run << ")" << std::endl;
}

// ============================================================================
// Test 2: IVF-PQ ADC Exactness Oracle Across All Metrics, Residual & 4/8-Bit
// ============================================================================
void test_ivf_pq_adc_oracle_all_metrics_and_modes() {
    using namespace vortex;

    constexpr uint32_t dims = 32;
    constexpr size_t n = 256;
    constexpr uint32_t nlist = 8;

    VectorTable tbl;
    build_clustered_table(dims, n, nlist, 1803, tbl, 0.25f);

    const MetricType metrics[] = {
        MetricType::L2Distance,
        MetricType::DotProduct,
        MetricType::CosineSimilarity
    };
    const bool residual_modes[] = {true, false};
    const uint32_t bit_modes[] = {8u, 4u};

    for (MetricType metric : metrics) {
        for (bool by_residual : residual_modes) {
            for (uint32_t bits : bit_modes) {
                IvfPqConfig cfg{};
                cfg.dimensions = dims;
                cfg.num_lists = nlist;
                cfg.num_subspaces = 8;
                cfg.bits_per_code = bits;
                cfg.metric = metric;
                cfg.by_residual = by_residual;
                cfg.default_nprobe = nlist; // Full probe to compare every top-k ADC vs reconstruct
                cfg.coarse_kmeans_iterations = 8;
                cfg.pq_kmeans_iterations = 6;
                cfg.seed = 1804ull + static_cast<uint64_t>(metric) * 100 + bits;

                IvfPqIndex idx;
                VORTEX_CHECK(IvfPqIndex::build_from(tbl, cfg, idx).ok());
                VORTEX_CHECK(idx.count() == n);

                const VectorSpan query = tbl.get_by_slot(17);
                std::vector<VectorSearchResult> results;
                IvfPqSearchParams sp{};
                sp.nprobe = nlist;
                VORTEX_CHECK(idx.search(query, 15, results, sp).ok());
                VORTEX_CHECK(results.size() == 15);

                // Every returned ADC distance must match exact compute_distance(query, reconstruct(id))
                std::vector<float> recon(dims);
                for (size_t i = 0; i < results.size(); ++i) {
                    if (i > 0) {
                        VORTEX_CHECK(results[i - 1].distance <= results[i].distance + 1e-6f);
                    }
                    VORTEX_CHECK(idx.reconstruct_by_id(results[i].id, recon).ok());
                    const float oracle = compute_distance(
                        query, VectorSpan(recon.data(), dims), metric);
                    VORTEX_CHECK(approx_eq(results[i].distance, oracle, 2e-3f, 2e-3f));
                }
            }
        }
    }

    // Verify residual coding reduces reconstruction MSE vs raw non-residual PQ on clustered data
    VectorTable tight_tbl;
    build_clustered_table(dims, 512, 16, 1805, tight_tbl, 0.15f);

    IvfPqConfig res_cfg{};
    res_cfg.dimensions = dims;
    res_cfg.num_lists = 16;
    res_cfg.num_subspaces = 8;
    res_cfg.bits_per_code = 4; // 4-bit highlights residual coding advantage dramatically
    res_cfg.metric = MetricType::L2Distance;
    res_cfg.by_residual = true;
    res_cfg.seed = 1806;

    IvfPqConfig raw_cfg = res_cfg;
    raw_cfg.by_residual = false;

    IvfPqIndex res_idx;
    IvfPqIndex raw_idx;
    VORTEX_CHECK(IvfPqIndex::build_from(tight_tbl, res_cfg, res_idx).ok());
    VORTEX_CHECK(IvfPqIndex::build_from(tight_tbl, raw_cfg, raw_idx).ok());

    double res_mse = 0.0;
    double raw_mse = 0.0;
    std::vector<float> recon(dims);
    for (size_t i = 0; i < tight_tbl.count(); ++i) {
        const VectorId id = tight_tbl.id_at(i);
        const VectorSpan orig = tight_tbl.get_by_slot(i);
        VORTEX_CHECK(res_idx.reconstruct_by_id(id, recon).ok());
        res_mse += static_cast<double>(l2_squared_distance(orig, VectorSpan(recon.data(), dims)));
        VORTEX_CHECK(raw_idx.reconstruct_by_id(id, recon).ok());
        raw_mse += static_cast<double>(l2_squared_distance(orig, VectorSpan(recon.data(), dims)));
    }
    res_mse /= static_cast<double>(tight_tbl.count());
    raw_mse /= static_cast<double>(tight_tbl.count());
    VORTEX_CHECK(res_mse < raw_mse);

    std::cout << "  [PASS] test_ivf_pq_adc_oracle_all_metrics_and_modes"
              << " (4-bit MSE: residual=" << std::fixed << std::setprecision(4) << res_mse
              << " < raw=" << raw_mse << ")" << std::endl;
}

// ============================================================================
// Test 3: 90%+ Candidate Pruning, Recall@k Scaling & MMap Exact Re-Ranking
// ============================================================================
void test_ivf_pq_90_percent_pruning_and_recall_tradeoff() {
    using namespace vortex;

    constexpr uint32_t dims = 64;
    constexpr size_t num_vectors = 1920;
    constexpr uint32_t num_lists = 48;
    constexpr size_t k = 10;

    VectorTable exact_table;
    build_clustered_table(dims, num_vectors, num_lists, 1807, exact_table, 0.22f);

    // Also persist to MMapVectorTable to verify zero-copy build_from & search_and_rerank
    const auto dir = fresh_test_dir("pruning_mmap");
    const auto vec_path = dir / "exact.vtxvec";
    VORTEX_CHECK(exact_table.save(vec_path).ok());
    MMapVectorTable mmap_table;
    VORTEX_CHECK(mmap_table.open(vec_path, true).ok());

    IvfPqConfig cfg{};
    cfg.dimensions = dims;
    cfg.num_lists = num_lists;
    cfg.num_subspaces = 8; // 64 dims / 8 = 8d per subspace -> 32x compression
    cfg.bits_per_code = 8;
    cfg.metric = MetricType::L2Distance;
    cfg.by_residual = true;
    cfg.default_nprobe = 3;
    cfg.coarse_kmeans_iterations = 15;
    cfg.pq_kmeans_iterations = 10;
    cfg.seed = 1808;

    IvfPqIndex idx;
    IvfPqTrainingStats train_stats{};
    VORTEX_CHECK(IvfPqIndex::build_from(mmap_table, cfg, idx, &train_stats).ok());
    VORTEX_CHECK(idx.count() == num_vectors);

    // Evaluate over 30 distinct queries at nprobe = 1, 3, 8
    const uint32_t nprobes[] = {1u, 3u, 8u};
    double avg_recall[3] = {0.0, 0.0, 0.0};
    double avg_pruned[3] = {0.0, 0.0, 0.0};
    double avg_rerank_recall_np3 = 0.0;
    double avg_mmap_rerank_recall_np3 = 0.0;

    constexpr size_t num_queries = 30;
    for (size_t qi = 0; qi < num_queries; ++qi) {
        const VectorSpan q = exact_table.get_by_slot(qi * 73 % num_vectors);
        std::vector<VectorSearchResult> truth;
        VORTEX_CHECK(exact_knn_search(exact_table, q, k, MetricType::L2Distance, truth).ok());

        for (size_t pi = 0; pi < 3; ++pi) {
            IvfPqSearchParams sp{};
            sp.nprobe = nprobes[pi];
            IvfPqSearchTrace trace{};
            std::vector<VectorSearchResult> approx;
            VORTEX_CHECK(idx.search(q, k, approx, sp, &trace).ok());
            VORTEX_CHECK(trace.lists_probed == nprobes[pi]);
            VORTEX_CHECK(trace.total_lists == num_lists);
            VORTEX_CHECK(trace.total_indexed_vectors == num_vectors);
            avg_recall[pi] += compute_recall_at_k(truth, approx);
            avg_pruned[pi] += trace.pruned_fraction;
        }

        // Two-stage exact re-ranking at nprobe = 3 (still pruning >90% of candidate space!)
        IvfPqSearchParams sp3{};
        sp3.nprobe = 3;
        std::vector<VectorSearchResult> reranked;
        std::vector<VectorSearchResult> mmap_reranked;
        VORTEX_CHECK(idx.search_and_rerank(q, k, 5, exact_table, reranked, sp3).ok());
        VORTEX_CHECK(idx.search_and_rerank(q, k, 5, mmap_table, mmap_reranked, sp3).ok());
        VORTEX_CHECK(reranked.size() == k);
        VORTEX_CHECK(mmap_reranked.size() == k);
        for (size_t i = 0; i < k; ++i) {
            VORTEX_CHECK(reranked[i].id == mmap_reranked[i].id);
            VORTEX_CHECK(approx_eq(reranked[i].distance, mmap_reranked[i].distance, 1e-5f, 1e-5f));
        }
        avg_rerank_recall_np3 += compute_recall_at_k(truth, reranked);
        avg_mmap_rerank_recall_np3 += compute_recall_at_k(truth, mmap_reranked);
    }

    for (size_t pi = 0; pi < 3; ++pi) {
        avg_recall[pi] /= static_cast<double>(num_queries);
        avg_pruned[pi] /= static_cast<double>(num_queries);
    }
    avg_rerank_recall_np3 /= static_cast<double>(num_queries);
    avg_mmap_rerank_recall_np3 /= static_cast<double>(num_queries);

    // Core Day 18 requirement: coarse quantizer prunes 90%+ of candidate space with high recall!
    VORTEX_CHECK(avg_pruned[1] >= 0.90);
    VORTEX_CHECK(avg_recall[0] <= avg_recall[1] + 0.02);
    VORTEX_CHECK(avg_recall[1] <= avg_recall[2] + 0.02);
    VORTEX_CHECK(avg_recall[1] >= 0.70);
    VORTEX_CHECK(avg_rerank_recall_np3 >= 0.85);
    VORTEX_CHECK(avg_mmap_rerank_recall_np3 >= 0.85);

    std::cout << "  [PASS] test_ivf_pq_90_percent_pruning_and_recall_tradeoff ("
              << "nprobe=3 pruned=" << std::fixed << std::setprecision(1) << (avg_pruned[1] * 100.0) << "%"
              << ", Recall@10: np1=" << std::setprecision(3) << avg_recall[0]
              << ", np3=" << avg_recall[1]
              << ", np3+rerank=" << avg_rerank_recall_np3
              << ", np8=" << avg_recall[2] << ")" << std::endl;
}

// ============================================================================
// Test 4: O(1) Swap-and-Pop Removal, Cross-Cell Update & List Integrity
// ============================================================================
void test_ivf_pq_mutations_remove_update_and_reconstruct() {
    using namespace vortex;

    constexpr uint32_t dims = 16;
    VectorTable tbl;
    build_clustered_table(dims, 160, 8, 1809, tbl, 0.15f);

    IvfPqConfig cfg{};
    cfg.dimensions = dims;
    cfg.num_lists = 8;
    cfg.num_subspaces = 4;
    cfg.bits_per_code = 8;
    cfg.metric = MetricType::L2Distance;
    cfg.by_residual = true;
    cfg.default_nprobe = 8;
    cfg.seed = 1810;

    IvfPqIndex idx;
    VORTEX_CHECK(IvfPqIndex::build_from(tbl, cfg, idx).ok());
    VORTEX_CHECK(idx.count() == 160);

    // Remove 50 vectors (hitting front, middle, and tail of inverted lists)
    std::unordered_set<VectorId> removed;
    for (size_t i = 0; i < 160; i += 3) {
        const VectorId id = tbl.id_at(i);
        VORTEX_CHECK(idx.remove(id).ok());
        VORTEX_CHECK(!idx.contains(id));
        removed.insert(id);
    }
    VORTEX_CHECK(idx.count() == 160 - removed.size());

    // Sum of all inverted list sizes must equal count()
    size_t sum_sizes = 0;
    for (uint32_t l = 0; l < cfg.num_lists; ++l) {
        sum_sizes += idx.list_size(l);
        for (VectorId id : idx.list_ids(l)) {
            VORTEX_CHECK(removed.find(id) == removed.end());
            uint32_t mapped_l = 999999;
            VORTEX_CHECK(idx.find_list(id, mapped_l).ok());
            VORTEX_CHECK(mapped_l == l);
        }
    }
    VORTEX_CHECK(sum_sizes == idx.count());

    // Removed vectors never appear in search results
    std::vector<VectorSearchResult> res;
    VORTEX_CHECK(idx.search(tbl.get_by_slot(0), 20, res).ok());
    for (const auto& r : res) {
        VORTEX_CHECK(removed.find(r.id) == removed.end());
    }

    // Update a surviving vector to match a distant coarse centroid (forcing cross-cell move)
    const VectorId target_id = tbl.id_at(1); // survived since 1 % 3 != 0
    uint32_t old_list = 0;
    VORTEX_CHECK(idx.find_list(target_id, old_list).ok());
    const uint32_t dest_list = (old_list + 1) % cfg.num_lists;
    const std::span<const float> dest_centroid = idx.coarse_quantizer().centroid(dest_list);
    VORTEX_CHECK(idx.update(target_id, VectorSpan(dest_centroid), 999999ull).ok());

    uint32_t new_list = 0;
    Timestamp new_ts = 0;
    VORTEX_CHECK(idx.find_list(target_id, new_list).ok());
    VORTEX_CHECK(idx.timestamp_by_id(target_id, new_ts).ok());
    VORTEX_CHECK(new_list == dest_list);
    VORTEX_CHECK(new_ts == 999999ull);
    VORTEX_CHECK(idx.count() == 160 - removed.size());

    // Querying with dest_centroid must find target_id near the very top
    VORTEX_CHECK(idx.search(VectorSpan(dest_centroid), 5, res).ok());
    bool found_updated = false;
    for (const auto& r : res) {
        if (r.id == target_id) {
            found_updated = true;
            VORTEX_CHECK(r.slot == static_cast<size_t>(dest_list));
            break;
        }
    }
    VORTEX_CHECK(found_updated);

    // clear_vectors() retains trained codebooks so new vectors can be added immediately
    idx.clear_vectors();
    VORTEX_CHECK(idx.empty());
    VORTEX_CHECK(idx.is_trained());
    VORTEX_CHECK(idx.add(777, tbl.get_by_slot(2), 42).ok());
    VORTEX_CHECK(idx.count() == 1);

    std::cout << "  [PASS] test_ivf_pq_mutations_remove_update_and_reconstruct" << std::endl;
}

// ============================================================================
// Test 5: Atomic Binary Persistence (.vtxivfpq) & CRC32-C Corruption Checks
// ============================================================================
void test_ivf_pq_binary_persistence_and_corruption_detection() {
    using namespace vortex;

    const auto dir = fresh_test_dir("persistence");
    constexpr uint32_t dims = 32;
    VectorTable tbl;
    build_clustered_table(dims, 300, 10, 1811, tbl, 0.2f);

    for (uint32_t bits : {8u, 4u}) {
        IvfPqConfig cfg{};
        cfg.dimensions = dims;
        cfg.num_lists = 10;
        cfg.num_subspaces = 8;
        cfg.bits_per_code = bits;
        cfg.metric = (bits == 8u) ? MetricType::L2Distance : MetricType::CosineSimilarity;
        cfg.by_residual = (bits == 8u);
        cfg.default_nprobe = 4;
        cfg.seed = 1812 + bits;

        IvfPqIndex orig;
        VORTEX_CHECK(IvfPqIndex::build_from(tbl, cfg, orig).ok());

        const auto file_path = dir / ("index_" + std::to_string(bits) + "bit.vtxivfpq");
        VORTEX_CHECK(orig.save(file_path).ok());

        IvfPqIndex loaded;
        VORTEX_CHECK(IvfPqIndex::load(file_path, loaded, true).ok());
        VORTEX_CHECK(loaded.is_trained());
        VORTEX_CHECK(loaded.count() == orig.count());
        VORTEX_CHECK(loaded.dimensions() == orig.dimensions());
        VORTEX_CHECK(loaded.num_lists() == orig.num_lists());
        VORTEX_CHECK(loaded.config().by_residual == orig.config().by_residual);
        VORTEX_CHECK(loaded.config().bits_per_code == orig.config().bits_per_code);

        // Bit-identical search results before and after persistence
        const VectorSpan q = tbl.get_by_slot(25);
        std::vector<VectorSearchResult> r_orig;
        std::vector<VectorSearchResult> r_loaded;
        VORTEX_CHECK(orig.search(q, 10, r_orig).ok());
        VORTEX_CHECK(loaded.search(q, 10, r_loaded).ok());
        VORTEX_CHECK(r_orig.size() == r_loaded.size());
        for (size_t i = 0; i < r_orig.size(); ++i) {
            VORTEX_CHECK(r_orig[i].id == r_loaded[i].id);
            VORTEX_CHECK(r_orig[i].slot == r_loaded[i].slot);
            VORTEX_CHECK(r_orig[i].distance == r_loaded[i].distance);
        }

        // Identical reconstruction & timestamps
        std::vector<float> v1(dims), v2(dims);
        const VectorId sample_id = tbl.id_at(42);
        VORTEX_CHECK(orig.reconstruct_by_id(sample_id, v1).ok());
        VORTEX_CHECK(loaded.reconstruct_by_id(sample_id, v2).ok());
        for (uint32_t d = 0; d < dims; ++d) {
            VORTEX_CHECK(v1[d] == v2[d]);
        }
        Timestamp ts1 = 0, ts2 = 0;
        VORTEX_CHECK(orig.timestamp_by_id(sample_id, ts1).ok());
        VORTEX_CHECK(loaded.timestamp_by_id(sample_id, ts2).ok());
        VORTEX_CHECK(ts1 == ts2);

        // Corrupt bytes across header, middle payload, and CRC trailer -> must fail
        const auto file_sz = static_cast<size_t>(std::filesystem::file_size(file_path));
        const size_t offsets[] = {0, 20, file_sz / 2, file_sz - 1};
        for (size_t off : offsets) {
            const auto corrupt_path = dir / ("corrupt_" + std::to_string(bits) + "_" + std::to_string(off) + ".vtxivfpq");
            std::filesystem::copy_file(file_path, corrupt_path, std::filesystem::copy_options::overwrite_existing);
            flip_byte_in_file(corrupt_path, off);
            IvfPqIndex bad;
            VORTEX_CHECK(IvfPqIndex::load(corrupt_path, bad, true).code() == StatusCode::Corruption);
        }

        // Truncated file -> Corruption
        const auto trunc_path = dir / ("trunc_" + std::to_string(bits) + ".vtxivfpq");
        {
            std::ofstream ofs(trunc_path, std::ios::binary | std::ios::trunc);
            ofs << "VTXIVFPQ_TRUNC";
        }
        IvfPqIndex bad_trunc;
        VORTEX_CHECK(IvfPqIndex::load(trunc_path, bad_trunc, true).code() == StatusCode::Corruption);
    }

    std::cout << "  [PASS] test_ivf_pq_binary_persistence_and_corruption_detection" << std::endl;
}

// ============================================================================
// Test 6: Error Handling, FP16 Input Interop & Edge Cases
// ============================================================================
void test_ivf_pq_error_handling_and_edge_cases() {
    using namespace vortex;

    IvfPqIndex idx;
    IvfPqConfig bad{};
    bad.dimensions = 0;
    VORTEX_CHECK(IvfPqIndex::create(bad, idx).code() == StatusCode::InvalidArgument);

    bad.dimensions = 15;
    bad.num_subspaces = 4; // 15 % 4 != 0
    VORTEX_CHECK(IvfPqIndex::create(bad, idx).code() == StatusCode::InvalidArgument);

    bad.dimensions = 16;
    bad.num_lists = 0;
    VORTEX_CHECK(IvfPqIndex::create(bad, idx).code() == StatusCode::InvalidArgument);

    bad.num_lists = 4;
    bad.bits_per_code = 6;
    VORTEX_CHECK(IvfPqIndex::create(bad, idx).code() == StatusCode::InvalidArgument);

    bad.bits_per_code = 8;
    bad.default_nprobe = 0;
    VORTEX_CHECK(IvfPqIndex::create(bad, idx).code() == StatusCode::InvalidArgument);

    // Valid config, untrained operations rejected
    IvfPqConfig cfg{};
    cfg.dimensions = 16;
    cfg.num_lists = 4;
    cfg.num_subspaces = 4;
    cfg.bits_per_code = 8;
    cfg.default_nprobe = 2;
    VORTEX_CHECK(IvfPqIndex::create(cfg, idx).ok());

    std::vector<float> v(16, 1.0f);
    std::vector<VectorSearchResult> res;
    VORTEX_CHECK(idx.add(1, VectorSpan(v.data(), 16)).code() == StatusCode::InvalidArgument);
    VORTEX_CHECK(idx.search(VectorSpan(v.data(), 16), 5, res).code() == StatusCode::InvalidArgument);
    const auto tmp_dir = fresh_test_dir("errors");
    VORTEX_CHECK(idx.save(tmp_dir / "untrained.vtxivfpq").code() == StatusCode::InvalidArgument);

    // FP16 VectorTable training, indexing, and FP16 querying work seamlessly
    VectorTable fp16_tbl;
    build_clustered_table(16, 80, 4, 1813, fp16_tbl, 0.2f, false, VectorPrecision::FP16);
    VORTEX_CHECK(idx.train(fp16_tbl).ok());

    // Empty search returns OK + empty results
    VORTEX_CHECK(idx.search(fp16_tbl.get_by_slot(0), 5, res).ok());
    VORTEX_CHECK(res.empty());

    VORTEX_CHECK(idx.add_batch(fp16_tbl).ok());
    VORTEX_CHECK(idx.count() == 80);

    // Duplicate ID -> AlreadyExists
    VORTEX_CHECK(idx.add(fp16_tbl.id_at(0), fp16_tbl.get_by_slot(0)).code() == StatusCode::AlreadyExists);

    // NaN query/add rejected
    std::vector<float> nan_v(16, 1.0f);
    nan_v[3] = std::numeric_limits<float>::quiet_NaN();
    VORTEX_CHECK(idx.add(999999, VectorSpan(nan_v.data(), 16)).code() == StatusCode::InvalidArgument);
    VORTEX_CHECK(idx.search(VectorSpan(nan_v.data(), 16), 5, res).code() == StatusCode::InvalidArgument);

    // k == 0 returns OK + empty; nprobe > num_lists clamps safely
    VORTEX_CHECK(idx.search(fp16_tbl.get_by_slot(0), 0, res).ok());
    VORTEX_CHECK(res.empty());
    IvfPqSearchParams big_probe{};
    big_probe.nprobe = 999;
    IvfPqSearchTrace trace{};
    VORTEX_CHECK(idx.search(fp16_tbl.get_by_slot(0), 5, res, big_probe, &trace).ok());
    VORTEX_CHECK(trace.lists_probed == cfg.num_lists);
    VORTEX_CHECK(res.size() == 5);

    // Zero vector Cosine query returns distance 1.0f cleanly without NaN
    std::vector<float> zero_v(16, 0.0f);
    IvfPqSearchParams cos_sp{};
    cos_sp.override_metric = true;
    cos_sp.metric = MetricType::CosineSimilarity;
    VORTEX_CHECK(idx.search(VectorSpan(zero_v.data(), 16), 5, res, cos_sp).ok());
    for (const auto& r : res) {
        VORTEX_CHECK(approx_eq(r.distance, 1.0f, 1e-5f, 1e-5f));
    }

    // Missing IDs & missing file return NotFound
    VORTEX_CHECK(idx.remove(88888888ull).code() == StatusCode::NotFound);
    VORTEX_CHECK(idx.update(88888888ull, VectorSpan(v.data(), 16)).code() == StatusCode::NotFound);
    IvfPqIndex missing_idx;
    VORTEX_CHECK(IvfPqIndex::load(tmp_dir / "does_not_exist.vtxivfpq", missing_idx).code()
                 == StatusCode::NotFound);

    std::cout << "  [PASS] test_ivf_pq_error_handling_and_edge_cases" << std::endl;
}

// ============================================================================
// Test 7: Throughput, Compression Ratio & Pruning Summary Benchmark
// ============================================================================
void test_ivf_pq_throughput_pruning_and_compression_summary() {
    using namespace vortex;

    constexpr uint32_t dims = 128;
    constexpr size_t n = 1600;
    constexpr uint32_t nlist = 64;
    constexpr size_t k = 10;

    VectorTable exact;
    build_clustered_table(dims, n, nlist, 1814, exact, 0.22f);

    IvfPqConfig cfg{};
    cfg.dimensions = dims;
    cfg.num_lists = nlist;
    cfg.num_subspaces = 16; // 16 bytes vs 512 bytes = 32x code compression
    cfg.bits_per_code = 8;
    cfg.metric = MetricType::L2Distance;
    cfg.by_residual = true;
    cfg.default_nprobe = 3; // 3 / 64 = 4.69% lists probed => ~95% candidate space pruned
    cfg.coarse_kmeans_iterations = 12;
    cfg.pq_kmeans_iterations = 8;
    cfg.seed = 1815;

    IvfPqIndex idx;
    IvfPqTrainingStats train_st{};
    VORTEX_CHECK(IvfPqIndex::build_from(exact, cfg, idx, &train_st).ok());

    const IvfPqStats st = idx.stats();
    VORTEX_CHECK(st.vector_count == n);
    VORTEX_CHECK(std::abs(st.compression_ratio - 32.0) < 1e-9);

    constexpr size_t num_queries = 25;
    std::vector<std::vector<VectorSearchResult>> truths(num_queries);
    std::vector<VectorSearchResult> approx;

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t qi = 0; qi < num_queries; ++qi) {
        const VectorSpan q = exact.get_by_slot((qi * 61) % n);
        VORTEX_CHECK(exact_knn_search(exact, q, k, MetricType::L2Distance, truths[qi]).ok());
    }
    const auto t1 = std::chrono::steady_clock::now();

    double pruned_sum = 0.0;
    double recall_sum = 0.0;
    for (size_t qi = 0; qi < num_queries; ++qi) {
        const VectorSpan q = exact.get_by_slot((qi * 61) % n);
        IvfPqSearchTrace trace{};
        VORTEX_CHECK(idx.search(q, k, approx, {}, &trace).ok());
        pruned_sum += trace.pruned_fraction;
        recall_sum += compute_recall_at_k(truths[qi], approx);
    }
    const auto t2 = std::chrono::steady_clock::now();

    const double exact_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(num_queries);
    const double ivf_ms =
        std::chrono::duration<double, std::milli>(t2 - t1).count() / static_cast<double>(num_queries);
    const double avg_pruned = pruned_sum / static_cast<double>(num_queries);
    const double avg_recall = recall_sum / static_cast<double>(num_queries);

    VORTEX_CHECK(avg_pruned >= 0.90);

    std::cout << "  [PASS] test_ivf_pq_throughput_pruning_and_compression_summary ("
              << "ISA=" << simd_backend_name(active_simd_backend())
              << ", ratio=" << std::fixed << std::setprecision(1) << st.compression_ratio << "x"
              << ", pruned=" << (avg_pruned * 100.0) << "%"
              << ", recall@10=" << std::setprecision(2) << avg_recall
              << ", exact=" << std::setprecision(3) << exact_ms << " ms"
              << ", ivf_pq=" << ivf_ms << " ms"
              << ", train=" << std::setprecision(1) << train_st.total_training_time_ms << " ms)"
              << std::endl;
}

} // namespace

int main() {
    std::cout << "=======================================================" << std::endl;
    std::cout << " VortexDB Day 18: Inverted File Index (IVF-PQ) Tests   " << std::endl;
    std::cout << "=======================================================" << std::endl;

    test_coarse_quantizer_voronoi_clustering_and_pruning();
    test_ivf_pq_adc_oracle_all_metrics_and_modes();
    test_ivf_pq_90_percent_pruning_and_recall_tradeoff();
    test_ivf_pq_mutations_remove_update_and_reconstruct();
    test_ivf_pq_binary_persistence_and_corruption_detection();
    test_ivf_pq_error_handling_and_edge_cases();
    test_ivf_pq_throughput_pruning_and_compression_summary();

    std::cout << "-------------------------------------------------------" << std::endl;
    std::cout << "[SUCCESS] All Day 18 IVF-PQ tests PASSED!" << std::endl;
    std::cout << "=======================================================" << std::endl;
    return 0;
}
