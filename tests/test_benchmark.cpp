#include "vortex/benchmark.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " assertion failed: "    \
                      << #cond << "\n";                                                       \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

using namespace vortex;

// ============================================================================
// Test 1: LatencyHistogram Exact Percentiles & Lock-Free Thread Merging
// ============================================================================
static void test_latency_histogram_exact_percentiles_and_thread_merge() {
    LatencyHistogram h1(50);
    LatencyHistogram h2(50);

    // Record 1..100 microseconds split across two worker histograms
    for (uint64_t i = 1; i <= 50; ++i) {
        h1.record_ns(i * 1000ULL);
    }
    for (uint64_t i = 51; i <= 100; ++i) {
        h2.record_us(static_cast<double>(i));
    }

    h1.merge(h2);
    CHECK(h1.count() == 100);

    const LatencySummary s = h1.summarize();
    CHECK(s.sample_count == 100);
    CHECK(std::fabs(s.min_us - 1.0) < 1e-6);
    CHECK(std::fabs(s.max_us - 100.0) < 1e-6);
    CHECK(std::fabs(s.mean_us - 50.5) < 1e-6);
    CHECK(s.p50_us >= 50.0 && s.p50_us <= 51.0);
    CHECK(s.p95_us >= 95.0 && s.p95_us <= 96.0);
    CHECK(s.p99_us >= 98.5 && s.p99_us <= 99.5);
    CHECK(s.p999_us >= 99.5 && s.p999_us <= 100.0);
    CHECK(s.stddev_us > 28.0 && s.stddev_us < 29.5);

    std::cout << "  [PASS] test_latency_histogram_exact_percentiles_and_thread_merge\n";
}

// ============================================================================
// Test 2: Scoped Flamegraph Profiler Folded & Self-Contained SVG Export
// ============================================================================
static void test_flamegraph_profiler_folded_and_svg_export() {
    FlamegraphProfiler profiler;
    {
        ScopedProfileFrame f1(&profiler, "vortex_bench");
        {
            ScopedProfileFrame f2(&profiler, "write_path");
            volatile uint64_t acc = 0;
            for (uint64_t i = 0; i < 10000; ++i) {
                acc += i;
            }
            (void)acc;
        }
        {
            ScopedProfileFrame f3(&profiler, "query_path");
            profiler.record_sample("vortex_bench;query_path;block_cache", 250);
        }
    }

    CHECK(profiler.stack_count() >= 3);
    CHECK(profiler.total_duration_us() >= 250);

    const std::string folded = profiler.export_folded();
    CHECK(folded.find("vortex_bench;write_path ") != std::string::npos);
    CHECK(folded.find("vortex_bench;query_path;block_cache 250") != std::string::npos);

    const std::string svg = profiler.export_svg("UnitTest Flamegraph", 960);
    CHECK(svg.find("<svg ") != std::string::npos);
    CHECK(svg.find("UnitTest Flamegraph") != std::string::npos);
    CHECK(svg.find("block_cache") != std::string::npos);
    CHECK(svg.find("</svg>") != std::string::npos);

    // Verify file output helpers
    const auto tmp_dir = std::filesystem::temp_directory_path() / "vortex_bench_profile_test";
    std::filesystem::create_directories(tmp_dir);
    const auto folded_file = tmp_dir / "test.folded";
    const auto svg_file = tmp_dir / "test.svg";
    CHECK(profiler.write_folded_file(folded_file).ok());
    CHECK(profiler.write_svg_file(svg_file, "File Test").ok());
    CHECK(std::filesystem::file_size(folded_file) > 20);
    CHECK(std::filesystem::file_size(svg_file) > 200);

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::cout << "  [PASS] test_flamegraph_profiler_folded_and_svg_export\n";
}

// ============================================================================
// Test 3: Multi-Threaded Sharded SkipList Write Stress
// ============================================================================
static void test_multithreaded_sharded_memtable_write_throughput() {
    BenchmarkConfig cfg = BenchmarkConfig::quick_preset();
    cfg.threads = 4;
    cfg.sharded_total_writes = 80000;
    cfg.batch_size = 200;

    BenchmarkSuite suite(cfg);
    FlamegraphProfiler profiler;
    auto res = suite.run_sharded_memtable_write_stress(&profiler);
    CHECK(res.ok());
    CHECK(res.value().operations == 80000);
    CHECK(res.value().ops_per_sec > 10000.0);
    CHECK(res.value().latency.sample_count > 0);
    CHECK(res.value().latency.p99_us >= res.value().latency.p50_us);
    CHECK(profiler.stack_count() >= 1);

    std::cout << "  [PASS] test_multithreaded_sharded_memtable_write_throughput ("
              << static_cast<uint64_t>(res.value().ops_per_sec) << " ops/sec)\n";
}

// ============================================================================
// Test 4: Multi-Threaded VortexDB Batched Writes + Query/Scan p50/p95/p99
// ============================================================================
static void test_multithreaded_vortexdb_batched_writes_and_query_latencies() {
    BenchmarkConfig cfg = BenchmarkConfig::quick_preset();
    cfg.threads = 4;
    cfg.vortexdb_total_writes = 20000;
    cfg.batch_size = 250;
    cfg.point_queries = 4000;
    cfg.range_scans = 200;

    BenchmarkSuite suite(cfg);
    auto w_res = suite.run_vortexdb_batched_write_benchmark();
    CHECK(w_res.ok());
    CHECK(w_res.value().operations == 20000);
    CHECK(w_res.value().ops_per_sec > 1000.0);
    CHECK(w_res.value().latency.p99_us >= w_res.value().latency.p50_us);

    auto q_res = suite.run_query_and_scan_latency_benchmark();
    CHECK(q_res.ok());
    CHECK(q_res.value().size() == 2);
    CHECK(q_res.value()[0].operations == 4000);
    CHECK(q_res.value()[0].latency.sample_count == 4000);
    CHECK(q_res.value()[0].latency.p95_us >= q_res.value()[0].latency.p50_us);
    CHECK(q_res.value()[0].latency.p99_us >= q_res.value()[0].latency.p95_us);
    CHECK(q_res.value()[1].operations == 200);
    CHECK(q_res.value()[1].latency.sample_count == 200);

    std::cout << "  [PASS] test_multithreaded_vortexdb_batched_writes_and_query_latencies\n";
}

// ============================================================================
// Test 5: Gorilla Compression & Hybrid HNSW Vector Search Benchmarks
// ============================================================================
static void test_gorilla_and_hybrid_vector_benchmark_runners() {
    BenchmarkConfig cfg = BenchmarkConfig::quick_preset();
    cfg.threads = 2;
    cfg.gorilla_points = 20000;
    cfg.vector_count = 300;
    cfg.vector_queries = 60;
    cfg.vector_dimensions = 16;

    BenchmarkSuite suite(cfg);
    auto g_res = suite.run_gorilla_compression_benchmark();
    CHECK(g_res.ok());
    CHECK(g_res.value().operations == 40000);
    CHECK(g_res.value().compression_ratio > 1.5);

    auto v_res = suite.run_hybrid_vector_search_benchmark();
    CHECK(v_res.ok());
    CHECK(v_res.value().operations == 60);
    CHECK(v_res.value().latency.sample_count == 60);

    std::cout << "  [PASS] test_gorilla_and_hybrid_vector_benchmark_runners (Gorilla "
              << g_res.value().compression_ratio << "x)\n";
}

// ============================================================================
// Test 6: Mixed Concurrent RW + ACID MVCC + Snapshots Stress (ASan/LSan Target)
// ============================================================================
static void test_mixed_rw_mvcc_stress_leak_and_race_safety() {
    BenchmarkConfig cfg = BenchmarkConfig::quick_preset();
    cfg.threads = 4;
    cfg.mixed_ops_per_thread = 400;

    BenchmarkSuite suite(cfg);
    auto m_res = suite.run_mixed_rw_mvcc_stress();
    CHECK(m_res.ok());
    CHECK(m_res.value().operations == 1600);
    CHECK(m_res.value().latency.sample_count == 1600);

    std::cout << "  [PASS] test_mixed_rw_mvcc_stress_leak_and_race_safety\n";
}

// ============================================================================
// Test 7: Full Suite Orchestration & Table / JSON Formatters
// ============================================================================
static void test_report_formatters_table_and_json() {
    BenchmarkConfig cfg = BenchmarkConfig::quick_preset();
    cfg.threads = 2;
    cfg.sharded_total_writes = 10000;
    cfg.vortexdb_total_writes = 4000;
    cfg.batch_size = 200;
    cfg.point_queries = 1000;
    cfg.range_scans = 50;
    cfg.gorilla_points = 5000;
    cfg.vector_count = 100;
    cfg.vector_queries = 20;
    cfg.vector_dimensions = 16;
    cfg.mixed_ops_per_thread = 150;

    BenchmarkSuite suite(cfg);
    auto rep = suite.run_all();
    CHECK(rep.ok());
    CHECK(rep.value().results.size() == 7);
    CHECK(rep.value().peak_write_ops_per_sec > 0);
    CHECK(!rep.value().folded_profile.empty());

    const std::string table = format_benchmark_table(rep.value());
    CHECK(table.find("Sharded SkipList Write Stress") != std::string::npos);
    CHECK(table.find("Peak Write Throughput") != std::string::npos);

    const std::string json = format_benchmark_json(rep.value());
    CHECK(json.find("\"peak_write_ops_per_sec\"") != std::string::npos);
    CHECK(json.find("\"p99\"") != std::string::npos);
    CHECK(json.find("\"Concurrent Hybrid HNSW Search (top-10)\"") != std::string::npos);

    std::cout << "  [PASS] test_report_formatters_table_and_json\n";
}

int main() {
    std::cout << "=== VortexDB Day 28: Benchmark Suite & Flamegraph Stress Tests ===\n";
    test_latency_histogram_exact_percentiles_and_thread_merge();
    test_flamegraph_profiler_folded_and_svg_export();
    test_multithreaded_sharded_memtable_write_throughput();
    test_multithreaded_vortexdb_batched_writes_and_query_latencies();
    test_gorilla_and_hybrid_vector_benchmark_runners();
    test_mixed_rw_mvcc_stress_leak_and_race_safety();
    test_report_formatters_table_and_json();
    std::cout << "[SUCCESS] All Day 28 Benchmark Suite tests PASSED.\n";
    return 0;
}
