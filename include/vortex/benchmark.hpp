#pragma once

#include "client.hpp"
#include "gorilla_timestamp.hpp"
#include "gorilla_value.hpp"
#include "memtable.hpp"
#include "types.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace vortex {

// ============================================================================
// Day 28: 1,000,000 Writes/Sec Benchmark Suite, Flamegraph Profiler & Stress
// ============================================================================

/**
 * @brief Summary statistics computed from a LatencyHistogram (microseconds).
 */
struct LatencySummary {
    uint64_t sample_count{0};
    double min_us{0.0};
    double mean_us{0.0};
    double stddev_us{0.0};
    double p50_us{0.0};
    double p95_us{0.0};
    double p99_us{0.0};
    double p999_us{0.0};
    double max_us{0.0};
};

/**
 * @brief Thread-local, mergeable high-resolution latency collector.
 *
 * Designed so multi-threaded benchmark workers record nanosecond samples into
 * thread-private vectors with zero lock contention, then merge once at the end
 * to compute exact p50 / p95 / p99 / p99.9 quantiles.
 */
class LatencyHistogram {
public:
    explicit LatencyHistogram(size_t reserve_samples = 0);

    void record_ns(uint64_t duration_ns);
    void record_us(double duration_us);
    void merge(const LatencyHistogram& other);
    void clear();

    [[nodiscard]] size_t count() const noexcept { return samples_ns_.size(); }
    [[nodiscard]] bool empty() const noexcept { return samples_ns_.empty(); }
    [[nodiscard]] LatencySummary summarize() const;

private:
    std::vector<uint64_t> samples_ns_;
};

// ============================================================================
// Zero-Dependency Hierarchical Flamegraph Profiler
// ============================================================================

/**
 * @brief Thread-safe hierarchical call-stack profiler producing Brendan Gregg
 *        folded stacks (.folded) and self-contained interactive SVG flamegraphs.
 */
class FlamegraphProfiler {
public:
    FlamegraphProfiler() = default;

    void reset();
    void record_sample(std::string_view folded_stack, uint64_t duration_us);

    [[nodiscard]] uint64_t total_duration_us() const;
    [[nodiscard]] size_t stack_count() const;

    /**
     * @brief Export folded stack lines (`frame1;frame2;frame3 <microseconds>`).
     */
    [[nodiscard]] std::string export_folded() const;

    /**
     * @brief Render a standalone SVG flamegraph with zero external tooling.
     */
    [[nodiscard]] std::string export_svg(std::string_view title = "VortexDB CPU Profile",
                                         int width_px = 1200) const;

    [[nodiscard]] Status write_folded_file(const std::filesystem::path& path) const;
    [[nodiscard]] Status write_svg_file(const std::filesystem::path& path,
                                        std::string_view title = "VortexDB CPU Profile",
                                        int width_px = 1200) const;

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, uint64_t> stacks_us_;
};

/**
 * @brief RAII scope timer that pushes/pops a frame on the thread-local stack
 *        and records inclusive microseconds into a FlamegraphProfiler.
 */
class ScopedProfileFrame {
public:
    ScopedProfileFrame(FlamegraphProfiler* profiler, std::string_view frame_name) noexcept;
    ~ScopedProfileFrame();

    ScopedProfileFrame(const ScopedProfileFrame&) = delete;
    ScopedProfileFrame& operator=(const ScopedProfileFrame&) = delete;

private:
    FlamegraphProfiler* profiler_{nullptr};
    size_t stack_depth_before_{0};
    std::chrono::steady_clock::time_point start_{};
};

// ============================================================================
// Benchmark Configuration & Result Structures
// ============================================================================

struct BenchmarkConfig {
    size_t threads{4};
    size_t sharded_total_writes{1000000};
    size_t vortexdb_total_writes{200000};
    size_t batch_size{250};
    size_t point_queries{50000};
    size_t range_scans{2000};
    size_t gorilla_points{200000};
    size_t vector_count{2000};
    size_t vector_queries{500};
    uint32_t vector_dimensions{64};
    size_t mixed_ops_per_thread{2000};
    bool persistent_disk{false};
    bool sync_wal{false};
    std::filesystem::path work_dir{};
    uint64_t seed{0x56545842454E4348ULL};

    [[nodiscard]] static BenchmarkConfig quick_preset() noexcept;
    [[nodiscard]] static BenchmarkConfig full_million_preset() noexcept;
};

struct BenchmarkResult {
    std::string name;
    std::string category;
    size_t threads{1};
    uint64_t operations{0};
    uint64_t bytes_processed{0};
    double elapsed_sec{0.0};
    double ops_per_sec{0.0};
    double mb_per_sec{0.0};
    double compression_ratio{1.0};
    LatencySummary latency{};
    std::string notes;
};

struct BenchmarkSuiteReport {
    std::vector<BenchmarkResult> results;
    double total_elapsed_sec{0.0};
    uint64_t peak_write_ops_per_sec{0};
    uint64_t total_operations{0};
    std::string folded_profile;
};

// ============================================================================
// Multi-Threaded Stress & Benchmark Harness
// ============================================================================

class BenchmarkSuite {
public:
    explicit BenchmarkSuite(BenchmarkConfig config = BenchmarkConfig::quick_preset());

    /**
     * @brief Multi-threaded sharded SkipList + Arena write harness targeting
     *        >= 1,000,000 writes/sec sustained in Release builds.
     */
    [[nodiscard]] Result<BenchmarkResult> run_sharded_memtable_write_stress(
        FlamegraphProfiler* profiler = nullptr) const;

    /**
     * @brief Multi-threaded end-to-end VortexDB batched WriteBatch / telemetry
     *        ingest benchmark measuring sustained throughput and batch latency.
     */
    [[nodiscard]] Result<BenchmarkResult> run_vortexdb_batched_write_benchmark(
        FlamegraphProfiler* profiler = nullptr) const;

    /**
     * @brief Multi-threaded concurrent point-query (`get_f64`) and range-scan
     *        latency benchmark reporting exact p50 / p95 / p99 / p99.9 quantiles.
     */
    [[nodiscard]] Result<std::vector<BenchmarkResult>> run_query_and_scan_latency_benchmark(
        FlamegraphProfiler* profiler = nullptr) const;

    /**
     * @brief Gorilla delta-of-deltas timestamp + IEEE-754 XOR float64 compression
     *        & decompression throughput benchmark.
     */
    [[nodiscard]] Result<BenchmarkResult> run_gorilla_compression_benchmark(
        FlamegraphProfiler* profiler = nullptr) const;

    /**
     * @brief Multi-threaded HNSW + temporal-window HybridQueryPlanner benchmark.
     */
    [[nodiscard]] Result<BenchmarkResult> run_hybrid_vector_search_benchmark(
        FlamegraphProfiler* profiler = nullptr) const;

    /**
     * @brief Concurrent writers + readers + MVCC transactions + pinned snapshots
     *        stress harness designed for ASan/UBSan/LSan/Valgrind verification.
     */
    [[nodiscard]] Result<BenchmarkResult> run_mixed_rw_mvcc_stress(
        FlamegraphProfiler* profiler = nullptr) const;

    /**
     * @brief Execute all benchmark suites and collect unified profile & metrics.
     */
    [[nodiscard]] Result<BenchmarkSuiteReport> run_all() const;

    [[nodiscard]] const BenchmarkConfig& config() const noexcept { return config_; }

private:
    BenchmarkConfig config_;
};

// ============================================================================
// Report Formatters
// ============================================================================

[[nodiscard]] std::string format_benchmark_table(const BenchmarkSuiteReport& report);
[[nodiscard]] std::string format_benchmark_json(const BenchmarkSuiteReport& report);

} // namespace vortex
