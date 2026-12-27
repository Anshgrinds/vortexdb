#include "vortex/benchmark.hpp"
#include "vortex/vortex.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage() {
    std::cout
        << "VortexDB Multi-Threaded Benchmark & Flamegraph Stress Harness v" << vortex::VORTEX_VERSION << "\n\n"
        << "Usage: vortex-bench [options]\n\n"
        << "Options:\n"
        << "  --full                    Run 1,000,000 writes/sec full benchmark preset\n"
        << "  --quick                   Run fast CI / developer smoke preset (default)\n"
        << "  --suite <name>            all | memtable | write | query | gorilla | vector | mixed\n"
        << "  --threads <N>             Worker thread count (0 = hardware_concurrency)\n"
        << "  --writes <N>              Total writes for sharded memtable benchmark\n"
        << "  --db-writes <N>           Total writes for VortexDB MVCC batched benchmark\n"
        << "  --batch-size <N>          Batch size per commit (default: 200 quick / 500 full)\n"
        << "  --disk <dir>              Run VortexDB write benchmark against WAL-backed disk dir\n"
        << "  --sync-wal                Enable hardware WAL fsync on disk commits\n"
        << "  --json <path>             Write structured JSON benchmark report to file\n"
        << "  --flamegraph <path>       Write Brendan Gregg folded stack profile (.folded)\n"
        << "  --flamegraph-svg <path>   Write standalone SVG flamegraph visualization (.svg)\n"
        << "  -h, --help                Show this help message\n";
}

bool parse_size(const char* arg, size_t& out) {
    if (arg == nullptr || arg[0] == '\0') {
        return false;
    }
    char* end = nullptr;
    unsigned long long val = std::strtoull(arg, &end, 10);
    if (end == arg || *end != '\0') {
        return false;
    }
    out = static_cast<size_t>(val);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    vortex::BenchmarkConfig cfg = vortex::BenchmarkConfig::quick_preset();
    std::string suite_name = "all";
    std::filesystem::path json_path;
    std::filesystem::path folded_path;
    std::filesystem::path svg_path;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else if (arg == "--full") {
            cfg = vortex::BenchmarkConfig::full_million_preset();
        } else if (arg == "--quick") {
            cfg = vortex::BenchmarkConfig::quick_preset();
        } else if (arg == "--sync-wal") {
            cfg.sync_wal = true;
        } else if (arg == "--suite" && i + 1 < argc) {
            suite_name = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            if (!parse_size(argv[++i], cfg.threads)) {
                std::cerr << "Invalid --threads value\n";
                return 2;
            }
        } else if (arg == "--writes" && i + 1 < argc) {
            if (!parse_size(argv[++i], cfg.sharded_total_writes)) {
                std::cerr << "Invalid --writes value\n";
                return 2;
            }
        } else if (arg == "--db-writes" && i + 1 < argc) {
            if (!parse_size(argv[++i], cfg.vortexdb_total_writes)) {
                std::cerr << "Invalid --db-writes value\n";
                return 2;
            }
        } else if (arg == "--batch-size" && i + 1 < argc) {
            if (!parse_size(argv[++i], cfg.batch_size)) {
                std::cerr << "Invalid --batch-size value\n";
                return 2;
            }
        } else if (arg == "--disk" && i + 1 < argc) {
            cfg.persistent_disk = true;
            cfg.work_dir = argv[++i];
        } else if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg == "--flamegraph" && i + 1 < argc) {
            folded_path = argv[++i];
        } else if (arg == "--flamegraph-svg" && i + 1 < argc) {
            svg_path = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage();
            return 2;
        }
    }

    vortex::BenchmarkSuite suite(cfg);
    vortex::FlamegraphProfiler profiler;
    vortex::BenchmarkSuiteReport report{};
    const auto t0 = std::chrono::steady_clock::now();

    if (suite_name == "all") {
        auto r = suite.run_all();
        if (!r.ok()) {
            std::cerr << "[ERROR] Benchmark suite failed: " << r.status().to_string() << "\n";
            return 1;
        }
        report = std::move(r).value();
    } else if (suite_name == "memtable") {
        auto r = suite.run_sharded_memtable_write_stress(&profiler);
        if (!r.ok()) {
            std::cerr << "[ERROR] " << r.status().to_string() << "\n";
            return 1;
        }
        report.results.push_back(std::move(r).value());
    } else if (suite_name == "write") {
        auto r = suite.run_vortexdb_batched_write_benchmark(&profiler);
        if (!r.ok()) {
            std::cerr << "[ERROR] " << r.status().to_string() << "\n";
            return 1;
        }
        report.results.push_back(std::move(r).value());
    } else if (suite_name == "query") {
        auto r = suite.run_query_and_scan_latency_benchmark(&profiler);
        if (!r.ok()) {
            std::cerr << "[ERROR] " << r.status().to_string() << "\n";
            return 1;
        }
        report.results = std::move(r).value();
    } else if (suite_name == "gorilla") {
        auto r = suite.run_gorilla_compression_benchmark(&profiler);
        if (!r.ok()) {
            std::cerr << "[ERROR] " << r.status().to_string() << "\n";
            return 1;
        }
        report.results.push_back(std::move(r).value());
    } else if (suite_name == "vector") {
        auto r = suite.run_hybrid_vector_search_benchmark(&profiler);
        if (!r.ok()) {
            std::cerr << "[ERROR] " << r.status().to_string() << "\n";
            return 1;
        }
        report.results.push_back(std::move(r).value());
    } else if (suite_name == "mixed") {
        auto r = suite.run_mixed_rw_mvcc_stress(&profiler);
        if (!r.ok()) {
            std::cerr << "[ERROR] " << r.status().to_string() << "\n";
            return 1;
        }
        report.results.push_back(std::move(r).value());
    } else {
        std::cerr << "Unknown suite: " << suite_name << "\n";
        return 2;
    }

    if (suite_name != "all") {
        report.total_elapsed_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        report.folded_profile = profiler.export_folded();
        for (const auto& r : report.results) {
            report.total_operations += r.operations;
            if (r.category == "Write Throughput") {
                report.peak_write_ops_per_sec = std::max(
                    report.peak_write_ops_per_sec, static_cast<uint64_t>(r.ops_per_sec));
            }
        }
    }

    std::cout << vortex::format_benchmark_table(report);

    if (!json_path.empty()) {
        std::ofstream jf(json_path, std::ios::binary | std::ios::trunc);
        if (!jf) {
            std::cerr << "[ERROR] Failed to write JSON report to " << json_path << "\n";
            return 1;
        }
        jf << vortex::format_benchmark_json(report);
        std::cout << "[INFO] Wrote JSON benchmark report: " << json_path.string() << "\n";
    }

    if (!folded_path.empty()) {
        std::ofstream ff(folded_path, std::ios::binary | std::ios::trunc);
        if (!ff) {
            std::cerr << "[ERROR] Failed to write folded stack profile to " << folded_path << "\n";
            return 1;
        }
        ff << report.folded_profile;
        std::cout << "[INFO] Wrote folded flamegraph profile: " << folded_path.string() << "\n";
    }

    if (!svg_path.empty()) {
        vortex::FlamegraphProfiler svg_builder;
        std::istringstream iss(report.folded_profile);
        std::string line;
        while (std::getline(iss, line)) {
            const size_t sp = line.rfind(' ');
            if (sp != std::string::npos && sp + 1 < line.size()) {
                const uint64_t us = std::strtoull(line.substr(sp + 1).c_str(), nullptr, 10);
                svg_builder.record_sample(line.substr(0, sp), us);
            }
        }
        vortex::Status st = svg_builder.write_svg_file(svg_path, "VortexDB Benchmark Flamegraph");
        if (!st.ok()) {
            std::cerr << "[ERROR] " << st.to_string() << "\n";
            return 1;
        }
        std::cout << "[INFO] Wrote SVG flamegraph: " << svg_path.string() << "\n";
    }

    return 0;
}
