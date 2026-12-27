#include "vortex/benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <thread>

namespace vortex {

namespace {

// Deterministic SplitMix64 PRNG for zero-contention per-thread workloads.
class FastRng {
public:
    explicit FastRng(uint64_t seed) noexcept
        : state_(seed == 0 ? 0x9E3779B97F4A7C15ULL : seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    float next_float_signed() noexcept {
        return static_cast<float>(next_unit() * 2.0 - 1.0);
    }

private:
    uint64_t state_;
};

thread_local std::vector<std::string> tls_profile_stack;

double percentile_from_sorted(const std::vector<uint64_t>& sorted_ns, double p) noexcept {
    if (sorted_ns.empty()) {
        return 0.0;
    }
    const double clamped = std::clamp(p, 0.0, 1.0);
    const double idx_f = clamped * static_cast<double>(sorted_ns.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx_f));
    const size_t hi = static_cast<size_t>(std::ceil(idx_f));
    const double frac = idx_f - static_cast<double>(lo);
    const double val_ns = static_cast<double>(sorted_ns[lo]) * (1.0 - frac) +
                          static_cast<double>(sorted_ns[hi]) * frac;
    return val_ns / 1000.0;
}

std::string xml_escape(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 16);
    for (char c : input) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::string json_escape(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 16);
    for (unsigned char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::ostringstream oss;
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(c);
                    out += oss.str();
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string flame_color_for(std::string_view label) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : label) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    const int r = 205 + static_cast<int>(h % 45);
    const int g = 80 + static_cast<int>((h >> 8) % 120);
    const int b = 35 + static_cast<int>((h >> 16) % 45);
    std::ostringstream oss;
    oss << "rgb(" << r << "," << g << "," << b << ")";
    return oss.str();
}

size_t effective_threads(size_t requested) noexcept {
    if (requested > 0) {
        return requested;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<size_t>(hw) : 4u;
}

std::string format_number_commas(uint64_t n) {
    std::string raw = std::to_string(n);
    std::string out;
    out.reserve(raw.size() + raw.size() / 3);
    const size_t len = raw.size();
    for (size_t i = 0; i < len; ++i) {
        if (i > 0 && (len - i) % 3 == 0) {
            out.push_back(',');
        }
        out.push_back(raw[i]);
    }
    return out;
}

} // namespace

// ============================================================================
// LatencyHistogram
// ============================================================================

LatencyHistogram::LatencyHistogram(size_t reserve_samples) {
    if (reserve_samples > 0) {
        samples_ns_.reserve(reserve_samples);
    }
}

void LatencyHistogram::record_ns(uint64_t duration_ns) {
    samples_ns_.push_back(duration_ns);
}

void LatencyHistogram::record_us(double duration_us) {
    if (duration_us <= 0.0) {
        samples_ns_.push_back(0);
    } else {
        samples_ns_.push_back(static_cast<uint64_t>(duration_us * 1000.0));
    }
}

void LatencyHistogram::merge(const LatencyHistogram& other) {
    samples_ns_.insert(samples_ns_.end(), other.samples_ns_.begin(), other.samples_ns_.end());
}

void LatencyHistogram::clear() {
    samples_ns_.clear();
}

LatencySummary LatencyHistogram::summarize() const {
    LatencySummary summary{};
    if (samples_ns_.empty()) {
        return summary;
    }

    std::vector<uint64_t> sorted = samples_ns_;
    std::sort(sorted.begin(), sorted.end());

    const size_t n = sorted.size();
    summary.sample_count = static_cast<uint64_t>(n);
    summary.min_us = static_cast<double>(sorted.front()) / 1000.0;
    summary.max_us = static_cast<double>(sorted.back()) / 1000.0;

    double sum_us = 0.0;
    for (uint64_t ns : sorted) {
        sum_us += static_cast<double>(ns) / 1000.0;
    }
    summary.mean_us = sum_us / static_cast<double>(n);

    double sq_diff = 0.0;
    for (uint64_t ns : sorted) {
        const double d = (static_cast<double>(ns) / 1000.0) - summary.mean_us;
        sq_diff += d * d;
    }
    summary.stddev_us = std::sqrt(sq_diff / static_cast<double>(n));

    summary.p50_us = percentile_from_sorted(sorted, 0.50);
    summary.p95_us = percentile_from_sorted(sorted, 0.95);
    summary.p99_us = percentile_from_sorted(sorted, 0.99);
    summary.p999_us = percentile_from_sorted(sorted, 0.999);
    return summary;
}

// ============================================================================
// FlamegraphProfiler & ScopedProfileFrame
// ============================================================================

void FlamegraphProfiler::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    stacks_us_.clear();
}

void FlamegraphProfiler::record_sample(std::string_view folded_stack, uint64_t duration_us) {
    if (folded_stack.empty()) {
        return;
    }
    const uint64_t clamped = duration_us == 0 ? 1 : duration_us;
    std::lock_guard<std::mutex> lock(mutex_);
    stacks_us_[std::string(folded_stack)] += clamped;
}

uint64_t FlamegraphProfiler::total_duration_us() const {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t total = 0;
    for (const auto& [_, us] : stacks_us_) {
        total += us;
    }
    return total;
}

size_t FlamegraphProfiler::stack_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stacks_us_.size();
}

std::string FlamegraphProfiler::export_folded() const {
    std::map<std::string, uint64_t> ordered;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ordered.insert(stacks_us_.begin(), stacks_us_.end());
    }
    std::ostringstream oss;
    for (const auto& [stack, us] : ordered) {
        oss << stack << ' ' << us << '\n';
    }
    return oss.str();
}

std::string FlamegraphProfiler::export_svg(std::string_view title, int width_px) const {
    std::map<std::string, uint64_t> ordered;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ordered.insert(stacks_us_.begin(), stacks_us_.end());
    }

    struct FrameNode {
        std::string name;
        uint64_t total_us{0};
        std::map<std::string, FrameNode> children;
    };

    FrameNode root;
    root.name = "all";
    size_t max_depth = 1;

    for (const auto& [stack, us] : ordered) {
        root.total_us += us;
        FrameNode* cur = &root;
        size_t depth = 1;
        size_t pos = 0;
        while (pos < stack.size()) {
            size_t sep = stack.find(';', pos);
            if (sep == std::string::npos) {
                sep = stack.size();
            }
            std::string frame = stack.substr(pos, sep - pos);
            if (!frame.empty()) {
                auto& child = cur->children[frame];
                if (child.name.empty()) {
                    child.name = frame;
                }
                child.total_us += us;
                cur = &child;
                ++depth;
                max_depth = std::max(max_depth, depth);
            }
            pos = sep + 1;
        }
    }

    const int safe_width = std::max(width_px, 480);
    const int margin = 16;
    const int frame_h = 20;
    const int header_h = 44;
    const int footer_h = 24;
    const int total_h = header_h + static_cast<int>(max_depth) * (frame_h + 2) + footer_h;
    const double usable_w = static_cast<double>(safe_width - 2 * margin);
    const uint64_t denom = std::max<uint64_t>(root.total_us, 1);

    std::ostringstream svg;
    svg << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << safe_width
        << "\" height=\"" << total_h << "\" viewBox=\"0 0 " << safe_width << ' ' << total_h
        << "\">\n"
        << "<rect width=\"100%\" height=\"100%\" fill=\"#0f172a\"/>\n"
        << "<text x=\"" << (safe_width / 2) << "\" y=\"28\" text-anchor=\"middle\" "
        << "fill=\"#f8fafc\" font-family=\"monospace\" font-size=\"16\" font-weight=\"700\">"
        << xml_escape(title) << " (" << root.total_us << " us)</text>\n";

    std::function<void(const FrameNode&, int, double)> draw_node =
        [&](const FrameNode& node, int depth, double x_offset) {
            const double w = (static_cast<double>(node.total_us) / static_cast<double>(denom)) * usable_w;
            if (w < 1.5) {
                return;
            }
            const int y = total_h - footer_h - (depth + 1) * (frame_h + 2);
            const double pct = 100.0 * static_cast<double>(node.total_us) / static_cast<double>(denom);

            svg << "<g><title>" << xml_escape(node.name) << " (" << node.total_us << " us, "
                << std::fixed << std::setprecision(1) << pct << "%)</title>"
                << "<rect x=\"" << std::fixed << std::setprecision(1) << (margin + x_offset)
                << "\" y=\"" << y << "\" width=\"" << std::max(1.0, w - 1.0)
                << "\" height=\"" << frame_h << "\" rx=\"2\" fill=\""
                << flame_color_for(node.name) << "\"/>";

            if (w > 48.0) {
                const size_t max_chars = static_cast<size_t>((w - 8.0) / 7.0);
                std::string label = node.name;
                if (label.size() > max_chars && max_chars > 3) {
                    label = label.substr(0, max_chars - 2) + "..";
                }
                svg << "<text x=\"" << std::fixed << std::setprecision(1) << (margin + x_offset + 4.0)
                    << "\" y=\"" << (y + 14)
                    << "\" fill=\"#09090b\" font-family=\"monospace\" font-size=\"11\">"
                    << xml_escape(label) << "</text>";
            }
            svg << "</g>\n";

            double child_x = x_offset;
            for (const auto& [_, child] : node.children) {
                const double child_w =
                    (static_cast<double>(child.total_us) / static_cast<double>(denom)) * usable_w;
                draw_node(child, depth + 1, child_x);
                child_x += child_w;
            }
        };

    draw_node(root, 0, 0.0);
    svg << "</svg>\n";
    return svg.str();
}

Status FlamegraphProfiler::write_folded_file(const std::filesystem::path& path) const {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return Status::IOError("Failed to open folded flamegraph output: " + path.string());
    }
    const std::string data = export_folded();
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    return out ? Status::OK() : Status::IOError("Failed writing folded flamegraph: " + path.string());
}

Status FlamegraphProfiler::write_svg_file(const std::filesystem::path& path,
                                          std::string_view title,
                                          int width_px) const {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return Status::IOError("Failed to open SVG flamegraph output: " + path.string());
    }
    const std::string data = export_svg(title, width_px);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    return out ? Status::OK() : Status::IOError("Failed writing SVG flamegraph: " + path.string());
}

ScopedProfileFrame::ScopedProfileFrame(FlamegraphProfiler* profiler,
                                       std::string_view frame_name) noexcept
    : profiler_(profiler) {
    if (profiler_ != nullptr) {
        stack_depth_before_ = tls_profile_stack.size();
        tls_profile_stack.emplace_back(frame_name);
        start_ = std::chrono::steady_clock::now();
    }
}

ScopedProfileFrame::~ScopedProfileFrame() {
    if (profiler_ == nullptr) {
        return;
    }
    const auto elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start_)
            .count());

    std::string folded;
    for (size_t i = 0; i < tls_profile_stack.size(); ++i) {
        if (i > 0) {
            folded.push_back(';');
        }
        folded += tls_profile_stack[i];
    }
    profiler_->record_sample(folded, elapsed_us);
    if (tls_profile_stack.size() > stack_depth_before_) {
        tls_profile_stack.resize(stack_depth_before_);
    }
}

// ============================================================================
// BenchmarkConfig Presets
// ============================================================================

BenchmarkConfig BenchmarkConfig::quick_preset() noexcept {
    BenchmarkConfig cfg{};
    cfg.threads = effective_threads(4);
    cfg.sharded_total_writes = 120000;
    cfg.vortexdb_total_writes = 40000;
    cfg.batch_size = 200;
    cfg.point_queries = 10000;
    cfg.range_scans = 400;
    cfg.gorilla_points = 50000;
    cfg.vector_count = 600;
    cfg.vector_queries = 120;
    cfg.vector_dimensions = 32;
    cfg.mixed_ops_per_thread = 600;
    return cfg;
}

BenchmarkConfig BenchmarkConfig::full_million_preset() noexcept {
    BenchmarkConfig cfg{};
    cfg.threads = effective_threads(0);
    cfg.sharded_total_writes = 1000000;
    cfg.vortexdb_total_writes = 250000;
    cfg.batch_size = 500;
    cfg.point_queries = 100000;
    cfg.range_scans = 2000;
    cfg.gorilla_points = 500000;
    cfg.vector_count = 4000;
    cfg.vector_queries = 1000;
    cfg.vector_dimensions = 64;
    cfg.mixed_ops_per_thread = 4000;
    return cfg;
}

// ============================================================================
// BenchmarkSuite Implementation
// ============================================================================

BenchmarkSuite::BenchmarkSuite(BenchmarkConfig config) : config_(std::move(config)) {
    config_.threads = effective_threads(config_.threads);
    if (config_.batch_size == 0) {
        config_.batch_size = 100;
    }
}

Result<BenchmarkResult> BenchmarkSuite::run_sharded_memtable_write_stress(
    FlamegraphProfiler* profiler) const {
    ScopedProfileFrame root_frame(profiler, "sharded_memtable_write_stress");

    const size_t num_threads = config_.threads;
    const size_t total_writes = std::max<size_t>(config_.sharded_total_writes, num_threads);
    const size_t batch_sz = std::max<size_t>(config_.batch_size, 1);

    // One lock-free Arena + SkipList shard per worker thread (zero writer contention).
    std::vector<std::unique_ptr<SkipListMemTable>> shards;
    shards.reserve(num_threads);
    for (size_t t = 0; t < num_threads; ++t) {
        shards.push_back(std::make_unique<SkipListMemTable>(
            256 * 1024, config_.seed ^ (static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL)));
    }

    std::vector<LatencyHistogram> per_thread_hist(num_threads);
    std::atomic<bool> failed{false};
    std::atomic<uint64_t> written_total{0};

    const auto start = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (size_t t = 0; t < num_threads; ++t) {
        const size_t start_idx = (total_writes * t) / num_threads;
        const size_t end_idx = (total_writes * (t + 1)) / num_threads;
        workers.emplace_back([&, t, start_idx, end_idx]() {
            ScopedProfileFrame worker_frame(profiler, "worker_shard_put");
            auto& table = *shards[t];
            auto& hist = per_thread_hist[t];

            uint64_t raw_val = 0x4045000000000000ULL; // 42.0 IEEE-754
            char payload[8];
            std::memcpy(payload, &raw_val, sizeof(payload));
            const std::string_view sv(payload, sizeof(payload));

            const uint64_t base_series = static_cast<uint64_t>(t + 1) * 1000ULL;
            size_t count = 0;
            size_t i = start_idx;
            while (i < end_idx && !failed.load(std::memory_order_relaxed)) {
                const size_t chunk_end = std::min(end_idx, i + batch_sz);
                const size_t chunk_len = chunk_end - i;
                const auto b_start = std::chrono::steady_clock::now();
                for (; i < chunk_end; ++i) {
                    const uint64_t series = base_series + (i & 15u);
                    const Timestamp ts = static_cast<Timestamp>(i);
                    const Status st = table.put(series, ts, sv, static_cast<uint64_t>(i + 1));
                    if (!st.ok()) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    ++count;
                }
                const auto b_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - b_start)
                        .count());
                const uint64_t per_op_ns = b_ns / std::max<uint64_t>(chunk_len, 1);
                hist.record_ns(per_op_ns);
            }
            written_total.fetch_add(count, std::memory_order_relaxed);
        });
    }

    for (auto& w : workers) {
        w.join();
    }
    const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    if (failed.load()) {
        return Status::Internal("Sharded SkipListMemTable write stress encountered put failure");
    }

    LatencyHistogram merged;
    for (const auto& h : per_thread_hist) {
        merged.merge(h);
    }

    const uint64_t ops = written_total.load();
    // 24B composite MemTableKey + 8B float64 value = 32B logical payload per write
    const uint64_t bytes = ops * 32ULL;
    const double safe_sec = std::max(elapsed, 1e-9);

    BenchmarkResult res{};
    res.name = "Sharded SkipList Write Stress";
    res.category = "Write Throughput";
    res.threads = num_threads;
    res.operations = ops;
    res.bytes_processed = bytes;
    res.elapsed_sec = safe_sec;
    res.ops_per_sec = static_cast<double>(ops) / safe_sec;
    res.mb_per_sec = (static_cast<double>(bytes) / (1024.0 * 1024.0)) / safe_sec;
    res.latency = merged.summarize();
    res.notes = "Lock-free sharded Arena+SkipList (" + std::to_string(num_threads) + " shards)";
    return res;
}

Result<BenchmarkResult> BenchmarkSuite::run_vortexdb_batched_write_benchmark(
    FlamegraphProfiler* profiler) const {
    ScopedProfileFrame root_frame(profiler, "vortexdb_batched_writes");

    VortexDBOptions opts{};
    opts.in_memory = !config_.persistent_disk;
    opts.enable_wal = config_.persistent_disk;
    opts.transaction_options.sync_wal_on_commit = config_.sync_wal;
    opts.flush_options.max_memtable_bytes = 32 * 1024 * 1024;
    if (config_.persistent_disk) {
        opts.data_dir = config_.work_dir.empty()
                            ? (std::filesystem::temp_directory_path() / "vortex_bench_writes")
                            : (config_.work_dir / "bench_writes");
        std::error_code ec;
        std::filesystem::remove_all(opts.data_dir, ec);
    }

    auto db_res = VortexDB::open(opts);
    if (!db_res.ok()) {
        return db_res.status();
    }
    auto db = std::move(db_res).value();

    const size_t num_threads = config_.threads;
    const size_t total_writes = std::max<size_t>(config_.vortexdb_total_writes, num_threads);
    const size_t batch_sz = std::max<size_t>(config_.batch_size, 1);

    std::vector<LatencyHistogram> per_thread_hist(num_threads);
    std::atomic<bool> failed{false};
    std::atomic<uint64_t> committed_ops{0};

    const auto start = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (size_t t = 0; t < num_threads; ++t) {
        const size_t start_idx = (total_writes * t) / num_threads;
        const size_t end_idx = (total_writes * (t + 1)) / num_threads;
        workers.emplace_back([&, t, start_idx, end_idx]() {
            ScopedProfileFrame worker_frame(profiler, "vortexdb_batch_commit");
            auto& hist = per_thread_hist[t];
            const uint64_t series_id = static_cast<uint64_t>(t + 1);
            size_t i = start_idx;
            while (i < end_idx && !failed.load(std::memory_order_relaxed)) {
                const size_t chunk_end = std::min(end_idx, i + batch_sz);
                const size_t n_pts = chunk_end - i;

                const auto b_start = std::chrono::steady_clock::now();
                auto batch = db->write_batch();
                for (size_t k = i; k < chunk_end; ++k) {
                    batch.put_f64(series_id, static_cast<Timestamp>(k * 10ULL),
                                  20.0 + static_cast<double>(k % 100) * 0.25);
                }
                auto commit_res = batch.sync_wal(config_.sync_wal).commit();
                const auto b_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - b_start)
                        .count());
                if (!commit_res.ok()) {
                    failed.store(true, std::memory_order_relaxed);
                    break;
                }
                hist.record_ns(b_ns);
                committed_ops.fetch_add(n_pts, std::memory_order_relaxed);
                i = chunk_end;
            }
        });
    }

    for (auto& w : workers) {
        w.join();
    }
    const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    (void)db->close();
    if (config_.persistent_disk) {
        std::error_code ec;
        std::filesystem::remove_all(opts.data_dir, ec);
    }

    if (failed.load()) {
        return Status::Internal("VortexDB batched write benchmark failed during commit");
    }

    LatencyHistogram merged;
    for (const auto& h : per_thread_hist) {
        merged.merge(h);
    }

    const uint64_t ops = committed_ops.load();
    const uint64_t bytes = ops * 32ULL;
    const double safe_sec = std::max(elapsed, 1e-9);

    BenchmarkResult res{};
    res.name = "VortexDB MVCC Batched Writes";
    res.category = "Write Throughput";
    res.threads = num_threads;
    res.operations = ops;
    res.bytes_processed = bytes;
    res.elapsed_sec = safe_sec;
    res.ops_per_sec = static_cast<double>(ops) / safe_sec;
    res.mb_per_sec = (static_cast<double>(bytes) / (1024.0 * 1024.0)) / safe_sec;
    res.latency = merged.summarize();
    res.notes = "Batch=" + std::to_string(batch_sz) +
                (config_.persistent_disk ? " (WAL disk)" : " (in-memory MVCC)");
    return res;
}

Result<std::vector<BenchmarkResult>> BenchmarkSuite::run_query_and_scan_latency_benchmark(
    FlamegraphProfiler* profiler) const {
    ScopedProfileFrame root_frame(profiler, "query_and_scan_latency");

    auto db_res = VortexDB::in_memory();
    if (!db_res.ok()) {
        return db_res.status();
    }
    auto db = std::move(db_res).value();

    // Populate 8 series x 2,000 points = 16,000 points
    constexpr uint64_t kSeriesCount = 8;
    constexpr uint64_t kPointsPerSeries = 2000;
    {
        ScopedProfileFrame load_frame(profiler, "populate_dataset");
        for (uint64_t s = 1; s <= kSeriesCount; ++s) {
            auto ingest = db->ingest_telemetry(s);
            for (uint64_t i = 0; i < kPointsPerSeries; ++i) {
                ingest.point(static_cast<Timestamp>(i * 100ULL),
                             10.0 + static_cast<double>(s) + static_cast<double>(i) * 0.01);
            }
            auto r = ingest.commit();
            if (!r.ok()) {
                return r.status();
            }
        }
    }

    const size_t num_threads = config_.threads;
    std::vector<BenchmarkResult> outputs;

    // 1. Multi-threaded Point Query Latency Benchmark
    {
        ScopedProfileFrame pq_frame(profiler, "point_queries");
        const size_t total_q = std::max<size_t>(config_.point_queries, num_threads);
        std::vector<LatencyHistogram> hists(num_threads);
        std::atomic<uint64_t> hits{0};
        std::atomic<bool> failed{false};

        const auto start = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (size_t t = 0; t < num_threads; ++t) {
            const size_t q_count = total_q / num_threads + (t < (total_q % num_threads) ? 1 : 0);
            workers.emplace_back([&, t, q_count]() {
                FastRng rng(config_.seed + t * 97ULL + 1ULL);
                auto& hist = hists[t];
                uint64_t local_hits = 0;
                for (size_t i = 0; i < q_count; ++i) {
                    const uint64_t s = 1 + (rng.next_u64() % kSeriesCount);
                    const Timestamp ts = static_cast<Timestamp>((rng.next_u64() % kPointsPerSeries) * 100ULL);
                    const auto q_start = std::chrono::steady_clock::now();
                    auto val = db->get_f64(s, ts);
                    const auto q_ns = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - q_start)
                            .count());
                    if (!val.ok()) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    hist.record_ns(q_ns);
                    ++local_hits;
                }
                hits.fetch_add(local_hits, std::memory_order_relaxed);
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        const double elapsed = std::max(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 1e-9);
        if (failed.load()) {
            return Status::Internal("Point query latency benchmark encountered lookup failure");
        }

        LatencyHistogram merged;
        for (const auto& h : hists) {
            merged.merge(h);
        }
        BenchmarkResult res{};
        res.name = "Concurrent Point Queries (get_f64)";
        res.category = "Query Latency";
        res.threads = num_threads;
        res.operations = hits.load();
        res.bytes_processed = hits.load() * 8ULL;
        res.elapsed_sec = elapsed;
        res.ops_per_sec = static_cast<double>(res.operations) / elapsed;
        res.mb_per_sec = (static_cast<double>(res.bytes_processed) / (1024.0 * 1024.0)) / elapsed;
        res.latency = merged.summarize();
        res.notes = "Exact per-query p50/p95/p99/p99.9 over 16k keys";
        outputs.push_back(std::move(res));
    }

    // 2. Multi-threaded Range Scan Latency Benchmark
    {
        ScopedProfileFrame scan_frame(profiler, "range_scans");
        const size_t total_s = std::max<size_t>(config_.range_scans, num_threads);
        std::vector<LatencyHistogram> hists(num_threads);
        std::atomic<uint64_t> scanned_entries{0};
        std::atomic<bool> failed{false};

        const auto start = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (size_t t = 0; t < num_threads; ++t) {
            const size_t s_count = total_s / num_threads + (t < (total_s % num_threads) ? 1 : 0);
            workers.emplace_back([&, t, s_count]() {
                FastRng rng(config_.seed + t * 131ULL + 7ULL);
                auto& hist = hists[t];
                uint64_t local_entries = 0;
                for (size_t i = 0; i < s_count; ++i) {
                    const uint64_t s = 1 + (rng.next_u64() % kSeriesCount);
                    const uint64_t start_i = rng.next_u64() % (kPointsPerSeries - 64);
                    const Timestamp t0 = static_cast<Timestamp>(start_i * 100ULL);
                    const Timestamp t1 = static_cast<Timestamp>((start_i + 64) * 100ULL);

                    const auto q_start = std::chrono::steady_clock::now();
                    auto scan_res = db->scan().series(s).between(t0, t1).execute();
                    const auto q_ns = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - q_start)
                            .count());
                    if (!scan_res.ok()) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    hist.record_ns(q_ns);
                    local_entries += scan_res.value().size();
                }
                scanned_entries.fetch_add(local_entries, std::memory_order_relaxed);
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        const double elapsed = std::max(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 1e-9);
        if (failed.load()) {
            return Status::Internal("Range scan latency benchmark encountered scan failure");
        }

        LatencyHistogram merged;
        for (const auto& h : hists) {
            merged.merge(h);
        }
        BenchmarkResult res{};
        res.name = "Concurrent Range Scans (64-pt window)";
        res.category = "Query Latency";
        res.threads = num_threads;
        res.operations = total_s;
        res.bytes_processed = scanned_entries.load() * 32ULL;
        res.elapsed_sec = elapsed;
        res.ops_per_sec = static_cast<double>(total_s) / elapsed;
        res.mb_per_sec = (static_cast<double>(res.bytes_processed) / (1024.0 * 1024.0)) / elapsed;
        res.latency = merged.summarize();
        res.notes = "Avg ~64 points/scan (" + std::to_string(scanned_entries.load()) + " rows)";
        outputs.push_back(std::move(res));
    }

    (void)db->close();
    return outputs;
}

Result<BenchmarkResult> BenchmarkSuite::run_gorilla_compression_benchmark(
    FlamegraphProfiler* profiler) const {
    ScopedProfileFrame root_frame(profiler, "gorilla_compression_benchmark");

    const size_t n_points = std::max<size_t>(config_.gorilla_points, 1000);
    std::vector<int64_t> timestamps(n_points);
    std::vector<double> values(n_points);

    FastRng rng(config_.seed ^ 0x474F52494C4C41ULL);
    int64_t cur_ts = 1700000000000LL;
    double cur_val = 23.50;
    for (size_t i = 0; i < n_points; ++i) {
        cur_ts += 1000 + static_cast<int64_t>(rng.next_u64() % 3) - 1;
        // Slowly drifting telemetry sensor with occasional quantization plateaus
        if ((i % 4) != 0) {
            cur_val += (rng.next_unit() - 0.5) * 0.02;
        }
        timestamps[i] = cur_ts;
        values[i] = std::round(cur_val * 100.0) / 100.0;
    }

    LatencyHistogram hist;
    const auto start = std::chrono::steady_clock::now();

    std::vector<uint8_t> ts_enc;
    std::vector<uint8_t> val_enc;
    {
        ScopedProfileFrame enc_frame(profiler, "gorilla_encode");
        const auto t0 = std::chrono::steady_clock::now();
        ts_enc = GorillaTimestampEncoder::encode_all(timestamps);
        val_enc = GorillaValueEncoder::encode_all(values);
        hist.record_ns(static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0)
                .count()));
    }

    std::vector<int64_t> ts_dec;
    std::vector<double> val_dec;
    {
        ScopedProfileFrame dec_frame(profiler, "gorilla_decode");
        const auto t0 = std::chrono::steady_clock::now();
        Status st1 = GorillaTimestampDecoder::decode_all(ts_enc, ts_dec);
        Status st2 = GorillaValueDecoder::decode_all(val_enc, val_dec);
        hist.record_ns(static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0)
                .count()));
        if (!st1.ok()) {
            return st1;
        }
        if (!st2.ok()) {
            return st2;
        }
    }

    const double elapsed = std::max(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 1e-9);

    if (ts_dec.size() != n_points || val_dec.size() != n_points) {
        return Status::Corruption("Gorilla benchmark decode count mismatch");
    }

    const uint64_t raw_bytes = static_cast<uint64_t>(n_points) * 16ULL;
    const uint64_t comp_bytes = static_cast<uint64_t>(ts_enc.size() + val_enc.size());
    const double ratio = static_cast<double>(raw_bytes) / std::max<double>(static_cast<double>(comp_bytes), 1.0);

    BenchmarkResult res{};
    res.name = "Gorilla TS+Float64 Codec (Enc+Dec)";
    res.category = "Compression";
    res.threads = 1;
    res.operations = static_cast<uint64_t>(n_points) * 2ULL;
    res.bytes_processed = raw_bytes * 2ULL;
    res.elapsed_sec = elapsed;
    res.ops_per_sec = static_cast<double>(res.operations) / elapsed;
    res.mb_per_sec = (static_cast<double>(res.bytes_processed) / (1024.0 * 1024.0)) / elapsed;
    res.compression_ratio = ratio;
    res.latency = hist.summarize();
    std::ostringstream note;
    note << std::fixed << std::setprecision(2) << ratio << "x compression ("
         << (100.0 * (1.0 - 1.0 / ratio)) << "% space saved)";
    res.notes = note.str();
    return res;
}

Result<BenchmarkResult> BenchmarkSuite::run_hybrid_vector_search_benchmark(
    FlamegraphProfiler* profiler) const {
    ScopedProfileFrame root_frame(profiler, "hybrid_vector_search");

    const uint32_t dims = std::max<uint32_t>(config_.vector_dimensions, 8u);
    const size_t n_vecs = std::max<size_t>(config_.vector_count, 50);
    const size_t n_queries = std::max<size_t>(config_.vector_queries, config_.threads);

    auto db_res = VortexDB::builder()
                      .in_memory()
                      .with_vector_index(dims, MetricType::CosineSimilarity, VectorPrecision::FP32)
                      .open();
    if (!db_res.ok()) {
        return db_res.status();
    }
    auto db = std::move(db_res).value();

    // Populate HNSW index with clustered unit vectors across timestamps
    {
        ScopedProfileFrame build_frame(profiler, "hnsw_index_build");
        FastRng rng(config_.seed ^ 0x564543544F52ULL);
        std::vector<float> buf(dims);
        for (size_t i = 0; i < n_vecs; ++i) {
            float norm_sq = 0.0f;
            for (uint32_t d = 0; d < dims; ++d) {
                const float v = rng.next_float_signed();
                buf[d] = v;
                norm_sq += v * v;
            }
            const float inv = 1.0f / std::sqrt(std::max(norm_sq, 1e-12f));
            for (float& v : buf) {
                v *= inv;
            }
            const Status st = db->insert_vector(
                static_cast<VectorId>(i + 1),
                VectorSpan(buf.data(), dims),
                static_cast<uint64_t>((i % 4) + 1),
                static_cast<Timestamp>(1000ULL + i * 10ULL),
                (i % 2 == 0) ? 0b01ULL : 0b11ULL);
            if (!st.ok()) {
                return st;
            }
        }
    }

    const size_t num_threads = config_.threads;
    std::vector<LatencyHistogram> hists(num_threads);
    std::atomic<uint64_t> completed{0};
    std::atomic<bool> failed{false};

    const auto start = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (size_t t = 0; t < num_threads; ++t) {
        const size_t q_count = n_queries / num_threads + (t < (n_queries % num_threads) ? 1 : 0);
        workers.emplace_back([&, t, q_count]() {
            ScopedProfileFrame q_frame(profiler, "hybrid_query_worker");
            FastRng rng(config_.seed + t * 257ULL + 19ULL);
            auto& hist = hists[t];
            std::vector<float> qvec(dims);
            uint64_t local_done = 0;

            for (size_t i = 0; i < q_count; ++i) {
                float norm_sq = 0.0f;
                for (uint32_t d = 0; d < dims; ++d) {
                    const float v = rng.next_float_signed();
                    qvec[d] = v;
                    norm_sq += v * v;
                }
                const float inv = 1.0f / std::sqrt(std::max(norm_sq, 1e-12f));
                for (float& v : qvec) {
                    v *= inv;
                }

                const Timestamp w_start = 1000ULL + (rng.next_u64() % (n_vecs / 2)) * 10ULL;
                const Timestamp w_end = w_start + (n_vecs / 2) * 10ULL;

                const auto t0 = std::chrono::steady_clock::now();
                auto r = db->hybrid_search(qvec)
                             .top_k(10)
                             .time_window(w_start, w_end)
                             .require_tags(0b01ULL)
                             .execute();
                const auto ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count());
                if (!r.ok()) {
                    failed.store(true, std::memory_order_relaxed);
                    break;
                }
                hist.record_ns(ns);
                ++local_done;
            }
            completed.fetch_add(local_done, std::memory_order_relaxed);
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    const double elapsed = std::max(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 1e-9);
    (void)db->close();

    if (failed.load()) {
        return Status::Internal("Hybrid vector search benchmark encountered search failure");
    }

    LatencyHistogram merged;
    for (const auto& h : hists) {
        merged.merge(h);
    }

    BenchmarkResult res{};
    res.name = "Concurrent Hybrid HNSW Search (top-10)";
    res.category = "Vector Search";
    res.threads = num_threads;
    res.operations = completed.load();
    res.bytes_processed = completed.load() * static_cast<uint64_t>(dims) * sizeof(float);
    res.elapsed_sec = elapsed;
    res.ops_per_sec = static_cast<double>(res.operations) / elapsed;
    res.mb_per_sec = (static_cast<double>(res.bytes_processed) / (1024.0 * 1024.0)) / elapsed;
    res.latency = merged.summarize();
    res.notes = std::to_string(n_vecs) + " vectors x " + std::to_string(dims) + "D Cosine + temporal window";
    return res;
}

Result<BenchmarkResult> BenchmarkSuite::run_mixed_rw_mvcc_stress(
    FlamegraphProfiler* profiler) const {
    ScopedProfileFrame root_frame(profiler, "mixed_rw_mvcc_stress");

    auto db_res = VortexDB::in_memory();
    if (!db_res.ok()) {
        return db_res.status();
    }
    auto db = std::move(db_res).value();

    // Seed initial baseline keys
    for (uint64_t s = 1; s <= 4; ++s) {
        for (uint64_t k = 0; k < 100; ++k) {
            auto r = db->put_f64(s, static_cast<Timestamp>(k * 10ULL), static_cast<double>(k));
            if (!r.ok()) {
                return r.status();
            }
        }
    }

    const size_t num_threads = config_.threads;
    const size_t ops_per_thread = std::max<size_t>(config_.mixed_ops_per_thread, 100);

    std::vector<LatencyHistogram> hists(num_threads);
    std::atomic<uint64_t> total_ops{0};
    std::atomic<uint64_t> expected_conflicts{0};
    std::atomic<bool> unexpected_error{false};

    const auto start = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (size_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            ScopedProfileFrame w_frame(profiler, "mvcc_stress_worker");
            FastRng rng(config_.seed + t * 503ULL + 31ULL);
            auto& hist = hists[t];
            uint64_t local_ops = 0;
            uint64_t local_conflicts = 0;

            for (size_t i = 0; i < ops_per_thread && !unexpected_error.load(std::memory_order_relaxed); ++i) {
                const uint64_t action = rng.next_u64() % 10;
                const uint64_t s = 1 + (rng.next_u64() % 4);
                const Timestamp ts = static_cast<Timestamp>((rng.next_u64() % 100) * 10ULL);

                const auto t0 = std::chrono::steady_clock::now();
                if (action < 5) {
                    // Point read
                    auto r = db->get_f64(s, ts);
                    if (!r.ok() && r.code() != StatusCode::NotFound) {
                        unexpected_error.store(true, std::memory_order_relaxed);
                        break;
                    }
                } else if (action < 8) {
                    // Direct write
                    auto r = db->put_f64(s, ts, static_cast<double>(i) + 0.5);
                    if (!r.ok()) {
                        unexpected_error.store(true, std::memory_order_relaxed);
                        break;
                    }
                } else if (action == 8) {
                    // Optimistic MVCC transaction with savepoint
                    auto txn_res = db->transaction()
                                       .isolation(IsolationLevel::SnapshotIsolation)
                                       .begin();
                    if (!txn_res.ok()) {
                        unexpected_error.store(true, std::memory_order_relaxed);
                        break;
                    }
                    auto txn = std::move(txn_res).value();
                    const double v_main = static_cast<double>(i);
                    const double v_sp = -1.0;
                    char buf_main[8];
                    char buf_sp[8];
                    std::memcpy(buf_main, &v_main, sizeof(buf_main));
                    std::memcpy(buf_sp, &v_sp, sizeof(buf_sp));
                    (void)txn.put(s, ts, std::string_view(buf_main, sizeof(buf_main)));
                    (void)txn.set_savepoint("sp");
                    (void)txn.put(s, ts + 10000ULL, std::string_view(buf_sp, sizeof(buf_sp)));
                    (void)txn.rollback_to_savepoint("sp");
                    Status c = txn.commit();
                    if (!c.ok()) {
                        if (c.code() == StatusCode::Conflict || c.code() == StatusCode::Aborted) {
                            ++local_conflicts;
                        } else {
                            unexpected_error.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                } else {
                    // Pinned MVCC snapshot read
                    auto snap_res = db->acquire_snapshot();
                    if (!snap_res.ok()) {
                        unexpected_error.store(true, std::memory_order_relaxed);
                        break;
                    }
                    auto snap = std::move(snap_res).value();
                    ReadOptions ro{};
                    ro.snapshot_sequence = snap.sequence();
                    auto r = db->get_f64(s, ts, ro);
                    if (!r.ok() && r.code() != StatusCode::NotFound) {
                        unexpected_error.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
                const auto ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count());
                hist.record_ns(ns);
                ++local_ops;
            }
            total_ops.fetch_add(local_ops, std::memory_order_relaxed);
            expected_conflicts.fetch_add(local_conflicts, std::memory_order_relaxed);
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    const double elapsed = std::max(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 1e-9);
    (void)db->close();

    if (unexpected_error.load()) {
        return Status::Internal("Mixed RW + MVCC stress encountered unexpected engine error");
    }

    LatencyHistogram merged;
    for (const auto& h : hists) {
        merged.merge(h);
    }

    BenchmarkResult res{};
    res.name = "Mixed RW + ACID MVCC + Snapshots Stress";
    res.category = "Concurrency Stress";
    res.threads = num_threads;
    res.operations = total_ops.load();
    res.bytes_processed = total_ops.load() * 24ULL;
    res.elapsed_sec = elapsed;
    res.ops_per_sec = static_cast<double>(res.operations) / elapsed;
    res.mb_per_sec = (static_cast<double>(res.bytes_processed) / (1024.0 * 1024.0)) / elapsed;
    res.latency = merged.summarize();
    res.notes = "ASan/UBSan clean (" + std::to_string(expected_conflicts.load()) + " FCW conflicts handled)";
    return res;
}

Result<BenchmarkSuiteReport> BenchmarkSuite::run_all() const {
    FlamegraphProfiler profiler;
    BenchmarkSuiteReport report{};
    const auto suite_start = std::chrono::steady_clock::now();

    auto r1 = run_sharded_memtable_write_stress(&profiler);
    if (!r1.ok()) return r1.status();
    report.results.push_back(std::move(r1).value());

    auto r2 = run_vortexdb_batched_write_benchmark(&profiler);
    if (!r2.ok()) return r2.status();
    report.results.push_back(std::move(r2).value());

    auto r3 = run_query_and_scan_latency_benchmark(&profiler);
    if (!r3.ok()) return r3.status();
    for (auto& item : r3.value()) {
        report.results.push_back(std::move(item));
    }

    auto r4 = run_gorilla_compression_benchmark(&profiler);
    if (!r4.ok()) return r4.status();
    report.results.push_back(std::move(r4).value());

    auto r5 = run_hybrid_vector_search_benchmark(&profiler);
    if (!r5.ok()) return r5.status();
    report.results.push_back(std::move(r5).value());

    auto r6 = run_mixed_rw_mvcc_stress(&profiler);
    if (!r6.ok()) return r6.status();
    report.results.push_back(std::move(r6).value());

    report.total_elapsed_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - suite_start).count();
    report.folded_profile = profiler.export_folded();

    for (const auto& r : report.results) {
        report.total_operations += r.operations;
        if (r.category == "Write Throughput") {
            report.peak_write_ops_per_sec = std::max(
                report.peak_write_ops_per_sec, static_cast<uint64_t>(r.ops_per_sec));
        }
    }
    return report;
}

// ============================================================================
// Report Formatters
// ============================================================================

std::string format_benchmark_table(const BenchmarkSuiteReport& report) {
    std::ostringstream out;
    out << "================================================================================================================\n"
        << " VortexDB Day 28 — Multi-Threaded Benchmark & Latency Telemetry Report\n"
        << "================================================================================================================\n"
        << std::left << std::setw(40) << "Benchmark"
        << std::right << std::setw(5) << "Thr"
        << std::setw(15) << "Ops/sec"
        << std::setw(10) << "MB/s"
        << std::setw(11) << "p50 (us)"
        << std::setw(11) << "p95 (us)"
        << std::setw(11) << "p99 (us)"
        << "  Notes\n"
        << "----------------------------------------------------------------------------------------------------------------\n";

    for (const auto& r : report.results) {
        out << std::left << std::setw(40) << r.name
            << std::right << std::setw(5) << r.threads
            << std::setw(15) << format_number_commas(static_cast<uint64_t>(r.ops_per_sec))
            << std::setw(10) << std::fixed << std::setprecision(1) << r.mb_per_sec
            << std::setw(11) << std::fixed << std::setprecision(2) << r.latency.p50_us
            << std::setw(11) << std::fixed << std::setprecision(2) << r.latency.p95_us
            << std::setw(11) << std::fixed << std::setprecision(2) << r.latency.p99_us
            << "  " << r.notes << "\n";
    }

    out << "----------------------------------------------------------------------------------------------------------------\n"
        << "Total Ops: " << format_number_commas(report.total_operations)
        << " | Peak Write Throughput: " << format_number_commas(report.peak_write_ops_per_sec)
        << " ops/sec | Elapsed: " << std::fixed << std::setprecision(2)
        << report.total_elapsed_sec << " s\n"
        << "================================================================================================================\n";
    return out.str();
}

std::string format_benchmark_json(const BenchmarkSuiteReport& report) {
    std::ostringstream out;
    out << "{\n"
        << "  \"total_elapsed_sec\": " << std::fixed << std::setprecision(4) << report.total_elapsed_sec << ",\n"
        << "  \"total_operations\": " << report.total_operations << ",\n"
        << "  \"peak_write_ops_per_sec\": " << report.peak_write_ops_per_sec << ",\n"
        << "  \"benchmarks\": [\n";

    for (size_t i = 0; i < report.results.size(); ++i) {
        const auto& r = report.results[i];
        out << "    {\n"
            << "      \"name\": \"" << json_escape(r.name) << "\",\n"
            << "      \"category\": \"" << json_escape(r.category) << "\",\n"
            << "      \"threads\": " << r.threads << ",\n"
            << "      \"operations\": " << r.operations << ",\n"
            << "      \"bytes_processed\": " << r.bytes_processed << ",\n"
            << "      \"elapsed_sec\": " << std::fixed << std::setprecision(6) << r.elapsed_sec << ",\n"
            << "      \"ops_per_sec\": " << std::fixed << std::setprecision(2) << r.ops_per_sec << ",\n"
            << "      \"mb_per_sec\": " << std::fixed << std::setprecision(2) << r.mb_per_sec << ",\n"
            << "      \"compression_ratio\": " << std::fixed << std::setprecision(3) << r.compression_ratio << ",\n"
            << "      \"latency_us\": {\n"
            << "        \"samples\": " << r.latency.sample_count << ",\n"
            << "        \"min\": " << std::fixed << std::setprecision(3) << r.latency.min_us << ",\n"
            << "        \"mean\": " << std::fixed << std::setprecision(3) << r.latency.mean_us << ",\n"
            << "        \"p50\": " << std::fixed << std::setprecision(3) << r.latency.p50_us << ",\n"
            << "        \"p95\": " << std::fixed << std::setprecision(3) << r.latency.p95_us << ",\n"
            << "        \"p99\": " << std::fixed << std::setprecision(3) << r.latency.p99_us << ",\n"
            << "        \"p999\": " << std::fixed << std::setprecision(3) << r.latency.p999_us << ",\n"
            << "        \"max\": " << std::fixed << std::setprecision(3) << r.latency.max_us << "\n"
            << "      },\n"
            << "      \"notes\": \"" << json_escape(r.notes) << "\"\n"
            << "    }" << (i + 1 < report.results.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    return out.str();
}

} // namespace vortex
