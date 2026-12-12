#include "vortex/vortex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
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

bool approx_eq(double a, double b, double eps = 1e-9) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    const double diff = std::abs(a - b);
    const double scale = std::max({1.0, std::abs(a), std::abs(b)});
    return diff <= eps * scale;
}

std::filesystem::path fresh_test_dir(const std::string& subdir) {
    auto dir = std::filesystem::temp_directory_path() / "vortexdb_day14_rollup_tests" / subdir;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    return dir;
}

// Independent brute-force reference oracle for sliding/tumbling windows (FillPolicy::Skip).
std::vector<vortex::RollupBucket> brute_force_rollup(
    uint64_t series_id,
    const std::vector<vortex::DataPoint>& points,
    const vortex::RollupOptions& opts) {
    std::vector<vortex::RollupBucket> result;
    if (points.empty()) {
        return result;
    }

    const vortex::Timestamp W = opts.window_size;
    const vortex::Timestamp S = opts.effective_slide();
    const vortex::Timestamp origin = opts.alignment_offset;

    const vortex::Timestamp max_ts = points.back().timestamp;
    const uint64_t max_m = (max_ts - origin) / S;

    for (uint64_t m = 0; m <= max_m; ++m) {
        const vortex::Timestamp w_start = origin + m * S;
        const vortex::Timestamp w_end = w_start + W;

        vortex::WindowAccumulator acc;
        for (const auto& pt : points) {
            if (pt.timestamp >= w_start && pt.timestamp < w_end) {
                acc.add(pt.timestamp, pt.value, opts.nan_policy);
            }
        }
        if (acc.empty()) {
            continue;
        }
        vortex::RollupBucket b{};
        b.series_id = series_id;
        b.window_start = w_start;
        b.window_end = w_end;
        b.count = acc.count();
        b.sum = acc.sum();
        b.avg = acc.avg();
        b.min = acc.min();
        b.max = acc.max();
        b.first_timestamp = acc.first_timestamp();
        b.last_timestamp = acc.last_timestamp();
        b.first_value = acc.first_value();
        b.last_value = acc.last_value();
        b.rate = acc.rate(opts.rate_unit_ns, opts.rate_mode, &b.has_rate);
        b.is_filled = false;
        result.push_back(b);
    }
    return result;
}

void verify_buckets_equal(const std::vector<vortex::RollupBucket>& actual,
                          const std::vector<vortex::RollupBucket>& expected,
                          double eps = 1e-8) {
    VORTEX_CHECK(actual.size() == expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto& a = actual[i];
        const auto& e = expected[i];
        VORTEX_CHECK(a.series_id == e.series_id);
        VORTEX_CHECK(a.window_start == e.window_start);
        VORTEX_CHECK(a.window_end == e.window_end);
        VORTEX_CHECK(a.count == e.count);
        VORTEX_CHECK(a.has_rate == e.has_rate);
        VORTEX_CHECK(a.is_filled == e.is_filled);
        VORTEX_CHECK(a.first_timestamp == e.first_timestamp);
        VORTEX_CHECK(a.last_timestamp == e.last_timestamp);
        VORTEX_CHECK(approx_eq(a.sum, e.sum, eps));
        VORTEX_CHECK(approx_eq(a.avg, e.avg, eps));
        VORTEX_CHECK(approx_eq(a.min, e.min, eps));
        VORTEX_CHECK(approx_eq(a.max, e.max, eps));
        VORTEX_CHECK(approx_eq(a.rate, e.rate, eps));
        VORTEX_CHECK(approx_eq(a.first_value, e.first_value, eps));
        VORTEX_CHECK(approx_eq(a.last_value, e.last_value, eps));
    }
}

} // namespace

// ============================================================================
// Test 1: Codecs, Neumaier Precision & WindowAccumulator Monoid Associativity
// ============================================================================

void test_codecs_and_window_accumulator_monoid() {
    std::cout << "[TEST] Running test_codecs_and_window_accumulator_monoid..." << std::endl;

    // 1. Float64LE codec roundtrip (normals, negative zero, inf, NaN, subnormal)
    const double test_doubles[] = {
        0.0, -0.0, 1.0, -42.125, 1e-308, 1.7976931348623157e+308,
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()
    };
    for (double d : test_doubles) {
        std::string enc = vortex::encode_float64_le(d);
        VORTEX_CHECK(enc.size() == 8);
        double dec = 0.0;
        VORTEX_CHECK(vortex::decode_float64_le(enc, dec));
        if (std::isnan(d)) {
            VORTEX_CHECK(std::isnan(dec));
        } else {
            VORTEX_CHECK(dec == d);
        }
    }
    double dummy = 0.0;
    VORTEX_CHECK(!vortex::decode_float64_le("short", dummy));

    // 2. Float32LE codec roundtrip
    {
        std::string enc32 = vortex::encode_float32_le(-19.5f);
        VORTEX_CHECK(enc32.size() == 4);
        double dec32 = 0.0;
        VORTEX_CHECK(vortex::decode_float32_le(enc32, dec32));
        VORTEX_CHECK(approx_eq(dec32, -19.5));
        VORTEX_CHECK(!vortex::decode_float32_le("123", dec32));
    }

    // 3. ASCII decimal codec
    {
        double v = 0.0;
        VORTEX_CHECK(vortex::decode_ascii_double("  -123.456e2 \n", v));
        VORTEX_CHECK(approx_eq(v, -12345.6));
        VORTEX_CHECK(!vortex::decode_ascii_double("", v));
        VORTEX_CHECK(!vortex::decode_ascii_double("   ", v));
        VORTEX_CHECK(!vortex::decode_ascii_double("12.34abc", v));
        VORTEX_CHECK(!vortex::decode_ascii_double("1e9999", v));
    }

    // 4. Neumaier compensated summation eliminates catastrophic cancellation
    {
        vortex::WindowAccumulator acc;
        acc.add(1, 1.0e16);
        for (uint64_t i = 0; i < 10000; ++i) {
            acc.add(2 + i, 1.0);
        }
        acc.add(20000, -1.0e16);
        // Naive double summation yields 0.0; Neumaier recovers exact 10000.0
        VORTEX_CHECK(approx_eq(acc.sum(), 10000.0, 1e-9));
        VORTEX_CHECK(acc.count() == 10002);
    }

    // 5. Monoid associativity including counter resets at pane boundaries
    {
        const std::vector<vortex::DataPoint> pts = {
            {1000, 10.0},
            {2000, 25.0},
            {3000, 40.0},   // Pane A ends at 40.0
            {4000, 5.0},    // Counter reset across A -> B boundary! (+5.0)
            {5000, 18.0},   // (+13.0)
            {6000, 2.0},    // Counter reset inside Pane B! (+2.0)
            {7000, 12.0},   // Pane B ends at 12.0 (+10.0)
            {8000, 32.0},   // Pane C starts above 12.0 (+20.0)
            {9000, 52.0}    // (+20.0)
        };

        vortex::WindowAccumulator seq, pa, pb, pc;
        for (const auto& p : pts) seq.add(p.timestamp, p.value);
        for (size_t i = 0; i < 3; ++i) pa.add(pts[i].timestamp, pts[i].value);
        for (size_t i = 3; i < 7; ++i) pb.add(pts[i].timestamp, pts[i].value);
        for (size_t i = 7; i < 9; ++i) pc.add(pts[i].timestamp, pts[i].value);

        const auto left_assoc =
            vortex::WindowAccumulator::merge(vortex::WindowAccumulator::merge(pa, pb), pc);
        const auto right_assoc =
            vortex::WindowAccumulator::merge(pa, vortex::WindowAccumulator::merge(pb, pc));

        // Total counter increase: (25-10) + (40-25) + 5 + (18-5) + 2 + (12-2) + (32-12) + (52-32) = 100.0
        // Linear slope: (52 - 10) / ((9000 - 1000) / 1000) = 42 / 8 = 5.25
        // Counter rate: 100 / 8 = 12.5
        bool has_r1 = false, has_r2 = false, has_r3 = false;
        VORTEX_CHECK(approx_eq(seq.counter_increase(), 100.0));
        VORTEX_CHECK(approx_eq(left_assoc.counter_increase(), 100.0));
        VORTEX_CHECK(approx_eq(right_assoc.counter_increase(), 100.0));

        VORTEX_CHECK(approx_eq(seq.rate(1000.0, vortex::RateMode::LinearSlope, &has_r1), 5.25));
        VORTEX_CHECK(approx_eq(left_assoc.rate(1000.0, vortex::RateMode::LinearSlope, &has_r2), 5.25));
        VORTEX_CHECK(approx_eq(right_assoc.rate(1000.0, vortex::RateMode::LinearSlope, &has_r3), 5.25));
        VORTEX_CHECK(has_r1 && has_r2 && has_r3);

        VORTEX_CHECK(approx_eq(seq.rate(1000.0, vortex::RateMode::CounterResetAware), 12.5));
        VORTEX_CHECK(approx_eq(left_assoc.rate(1000.0, vortex::RateMode::CounterResetAware), 12.5));
        VORTEX_CHECK(approx_eq(right_assoc.rate(1000.0, vortex::RateMode::CounterResetAware), 12.5));

        VORTEX_CHECK(left_assoc.count() == seq.count());
        VORTEX_CHECK(approx_eq(left_assoc.sum(), seq.sum()));
        VORTEX_CHECK(approx_eq(left_assoc.avg(), seq.avg()));
        VORTEX_CHECK(approx_eq(left_assoc.min(), seq.min()));
        VORTEX_CHECK(approx_eq(left_assoc.max(), seq.max()));
    }

    // 6. Single-point / zero-dt RATE and NaN propagation
    {
        vortex::WindowAccumulator acc;
        acc.add(100, 5.0);
        bool has_rate = true;
        VORTEX_CHECK(acc.rate(1.0, vortex::RateMode::LinearSlope, &has_rate) == 0.0);
        VORTEX_CHECK(!has_rate);

        // Same timestamp -> dt == 0 -> has_rate == false
        acc.add(100, 15.0);
        VORTEX_CHECK(acc.rate(1.0, vortex::RateMode::LinearSlope, &has_rate) == 0.0);
        VORTEX_CHECK(!has_rate);

        // NaN propagate
        vortex::WindowAccumulator nan_acc;
        nan_acc.add(10, 1.0, vortex::NaNPolicy::Propagate);
        nan_acc.add(20, std::numeric_limits<double>::quiet_NaN(), vortex::NaNPolicy::Propagate);
        nan_acc.add(30, 5.0, vortex::NaNPolicy::Propagate);
        VORTEX_CHECK(nan_acc.count() == 3);
        VORTEX_CHECK(nan_acc.has_nan());
        VORTEX_CHECK(std::isnan(nan_acc.sum()));
        VORTEX_CHECK(std::isnan(nan_acc.avg()));
        VORTEX_CHECK(std::isnan(nan_acc.min()));
        VORTEX_CHECK(std::isnan(nan_acc.max()));
        VORTEX_CHECK(std::isnan(nan_acc.rate(1.0)));
    }

    VORTEX_CHECK(std::string(vortex::aggregation_type_name(vortex::AggregationType::Sum)) == "SUM");
    VORTEX_CHECK(std::string(vortex::aggregation_type_name(vortex::AggregationType::Rate)) == "RATE");

    std::cout << "[PASS] test_codecs_and_window_accumulator_monoid" << std::endl;
}

// ============================================================================
// Test 2: Tumbling Windows, Alignment, Gap-Fill Policies & UINT64_MAX Safety
// ============================================================================

void test_tumbling_windows_and_fill_policies() {
    std::cout << "[TEST] Running test_tumbling_windows_and_fill_policies..." << std::endl;

    // 1. Tumbling 10-second windows (in nanoseconds) with gaps
    constexpr vortex::Timestamp kSec = 1'000'000'000ULL;
    const std::vector<vortex::DataPoint> pts = {
        {12 * kSec, 10.0},
        {15 * kSec, 20.0},
        {18 * kSec, 40.0},
        // Bucket [20s, 30s) empty
        // Bucket [30s, 40s) empty
        {40 * kSec, 100.0},
        {45 * kSec, 50.0}
    };

    // 1a. FillPolicy::Skip (default)
    {
        auto opts = vortex::RollupOptions::tumbling(10 * kSec, 0, static_cast<double>(kSec));
        std::vector<vortex::RollupBucket> buckets;
        vortex::RollupTrace trace{};
        VORTEX_CHECK(vortex::downsample(7, pts, opts, buckets, &trace).ok());

        VORTEX_CHECK(buckets.size() == 2);
        VORTEX_CHECK(trace.points_processed == 5);
        VORTEX_CHECK(trace.buckets_emitted == 2);
        VORTEX_CHECK(trace.buckets_filled == 0);

        // Bucket 0: [10s, 20s) -> values 10, 20, 40 at t=12s, 15s, 18s
        VORTEX_CHECK(buckets[0].series_id == 7);
        VORTEX_CHECK(buckets[0].window_start == 10 * kSec);
        VORTEX_CHECK(buckets[0].window_end == 20 * kSec);
        VORTEX_CHECK(buckets[0].count == 3);
        VORTEX_CHECK(approx_eq(buckets[0].sum, 70.0));
        VORTEX_CHECK(approx_eq(buckets[0].avg, 70.0 / 3.0));
        VORTEX_CHECK(approx_eq(buckets[0].min, 10.0));
        VORTEX_CHECK(approx_eq(buckets[0].max, 40.0));
        VORTEX_CHECK(buckets[0].has_rate);
        VORTEX_CHECK(approx_eq(buckets[0].rate, (40.0 - 10.0) / 6.0)); // 5.0 / sec

        // Bucket 1: [40s, 50s) -> values 100, 50 at t=40s, 45s -> negative slope -10.0 / sec
        VORTEX_CHECK(buckets[1].window_start == 40 * kSec);
        VORTEX_CHECK(buckets[1].window_end == 50 * kSec);
        VORTEX_CHECK(buckets[1].count == 2);
        VORTEX_CHECK(approx_eq(buckets[1].sum, 150.0));
        VORTEX_CHECK(approx_eq(buckets[1].avg, 75.0));
        VORTEX_CHECK(approx_eq(buckets[1].min, 50.0));
        VORTEX_CHECK(approx_eq(buckets[1].max, 100.0));
        VORTEX_CHECK(approx_eq(buckets[1].rate, -10.0));
        VORTEX_CHECK(approx_eq(buckets[1].metric(vortex::AggregationType::Rate), -10.0));
        VORTEX_CHECK(approx_eq(buckets[1].metric(vortex::AggregationType::Count), 2.0));
    }

    // 1b. FillPolicy::CarryForward (LOCF) over explicit range [0s, 60s) -> 6 buckets
    {
        auto opts = vortex::RollupOptions::tumbling(10 * kSec, 0, static_cast<double>(kSec));
        opts.fill_policy = vortex::FillPolicy::CarryForward;

        vortex::RollupAggregator agg(7, opts);
        VORTEX_CHECK(agg.init().ok());
        agg.set_range_bounds(0, 60 * kSec, /*end_inclusive=*/false);

        std::vector<vortex::RollupBucket> buckets;
        VORTEX_CHECK(agg.add_batch(pts, buckets).ok());
        VORTEX_CHECK(agg.finish(buckets).ok());

        VORTEX_CHECK(buckets.size() == 6);
        // [0s, 10s): leading empty -> NaN
        VORTEX_CHECK(buckets[0].window_start == 0 && buckets[0].is_filled && buckets[0].count == 0);
        VORTEX_CHECK(std::isnan(buckets[0].avg));
        // [10s, 20s): real -> last_value = 40.0
        VORTEX_CHECK(!buckets[1].is_filled && buckets[1].count == 3);
        // [20s, 30s) & [30s, 40s): carried forward = 40.0
        VORTEX_CHECK(buckets[2].is_filled && approx_eq(buckets[2].avg, 40.0));
        VORTEX_CHECK(buckets[3].is_filled && approx_eq(buckets[3].min, 40.0));
        // [40s, 50s): real -> last_value = 50.0
        VORTEX_CHECK(!buckets[4].is_filled && buckets[4].count == 2);
        // [50s, 60s): trailing carried forward = 50.0
        VORTEX_CHECK(buckets[5].is_filled && approx_eq(buckets[5].max, 50.0));
        VORTEX_CHECK(agg.trace().buckets_filled == 4);
    }

    // 1c. FillPolicy::Zero & FillPolicy::NaN on completely empty stream with bounds
    {
        auto opts = vortex::RollupOptions::tumbling(100);
        opts.fill_policy = vortex::FillPolicy::Zero;
        vortex::RollupAggregator agg(1, opts);
        VORTEX_CHECK(agg.init().ok());
        agg.set_range_bounds(0, 300, /*end_inclusive=*/false);
        std::vector<vortex::RollupBucket> buckets;
        VORTEX_CHECK(agg.finish(buckets).ok());
        VORTEX_CHECK(buckets.size() == 3);
        for (size_t i = 0; i < 3; ++i) {
            VORTEX_CHECK(buckets[i].is_filled && buckets[i].count == 0 && buckets[i].sum == 0.0);
        }

        opts.fill_policy = vortex::FillPolicy::NaN;
        vortex::RollupAggregator nan_agg(1, opts);
        VORTEX_CHECK(nan_agg.init().ok());
        nan_agg.set_range_bounds(0, 200, /*end_inclusive=*/false);
        buckets.clear();
        VORTEX_CHECK(nan_agg.finish(buckets).ok());
        VORTEX_CHECK(buckets.size() == 2);
        VORTEX_CHECK(std::isnan(buckets[0].sum) && std::isnan(buckets[1].avg));
    }

    // 2. Custom alignment_offset and UINT64_MAX saturation safety
    {
        auto opts = vortex::RollupOptions::tumbling(100, /*alignment_offset=*/50, 1.0);
        std::vector<vortex::DataPoint> shifted = {{55, 2.0}, {149, 4.0}, {150, 10.0}};
        std::vector<vortex::RollupBucket> buckets;
        VORTEX_CHECK(vortex::downsample(3, shifted, opts, buckets).ok());
        VORTEX_CHECK(buckets.size() == 2);
        VORTEX_CHECK(buckets[0].window_start == 50 && buckets[0].window_end == 150);
        VORTEX_CHECK(approx_eq(buckets[0].sum, 6.0));
        VORTEX_CHECK(buckets[1].window_start == 150 && buckets[1].window_end == 250);
        VORTEX_CHECK(approx_eq(buckets[1].sum, 10.0));

        // Near UINT64_MAX timestamps must not wrap or underflow
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        auto high_opts = vortex::RollupOptions::tumbling(1000, 0, 1.0);
        std::vector<vortex::DataPoint> high_pts = {{kMax - 5, 11.0}, {kMax, 21.0}};
        buckets.clear();
        VORTEX_CHECK(vortex::downsample(9, high_pts, high_opts, buckets).ok());
        VORTEX_CHECK(buckets.size() == 1);
        VORTEX_CHECK(buckets[0].window_end == kMax);
        VORTEX_CHECK(buckets[0].count == 2);
        VORTEX_CHECK(approx_eq(buckets[0].sum, 32.0));
        VORTEX_CHECK(approx_eq(buckets[0].rate, 2.0));
    }

    std::cout << "[PASS] test_tumbling_windows_and_fill_policies" << std::endl;
}

// ============================================================================
// Test 3: Sliding Windows (SWAG + Sparse Panes) vs Brute-Force Oracle
// ============================================================================

void test_sliding_windows_and_brute_force_oracle() {
    std::cout << "[TEST] Running test_sliding_windows_and_brute_force_oracle..." << std::endl;

    // Generate bursty + sparse + counter-resetting telemetry stream
    std::vector<vortex::DataPoint> stream;
    vortex::Timestamp t = 0;
    double val = 10.0;
    for (int i = 0; i < 400; ++i) {
        if (i == 120) {
            t += 500; // Huge empty gap to test O(1) sparse gap jump
        } else if (i == 260) {
            t += 230;
        } else {
            t += static_cast<vortex::Timestamp>(1 + (i % 7));
        }
        // Inject periodic counter resets + fluctuating values
        if (i % 37 == 0) {
            val = 3.0;
        } else {
            val += 1.25 + static_cast<double>(i % 5) * 0.5;
        }
        stream.push_back(vortex::DataPoint{t, val});
    }

    // Test matrix: divisible, non-divisible, and coprime (W, S) pairs x both RateModes
    struct Case {
        vortex::Timestamp W;
        vortex::Timestamp S;
        vortex::RateMode mode;
    };
    const Case cases[] = {
        {60, 10, vortex::RateMode::LinearSlope},
        {60, 10, vortex::RateMode::CounterResetAware},
        {10, 4, vortex::RateMode::LinearSlope},
        {10, 4, vortex::RateMode::CounterResetAware},
        {17, 5, vortex::RateMode::LinearSlope},      // Coprime: gcd(17, 5) == 1
        {17, 5, vortex::RateMode::CounterResetAware},
        {25, 15, vortex::RateMode::LinearSlope},     // gcd(25, 15) == 5, S > W/2
        {100, 7, vortex::RateMode::CounterResetAware}
    };

    for (const auto& c : cases) {
        auto opts = vortex::RollupOptions::sliding(c.W, c.S, 0, 10.0);
        opts.rate_mode = c.mode;

        std::vector<vortex::RollupBucket> actual;
        VORTEX_CHECK(vortex::downsample(42, stream, opts, actual).ok());
        const auto expected = brute_force_rollup(42, stream, opts);
        verify_buckets_equal(actual, expected, 1e-8);
    }

    // Test sliding window with require_full_window + FillPolicy::Zero + range bounds
    {
        auto opts = vortex::RollupOptions::sliding(60, 10, 0, 1.0);
        opts.require_full_window = true;
        opts.fill_policy = vortex::FillPolicy::Zero;

        vortex::RollupAggregator agg(5, opts);
        VORTEX_CHECK(agg.init().ok());
        agg.set_range_bounds(100, 200, /*end_inclusive=*/false); // [100, 200)

        // Points only at 105 and 185 (middle window [110, 170) is empty!)
        std::vector<vortex::DataPoint> sparse = {{105, 12.0}, {185, 24.0}};
        std::vector<vortex::RollupBucket> buckets;
        VORTEX_CHECK(agg.add_batch(sparse, buckets).ok());
        VORTEX_CHECK(agg.finish(buckets).ok());

        // Full windows inside [100, 200): [100,160), [110,170), [120,180), [130,190), [140,200)
        VORTEX_CHECK(buckets.size() == 5);
        VORTEX_CHECK(buckets[0].window_start == 100 && buckets[0].window_end == 160);
        VORTEX_CHECK(!buckets[0].is_filled && buckets[0].count == 1 && approx_eq(buckets[0].sum, 12.0));

        VORTEX_CHECK(buckets[1].window_start == 110 && buckets[1].window_end == 170);
        VORTEX_CHECK(buckets[1].is_filled && buckets[1].count == 0 && approx_eq(buckets[1].sum, 0.0));

        VORTEX_CHECK(buckets[2].window_start == 120 && buckets[2].window_end == 180);
        VORTEX_CHECK(buckets[2].is_filled && buckets[2].count == 0);

        VORTEX_CHECK(buckets[3].window_start == 130 && buckets[3].window_end == 190);
        VORTEX_CHECK(!buckets[3].is_filled && buckets[3].count == 1 && approx_eq(buckets[3].sum, 24.0));

        VORTEX_CHECK(buckets[4].window_start == 140 && buckets[4].window_end == 200);
        VORTEX_CHECK(!buckets[4].is_filled && buckets[4].count == 1 && approx_eq(buckets[4].sum, 24.0));
    }

    // Huge billion-tick gap with FillPolicy::Skip must complete instantaneously (O(1) gap jump)
    {
        auto opts = vortex::RollupOptions::sliding(100, 10, 0, 1.0);
        std::vector<vortex::DataPoint> huge_gap = {
            {50, 1.0},
            {10'000'000'050ULL, 2.0}
        };
        std::vector<vortex::RollupBucket> buckets;
        VORTEX_CHECK(vortex::downsample(1, huge_gap, opts, buckets).ok());
        // t=50 overlaps [0,100)..[50,150) => 6 windows; t=10^10+50 overlaps 10 windows => 16 total
        VORTEX_CHECK(buckets.size() == 16);
        VORTEX_CHECK(buckets.front().window_start == 0);
        VORTEX_CHECK(buckets.back().window_start == 10'000'000'050ULL);
    }

    std::cout << "[PASS] test_sliding_windows_and_brute_force_oracle" << std::endl;
}

// ============================================================================
// Test 4: Full LSM RollupEngine Integration, MVCC Snapshots & Materialization
// ============================================================================

void test_lsm_rollup_engine_and_mvcc_isolation() {
    std::cout << "[TEST] Running test_lsm_rollup_engine_and_mvcc_isolation..." << std::endl;

    const auto dir = fresh_test_dir("lsm_rollup");

    vortex::BlockCacheOptions cache_opts;
    cache_opts.capacity_bytes = 4ULL * 1024ULL * 1024ULL;
    cache_opts.num_shards = 4;
    auto block_cache = std::make_shared<vortex::BlockCache>(cache_opts);

    vortex::CompactionOptions comp_opts;
    comp_opts.data_dir = dir;
    comp_opts.strategy = vortex::CompactionStrategy::Levelled;
    comp_opts.num_levels = 4;
    comp_opts.l0_compaction_trigger = 100;
    comp_opts.enable_background_compaction = false;
    comp_opts.sstable_options.block_size = 512;
    comp_opts.sstable_options.index_block_size = 512;
    comp_opts.sstable_options.block_cache = block_cache;
    comp_opts.sstable_options.cache_index_blocks = true;

    vortex::CompactionEngine compaction(comp_opts);

    vortex::FlushCoordinatorOptions flush_opts;
    flush_opts.max_memtable_bytes = 64ULL * 1024ULL * 1024ULL;
    vortex::FlushCoordinator coordinator(flush_opts, compaction.make_flush_callback());

    // 1. Seed L1 SSTable (seq 1..50) via FlushCoordinator -> L0 -> L1 compaction:
    //    series 10: t = 0, 10, ..., 290 (30 pts), Float64LE values = 10.0 + i
    //    series 20: t = 0, 10, ..., 190 (20 pts), Float64LE values = 100.0
    for (uint64_t i = 0; i < 30; ++i) {
        const vortex::Timestamp ts = i * 10;
        VORTEX_CHECK(coordinator.put(10, ts, vortex::encode_float64_le(10.0 + static_cast<double>(i))).ok());
    }
    for (uint64_t i = 0; i < 20; ++i) {
        const vortex::Timestamp ts = i * 10;
        VORTEX_CHECK(coordinator.put(20, ts, vortex::encode_float64_le(100.0)).ok());
    }
    const uint64_t snapshot_seq_l1 = coordinator.latest_sequence();
    VORTEX_CHECK(snapshot_seq_l1 == 50);

    VORTEX_CHECK(coordinator.freeze_active().ok());
    VORTEX_CHECK(coordinator.wait_for_flush().ok());
    VORTEX_CHECK(compaction.compact_level(0, nullptr, true).ok());
    VORTEX_CHECK(compaction.level_file_count(1) >= 1);

    // 2. Seed L0 SSTable (seq 51..52) via FlushCoordinator freeze + flush:
    //    overwrite series 10, ts=50 from 15.0 -> 115.0; delete series 10, ts=60
    VORTEX_CHECK(coordinator.put(10, 50, vortex::encode_float64_le(115.0)).ok());
    VORTEX_CHECK(coordinator.remove(10, 60).ok());
    VORTEX_CHECK(coordinator.freeze_active().ok());
    VORTEX_CHECK(coordinator.wait_for_flush().ok());
    VORTEX_CHECK(compaction.level_file_count(0) == 1);

    // 3. Keep live writes in Active MemTable (seq 53..58):
    //    overwrite series 10, ts=290 -> 99.0; series 30 AsciiDecimal; series 40 Float32LE
    VORTEX_CHECK(coordinator.put(10, 290, vortex::encode_float64_le(99.0)).ok());
    VORTEX_CHECK(coordinator.put(30, 0, "10.5").ok());
    VORTEX_CHECK(coordinator.put(30, 50, "20.5").ok());
    VORTEX_CHECK(coordinator.put(30, 99, "30.5").ok());
    VORTEX_CHECK(coordinator.put(40, 0, vortex::encode_float32_le(2.5f)).ok());
    VORTEX_CHECK(coordinator.put(40, 10, vortex::encode_float32_le(7.5f)).ok());

    block_cache->clear();
    block_cache->reset_stats();

    vortex::QueryEngine query(&coordinator, &compaction, block_cache);
    vortex::RollupEngine rollup(&query);

    // 1. Latest state rollup on series 10 across [0, 300) with 100-unit tumbling windows
    {
        vortex::RollupQueryOptions qopts;
        qopts.rollup = vortex::RollupOptions::tumbling(100, 0, 10.0);
        qopts.end_inclusive = false;
        // Default fill_cache == false -> must NOT populate block cache!
        VORTEX_CHECK(!qopts.read_options.fill_cache);

        std::vector<vortex::RollupBucket> buckets;
        vortex::RollupTrace trace{};
        VORTEX_CHECK(rollup.rollup_series(10, 0, 300, qopts, buckets, &trace).ok());

        VORTEX_CHECK(buckets.size() == 3);
        VORTEX_CHECK(block_cache->usage_bytes() == 0); // Verified zero cache pollution!

        // Window [0, 100): original 10..19 (sum=145), ts=50 overwritten 15->115 (+100), ts=60 deleted (-16)
        // Expected count = 9, sum = 145 + 100 - 16 = 229, min = 10, max = 115
        VORTEX_CHECK(buckets[0].window_start == 0 && buckets[0].window_end == 100);
        VORTEX_CHECK(buckets[0].count == 9);
        VORTEX_CHECK(approx_eq(buckets[0].sum, 229.0));
        VORTEX_CHECK(approx_eq(buckets[0].min, 10.0));
        VORTEX_CHECK(approx_eq(buckets[0].max, 115.0));

        // Window [100, 200): untouched 20..29 -> count=10, sum=245, rate=(29-20)/((190-100)/10)=1.0
        VORTEX_CHECK(buckets[1].count == 10);
        VORTEX_CHECK(approx_eq(buckets[1].sum, 245.0));
        VORTEX_CHECK(approx_eq(buckets[1].rate, 1.0));

        // Window [200, 300): 30..38 + ts=290 overwritten 39->99 (+60) -> sum=345+60=405, max=99
        VORTEX_CHECK(buckets[2].count == 10);
        VORTEX_CHECK(approx_eq(buckets[2].sum, 405.0));
        VORTEX_CHECK(approx_eq(buckets[2].max, 99.0));
    }

    // 2. Historical MVCC snapshot rollup (snapshot_sequence = snapshot_seq_l1) sees original L1 values ONLY!
    {
        vortex::RollupQueryOptions qopts;
        qopts.rollup = vortex::RollupOptions::tumbling(100, 0, 10.0);
        qopts.read_options.snapshot_sequence = snapshot_seq_l1;
        qopts.end_inclusive = false;

        std::vector<vortex::RollupBucket> buckets;
        VORTEX_CHECK(rollup.rollup_series(10, 0, 300, qopts, buckets).ok());

        VORTEX_CHECK(buckets.size() == 3);
        VORTEX_CHECK(buckets[0].count == 10 && approx_eq(buckets[0].sum, 145.0));
        VORTEX_CHECK(buckets[1].count == 10 && approx_eq(buckets[1].sum, 245.0));
        VORTEX_CHECK(buckets[2].count == 10 && approx_eq(buckets[2].sum, 345.0));
    }

    // 3. AsciiDecimal, Float32LE, and Custom encodings
    {
        vortex::RollupQueryOptions ascii_opts;
        ascii_opts.rollup = vortex::RollupOptions::tumbling(100, 0, 1.0);
        ascii_opts.encoding = vortex::ValueEncoding::AsciiDecimal;
        std::vector<vortex::RollupBucket> buckets;
        VORTEX_CHECK(rollup.rollup_series(30, 0, 100, ascii_opts, buckets).ok());
        VORTEX_CHECK(buckets.size() == 1);
        VORTEX_CHECK(buckets[0].count == 3 && approx_eq(buckets[0].sum, 61.5));

        vortex::RollupQueryOptions f32_opts;
        f32_opts.rollup = vortex::RollupOptions::tumbling(100, 0, 1.0);
        f32_opts.encoding = vortex::ValueEncoding::Float32LE;
        VORTEX_CHECK(rollup.rollup_series(40, 0, 100, f32_opts, buckets).ok());
        VORTEX_CHECK(buckets.size() == 1);
        VORTEX_CHECK(buckets[0].count == 2 && approx_eq(buckets[0].avg, 5.0));

        vortex::RollupQueryOptions custom_opts;
        custom_opts.rollup = vortex::RollupOptions::tumbling(100, 0, 1.0);
        custom_opts.encoding = vortex::ValueEncoding::Custom;
        custom_opts.custom_decoder = [](std::string_view raw, double& out) {
            double v = 0.0;
            if (!vortex::decode_ascii_double(raw, v)) return false;
            out = v * 2.0; // scale by 2x
            return true;
        };
        VORTEX_CHECK(rollup.rollup_series(30, 0, 100, custom_opts, buckets).ok());
        VORTEX_CHECK(buckets.size() == 1 && approx_eq(buckets[0].sum, 123.0));
    }

    // 4. Multi-series snapshot rollup & single-pass rollup_range
    {
        vortex::RollupQueryOptions qopts;
        qopts.rollup = vortex::RollupOptions::tumbling(100, 0, 1.0);
        qopts.end_inclusive = false;

        std::vector<vortex::RollupBucket> multi_buckets;
        VORTEX_CHECK(rollup.rollup_multi_series({10, 20}, 0, 300, qopts, multi_buckets).ok());
        // series 10 -> 3 buckets, series 20 -> 2 buckets ([0,100), [100,200))
        VORTEX_CHECK(multi_buckets.size() == 5);
        VORTEX_CHECK(multi_buckets[0].series_id == 10 && multi_buckets[3].series_id == 20);
        VORTEX_CHECK(approx_eq(multi_buckets[3].avg, 100.0));
        VORTEX_CHECK(approx_eq(multi_buckets[4].sum, 1000.0));

        std::vector<vortex::RollupBucket> range_buckets;
        VORTEX_CHECK(rollup.rollup_range(
            vortex::UserKey{10, 0}, vortex::UserKey{20, 299}, qopts, range_buckets).ok());
        VORTEX_CHECK(range_buckets.size() == 5);
        VORTEX_CHECK(approx_eq(range_buckets[0].sum, 229.0));
        VORTEX_CHECK(approx_eq(range_buckets[4].sum, 1000.0));
    }

    // 5. Streaming visitor early stop & materialized downsample_to_memtable
    {
        vortex::RollupQueryOptions qopts;
        qopts.rollup = vortex::RollupOptions::tumbling(100, 0, 1.0);
        qopts.end_inclusive = false;

        size_t seen = 0;
        VORTEX_CHECK(rollup.rollup_series_each(
            10, 0, 300, qopts,
            [&](const vortex::RollupBucket&) {
                ++seen;
                return seen < 2; // stop after 2 buckets
            }).ok());
        VORTEX_CHECK(seen == 2);

        // Materialize MAX rollup of series 10 -> target series 1010
        vortex::SkipListMemTable downsampled_mem;
        uint64_t written = 0;
        VORTEX_CHECK(rollup.downsample_to_memtable(
            10, 1010, 0, 300, vortex::AggregationType::Max, qopts, downsampled_mem, 500, &written).ok());
        VORTEX_CHECK(written == 3);

        std::string raw;
        double v = 0.0;
        VORTEX_CHECK(downsampled_mem.get(1010, 0, raw) && vortex::decode_float64_le(raw, v));
        VORTEX_CHECK(approx_eq(v, 115.0));
        VORTEX_CHECK(downsampled_mem.get(1010, 100, raw) && vortex::decode_float64_le(raw, v));
        VORTEX_CHECK(approx_eq(v, 29.0));
        VORTEX_CHECK(downsampled_mem.get(1010, 200, raw) && vortex::decode_float64_le(raw, v));
        VORTEX_CHECK(approx_eq(v, 99.0));
    }

    const auto stats = rollup.stats();
    VORTEX_CHECK(stats.rollup_queries >= 7);
    VORTEX_CHECK(stats.points_aggregated > 0);
    VORTEX_CHECK(stats.buckets_emitted > 0);

    coordinator.shutdown();
    compaction.shutdown();
    std::cout << "[PASS] test_lsm_rollup_engine_and_mvcc_isolation" << std::endl;
}

// ============================================================================
// Test 5: Gorilla Compressed Stream Downsampling & Re-Encoding Roundtrip
// ============================================================================

void test_gorilla_compression_rollup_roundtrip() {
    std::cout << "[TEST] Running test_gorilla_compression_rollup_roundtrip..." << std::endl;

    constexpr size_t kPoints = 50000;
    constexpr vortex::Timestamp kStepMs = 100; // 10 Hz
    std::vector<vortex::DataPoint> raw_points;
    raw_points.reserve(kPoints);

    vortex::GorillaTimestampEncoder ts_enc;
    vortex::GorillaValueEncoder val_enc;

    const vortex::Timestamp base_ts = 1'700'000'000'000ULL;
    for (size_t i = 0; i < kPoints; ++i) {
        const vortex::Timestamp ts = base_ts + static_cast<vortex::Timestamp>(i) * kStepMs;
        const double val = 22.5 + 3.0 * std::sin(static_cast<double>(i) * 0.01) +
                           static_cast<double>(i % 10) * 0.05;
        raw_points.push_back(vortex::DataPoint{ts, val});
        ts_enc.add_timestamp(static_cast<int64_t>(ts));
        val_enc.add_value(val);
    }

    const auto enc_ts = ts_enc.finish();
    const auto enc_val = val_enc.finish();

    // Sliding 10s window / 5s slide directly from Gorilla-compressed bytes
    auto opts = vortex::RollupOptions::sliding(10000, 5000, base_ts, 1000.0);
    std::vector<vortex::RollupBucket> gorilla_buckets;
    std::vector<vortex::RollupBucket> raw_buckets;

    VORTEX_CHECK(vortex::downsample_gorilla(88, enc_ts, enc_val, opts, gorilla_buckets).ok());
    VORTEX_CHECK(vortex::downsample(88, raw_points, opts, raw_buckets).ok());
    verify_buckets_equal(gorilla_buckets, raw_buckets, 1e-9);
    VORTEX_CHECK(gorilla_buckets.size() == 1000);

    // Re-encode downsampled AVG stream back into Gorilla format and verify exact roundtrip
    std::vector<uint8_t> rolled_ts_bytes;
    std::vector<uint8_t> rolled_val_bytes;
    VORTEX_CHECK(vortex::encode_rollup_gorilla(
        gorilla_buckets, vortex::AggregationType::Avg, rolled_ts_bytes, rolled_val_bytes).ok());

    std::vector<int64_t> decoded_ts;
    std::vector<double> decoded_vals;
    VORTEX_CHECK(vortex::GorillaTimestampDecoder::decode_all(rolled_ts_bytes, decoded_ts).ok());
    VORTEX_CHECK(vortex::GorillaValueDecoder::decode_all(rolled_val_bytes, decoded_vals).ok());
    VORTEX_CHECK(decoded_ts.size() == gorilla_buckets.size());
    VORTEX_CHECK(decoded_vals.size() == gorilla_buckets.size());

    for (size_t i = 0; i < gorilla_buckets.size(); ++i) {
        VORTEX_CHECK(static_cast<vortex::Timestamp>(decoded_ts[i]) == gorilla_buckets[i].window_start);
        VORTEX_CHECK(decoded_vals[i] == gorilla_buckets[i].avg);
    }

    std::cout << "[PASS] test_gorilla_compression_rollup_roundtrip" << std::endl;
}

// ============================================================================
// Test 6: Error Handling, Validation, NaN Policies & Edge Cases
// ============================================================================

void test_error_handling_and_edge_cases() {
    std::cout << "[TEST] Running test_error_handling_and_edge_cases..." << std::endl;

    std::vector<vortex::RollupBucket> buckets;

    // 1. Invalid RollupOptions
    {
        vortex::RollupOptions bad;
        bad.window_size = 0;
        VORTEX_CHECK(bad.validate().code() == vortex::StatusCode::InvalidArgument);

        bad = vortex::RollupOptions::sliding(100, 150);
        VORTEX_CHECK(bad.validate().code() == vortex::StatusCode::InvalidArgument);

        bad = vortex::RollupOptions::tumbling(100, 0, 0.0);
        VORTEX_CHECK(bad.validate().code() == vortex::StatusCode::InvalidArgument);

        bad = vortex::RollupOptions::tumbling(100, 0, std::numeric_limits<double>::quiet_NaN());
        VORTEX_CHECK(bad.validate().code() == vortex::StatusCode::InvalidArgument);
    }

    // 2. Non-monotonic timestamp and pre-alignment timestamp rejection
    {
        auto opts = vortex::RollupOptions::tumbling(100, 50);
        std::vector<vortex::DataPoint> out_of_order = {{100, 1.0}, {120, 2.0}, {110, 3.0}};
        VORTEX_CHECK(vortex::downsample(1, out_of_order, opts, buckets).code() ==
                     vortex::StatusCode::InvalidArgument);

        std::vector<vortex::DataPoint> pre_origin = {{40, 1.0}};
        VORTEX_CHECK(vortex::downsample(1, pre_origin, opts, buckets).code() ==
                     vortex::StatusCode::InvalidArgument);
    }

    // 3. NaNPolicy::Fail vs NaNPolicy::Ignore (all-NaN stream)
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<vortex::DataPoint> nan_pts = {{10, qnan}, {20, qnan}};

        auto ignore_opts = vortex::RollupOptions::tumbling(100);
        ignore_opts.nan_policy = vortex::NaNPolicy::Ignore;
        vortex::RollupTrace trace{};
        VORTEX_CHECK(vortex::downsample(1, nan_pts, ignore_opts, buckets, &trace).ok());
        VORTEX_CHECK(buckets.empty());
        VORTEX_CHECK(trace.points_processed == 2 && trace.points_skipped_nan == 2);

        auto fail_opts = vortex::RollupOptions::tumbling(100);
        fail_opts.nan_policy = vortex::NaNPolicy::Fail;
        VORTEX_CHECK(vortex::downsample(1, nan_pts, fail_opts, buckets).code() ==
                     vortex::StatusCode::Corruption);
    }

    // 4. Corrupted LSM payload handling (fail vs skip_decode_errors)
    {
        auto mem = std::make_shared<vortex::SkipListMemTable>();
        VORTEX_CHECK(mem->put(1, 10, vortex::encode_float64_le(5.0), 1).ok());
        VORTEX_CHECK(mem->put(1, 20, "corrupt_3b", 2).ok());
        VORTEX_CHECK(mem->put(1, 30, vortex::encode_float64_le(15.0), 3).ok());

        vortex::QueryEngineSources sources;
        sources.active_memtable = mem;
        vortex::QueryEngine qe(sources);
        vortex::RollupEngine re(&qe);

        vortex::RollupQueryOptions qopts;
        qopts.rollup = vortex::RollupOptions::tumbling(100);
        qopts.skip_decode_errors = false;
        VORTEX_CHECK(re.rollup_series(1, 0, 100, qopts, buckets).code() ==
                     vortex::StatusCode::Corruption);

        qopts.skip_decode_errors = true;
        vortex::RollupTrace trace{};
        VORTEX_CHECK(re.rollup_series(1, 0, 100, qopts, buckets, &trace).ok());
        VORTEX_CHECK(trace.decode_errors == 1);
        VORTEX_CHECK(buckets.size() == 1 && buckets[0].count == 2 && approx_eq(buckets[0].sum, 20.0));
    }

    // 5. Gorilla count mismatch rejection & aggregator reset() reuse
    {
        vortex::GorillaTimestampEncoder te;
        te.add_timestamp(100);
        te.add_timestamp(200);
        vortex::GorillaValueEncoder ve;
        ve.add_value(1.0);
        VORTEX_CHECK(vortex::downsample_gorilla(
            1, te.finish(), ve.finish(), vortex::RollupOptions::tumbling(100), buckets).code() ==
            vortex::StatusCode::Corruption);

        vortex::RollupAggregator agg(1, vortex::RollupOptions::tumbling(10));
        VORTEX_CHECK(agg.init().ok());
        buckets.clear();
        VORTEX_CHECK(agg.add(5, 10.0, buckets).ok());
        VORTEX_CHECK(agg.finish(buckets).ok());
        VORTEX_CHECK(buckets.size() == 1);
        // Adding after finish without reset fails cleanly
        VORTEX_CHECK(agg.add(15, 20.0, buckets).code() == vortex::StatusCode::InvalidArgument);
        // Reset allows clean reuse
        agg.reset(2);
        buckets.clear();
        VORTEX_CHECK(agg.add(5, 99.0, buckets).ok());
        VORTEX_CHECK(agg.finish(buckets).ok());
        VORTEX_CHECK(buckets.size() == 1 && buckets[0].series_id == 2 && approx_eq(buckets[0].sum, 99.0));
    }

    std::cout << "[PASS] test_error_handling_and_edge_cases" << std::endl;
}

// ============================================================================
// Test 7: Sub-Second Multi-Million Datapoint Downsampling Benchmark
// ============================================================================

void test_subsecond_millions_datapoints_benchmark() {
    std::cout << "[TEST] Running test_subsecond_millions_datapoints_benchmark..." << std::endl;

    constexpr size_t kNumPoints = 2'000'000;
    constexpr vortex::Timestamp kTickNs = 10'000'000ULL;    // 10 ms cadence (100 Hz)
    constexpr vortex::Timestamp kOneSec = 1'000'000'000ULL; // 1 second

    std::vector<vortex::DataPoint> points;
    points.reserve(kNumPoints);
    for (size_t i = 0; i < kNumPoints; ++i) {
        // Linear ramp + periodic wave for deterministic verification
        const double v = static_cast<double>(i % 100) + 0.5;
        points.push_back(vortex::DataPoint{static_cast<vortex::Timestamp>(i) * kTickNs, v});
    }

    // 1. Tumbling 1-second downsampling: 2,000,000 pts -> 20,000 buckets (100 pts/bucket)
    {
        auto opts = vortex::RollupOptions::tumbling(kOneSec, 0, static_cast<double>(kOneSec));
        std::vector<vortex::RollupBucket> buckets;
        vortex::RollupTrace trace{};

        const auto t0 = std::chrono::steady_clock::now();
        VORTEX_CHECK(vortex::downsample(1, points, opts, buckets, &trace).ok());
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        VORTEX_CHECK(buckets.size() == 20'000);
        VORTEX_CHECK(trace.points_processed == kNumPoints);

        // Every 1s bucket has values 0.5, 1.5, ..., 99.5:
        // count = 100, sum = 5000.0, avg = 50.0, min = 0.5, max = 99.5,
        // rate = (99.5 - 0.5) / 0.99s = 100.0 / sec
        uint64_t total_counted = 0;
        for (const auto& b : buckets) {
            total_counted += b.count;
            VORTEX_CHECK(b.count == 100);
            VORTEX_CHECK(approx_eq(b.sum, 5000.0, 1e-9));
            VORTEX_CHECK(approx_eq(b.avg, 50.0, 1e-9));
            VORTEX_CHECK(approx_eq(b.min, 0.5, 1e-9));
            VORTEX_CHECK(approx_eq(b.max, 99.5, 1e-9));
            VORTEX_CHECK(b.has_rate && approx_eq(b.rate, 100.0, 1e-9));
        }
        VORTEX_CHECK(total_counted == kNumPoints);

        const double mpts_per_sec = (static_cast<double>(kNumPoints) / 1e6) / (elapsed_ms / 1000.0);
        std::cout << std::fixed << std::setprecision(2)
                  << "  [BENCH] Tumbling 2,000,000 pts -> " << buckets.size()
                  << " buckets in " << elapsed_ms << " ms ("
                  << mpts_per_sec << " M pts/sec)" << std::endl;

#ifdef NDEBUG
        VORTEX_CHECK(elapsed_ms < 1000.0);
#else
        VORTEX_CHECK(elapsed_ms < 5000.0);
#endif
    }

    // 2. Sliding 60-second / 10-second downsampling (6x overlap): 2,000,000 pts -> 2,000 buckets
    {
        auto opts = vortex::RollupOptions::sliding(
            60 * kOneSec, 10 * kOneSec, 0, static_cast<double>(kOneSec));
        std::vector<vortex::RollupBucket> buckets;
        vortex::RollupTrace trace{};

        const auto t0 = std::chrono::steady_clock::now();
        VORTEX_CHECK(vortex::downsample(1, points, opts, buckets, &trace).ok());
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        // 20,000s total / 10s slide = 2,000 windows starting at 0s, 10s, ..., 19990s
        VORTEX_CHECK(buckets.size() == 2'000);
        VORTEX_CHECK(trace.points_processed == kNumPoints);
        // Interior full 60s window [100s, 160s) contains 6,000 pts -> sum = 300,000.0, avg = 50.0
        VORTEX_CHECK(buckets[10].window_start == 100 * kOneSec);
        VORTEX_CHECK(buckets[10].window_end == 160 * kOneSec);
        VORTEX_CHECK(buckets[10].count == 6000);
        VORTEX_CHECK(approx_eq(buckets[10].sum, 300000.0, 1e-9));
        VORTEX_CHECK(approx_eq(buckets[10].avg, 50.0, 1e-9));
        VORTEX_CHECK(approx_eq(buckets[10].min, 0.5, 1e-9));
        VORTEX_CHECK(approx_eq(buckets[10].max, 99.5, 1e-9));

        const double mpts_per_sec = (static_cast<double>(kNumPoints) / 1e6) / (elapsed_ms / 1000.0);
        std::cout << std::fixed << std::setprecision(2)
                  << "  [BENCH] Sliding (60s/10s) 2,000,000 pts -> " << buckets.size()
                  << " buckets in " << elapsed_ms << " ms ("
                  << mpts_per_sec << " M pts/sec)" << std::endl;

#ifdef NDEBUG
        VORTEX_CHECK(elapsed_ms < 1000.0);
#else
        VORTEX_CHECK(elapsed_ms < 5000.0);
#endif
    }

    std::cout << "[PASS] test_subsecond_millions_datapoints_benchmark" << std::endl;
}

int main() {
    std::cout << "=======================================================" << std::endl;
    std::cout << " VortexDB Day 14: Time-Series Rollup & Downsampling" << std::endl;
    std::cout << "=======================================================" << std::endl;

    test_codecs_and_window_accumulator_monoid();
    test_tumbling_windows_and_fill_policies();
    test_sliding_windows_and_brute_force_oracle();
    test_lsm_rollup_engine_and_mvcc_isolation();
    test_gorilla_compression_rollup_roundtrip();
    test_error_handling_and_edge_cases();
    test_subsecond_millions_datapoints_benchmark();

    std::cout << "=======================================================" << std::endl;
    std::cout << " [ALL TESTS PASSED] Time-Series Rollup & Downsampling" << std::endl;
    std::cout << "=======================================================" << std::endl;
    return 0;
}
