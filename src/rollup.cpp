#include "vortex/rollup.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace vortex {

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

[[nodiscard]] constexpr uint64_t add_saturating(uint64_t a, uint64_t b) noexcept {
    return (b > kMaxU64 - a) ? kMaxU64 : (a + b);
}

[[nodiscard]] constexpr uint64_t mul_add_saturating(uint64_t base,
                                                    uint64_t count,
                                                    uint64_t step) noexcept {
    if (count == 0 || step == 0) {
        return base;
    }
    const uint64_t remaining = kMaxU64 - base;
    if (count > remaining / step) {
        return kMaxU64;
    }
    return base + count * step;
}

[[nodiscard]] constexpr uint64_t ceil_div_u64(uint64_t numerator, uint64_t denominator) noexcept {
    const uint64_t q = numerator / denominator;
    const uint64_t r = numerator % denominator;
    return r == 0 ? q : (q + 1);
}

[[nodiscard]] constexpr bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

[[nodiscard]] constexpr bool window_ends_at_or_before_pane(uint64_t window_m,
                                                           uint64_t panes_per_slide,
                                                           uint64_t panes_per_window,
                                                           uint64_t limit_pane) noexcept {
    if (limit_pane < panes_per_window) {
        return false;
    }
    return window_m <= ((limit_pane - panes_per_window) / panes_per_slide);
}

[[nodiscard]] bool normalize_ts_range(Timestamp start_ts,
                                      Timestamp end_ts,
                                      bool start_inclusive,
                                      bool end_inclusive,
                                      Timestamp& out_start,
                                      Timestamp& out_end) noexcept {
    if (start_inclusive) {
        out_start = start_ts;
    } else {
        if (start_ts == kMaxU64) {
            return false;
        }
        out_start = start_ts + 1;
    }

    if (end_inclusive) {
        out_end = end_ts;
    } else {
        if (end_ts == 0) {
            return false;
        }
        out_end = end_ts - 1;
    }

    return out_start <= out_end;
}

void merge_scan_trace(ScanTrace& dst, const ScanTrace& src) noexcept {
    dst.active_memtable_sources += src.active_memtable_sources;
    dst.immutable_memtable_sources += src.immutable_memtable_sources;
    dst.l0_sstables_included += src.l0_sstables_included;
    dst.l0_sstables_pruned += src.l0_sstables_pruned;
    dst.levelled_sstables_included += src.levelled_sstables_included;
    dst.levelled_sstables_pruned += src.levelled_sstables_pruned;
    dst.total_merge_sources += src.total_merge_sources;
    dst.entries_returned += src.entries_returned;
    dst.duplicates_skipped += src.duplicates_skipped;
    dst.tombstones_filtered += src.tombstones_filtered;
    dst.invisible_versions_skipped += src.invisible_versions_skipped;
    dst.block_cache_hits += src.block_cache_hits;
    dst.block_cache_misses += src.block_cache_misses;
    dst.latency_ns += src.latency_ns;
}

} // namespace

// ============================================================================
// Free Helpers & Numeric Codecs
// ============================================================================

const char* aggregation_type_name(AggregationType type) noexcept {
    switch (type) {
        case AggregationType::Sum: return "SUM";
        case AggregationType::Avg: return "AVG";
        case AggregationType::Min: return "MIN";
        case AggregationType::Max: return "MAX";
        case AggregationType::Count: return "COUNT";
        case AggregationType::Rate: return "RATE";
        default: return "UNKNOWN";
    }
}

void encode_float64_le(double value, char out[8]) noexcept {
    const uint64_t bits = std::bit_cast<uint64_t>(value);
    for (size_t i = 0; i < 8; ++i) {
        out[i] = static_cast<char>((bits >> (i * 8)) & 0xFFULL);
    }
}

std::string encode_float64_le(double value) {
    char buf[8];
    encode_float64_le(value, buf);
    return std::string(buf, 8);
}

bool decode_float64_le(std::string_view bytes, double& out_value) noexcept {
    if (bytes.size() != 8) {
        return false;
    }
    uint64_t bits = 0;
    for (size_t i = 0; i < 8; ++i) {
        bits |= static_cast<uint64_t>(static_cast<unsigned char>(bytes[i])) << (i * 8);
    }
    out_value = std::bit_cast<double>(bits);
    return true;
}

void encode_float32_le(float value, char out[4]) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    for (size_t i = 0; i < 4; ++i) {
        out[i] = static_cast<char>((bits >> (i * 8)) & 0xFFU);
    }
}

std::string encode_float32_le(float value) {
    char buf[4];
    encode_float32_le(value, buf);
    return std::string(buf, 4);
}

bool decode_float32_le(std::string_view bytes, double& out_value) noexcept {
    if (bytes.size() != 4) {
        return false;
    }
    uint32_t bits = 0;
    for (size_t i = 0; i < 4; ++i) {
        bits |= static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << (i * 8);
    }
    out_value = static_cast<double>(std::bit_cast<float>(bits));
    return true;
}

bool decode_ascii_double(std::string_view bytes, double& out_value) noexcept {
    size_t start = 0;
    size_t end = bytes.size();
    while (start < end && is_ascii_space(bytes[start])) {
        ++start;
    }
    while (end > start && is_ascii_space(bytes[end - 1])) {
        --end;
    }
    if (start == end) {
        return false;
    }

    const size_t len = end - start;
    char stack_buf[64];
    std::string heap_buf;
    const char* ptr = nullptr;

    if (len < sizeof(stack_buf)) {
        std::memcpy(stack_buf, bytes.data() + start, len);
        stack_buf[len] = '\0';
        ptr = stack_buf;
    } else {
        try {
            heap_buf.assign(bytes.data() + start, len);
        } catch (...) {
            return false;
        }
        ptr = heap_buf.c_str();
    }

    char* endptr = nullptr;
    errno = 0;
    const double parsed = std::strtod(ptr, &endptr);
    if (endptr != ptr + len) {
        return false;
    }
    if (errno == ERANGE && std::isinf(parsed)) {
        return false;
    }
    out_value = parsed;
    return true;
}

// ============================================================================
// WindowAccumulator
// ============================================================================

void WindowAccumulator::reset() noexcept {
    count_ = 0;
    sum_ = 0.0;
    compensation_ = 0.0;
    min_ = std::numeric_limits<double>::infinity();
    max_ = -std::numeric_limits<double>::infinity();
    first_ts_ = 0;
    last_ts_ = 0;
    first_val_ = 0.0;
    last_val_ = 0.0;
    counter_increase_ = 0.0;
    has_nan_ = false;
}

bool WindowAccumulator::add(Timestamp ts, double value, NaNPolicy nan_policy) noexcept {
    if (std::isnan(value)) {
        if (nan_policy == NaNPolicy::Ignore) {
            return false;
        }
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        has_nan_ = true;
        if (count_ == 0) {
            first_ts_ = ts;
            first_val_ = qnan;
        }
        last_ts_ = ts;
        last_val_ = qnan;
        sum_ = qnan;
        compensation_ = 0.0;
        min_ = qnan;
        max_ = qnan;
        counter_increase_ = qnan;
        ++count_;
        return true;
    }

    if (count_ == 0) {
        count_ = 1;
        sum_ = value;
        compensation_ = 0.0;
        min_ = value;
        max_ = value;
        first_ts_ = ts;
        last_ts_ = ts;
        first_val_ = value;
        last_val_ = value;
        counter_increase_ = 0.0;
        return true;
    }

    if (!has_nan_) {
        // Neumaier improved Kahan-Babuska summation for high precision over millions of samples
        if (std::isfinite(sum_) && std::isfinite(value)) {
            const double t = sum_ + value;
            if (std::isfinite(t)) {
                if (std::abs(sum_) >= std::abs(value)) {
                    compensation_ += (sum_ - t) + value;
                } else {
                    compensation_ += (value - t) + sum_;
                }
            } else {
                compensation_ = 0.0;
            }
            sum_ = t;
        } else {
            sum_ += value;
            compensation_ = 0.0;
        }

        if (value < min_) {
            min_ = value;
        }
        if (value > max_) {
            max_ = value;
        }

        if (value >= last_val_) {
            counter_increase_ += (value - last_val_);
        } else {
            // Monotonic counter reset detected: count full value from 0 post-reset
            counter_increase_ += value;
        }
    }

    last_ts_ = ts;
    last_val_ = value;
    ++count_;
    return true;
}

WindowAccumulator WindowAccumulator::merge(const WindowAccumulator& earlier,
                                           const WindowAccumulator& later) noexcept {
    if (earlier.count_ == 0) {
        return later;
    }
    if (later.count_ == 0) {
        return earlier;
    }

    WindowAccumulator out;
    out.count_ = earlier.count_ + later.count_;
    out.first_ts_ = earlier.first_ts_;
    out.first_val_ = earlier.first_val_;
    out.last_ts_ = later.last_ts_;
    out.last_val_ = later.last_val_;
    out.has_nan_ = earlier.has_nan_ || later.has_nan_;

    if (out.has_nan_) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        out.sum_ = qnan;
        out.compensation_ = 0.0;
        out.min_ = qnan;
        out.max_ = qnan;
        out.counter_increase_ = qnan;
        return out;
    }

    if (std::isfinite(earlier.sum_) && std::isfinite(later.sum_)) {
        const double t = earlier.sum_ + later.sum_;
        if (std::isfinite(t)) {
            double comp = earlier.compensation_ + later.compensation_;
            if (std::abs(earlier.sum_) >= std::abs(later.sum_)) {
                comp += (earlier.sum_ - t) + later.sum_;
            } else {
                comp += (later.sum_ - t) + earlier.sum_;
            }
            out.sum_ = t;
            out.compensation_ = comp;
        } else {
            out.sum_ = t;
            out.compensation_ = 0.0;
        }
    } else {
        out.sum_ = earlier.sum_ + later.sum_;
        out.compensation_ = 0.0;
    }

    out.min_ = (earlier.min_ < later.min_) ? earlier.min_ : later.min_;
    out.max_ = (earlier.max_ > later.max_) ? earlier.max_ : later.max_;

    const double boundary_delta = (later.first_val_ >= earlier.last_val_)
                                      ? (later.first_val_ - earlier.last_val_)
                                      : later.first_val_;
    out.counter_increase_ = earlier.counter_increase_ + later.counter_increase_ + boundary_delta;
    return out;
}

double WindowAccumulator::sum() const noexcept {
    if (count_ == 0) {
        return 0.0;
    }
    if (has_nan_) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::isfinite(sum_) ? (sum_ + compensation_) : sum_;
}

double WindowAccumulator::avg() const noexcept {
    if (count_ == 0) {
        return 0.0;
    }
    if (has_nan_) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return sum() / static_cast<double>(count_);
}

double WindowAccumulator::min() const noexcept {
    if (count_ == 0) {
        return 0.0;
    }
    return min_;
}

double WindowAccumulator::max() const noexcept {
    if (count_ == 0) {
        return 0.0;
    }
    return max_;
}

double WindowAccumulator::rate(double rate_unit_ns,
                               RateMode mode,
                               bool* out_has_rate) const noexcept {
    if (count_ < 2 || last_ts_ <= first_ts_ || !std::isfinite(rate_unit_ns) || rate_unit_ns <= 0.0) {
        if (out_has_rate != nullptr) {
            *out_has_rate = false;
        }
        return 0.0;
    }
    if (out_has_rate != nullptr) {
        *out_has_rate = true;
    }
    if (has_nan_) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double dt_units = static_cast<double>(last_ts_ - first_ts_) / rate_unit_ns;
    if (dt_units == 0.0) {
        if (out_has_rate != nullptr) {
            *out_has_rate = false;
        }
        return 0.0;
    }
    const double delta = (mode == RateMode::CounterResetAware)
                             ? counter_increase_
                             : (last_val_ - first_val_);
    return delta / dt_units;
}

// ============================================================================
// RollupBucket & RollupOptions
// ============================================================================

double RollupBucket::metric(AggregationType type) const noexcept {
    switch (type) {
        case AggregationType::Sum: return sum;
        case AggregationType::Avg: return avg;
        case AggregationType::Min: return min;
        case AggregationType::Max: return max;
        case AggregationType::Count: return static_cast<double>(count);
        case AggregationType::Rate: return rate;
        default: return 0.0;
    }
}

Status RollupOptions::validate() const {
    if (window_size == 0) {
        return Status::InvalidArgument("RollupOptions::window_size must be > 0");
    }
    if (slide_interval > window_size) {
        return Status::InvalidArgument(
            "RollupOptions::slide_interval must be <= window_size (0 or == window_size for tumbling)");
    }
    if (!std::isfinite(rate_unit_ns) || rate_unit_ns <= 0.0) {
        return Status::InvalidArgument("RollupOptions::rate_unit_ns must be finite and > 0");
    }
    return Status::OK();
}

RollupOptions RollupOptions::tumbling(Timestamp window_size,
                                      Timestamp alignment_offset,
                                      double rate_unit_ns) noexcept {
    RollupOptions opts{};
    opts.window_size = window_size;
    opts.slide_interval = window_size;
    opts.alignment_offset = alignment_offset;
    opts.rate_unit_ns = rate_unit_ns;
    return opts;
}

RollupOptions RollupOptions::sliding(Timestamp window_size,
                                     Timestamp slide_interval,
                                     Timestamp alignment_offset,
                                     double rate_unit_ns) noexcept {
    RollupOptions opts{};
    opts.window_size = window_size;
    opts.slide_interval = slide_interval;
    opts.alignment_offset = alignment_offset;
    opts.rate_unit_ns = rate_unit_ns;
    return opts;
}

// ============================================================================
// RollupAggregator::TwoStackSwag
// ============================================================================

void RollupAggregator::TwoStackSwag::clear() noexcept {
    front_.clear();
    back_.clear();
    back_agg_.reset();
}

uint64_t RollupAggregator::TwoStackSwag::front_pane_idx() const noexcept {
    return !front_.empty() ? front_.back().pane_idx : back_.front().pane_idx;
}

void RollupAggregator::TwoStackSwag::push_back(uint64_t pane_idx, const WindowAccumulator& acc) {
    if (back_.empty()) {
        back_agg_ = acc;
    } else {
        back_agg_ = WindowAccumulator::merge(back_agg_, acc);
    }
    back_.push_back(PaneEntry{pane_idx, acc});
}

void RollupAggregator::TwoStackSwag::pop_front() {
    if (front_.empty()) {
        if (back_.empty()) {
            return;
        }
        front_.reserve(back_.size());
        WindowAccumulator suffix{};
        bool has_suffix = false;
        for (size_t i = back_.size(); i > 0; --i) {
            const PaneEntry& e = back_[i - 1];
            if (!has_suffix) {
                suffix = e.acc;
                has_suffix = true;
            } else {
                // Chronological merge: earlier pane `e` precedes later `suffix`.
                suffix = WindowAccumulator::merge(e.acc, suffix);
            }
            front_.push_back(PaneEntry{e.pane_idx, suffix});
        }
        back_.clear();
        back_agg_.reset();
    }
    if (!front_.empty()) {
        front_.pop_back();
    }
}

WindowAccumulator RollupAggregator::TwoStackSwag::aggregate() const noexcept {
    if (front_.empty()) {
        return back_agg_;
    }
    if (back_.empty()) {
        return front_.back().acc;
    }
    return WindowAccumulator::merge(front_.back().acc, back_agg_);
}

// ============================================================================
// RollupAggregator
// ============================================================================

RollupAggregator::RollupAggregator(uint64_t series_id, RollupOptions options)
    : series_id_(series_id)
    , options_(options) {}

Status RollupAggregator::init() {
    Status s = options_.validate();
    if (!s.ok()) {
        return s;
    }

    effective_slide_ = options_.effective_slide();
    is_tumbling_ = (effective_slide_ == options_.window_size);
    pane_size_ = std::gcd(options_.window_size, effective_slide_);
    panes_per_window_ = options_.window_size / pane_size_;
    panes_per_slide_ = effective_slide_ / pane_size_;
    initialized_ = true;

    reset(series_id_);
    return Status::OK();
}

void RollupAggregator::reset(uint64_t new_series_id) noexcept {
    series_id_ = new_series_id;

    has_last_ts_ = false;
    last_ts_ = 0;
    stopped_ = false;
    finished_ = false;

    has_last_observed_value_ = false;
    last_observed_value_ = 0.0;

    has_open_bucket_ = false;
    open_bucket_idx_ = 0;
    open_bucket_start_ = 0;
    open_bucket_end_ = 0;
    next_expected_bucket_idx_ = 0;
    bucket_cursor_initialized_ = false;
    open_bucket_acc_.reset();

    has_open_pane_ = false;
    open_pane_idx_ = 0;
    open_pane_start_ = 0;
    open_pane_end_ = 0;
    open_pane_acc_.reset();
    sliding_cursor_initialized_ = false;
    next_window_m_ = 0;
    swag_.clear();

    trace_ = RollupTrace{};
}

void RollupAggregator::set_range_bounds(Timestamp range_start,
                                        Timestamp range_end,
                                        bool end_inclusive) noexcept {
    if (end_inclusive) {
        if (range_end < range_start) {
            clear_range_bounds();
            return;
        }
        has_range_bounds_ = true;
        range_start_ = range_start;
        range_end_ = range_end;
        range_end_exclusive_ = add_saturating(range_end, 1);
    } else {
        if (range_end == 0 || range_end <= range_start) {
            clear_range_bounds();
            return;
        }
        has_range_bounds_ = true;
        range_start_ = range_start;
        range_end_ = range_end - 1;
        range_end_exclusive_ = range_end;
    }
}

void RollupAggregator::clear_range_bounds() noexcept {
    has_range_bounds_ = false;
    range_start_ = 0;
    range_end_ = 0;
    range_end_exclusive_ = 0;
}

uint64_t RollupAggregator::first_window_covering_pane(uint64_t pane_idx) const noexcept {
    if (pane_idx < panes_per_window_) {
        return 0;
    }
    return (pane_idx - panes_per_window_) / panes_per_slide_ + 1;
}

uint64_t RollupAggregator::last_window_covering_pane(uint64_t pane_idx) const noexcept {
    return pane_idx / panes_per_slide_;
}

bool RollupAggregator::passes_full_window_filter(Timestamp w_start, Timestamp w_end) const noexcept {
    if (!options_.require_full_window || !has_range_bounds_) {
        return true;
    }
    return w_start >= range_start_ && w_end <= range_end_exclusive_;
}

RollupBucket RollupAggregator::materialize_bucket(Timestamp w_start,
                                                  Timestamp w_end,
                                                  const WindowAccumulator& acc) const noexcept {
    RollupBucket b{};
    b.series_id = series_id_;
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
    b.rate = acc.rate(options_.rate_unit_ns, options_.rate_mode, &b.has_rate);
    b.is_filled = false;
    return b;
}

RollupBucket RollupAggregator::materialize_filled_bucket(Timestamp w_start,
                                                         Timestamp w_end) const noexcept {
    RollupBucket b{};
    b.series_id = series_id_;
    b.window_start = w_start;
    b.window_end = w_end;
    b.count = 0;
    b.has_rate = false;
    b.is_filled = true;

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    switch (options_.fill_policy) {
        case FillPolicy::Zero:
            b.sum = 0.0;
            b.avg = 0.0;
            b.min = 0.0;
            b.max = 0.0;
            b.rate = 0.0;
            b.first_value = 0.0;
            b.last_value = 0.0;
            break;
        case FillPolicy::CarryForward:
            if (has_last_observed_value_) {
                b.sum = last_observed_value_;
                b.avg = last_observed_value_;
                b.min = last_observed_value_;
                b.max = last_observed_value_;
                b.first_value = last_observed_value_;
                b.last_value = last_observed_value_;
                b.rate = 0.0;
            } else {
                b.sum = qnan;
                b.avg = qnan;
                b.min = qnan;
                b.max = qnan;
                b.first_value = qnan;
                b.last_value = qnan;
                b.rate = 0.0;
            }
            break;
        case FillPolicy::NaN:
        case FillPolicy::Skip:
        default:
            b.sum = qnan;
            b.avg = qnan;
            b.min = qnan;
            b.max = qnan;
            b.rate = qnan;
            b.first_value = qnan;
            b.last_value = qnan;
            break;
    }
    return b;
}

void RollupAggregator::emit_bucket(const RollupBucket& bucket, BucketSink sink) {
    if (stopped_) {
        return;
    }
    if (!bucket.is_filled && bucket.count > 0 && !std::isnan(bucket.last_value)) {
        has_last_observed_value_ = true;
        last_observed_value_ = bucket.last_value;
    }

    ++trace_.buckets_emitted;
    if (bucket.is_filled) {
        ++trace_.buckets_filled;
    }

    if (sink.vec != nullptr) {
        sink.vec->push_back(bucket);
    } else if (sink.cb != nullptr && *sink.cb) {
        if (!(*sink.cb)(bucket)) {
            stopped_ = true;
            return;
        }
    }

    if (max_buckets_ > 0 && trace_.buckets_emitted >= max_buckets_) {
        stopped_ = true;
    }
}

void RollupAggregator::emit_filled_range_tumbling(uint64_t from_m,
                                                  uint64_t to_m_exclusive,
                                                  BucketSink sink) {
    const Timestamp W = options_.window_size;
    const Timestamp origin = options_.alignment_offset;
    for (uint64_t m = from_m; m < to_m_exclusive && !stopped_; ++m) {
        const Timestamp w_start = mul_add_saturating(origin, m, W);
        const Timestamp w_end = add_saturating(w_start, W);
        if (passes_full_window_filter(w_start, w_end)) {
            emit_bucket(materialize_filled_bucket(w_start, w_end), sink);
        }
    }
}

Status RollupAggregator::add(Timestamp ts, double value, std::vector<RollupBucket>& out_buckets) {
    return add_impl(ts, value, BucketSink{&out_buckets, nullptr});
}

Status RollupAggregator::add(Timestamp ts, double value, const BucketCallback& on_bucket) {
    return add_impl(ts, value, BucketSink{nullptr, &on_bucket});
}

Status RollupAggregator::add_impl(Timestamp ts, double value, BucketSink sink) {
    if (!initialized_) {
        Status s = init();
        if (!s.ok()) {
            return s;
        }
    }
    if (finished_) {
        return Status::InvalidArgument(
            "RollupAggregator already finished; call reset() before reusing");
    }
    if (stopped_) {
        return Status::OK();
    }
    if (ts < options_.alignment_offset) {
        return Status::InvalidArgument(
            "Datapoint timestamp precedes configured RollupOptions::alignment_offset");
    }
    if (has_last_ts_ && ts < last_ts_) {
        return Status::InvalidArgument(
            "RollupAggregator requires monotonically non-decreasing timestamps");
    }

    has_last_ts_ = true;
    last_ts_ = ts;
    ++trace_.points_processed;

    if (std::isnan(value)) {
        if (options_.nan_policy == NaNPolicy::Fail) {
            return Status::Corruption("Encountered NaN datapoint with NaNPolicy::Fail");
        }
        if (options_.nan_policy == NaNPolicy::Ignore) {
            ++trace_.points_skipped_nan;
            return Status::OK();
        }
    }

    return is_tumbling_ ? add_tumbling(ts, value, sink) : add_sliding(ts, value, sink);
}

Status RollupAggregator::add_tumbling(Timestamp ts, double value, BucketSink sink) {
    const Timestamp W = options_.window_size;
    const Timestamp origin = options_.alignment_offset;

    // Zero-division hot path for datapoints inside the currently open bucket
    if (has_open_bucket_ && (ts - open_bucket_start_) < W) {
        open_bucket_acc_.add(ts, value, options_.nan_policy);
        return Status::OK();
    }

    // Flush the completed bucket
    const bool had_open_bucket = has_open_bucket_;
    if (had_open_bucket) {
        if (passes_full_window_filter(open_bucket_start_, open_bucket_end_)) {
            emit_bucket(materialize_bucket(open_bucket_start_, open_bucket_end_, open_bucket_acc_),
                        sink);
        }
        next_expected_bucket_idx_ = open_bucket_idx_ + 1;
        bucket_cursor_initialized_ = true;
        has_open_bucket_ = false;
        if (stopped_) {
            return Status::OK();
        }
    }

    // Compute new bucket index; contiguous next bucket still avoids 64-bit division
    uint64_t new_idx = 0;
    Timestamp new_start = 0;
    if (had_open_bucket && open_bucket_end_ < kMaxU64 &&
        (ts - open_bucket_end_) < W) {
        new_idx = open_bucket_idx_ + 1;
        new_start = open_bucket_end_;
    } else {
        new_idx = (ts - origin) / W;
        new_start = mul_add_saturating(origin, new_idx, W);
    }

    // Gap fill skipped buckets when FillPolicy != Skip
    if (options_.fill_policy != FillPolicy::Skip) {
        if (!bucket_cursor_initialized_) {
            if (has_range_bounds_ && range_start_ >= origin) {
                const uint64_t first_m = (range_start_ - origin) / W;
                if (first_m < new_idx) {
                    emit_filled_range_tumbling(first_m, new_idx, sink);
                }
            }
            bucket_cursor_initialized_ = true;
        } else if (next_expected_bucket_idx_ < new_idx) {
            emit_filled_range_tumbling(next_expected_bucket_idx_, new_idx, sink);
        }
        if (stopped_) {
            return Status::OK();
        }
    }

    has_open_bucket_ = true;
    open_bucket_idx_ = new_idx;
    open_bucket_start_ = new_start;
    open_bucket_end_ = add_saturating(new_start, W);
    open_bucket_acc_.reset();
    open_bucket_acc_.add(ts, value, options_.nan_policy);
    ++trace_.panes_created;
    return Status::OK();
}

void RollupAggregator::seal_open_pane(BucketSink sink) {
    if (!has_open_pane_) {
        return;
    }

    const Timestamp origin = options_.alignment_offset;
    if (!sliding_cursor_initialized_) {
        uint64_t start_m = first_window_covering_pane(open_pane_idx_);
        if (options_.fill_policy != FillPolicy::Skip && has_range_bounds_ &&
            range_start_ >= origin) {
            uint64_t range_first_m = 0;
            if (options_.require_full_window) {
                range_first_m = ceil_div_u64(range_start_ - origin, effective_slide_);
            } else {
                range_first_m = first_window_covering_pane((range_start_ - origin) / pane_size_);
            }
            if (range_first_m < start_m) {
                start_m = range_first_m;
            }
        }
        next_window_m_ = start_m;
        sliding_cursor_initialized_ = true;
    }

    emit_sliding_windows_before_pane(open_pane_idx_, sink);
    swag_.push_back(open_pane_idx_, open_pane_acc_);
    has_open_pane_ = false;
}

void RollupAggregator::emit_sliding_windows_before_pane(uint64_t incoming_pane_idx,
                                                        BucketSink sink) {
    if (!sliding_cursor_initialized_) {
        return;
    }

    const Timestamp origin = options_.alignment_offset;
    const Timestamp W = options_.window_size;

    while (!stopped_ && window_ends_at_or_before_pane(next_window_m_, panes_per_slide_,
                                                      panes_per_window_, incoming_pane_idx)) {
        const uint64_t p_lo = next_window_m_ * panes_per_slide_;
        while (!swag_.empty() && swag_.front_pane_idx() < p_lo) {
            swag_.pop_front();
        }

        const Timestamp w_start = mul_add_saturating(origin, next_window_m_, effective_slide_);
        const Timestamp w_end = add_saturating(w_start, W);

        if (swag_.empty()) {
            if (options_.fill_policy == FillPolicy::Skip) {
                // O(1) sparse gap jump directly to the first window overlapping incoming_pane_idx
                const uint64_t jump_m = first_window_covering_pane(incoming_pane_idx);
                next_window_m_ = std::max(next_window_m_ + 1, jump_m);
                break;
            }
            if (passes_full_window_filter(w_start, w_end)) {
                emit_bucket(materialize_filled_bucket(w_start, w_end), sink);
            }
            ++next_window_m_;
        } else {
            if (passes_full_window_filter(w_start, w_end)) {
                const WindowAccumulator agg = swag_.aggregate();
                emit_bucket(materialize_bucket(w_start, w_end, agg), sink);
            }
            ++next_window_m_;
        }
    }
}

void RollupAggregator::emit_sliding_windows_through(uint64_t max_window_m, BucketSink sink) {
    const Timestamp origin = options_.alignment_offset;
    const Timestamp W = options_.window_size;

    while (!stopped_ && next_window_m_ <= max_window_m) {
        const uint64_t p_lo = next_window_m_ * panes_per_slide_;
        while (!swag_.empty() && swag_.front_pane_idx() < p_lo) {
            swag_.pop_front();
        }

        const Timestamp w_start = mul_add_saturating(origin, next_window_m_, effective_slide_);
        const Timestamp w_end = add_saturating(w_start, W);

        if (swag_.empty()) {
            if (options_.fill_policy == FillPolicy::Skip) {
                break;
            }
            if (passes_full_window_filter(w_start, w_end)) {
                emit_bucket(materialize_filled_bucket(w_start, w_end), sink);
            }
        } else {
            if (passes_full_window_filter(w_start, w_end)) {
                const WindowAccumulator agg = swag_.aggregate();
                emit_bucket(materialize_bucket(w_start, w_end, agg), sink);
            }
        }

        if (next_window_m_ == max_window_m) {
            break;
        }
        ++next_window_m_;
    }
}

Status RollupAggregator::add_sliding(Timestamp ts, double value, BucketSink sink) {
    const Timestamp origin = options_.alignment_offset;

    // Zero-division hot path for datapoints inside the currently open pane
    if (has_open_pane_ && (ts - open_pane_start_) < pane_size_) {
        open_pane_acc_.add(ts, value, options_.nan_policy);
        return Status::OK();
    }

    uint64_t new_pane_idx = 0;
    Timestamp new_pane_start = 0;
    if (has_open_pane_ && open_pane_end_ < kMaxU64 && (ts - open_pane_end_) < pane_size_) {
        new_pane_idx = open_pane_idx_ + 1;
        new_pane_start = open_pane_end_;
    } else {
        new_pane_idx = (ts - origin) / pane_size_;
        new_pane_start = mul_add_saturating(origin, new_pane_idx, pane_size_);
    }

    if (has_open_pane_) {
        seal_open_pane(sink);
        if (stopped_) {
            return Status::OK();
        }
        emit_sliding_windows_before_pane(new_pane_idx, sink);
        if (stopped_) {
            return Status::OK();
        }
    }

    has_open_pane_ = true;
    open_pane_idx_ = new_pane_idx;
    open_pane_start_ = new_pane_start;
    open_pane_end_ = add_saturating(new_pane_start, pane_size_);
    open_pane_acc_.reset();
    open_pane_acc_.add(ts, value, options_.nan_policy);
    ++trace_.panes_created;
    return Status::OK();
}

Status RollupAggregator::add_batch(std::span<const DataPoint> points,
                                   std::vector<RollupBucket>& out_buckets) {
    if (!initialized_) {
        Status s = init();
        if (!s.ok()) {
            return s;
        }
    }
    if (finished_) {
        return Status::InvalidArgument(
            "RollupAggregator already finished; call reset() before reusing");
    }
    if (stopped_ || points.empty()) {
        return Status::OK();
    }

    // Ultra-fast dedicated loop for tumbling downsampling without gap-filling/caps
    if (is_tumbling_ && options_.fill_policy == FillPolicy::Skip &&
        options_.nan_policy == NaNPolicy::Ignore && !has_range_bounds_ && max_buckets_ == 0) {
        const Timestamp W = options_.window_size;
        const Timestamp origin = options_.alignment_offset;

        if (points.size() >= 1024 && points.back().timestamp >= points.front().timestamp) {
            const uint64_t span_buckets =
                (points.back().timestamp - points.front().timestamp) / W + 2;
            const size_t reserve_count = static_cast<size_t>(
                std::min<uint64_t>(span_buckets, static_cast<uint64_t>(points.size())));
            out_buckets.reserve(out_buckets.size() + reserve_count);
        }

        const DataPoint* data = points.data();
        const size_t n = points.size();
        for (size_t i = 0; i < n; ++i) {
            const Timestamp ts = data[i].timestamp;
            const double val = data[i].value;

            if (ts < origin) {
                return Status::InvalidArgument(
                    "Datapoint timestamp precedes configured RollupOptions::alignment_offset");
            }
            if (has_last_ts_ && ts < last_ts_) {
                return Status::InvalidArgument(
                    "RollupAggregator requires monotonically non-decreasing timestamps");
            }
            has_last_ts_ = true;
            last_ts_ = ts;
            ++trace_.points_processed;

            if (std::isnan(val)) {
                ++trace_.points_skipped_nan;
                continue;
            }

            if (has_open_bucket_ && (ts - open_bucket_start_) < W) {
                open_bucket_acc_.add(ts, val, NaNPolicy::Ignore);
                continue;
            }

            if (has_open_bucket_) {
                const RollupBucket b =
                    materialize_bucket(open_bucket_start_, open_bucket_end_, open_bucket_acc_);
                out_buckets.push_back(b);
                ++trace_.buckets_emitted;
                if (!std::isnan(b.last_value)) {
                    has_last_observed_value_ = true;
                    last_observed_value_ = b.last_value;
                }
                next_expected_bucket_idx_ = open_bucket_idx_ + 1;
                bucket_cursor_initialized_ = true;
            }

            uint64_t new_idx = 0;
            Timestamp new_start = 0;
            if (has_open_bucket_ && open_bucket_end_ < kMaxU64 &&
                (ts - open_bucket_end_) < W) {
                new_idx = open_bucket_idx_ + 1;
                new_start = open_bucket_end_;
            } else {
                new_idx = (ts - origin) / W;
                new_start = mul_add_saturating(origin, new_idx, W);
            }

            has_open_bucket_ = true;
            open_bucket_idx_ = new_idx;
            open_bucket_start_ = new_start;
            open_bucket_end_ = add_saturating(new_start, W);
            open_bucket_acc_.reset();
            open_bucket_acc_.add(ts, val, NaNPolicy::Ignore);
            ++trace_.panes_created;
        }
        return Status::OK();
    }

    BucketSink sink{&out_buckets, nullptr};
    for (const DataPoint& pt : points) {
        Status s = add_impl(pt.timestamp, pt.value, sink);
        if (!s.ok() || stopped_) {
            return s;
        }
    }
    return Status::OK();
}

Status RollupAggregator::add_batch(std::span<const DataPoint> points,
                                   const BucketCallback& on_bucket) {
    BucketSink sink{nullptr, &on_bucket};
    for (const DataPoint& pt : points) {
        Status s = add_impl(pt.timestamp, pt.value, sink);
        if (!s.ok() || stopped_) {
            return s;
        }
    }
    return Status::OK();
}

Status RollupAggregator::finish(std::vector<RollupBucket>& out_buckets) {
    if (!initialized_) {
        Status s = init();
        if (!s.ok()) {
            return s;
        }
    }
    if (finished_) {
        return Status::OK();
    }
    finished_ = true;
    BucketSink sink{&out_buckets, nullptr};
    return is_tumbling_ ? finish_tumbling(sink) : finish_sliding(sink);
}

Status RollupAggregator::finish(const BucketCallback& on_bucket) {
    if (!initialized_) {
        Status s = init();
        if (!s.ok()) {
            return s;
        }
    }
    if (finished_) {
        return Status::OK();
    }
    finished_ = true;
    BucketSink sink{nullptr, &on_bucket};
    return is_tumbling_ ? finish_tumbling(sink) : finish_sliding(sink);
}

Status RollupAggregator::finish_tumbling(BucketSink sink) {
    if (stopped_) {
        return Status::OK();
    }

    if (has_open_bucket_) {
        if (passes_full_window_filter(open_bucket_start_, open_bucket_end_)) {
            emit_bucket(materialize_bucket(open_bucket_start_, open_bucket_end_, open_bucket_acc_),
                        sink);
        }
        next_expected_bucket_idx_ = open_bucket_idx_ + 1;
        bucket_cursor_initialized_ = true;
        has_open_bucket_ = false;
    }

    const Timestamp W = options_.window_size;
    const Timestamp origin = options_.alignment_offset;
    if (!stopped_ && options_.fill_policy != FillPolicy::Skip && has_range_bounds_ &&
        range_end_ >= range_start_ && range_end_ >= origin) {
        const uint64_t first_m = (range_start_ >= origin) ? ((range_start_ - origin) / W) : 0;
        const uint64_t last_m = (range_end_ - origin) / W;
        const uint64_t fill_from = bucket_cursor_initialized_ ? next_expected_bucket_idx_ : first_m;

        if (fill_from <= last_m) {
            for (uint64_t m = fill_from; !stopped_; ++m) {
                const Timestamp w_start = mul_add_saturating(origin, m, W);
                const Timestamp w_end = add_saturating(w_start, W);
                if (passes_full_window_filter(w_start, w_end)) {
                    emit_bucket(materialize_filled_bucket(w_start, w_end), sink);
                }
                if (m == last_m) {
                    break;
                }
            }
        }
    }

    return Status::OK();
}

Status RollupAggregator::finish_sliding(BucketSink sink) {
    if (stopped_) {
        return Status::OK();
    }

    const Timestamp origin = options_.alignment_offset;
    bool has_max_m = false;
    uint64_t max_m = 0;

    if (has_open_pane_) {
        const uint64_t last_pane = open_pane_idx_;
        seal_open_pane(sink);
        max_m = last_window_covering_pane(last_pane);
        has_max_m = true;
    }

    if (!stopped_ && options_.fill_policy != FillPolicy::Skip && has_range_bounds_ &&
        range_end_ >= range_start_ && range_end_ >= origin) {
        if (options_.require_full_window) {
            if (range_end_exclusive_ >= origin &&
                (range_end_exclusive_ - origin) >= options_.window_size) {
                const uint64_t range_first_m =
                    (range_start_ >= origin)
                        ? ceil_div_u64(range_start_ - origin, effective_slide_)
                        : 0;
                const uint64_t range_last_m =
                    ((range_end_exclusive_ - origin) - options_.window_size) / effective_slide_;
                if (!sliding_cursor_initialized_) {
                    next_window_m_ = range_first_m;
                    sliding_cursor_initialized_ = true;
                }
                if (range_first_m <= range_last_m) {
                    max_m = has_max_m ? std::max(max_m, range_last_m) : range_last_m;
                    has_max_m = true;
                }
            }
        } else {
            const uint64_t range_first_m =
                (range_start_ >= origin)
                    ? first_window_covering_pane((range_start_ - origin) / pane_size_)
                    : 0;
            const uint64_t range_last_m =
                last_window_covering_pane((range_end_ - origin) / pane_size_);
            if (!sliding_cursor_initialized_) {
                next_window_m_ = range_first_m;
                sliding_cursor_initialized_ = true;
            }
            max_m = has_max_m ? std::max(max_m, range_last_m) : range_last_m;
            has_max_m = true;
        }
    }

    if (!stopped_ && has_max_m && sliding_cursor_initialized_) {
        emit_sliding_windows_through(max_m, sink);
    }

    return Status::OK();
}

// ============================================================================
// Standalone In-Memory & Gorilla Downsampling Helpers
// ============================================================================

Status downsample(uint64_t series_id,
                  std::span<const DataPoint> points,
                  const RollupOptions& options,
                  std::vector<RollupBucket>& out_buckets,
                  RollupTrace* out_trace) {
    const auto t0 = SteadyClock::now();
    out_buckets.clear();

    RollupAggregator agg(series_id, options);
    Status s = agg.init();
    if (!s.ok()) {
        return s;
    }

    s = agg.add_batch(points, out_buckets);
    if (!s.ok()) {
        return s;
    }

    s = agg.finish(out_buckets);
    if (!s.ok()) {
        return s;
    }

    if (out_trace != nullptr) {
        *out_trace = agg.trace();
        out_trace->latency_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());
    }
    return Status::OK();
}

Status downsample_gorilla(uint64_t series_id,
                          std::span<const uint8_t> encoded_timestamps,
                          std::span<const uint8_t> encoded_values,
                          const RollupOptions& options,
                          std::vector<RollupBucket>& out_buckets,
                          RollupTrace* out_trace) {
    const auto t0 = SteadyClock::now();
    out_buckets.clear();

    std::vector<int64_t> timestamps;
    Status s = GorillaTimestampDecoder::decode_all(encoded_timestamps, timestamps);
    if (!s.ok()) {
        return s;
    }

    std::vector<double> values;
    s = GorillaValueDecoder::decode_all(encoded_values, values);
    if (!s.ok()) {
        return s;
    }

    if (timestamps.size() != values.size()) {
        return Status::Corruption(
            "Gorilla timestamp count does not match Gorilla value count");
    }

    RollupAggregator agg(series_id, options);
    s = agg.init();
    if (!s.ok()) {
        return s;
    }

    for (size_t i = 0; i < timestamps.size(); ++i) {
        if (timestamps[i] < 0) {
            return Status::InvalidArgument(
                "Gorilla stream contains negative timestamp incompatible with unsigned Timestamp");
        }
        s = agg.add(static_cast<Timestamp>(timestamps[i]), values[i], out_buckets);
        if (!s.ok()) {
            return s;
        }
    }

    s = agg.finish(out_buckets);
    if (!s.ok()) {
        return s;
    }

    if (out_trace != nullptr) {
        *out_trace = agg.trace();
        out_trace->latency_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());
    }
    return Status::OK();
}

Status encode_rollup_gorilla(std::span<const RollupBucket> buckets,
                             AggregationType metric,
                             std::vector<uint8_t>& out_encoded_timestamps,
                             std::vector<uint8_t>& out_encoded_values,
                             bool use_window_end) {
    GorillaTimestampEncoder ts_enc;
    GorillaValueEncoder val_enc;

    constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (const RollupBucket& b : buckets) {
        const Timestamp ts = use_window_end ? b.window_end : b.window_start;
        if (ts > kMaxI64) {
            return Status::InvalidArgument(
                "Bucket timestamp exceeds int64_t range required by GorillaTimestampEncoder");
        }
        ts_enc.add_timestamp(static_cast<int64_t>(ts));
        val_enc.add_value(b.metric(metric));
    }

    out_encoded_timestamps = ts_enc.finish();
    out_encoded_values = val_enc.finish();
    return Status::OK();
}

// ============================================================================
// RollupEngine (LSM QueryEngine Integration)
// ============================================================================

RollupEngine::RollupEngine(const QueryEngine* query_engine)
    : query_engine_(query_engine) {}

bool RollupEngine::decode_value(std::string_view raw,
                                const RollupQueryOptions& options,
                                double& out_value) const {
    switch (options.encoding) {
        case ValueEncoding::Float64LE:
            return decode_float64_le(raw, out_value);
        case ValueEncoding::Float32LE:
            return decode_float32_le(raw, out_value);
        case ValueEncoding::AsciiDecimal:
            return decode_ascii_double(raw, out_value);
        case ValueEncoding::Custom:
            if (!options.custom_decoder) {
                return false;
            }
            return options.custom_decoder(raw, out_value);
        default:
            return false;
    }
}

void RollupEngine::record_stats(const RollupTrace& trace) const noexcept {
    stats_.rollup_queries.fetch_add(1, std::memory_order_relaxed);
    stats_.points_aggregated.fetch_add(trace.points_processed, std::memory_order_relaxed);
    stats_.buckets_emitted.fetch_add(trace.buckets_emitted, std::memory_order_relaxed);
    stats_.buckets_filled.fetch_add(trace.buckets_filled, std::memory_order_relaxed);
    stats_.decode_errors.fetch_add(trace.decode_errors, std::memory_order_relaxed);
    stats_.total_latency_ns.fetch_add(trace.latency_ns, std::memory_order_relaxed);
}

RollupEngineStats RollupEngine::stats() const noexcept {
    RollupEngineStats s{};
    s.rollup_queries = stats_.rollup_queries.load(std::memory_order_relaxed);
    s.points_aggregated = stats_.points_aggregated.load(std::memory_order_relaxed);
    s.buckets_emitted = stats_.buckets_emitted.load(std::memory_order_relaxed);
    s.buckets_filled = stats_.buckets_filled.load(std::memory_order_relaxed);
    s.decode_errors = stats_.decode_errors.load(std::memory_order_relaxed);
    s.total_latency_ns = stats_.total_latency_ns.load(std::memory_order_relaxed);
    return s;
}

void RollupEngine::reset_stats() noexcept {
    stats_.rollup_queries.store(0, std::memory_order_relaxed);
    stats_.points_aggregated.store(0, std::memory_order_relaxed);
    stats_.buckets_emitted.store(0, std::memory_order_relaxed);
    stats_.buckets_filled.store(0, std::memory_order_relaxed);
    stats_.decode_errors.store(0, std::memory_order_relaxed);
    stats_.total_latency_ns.store(0, std::memory_order_relaxed);
}

Status RollupEngine::execute_series_with_snapshot(const ReadSnapshot& snapshot,
                                                  uint64_t series_id,
                                                  Timestamp start_ts,
                                                  Timestamp end_ts,
                                                  const RollupQueryOptions& options,
                                                  std::vector<RollupBucket>* out_vec,
                                                  const BucketCallback* visitor,
                                                  RollupTrace& trace) const {
    if (query_engine_ == nullptr) {
        return Status::InvalidArgument("RollupEngine has null QueryEngine");
    }
    if (options.encoding == ValueEncoding::Custom && !options.custom_decoder) {
        return Status::InvalidArgument(
            "RollupQueryOptions::custom_decoder must be set when encoding == ValueEncoding::Custom");
    }

    Timestamp eff_start = 0;
    Timestamp eff_end = 0;
    const bool non_empty_range = normalize_ts_range(
        start_ts, end_ts, options.start_inclusive, options.end_inclusive, eff_start, eff_end);

    RollupOptions effective_opts = options.rollup;
    if (options.align_to_range_start) {
        effective_opts.alignment_offset = non_empty_range ? eff_start : start_ts;
    }

    Status s = effective_opts.validate();
    if (!s.ok()) {
        return s;
    }

    if (!non_empty_range) {
        return Status::OK();
    }

    RollupAggregator agg(series_id, effective_opts);
    s = agg.init();
    if (!s.ok()) {
        return s;
    }

    agg.set_range_bounds(eff_start, eff_end, /*end_inclusive=*/true);
    if (options.max_buckets > 0) {
        agg.set_max_buckets(options.max_buckets);
    }

    ScanOptions scan_opts{};
    scan_opts.read_options = options.read_options;
    scan_opts.read_options.include_tombstones = false;
    scan_opts.start_inclusive = options.start_inclusive;
    scan_opts.end_inclusive = options.end_inclusive;

    ScanIterator it = query_engine_->new_scan_iterator_with_snapshot(
        snapshot, UserKey{series_id, start_ts}, UserKey{series_id, end_ts}, scan_opts);

    uint64_t decode_errors = 0;
    for (; it.valid(); it.next()) {
        double val = 0.0;
        if (!decode_value(it.value(), options, val)) {
            ++decode_errors;
            if (!options.skip_decode_errors) {
                trace.decode_errors += decode_errors;
                merge_scan_trace(trace.scan_trace, it.trace());
                return Status::Corruption(
                    "Failed to decode numeric telemetry payload during rollup");
            }
            continue;
        }

        const Timestamp ts = it.key().timestamp;
        s = (out_vec != nullptr) ? agg.add(ts, val, *out_vec) : agg.add(ts, val, *visitor);
        if (!s.ok()) {
            trace.decode_errors += decode_errors;
            merge_scan_trace(trace.scan_trace, it.trace());
            return s;
        }
        if (agg.stopped()) {
            break;
        }
    }

    if (!it.status().ok()) {
        trace.decode_errors += decode_errors;
        merge_scan_trace(trace.scan_trace, it.trace());
        return it.status();
    }

    s = (out_vec != nullptr) ? agg.finish(*out_vec) : agg.finish(*visitor);
    if (!s.ok()) {
        return s;
    }

    const RollupTrace& agg_trace = agg.trace();
    trace.points_processed += agg_trace.points_processed;
    trace.points_skipped_nan += agg_trace.points_skipped_nan;
    trace.decode_errors += decode_errors;
    trace.panes_created += agg_trace.panes_created;
    trace.buckets_emitted += agg_trace.buckets_emitted;
    trace.buckets_filled += agg_trace.buckets_filled;
    merge_scan_trace(trace.scan_trace, it.trace());
    return Status::OK();
}

Status RollupEngine::rollup_series(uint64_t series_id,
                                   Timestamp start_ts,
                                   Timestamp end_ts,
                                   const RollupQueryOptions& options,
                                   std::vector<RollupBucket>& out_buckets,
                                   RollupTrace* out_trace) const {
    const auto t0 = SteadyClock::now();
    out_buckets.clear();

    if (query_engine_ == nullptr) {
        return Status::InvalidArgument("RollupEngine has null QueryEngine");
    }

    const ReadSnapshot snapshot = query_engine_->capture_snapshot(
        options.read_options.snapshot_sequence, options.read_options.pin_snapshot_sequence);

    RollupTrace trace{};
    Status s = execute_series_with_snapshot(
        snapshot, series_id, start_ts, end_ts, options, &out_buckets, nullptr, trace);

    trace.latency_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());
    record_stats(trace);
    if (out_trace != nullptr) {
        *out_trace = trace;
    }
    return s;
}

Status RollupEngine::rollup_series_each(uint64_t series_id,
                                        Timestamp start_ts,
                                        Timestamp end_ts,
                                        const RollupQueryOptions& options,
                                        const BucketCallback& visitor,
                                        RollupTrace* out_trace) const {
    const auto t0 = SteadyClock::now();

    if (query_engine_ == nullptr) {
        return Status::InvalidArgument("RollupEngine has null QueryEngine");
    }
    if (!visitor) {
        return Status::InvalidArgument("RollupEngine::rollup_series_each requires a valid visitor");
    }

    const ReadSnapshot snapshot = query_engine_->capture_snapshot(
        options.read_options.snapshot_sequence, options.read_options.pin_snapshot_sequence);

    RollupTrace trace{};
    Status s = execute_series_with_snapshot(
        snapshot, series_id, start_ts, end_ts, options, nullptr, &visitor, trace);

    trace.latency_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());
    record_stats(trace);
    if (out_trace != nullptr) {
        *out_trace = trace;
    }
    return s;
}

Status RollupEngine::rollup_multi_series(const std::vector<uint64_t>& series_ids,
                                         Timestamp start_ts,
                                         Timestamp end_ts,
                                         const RollupQueryOptions& options,
                                         std::vector<RollupBucket>& out_buckets,
                                         RollupTrace* out_trace) const {
    const auto t0 = SteadyClock::now();
    out_buckets.clear();

    if (query_engine_ == nullptr) {
        return Status::InvalidArgument("RollupEngine has null QueryEngine");
    }

    // Pin one single consistent MVCC snapshot across all requested series
    const ReadSnapshot snapshot = query_engine_->capture_snapshot(
        options.read_options.snapshot_sequence, options.read_options.pin_snapshot_sequence);

    RollupTrace total_trace{};
    RollupQueryOptions per_series_opts = options;
    Status final_status = Status::OK();

    for (uint64_t sid : series_ids) {
        if (options.max_buckets > 0) {
            if (out_buckets.size() >= options.max_buckets) {
                break;
            }
            per_series_opts.max_buckets = options.max_buckets - out_buckets.size();
        }
        Status s = execute_series_with_snapshot(
            snapshot, sid, start_ts, end_ts, per_series_opts, &out_buckets, nullptr, total_trace);
        if (!s.ok()) {
            final_status = std::move(s);
            break;
        }
    }

    total_trace.latency_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());
    record_stats(total_trace);
    if (out_trace != nullptr) {
        *out_trace = total_trace;
    }
    return final_status;
}

Status RollupEngine::rollup_range(const UserKey& start_key,
                                  const UserKey& end_key,
                                  const RollupQueryOptions& options,
                                  std::vector<RollupBucket>& out_buckets,
                                  RollupTrace* out_trace) const {
    const auto t0 = SteadyClock::now();
    out_buckets.clear();

    if (query_engine_ == nullptr) {
        return Status::InvalidArgument("RollupEngine has null QueryEngine");
    }
    if (options.encoding == ValueEncoding::Custom && !options.custom_decoder) {
        return Status::InvalidArgument(
            "RollupQueryOptions::custom_decoder must be set when encoding == ValueEncoding::Custom");
    }

    RollupOptions effective_opts = options.rollup;
    if (options.align_to_range_start) {
        effective_opts.alignment_offset = start_key.timestamp;
    }

    Status s = effective_opts.validate();
    if (!s.ok()) {
        return s;
    }

    ScanOptions scan_opts{};
    scan_opts.read_options = options.read_options;
    scan_opts.read_options.include_tombstones = false;
    scan_opts.start_inclusive = options.start_inclusive;
    scan_opts.end_inclusive = options.end_inclusive;

    ScanIterator it = query_engine_->new_scan_iterator(start_key, end_key, scan_opts);

    RollupAggregator agg(0, effective_opts);
    s = agg.init();
    if (!s.ok()) {
        return s;
    }

    RollupTrace total_trace{};
    bool has_active_series = false;
    uint64_t active_series = 0;

    auto flush_active = [&]() -> Status {
        if (!has_active_series) {
            return Status::OK();
        }
        Status fs = agg.finish(out_buckets);
        const RollupTrace& st = agg.trace();
        total_trace.points_processed += st.points_processed;
        total_trace.points_skipped_nan += st.points_skipped_nan;
        total_trace.panes_created += st.panes_created;
        total_trace.buckets_emitted += st.buckets_emitted;
        total_trace.buckets_filled += st.buckets_filled;
        has_active_series = false;
        return fs;
    };

    for (; it.valid(); it.next()) {
        if (options.max_buckets > 0 && out_buckets.size() >= options.max_buckets) {
            break;
        }

        double val = 0.0;
        if (!decode_value(it.value(), options, val)) {
            ++total_trace.decode_errors;
            if (!options.skip_decode_errors) {
                s = Status::Corruption("Failed to decode numeric telemetry payload during rollup");
                break;
            }
            continue;
        }

        const UserKey key = it.key();
        if (!has_active_series || key.series_id != active_series) {
            if (has_active_series) {
                s = flush_active();
                if (!s.ok()) {
                    break;
                }
                if (options.max_buckets > 0 && out_buckets.size() >= options.max_buckets) {
                    break;
                }
            }
            active_series = key.series_id;
            has_active_series = true;
            agg.reset(active_series);
            if (options.max_buckets > 0) {
                agg.set_max_buckets(options.max_buckets - out_buckets.size());
            }
        }

        s = agg.add(key.timestamp, val, out_buckets);
        if (!s.ok()) {
            break;
        }
        if (agg.stopped()) {
            break;
        }
    }

    if (s.ok() && !it.status().ok()) {
        s = it.status();
    }
    if (s.ok()) {
        s = flush_active();
    }

    total_trace.scan_trace = it.trace();
    total_trace.latency_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count());
    record_stats(total_trace);
    if (out_trace != nullptr) {
        *out_trace = total_trace;
    }
    return s;
}

Status RollupEngine::downsample_to_memtable(uint64_t source_series_id,
                                            uint64_t target_series_id,
                                            Timestamp start_ts,
                                            Timestamp end_ts,
                                            AggregationType metric,
                                            const RollupQueryOptions& options,
                                            SkipListMemTable& target_memtable,
                                            uint64_t start_sequence,
                                            uint64_t* out_points_written,
                                            RollupTrace* out_trace,
                                            bool use_window_end_ts) const {
    if (out_points_written != nullptr) {
        *out_points_written = 0;
    }

    uint64_t written = 0;
    Status write_status = Status::OK();
    char encoded_buf[8];

    Status s = rollup_series_each(
        source_series_id, start_ts, end_ts, options,
        [&](const RollupBucket& bucket) -> bool {
            const Timestamp ts = use_window_end_ts ? bucket.window_end : bucket.window_start;
            encode_float64_le(bucket.metric(metric), encoded_buf);
            Status ps = target_memtable.put(
                target_series_id, ts, std::string_view(encoded_buf, 8), start_sequence + written);
            if (!ps.ok()) {
                write_status = std::move(ps);
                return false;
            }
            ++written;
            return true;
        },
        out_trace);

    if (out_points_written != nullptr) {
        *out_points_written = written;
    }
    if (!write_status.ok()) {
        return write_status;
    }
    return s;
}

} // namespace vortex
