#include "vortex/compaction.hpp"
#include "vortex/block_cache.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace vortex {

namespace {

using SteadyClock = std::chrono::steady_clock;

void sort_level_files(std::vector<TableFileMeta>& files,
                      CompactionStrategy strategy,
                      size_t level) {
    if (strategy == CompactionStrategy::Levelled && level >= 1) {
        std::sort(files.begin(), files.end(), [](const TableFileMeta& a, const TableFileMeta& b) {
            const int cmp = UserKey::compare(a.smallest_key, b.smallest_key);
            if (cmp != 0) {
                return cmp < 0;
            }
            return a.file_number < b.file_number;
        });
    } else {
        std::sort(files.begin(), files.end(), [](const TableFileMeta& a, const TableFileMeta& b) {
            return a.file_number < b.file_number;
        });
    }
}

void expand_range(UserKey& min_k, UserKey& max_k, bool& has_range, const TableFileMeta& f) noexcept {
    if (!f.has_keys) {
        return;
    }
    if (!has_range) {
        min_k = f.smallest_key;
        max_k = f.largest_key;
        has_range = true;
    } else {
        if (f.smallest_key < min_k) {
            min_k = f.smallest_key;
        }
        if (f.largest_key > max_k) {
            max_k = f.largest_key;
        }
    }
}

struct SizeBucket {
    std::vector<TableFileMeta> files;
    uint64_t total_bytes{0};
    double avg_bytes{0.0};
};

std::vector<SizeBucket> build_size_buckets(const std::vector<TableFileMeta>& candidates,
                                           double low_ratio,
                                           double high_ratio,
                                           uint64_t min_sstable_bytes) {
    std::vector<TableFileMeta> sorted = candidates;
    std::sort(sorted.begin(), sorted.end(), [](const TableFileMeta& a, const TableFileMeta& b) {
        if (a.file_size != b.file_size) {
            return a.file_size < b.file_size;
        }
        return a.file_number < b.file_number;
    });

    std::vector<SizeBucket> buckets;
    for (const auto& f : sorted) {
        bool placed = false;
        const double sz = static_cast<double>(f.file_size);
        for (auto& bucket : buckets) {
            const bool both_small =
                f.file_size < min_sstable_bytes &&
                bucket.avg_bytes < static_cast<double>(min_sstable_bytes);
            const bool within_ratio =
                sz >= bucket.avg_bytes * low_ratio &&
                sz <= bucket.avg_bytes * high_ratio;
            if (both_small || within_ratio) {
                bucket.files.push_back(f);
                bucket.total_bytes += f.file_size;
                bucket.avg_bytes =
                    static_cast<double>(bucket.total_bytes) /
                    static_cast<double>(bucket.files.size());
                placed = true;
                break;
            }
        }
        if (!placed) {
            SizeBucket b;
            b.files.push_back(f);
            b.total_bytes = f.file_size;
            b.avg_bytes = static_cast<double>(f.file_size);
            buckets.push_back(std::move(b));
        }
    }
    return buckets;
}

} // namespace

// ============================================================================
// LevelSnapshot
// ============================================================================

std::vector<TableFileMeta> LevelSnapshot::all_files_in_read_order() const {
    std::vector<TableFileMeta> result;
    result.reserve(total_files());

    if (!levels.empty()) {
        // L0 files can overlap; iterate newest (highest file_number) to oldest.
        std::vector<TableFileMeta> l0 = levels[0];
        std::sort(l0.begin(), l0.end(), [](const TableFileMeta& a, const TableFileMeta& b) {
            return a.file_number > b.file_number;
        });
        for (auto& f : l0) {
            result.push_back(std::move(f));
        }
    }

    for (size_t lvl = 1; lvl < levels.size(); ++lvl) {
        // For higher levels, preserve newest-first tie breaking if files overlap (SizeTiered),
        // while keeping non-overlapping L1+ tables in sorted order.
        std::vector<TableFileMeta> copy = levels[lvl];
        std::sort(copy.begin(), copy.end(), [](const TableFileMeta& a, const TableFileMeta& b) {
            return a.file_number > b.file_number;
        });
        for (auto& f : copy) {
            result.push_back(std::move(f));
        }
    }

    return result;
}

MergeIterator LevelSnapshot::new_merge_iterator(MergeIteratorOptions options) const {
    MergeIteratorBuilder builder(options);
    auto ordered = all_files_in_read_order();
    for (const auto& meta : ordered) {
        if (meta.reader != nullptr) {
            builder.add_sstable(meta.reader);
        }
    }
    return builder.build();
}

// ============================================================================
// IoRateLimiter
// ============================================================================

uint64_t IoRateLimiter::compute_default_burst(uint64_t bytes_per_sec) noexcept {
    if (bytes_per_sec == 0) {
        return 0;
    }
    // 100 ms burst window, minimum 1 byte.
    return std::max<uint64_t>(1ULL, bytes_per_sec / 10ULL);
}

IoRateLimiter::IoRateLimiter(uint64_t bytes_per_sec, uint64_t burst_bytes)
    : bytes_per_sec_(bytes_per_sec)
    , burst_bytes_(burst_bytes > 0 ? burst_bytes : compute_default_burst(bytes_per_sec))
    , available_tokens_(static_cast<double>(burst_bytes_))
    , last_refill_(SteadyClock::now()) {}

void IoRateLimiter::refill_locked(SteadyClock::time_point now) noexcept {
    if (bytes_per_sec_ == 0) {
        last_refill_ = now;
        return;
    }
    if (now <= last_refill_) {
        return;
    }
    const double elapsed_sec =
        std::chrono::duration<double>(now - last_refill_).count();
    const double added = elapsed_sec * static_cast<double>(bytes_per_sec_);
    available_tokens_ = std::min(static_cast<double>(burst_bytes_), available_tokens_ + added);
    last_refill_ = now;
}

bool IoRateLimiter::request(uint64_t bytes) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (cancelled_) {
        return false;
    }
    if (bytes == 0) {
        return true;
    }

    ++total_requests_;

    if (bytes_per_sec_ == 0) {
        total_bytes_granted_ += bytes;
        return true;
    }

    uint64_t remaining = bytes;
    bool throttled_this_request = false;

    while (remaining > 0) {
        if (cancelled_) {
            return false;
        }
        if (bytes_per_sec_ == 0) {
            total_bytes_granted_ += remaining;
            return true;
        }

        const auto now = SteadyClock::now();
        refill_locked(now);

        const uint64_t effective_burst = std::max<uint64_t>(1ULL, burst_bytes_);
        const uint64_t chunk = std::min(remaining, effective_burst);
        const double chunk_d = static_cast<double>(chunk);

        if (available_tokens_ >= chunk_d) {
            available_tokens_ -= chunk_d;
            remaining -= chunk;
            total_bytes_granted_ += chunk;
            continue;
        }

        if (!throttled_this_request) {
            ++total_throttled_requests_;
            throttled_this_request = true;
        }

        const double deficit = chunk_d - available_tokens_;
        const double wait_sec = deficit / static_cast<double>(bytes_per_sec_);
        const uint64_t wait_us = std::max<uint64_t>(
            1ULL, static_cast<uint64_t>(std::ceil(wait_sec * 1e6)));

        const auto sleep_start = SteadyClock::now();
        cv_.wait_for(lock, std::chrono::microseconds(wait_us), [this]() {
            return cancelled_ || bytes_per_sec_ == 0;
        });
        const auto sleep_end = SteadyClock::now();
        const auto slept_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                  sleep_end - sleep_start)
                                  .count();
        if (slept_us > 0) {
            total_sleep_micros_ += static_cast<uint64_t>(slept_us);
        }
    }

    return true;
}

void IoRateLimiter::set_bytes_per_sec(uint64_t bytes_per_sec, uint64_t burst_bytes) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto now = SteadyClock::now();
        const uint64_t old_rate = bytes_per_sec_;
        if (old_rate > 0) {
            refill_locked(now);
        } else {
            last_refill_ = now;
        }
        bytes_per_sec_ = bytes_per_sec;
        burst_bytes_ =
            burst_bytes > 0 ? burst_bytes : compute_default_burst(bytes_per_sec);
        if (old_rate == 0 && bytes_per_sec_ > 0) {
            available_tokens_ = static_cast<double>(burst_bytes_);
        } else if (bytes_per_sec_ > 0) {
            available_tokens_ = std::min(available_tokens_, static_cast<double>(burst_bytes_));
        } else {
            available_tokens_ = 0.0;
        }
    }
    cv_.notify_all();
}

void IoRateLimiter::cancel() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_ = true;
    }
    cv_.notify_all();
}

void IoRateLimiter::reset() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_ = false;
        last_refill_ = SteadyClock::now();
        available_tokens_ = static_cast<double>(burst_bytes_);
    }
    cv_.notify_all();
}

uint64_t IoRateLimiter::bytes_per_sec() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return bytes_per_sec_;
}

uint64_t IoRateLimiter::burst_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return burst_bytes_;
}

uint64_t IoRateLimiter::total_bytes_granted() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_bytes_granted_;
}

uint64_t IoRateLimiter::total_requests() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_requests_;
}

uint64_t IoRateLimiter::total_throttled_requests() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_throttled_requests_;
}

uint64_t IoRateLimiter::total_sleep_micros() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_sleep_micros_;
}

// ============================================================================
// CompactionEngine
// ============================================================================

CompactionEngine::CompactionEngine(CompactionOptions options)
    : options_(std::move(options))
    , rate_limiter_(options_.io_rate_limit_bytes_per_sec, options_.io_rate_limit_burst_bytes) {
    options_.num_levels = std::max<size_t>(3, options_.num_levels);
    options_.l0_compaction_trigger = std::max<size_t>(1, options_.l0_compaction_trigger);
    options_.l1_max_bytes = std::max<uint64_t>(1024ULL, options_.l1_max_bytes);
    options_.level_size_multiplier = std::max(1.5, options_.level_size_multiplier);
    options_.target_file_size_base = std::max<uint64_t>(1024ULL, options_.target_file_size_base);
    options_.target_file_size_multiplier = std::max(1.0, options_.target_file_size_multiplier);
    options_.size_tiered_min_threshold = std::max<size_t>(2, options_.size_tiered_min_threshold);
    options_.size_tiered_max_threshold =
        std::max(options_.size_tiered_min_threshold, options_.size_tiered_max_threshold);
    options_.size_tiered_bucket_low = std::clamp(options_.size_tiered_bucket_low, 0.05, 0.99);
    options_.size_tiered_bucket_high = std::max(1.01, options_.size_tiered_bucket_high);
    options_.io_pacing_chunk_bytes = std::max<uint64_t>(256ULL, options_.io_pacing_chunk_bytes);

    if (options_.data_dir.empty()) {
        options_.data_dir = std::filesystem::temp_directory_path() / "vortexdb_compaction_data";
    }

    std::error_code ec;
    std::filesystem::create_directories(options_.data_dir, ec);

    levels_.resize(options_.num_levels);
    stats_.level_compactions.assign(options_.num_levels, 0);

    if (options_.enable_background_compaction) {
        start_background();
    }
}

CompactionEngine::~CompactionEngine() {
    shutdown();
}

std::filesystem::path CompactionEngine::make_sstable_path(size_t level,
                                                          uint64_t file_number,
                                                          bool temp) const {
    std::ostringstream oss;
    oss << "L" << level << "_" << std::setw(6) << std::setfill('0') << file_number << ".sst";
    if (temp) {
        oss << ".tmp";
    }
    return options_.data_dir / oss.str();
}

uint64_t CompactionEngine::max_bytes_for_level(size_t level) const noexcept {
    if (level == 0) {
        return 0;
    }
    double limit = static_cast<double>(options_.l1_max_bytes);
    for (size_t i = 1; i < level; ++i) {
        limit *= options_.level_size_multiplier;
    }
    if (limit >= static_cast<double>(std::numeric_limits<uint64_t>::max() / 2)) {
        return std::numeric_limits<uint64_t>::max() / 2;
    }
    return static_cast<uint64_t>(limit);
}

uint64_t CompactionEngine::target_file_size_for_level(size_t level) const noexcept {
    double target = static_cast<double>(options_.target_file_size_base);
    for (size_t i = 1; i < level; ++i) {
        target *= options_.target_file_size_multiplier;
    }
    if (target >= static_cast<double>(std::numeric_limits<uint64_t>::max() / 2)) {
        return std::numeric_limits<uint64_t>::max() / 2;
    }
    return std::max<uint64_t>(1024ULL, static_cast<uint64_t>(target));
}

Status CompactionEngine::ingest_memtable(const SkipListMemTable& memtable,
                                         TableFileMeta* out_meta) {
    if (memtable.entry_count() == 0) {
        if (out_meta != nullptr) {
            *out_meta = TableFileMeta{};
        }
        return Status::OK();
    }

    uint64_t file_num = 0;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (stopping_) {
            return Status::InvalidArgument("CompactionEngine is shut down");
        }
        file_num = next_file_number_++;
    }

    const auto tmp_path = make_sstable_path(0, file_num, true);
    const auto final_path = make_sstable_path(0, file_num, false);

    auto cleanup_tmp = [&]() {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    };

    SSTableBuilder builder(tmp_path, options_.sstable_options);
    Status s = builder.open();
    if (!s.ok()) {
        cleanup_tmp();
        return s;
    }

    UserKey smallest_key{};
    UserKey largest_key{};
    bool has_keys = false;

    auto it = memtable.new_iterator();
    for (it.seek_to_first(); it.valid(); it.next()) {
        const MemTableKey& k = it.key();
        s = builder.add(k, it.value(), it.entry_type());
        if (!s.ok()) {
            builder.abandon();
            cleanup_tmp();
            return s;
        }
        const UserKey uk{k.series_id, k.timestamp};
        if (!has_keys) {
            smallest_key = uk;
            has_keys = true;
        }
        largest_key = uk;
    }

    s = builder.finish();
    if (!s.ok()) {
        builder.abandon();
        cleanup_tmp();
        return s;
    }

    const SSTableMetadata sst_meta = builder.metadata();

    std::error_code ec;
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        cleanup_tmp();
        return Status::IOError("Failed to finalize flushed L0 SSTable: " + ec.message());
    }

    std::unique_ptr<SSTableReader> raw_reader;
    s = SSTableReader::open(final_path, raw_reader, options_.sstable_options);
    if (!s.ok()) {
        std::error_code rm_ec;
        std::filesystem::remove(final_path, rm_ec);
        return s;
    }

    TableFileMeta meta;
    meta.file_number = file_num;
    meta.level = 0;
    meta.path = final_path;
    meta.file_size = sst_meta.file_size;
    meta.entry_count = sst_meta.entry_count;
    meta.min_sequence = sst_meta.min_sequence;
    meta.max_sequence = sst_meta.max_sequence;
    meta.smallest_key = smallest_key;
    meta.largest_key = largest_key;
    meta.has_keys = has_keys;
    meta.reader = std::shared_ptr<const SSTableReader>(std::move(raw_reader));

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        levels_[0].push_back(meta);
        sort_level_files(levels_[0], options_.strategy, 0);
        ++version_;
        stats_.current_version = version_;
    }

    if (out_meta != nullptr) {
        *out_meta = meta;
    }

    state_cv_.notify_all();
    return Status::OK();
}

FlushCallback CompactionEngine::make_flush_callback() {
    return [this](const MemTableSnapshot& snap) -> Status {
        if (!snap.memtable) {
            return Status::OK();
        }
        return ingest_memtable(*snap.memtable, nullptr);
    };
}

Status CompactionEngine::register_sstable(const std::filesystem::path& path,
                                          size_t level,
                                          TableFileMeta* out_meta) {
    if (level >= options_.num_levels) {
        return Status::InvalidArgument("Target LSM level out of bounds");
    }

    std::unique_ptr<SSTableReader> raw_reader;
    Status s = SSTableReader::open(path, raw_reader, options_.sstable_options);
    if (!s.ok()) {
        return s;
    }

    const SSTableMetadata sst_meta = raw_reader->metadata();
    if (sst_meta.entry_count == 0) {
        return Status::InvalidArgument("Cannot register an empty SSTable into CompactionEngine");
    }

    MemTableKey smallest_mk;
    MemTableKey largest_mk;
    s = raw_reader->key_bounds(smallest_mk, largest_mk);
    if (!s.ok()) {
        return s;
    }

    TableFileMeta meta;
    meta.level = level;
    meta.path = path;
    meta.file_size = sst_meta.file_size;
    meta.entry_count = sst_meta.entry_count;
    meta.min_sequence = sst_meta.min_sequence;
    meta.max_sequence = sst_meta.max_sequence;
    meta.smallest_key = UserKey{smallest_mk.series_id, smallest_mk.timestamp};
    meta.largest_key = UserKey{largest_mk.series_id, largest_mk.timestamp};
    meta.has_keys = true;
    meta.reader = std::shared_ptr<const SSTableReader>(std::move(raw_reader));

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (stopping_) {
            return Status::InvalidArgument("CompactionEngine is shut down");
        }
        if (options_.strategy == CompactionStrategy::Levelled && level >= 1) {
            for (const auto& existing : levels_[level]) {
                if (existing.overlaps(meta)) {
                    return Status::InvalidArgument(
                        "Cannot register overlapping SSTable into levelled tier L" +
                        std::to_string(level));
                }
            }
        }
        meta.file_number = next_file_number_++;
        levels_[level].push_back(meta);
        sort_level_files(levels_[level], options_.strategy, level);
        ++version_;
        stats_.current_version = version_;
    }

    if (out_meta != nullptr) {
        *out_meta = meta;
    }

    state_cv_.notify_all();
    return Status::OK();
}

Status CompactionEngine::recover_from_data_dir(size_t* out_loaded_files) {
    if (out_loaded_files != nullptr) {
        *out_loaded_files = 0;
    }

    std::error_code ec;
    if (!std::filesystem::exists(options_.data_dir, ec) || ec) {
        return Status::OK();
    }

    struct DiscoveredFile {
        size_t level{0};
        uint64_t file_number{0};
        std::filesystem::path path;
    };

    auto parse_sstable_filename = [](const std::string& name,
                                     size_t& out_level,
                                     uint64_t& out_file_num) -> bool {
        if (name.size() < 7 || name[0] != 'L') {
            return false;
        }
        const std::string_view sv(name);
        if (sv.size() <= 4 || sv.substr(sv.size() - 4) != ".sst") {
            return false;
        }
        const size_t underscore = sv.find('_');
        if (underscore == std::string_view::npos || underscore <= 1 ||
            underscore + 1 >= sv.size() - 4) {
            return false;
        }

        const std::string_view level_sv = sv.substr(1, underscore - 1);
        const std::string_view num_sv = sv.substr(underscore + 1, (sv.size() - 4) - (underscore + 1));

        size_t lvl = 0;
        for (char c : level_sv) {
            if (c < '0' || c > '9') return false;
            lvl = lvl * 10 + static_cast<size_t>(c - '0');
        }
        uint64_t fnum = 0;
        for (char c : num_sv) {
            if (c < '0' || c > '9') return false;
            if (fnum > (std::numeric_limits<uint64_t>::max)() / 10) return false;
            fnum = fnum * 10 + static_cast<uint64_t>(c - '0');
        }
        if (fnum == 0) {
            return false;
        }
        out_level = lvl;
        out_file_num = fnum;
        return true;
    };

    std::vector<DiscoveredFile> discovered;
    for (const auto& entry : std::filesystem::directory_iterator(options_.data_dir, ec)) {
        if (ec) {
            return Status::IOError("Failed to enumerate SSTable data_dir: " + ec.message());
        }
        if (!entry.is_regular_file(ec) || ec) {
            ec.clear();
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.size() > 8 &&
            std::string_view(fname).substr(fname.size() - 8) == ".sst.tmp") {
            std::error_code rm_ec;
            std::filesystem::remove(entry.path(), rm_ec);
            continue;
        }
        size_t lvl = 0;
        uint64_t fnum = 0;
        if (parse_sstable_filename(fname, lvl, fnum)) {
            if (lvl >= options_.num_levels) {
                return Status::Corruption(
                    "Recovered SSTable level exceeds configured num_levels: " + fname);
            }
            discovered.push_back(DiscoveredFile{lvl, fnum, entry.path()});
        }
    }

    std::sort(discovered.begin(), discovered.end(),
              [](const DiscoveredFile& a, const DiscoveredFile& b) {
                  if (a.level != b.level) return a.level < b.level;
                  return a.file_number < b.file_number;
              });

    std::vector<TableFileMeta> loaded;
    loaded.reserve(discovered.size());
    uint64_t max_file_num = 0;

    for (const auto& df : discovered) {
        std::unique_ptr<SSTableReader> raw_reader;
        Status s = SSTableReader::open(df.path, raw_reader, options_.sstable_options);
        if (!s.ok()) {
            return s;
        }
        const SSTableMetadata sst_meta = raw_reader->metadata();
        if (sst_meta.entry_count == 0) {
            continue;
        }
        MemTableKey smallest_mk;
        MemTableKey largest_mk;
        s = raw_reader->key_bounds(smallest_mk, largest_mk);
        if (!s.ok()) {
            return s;
        }

        TableFileMeta meta;
        meta.file_number = df.file_number;
        meta.level = df.level;
        meta.path = df.path;
        meta.file_size = sst_meta.file_size;
        meta.entry_count = sst_meta.entry_count;
        meta.min_sequence = sst_meta.min_sequence;
        meta.max_sequence = sst_meta.max_sequence;
        meta.smallest_key = UserKey{smallest_mk.series_id, smallest_mk.timestamp};
        meta.largest_key = UserKey{largest_mk.series_id, largest_mk.timestamp};
        meta.has_keys = true;
        meta.reader = std::shared_ptr<const SSTableReader>(std::move(raw_reader));

        if (df.file_number > max_file_num) {
            max_file_num = df.file_number;
        }
        loaded.push_back(std::move(meta));
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (stopping_) {
            return Status::InvalidArgument("CompactionEngine is shut down");
        }

        // Verify invariants before mutating state so recovery is atomic.
        for (size_t i = 0; i < loaded.size(); ++i) {
            const auto& meta = loaded[i];
            for (size_t j = i + 1; j < loaded.size(); ++j) {
                if (loaded[j].file_number == meta.file_number) {
                    return Status::Corruption(
                        "Duplicate SSTable file_number found on disk during recovery");
                }
                if (options_.strategy == CompactionStrategy::Levelled &&
                    meta.level >= 1 && loaded[j].level == meta.level &&
                    loaded[j].overlaps(meta)) {
                    return Status::Corruption(
                        "Overlapping SSTables found in levelled tier L" +
                        std::to_string(meta.level) + " during recovery");
                }
            }
            for (const auto& lvl : levels_) {
                for (const auto& existing : lvl) {
                    if (existing.file_number == meta.file_number) {
                        return Status::AlreadyExists(
                            "Duplicate SSTable file_number during recovery");
                    }
                }
            }
            if (options_.strategy == CompactionStrategy::Levelled && meta.level >= 1) {
                for (const auto& existing : levels_[meta.level]) {
                    if (existing.overlaps(meta)) {
                        return Status::Corruption(
                            "Overlapping SSTables found in levelled tier L" +
                            std::to_string(meta.level) + " during recovery");
                    }
                }
            }
        }

        for (auto& meta : loaded) {
            const size_t lvl = meta.level;
            levels_[lvl].push_back(std::move(meta));
        }
        for (size_t lvl = 0; lvl < levels_.size(); ++lvl) {
            sort_level_files(levels_[lvl], options_.strategy, lvl);
        }
        if (max_file_num >= next_file_number_) {
            next_file_number_ = max_file_num + 1;
        }
        if (!loaded.empty()) {
            ++version_;
            stats_.current_version = version_;
        }
    }

    if (out_loaded_files != nullptr) {
        *out_loaded_files = loaded.size();
    }
    state_cv_.notify_all();
    return Status::OK();
}

double CompactionEngine::compute_level_score_locked(size_t level) const {
    if (level >= options_.num_levels) {
        return 0.0;
    }

    if (options_.strategy == CompactionStrategy::SizeTiered) {
        std::vector<TableFileMeta> available;
        available.reserve(levels_[level].size());
        for (const auto& f : levels_[level]) {
            if (compacting_files_.find(f.file_number) == compacting_files_.end()) {
                available.push_back(f);
            }
        }
        if (available.empty()) {
            return 0.0;
        }
        auto buckets = build_size_buckets(
            available,
            options_.size_tiered_bucket_low,
            options_.size_tiered_bucket_high,
            options_.size_tiered_min_sstable_bytes);
        size_t max_bucket = 0;
        for (const auto& b : buckets) {
            max_bucket = std::max(max_bucket, b.files.size());
        }
        return static_cast<double>(max_bucket) /
               static_cast<double>(options_.size_tiered_min_threshold);
    }

    // Levelled strategy: bottommost level has no deeper tier to compact into automatically.
    if (level + 1 >= options_.num_levels) {
        return 0.0;
    }

    if (level == 0) {
        size_t available_count = 0;
        for (const auto& f : levels_[0]) {
            if (compacting_files_.find(f.file_number) == compacting_files_.end()) {
                ++available_count;
            }
        }
        return static_cast<double>(available_count) /
               static_cast<double>(options_.l0_compaction_trigger);
    }

    uint64_t available_bytes = 0;
    for (const auto& f : levels_[level]) {
        if (compacting_files_.find(f.file_number) == compacting_files_.end()) {
            available_bytes += f.file_size;
        }
    }
    const uint64_t limit = max_bytes_for_level(level);
    return limit == 0 ? 0.0 : static_cast<double>(available_bytes) / static_cast<double>(limit);
}

bool CompactionEngine::is_bottommost_locked(
    size_t input_level,
    size_t output_level,
    const std::unordered_set<uint64_t>& selected_ids,
    const UserKey& min_k,
    const UserKey& max_k) const {
    // 1. Check all strictly deeper levels for any overlapping SSTable.
    for (size_t lvl = output_level + 1; lvl < options_.num_levels; ++lvl) {
        for (const auto& f : levels_[lvl]) {
            if (f.overlaps(min_k, max_k)) {
                return false;
            }
        }
    }

    // 2. Check unselected files in output_level (important in SizeTiered mode).
    for (const auto& f : levels_[output_level]) {
        if (selected_ids.find(f.file_number) == selected_ids.end() && f.overlaps(min_k, max_k)) {
            return false;
        }
    }

    // 3. In SizeTiered mode, unselected files in input_level may hold older versions.
    if (options_.strategy == CompactionStrategy::SizeTiered) {
        for (const auto& f : levels_[input_level]) {
            if (selected_ids.find(f.file_number) == selected_ids.end() &&
                f.overlaps(min_k, max_k)) {
                return false;
            }
        }
    }

    return true;
}

std::optional<CompactionPlan> CompactionEngine::pick_levelled_locked(
    std::optional<size_t> forced_level,
    bool force_rewrite) const {
    auto build_for_level = [&](size_t level, double score) -> std::optional<CompactionPlan> {
        if (level >= options_.num_levels || levels_[level].empty()) {
            return std::nullopt;
        }

        // Bottommost explicit in-place rewrite (only when explicitly forced).
        if (level + 1 >= options_.num_levels) {
            CompactionPlan plan;
            plan.input_level = level;
            plan.output_level = level;
            plan.score = score;
            plan.trivial_move = false;

            std::unordered_set<uint64_t> selected_ids;
            UserKey min_k{};
            UserKey max_k{};
            bool has_range = false;

            for (const auto& f : levels_[level]) {
                if (compacting_files_.find(f.file_number) != compacting_files_.end()) {
                    return std::nullopt;
                }
                plan.primary_inputs.push_back(f);
                selected_ids.insert(f.file_number);
                expand_range(min_k, max_k, has_range, f);
            }
            if (plan.primary_inputs.empty()) {
                return std::nullopt;
            }
            std::sort(plan.primary_inputs.begin(), plan.primary_inputs.end(),
                      [](const TableFileMeta& a, const TableFileMeta& b) {
                          return a.file_number > b.file_number;
                      });
            plan.smallest_key = min_k;
            plan.largest_key = max_k;
            plan.is_bottommost = is_bottommost_locked(level, level, selected_ids, min_k, max_k);
            return plan;
        }

        const size_t output_level = level + 1;

        if (level == 0) {
            // Try seeds from oldest L0 file forward; transitively expand overlapping L0 files.
            std::vector<TableFileMeta> l0_sorted = levels_[0];
            std::sort(l0_sorted.begin(), l0_sorted.end(),
                      [](const TableFileMeta& a, const TableFileMeta& b) {
                          return a.file_number < b.file_number;
                      });

            for (const auto& seed : l0_sorted) {
                if (compacting_files_.find(seed.file_number) != compacting_files_.end()) {
                    continue;
                }

                std::vector<TableFileMeta> selected_l0;
                std::unordered_set<uint64_t> selected_ids;
                UserKey min_k{};
                UserKey max_k{};
                bool has_range = false;

                selected_l0.push_back(seed);
                selected_ids.insert(seed.file_number);
                expand_range(min_k, max_k, has_range, seed);

                bool conflict = false;
                bool expanded = true;
                while (expanded && !conflict) {
                    expanded = false;
                    for (const auto& f : l0_sorted) {
                        if (selected_ids.find(f.file_number) != selected_ids.end()) {
                            continue;
                        }
                        if (has_range && f.overlaps(min_k, max_k)) {
                            if (compacting_files_.find(f.file_number) != compacting_files_.end()) {
                                conflict = true;
                                break;
                            }
                            selected_l0.push_back(f);
                            selected_ids.insert(f.file_number);
                            expand_range(min_k, max_k, has_range, f);
                            expanded = true;
                        }
                    }
                }
                if (conflict) {
                    continue;
                }

                // Collect all overlapping files in L1.
                std::vector<TableFileMeta> selected_l1;
                for (const auto& f : levels_[output_level]) {
                    if (has_range && f.overlaps(min_k, max_k)) {
                        if (compacting_files_.find(f.file_number) != compacting_files_.end()) {
                            conflict = true;
                            break;
                        }
                        selected_l1.push_back(f);
                        selected_ids.insert(f.file_number);
                    }
                }
                if (conflict) {
                    continue;
                }

                for (const auto& f : selected_l1) {
                    expand_range(min_k, max_k, has_range, f);
                }

                // Order L0 inputs newest -> oldest so MergeIterator breaks exact ties cleanly.
                std::sort(selected_l0.begin(), selected_l0.end(),
                          [](const TableFileMeta& a, const TableFileMeta& b) {
                              return a.file_number > b.file_number;
                          });

                CompactionPlan plan;
                plan.input_level = 0;
                plan.output_level = output_level;
                plan.score = score;
                plan.trivial_move = false;
                plan.primary_inputs = std::move(selected_l0);
                plan.secondary_inputs = std::move(selected_l1);
                plan.smallest_key = min_k;
                plan.largest_key = max_k;
                plan.is_bottommost =
                    is_bottommost_locked(0, output_level, selected_ids, min_k, max_k);
                return plan;
            }
            return std::nullopt;
        }

        // level >= 1: choose the non-compacting file with minimum overlapping bytes in level+1
        // to minimize write amplification (tie-break: largest file size, then smallest key).
        bool found_best = false;
        size_t best_idx = 0;
        uint64_t best_overlap_bytes = std::numeric_limits<uint64_t>::max();
        std::vector<TableFileMeta> best_secondary;

        for (size_t i = 0; i < levels_[level].size(); ++i) {
            const auto& candidate = levels_[level][i];
            if (compacting_files_.find(candidate.file_number) != compacting_files_.end()) {
                continue;
            }

            std::vector<TableFileMeta> overlapping;
            uint64_t overlap_bytes = 0;
            bool conflict = false;
            for (const auto& next_f : levels_[output_level]) {
                if (next_f.overlaps(candidate)) {
                    if (compacting_files_.find(next_f.file_number) != compacting_files_.end()) {
                        conflict = true;
                        break;
                    }
                    overlapping.push_back(next_f);
                    overlap_bytes += next_f.file_size;
                }
            }
            if (conflict) {
                continue;
            }

            const bool better =
                !found_best ||
                overlap_bytes < best_overlap_bytes ||
                (overlap_bytes == best_overlap_bytes &&
                 candidate.file_size > levels_[level][best_idx].file_size);
            if (better) {
                found_best = true;
                best_idx = i;
                best_overlap_bytes = overlap_bytes;
                best_secondary = std::move(overlapping);
            }
        }

        if (!found_best) {
            return std::nullopt;
        }

        const auto& chosen = levels_[level][best_idx];
        std::unordered_set<uint64_t> selected_ids;
        selected_ids.insert(chosen.file_number);

        UserKey min_k{};
        UserKey max_k{};
        bool has_range = false;
        expand_range(min_k, max_k, has_range, chosen);
        for (const auto& f : best_secondary) {
            selected_ids.insert(f.file_number);
            expand_range(min_k, max_k, has_range, f);
        }

        CompactionPlan plan;
        plan.input_level = level;
        plan.output_level = output_level;
        plan.score = score;
        plan.primary_inputs.push_back(chosen);
        plan.secondary_inputs = std::move(best_secondary);
        plan.smallest_key = min_k;
        plan.largest_key = max_k;
        plan.is_bottommost = is_bottommost_locked(level, output_level, selected_ids, min_k, max_k);
        plan.trivial_move = !force_rewrite && options_.enable_trivial_move &&
                            plan.primary_inputs.size() == 1 && plan.secondary_inputs.empty();
        return plan;
    };

    if (forced_level.has_value()) {
        const size_t lvl = *forced_level;
        return build_for_level(lvl, compute_level_score_locked(lvl));
    }

    // Score all non-bottommost levels and try candidates in descending priority order.
    struct ScoredLevel {
        size_t level;
        double score;
    };
    std::vector<ScoredLevel> candidates;
    for (size_t lvl = 0; lvl + 1 < options_.num_levels; ++lvl) {
        const double sc = compute_level_score_locked(lvl);
        if (sc >= 1.0) {
            candidates.push_back(ScoredLevel{lvl, sc});
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const ScoredLevel& a, const ScoredLevel& b) {
                         if (a.score != b.score) {
                             return a.score > b.score;
                         }
                         return a.level < b.level;
                     });

    for (const auto& c : candidates) {
        if (auto plan = build_for_level(c.level, c.score)) {
            return plan;
        }
    }
    return std::nullopt;
}

std::optional<CompactionPlan> CompactionEngine::pick_size_tiered_locked(
    std::optional<size_t> forced_level) const {
    if (forced_level.has_value()) {
        const size_t lvl = *forced_level;
        if (lvl >= options_.num_levels || levels_[lvl].empty()) {
            return std::nullopt;
        }

        std::vector<TableFileMeta> available;
        std::unordered_set<uint64_t> selected_ids;
        UserKey min_k{};
        UserKey max_k{};
        bool has_range = false;

        for (const auto& f : levels_[lvl]) {
            if (compacting_files_.find(f.file_number) == compacting_files_.end()) {
                available.push_back(f);
                selected_ids.insert(f.file_number);
                expand_range(min_k, max_k, has_range, f);
            }
        }
        if (available.empty()) {
            return std::nullopt;
        }

        std::sort(available.begin(), available.end(),
                  [](const TableFileMeta& a, const TableFileMeta& b) {
                      return a.file_number > b.file_number;
                  });

        const size_t output_level = std::min(lvl + 1, options_.num_levels - 1);
        CompactionPlan plan;
        plan.input_level = lvl;
        plan.output_level = output_level;
        plan.score = compute_level_score_locked(lvl);
        plan.trivial_move = false;
        plan.primary_inputs = std::move(available);
        plan.smallest_key = min_k;
        plan.largest_key = max_k;
        plan.is_bottommost = is_bottommost_locked(lvl, output_level, selected_ids, min_k, max_k);
        return plan;
    }

    bool found = false;
    size_t best_level = 0;
    double best_score = 0.0;
    std::vector<TableFileMeta> best_files;

    for (size_t lvl = 0; lvl < options_.num_levels; ++lvl) {
        std::vector<TableFileMeta> available;
        available.reserve(levels_[lvl].size());
        for (const auto& f : levels_[lvl]) {
            if (compacting_files_.find(f.file_number) == compacting_files_.end()) {
                available.push_back(f);
            }
        }
        if (available.size() < options_.size_tiered_min_threshold) {
            continue;
        }

        auto buckets = build_size_buckets(
            available,
            options_.size_tiered_bucket_low,
            options_.size_tiered_bucket_high,
            options_.size_tiered_min_sstable_bytes);

        for (auto& b : buckets) {
            if (b.files.size() < options_.size_tiered_min_threshold) {
                continue;
            }
            const double score =
                static_cast<double>(b.files.size()) /
                static_cast<double>(options_.size_tiered_min_threshold);
            if (!found || score > best_score) {
                found = true;
                best_level = lvl;
                best_score = score;
                best_files = std::move(b.files);
            }
        }
    }

    if (!found) {
        return std::nullopt;
    }

    if (best_files.size() > options_.size_tiered_max_threshold) {
        std::sort(best_files.begin(), best_files.end(),
                  [](const TableFileMeta& a, const TableFileMeta& b) {
                      return a.file_number < b.file_number;
                  });
        best_files.resize(options_.size_tiered_max_threshold);
    }

    // Order newest -> oldest for MergeIterator exact-key precedence.
    std::sort(best_files.begin(), best_files.end(),
              [](const TableFileMeta& a, const TableFileMeta& b) {
                  return a.file_number > b.file_number;
              });

    std::unordered_set<uint64_t> selected_ids;
    UserKey min_k{};
    UserKey max_k{};
    bool has_range = false;
    for (const auto& f : best_files) {
        selected_ids.insert(f.file_number);
        expand_range(min_k, max_k, has_range, f);
    }

    const size_t output_level = std::min(best_level + 1, options_.num_levels - 1);
    CompactionPlan plan;
    plan.input_level = best_level;
    plan.output_level = output_level;
    plan.score = best_score;
    plan.trivial_move = false;
    plan.primary_inputs = std::move(best_files);
    plan.smallest_key = min_k;
    plan.largest_key = max_k;
    plan.is_bottommost = is_bottommost_locked(best_level, output_level, selected_ids, min_k, max_k);
    return plan;
}

std::optional<CompactionPlan> CompactionEngine::pick_plan_locked(
    std::optional<size_t> forced_level,
    bool force_rewrite) const {
    if (options_.strategy == CompactionStrategy::SizeTiered) {
        return pick_size_tiered_locked(forced_level);
    }
    return pick_levelled_locked(forced_level, force_rewrite);
}

bool CompactionEngine::has_scheduled_work_locked() const {
    return pick_plan_locked(std::nullopt, false).has_value();
}

std::optional<CompactionPlan> CompactionEngine::claim_plan_locked(
    std::optional<size_t> forced_level,
    bool force_rewrite) {
    auto plan = pick_plan_locked(forced_level, force_rewrite);
    if (!plan.has_value()) {
        return std::nullopt;
    }
    for (const auto& f : plan->primary_inputs) {
        compacting_files_.insert(f.file_number);
    }
    for (const auto& f : plan->secondary_inputs) {
        compacting_files_.insert(f.file_number);
    }
    ++active_compactions_;
    return plan;
}

void CompactionEngine::release_claimed_locked(const CompactionPlan& plan) {
    for (const auto& f : plan.primary_inputs) {
        compacting_files_.erase(f.file_number);
    }
    for (const auto& f : plan.secondary_inputs) {
        compacting_files_.erase(f.file_number);
    }
}

std::optional<CompactionPlan> CompactionEngine::pick_compaction() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return pick_plan_locked(std::nullopt, false);
}

bool CompactionEngine::needs_compaction() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return has_scheduled_work_locked();
}

Status CompactionEngine::execute_trivial_move(CompactionPlan& plan,
                                              CompactionResult& result,
                                              bool from_background) {
    const auto start = SteadyClock::now();
    TableFileMeta moved = plan.primary_inputs[0];
    const uint64_t moved_id = moved.file_number;
    moved.level = plan.output_level;

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        auto& src = levels_[plan.input_level];
        src.erase(std::remove_if(src.begin(), src.end(),
                                 [moved_id](const TableFileMeta& f) {
                                     return f.file_number == moved_id;
                                 }),
                  src.end());

        levels_[plan.output_level].push_back(moved);
        sort_level_files(levels_[plan.output_level], options_.strategy, plan.output_level);

        release_claimed_locked(plan);
        if (active_compactions_ > 0) {
            --active_compactions_;
        }

        const auto dur_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - start)
                .count());

        result.executed = true;
        result.trivial_move = true;
        result.is_bottommost = plan.is_bottommost;
        result.input_level = plan.input_level;
        result.output_level = plan.output_level;
        result.input_files_primary = 1;
        result.input_files_secondary = 0;
        result.output_files = 1;
        result.input_bytes = moved.file_size;
        result.output_bytes = moved.file_size;
        result.entries_written = moved.entry_count;
        result.duration_us = dur_us;

        ++version_;
        stats_.compactions_completed += 1;
        stats_.trivial_moves += 1;
        stats_.total_input_files += 1;
        stats_.total_output_files += 1;
        stats_.total_input_bytes += moved.file_size;
        stats_.total_output_bytes += moved.file_size;
        stats_.total_entries_written += moved.entry_count;
        stats_.total_compaction_time_us += dur_us;
        stats_.current_version = version_;
        if (plan.output_level < stats_.level_compactions.size()) {
            stats_.level_compactions[plan.output_level] += 1;
        }
        if (!from_background) {
            background_paused_on_error_ = false;
        }
    }

    state_cv_.notify_all();
    idle_cv_.notify_all();
    return Status::OK();
}

Status CompactionEngine::execute_claimed_plan(CompactionPlan plan,
                                              CompactionResult* out_result,
                                              bool from_background) {
    CompactionResult result{};

    if (plan.trivial_move) {
        Status s = execute_trivial_move(plan, result, from_background);
        if (out_result != nullptr) {
            *out_result = result;
        }
        return s;
    }

    const auto start_time = SteadyClock::now();

    std::vector<std::filesystem::path> created_paths;
    std::vector<TableFileMeta> output_metas;
    std::unique_ptr<SSTableBuilder> current_builder;
    std::filesystem::path current_tmp_path;
    std::filesystem::path current_final_path;
    uint64_t current_file_number = 0;
    UserKey current_smallest_key{};
    UserKey current_largest_key{};
    bool current_has_entries = false;
    uint64_t current_paced_bytes = 0;

    auto abort_and_cleanup = [&](const Status& err, bool is_cancelled) -> Status {
        if (current_builder != nullptr) {
            current_builder->abandon();
            current_builder.reset();
        }
        // Drop newly opened output readers before deleting files (required on Windows).
        output_metas.clear();
        for (const auto& p : created_paths) {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }

        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            release_claimed_locked(plan);
            if (active_compactions_ > 0) {
                --active_compactions_;
            }
            if (!is_cancelled) {
                stats_.compactions_failed += 1;
                last_error_ = err;
                if (from_background) {
                    background_paused_on_error_ = true;
                }
            }
        }
        state_cv_.notify_all();
        idle_cv_.notify_all();

        if (out_result != nullptr) {
            *out_result = CompactionResult{};
        }
        return is_cancelled ? Status::OK() : err;
    };

    const uint64_t target_file_size =
        target_file_size_for_level(plan.output_level);
    const bool allow_split =
        (options_.strategy == CompactionStrategy::Levelled && plan.output_level >= 1);

    auto open_new_output = [&]() -> Status {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            current_file_number = next_file_number_++;
        }
        current_tmp_path = make_sstable_path(plan.output_level, current_file_number, true);
        current_final_path = make_sstable_path(plan.output_level, current_file_number, false);
        created_paths.push_back(current_tmp_path);

        current_builder = std::make_unique<SSTableBuilder>(
            current_tmp_path, options_.sstable_options);
        Status s = current_builder->open();
        if (!s.ok()) {
            current_builder.reset();
            return s;
        }
        current_has_entries = false;
        current_paced_bytes = 0;
        return Status::OK();
    };

    auto finalize_current_output = [&](bool& out_cancelled) -> Status {
        out_cancelled = false;
        if (current_builder == nullptr) {
            return Status::OK();
        }
        Status s = current_builder->finish();
        if (!s.ok()) {
            return s;
        }
        const SSTableMetadata sst_meta = current_builder->metadata();
        current_builder.reset();

        if (sst_meta.file_size > current_paced_bytes) {
            const uint64_t remaining_pace = sst_meta.file_size - current_paced_bytes;
            if (!rate_limiter_.request(remaining_pace)) {
                out_cancelled = true;
                return Status::OK();
            }
            current_paced_bytes = sst_meta.file_size;
        }

        std::error_code ec;
        std::filesystem::rename(current_tmp_path, current_final_path, ec);
        if (ec) {
            return Status::IOError("Failed to rename compacted SSTable: " + ec.message());
        }
        created_paths.push_back(current_final_path);

        std::unique_ptr<SSTableReader> raw_reader;
        s = SSTableReader::open(current_final_path, raw_reader, options_.sstable_options);
        if (!s.ok()) {
            return s;
        }

        TableFileMeta out_meta;
        out_meta.file_number = current_file_number;
        out_meta.level = plan.output_level;
        out_meta.path = current_final_path;
        out_meta.file_size = sst_meta.file_size;
        out_meta.entry_count = sst_meta.entry_count;
        out_meta.min_sequence = sst_meta.min_sequence;
        out_meta.max_sequence = sst_meta.max_sequence;
        out_meta.smallest_key = current_smallest_key;
        out_meta.largest_key = current_largest_key;
        out_meta.has_keys = current_has_entries;
        out_meta.reader = std::shared_ptr<const SSTableReader>(std::move(raw_reader));
        output_metas.push_back(std::move(out_meta));
        return Status::OK();
    };

    // Build k-way merge iterator across primary (newest -> oldest) and secondary inputs.
    MergeIteratorOptions merge_opts;
    merge_opts.deduplicate_versions = true;
    merge_opts.drop_tombstones = plan.is_bottommost;
    merge_opts.snapshot_sequence = std::numeric_limits<uint64_t>::max();
    merge_opts.min_preserved_snapshot = current_snapshot_watermark();

    uint64_t input_bytes = 0;
    MergeStats merge_stats{};
    uint64_t entries_written = 0;

    {
        MergeIteratorBuilder merge_builder(merge_opts);
        for (const auto& f : plan.primary_inputs) {
            input_bytes += f.file_size;
            merge_builder.add_sstable(f.reader);
        }
        for (const auto& f : plan.secondary_inputs) {
            input_bytes += f.file_size;
            merge_builder.add_sstable(f.reader);
        }

        MergeIterator iter = merge_builder.build();
        for (iter.seek_to_first(); iter.valid(); iter.next()) {
            const MemTableKey& k = iter.key();
            const UserKey uk{k.series_id, k.timestamp};

            // Roll over to a new output SSTable on user-key boundary once target size is reached.
            if (allow_split && current_builder != nullptr && current_has_entries &&
                uk != current_largest_key && current_builder->file_size() >= target_file_size) {
                bool cancelled = false;
                Status fs = finalize_current_output(cancelled);
                if (cancelled) {
                    return abort_and_cleanup(Status::OK(), true);
                }
                if (!fs.ok()) {
                    return abort_and_cleanup(fs, false);
                }
            }

            if (current_builder == nullptr) {
                Status os = open_new_output();
                if (!os.ok()) {
                    return abort_and_cleanup(os, false);
                }
            }

            Status as = current_builder->add(k, iter.value(), iter.entry_type());
            if (!as.ok()) {
                return abort_and_cleanup(as, false);
            }

            if (!current_has_entries) {
                current_smallest_key = uk;
                current_has_entries = true;
            }
            current_largest_key = uk;
            ++entries_written;

            // Smooth incremental disk I/O pacing as data blocks flush to disk.
            const uint64_t written_now = current_builder->file_size();
            if (written_now > current_paced_bytes &&
                (written_now - current_paced_bytes) >= options_.io_pacing_chunk_bytes) {
                const uint64_t delta = written_now - current_paced_bytes;
                if (!rate_limiter_.request(delta)) {
                    return abort_and_cleanup(Status::OK(), true);
                }
                current_paced_bytes = written_now;
            }
        }

        if (!iter.status().ok()) {
            return abort_and_cleanup(iter.status(), false);
        }
        merge_stats = iter.stats();
    } // MergeIterator destroyed here, releasing its shared_ptr refs to input SSTableReaders.

    if (current_builder != nullptr) {
        bool cancelled = false;
        Status fs = finalize_current_output(cancelled);
        if (cancelled) {
            return abort_and_cleanup(Status::OK(), true);
        }
        if (!fs.ok()) {
            return abort_and_cleanup(fs, false);
        }
    }

    uint64_t output_bytes = 0;
    for (const auto& out_f : output_metas) {
        output_bytes += out_f.file_size;
    }

    std::unordered_set<uint64_t> primary_ids;
    std::unordered_set<uint64_t> secondary_ids;
    std::vector<uint64_t> cache_ids_to_evict;
    cache_ids_to_evict.reserve(plan.primary_inputs.size() + plan.secondary_inputs.size());

    for (const auto& f : plan.primary_inputs) {
        primary_ids.insert(f.file_number);
        if (f.reader && f.reader->cache_id() != 0) {
            cache_ids_to_evict.push_back(f.reader->cache_id());
        }
    }
    for (const auto& f : plan.secondary_inputs) {
        secondary_ids.insert(f.file_number);
        if (f.reader && f.reader->cache_id() != 0) {
            cache_ids_to_evict.push_back(f.reader->cache_id());
        }
    }

    const auto dur_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - start_time)
            .count());

    result.executed = true;
    result.trivial_move = false;
    result.is_bottommost = plan.is_bottommost;
    result.input_level = plan.input_level;
    result.output_level = plan.output_level;
    result.input_files_primary = plan.primary_inputs.size();
    result.input_files_secondary = plan.secondary_inputs.size();
    result.output_files = output_metas.size();
    result.input_bytes = input_bytes;
    result.output_bytes = output_bytes;
    result.entries_written = entries_written;
    result.duplicates_dropped = merge_stats.duplicates_skipped;
    result.tombstones_dropped = merge_stats.tombstones_filtered;
    result.duration_us = dur_us;

    // Atomically install new outputs and retire obsolete inputs.
    {
        std::lock_guard<std::mutex> lock(state_mutex_);

        auto& in_lvl = levels_[plan.input_level];
        in_lvl.erase(std::remove_if(in_lvl.begin(), in_lvl.end(),
                                    [&primary_ids](const TableFileMeta& f) {
                                        return primary_ids.find(f.file_number) != primary_ids.end();
                                    }),
                     in_lvl.end());

        if (!secondary_ids.empty()) {
            auto& out_lvl = levels_[plan.output_level];
            out_lvl.erase(std::remove_if(out_lvl.begin(), out_lvl.end(),
                                         [&secondary_ids](const TableFileMeta& f) {
                                             return secondary_ids.find(f.file_number) !=
                                                    secondary_ids.end();
                                         }),
                          out_lvl.end());
        }

        auto& dst_lvl = levels_[plan.output_level];
        for (auto& out_f : output_metas) {
            dst_lvl.push_back(std::move(out_f));
        }
        sort_level_files(dst_lvl, options_.strategy, plan.output_level);

        if (options_.delete_obsolete_files) {
            for (const auto& f : plan.primary_inputs) {
                pending_deletions_.push_back(PendingDeletion{f.reader, f.path});
            }
            for (const auto& f : plan.secondary_inputs) {
                pending_deletions_.push_back(PendingDeletion{f.reader, f.path});
            }
        }

        release_claimed_locked(plan);
        if (active_compactions_ > 0) {
            --active_compactions_;
        }

        ++version_;
        stats_.compactions_completed += 1;
        stats_.total_input_files += plan.primary_inputs.size() + plan.secondary_inputs.size();
        stats_.total_output_files += result.output_files;
        stats_.total_input_bytes += input_bytes;
        stats_.total_output_bytes += output_bytes;
        stats_.total_entries_written += entries_written;
        stats_.total_duplicates_dropped += merge_stats.duplicates_skipped;
        stats_.total_tombstones_dropped += merge_stats.tombstones_filtered;
        stats_.total_compaction_time_us += dur_us;
        stats_.current_version = version_;
        if (plan.output_level < stats_.level_compactions.size()) {
            stats_.level_compactions[plan.output_level] += 1;
        }
        if (!from_background) {
            background_paused_on_error_ = false;
        }
    }

    // Release our local shared_ptr handles to obsolete readers BEFORE reclaiming files on disk.
    plan.primary_inputs.clear();
    plan.secondary_inputs.clear();

    if (options_.sstable_options.block_cache != nullptr) {
        for (uint64_t cid : cache_ids_to_evict) {
            options_.sstable_options.block_cache->evict_table(cid);
        }
    }

    reclaim_obsolete_files();

    state_cv_.notify_all();
    idle_cv_.notify_all();

    if (out_result != nullptr) {
        *out_result = result;
    }
    return Status::OK();
}

Status CompactionEngine::run_one_compaction(CompactionResult* out_result) {
    std::optional<CompactionPlan> claimed;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (stopping_) {
            if (out_result != nullptr) {
                *out_result = CompactionResult{};
            }
            return Status::InvalidArgument("CompactionEngine is shut down");
        }
        claimed = claim_plan_locked(std::nullopt, false);
    }

    if (!claimed.has_value()) {
        if (out_result != nullptr) {
            *out_result = CompactionResult{};
        }
        return Status::OK();
    }

    return execute_claimed_plan(std::move(*claimed), out_result, false);
}

Status CompactionEngine::compact_level(size_t level,
                                       CompactionResult* out_result,
                                       bool force_rewrite) {
    if (level >= options_.num_levels) {
        if (out_result != nullptr) {
            *out_result = CompactionResult{};
        }
        return Status::InvalidArgument("Compaction level out of bounds");
    }

    std::optional<CompactionPlan> claimed;
    {
        std::unique_lock<std::mutex> lock(state_mutex_);
        if (stopping_) {
            if (out_result != nullptr) {
                *out_result = CompactionResult{};
            }
            return Status::InvalidArgument("CompactionEngine is shut down");
        }
        // Wait briefly if another job is locking files needed at this level.
        idle_cv_.wait(lock, [this]() { return stopping_ || active_compactions_ == 0; });
        if (stopping_) {
            if (out_result != nullptr) {
                *out_result = CompactionResult{};
            }
            return Status::InvalidArgument("CompactionEngine is shut down");
        }
        claimed = claim_plan_locked(level, force_rewrite);
    }

    if (!claimed.has_value()) {
        if (out_result != nullptr) {
            *out_result = CompactionResult{};
        }
        return Status::OK();
    }

    return execute_claimed_plan(std::move(*claimed), out_result, false);
}

Status CompactionEngine::compact_until_idle() {
    while (true) {
        CompactionResult res;
        Status s = run_one_compaction(&res);
        if (!s.ok()) {
            return s;
        }
        if (!res.executed) {
            break;
        }
    }
    return Status::OK();
}

Status CompactionEngine::compact_all() {
    // Cascade every non-bottommost level downward with force_rewrite=true so no
    // obsolete versions or tombstones remain unmerged.
    for (size_t lvl = 0; lvl + 1 < options_.num_levels; ++lvl) {
        while (level_file_count(lvl) > 0) {
            CompactionResult res;
            Status s = compact_level(lvl, &res, true);
            if (!s.ok()) {
                return s;
            }
            if (!res.executed) {
                break;
            }
        }
    }

    // Final bottommost in-place rewrite to scrub any pre-existing bottommost tombstones.
    const size_t bottom = options_.num_levels - 1;
    if (level_file_count(bottom) > 0) {
        CompactionResult res;
        Status s = compact_level(bottom, &res, true);
        if (!s.ok()) {
            return s;
        }
    }

    reclaim_obsolete_files();
    return Status::OK();
}

void CompactionEngine::start_background() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (background_running_ || stopping_) {
        return;
    }
    background_running_ = true;
    worker_ = std::thread(&CompactionEngine::worker_loop, this);
}

void CompactionEngine::trigger_compaction() {
    state_cv_.notify_all();
}

Status CompactionEngine::wait_for_idle() {
    Status err = Status::OK();
    {
        std::unique_lock<std::mutex> lock(state_mutex_);
        idle_cv_.wait(lock, [this]() {
            if (active_compactions_ > 0) {
                return false;
            }
            if (stopping_ || !background_running_ || background_paused_on_error_) {
                return true;
            }
            return !has_scheduled_work_locked();
        });
        err = last_error_;
    }
    reclaim_obsolete_files();
    return err;
}

void CompactionEngine::clear_error() {
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        last_error_ = Status::OK();
        background_paused_on_error_ = false;
    }
    state_cv_.notify_all();
    idle_cv_.notify_all();
}

void CompactionEngine::shutdown() {
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (shutdown_done_) {
            return;
        }
        stopping_ = true;
        shutdown_done_ = true;
    }

    rate_limiter_.cancel();
    state_cv_.notify_all();
    idle_cv_.notify_all();

    if (worker_.joinable()) {
        worker_.join();
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        background_running_ = false;
    }

    reclaim_obsolete_files();
}

void CompactionEngine::set_snapshot_watermark_callback(SnapshotWatermarkCallback callback) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    snapshot_watermark_cb_ = std::move(callback);
}

uint64_t CompactionEngine::current_snapshot_watermark() const {
    SnapshotWatermarkCallback cb;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        cb = snapshot_watermark_cb_;
    }
    return cb ? cb() : std::numeric_limits<uint64_t>::max();
}

void CompactionEngine::set_io_rate_limit(uint64_t bytes_per_sec, uint64_t burst_bytes) {
    rate_limiter_.set_bytes_per_sec(bytes_per_sec, burst_bytes);
}

size_t CompactionEngine::reclaim_obsolete_files() {
    std::vector<std::filesystem::path> ready_to_delete;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        auto it = pending_deletions_.begin();
        while (it != pending_deletions_.end()) {
            if (it->reader.expired()) {
                ready_to_delete.push_back(std::move(it->path));
                it = pending_deletions_.erase(it);
            } else {
                ++it;
            }
        }
    }

    size_t deleted = 0;
    for (const auto& p : ready_to_delete) {
        std::error_code ec;
        if (std::filesystem::remove(p, ec)) {
            ++deleted;
        }
    }

    if (deleted > 0) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        stats_.obsolete_files_deleted += deleted;
    }
    return deleted;
}

void CompactionEngine::worker_loop() {
    while (true) {
        std::optional<CompactionPlan> claimed;
        {
            std::unique_lock<std::mutex> lock(state_mutex_);
            state_cv_.wait(lock, [this]() {
                if (stopping_) {
                    return true;
                }
                if (background_paused_on_error_) {
                    return false;
                }
                return has_scheduled_work_locked();
            });

            if (stopping_) {
                break;
            }

            claimed = claim_plan_locked(std::nullopt, false);
        }

        if (claimed.has_value()) {
            (void)execute_claimed_plan(std::move(*claimed), nullptr, true);
        } else {
            idle_cv_.notify_all();
        }
    }
    idle_cv_.notify_all();
}

LevelSnapshot CompactionEngine::snapshot() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    LevelSnapshot snap;
    snap.version = version_;
    snap.levels = levels_;
    return snap;
}

bool CompactionEngine::verify_level_invariants(std::string* out_error) const {
    std::lock_guard<std::mutex> lock(state_mutex_);

    for (size_t lvl = 0; lvl < levels_.size(); ++lvl) {
        for (size_t i = 0; i < levels_[lvl].size(); ++i) {
            const auto& f = levels_[lvl][i];
            if (f.level != lvl) {
                if (out_error) {
                    *out_error = "File level metadata mismatch at L" + std::to_string(lvl);
                }
                return false;
            }
            if (!f.reader || !f.has_keys || f.entry_count == 0) {
                if (out_error) {
                    *out_error = "Invalid empty or null reader at L" + std::to_string(lvl);
                }
                return false;
            }
            if (f.largest_key < f.smallest_key) {
                if (out_error) {
                    *out_error = "Inverted key range at L" + std::to_string(lvl);
                }
                return false;
            }

            if (options_.strategy == CompactionStrategy::Levelled && lvl >= 1 && i > 0) {
                const auto& prev = levels_[lvl][i - 1];
                if (!(prev.largest_key < f.smallest_key)) {
                    if (out_error) {
                        *out_error = "Overlapping or unsorted key range at levelled tier L" +
                                     std::to_string(lvl);
                    }
                    return false;
                }
            }
        }
    }

    return true;
}

size_t CompactionEngine::level_file_count(size_t level) const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (level >= levels_.size()) {
        return 0;
    }
    return levels_[level].size();
}

uint64_t CompactionEngine::level_bytes(size_t level) const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (level >= levels_.size()) {
        return 0;
    }
    uint64_t total = 0;
    for (const auto& f : levels_[level]) {
        total += f.file_size;
    }
    return total;
}

double CompactionEngine::level_score(size_t level) const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return compute_level_score_locked(level);
}

size_t CompactionEngine::pending_obsolete_file_count() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return pending_deletions_.size();
}

CompactionStats CompactionEngine::stats() const {
    CompactionStats s;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        s = stats_;
    }
    s.io_rate_limited_bytes = rate_limiter_.total_bytes_granted();
    s.io_throttled_requests = rate_limiter_.total_throttled_requests();
    s.io_sleep_micros = rate_limiter_.total_sleep_micros();
    return s;
}

Status CompactionEngine::last_error() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return last_error_;
}

} // namespace vortex
