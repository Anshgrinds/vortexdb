#include "vortex/client.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <utility>

namespace vortex {

namespace {

inline constexpr uint8_t VECTOR_META_MAGIC[8] = {'V', 'T', 'X', 'M', 'E', 'T', 'A', '1'};
inline constexpr uint32_t VECTOR_META_VERSION = 1u;
inline constexpr size_t VECTOR_META_HEADER_SIZE = 20;  // 8B magic + 4B version + 8B count
inline constexpr size_t VECTOR_META_ENTRY_SIZE = 32;   // 4 * uint64_t
inline constexpr size_t VECTOR_META_FOOTER_SIZE = 4;   // masked CRC32-C

inline constexpr const char* kManifestFilename = "VORTEXDB_MANIFEST";
inline constexpr const char* kSstablesSubdir = "sstables";
inline constexpr const char* kWalFilename = "vortex.wal";
inline constexpr const char* kVectorIndexFilename = "vectors.vtxhnsw";
inline constexpr const char* kVectorMetaFilename = "vectors.vtxmeta";
inline constexpr const char* kClientServerVersion = "0.27.0";

void append_le32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void append_le64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    }
    return v;
}

bool db_directory_has_state(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec) {
        return false;
    }
    if (std::filesystem::exists(dir / kManifestFilename, ec) && !ec) {
        return true;
    }
    ec.clear();
    if (std::filesystem::exists(dir / kWalFilename, ec) && !ec) {
        return true;
    }
    ec.clear();
    if (std::filesystem::exists(dir / kVectorIndexFilename, ec) && !ec) {
        return true;
    }
    ec.clear();
    const auto sst_dir = dir / kSstablesSubdir;
    if (std::filesystem::exists(sst_dir, ec) && !ec && std::filesystem::is_directory(sst_dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(sst_dir, ec)) {
            if (!ec && entry.is_regular_file(ec)) {
                const std::string fn = entry.path().filename().string();
                if (fn.size() > 4 && std::string_view(fn).substr(fn.size() - 4) == ".sst") {
                    return true;
                }
            }
        }
    }
    return false;
}

Status write_manifest_file(const std::filesystem::path& dir) {
    const auto manifest_path = dir / kManifestFilename;
    std::error_code ec;
    if (std::filesystem::exists(manifest_path, ec) && !ec) {
        return Status::OK();
    }
    const auto tmp_path = dir / (std::string(kManifestFilename) + ".tmp");
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Status::IOError("Failed to create VortexDB manifest file");
        }
        ofs << "VORTEXDB_FORMAT=1\n";
        ofs << "VERSION=" << kClientServerVersion << "\n";
        ofs.flush();
        if (!ofs) {
            return Status::IOError("Failed to write VortexDB manifest file");
        }
    }
    std::filesystem::rename(tmp_path, manifest_path, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return Status::IOError("Failed to finalize VortexDB manifest: " + ec.message());
    }
    return Status::OK();
}

} // namespace

// ============================================================================
// VortexDBBuilder Implementation
// ============================================================================

VortexDBBuilder& VortexDBBuilder::data_dir(std::filesystem::path dir) {
    options_.data_dir = std::move(dir);
    options_.in_memory = false;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::in_memory(bool enable) noexcept {
    options_.in_memory = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::create_if_missing(bool enable) noexcept {
    options_.create_if_missing = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::error_if_exists(bool enable) noexcept {
    options_.error_if_exists = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::flush_on_close(bool enable) noexcept {
    options_.flush_on_close = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::save_vectors_on_close(bool enable) noexcept {
    options_.save_vectors_on_close = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::memtable_size(size_t bytes) noexcept {
    options_.flush_options.max_memtable_bytes = bytes;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::arena_chunk_size(size_t bytes) noexcept {
    options_.flush_options.arena_chunk_size = bytes;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::max_immutable_memtables(size_t count) noexcept {
    options_.flush_options.max_immutable_queue = count;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::enable_block_cache(bool enable) noexcept {
    options_.enable_block_cache = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::block_cache_size(size_t bytes) noexcept {
    options_.enable_block_cache = (bytes > 0);
    options_.block_cache_options.capacity_bytes = bytes;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::block_cache_shards(size_t shards) noexcept {
    options_.block_cache_options.num_shards = shards;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::block_cache_policy(EvictionPolicy policy) noexcept {
    options_.block_cache_options.policy = policy;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::compaction_strategy(CompactionStrategy strategy) noexcept {
    options_.compaction_options.strategy = strategy;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::num_levels(size_t levels) noexcept {
    options_.compaction_options.num_levels = levels;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::l0_compaction_trigger(size_t file_count) noexcept {
    options_.compaction_options.l0_compaction_trigger = file_count;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::l1_max_bytes(uint64_t bytes) noexcept {
    options_.compaction_options.l1_max_bytes = bytes;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::target_file_size(uint64_t bytes) noexcept {
    options_.compaction_options.target_file_size_base = bytes;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::background_compaction(bool enable) noexcept {
    options_.compaction_options.enable_background_compaction = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::compaction_rate_limit(uint64_t bytes_per_sec) noexcept {
    options_.compaction_options.io_rate_limit_bytes_per_sec = bytes_per_sec;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::bloom_false_positive_rate(double fpr) noexcept {
    options_.compaction_options.sstable_options.bloom_false_positive_rate = fpr;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::enable_wal(bool enable) noexcept {
    options_.enable_wal = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::sync_wal_on_commit(bool enable) noexcept {
    options_.transaction_options.sync_wal_on_commit = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::wal_buffer_size(size_t bytes) noexcept {
    options_.transaction_options.wal_options.buffer_size = bytes;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::auto_recover_wal(bool enable) noexcept {
    options_.transaction_options.auto_recover_wal = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::default_isolation(IsolationLevel level) noexcept {
    options_.transaction_options.default_isolation = level;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::default_concurrency(ConcurrencyMode mode) noexcept {
    options_.transaction_options.default_concurrency = mode;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::lock_timeout_ms(uint64_t timeout_ms) noexcept {
    options_.transaction_options.lock_timeout_ms = timeout_ms;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::deadlock_detection(bool enable) noexcept {
    options_.transaction_options.enable_deadlock_detection = enable;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::with_vector_index(uint32_t dimensions,
                                                    MetricType metric,
                                                    VectorPrecision precision) noexcept {
    options_.enable_vector_index = true;
    options_.vector_config.dimensions = dimensions;
    options_.vector_config.metric = metric;
    options_.vector_config.storage_precision = precision;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::hnsw_params(uint32_t max_m,
                                              uint32_t ef_construction,
                                              uint32_t default_ef_search) noexcept {
    options_.vector_config.max_m = max_m;
    options_.vector_config.ef_construction = ef_construction;
    options_.vector_config.default_ef_search = default_ef_search;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::hnsw_seed(uint64_t seed) noexcept {
    options_.vector_config.seed = seed;
    return *this;
}

VortexDBBuilder& VortexDBBuilder::hybrid_cost_model(const HybridCostModel& model) noexcept {
    options_.hybrid_cost_model = model;
    return *this;
}

Result<std::unique_ptr<VortexDB>> VortexDBBuilder::open() const {
    return VortexDB::open(options_);
}

// ============================================================================
// WriteBatchBuilder Implementation
// ============================================================================

WriteBatchBuilder& WriteBatchBuilder::put(uint64_t series_id,
                                          Timestamp ts,
                                          std::string_view value) {
    WriteBatchOp op;
    op.series_id = series_id;
    op.timestamp = ts;
    op.entry_type = EntryType::Put;
    op.value.assign(value.data(), value.size());
    ops_.push_back(std::move(op));
    return *this;
}

WriteBatchBuilder& WriteBatchBuilder::put(const UserKey& key, std::string_view value) {
    return put(key.series_id, key.timestamp, value);
}

WriteBatchBuilder& WriteBatchBuilder::put_f64(uint64_t series_id, Timestamp ts, double value) {
    char buf[8];
    encode_float64_le(value, buf);
    return put(series_id, ts, std::string_view(buf, 8));
}

WriteBatchBuilder& WriteBatchBuilder::put_f32(uint64_t series_id, Timestamp ts, float value) {
    char buf[4];
    encode_float32_le(value, buf);
    return put(series_id, ts, std::string_view(buf, 4));
}

WriteBatchBuilder& WriteBatchBuilder::put_vector_payload(uint64_t series_id,
                                                         Timestamp ts,
                                                         VectorSpan vec,
                                                         bool normalized) {
    if (!deferred_error_.ok()) {
        return *this;
    }
    std::string encoded;
    Status st = encode_vector_payload(vec, encoded, normalized);
    if (!st.ok()) {
        deferred_error_ = std::move(st);
        return *this;
    }
    WriteBatchOp op;
    op.series_id = series_id;
    op.timestamp = ts;
    op.entry_type = EntryType::Put;
    op.value = std::move(encoded);
    ops_.push_back(std::move(op));
    return *this;
}

WriteBatchBuilder& WriteBatchBuilder::remove(uint64_t series_id, Timestamp ts) {
    WriteBatchOp op;
    op.series_id = series_id;
    op.timestamp = ts;
    op.entry_type = EntryType::Delete;
    ops_.push_back(std::move(op));
    return *this;
}

WriteBatchBuilder& WriteBatchBuilder::remove(const UserKey& key) {
    return remove(key.series_id, key.timestamp);
}

WriteBatchBuilder& WriteBatchBuilder::sync_wal(bool sync) noexcept {
    sync_wal_ = sync;
    return *this;
}

WriteBatchBuilder& WriteBatchBuilder::isolation(IsolationLevel level) noexcept {
    isolation_ = level;
    return *this;
}

void WriteBatchBuilder::clear() noexcept {
    ops_.clear();
    deferred_error_ = Status::OK();
}

Result<uint64_t> WriteBatchBuilder::commit() {
    if (db_ == nullptr) {
        return Status::InvalidArgument("WriteBatchBuilder has null VortexDB handle");
    }
    Status open_st = db_->ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    if (!deferred_error_.ok()) {
        return deferred_error_;
    }
    if (ops_.empty()) {
        return db_->published_sequence();
    }

    TransactionOptions topts;
    topts.isolation = isolation_;
    topts.concurrency = ConcurrencyMode::Optimistic;
    topts.read_only = false;
    topts.sync_wal = sync_wal_;

    Transaction txn = db_->transaction_manager_->begin(topts);
    for (const auto& op : ops_) {
        Status st = (op.entry_type == EntryType::Delete)
                        ? txn.remove(op.series_id, op.timestamp)
                        : txn.put(op.series_id, op.timestamp, op.value);
        if (!st.ok()) {
            (void)txn.rollback();
            return st;
        }
    }
    Status cst = txn.commit();
    if (!cst.ok()) {
        return cst;
    }
    const uint64_t seq = txn.commit_sequence();
    ops_.clear();
    return seq;
}

// ============================================================================
// TelemetryIngestBuilder Implementation
// ============================================================================

TelemetryIngestBuilder& TelemetryIngestBuilder::point(Timestamp ts, double value) {
    points_.push_back(DataPoint{ts, value});
    return *this;
}

TelemetryIngestBuilder& TelemetryIngestBuilder::points(std::span<const DataPoint> pts) {
    points_.insert(points_.end(), pts.begin(), pts.end());
    return *this;
}

TelemetryIngestBuilder& TelemetryIngestBuilder::gorilla_block(
    std::span<const uint8_t> encoded_timestamps,
    std::span<const uint8_t> encoded_values) {
    if (!deferred_error_.ok()) {
        return *this;
    }
    std::vector<int64_t> timestamps;
    Status st = GorillaTimestampDecoder::decode_all(encoded_timestamps, timestamps);
    if (!st.ok()) {
        deferred_error_ = std::move(st);
        return *this;
    }
    std::vector<double> values;
    st = GorillaValueDecoder::decode_all(encoded_values, values);
    if (!st.ok()) {
        deferred_error_ = std::move(st);
        return *this;
    }
    if (timestamps.size() != values.size()) {
        deferred_error_ = Status::Corruption(
            "Gorilla timestamp count does not match value count during telemetry ingest");
        return *this;
    }
    points_.reserve(points_.size() + timestamps.size());
    for (size_t i = 0; i < timestamps.size(); ++i) {
        if (timestamps[i] < 0) {
            deferred_error_ = Status::Corruption(
                "Gorilla telemetry block contains negative timestamp");
            return *this;
        }
        points_.push_back(DataPoint{static_cast<Timestamp>(timestamps[i]), values[i]});
    }
    return *this;
}

TelemetryIngestBuilder& TelemetryIngestBuilder::sync_wal(bool sync) noexcept {
    sync_wal_ = sync;
    return *this;
}

Result<TelemetryIngestResult> TelemetryIngestBuilder::commit() {
    if (db_ == nullptr) {
        return Status::InvalidArgument("TelemetryIngestBuilder has null VortexDB handle");
    }
    Status open_st = db_->ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    if (!deferred_error_.ok()) {
        return deferred_error_;
    }
    if (points_.empty()) {
        return TelemetryIngestResult{0, db_->published_sequence()};
    }

    TransactionOptions topts;
    topts.isolation = IsolationLevel::ReadCommitted;
    topts.concurrency = ConcurrencyMode::Optimistic;
    topts.read_only = false;
    topts.sync_wal = sync_wal_;

    Transaction txn = db_->transaction_manager_->begin(topts);
    char buf[8];
    for (const auto& pt : points_) {
        encode_float64_le(pt.value, buf);
        Status st = txn.put(series_id_, pt.timestamp, std::string_view(buf, 8));
        if (!st.ok()) {
            (void)txn.rollback();
            return st;
        }
    }
    Status cst = txn.commit();
    if (!cst.ok()) {
        return cst;
    }
    const size_t count = points_.size();
    points_.clear();
    return TelemetryIngestResult{count, txn.commit_sequence()};
}

// ============================================================================
// ScanQueryBuilder Implementation
// ============================================================================

ScanQueryBuilder& ScanQueryBuilder::series(uint64_t series_id) noexcept {
    has_single_series_ = true;
    series_id_ = series_id;
    start_key_.series_id = series_id;
    end_key_.series_id = series_id;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::range(const UserKey& start_key,
                                          const UserKey& end_key) noexcept {
    has_single_series_ = false;
    start_key_ = start_key;
    end_key_ = end_key;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::between(Timestamp start_ts, Timestamp end_ts) noexcept {
    start_key_.timestamp = start_ts;
    end_key_.timestamp = end_ts;
    if (has_single_series_) {
        start_key_.series_id = series_id_;
        end_key_.series_id = series_id_;
    }
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::from(Timestamp start_ts) noexcept {
    start_key_.timestamp = start_ts;
    if (has_single_series_) {
        start_key_.series_id = series_id_;
    }
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::to(Timestamp end_ts) noexcept {
    end_key_.timestamp = end_ts;
    if (has_single_series_) {
        end_key_.series_id = series_id_;
    }
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::start_inclusive(bool inc) noexcept {
    options_.start_inclusive = inc;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::start_exclusive() noexcept {
    options_.start_inclusive = false;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::end_inclusive(bool inc) noexcept {
    options_.end_inclusive = inc;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::end_exclusive() noexcept {
    options_.end_inclusive = false;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::offset(size_t skip) noexcept {
    options_.offset = skip;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::limit(size_t max_entries) noexcept {
    options_.limit = max_entries;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::at_snapshot(uint64_t snapshot_sequence) noexcept {
    options_.read_options.snapshot_sequence = snapshot_sequence;
    options_.read_options.pin_snapshot_sequence = false;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::at_snapshot(const ManagedSnapshot& snapshot) noexcept {
    return at_snapshot(snapshot.sequence());
}

ScanQueryBuilder& ScanQueryBuilder::fill_cache(bool fill) noexcept {
    options_.read_options.fill_cache = fill;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::include_tombstones(bool include) noexcept {
    options_.read_options.include_tombstones = include;
    return *this;
}

ScanQueryBuilder& ScanQueryBuilder::verify_checksums(bool verify) noexcept {
    options_.read_options.verify_checksums = verify;
    return *this;
}

Result<std::vector<QueryResult>> ScanQueryBuilder::execute() const {
    ScanTrace ignored{};
    return execute_with_trace(ignored);
}

Result<std::vector<QueryResult>> ScanQueryBuilder::execute_with_trace(ScanTrace& out_trace) const {
    if (db_ == nullptr) {
        return Status::InvalidArgument("ScanQueryBuilder has null VortexDB handle");
    }
    Status open_st = db_->ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    ScanOptions effective = options_;
    if (effective.read_options.snapshot_sequence == (std::numeric_limits<uint64_t>::max)()) {
        effective.read_options.snapshot_sequence = db_->published_sequence();
    }
    std::vector<QueryResult> results;
    Status st = db_->query_engine_->scan(start_key_, end_key_, results, effective, &out_trace);
    if (!st.ok()) {
        return st;
    }
    return results;
}

Status ScanQueryBuilder::for_each(const std::function<bool(const QueryResult&)>& visitor) const {
    if (db_ == nullptr) {
        return Status::InvalidArgument("ScanQueryBuilder has null VortexDB handle");
    }
    Status open_st = db_->ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    ScanOptions effective = options_;
    if (effective.read_options.snapshot_sequence == (std::numeric_limits<uint64_t>::max)()) {
        effective.read_options.snapshot_sequence = db_->published_sequence();
    }
    return db_->query_engine_->scan_each(start_key_, end_key_, visitor, effective, nullptr);
}

Result<ScanIterator> ScanQueryBuilder::cursor() const {
    if (db_ == nullptr) {
        return Status::InvalidArgument("ScanQueryBuilder has null VortexDB handle");
    }
    Status open_st = db_->ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    ScanOptions effective = options_;
    if (effective.read_options.snapshot_sequence == (std::numeric_limits<uint64_t>::max)()) {
        effective.read_options.snapshot_sequence = db_->published_sequence();
    }
    return db_->query_engine_->new_scan_iterator(start_key_, end_key_, effective);
}

// ============================================================================
// RollupQueryBuilder Implementation
// ============================================================================

RollupQueryBuilder::RollupQueryBuilder(const VortexDB* db, uint64_t series_id)
    : db_(db), series_ids_{series_id} {}

RollupQueryBuilder::RollupQueryBuilder(const VortexDB* db, std::vector<uint64_t> series_ids)
    : db_(db), series_ids_(std::move(series_ids)) {}

RollupQueryBuilder& RollupQueryBuilder::series(uint64_t series_id) {
    series_ids_.clear();
    series_ids_.push_back(series_id);
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::add_series(uint64_t series_id) {
    series_ids_.push_back(series_id);
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::between(Timestamp start_ts, Timestamp end_ts) noexcept {
    start_ts_ = start_ts;
    end_ts_ = end_ts;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::tumbling(Timestamp window_size) noexcept {
    options_.rollup.window_size = window_size;
    options_.rollup.slide_interval = 0;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::sliding(Timestamp window_size,
                                                Timestamp slide_interval) noexcept {
    options_.rollup.window_size = window_size;
    options_.rollup.slide_interval = slide_interval;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::align_offset(Timestamp offset) noexcept {
    options_.rollup.alignment_offset = offset;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::align_to_range_start(bool enable) noexcept {
    options_.align_to_range_start = enable;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::rate_unit_ns(double unit_ns) noexcept {
    options_.rollup.rate_unit_ns = unit_ns;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::rate_mode(RateMode mode) noexcept {
    options_.rollup.rate_mode = mode;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::fill(FillPolicy policy) noexcept {
    options_.rollup.fill_policy = policy;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::nan_policy(NaNPolicy policy) noexcept {
    options_.rollup.nan_policy = policy;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::require_full_window(bool enable) noexcept {
    options_.rollup.require_full_window = enable;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::encoding(ValueEncoding enc) noexcept {
    options_.encoding = enc;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::custom_decoder(
    std::function<bool(std::string_view, double&)> fn) {
    options_.encoding = ValueEncoding::Custom;
    options_.custom_decoder = std::move(fn);
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::skip_decode_errors(bool enable) noexcept {
    options_.skip_decode_errors = enable;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::at_snapshot(uint64_t snapshot_sequence) noexcept {
    options_.read_options.snapshot_sequence = snapshot_sequence;
    options_.read_options.pin_snapshot_sequence = false;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::at_snapshot(const ManagedSnapshot& snapshot) noexcept {
    return at_snapshot(snapshot.sequence());
}

RollupQueryBuilder& RollupQueryBuilder::fill_cache(bool fill) noexcept {
    options_.read_options.fill_cache = fill;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::start_inclusive(bool inc) noexcept {
    options_.start_inclusive = inc;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::end_inclusive(bool inc) noexcept {
    options_.end_inclusive = inc;
    return *this;
}

RollupQueryBuilder& RollupQueryBuilder::max_buckets(size_t limit) noexcept {
    options_.max_buckets = limit;
    return *this;
}

Result<std::vector<RollupBucket>> RollupQueryBuilder::execute() const {
    RollupTrace ignored{};
    return execute_with_trace(ignored);
}

Result<std::vector<RollupBucket>> RollupQueryBuilder::execute_with_trace(
    RollupTrace& out_trace) const {
    if (db_ == nullptr) {
        return Status::InvalidArgument("RollupQueryBuilder has null VortexDB handle");
    }
    Status open_st = db_->ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    if (series_ids_.empty()) {
        return Status::InvalidArgument("RollupQueryBuilder requires at least one series_id");
    }
    RollupQueryOptions effective = options_;
    if (effective.read_options.snapshot_sequence == (std::numeric_limits<uint64_t>::max)()) {
        effective.read_options.snapshot_sequence = db_->published_sequence();
    }

    std::vector<RollupBucket> buckets;
    Status st = (series_ids_.size() == 1)
                    ? db_->rollup_engine_->rollup_series(
                          series_ids_[0], start_ts_, end_ts_, effective, buckets, &out_trace)
                    : db_->rollup_engine_->rollup_multi_series(
                          series_ids_, start_ts_, end_ts_, effective, buckets, &out_trace);
    if (!st.ok()) {
        return st;
    }
    return buckets;
}

Status RollupQueryBuilder::for_each(const BucketCallback& visitor) const {
    if (db_ == nullptr) {
        return Status::InvalidArgument("RollupQueryBuilder has null VortexDB handle");
    }
    Status open_st = db_->ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    if (series_ids_.size() != 1) {
        return Status::InvalidArgument(
            "RollupQueryBuilder::for_each requires a single target series_id");
    }
    RollupQueryOptions effective = options_;
    if (effective.read_options.snapshot_sequence == (std::numeric_limits<uint64_t>::max)()) {
        effective.read_options.snapshot_sequence = db_->published_sequence();
    }
    return db_->rollup_engine_->rollup_series_each(
        series_ids_[0], start_ts_, end_ts_, effective, visitor, nullptr);
}

Result<GorillaRollupStream> RollupQueryBuilder::execute_gorilla(AggregationType metric,
                                                                bool use_window_end) const {
    auto buckets_res = execute();
    if (!buckets_res.ok()) {
        return buckets_res.status();
    }
    GorillaRollupStream stream;
    stream.bucket_count = buckets_res.value().size();
    Status st = encode_rollup_gorilla(
        buckets_res.value(),
        metric,
        stream.encoded_timestamps,
        stream.encoded_values,
        use_window_end);
    if (!st.ok()) {
        return st;
    }
    return stream;
}

// ============================================================================
// VectorUpsertBuilder Implementation
// ============================================================================

VectorUpsertBuilder& VectorUpsertBuilder::embedding(std::span<const float> values) {
    embedding_.assign(values.begin(), values.end());
    return *this;
}

VectorUpsertBuilder& VectorUpsertBuilder::embedding(VectorSpan vec) {
    embedding_.resize(vec.dimensions());
    if (!vec.empty()) {
        (void)vec.copy_as_fp32(embedding_);
    }
    return *this;
}

VectorUpsertBuilder& VectorUpsertBuilder::embedding(std::initializer_list<float> values) {
    embedding_.assign(values.begin(), values.end());
    return *this;
}

VectorUpsertBuilder& VectorUpsertBuilder::series(uint64_t series_id) noexcept {
    series_id_ = series_id;
    return *this;
}

VectorUpsertBuilder& VectorUpsertBuilder::timestamp(Timestamp ts) noexcept {
    timestamp_ = ts;
    return *this;
}

VectorUpsertBuilder& VectorUpsertBuilder::tags(uint64_t tag_bits) noexcept {
    tag_bits_ = tag_bits;
    return *this;
}

VectorUpsertBuilder& VectorUpsertBuilder::add_tag(uint64_t tag_bit) noexcept {
    tag_bits_ |= tag_bit;
    return *this;
}

VectorUpsertBuilder& VectorUpsertBuilder::also_store_metric(double metric_value,
                                                            bool sync_wal) noexcept {
    correlated_metric_ = metric_value;
    sync_wal_ = sync_wal;
    return *this;
}

Status VectorUpsertBuilder::commit_impl(bool allow_update) {
    if (db_ == nullptr) {
        return Status::InvalidArgument("VectorUpsertBuilder has null VortexDB handle");
    }
    if (embedding_.empty()) {
        return Status::InvalidArgument("VectorUpsertBuilder requires a non-empty embedding");
    }
    const VectorSpan span(embedding_.data(), static_cast<uint32_t>(embedding_.size()));
    Status st = allow_update
                    ? db_->upsert_vector(id_, span, series_id_, timestamp_, tag_bits_)
                    : db_->insert_vector(id_, span, series_id_, timestamp_, tag_bits_);
    if (!st.ok()) {
        return st;
    }
    if (correlated_metric_.has_value()) {
        auto put_res = db_->put_f64(series_id_, timestamp_, *correlated_metric_, sync_wal_);
        if (!put_res.ok()) {
            return put_res.status();
        }
    }
    return Status::OK();
}

Status VectorUpsertBuilder::insert() {
    return commit_impl(false);
}

Status VectorUpsertBuilder::upsert() {
    return commit_impl(true);
}

// ============================================================================
// HybridQueryBuilder Implementation
// ============================================================================

HybridQueryBuilder::HybridQueryBuilder(const VortexDB* db, std::vector<float> query_vec)
    : db_(db), query_vec_(std::move(query_vec)) {}

HybridQueryBuilder& HybridQueryBuilder::top_k(size_t k) noexcept {
    query_.top_k = k;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::metric(MetricType m) noexcept {
    query_.override_metric = true;
    query_.metric = m;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::max_distance(float ceiling) noexcept {
    query_.max_distance = ceiling;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::time_window(Timestamp start_ts,
                                                    Timestamp end_ts,
                                                    bool start_inclusive,
                                                    bool end_inclusive) noexcept {
    query_.has_time_window = true;
    query_.time_window = TemporalWindow{start_ts, end_ts, start_inclusive, end_inclusive};
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::series(uint64_t series_id) {
    query_.series_ids.push_back(series_id);
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::series(std::span<const uint64_t> series_ids) {
    query_.series_ids.insert(query_.series_ids.end(), series_ids.begin(), series_ids.end());
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::require_tags(uint64_t mask) noexcept {
    query_.required_tag_mask |= mask;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::exclude_tags(uint64_t mask) noexcept {
    query_.excluded_tag_mask |= mask;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::custom_predicate(HybridMetadataPredicate predicate) {
    query_.custom_predicate = std::move(predicate);
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::where_metric_between(double min_val,
                                                             double max_val,
                                                             ValueEncoding enc) noexcept {
    query_.metric_filter.enabled = true;
    query_.metric_filter.encoding = enc;
    query_.metric_filter.has_min_value = true;
    query_.metric_filter.min_value = min_val;
    query_.metric_filter.has_max_value = true;
    query_.metric_filter.max_value = max_val;
    query_.metric_filter.attach_metric_value = true;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::where_metric_min(double min_val,
                                                         ValueEncoding enc) noexcept {
    query_.metric_filter.enabled = true;
    query_.metric_filter.encoding = enc;
    query_.metric_filter.has_min_value = true;
    query_.metric_filter.min_value = min_val;
    query_.metric_filter.attach_metric_value = true;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::where_metric_max(double max_val,
                                                         ValueEncoding enc) noexcept {
    query_.metric_filter.enabled = true;
    query_.metric_filter.encoding = enc;
    query_.metric_filter.has_max_value = true;
    query_.metric_filter.max_value = max_val;
    query_.metric_filter.attach_metric_value = true;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::attach_metric(ValueEncoding enc) noexcept {
    query_.metric_filter.encoding = enc;
    query_.metric_filter.attach_metric_value = true;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::where_rollup(RollupOptions rollup_opts,
                                                     AggregationType metric,
                                                     std::optional<double> min_agg,
                                                     std::optional<double> max_agg,
                                                     ValueEncoding enc,
                                                     bool align_to_range_start) noexcept {
    query_.rollup_filter.enabled = true;
    query_.rollup_filter.rollup = rollup_opts;
    query_.rollup_filter.metric = metric;
    query_.rollup_filter.encoding = enc;
    query_.rollup_filter.align_to_range_start = align_to_range_start;
    if (min_agg.has_value()) {
        query_.rollup_filter.has_min_aggregate = true;
        query_.rollup_filter.min_aggregate = *min_agg;
    }
    if (max_agg.has_value()) {
        query_.rollup_filter.has_max_aggregate = true;
        query_.rollup_filter.max_aggregate = *max_agg;
    }
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::at_snapshot(uint64_t snapshot_sequence) noexcept {
    query_.metric_filter.read_options.snapshot_sequence = snapshot_sequence;
    query_.metric_filter.read_options.pin_snapshot_sequence = false;
    query_.rollup_filter.read_options.snapshot_sequence = snapshot_sequence;
    query_.rollup_filter.read_options.pin_snapshot_sequence = false;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::at_snapshot(const ManagedSnapshot& snapshot) noexcept {
    return at_snapshot(snapshot.sequence());
}

HybridQueryBuilder& HybridQueryBuilder::strategy(HybridExecutionStrategy strat) noexcept {
    query_.strategy = strat;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::ef_search(uint32_t ef) noexcept {
    query_.ef_search = ef;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::ef_upper(uint32_t ef) noexcept {
    query_.ef_upper = ef;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::allow_exact_fallback(bool allow) noexcept {
    query_.allow_fallback_to_exact = allow;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::temporal_entry_seeds(size_t seeds) noexcept {
    query_.temporal_entry_seeds = seeds;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::score_vector_only() noexcept {
    query_.scoring.mode = HybridScoreMode::VectorDistanceOnly;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::score_temporal_decay(
    double weight,
    double half_life,
    std::optional<Timestamp> ref_ts) noexcept {
    query_.scoring.mode = HybridScoreMode::TemporalDecayFusion;
    query_.scoring.temporal_weight = weight;
    query_.scoring.decay_half_life = half_life;
    if (ref_ts.has_value()) {
        query_.scoring.use_custom_reference_ts = true;
        query_.scoring.reference_ts = *ref_ts;
    } else {
        query_.scoring.use_custom_reference_ts = false;
    }
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::score_metric_weight(double weight,
                                                            bool prefer_higher) noexcept {
    query_.scoring.mode = HybridScoreMode::MetricWeightFusion;
    query_.scoring.metric_weight = weight;
    query_.scoring.prefer_higher_metric = prefer_higher;
    query_.metric_filter.attach_metric_value = true;
    return *this;
}

HybridQueryBuilder& HybridQueryBuilder::score_rrf(double rrf_k) noexcept {
    query_.scoring.mode = HybridScoreMode::ReciprocalRankFusion;
    query_.scoring.rrf_k = rrf_k;
    return *this;
}

HybridQuery HybridQueryBuilder::build_query_spec() const {
    HybridQuery q = query_;
    q.query_vector = VectorSpan(query_vec_.data(), static_cast<uint32_t>(query_vec_.size()));
    if (db_ != nullptr) {
        const uint64_t pub = db_->published_sequence();
        if (q.metric_filter.read_options.snapshot_sequence ==
            (std::numeric_limits<uint64_t>::max)()) {
            q.metric_filter.read_options.snapshot_sequence = pub;
        }
        if (q.rollup_filter.read_options.snapshot_sequence ==
            (std::numeric_limits<uint64_t>::max)()) {
            q.rollup_filter.read_options.snapshot_sequence = pub;
        }
    }
    return q;
}

Result<HybridQueryPlan> HybridQueryBuilder::explain() const {
    if (db_ == nullptr) {
        return Status::InvalidArgument("HybridQueryBuilder has null VortexDB handle");
    }
    return db_->explain_hybrid_query(build_query_spec());
}

Result<std::string> HybridQueryBuilder::explain_text() const {
    auto plan_res = explain();
    if (!plan_res.ok()) {
        return plan_res.status();
    }
    return format_hybrid_plan(plan_res.value());
}

Result<std::vector<HybridSearchResult>> HybridQueryBuilder::execute() const {
    if (db_ == nullptr) {
        return Status::InvalidArgument("HybridQueryBuilder has null VortexDB handle");
    }
    return db_->execute_hybrid_query(build_query_spec(), nullptr);
}

Result<std::vector<HybridSearchResult>> HybridQueryBuilder::execute_with_trace(
    HybridQueryTrace& out_trace) const {
    if (db_ == nullptr) {
        return Status::InvalidArgument("HybridQueryBuilder has null VortexDB handle");
    }
    return db_->execute_hybrid_query(build_query_spec(), &out_trace);
}

// ============================================================================
// TransactionBuilder Implementation
// ============================================================================

TransactionBuilder& TransactionBuilder::isolation(IsolationLevel level) noexcept {
    options_.isolation = level;
    return *this;
}

TransactionBuilder& TransactionBuilder::read_committed() noexcept {
    options_.isolation = IsolationLevel::ReadCommitted;
    return *this;
}

TransactionBuilder& TransactionBuilder::snapshot_isolation() noexcept {
    options_.isolation = IsolationLevel::SnapshotIsolation;
    return *this;
}

TransactionBuilder& TransactionBuilder::serializable() noexcept {
    options_.isolation = IsolationLevel::Serializable;
    return *this;
}

TransactionBuilder& TransactionBuilder::concurrency(ConcurrencyMode mode) noexcept {
    options_.concurrency = mode;
    return *this;
}

TransactionBuilder& TransactionBuilder::optimistic() noexcept {
    options_.concurrency = ConcurrencyMode::Optimistic;
    return *this;
}

TransactionBuilder& TransactionBuilder::pessimistic(uint64_t lock_timeout_ms) noexcept {
    options_.concurrency = ConcurrencyMode::Pessimistic;
    options_.lock_timeout_ms = lock_timeout_ms;
    return *this;
}

TransactionBuilder& TransactionBuilder::read_only(bool ro) noexcept {
    options_.read_only = ro;
    return *this;
}

TransactionBuilder& TransactionBuilder::sync_wal(bool sync) noexcept {
    options_.sync_wal = sync;
    return *this;
}

Result<Transaction> TransactionBuilder::begin() {
    if (db_ == nullptr) {
        return Status::InvalidArgument("TransactionBuilder has null VortexDB handle");
    }
    Status open_st = db_->ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    return db_->transaction_manager_->begin(options_);
}

// ============================================================================
// VortexDB Implementation
// ============================================================================

VortexDB::VortexDB(VortexDBOptions options) : options_(std::move(options)) {}

VortexDB::~VortexDB() {
    (void)close();
}

Result<std::unique_ptr<VortexDB>> VortexDB::open(const std::filesystem::path& data_dir) {
    return builder().data_dir(data_dir).open();
}

Result<std::unique_ptr<VortexDB>> VortexDB::in_memory() {
    return builder().in_memory(true).open();
}

Result<std::unique_ptr<VortexDB>> VortexDB::open(const VortexDBOptions& options) {
    std::unique_ptr<VortexDB> db(new VortexDB(options));
    Status st = db->initialize();
    if (!st.ok()) {
        return st;
    }
    return Result<std::unique_ptr<VortexDB>>(std::move(db));
}

Status VortexDB::initialize() {
    if (!options_.in_memory) {
        if (options_.data_dir.empty()) {
            return Status::InvalidArgument(
                "VortexDBOptions::data_dir must not be empty when in_memory is false");
        }
        const bool exists = db_directory_has_state(options_.data_dir);
        if (options_.error_if_exists && exists) {
            return Status::AlreadyExists(
                "VortexDB already exists at: " + options_.data_dir.string());
        }
        if (!options_.create_if_missing && !exists) {
            return Status::NotFound(
                "VortexDB does not exist at: " + options_.data_dir.string());
        }

        std::error_code ec;
        std::filesystem::create_directories(options_.data_dir / kSstablesSubdir, ec);
        if (ec) {
            return Status::IOError("Failed to create VortexDB directories: " + ec.message());
        }
        Status mf_st = write_manifest_file(options_.data_dir);
        if (!mf_st.ok()) {
            return mf_st;
        }
    }

    // 1. Shared BlockCache
    if (options_.enable_block_cache && options_.block_cache_options.capacity_bytes > 0) {
        block_cache_ = std::make_shared<BlockCache>(options_.block_cache_options);
    }

    // 2. CompactionEngine (persistent mode) + SSTable directory recovery
    if (!options_.in_memory) {
        CompactionOptions copts = options_.compaction_options;
        copts.data_dir = options_.data_dir / kSstablesSubdir;
        copts.sstable_options.block_cache = block_cache_;
        const bool want_bg = copts.enable_background_compaction;
        copts.enable_background_compaction = false;

        compaction_engine_ = std::make_unique<CompactionEngine>(std::move(copts));
        Status rec_st = compaction_engine_->recover_from_data_dir(nullptr);
        if (!rec_st.ok()) {
            return rec_st;
        }
        if (want_bg) {
            compaction_engine_->start_background();
        }
    }

    // 3. FlushCoordinator
    FlushCoordinatorOptions fcopts = options_.flush_options;
    FlushCallback flush_cb;
    if (options_.in_memory) {
        // In-memory mode retains all mutations inside the active MemTable.
        fcopts.max_memtable_bytes = 0;
    } else {
        flush_cb = compaction_engine_->make_flush_callback();
    }
    flush_coordinator_ = std::make_unique<FlushCoordinator>(fcopts, std::move(flush_cb));

    // 4. QueryEngine & RollupEngine
    query_engine_ = std::make_unique<QueryEngine>(
        flush_coordinator_.get(), compaction_engine_.get(), block_cache_);
    rollup_engine_ = std::make_unique<RollupEngine>(query_engine_.get());

    // 5. TransactionManager (with automatic WAL recovery & MVCC GC watermark)
    TransactionManagerOptions tmopts = options_.transaction_options;
    if (!options_.in_memory && options_.enable_wal) {
        if (tmopts.wal_path.empty()) {
            tmopts.wal_path = options_.data_dir / kWalFilename;
        }
    } else {
        tmopts.wal_path.clear();
    }
    transaction_manager_ = std::make_unique<TransactionManager>(
        flush_coordinator_.get(), compaction_engine_.get(), query_engine_.get(), tmopts);
    if (!transaction_manager_->init_status().ok()) {
        return transaction_manager_->init_status();
    }

    // 6. Optional HNSW Vector & Hybrid Planner subsystem
    {
        std::unique_lock<std::shared_mutex> vlock(vector_mutex_);
        std::error_code ec;
        const bool has_disk_vectors =
            !options_.in_memory &&
            std::filesystem::exists(options_.data_dir / kVectorIndexFilename, ec) && !ec;
        if (has_disk_vectors) {
            Status vst = load_vector_subsystem_locked();
            if (!vst.ok()) {
                return vst;
            }
            if (options_.enable_vector_index && options_.vector_config.dimensions > 0 &&
                hnsw_index_->dimensions() != options_.vector_config.dimensions) {
                return Status::InvalidArgument(
                    "Persisted vector index dimensions do not match configured dimensions");
            }
        } else if (options_.enable_vector_index) {
            Status vst = init_vector_subsystem_locked(options_.vector_config);
            if (!vst.ok()) {
                return vst;
            }
        }
    }

    open_.store(true, std::memory_order_release);
    return Status::OK();
}

Status VortexDB::ensure_open() const {
    if (!open_.load(std::memory_order_acquire)) {
        return Status::InvalidArgument("VortexDB instance is closed");
    }
    return Status::OK();
}

Status VortexDB::init_vector_subsystem_locked(const HnswConfig& config) {
    auto index = std::make_unique<HnswIndex>();
    Status st = HnswIndex::create(config, *index);
    if (!st.ok()) {
        return st;
    }

    HybridPlannerSources sources;
    sources.hnsw_index = index.get();
    sources.query_engine = query_engine_.get();
    sources.rollup_engine = rollup_engine_.get();

    auto planner = std::make_unique<HybridQueryPlanner>(sources, options_.hybrid_cost_model);
    hnsw_index_ = std::move(index);
    hybrid_planner_ = std::move(planner);
    vector_meta_.clear();
    vectors_dirty_ = true;
    return Status::OK();
}

Status VortexDB::save_vector_subsystem_locked() {
    if (options_.in_memory || !hnsw_index_) {
        return Status::OK();
    }

    const auto hnsw_path = options_.data_dir / kVectorIndexFilename;
    Status st = hnsw_index_->save(hnsw_path);
    if (!st.ok()) {
        return st;
    }

    // Serialize vector temporal/series/tag metadata with masked Castagnoli CRC32-C.
    std::vector<TemporalVectorEntry> sorted_entries;
    sorted_entries.reserve(vector_meta_.size());
    for (const auto& [vid, entry] : vector_meta_) {
        (void)vid;
        sorted_entries.push_back(entry);
    }
    std::sort(sorted_entries.begin(), sorted_entries.end(),
              [](const TemporalVectorEntry& a, const TemporalVectorEntry& b) {
                  return a.vector_id < b.vector_id;
              });

    std::vector<uint8_t> buf;
    buf.reserve(VECTOR_META_HEADER_SIZE +
                sorted_entries.size() * VECTOR_META_ENTRY_SIZE +
                VECTOR_META_FOOTER_SIZE);
    buf.insert(buf.end(), VECTOR_META_MAGIC, VECTOR_META_MAGIC + 8);
    append_le32(buf, VECTOR_META_VERSION);
    append_le64(buf, static_cast<uint64_t>(sorted_entries.size()));
    for (const auto& e : sorted_entries) {
        append_le64(buf, e.vector_id);
        append_le64(buf, e.series_id);
        append_le64(buf, e.timestamp);
        append_le64(buf, e.tag_bits);
    }
    const uint32_t masked_crc = CRC32C::mask(CRC32C::calculate(buf.data(), buf.size()));
    append_le32(buf, masked_crc);

    const auto meta_path = options_.data_dir / kVectorMetaFilename;
    const auto tmp_path = options_.data_dir / (std::string(kVectorMetaFilename) + ".tmp");
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Status::IOError("Failed to open temporary vector metadata file");
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size()));
        ofs.flush();
        if (!ofs) {
            return Status::IOError("Failed to write temporary vector metadata file");
        }
    }

    std::error_code ec;
    std::filesystem::rename(tmp_path, meta_path, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return Status::IOError("Failed to finalize vector metadata file: " + ec.message());
    }

    vectors_dirty_ = false;
    return Status::OK();
}

Status VortexDB::load_vector_subsystem_locked() {
    const auto hnsw_path = options_.data_dir / kVectorIndexFilename;
    auto index = std::make_unique<HnswIndex>();
    Status st = HnswIndex::load(hnsw_path, *index, /*verify_checksum=*/true);
    if (!st.ok()) {
        return st;
    }

    HybridPlannerSources sources;
    sources.hnsw_index = index.get();
    sources.query_engine = query_engine_.get();
    sources.rollup_engine = rollup_engine_.get();

    auto planner = std::make_unique<HybridQueryPlanner>(sources, options_.hybrid_cost_model);

    std::unordered_map<VectorId, TemporalVectorEntry> restored_meta;
    for (uint32_t node = 0; node < static_cast<uint32_t>(index->total_nodes()); ++node) {
        if (index->is_node_deleted(node)) {
            continue;
        }
        TemporalVectorEntry entry;
        entry.vector_id = index->id_of_node(node);
        entry.timestamp = index->timestamp_of_node(node);
        entry.storage_slot = node;
        restored_meta[entry.vector_id] = entry;
    }

    // Restore persisted (series_id, timestamp, tag_bits) metadata manifest if present.
    const auto meta_path = options_.data_dir / kVectorMetaFilename;
    std::error_code ec;
    if (std::filesystem::exists(meta_path, ec) && !ec) {
        std::ifstream ifs(meta_path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            return Status::IOError("Failed to open persisted vector metadata file");
        }
        const std::streamoff sz = ifs.tellg();
        if (sz < static_cast<std::streamoff>(VECTOR_META_HEADER_SIZE + VECTOR_META_FOOTER_SIZE)) {
            return Status::Corruption("Persisted vector metadata file is truncated");
        }
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
            return Status::IOError("Failed to read persisted vector metadata file");
        }
        if (std::memcmp(buf.data(), VECTOR_META_MAGIC, 8) != 0) {
            return Status::Corruption("Invalid vector metadata magic header");
        }
        const uint32_t version = read_le32(buf.data() + 8);
        if (version != VECTOR_META_VERSION) {
            return Status::NotSupported("Unsupported vector metadata format version");
        }
        const uint64_t count = read_le64(buf.data() + 12);
        const size_t body_len = buf.size() - VECTOR_META_FOOTER_SIZE;
        if (count > (body_len - VECTOR_META_HEADER_SIZE) / VECTOR_META_ENTRY_SIZE ||
            VECTOR_META_HEADER_SIZE + static_cast<size_t>(count) * VECTOR_META_ENTRY_SIZE !=
                body_len) {
            return Status::Corruption("Vector metadata length mismatch");
        }
        const uint32_t stored_crc = read_le32(buf.data() + body_len);
        const uint32_t expected_crc = CRC32C::mask(CRC32C::calculate(buf.data(), body_len));
        if (stored_crc != expected_crc) {
            return Status::Corruption("Vector metadata CRC32-C checksum mismatch");
        }

        size_t pos = VECTOR_META_HEADER_SIZE;
        for (uint64_t i = 0; i < count; ++i) {
            const VectorId vid = read_le64(buf.data() + pos);
            const uint64_t sid = read_le64(buf.data() + pos + 8);
            const Timestamp ts = read_le64(buf.data() + pos + 16);
            const uint64_t tags = read_le64(buf.data() + pos + 24);
            pos += VECTOR_META_ENTRY_SIZE;

            auto it = restored_meta.find(vid);
            if (it != restored_meta.end()) {
                it->second.series_id = sid;
                it->second.timestamp = ts;
                it->second.tag_bits = tags;
                Status reg_st = planner->register_vector_metadata(vid, sid, tags);
                if (!reg_st.ok()) {
                    return reg_st;
                }
            }
        }
    }

    hnsw_index_ = std::move(index);
    hybrid_planner_ = std::move(planner);
    vector_meta_ = std::move(restored_meta);
    vectors_dirty_ = false;
    return Status::OK();
}

// -----------------------------------------------------------------------------
// Direct Time-Series KV CRUD
// -----------------------------------------------------------------------------

Result<uint64_t> VortexDB::put(uint64_t series_id,
                               Timestamp ts,
                               std::string_view value,
                               bool sync_wal) {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    TransactionOptions topts;
    topts.isolation = IsolationLevel::ReadCommitted;
    topts.concurrency = ConcurrencyMode::Optimistic;
    topts.read_only = false;
    if (sync_wal) {
        topts.sync_wal = true;
    }

    Transaction txn = transaction_manager_->begin(topts);
    Status st = txn.put(series_id, ts, value);
    if (!st.ok()) {
        (void)txn.rollback();
        return st;
    }
    st = txn.commit();
    if (!st.ok()) {
        return st;
    }
    return txn.commit_sequence();
}

Result<uint64_t> VortexDB::put_f64(uint64_t series_id,
                                   Timestamp ts,
                                   double value,
                                   bool sync_wal) {
    char buf[8];
    encode_float64_le(value, buf);
    return put(series_id, ts, std::string_view(buf, 8), sync_wal);
}

Result<uint64_t> VortexDB::remove(uint64_t series_id, Timestamp ts, bool sync_wal) {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    TransactionOptions topts;
    topts.isolation = IsolationLevel::ReadCommitted;
    topts.concurrency = ConcurrencyMode::Optimistic;
    topts.read_only = false;
    if (sync_wal) {
        topts.sync_wal = true;
    }

    Transaction txn = transaction_manager_->begin(topts);
    Status st = txn.remove(series_id, ts);
    if (!st.ok()) {
        (void)txn.rollback();
        return st;
    }
    st = txn.commit();
    if (!st.ok()) {
        return st;
    }
    return txn.commit_sequence();
}

Result<std::string> VortexDB::get(uint64_t series_id,
                                  Timestamp ts,
                                  ReadOptions options) const {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    if (options.snapshot_sequence == (std::numeric_limits<uint64_t>::max)()) {
        options.snapshot_sequence = published_sequence();
    }
    std::string val;
    Status st = query_engine_->get(series_id, ts, val, options, nullptr);
    if (!st.ok()) {
        return st;
    }
    return val;
}

Result<double> VortexDB::get_f64(uint64_t series_id, Timestamp ts, ReadOptions options) const {
    auto raw_res = get(series_id, ts, options);
    if (!raw_res.ok()) {
        return raw_res.status();
    }
    double out_val = 0.0;
    if (!decode_float64_le(raw_res.value(), out_val)) {
        return Status::Corruption("Stored value is not a valid 8-byte Float64LE payload");
    }
    return out_val;
}

bool VortexDB::exists(uint64_t series_id, Timestamp ts, ReadOptions options) const {
    if (!is_open()) {
        return false;
    }
    if (options.snapshot_sequence == (std::numeric_limits<uint64_t>::max)()) {
        options.snapshot_sequence = published_sequence();
    }
    return query_engine_->exists(series_id, ts, options);
}

std::vector<Result<std::string>> VortexDB::multi_get(const std::vector<UserKey>& keys,
                                                     ReadOptions options) const {
    std::vector<Result<std::string>> out;
    out.reserve(keys.size());
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        for (size_t i = 0; i < keys.size(); ++i) {
            out.emplace_back(open_st);
        }
        return out;
    }
    if (options.snapshot_sequence == (std::numeric_limits<uint64_t>::max)()) {
        options.snapshot_sequence = published_sequence();
    }
    std::vector<std::string> values;
    auto statuses = query_engine_->multi_get(keys, values, options, nullptr);
    for (size_t i = 0; i < statuses.size(); ++i) {
        if (statuses[i].ok()) {
            out.emplace_back(std::move(values[i]));
        } else {
            out.emplace_back(std::move(statuses[i]));
        }
    }
    return out;
}

Result<ManagedSnapshot> VortexDB::acquire_snapshot() {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    return transaction_manager_->acquire_snapshot();
}

// -----------------------------------------------------------------------------
// Vector Index & Hybrid Search
// -----------------------------------------------------------------------------

Status VortexDB::enable_vector_index(const HnswConfig& config) {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    std::unique_lock<std::shared_mutex> lock(vector_mutex_);
    if (hnsw_index_ != nullptr) {
        return Status::AlreadyExists("Vector index is already enabled on this VortexDB instance");
    }
    options_.enable_vector_index = true;
    options_.vector_config = config;
    return init_vector_subsystem_locked(config);
}

Status VortexDB::insert_vector(VectorId id,
                               VectorSpan vec,
                               uint64_t series_id,
                               Timestamp ts,
                               uint64_t tag_bits) {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    std::unique_lock<std::shared_mutex> lock(vector_mutex_);
    if (!hnsw_index_ || !hybrid_planner_) {
        return Status::NotSupported(
            "Vector index is not enabled; configure via with_vector_index() or enable_vector_index()");
    }
    uint32_t internal_id = HNSW_INVALID_NODE;
    Status st = hnsw_index_->insert(id, vec, ts, &internal_id);
    if (!st.ok()) {
        return st;
    }
    TemporalVectorEntry entry;
    entry.timestamp = ts;
    entry.series_id = series_id;
    entry.vector_id = id;
    entry.storage_slot = internal_id;
    entry.tag_bits = tag_bits;
    vector_meta_[id] = entry;
    hybrid_planner_->upsert_temporal_entry(entry);
    vectors_dirty_ = true;
    return Status::OK();
}

Status VortexDB::upsert_vector(VectorId id,
                               VectorSpan vec,
                               uint64_t series_id,
                               Timestamp ts,
                               uint64_t tag_bits) {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    std::unique_lock<std::shared_mutex> lock(vector_mutex_);
    if (!hnsw_index_ || !hybrid_planner_) {
        return Status::NotSupported(
            "Vector index is not enabled; configure via with_vector_index() or enable_vector_index()");
    }
    uint32_t internal_id = HNSW_INVALID_NODE;
    Status st = hnsw_index_->contains(id)
                    ? hnsw_index_->update(id, vec, ts, &internal_id)
                    : hnsw_index_->insert(id, vec, ts, &internal_id);
    if (!st.ok()) {
        return st;
    }
    TemporalVectorEntry entry;
    entry.timestamp = ts;
    entry.series_id = series_id;
    entry.vector_id = id;
    entry.storage_slot = internal_id;
    entry.tag_bits = tag_bits;
    vector_meta_[id] = entry;
    hybrid_planner_->upsert_temporal_entry(entry);
    vectors_dirty_ = true;
    return Status::OK();
}

Status VortexDB::remove_vector(VectorId id) {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    std::unique_lock<std::shared_mutex> lock(vector_mutex_);
    if (!hnsw_index_ || !hybrid_planner_) {
        return Status::NotSupported("Vector index is not enabled");
    }
    Status st = hnsw_index_->mark_deleted(id);
    if (!st.ok()) {
        return st;
    }
    vector_meta_.erase(id);
    (void)hybrid_planner_->remove_temporal_entry(id);
    vectors_dirty_ = true;
    return Status::OK();
}

Result<std::vector<float>> VortexDB::get_vector(VectorId id) const {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    std::shared_lock<std::shared_mutex> lock(vector_mutex_);
    if (!hnsw_index_) {
        return Status::NotSupported("Vector index is not enabled");
    }
    VectorSpan span;
    Status st = hnsw_index_->get_vector(id, span);
    if (!st.ok()) {
        return st;
    }
    std::vector<float> out(span.dimensions());
    st = span.copy_as_fp32(out);
    if (!st.ok()) {
        return st;
    }
    return out;
}

Result<TemporalVectorEntry> VortexDB::get_vector_metadata(VectorId id) const {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    std::shared_lock<std::shared_mutex> lock(vector_mutex_);
    if (!hybrid_planner_) {
        return Status::NotSupported("Vector index is not enabled");
    }
    TemporalVectorEntry entry;
    if (!hybrid_planner_->temporal_index().find_metadata(id, entry)) {
        return Status::NotFound("VectorId not found in temporal metadata index");
    }
    return entry;
}

HybridQueryBuilder VortexDB::hybrid_search(std::span<const float> query) const {
    return HybridQueryBuilder(this, std::vector<float>(query.begin(), query.end()));
}

HybridQueryBuilder VortexDB::hybrid_search(VectorSpan query) const {
    std::vector<float> fp32(query.dimensions());
    if (!query.empty()) {
        (void)query.copy_as_fp32(fp32);
    }
    return HybridQueryBuilder(this, std::move(fp32));
}

HybridQueryBuilder VortexDB::hybrid_search(std::initializer_list<float> query) const {
    return HybridQueryBuilder(this, std::vector<float>(query.begin(), query.end()));
}

Result<HybridQueryPlan> VortexDB::explain_hybrid_query(const HybridQuery& query) const {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    std::shared_lock<std::shared_mutex> lock(vector_mutex_);
    if (!hybrid_planner_) {
        return Status::NotSupported("Vector index is not enabled");
    }
    HybridQueryPlan plan;
    Status st = hybrid_planner_->explain(query, plan);
    if (!st.ok()) {
        return st;
    }
    return plan;
}

Result<std::vector<HybridSearchResult>> VortexDB::execute_hybrid_query(
    const HybridQuery& query,
    HybridQueryTrace* out_trace) const {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    std::shared_lock<std::shared_mutex> lock(vector_mutex_);
    if (!hybrid_planner_) {
        return Status::NotSupported("Vector index is not enabled");
    }
    std::vector<HybridSearchResult> results;
    Status st = hybrid_planner_->execute(query, results, out_trace);
    if (!st.ok()) {
        return st;
    }
    return results;
}

// -----------------------------------------------------------------------------
// Durability, Maintenance, Wire Bridge & Introspection
// -----------------------------------------------------------------------------

Status VortexDB::flush(bool wait) {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    if (options_.in_memory) {
        return Status::OK();
    }
    uint64_t snap_id = 0;
    Status st = flush_coordinator_->freeze_active(&snap_id);
    if (!st.ok()) {
        return st;
    }
    if (wait) {
        st = flush_coordinator_->wait_for_flush(snap_id);
        if (!st.ok()) {
            return st;
        }
    }
    return Status::OK();
}

Status VortexDB::compact() {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    if (options_.in_memory || !compaction_engine_) {
        return Status::OK();
    }
    Status fst = flush(true);
    if (!fst.ok()) {
        return fst;
    }
    return compaction_engine_->compact_all();
}

Status VortexDB::checkpoint() {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    if (options_.in_memory) {
        return Status::OK();
    }
    Status st = flush(true);
    if (!st.ok()) {
        return st;
    }
    if (compaction_engine_) {
        (void)compaction_engine_->reclaim_obsolete_files();
    }
    {
        std::unique_lock<std::shared_mutex> lock(vector_mutex_);
        if (hnsw_index_) {
            st = save_vector_subsystem_locked();
            if (!st.ok()) {
                return st;
            }
        }
    }
    return Status::OK();
}

Status VortexDB::close() {
    Status first_err = Status::OK();
    const bool was_open = open_.exchange(false, std::memory_order_acq_rel);

    if (was_open && !options_.in_memory) {
        if (options_.flush_on_close && flush_coordinator_) {
            uint64_t snap_id = 0;
            Status fst = flush_coordinator_->freeze_active(&snap_id);
            if (fst.ok()) {
                fst = flush_coordinator_->wait_for_flush(snap_id);
            }
            if (!fst.ok() && first_err.ok()) {
                first_err = fst;
            }
        }
        if (options_.save_vectors_on_close) {
            std::unique_lock<std::shared_mutex> lock(vector_mutex_);
            if (hnsw_index_ && vectors_dirty_) {
                Status vst = save_vector_subsystem_locked();
                if (!vst.ok() && first_err.ok()) {
                    first_err = vst;
                }
            }
        }
    }

    // Strict reverse-dependency teardown order:
    {
        std::unique_lock<std::shared_mutex> lock(vector_mutex_);
        hybrid_planner_.reset();
        hnsw_index_.reset();
        vector_meta_.clear();
        vectors_dirty_ = false;
    }
    transaction_manager_.reset();
    rollup_engine_.reset();
    query_engine_.reset();
    if (flush_coordinator_) {
        flush_coordinator_->shutdown();
        flush_coordinator_.reset();
    }
    if (compaction_engine_) {
        compaction_engine_->shutdown();
        compaction_engine_.reset();
    }
    block_cache_.reset();

    return first_err;
}

Result<std::unique_ptr<VwpEngineDispatcher>> VortexDB::create_wire_dispatcher(
    VwpEncodeOptions response_options) {
    Status open_st = ensure_open();
    if (!open_st.ok()) {
        return open_st;
    }
    VwpEngineBindings bindings;
    bindings.transaction_manager = transaction_manager_.get();
    bindings.query_engine = query_engine_.get();
    bindings.rollup_engine = rollup_engine_.get();
    {
        std::shared_lock<std::shared_mutex> lock(vector_mutex_);
        bindings.hybrid_planner = hybrid_planner_.get();
    }
    bindings.server_version = kClientServerVersion;
    bindings.response_options = response_options;
    return std::make_unique<VwpEngineDispatcher>(std::move(bindings));
}

bool VortexDB::has_vector_index() const noexcept {
    std::shared_lock<std::shared_mutex> lock(vector_mutex_);
    return hnsw_index_ != nullptr;
}

uint64_t VortexDB::published_sequence() const noexcept {
    if (!open_.load(std::memory_order_acquire) || !transaction_manager_) {
        return 0;
    }
    return transaction_manager_->published_sequence();
}

VortexDBStats VortexDB::stats() const {
    VortexDBStats out{};
    out.is_open = is_open();
    out.in_memory = options_.in_memory;
    if (!out.is_open) {
        return out;
    }

    if (transaction_manager_) {
        out.transactions = transaction_manager_->stats();
        out.published_sequence = out.transactions.published_sequence;
    }
    if (flush_coordinator_) {
        out.flush = flush_coordinator_->stats();
        out.active_memtable_entries = flush_coordinator_->active_entry_count();
        out.active_memtable_bytes = flush_coordinator_->active_memory_usage();
        out.pending_flush_snapshots = flush_coordinator_->pending_snapshot_count();
    }
    if (block_cache_) {
        out.block_cache = block_cache_->stats();
    }
    if (compaction_engine_) {
        out.compaction = compaction_engine_->stats();
        const LevelSnapshot snap = compaction_engine_->snapshot();
        out.lsm_total_sstables = snap.total_files();
        out.lsm_total_bytes = snap.total_bytes();
    }
    if (query_engine_) {
        out.query = query_engine_->stats();
    }
    if (rollup_engine_) {
        out.rollup = rollup_engine_->stats();
    }
    {
        std::shared_lock<std::shared_mutex> lock(vector_mutex_);
        if (hnsw_index_) {
            out.vector_index_enabled = true;
            out.vector_count = hnsw_index_->active_count();
            out.vector_dimensions = hnsw_index_->dimensions();
        }
        if (hybrid_planner_) {
            out.hybrid = hybrid_planner_->stats();
        }
    }
    return out;
}

} // namespace vortex
