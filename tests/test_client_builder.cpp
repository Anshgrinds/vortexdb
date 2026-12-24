#include "vortex/vortex.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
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

bool approx_eq(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) <= tol;
}

std::filesystem::path make_temp_db_dir(const std::string& tag) {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    auto dir = std::filesystem::temp_directory_path() /
               ("vortexdb_day24_" + tag + "_" + std::to_string(now_ns));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    return dir;
}

struct ScopedTempDir {
    std::filesystem::path path;
    explicit ScopedTempDir(std::filesystem::path p) : path(std::move(p)) {}
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// ============================================================================
// Test 1: Fluent Builder Lifecycle, CRUD, Binary Payloads & Monadic Result<T>
// ============================================================================
void test_fluent_builder_lifecycle_crud_and_monadic_result() {
    using namespace vortex;

    // Open guards: empty data_dir, create_if_missing=false, error_if_exists=true
    {
        auto bad = VortexDB::builder().in_memory(false).open();
        VORTEX_CHECK(!bad.ok() && bad.code() == StatusCode::InvalidArgument);

        ScopedTempDir dir(make_temp_db_dir("guards"));
        auto missing = VortexDB::builder().data_dir(dir.path).create_if_missing(false).open();
        VORTEX_CHECK(!missing.ok() && missing.code() == StatusCode::NotFound);

        auto created = VortexDB::builder().data_dir(dir.path).open();
        VORTEX_CHECK(created.ok());
        VORTEX_CHECK(created.value()->close().ok());

        auto dup = VortexDB::builder().data_dir(dir.path).error_if_exists(true).open();
        VORTEX_CHECK(!dup.ok() && dup.code() == StatusCode::AlreadyExists);
    }

    auto db_res = VortexDB::in_memory();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());
    VORTEX_CHECK(db->is_open());
    VORTEX_CHECK(db->is_in_memory());
    VORTEX_CHECK(!db->has_vector_index());

    // Binary payload with embedded NUL bytes
    std::string bin_payload("abc\0def\0xyz", 11);
    auto seq1 = db->put(10, 1000, bin_payload);
    VORTEX_CHECK(seq1.ok() && seq1.value() >= 1);

    auto got_bin = db->get(10, 1000);
    VORTEX_CHECK(got_bin.ok());
    VORTEX_CHECK(got_bin.value().size() == 11);
    VORTEX_CHECK(got_bin.value() == bin_payload);

    // Typed Float64LE helpers & monadic Result<T> pipelines
    auto seq2 = db->put_f64(10, 2000, 42.75);
    VORTEX_CHECK(seq2.ok() && seq2.value() > seq1.value());

    auto doubled = db->get_f64(10, 2000)
                       .transform([](double v) { return v * 2.0; })
                       .and_then([](double v) -> Result<int> { return static_cast<int>(v + 0.5); });
    VORTEX_CHECK(doubled.ok() && doubled.value() == 86);

    auto missing_fallback = db->get_f64(10, 9999)
                                .transform([](double v) { return v * 10.0; })
                                .value_or(-1.0);
    VORTEX_CHECK(approx_eq(missing_fallback, -1.0));

    // Exists, multi_get, and delete
    VORTEX_CHECK(db->exists(10, 1000));
    VORTEX_CHECK(!db->exists(10, 9999));

    auto mg = db->multi_get({UserKey{10, 1000}, UserKey{10, 2000}, UserKey{10, 9999}});
    VORTEX_CHECK(mg.size() == 3);
    VORTEX_CHECK(mg[0].ok() && mg[0].value() == bin_payload);
    VORTEX_CHECK(mg[1].ok());
    VORTEX_CHECK(!mg[2].ok() && mg[2].code() == StatusCode::NotFound);

    auto del_seq = db->remove(10, 1000);
    VORTEX_CHECK(del_seq.ok() && del_seq.value() > seq2.value());
    VORTEX_CHECK(!db->exists(10, 1000));
    VORTEX_CHECK(db->get(10, 1000).code() == StatusCode::NotFound);

    VORTEX_CHECK(db->close().ok());
    VORTEX_CHECK(!db->is_open());
    VORTEX_CHECK(db->get(10, 2000).code() == StatusCode::InvalidArgument);

    std::cout << "[PASS] test_fluent_builder_lifecycle_crud_and_monadic_result" << std::endl;
}

// ============================================================================
// Test 2: WriteBatchBuilder, ScanQueryBuilder & Gorilla Telemetry Ingest
// ============================================================================
void test_write_batch_scan_builder_and_gorilla_telemetry() {
    using namespace vortex;

    auto db_res = VortexDB::in_memory();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    // Atomic multi-type write batch including embedded LSM vector payload
    const std::vector<float> vec_data = {1.5f, -2.25f, 3.0f, 4.75f};
    auto batch_seq = db->write_batch()
                         .put(1, 100, "alpha")
                         .put(1, 200, "beta")
                         .put(1, 300, "gamma")
                         .put_f64(2, 100, 12.5)
                         .put_f32(2, 200, 6.25f)
                         .put_vector_payload(3, 500, VectorSpan(vec_data))
                         .remove(1, 200)
                         .commit();
    VORTEX_CHECK(batch_seq.ok());

    VORTEX_CHECK(db->get(1, 100).value() == "alpha");
    VORTEX_CHECK(db->get(1, 200).code() == StatusCode::NotFound);
    VORTEX_CHECK(db->get(1, 300).value() == "gamma");

    // Verify Day 15 vector payload stored inside LSM
    auto raw_vec = db->get(3, 500);
    VORTEX_CHECK(raw_vec.ok());
    EmbeddingVector decoded_vec;
    VORTEX_CHECK(decode_vector_payload(raw_vec.value(), decoded_vec, true).ok());
    VORTEX_CHECK(decoded_vec.dimensions() == 4);
    VORTEX_CHECK(approx_eq(decoded_vec[0], 1.5, 1e-5));
    VORTEX_CHECK(approx_eq(decoded_vec[3], 4.75, 1e-5));

    // Gorilla-compressed telemetry block + raw point ingest
    std::vector<int64_t> ts_raw = {1000, 2000, 3000, 4000, 5000};
    std::vector<double> val_raw = {10.0, 20.0, 30.0, 40.0, 50.0};
    const auto g_ts = GorillaTimestampEncoder::encode_all(ts_raw);
    const auto g_val = GorillaValueEncoder::encode_all(val_raw);

    auto ingest_res = db->ingest_telemetry(77)
                          .gorilla_block(g_ts, g_val)
                          .point(6000, 60.0)
                          .commit();
    VORTEX_CHECK(ingest_res.ok());
    VORTEX_CHECK(ingest_res.value().ingested_count == 6);

    // Fluent ScanQueryBuilder: exclusive bounds, pagination, for_each early stop, cursor
    ScanTrace trace{};
    auto scanned = db->scan()
                       .series(77)
                       .between(1000, 6000)
                       .start_exclusive()
                       .end_exclusive()
                       .offset(1)
                       .limit(2)
                       .execute_with_trace(trace);
    VORTEX_CHECK(scanned.ok());
    VORTEX_CHECK(scanned.value().size() == 2);
    VORTEX_CHECK(scanned.value()[0].key.timestamp == 3000);
    VORTEX_CHECK(scanned.value()[1].key.timestamp == 4000);

    size_t visited = 0;
    Status fe_st = db->scan().series(77).between(1000, 6000).for_each(
        [&](const QueryResult& qr) {
            ++visited;
            double v = 0.0;
            VORTEX_CHECK(decode_float64_le(qr.value, v));
            VORTEX_CHECK(approx_eq(v, static_cast<double>(qr.key.timestamp) / 100.0));
            return visited < 3;
        });
    VORTEX_CHECK(fe_st.ok());
    VORTEX_CHECK(visited == 3);

    auto cur_res = db->scan().series(77).between(1000, 6000).cursor();
    VORTEX_CHECK(cur_res.ok());
    size_t cur_count = 0;
    for (auto& cur = cur_res.value(); cur.valid(); cur.next()) {
        ++cur_count;
    }
    VORTEX_CHECK(cur_count == 6);

    std::cout << "[PASS] test_write_batch_scan_builder_and_gorilla_telemetry" << std::endl;
}

// ============================================================================
// Test 3: RollupQueryBuilder (Tumbling, Sliding, Multi-Series & Gorilla Output)
// ============================================================================
void test_rollup_builder_tumbling_sliding_and_gorilla_stream() {
    using namespace vortex;

    auto db_res = VortexDB::in_memory();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    // Series 100: 10 points spaced by 1s (window=5s => 2 tumbling buckets)
    constexpr Timestamp kSec = 1'000'000'000ULL;
    auto ingest1 = db->ingest_telemetry(100);
    auto ingest2 = db->ingest_telemetry(200);
    for (uint64_t i = 0; i < 10; ++i) {
        ingest1.point(i * kSec, static_cast<double>(10 + i * 2));
        ingest2.point(i * kSec, static_cast<double>(100 + i * 5));
    }
    VORTEX_CHECK(ingest1.commit().ok());
    VORTEX_CHECK(ingest2.commit().ok());

    RollupTrace rtrace{};
    auto tumbling = db->rollup(100)
                        .between(0, 10 * kSec)
                        .tumbling(5 * kSec)
                        .rate_unit_ns(static_cast<double>(kSec))
                        .execute_with_trace(rtrace);
    VORTEX_CHECK(tumbling.ok());
    VORTEX_CHECK(tumbling.value().size() == 2);
    VORTEX_CHECK(rtrace.points_processed == 10);
    VORTEX_CHECK(tumbling.value()[0].count == 5);
    VORTEX_CHECK(approx_eq(tumbling.value()[0].avg, 14.0));
    VORTEX_CHECK(approx_eq(tumbling.value()[0].rate, 2.0));
    VORTEX_CHECK(approx_eq(tumbling.value()[1].avg, 24.0));

    // Sliding window (width=4s, slide=2s)
    size_t sliding_buckets = 0;
    Status sl_st = db->rollup(100)
                       .between(0, 10 * kSec)
                       .sliding(4 * kSec, 2 * kSec)
                       .require_full_window(true)
                       .for_each([&](const RollupBucket& b) {
                           VORTEX_CHECK(b.window_end - b.window_start == 4 * kSec);
                           ++sliding_buckets;
                           return true;
                       });
    VORTEX_CHECK(sl_st.ok());
    VORTEX_CHECK(sliding_buckets >= 3);

    // Multi-series rollup under single MVCC snapshot
    auto multi = db->rollup_multi({100, 200})
                     .between(0, 10 * kSec)
                     .tumbling(5 * kSec)
                     .execute();
    VORTEX_CHECK(multi.ok());
    VORTEX_CHECK(multi.value().size() == 4);

    // Gorilla-compressed rollup stream roundtrip
    auto gorilla_res = db->rollup(100)
                           .between(0, 10 * kSec)
                           .tumbling(5 * kSec)
                           .execute_gorilla(AggregationType::Avg);
    VORTEX_CHECK(gorilla_res.ok());
    VORTEX_CHECK(gorilla_res.value().bucket_count == 2);

    std::vector<int64_t> dec_ts;
    std::vector<double> dec_vals;
    VORTEX_CHECK(GorillaTimestampDecoder::decode_all(
                     gorilla_res.value().encoded_timestamps, dec_ts)
                     .ok());
    VORTEX_CHECK(GorillaValueDecoder::decode_all(
                     gorilla_res.value().encoded_values, dec_vals)
                     .ok());
    VORTEX_CHECK(dec_ts.size() == 2 && dec_vals.size() == 2);
    VORTEX_CHECK(approx_eq(dec_vals[0], 14.0));
    VORTEX_CHECK(approx_eq(dec_vals[1], 24.0));

    std::cout << "[PASS] test_rollup_builder_tumbling_sliding_and_gorilla_stream" << std::endl;
}

// ============================================================================
// Test 4: ACID MVCC TransactionBuilder, Savepoints, Snapshots & Auto-Retry
// ============================================================================
void test_acid_mvcc_transactions_savepoints_snapshots_and_retries() {
    using namespace vortex;

    auto db_res = VortexDB::in_memory();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    VORTEX_CHECK(db->put(1, 1, "v0").ok());
    VORTEX_CHECK(db->put(1, 2, "v0").ok());

    auto snap_res = db->acquire_snapshot();
    VORTEX_CHECK(snap_res.ok());
    auto snap = std::move(snap_res.value());

    // Savepoints & RYOW via fluent TransactionBuilder
    {
        auto tx_res = db->transaction().snapshot_isolation().begin();
        VORTEX_CHECK(tx_res.ok());
        auto& tx = tx_res.value();

        VORTEX_CHECK(tx.put(1, 1, "v1").ok());
        VORTEX_CHECK(tx.set_savepoint("sp1").ok());
        VORTEX_CHECK(tx.put(1, 1, "v_bad").ok());
        VORTEX_CHECK(tx.put(1, 3, "temp").ok());

        std::string cur;
        VORTEX_CHECK(tx.get(1, 1, cur).ok() && cur == "v_bad");

        VORTEX_CHECK(tx.rollback_to_savepoint("sp1").ok());
        VORTEX_CHECK(tx.get(1, 1, cur).ok() && cur == "v1");
        VORTEX_CHECK(tx.get(1, 3, cur).code() == StatusCode::NotFound);
        VORTEX_CHECK(tx.release_savepoint("sp1").ok());
        VORTEX_CHECK(tx.commit().ok());
    }

    // Snapshot still sees v0 while latest sees v1
    VORTEX_CHECK(db->get(1, 1).value() == "v1");
    auto snap_scan = db->scan().series(1).between(1, 2).at_snapshot(snap).execute();
    VORTEX_CHECK(snap_scan.ok() && snap_scan.value().size() == 2);
    VORTEX_CHECK(snap_scan.value()[0].value == "v0");

    // Serializable SSI write-skew detection
    {
        auto t1 = db->transaction().serializable().begin();
        auto t2 = db->transaction().serializable().begin();
        VORTEX_CHECK(t1.ok() && t2.ok());

        std::string a, b;
        VORTEX_CHECK(t1->get(1, 1, a).ok());
        VORTEX_CHECK(t2->get(1, 2, b).ok());
        VORTEX_CHECK(t1->put(1, 2, "from_t1").ok());
        VORTEX_CHECK(t2->put(1, 1, "from_t2").ok());

        VORTEX_CHECK(t1->commit().ok());
        VORTEX_CHECK(t2->commit().code() == StatusCode::Conflict);
    }

    // Automatic retry runner on Conflict
    int attempts = 0;
    Status retry_st = db->transaction().snapshot_isolation().run(
        [&](Transaction& tx) -> Status {
            ++attempts;
            if (attempts == 1) {
                // Inject a concurrent write to trigger First-Committer-Wins conflict on attempt 1
                auto inj = db->put(1, 50, "concurrent");
                if (!inj.ok()) return inj.status();
            }
            return tx.put(1, 50, "winner_attempt_" + std::to_string(attempts));
        },
        /*max_retries=*/3);
    VORTEX_CHECK(retry_st.ok());
    VORTEX_CHECK(attempts == 2);
    VORTEX_CHECK(db->get(1, 50).value() == "winner_attempt_2");

    std::cout << "[PASS] test_acid_mvcc_transactions_savepoints_snapshots_and_retries" << std::endl;
}

// ============================================================================
// Test 5: VectorUpsertBuilder & HybridQueryBuilder (LSM Metric + Rollup Join)
// ============================================================================
void test_vector_and_hybrid_query_builder_with_lsm_and_rollup_joins() {
    using namespace vortex;

    auto db_res = VortexDB::builder()
                      .in_memory(true)
                      .with_vector_index(8, MetricType::L2Distance, VectorPrecision::FP16)
                      .hnsw_params(12, 80, 48)
                      .open();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());
    VORTEX_CHECK(db->has_vector_index());

    constexpr uint64_t kTagAnomaly = 1ULL << 0;
    constexpr uint64_t kTagVerified = 1ULL << 1;
    constexpr uint64_t kTagSuppressed = 1ULL << 2;

    // Insert 40 correlated vector + telemetry records across 2 series
    for (uint64_t i = 0; i < 40; ++i) {
        const uint64_t series_id = (i < 20) ? 10 : 20;
        const Timestamp ts = 1000 + i * 100;
        std::vector<float> emb(8, 0.0f);
        emb[0] = static_cast<float>(i) * 0.1f;
        emb[1] = (series_id == 10) ? 1.0f : -1.0f;
        emb[2] = (i == 12) ? 0.0f : 0.5f;

        uint64_t tags = kTagVerified;
        double metric_val = 20.0 + static_cast<double>(i);
        if (i >= 10 && i <= 15) {
            tags |= kTagAnomaly;
            metric_val = 90.0 + static_cast<double>(i); // High anomaly vibration!
        }
        if (i == 13) {
            tags |= kTagSuppressed;
        }

        Status st = db->vector(1000 + i)
                        .embedding(emb)
                        .series(series_id)
                        .timestamp(ts)
                        .tags(tags)
                        .also_store_metric(metric_val)
                        .insert();
        VORTEX_CHECK(st.ok());
    }

    // Strict insert rejects duplicate ID; upsert updates cleanly
    VORTEX_CHECK(db->vector(1012).embedding({1.2f, 1.0f, 0.0f, 0, 0, 0, 0, 0}).insert().code() ==
                 StatusCode::AlreadyExists);

    const std::vector<float> query = {1.2f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // EXPLAIN plan formatting
    auto explain_txt = db->hybrid_search(query)
                           .top_k(3)
                           .time_window(2000, 2600)
                           .series(10)
                           .require_tags(kTagAnomaly)
                           .exclude_tags(kTagSuppressed)
                           .where_metric_min(95.0)
                           .explain_text();
    VORTEX_CHECK(explain_txt.ok());
    VORTEX_CHECK(!explain_txt.value().empty());

    // Execute hybrid query with time window + tag mask + LSM metric join
    HybridQueryTrace trace{};
    auto hits = db->hybrid_search(query)
                    .top_k(3)
                    .time_window(2000, 2600)
                    .series(10)
                    .require_tags(kTagAnomaly)
                    .exclude_tags(kTagSuppressed)
                    .where_metric_min(95.0)
                    .execute_with_trace(trace);
    VORTEX_CHECK(hits.ok());
    VORTEX_CHECK(!hits.value().empty());
    VORTEX_CHECK(hits.value()[0].vector_id == 1012);
    VORTEX_CHECK(hits.value()[0].has_metric_value);
    VORTEX_CHECK(approx_eq(hits.value()[0].metric_value, 102.0));
    for (const auto& h : hits.value()) {
        VORTEX_CHECK(h.vector_id != 1013); // excluded by kTagSuppressed
        VORTEX_CHECK((h.tag_bits & kTagAnomaly) != 0);
        VORTEX_CHECK(h.metric_value >= 95.0);
    }

    // Hybrid query with RollupWindowPredicate + RRF fusion
    auto rollup_hits = db->hybrid_search(query)
                           .top_k(5)
                           .series(10)
                           .where_rollup(RollupOptions::tumbling(500), AggregationType::Max, 95.0)
                           .score_rrf(60.0)
                           .execute();
    VORTEX_CHECK(rollup_hits.ok());
    VORTEX_CHECK(!rollup_hits.value().empty());
    for (const auto& h : rollup_hits.value()) {
        VORTEX_CHECK(h.has_rollup_value && h.rollup_value >= 95.0);
    }

    // Upsert geometric update + soft delete
    VORTEX_CHECK(db->vector(1012)
                     .embedding({9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f})
                     .series(10)
                     .timestamp(2200)
                     .tags(kTagAnomaly)
                     .upsert()
                     .ok());
    auto got_v = db->get_vector(1012);
    VORTEX_CHECK(got_v.ok() && approx_eq(got_v.value()[0], 9.0, 1e-2));

    VORTEX_CHECK(db->remove_vector(1012).ok());
    VORTEX_CHECK(db->get_vector(1012).code() == StatusCode::NotFound);

    std::cout << "[PASS] test_vector_and_hybrid_query_builder_with_lsm_and_rollup_joins"
              << std::endl;
}

// ============================================================================
// Test 6: Full Persistence (SSTables + WAL + HNSW + Metadata) & Wire Dispatcher
// ============================================================================
void test_persistence_checkpoint_reopen_wal_and_wire_dispatcher() {
    using namespace vortex;

    ScopedTempDir dir(make_temp_db_dir("persist"));
    constexpr uint64_t kTagEdge = 1ULL << 4;

    // Session 1: write SSTables + compact + save vectors + leave post-checkpoint WAL writes!
    {
        auto db_res = VortexDB::builder()
                          .data_dir(dir.path)
                          .memtable_size(64 * 1024)
                          .block_cache_size(2 * 1024 * 1024)
                          .block_cache_policy(EvictionPolicy::TwoQ)
                          .compaction_strategy(CompactionStrategy::Levelled)
                          .background_compaction(false)
                          .enable_wal(true)
                          .sync_wal_on_commit(true)
                          .flush_on_close(false) // Keep Phase C strictly in WAL to prove replay!
                          .with_vector_index(4, MetricType::L2Distance, VectorPrecision::FP32)
                          .open();
        VORTEX_CHECK(db_res.ok());
        auto db = std::move(db_res.value());

        // Phase A -> Flush to L0 SSTable
        for (uint64_t i = 0; i < 30; ++i) {
            VORTEX_CHECK(db->put_f64(1, 1000 + i * 10, static_cast<double>(i) * 1.5).ok());
        }
        VORTEX_CHECK(db->flush(true).ok());

        // Phase B -> Flush & major compact into deeper SSTable levels
        for (uint64_t i = 30; i < 60; ++i) {
            VORTEX_CHECK(db->put_f64(1, 1000 + i * 10, static_cast<double>(i) * 1.5).ok());
        }
        VORTEX_CHECK(db->compact().ok());

        // Vectors + temporal/series/tag metadata -> Checkpoint to disk
        VORTEX_CHECK(db->vector(501)
                         .embedding({1.0f, 0.0f, 0.0f, 0.0f})
                         .series(1)
                         .timestamp(1000)
                         .tags(kTagEdge)
                         .upsert()
                         .ok());
        VORTEX_CHECK(db->vector(502)
                         .embedding({0.0f, 1.0f, 0.0f, 0.0f})
                         .series(1)
                         .timestamp(1500)
                         .tags(kTagEdge)
                         .upsert()
                         .ok());
        VORTEX_CHECK(db->checkpoint().ok());

        const auto st1 = db->stats();
        VORTEX_CHECK(st1.lsm_total_sstables >= 1);
        VORTEX_CHECK(st1.vector_count == 2);

        // Phase C -> Unflushed commits sitting ONLY in vortex.wal!
        for (uint64_t i = 60; i < 75; ++i) {
            VORTEX_CHECK(db->put_f64(1, 1000 + i * 10, static_cast<double>(i) * 1.5).ok());
        }
        VORTEX_CHECK(db->close().ok());
    }

    // Session 2: Reopen SAME directory without re-specifying vector config (auto-loaded!)
    {
        auto db_res = VortexDB::open(dir.path);
        VORTEX_CHECK(db_res.ok());
        auto db = std::move(db_res.value());
        VORTEX_CHECK(db->has_vector_index());

        // Verify Phase A (SSTable), Phase B (compacted SSTable), AND Phase C (WAL recovery!)
        for (uint64_t i = 0; i < 75; ++i) {
            auto val = db->get_f64(1, 1000 + i * 10);
            VORTEX_CHECK(val.ok());
            VORTEX_CHECK(approx_eq(val.value(), static_cast<double>(i) * 1.5));
        }

        // Verify persisted vector metadata & hybrid search
        auto meta = db->get_vector_metadata(502);
        VORTEX_CHECK(meta.ok());
        VORTEX_CHECK(meta.value().series_id == 1);
        VORTEX_CHECK(meta.value().timestamp == 1500);
        VORTEX_CHECK(meta.value().tag_bits == kTagEdge);

        auto hres = db->hybrid_search({0.0f, 0.98f, 0.0f, 0.0f})
                        .top_k(1)
                        .time_window(1200, 1800)
                        .require_tags(kTagEdge)
                        .execute();
        VORTEX_CHECK(hres.ok() && hres.value().size() == 1);
        VORTEX_CHECK(hres.value()[0].vector_id == 502);

        // Phase D: Write, flush & compact after reopen — verifies zero SSTable filename collision!
        for (uint64_t i = 75; i < 90; ++i) {
            VORTEX_CHECK(db->put_f64(1, 1000 + i * 10, static_cast<double>(i) * 1.5).ok());
        }
        VORTEX_CHECK(db->flush(true).ok());
        VORTEX_CHECK(db->compact().ok());
        VORTEX_CHECK(approx_eq(db->get_f64(1, 1000 + 89 * 10).value(), 89 * 1.5));

        // Verify embedded VwpEngineDispatcher bridge end-to-end
        auto disp_res = db->create_wire_dispatcher();
        VORTEX_CHECK(disp_res.ok());
        auto& router = disp_res.value()->router();

        std::vector<uint8_t> req_payload;
        encode_payload(VwpGetRequest{1, 1000 + 89 * 10, (std::numeric_limits<uint64_t>::max)(), 0},
                       req_payload);
        std::vector<uint8_t> req_wire;
        VORTEX_CHECK(encode_vwp_frame(VwpMessageType::Request, VwpOpcode::Get, 42,
                                      StatusCode::OK, req_payload, req_wire)
                         .ok());

        VwpStreamDecoder srv_dec;
        std::vector<uint8_t> resp_wire;
        size_t handled = 0;
        VORTEX_CHECK(router.process_stream_chunk(srv_dec, req_wire, resp_wire, 1, &handled).ok());
        VORTEX_CHECK(handled == 1);

        VwpStreamDecoder cli_dec;
        VORTEX_CHECK(cli_dec.append(resp_wire).ok());
        VwpDecodedFrame rf;
        VORTEX_CHECK(cli_dec.next_frame(rf).ok());
        VORTEX_CHECK(rf.header.status_code == StatusCode::OK);
        VwpGetResponse gresp;
        VORTEX_CHECK(decode_payload(rf.payload, gresp).ok());
        VORTEX_CHECK(gresp.found);
        double wire_val = 0.0;
        VORTEX_CHECK(decode_float64_le(gresp.value, wire_val));
        VORTEX_CHECK(approx_eq(wire_val, 89 * 1.5));

        VORTEX_CHECK(db->close().ok());
    }

    std::cout << "[PASS] test_persistence_checkpoint_reopen_wal_and_wire_dispatcher" << std::endl;
}

// ============================================================================
// Test 7: Concurrent Multi-Threaded Embedded Workload Stress
// ============================================================================
void test_concurrent_embedded_workload_stress() {
    using namespace vortex;

    auto db_res = VortexDB::builder()
                      .in_memory(true)
                      .with_vector_index(4, MetricType::L2Distance, VectorPrecision::FP32)
                      .open();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    // Seed initial vectors
    for (uint64_t i = 0; i < 20; ++i) {
        VORTEX_CHECK(db->vector(i + 1)
                         .embedding({static_cast<float>(i), 1.0f, 0.0f, 0.0f})
                         .series(1)
                         .timestamp(100 + i)
                         .upsert()
                         .ok());
    }

    std::atomic<bool> stop_readers{false};
    std::atomic<uint64_t> total_reads{0};
    std::atomic<uint64_t> total_hybrid_reads{0};

    std::vector<std::thread> writers;
    for (uint64_t w = 0; w < 4; ++w) {
        writers.emplace_back([&, w]() {
            const uint64_t sid = 100 + w;
            for (uint64_t i = 0; i < 60; ++i) {
                VORTEX_CHECK(db->put_f64(sid, 1000 + i * 10, static_cast<double>(i)).ok());
            }
            auto b = db->write_batch();
            for (uint64_t i = 60; i < 80; ++i) {
                b.put_f64(sid, 1000 + i * 10, static_cast<double>(i));
            }
            VORTEX_CHECK(b.commit().ok());
        });
    }

    std::thread vec_writer([&]() {
        for (uint64_t i = 20; i < 50; ++i) {
            VORTEX_CHECK(db->vector(i + 1)
                             .embedding({static_cast<float>(i), 1.0f, 0.0f, 0.0f})
                             .series(1)
                             .timestamp(100 + i)
                             .upsert()
                             .ok());
        }
    });

    std::vector<std::thread> readers;
    for (int r = 0; r < 2; ++r) {
        readers.emplace_back([&]() {
            while (!stop_readers.load(std::memory_order_acquire)) {
                auto sc = db->scan().series(100).between(1000, 2000).execute();
                VORTEX_CHECK(sc.ok());
                total_reads.fetch_add(1, std::memory_order_relaxed);

                auto hs = db->hybrid_search({5.0f, 1.0f, 0.0f, 0.0f}).top_k(3).execute();
                VORTEX_CHECK(hs.ok());
                total_hybrid_reads.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (auto& t : writers) t.join();
    vec_writer.join();
    stop_readers.store(true, std::memory_order_release);
    for (auto& t : readers) t.join();

    // Verify every written series has all 80 datapoints
    for (uint64_t w = 0; w < 4; ++w) {
        auto sc = db->scan().series(100 + w).between(0, 10000).execute();
        VORTEX_CHECK(sc.ok());
        VORTEX_CHECK(sc.value().size() == 80);
    }

    const auto st = db->stats();
    VORTEX_CHECK(st.vector_count == 50);
    VORTEX_CHECK(st.published_sequence >= 4 * 61);
    VORTEX_CHECK(total_reads.load() > 0 && total_hybrid_reads.load() > 0);

    std::cout << "[PASS] test_concurrent_embedded_workload_stress"
              << " (seq=" << st.published_sequence
              << ", vectors=" << st.vector_count
              << ", hybrid_reads=" << total_hybrid_reads.load() << ")" << std::endl;
}

} // namespace

int main() {
    std::cout << "=== VortexDB Day 24: Embedded C++20 Fluent Client Test Suite ===" << std::endl;

    test_fluent_builder_lifecycle_crud_and_monadic_result();
    test_write_batch_scan_builder_and_gorilla_telemetry();
    test_rollup_builder_tumbling_sliding_and_gorilla_stream();
    test_acid_mvcc_transactions_savepoints_snapshots_and_retries();
    test_vector_and_hybrid_query_builder_with_lsm_and_rollup_joins();
    test_persistence_checkpoint_reopen_wal_and_wire_dispatcher();
    test_concurrent_embedded_workload_stress();

    std::cout << "=== All 7 Day 24 Embedded C++20 Fluent Client Tests PASSED ===" << std::endl;
    return 0;
}
