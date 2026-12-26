#include "vortexdb.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define C_CHECK(cond)                                                                    \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            fprintf(stderr, "[FAIL] %s:%d assertion failed: %s (last_err='%s')\n",       \
                    __FILE__, __LINE__, #cond, vortex_last_error_message());             \
            abort();                                                                     \
        }                                                                                \
    } while (0)

static int approx_eq(double a, double b, double tol) {
    return fabs(a - b) <= tol;
}

static void make_temp_path(char* out, size_t cap, const char* tag) {
    const unsigned long clk = (unsigned long)clock();
    const unsigned long ts = (unsigned long)time(NULL);
    const unsigned long salt = (unsigned long)((uintptr_t)out & 0xFFFFu);
#ifdef _MSC_VER
    char* tmp_env = NULL;
    size_t len = 0;
    if (_dupenv_s(&tmp_env, &len, "TEMP") == 0 && tmp_env != NULL && tmp_env[0] != '\0') {
        snprintf(out, cap, "%s\\vortex_c_api_%s_%lu_%lu_%lu", tmp_env, tag, ts, clk, salt);
        free(tmp_env);
        return;
    }
    if (tmp_env != NULL) {
        free(tmp_env);
    }
    snprintf(out, cap, "vortex_c_api_%s_%lu_%lu_%lu", tag, ts, clk, salt);
#else
    const char* tmp_env = getenv("TMPDIR");
    if (tmp_env == NULL || tmp_env[0] == '\0') {
        tmp_env = "/tmp";
    }
    snprintf(out, cap, "%s/vortex_c_api_%s_%lu_%lu_%lu", tmp_env, tag, ts, clk, salt);
#endif
}

/* ============================================================================
 * Test 1: C ABI Version, Struct-Size Guards & Thread-Local Diagnostics
 * ============================================================================ */
static void test_c_version_abi_and_error_diagnostics(void) {
    int32_t major = -1;
    int32_t minor = -1;
    int32_t patch = -1;
    vortex_db_t* db = NULL;
    vortex_options_t bad_opts;
    vortex_status_t st;

    C_CHECK(vortex_abi_version() == VORTEX_C_ABI_VERSION);
    C_CHECK(strcmp(vortex_version_string(), "0.27.0") == 0);
    vortex_version_numbers(&major, &minor, &patch);
    C_CHECK(major == 0 && minor == 27 && patch == 0);
    C_CHECK(strcmp(vortex_status_name(VORTEX_OK), "OK") == 0);
    C_CHECK(strcmp(vortex_status_name(VORTEX_ERR_CONFLICT), "Conflict") == 0);

    /* Uninitialized / mismatched struct_size must fail gracefully without crashing */
    memset(&bad_opts, 0, sizeof(bad_opts));
    bad_opts.struct_size = 4u;
    st = vortex_open(&bad_opts, &db);
    C_CHECK(st == VORTEX_ERR_INVALID_ARGUMENT);
    C_CHECK(db == NULL);
    C_CHECK(strlen(vortex_last_error_message()) > 0);

    vortex_clear_last_error();
    C_CHECK(vortex_last_error_message()[0] == '\0');

    /* Null pointer safety across close/free/destroy */
    C_CHECK(vortex_close(NULL) == VORTEX_OK);
    vortex_bytes_free(NULL);
    vortex_string_free(NULL);
    vortex_rollup_result_free(NULL);
    vortex_hybrid_result_free(NULL);
    vortex_write_batch_destroy(NULL);
    vortex_scan_iter_destroy(NULL);
    vortex_txn_destroy(NULL);
    vortex_snapshot_destroy(NULL);

    printf("[PASS] test_c_version_abi_and_error_diagnostics\n");
}

/* ============================================================================
 * Test 2: Pure C CRUD, Binary Payloads, Write Batches & Telemetry Ingest
 * ============================================================================ */
static void test_c_crud_binary_payloads_and_write_batches(void) {
    vortex_options_t opts;
    vortex_db_t* db = NULL;
    uint64_t seq1 = 0;
    uint64_t seq2 = 0;
    uint64_t batch_seq = 0;
    vortex_bytes_t val;
    double fval = 0.0;
    vortex_bool_t exists = 0;
    const uint8_t bin_payload[7] = {'v', 't', 'x', 0x00, 'b', 'i', 'n'};
    vortex_write_batch_t* batch = NULL;
    vortex_datapoint_t pts[4];
    size_t i;

    vortex_options_default(&opts);
    opts.in_memory = 1;
    C_CHECK(vortex_open(&opts, &db) == VORTEX_OK);
    C_CHECK(db != NULL);

    /* Binary payload containing embedded NUL byte */
    C_CHECK(vortex_put(db, 10, 1000, bin_payload, sizeof(bin_payload), 0, &seq1) == VORTEX_OK);
    C_CHECK(seq1 >= 1);

    memset(&val, 0, sizeof(val));
    C_CHECK(vortex_get(db, 10, 1000, &val) == VORTEX_OK);
    C_CHECK(val.length == sizeof(bin_payload));
    C_CHECK(memcmp(val.data, bin_payload, sizeof(bin_payload)) == 0);
    C_CHECK(val.data[val.length] == 0);
    vortex_bytes_free(&val);
    C_CHECK(val.data == NULL && val.length == 0);

    /* Float64LE put/get/exists/delete */
    C_CHECK(vortex_put_f64(db, 10, 2000, 98.625, 0, &seq2) == VORTEX_OK);
    C_CHECK(seq2 > seq1);
    C_CHECK(vortex_get_f64(db, 10, 2000, &fval) == VORTEX_OK);
    C_CHECK(approx_eq(fval, 98.625, 1e-9));

    C_CHECK(vortex_exists(db, 10, 2000, &exists) == VORTEX_OK);
    C_CHECK(exists == 1);
    C_CHECK(vortex_delete(db, 10, 2000, 0, NULL) == VORTEX_OK);
    C_CHECK(vortex_exists(db, 10, 2000, &exists) == VORTEX_OK);
    C_CHECK(exists == 0);
    C_CHECK(vortex_get(db, 10, 2000, &val) == VORTEX_ERR_NOT_FOUND);

    /* Atomic write batch */
    batch = vortex_write_batch_create();
    C_CHECK(batch != NULL);
    C_CHECK(vortex_write_batch_put(batch, 20, 100, (const uint8_t*)"one", 3) == VORTEX_OK);
    C_CHECK(vortex_write_batch_put(batch, 20, 200, (const uint8_t*)"two", 3) == VORTEX_OK);
    C_CHECK(vortex_write_batch_put_f64(batch, 20, 300, 3.5) == VORTEX_OK);
    C_CHECK(vortex_write_batch_delete(batch, 20, 100) == VORTEX_OK);
    C_CHECK(vortex_write_batch_count(batch) == 4);
    C_CHECK(vortex_write_batch_commit(db, batch, 0, &batch_seq) == VORTEX_OK);
    C_CHECK(batch_seq > seq2);
    C_CHECK(vortex_write_batch_count(batch) == 0);
    vortex_write_batch_destroy(batch);

    C_CHECK(vortex_get(db, 20, 100, &val) == VORTEX_ERR_NOT_FOUND);
    C_CHECK(vortex_get(db, 20, 200, &val) == VORTEX_OK);
    C_CHECK(strcmp((const char*)val.data, "two") == 0);
    vortex_bytes_free(&val);
    C_CHECK(vortex_get_f64(db, 20, 300, &fval) == VORTEX_OK);
    C_CHECK(approx_eq(fval, 3.5, 1e-9));

    /* Bulk telemetry points ingest */
    for (i = 0; i < 4; ++i) {
        pts[i].timestamp = (uint64_t)(1000 + i * 100);
        pts[i].value = (double)(10 + i * 5);
    }
    C_CHECK(vortex_ingest_points(db, 30, pts, 4, 0, NULL) == VORTEX_OK);
    C_CHECK(vortex_get_f64(db, 30, 1300, &fval) == VORTEX_OK);
    C_CHECK(approx_eq(fval, 25.0, 1e-9));

    C_CHECK(vortex_close(db) == VORTEX_OK);
    printf("[PASS] test_c_crud_binary_payloads_and_write_batches\n");
}

/* ============================================================================
 * Test 3: Streaming Scan Cursors & Time-Series Rollup Analytics
 * ============================================================================ */
static void test_c_scan_cursor_and_rollup_analytics(void) {
    vortex_options_t opts;
    vortex_db_t* db = NULL;
    vortex_datapoint_t pts[10];
    vortex_scan_options_t scan_opts;
    vortex_scan_iter_t* iter = NULL;
    vortex_scan_entry_view_t view;
    vortex_rollup_options_t ropts;
    vortex_rollup_result_t rres;
    const uint64_t sec = 1000000000ULL;
    size_t i;
    size_t count = 0;
    const uint64_t multi_ids[2] = {50, 51};

    vortex_options_default(&opts);
    opts.in_memory = 1;
    C_CHECK(vortex_open(&opts, &db) == VORTEX_OK);

    for (i = 0; i < 10; ++i) {
        pts[i].timestamp = (uint64_t)i * sec;
        pts[i].value = (double)(20 + i * 4);
    }
    C_CHECK(vortex_ingest_points(db, 50, pts, 10, 0, NULL) == VORTEX_OK);
    C_CHECK(vortex_ingest_points(db, 51, pts, 10, 0, NULL) == VORTEX_OK);

    /* Paginated streaming cursor with offset=2, limit=3 */
    vortex_scan_options_default(&scan_opts);
    scan_opts.offset = 2;
    scan_opts.limit = 3;
    C_CHECK(vortex_scan_series_open(db, 50, 0, 10 * sec, &scan_opts, &iter) == VORTEX_OK);
    C_CHECK(iter != NULL);

    while (vortex_scan_iter_valid(iter)) {
        C_CHECK(vortex_scan_iter_entry(iter, &view) == VORTEX_OK);
        C_CHECK(view.series_id == 50);
        C_CHECK(view.timestamp == (uint64_t)(2 + count) * sec);
        C_CHECK(view.value_length == 8);
        C_CHECK(view.is_tombstone == 0);
        ++count;
        vortex_scan_iter_next(iter);
    }
    C_CHECK(vortex_scan_iter_status(iter) == VORTEX_OK);
    C_CHECK(count == 3);
    vortex_scan_iter_destroy(iter);

    /* Tumbling rollup (5s windows => 2 buckets) */
    vortex_rollup_options_default(&ropts);
    ropts.window_size = 5 * sec;
    ropts.rate_unit_ns = (double)sec;
    memset(&rres, 0, sizeof(rres));
    C_CHECK(vortex_rollup_series(db, 50, 0, 10 * sec, &ropts, &rres) == VORTEX_OK);
    C_CHECK(rres.count == 2);
    C_CHECK(rres.buckets[0].count == 5);
    C_CHECK(approx_eq(rres.buckets[0].avg, 28.0, 1e-6));
    C_CHECK(rres.buckets[0].has_rate == 1);
    C_CHECK(approx_eq(rres.buckets[0].rate, 4.0, 1e-6));
    vortex_rollup_result_free(&rres);

    /* Multi-series rollup */
    C_CHECK(vortex_rollup_multi_series(db, multi_ids, 2, 0, 10 * sec, &ropts, &rres) == VORTEX_OK);
    C_CHECK(rres.count == 4);
    vortex_rollup_result_free(&rres);

    C_CHECK(vortex_close(db) == VORTEX_OK);
    printf("[PASS] test_c_scan_cursor_and_rollup_analytics\n");
}

/* ============================================================================
 * Test 4: ACID MVCC Transactions, Savepoints, Conflicts & Snapshots
 * ============================================================================ */
static void test_c_acid_mvcc_transactions_savepoints_and_snapshots(void) {
    vortex_options_t opts;
    vortex_db_t* db = NULL;
    vortex_txn_options_t topts;
    vortex_txn_t* tx1 = NULL;
    vortex_txn_t* tx2 = NULL;
    vortex_snapshot_t* snap = NULL;
    vortex_bytes_t val;
    double fval = 0.0;
    uint64_t cseq = 0;

    vortex_options_default(&opts);
    opts.in_memory = 1;
    C_CHECK(vortex_open(&opts, &db) == VORTEX_OK);
    C_CHECK(vortex_put_f64(db, 7, 1, 100.0, 0, NULL) == VORTEX_OK);

    /* Acquire standalone MVCC snapshot before transaction */
    C_CHECK(vortex_snapshot_acquire(db, &snap) == VORTEX_OK);
    C_CHECK(vortex_snapshot_sequence(snap) == vortex_published_sequence(db));

    /* Savepoints + RYOW */
    vortex_txn_options_default(&topts);
    topts.isolation = VORTEX_ISOLATION_SNAPSHOT;
    C_CHECK(vortex_txn_begin(db, &topts, &tx1) == VORTEX_OK);
    C_CHECK(vortex_txn_id(tx1) > 0);
    C_CHECK(vortex_txn_put_f64(tx1, 7, 1, 250.0) == VORTEX_OK);
    C_CHECK(vortex_txn_savepoint(tx1, "before_bad") == VORTEX_OK);
    C_CHECK(vortex_txn_put_f64(tx1, 7, 1, 999.0) == VORTEX_OK);
    C_CHECK(vortex_txn_get_f64(tx1, 7, 1, &fval) == VORTEX_OK);
    C_CHECK(approx_eq(fval, 999.0, 1e-9));
    C_CHECK(vortex_txn_rollback_to_savepoint(tx1, "before_bad") == VORTEX_OK);
    C_CHECK(vortex_txn_get_f64(tx1, 7, 1, &fval) == VORTEX_OK);
    C_CHECK(approx_eq(fval, 250.0, 1e-9));
    C_CHECK(vortex_txn_release_savepoint(tx1, "before_bad") == VORTEX_OK);

    /* Concurrent Snapshot Isolation write-write conflict */
    C_CHECK(vortex_txn_begin(db, &topts, &tx2) == VORTEX_OK);
    C_CHECK(vortex_txn_put_f64(tx2, 7, 1, 300.0) == VORTEX_OK);

    C_CHECK(vortex_txn_commit(tx1, &cseq) == VORTEX_OK);
    C_CHECK(cseq > vortex_snapshot_sequence(snap));
    C_CHECK(vortex_txn_commit(tx2, NULL) == VORTEX_ERR_CONFLICT);

    vortex_txn_destroy(tx1);
    vortex_txn_destroy(tx2);

    /* Snapshot still sees 100.0, latest sees 250.0 */
    C_CHECK(vortex_snapshot_get_f64(snap, 7, 1, &fval) == VORTEX_OK);
    C_CHECK(approx_eq(fval, 100.0, 1e-9));
    C_CHECK(vortex_get_f64(db, 7, 1, &fval) == VORTEX_OK);
    C_CHECK(approx_eq(fval, 250.0, 1e-9));

    /* Check snapshot binary get too */
    memset(&val, 0, sizeof(val));
    C_CHECK(vortex_snapshot_get(snap, 7, 1, &val) == VORTEX_OK);
    C_CHECK(val.length == 8);
    vortex_bytes_free(&val);

    vortex_snapshot_destroy(snap);
    C_CHECK(vortex_close(db) == VORTEX_OK);
    printf("[PASS] test_c_acid_mvcc_transactions_savepoints_and_snapshots\n");
}

/* ============================================================================
 * Test 5: Vector Index, Hybrid Search, EXPLAIN, Stats & Persistence Reopen
 * ============================================================================ */
static void test_c_vector_hybrid_search_explain_and_persistence(void) {
    char dir_path[512];
    vortex_options_t opts;
    vortex_db_t* db = NULL;
    const float v1[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float v2[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    const float v3[4] = {0.95f, 0.05f, 0.0f, 0.0f};
    float fetched[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t fetched_dims = 0;
    vortex_hybrid_query_t hq;
    vortex_hybrid_result_t hres;
    char* explain_str = NULL;
    vortex_db_stats_t stats;
    const uint64_t series_filter[1] = {42};
    const uint64_t tag_alert = 1ULL << 3;
    double fval = 0.0;

    make_temp_path(dir_path, sizeof(dir_path), "persist");

    /* Session 1: create persistent DB with HNSW vector index */
    vortex_options_default(&opts);
    opts.data_dir = dir_path;
    opts.in_memory = 0;
    opts.enable_wal = 1;
    opts.sync_wal_on_commit = 1;
    opts.enable_background_compaction = 0;
    opts.enable_vector_index = 1;
    opts.vector_dimensions = 4;
    opts.vector_metric = VORTEX_METRIC_L2;
    opts.vector_precision = VORTEX_PRECISION_FP32;

    C_CHECK(vortex_open(&opts, &db) == VORTEX_OK);

    C_CHECK(vortex_put_f64(db, 42, 1000, 12.0, 1, NULL) == VORTEX_OK);
    C_CHECK(vortex_put_f64(db, 42, 2000, 88.5, 1, NULL) == VORTEX_OK);
    C_CHECK(vortex_put_f64(db, 42, 3000, 95.0, 1, NULL) == VORTEX_OK);

    C_CHECK(vortex_vector_insert(db, 101, 42, 1000, 0, v1, 4) == VORTEX_OK);
    C_CHECK(vortex_vector_upsert(db, 102, 42, 2000, tag_alert, v2, 4) == VORTEX_OK);
    C_CHECK(vortex_vector_upsert(db, 103, 42, 3000, tag_alert, v3, 4) == VORTEX_OK);

    C_CHECK(vortex_vector_get(db, 103, fetched, 4, &fetched_dims) == VORTEX_OK);
    C_CHECK(fetched_dims == 4);
    C_CHECK(approx_eq(fetched[0], 0.95, 1e-5));

    /* EXPLAIN & Hybrid search filtering by time window + tag + LSM metric */
    vortex_hybrid_query_default(&hq);
    hq.query_vector = v1;
    hq.dimensions = 4;
    hq.top_k = 2;
    hq.has_time_window = 1;
    hq.start_ts = 1500;
    hq.end_ts = 3500;
    hq.series_ids = series_filter;
    hq.series_id_count = 1;
    hq.required_tag_mask = tag_alert;
    hq.enable_metric_filter = 1;
    hq.has_min_metric = 1;
    hq.min_metric_value = 90.0;

    C_CHECK(vortex_hybrid_explain(db, &hq, &explain_str) == VORTEX_OK);
    C_CHECK(explain_str != NULL && strlen(explain_str) > 0);
    vortex_string_free(explain_str);

    memset(&hres, 0, sizeof(hres));
    C_CHECK(vortex_hybrid_search(db, &hq, &hres) == VORTEX_OK);
    C_CHECK(hres.count == 1);
    C_CHECK(hres.hits[0].vector_id == 103);
    C_CHECK(hres.hits[0].has_metric_value == 1);
    C_CHECK(approx_eq(hres.hits[0].metric_value, 95.0, 1e-6));
    vortex_hybrid_result_free(&hres);

    /* Stats snapshot */
    memset(&stats, 0, sizeof(stats));
    C_CHECK(vortex_get_stats(db, &stats) == VORTEX_OK);
    C_CHECK(stats.is_open == 1);
    C_CHECK(stats.vector_index_enabled == 1);
    C_CHECK(stats.vector_count == 3);
    C_CHECK(stats.vector_dimensions == 4);
    C_CHECK(stats.hybrid_queries >= 1);

    C_CHECK(vortex_checkpoint(db) == VORTEX_OK);
    C_CHECK(vortex_close(db) == VORTEX_OK);
    db = NULL;

    /* Session 2: reopen from disk and verify LSM + vector + metadata persistence */
    vortex_options_default(&opts);
    opts.data_dir = dir_path;
    opts.in_memory = 0;
    opts.enable_background_compaction = 0;
    C_CHECK(vortex_open(&opts, &db) == VORTEX_OK);

    C_CHECK(vortex_get_f64(db, 42, 3000, &fval) == VORTEX_OK);
    C_CHECK(approx_eq(fval, 95.0, 1e-6));

    memset(&hres, 0, sizeof(hres));
    C_CHECK(vortex_hybrid_search(db, &hq, &hres) == VORTEX_OK);
    C_CHECK(hres.count == 1);
    C_CHECK(hres.hits[0].vector_id == 103);
    vortex_hybrid_result_free(&hres);

    C_CHECK(vortex_vector_delete(db, 103) == VORTEX_OK);
    C_CHECK(vortex_vector_get(db, 103, fetched, 4, &fetched_dims) == VORTEX_ERR_NOT_FOUND);

    C_CHECK(vortex_close(db) == VORTEX_OK);
    printf("[PASS] test_c_vector_hybrid_search_explain_and_persistence\n");
}

int main(void) {
    printf("=== VortexDB Day 24: Stable C11 ABI Test Suite ===\n");

    test_c_version_abi_and_error_diagnostics();
    test_c_crud_binary_payloads_and_write_batches();
    test_c_scan_cursor_and_rollup_analytics();
    test_c_acid_mvcc_transactions_savepoints_and_snapshots();
    test_c_vector_hybrid_search_explain_and_persistence();

    printf("=== All 5 Day 24 Stable C11 ABI Tests PASSED ===\n");
    return 0;
}
