#include "vortex/vortex.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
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

bool approx_eq(double a, double b, double tol = 1e-5) {
    return std::abs(a - b) <= tol;
}

std::filesystem::path make_temp_file(const std::string& name) {
    static std::atomic<uint64_t> seq{1};
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() /
           ("vortex_d26_" + std::to_string(now % 100000000LL) + "_" +
            std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + "_" + name);
}

struct ScopedTempFile {
    std::filesystem::path path;
    explicit ScopedTempFile(std::filesystem::path p) : path(std::move(p)) {}
    ~ScopedTempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::string make_unique_ipc_endpoint(const std::string& tag) {
    static std::atomic<uint64_t> seq{1};
    const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    const uint64_t now_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
#if defined(_WIN32)
    return "vortexdb_d26_" + tag + "_" + std::to_string(now_us % 100000000ULL) + "_" +
           std::to_string(id);
#else
    return "/tmp/vtx26_" + tag + "_" + std::to_string(now_us % 10000000ULL) + "_" +
           std::to_string(id) + ".sock";
#endif
}

// ============================================================================
// Test 1: Command Lexer & Multi-Format Tabular Renderer (Table/Compact/CSV/JSON)
// ============================================================================
void test_tokenizer_and_table_formatters() {
    using namespace vortex;

    std::vector<std::string> toks;
    VORTEX_CHECK(tokenize_cli_line(
                     R"(VECTOR PUT 42 [1.0, 2.5, -3.25] SERIES 7 "hello \"world\"" 'single'; # comment)",
                     toks)
                     .ok());
    VORTEX_CHECK(toks.size() == 8);
    VORTEX_CHECK(toks[0] == "VECTOR");
    VORTEX_CHECK(toks[1] == "PUT");
    VORTEX_CHECK(toks[2] == "42");
    VORTEX_CHECK(toks[3] == "[1.0, 2.5, -3.25]");
    VORTEX_CHECK(toks[4] == "SERIES");
    VORTEX_CHECK(toks[5] == "7");
    VORTEX_CHECK(toks[6] == "hello \"world\"");
    VORTEX_CHECK(toks[7] == "single");

    // SQL-style `--` comments and unterminated literals
    VORTEX_CHECK(tokenize_cli_line("PING 99 -- trailing sql comment", toks).ok());
    VORTEX_CHECK(toks.size() == 2 && toks[0] == "PING" && toks[1] == "99");

    VORTEX_CHECK(tokenize_cli_line("PUT 1 2 \"unterminated", toks).code() ==
                 StatusCode::InvalidArgument);
    VORTEX_CHECK(tokenize_cli_line("VECTOR PUT 1 [1.0, 2.0", toks).code() ==
                 StatusCode::InvalidArgument);

    // TableFormatter across all 4 formats
    TableFormatter tf({"id", "name", "note"},
                      {ColumnAlign::Right, ColumnAlign::Left, ColumnAlign::Left});
    tf.set_max_column_width(24);
    tf.add_row({"1", "sensor_alpha", "ok"});
    tf.add_row({"42", "edge, \"quoted\"", "line1\nline2"});

    const std::string tbl = tf.render(CliOutputFormat::Table);
    VORTEX_CHECK(tbl.find("+----+") != std::string::npos);
    VORTEX_CHECK(tbl.find("| id |") != std::string::npos);
    VORTEX_CHECK(tbl.find("sensor_alpha") != std::string::npos);

    const std::string compact = tf.render(CliOutputFormat::Compact);
    VORTEX_CHECK(compact.find("sensor_alpha") != std::string::npos);
    VORTEX_CHECK(compact.find("+----+") == std::string::npos);

    const std::string csv = tf.render(CliOutputFormat::Csv);
    VORTEX_CHECK(csv.find("id,name,note\n") == 0);
    VORTEX_CHECK(csv.find("\"edge, \"\"quoted\"\"\"") != std::string::npos);

    const std::string json = tf.render(CliOutputFormat::Json);
    VORTEX_CHECK(json.front() == '[');
    VORTEX_CHECK(json.find("\"name\": \"edge, \\\"quoted\\\"\"") != std::string::npos);
    VORTEX_CHECK(json.find("line1\\nline2") != std::string::npos);

    std::cout << "  [PASS] test_tokenizer_and_table_formatters\n";
}

// ============================================================================
// Test 2: Embedded REPL CRUD, Scan Pagination, Rollups, Stats, Watch & Scripts
// ============================================================================
void test_embedded_repl_crud_scan_rollup_and_stats() {
    using namespace vortex;

    CliConfig cfg{};
    cfg.show_timing = true;
    cfg.ansi_colors = false;
    CliReplEngine cli(cfg);
    VORTEX_CHECK(cli.open_in_memory().ok());
    VORTEX_CHECK(cli.session_mode() == CliSessionMode::EmbeddedMemory);
    VORTEX_CHECK(cli.prompt() == "vortex[mem]> ");

    // HELP & PING
    auto help_res = cli.execute_line("HELP");
    VORTEX_CHECK(help_res.status.ok() && help_res.output.find("INGEST") != std::string::npos);
    auto ping_res = cli.execute_line("PING 777");
    VORTEX_CHECK(ping_res.status.ok() && ping_res.output.find("PONG") != std::string::npos);

    // PUT / GET / DEL
    VORTEX_CHECK(cli.execute_line("PUT 10 1000 \"hello vortex\"").status.ok());
    auto g1 = cli.execute_line("GET 10 1000");
    VORTEX_CHECK(g1.status.ok() && g1.output.find("hello vortex") != std::string::npos);
    auto g1_hex = cli.execute_line("GET 10 1000 AS hex");
    VORTEX_CHECK(g1_hex.status.ok() && g1_hex.output.find("0x68656c6c6f") != std::string::npos);

    VORTEX_CHECK(cli.execute_line("DEL 10 1000").status.ok());
    auto g_miss = cli.execute_line("GET 10 1000");
    VORTEX_CHECK(g_miss.status.code() == StatusCode::NotFound);

    // PUT_F64 + SCAN pagination + JSON/CSV output switching + ROLLUP
    for (int i = 0; i < 20; ++i) {
        const std::string cmd = "PUT_F64 50 " + std::to_string(10000 + i * 100) + " " +
                                std::to_string(10.0 + static_cast<double>(i % 10));
        VORTEX_CHECK(cli.execute_line(cmd).status.ok());
    }

    auto scan_page = cli.execute_line("SCAN SERIES 50 FROM 10000 TO 12000 OFFSET 2 LIMIT 5 AS f64");
    VORTEX_CHECK(scan_page.status.ok());
    VORTEX_CHECK(scan_page.output.find("10200") != std::string::npos);
    VORTEX_CHECK(scan_page.output.find("5 row(s)") != std::string::npos);
    VORTEX_CHECK(scan_page.output.find("more available") != std::string::npos);

    // Tumbling rollup in Table + JSON formats
    auto rollup_tbl = cli.execute_line("ROLLUP 50 FROM 10000 TO 12000 WINDOW 1000");
    VORTEX_CHECK(rollup_tbl.status.ok());
    VORTEX_CHECK(rollup_tbl.output.find("145") != std::string::npos);
    VORTEX_CHECK(rollup_tbl.output.find("14.5") != std::string::npos);
    VORTEX_CHECK(rollup_tbl.output.find("2 bucket(s)") != std::string::npos);

    VORTEX_CHECK(cli.execute_line("FORMAT json").status.ok());
    auto rollup_json = cli.execute_line("ROLLUP 50 FROM 10000 TO 12000 WINDOW 1000 SLIDE 500");
    VORTEX_CHECK(rollup_json.status.ok());
    VORTEX_CHECK(rollup_json.output.front() == '[');
    VORTEX_CHECK(rollup_json.output.find("\"window_start\"") != std::string::npos);

    VORTEX_CHECK(cli.execute_line("FORMAT table").status.ok());

    // Real-time STATS & WATCH STATS
    auto stats_res = cli.execute_line("STATS");
    VORTEX_CHECK(stats_res.status.ok());
    VORTEX_CHECK(stats_res.output.find("published_sequence") != std::string::npos);
    VORTEX_CHECK(stats_res.output.find("block_cache_hit_rate") != std::string::npos);

    auto watch_res = cli.execute_line("WATCH STATS 1 2");
    VORTEX_CHECK(watch_res.status.ok());
    VORTEX_CHECK(watch_res.output.find("[Snapshot 1/2]") != std::string::npos);
    VORTEX_CHECK(watch_res.output.find("[Snapshot 2/2]") != std::string::npos);

    // SOURCE script execution & piped run_loop
    ScopedTempFile script(make_temp_file("commands.vql"));
    {
        std::ofstream sf(script.path);
        sf << "# VortexDB script test\n"
           << "PUT 77 1 script_val_1\n"
           << "PUT 77 2 script_val_2\n"
           << "GET 77 2\n";
    }
    auto src_res = cli.execute_line("SOURCE \"" + script.path.generic_string() + "\"");
    VORTEX_CHECK(src_res.status.ok());
    VORTEX_CHECK(src_res.output.find("script_val_2") != std::string::npos);

    std::istringstream piped_in("PUT 88 1 piped_ok\nGET 88 1\nHISTORY 3\nQUIT\n");
    std::ostringstream piped_out;
    std::ostringstream piped_err;
    const int rc = cli.run_loop(piped_in, piped_out, piped_err, false);
    VORTEX_CHECK(rc == 0);
    VORTEX_CHECK(piped_err.str().empty());
    VORTEX_CHECK(piped_out.str().find("piped_ok") != std::string::npos);

    std::cout << "  [PASS] test_embedded_repl_crud_scan_rollup_and_stats\n";
}

// ============================================================================
// Test 3: Interactive ACID MVCC Transactions, RYOW, Savepoints & Rollback
// ============================================================================
void test_embedded_repl_acid_mvcc_transactions_and_savepoints() {
    using namespace vortex;

    CliReplEngine cli;
    VORTEX_CHECK(cli.open_in_memory().ok());

    VORTEX_CHECK(!cli.in_transaction());
    auto beg = cli.execute_line("BEGIN SNAPSHOT OPTIMISTIC");
    VORTEX_CHECK(beg.status.ok());
    VORTEX_CHECK(cli.in_transaction());
    VORTEX_CHECK(cli.prompt().find("(txn#") != std::string::npos);

    VORTEX_CHECK(cli.execute_line("PUT 200 10 kept_before_sp").status.ok());
    VORTEX_CHECK(cli.execute_line("SAVEPOINT sp1").status.ok());
    VORTEX_CHECK(cli.execute_line("PUT 200 20 rolled_back_after_sp").status.ok());

    // RYOW sees uncommitted key
    auto ryow = cli.execute_line("GET 200 20");
    VORTEX_CHECK(ryow.status.ok() && ryow.output.find("rolled_back_after_sp") != std::string::npos);

    // Partial rollback to savepoint removes key 20 while preserving key 10
    VORTEX_CHECK(cli.execute_line("ROLLBACK TO sp1").status.ok());
    VORTEX_CHECK(cli.execute_line("GET 200 20").status.code() == StatusCode::NotFound);
    auto kept = cli.execute_line("GET 200 10");
    VORTEX_CHECK(kept.status.ok() && kept.output.find("kept_before_sp") != std::string::npos);

    VORTEX_CHECK(cli.execute_line("COMMIT").status.ok());
    VORTEX_CHECK(!cli.in_transaction());

    // Committed key persists; rolled-back savepoint key does not
    auto after_commit = cli.execute_line("GET 200 10");
    VORTEX_CHECK(after_commit.status.ok() &&
                 after_commit.output.find("kept_before_sp") != std::string::npos);
    VORTEX_CHECK(cli.execute_line("GET 200 20").status.code() == StatusCode::NotFound);

    // Full ROLLBACK test
    VORTEX_CHECK(cli.execute_line("BEGIN SERIALIZABLE").status.ok());
    VORTEX_CHECK(cli.execute_line("PUT 200 30 never_committed").status.ok());
    VORTEX_CHECK(cli.execute_line("ROLLBACK").status.ok());
    VORTEX_CHECK(!cli.in_transaction());
    VORTEX_CHECK(cli.execute_line("GET 200 30").status.code() == StatusCode::NotFound);

    std::cout << "  [PASS] test_embedded_repl_acid_mvcc_transactions_and_savepoints\n";
}

// ============================================================================
// Test 4: Embedded Vector Index & Cost-Based Hybrid Query + EXPLAIN
// ============================================================================
void test_embedded_repl_vector_and_hybrid_explain_search() {
    using namespace vortex;

    CliReplEngine cli;
    VORTEX_CHECK(cli.open_in_memory().ok());

    VORTEX_CHECK(cli.execute_line("VECTOR INIT 4 l2 fp32").status.ok());
    VORTEX_CHECK(
        cli.execute_line(
               "VECTOR PUT 101001 [1.0, 0.0, 0.0, 0.0] SERIES 5 TS 1000 TAGS 1 METRIC 95.5")
            .status.ok());
    VORTEX_CHECK(
        cli.execute_line(
               "VECTOR PUT 102002 [0.9, 0.1, 0.0, 0.0] SERIES 5 TS 2000 TAGS 1 METRIC 20.0")
            .status.ok());
    VORTEX_CHECK(
        cli.execute_line(
               "VECTOR PUT 103003 [0.0, 1.0, 0.0, 0.0] SERIES 5 TS 3000 TAGS 2 METRIC 99.0")
            .status.ok());

    auto vg = cli.execute_line("VECTOR GET 101001");
    VORTEX_CHECK(vg.status.ok() && vg.output.find("101001") != std::string::npos);

    // Hybrid search filtering by temporal window + tag bitmask + LSM correlated metric + EXPLAIN
    auto vs = cli.execute_line(
        "VECTOR SEARCH [1.0, 0.0, 0.0, 0.0] TOP 3 FROM 500 TO 2500 SERIES 5 TAGS 1 METRIC_MIN 80.0 EXPLAIN");
    VORTEX_CHECK(vs.status.ok());
    VORTEX_CHECK(vs.output.find("101001") != std::string::npos);
    VORTEX_CHECK(vs.output.find("95.5") != std::string::npos);
    VORTEX_CHECK(vs.output.find("102002") == std::string::npos); // filtered out by METRIC_MIN 80.0
    VORTEX_CHECK(vs.output.find("103003") == std::string::npos); // filtered out by TAGS 1 & window

    VORTEX_CHECK(cli.execute_line("VECTOR DEL 101001").status.ok());
    VORTEX_CHECK(cli.execute_line("VECTOR GET 101001").status.code() == StatusCode::NotFound);

    std::cout << "  [PASS] test_embedded_repl_vector_and_hybrid_explain_search\n";
}

// ============================================================================
// Test 5: Streaming CSV Telemetry File Ingestion (5,000 rows, Quoted, Errors, Vectors)
// ============================================================================
void test_streaming_csv_telemetry_ingest_and_error_recovery() {
    using namespace vortex;

    CliReplEngine cli;
    VORTEX_CHECK(cli.open_in_memory().ok());

    // 1. 5,000-row streaming numeric CSV with CRLF endings + chunked batching (BATCH 500)
    ScopedTempFile csv_file(make_temp_file("telemetry_5k.csv"));
    {
        std::ofstream out(csv_file.path, std::ios::binary);
        out << "series_id,timestamp,value\r\n";
        for (int i = 0; i < 5000; ++i) {
            const int series = (i % 2 == 0) ? 10 : 11;
            const uint64_t ts = 100000ULL + static_cast<uint64_t>(i) * 10ULL;
            const double val = 100.0 + static_cast<double>(i % 50);
            out << series << "," << ts << "," << val << "\r\n";
        }
    }

    int progress_ticks = 0;
    TelemetryIngestOptions iopts{};
    iopts.batch_size = 500;
    auto rep = TelemetryStreamIngestor::ingest_file(
        *cli.embedded_db(),
        csv_file.path,
        iopts,
        [&](const IngestReport&) { ++progress_ticks; });
    VORTEX_CHECK(rep.ok());
    VORTEX_CHECK(rep->detected_format == IngestFileFormat::Csv);
    VORTEX_CHECK(rep->points_ingested == 5000);
    VORTEX_CHECK(rep->parse_errors == 0);
    VORTEX_CHECK(rep->batches_committed >= 10);
    VORTEX_CHECK(progress_ticks >= 5);

    // Verify ingested data via RollupEngine
    auto buckets = cli.embedded_db()->rollup(10).between(100000, 150000).tumbling(10000).execute();
    VORTEX_CHECK(buckets.ok() && buckets->size() == 5);
    VORTEX_CHECK((*buckets)[0].count == 500);

    // 2. CSV with quoted string values, vector column, and intentional corrupt lines
    ScopedTempFile mixed_csv(make_temp_file("mixed_vectors.csv"));
    {
        std::ofstream out(mixed_csv.path);
        out << "series_id,timestamp,value,vector,vector_id,tags\n"
            << "99,1000,42.5,\"[1.0, 0.0, 0.0, 0.0]\",501,1\n"
            << "99,2000,\"status, \"\"ok\"\"\",\"[0.0, 1.0, 0.0, 0.0]\",502,2\n"
            << "BAD_SERIES,3000,12.3,\"[0,0,0,0]\",503,1\n"
            << "99,4000,88.0,\"[0.0, 0.0, 1.0, 0.0]\",504,1\n";
    }

    // Strict mode fails on BAD_SERIES
    auto strict_res = cli.execute_line("INGEST \"" + mixed_csv.path.generic_string() + "\"");
    VORTEX_CHECK(!strict_res.status.ok());

    // SKIP_ERRORS mode skips corrupt row and ingests all valid rows + vectors
    auto skip_res = cli.execute_line("INGEST \"" + mixed_csv.path.generic_string() + "\" SKIP_ERRORS");
    VORTEX_CHECK(skip_res.status.ok());
    VORTEX_CHECK(skip_res.output.find("parse_errors") != std::string::npos);

    auto str_check = cli.embedded_db()->get(99, 2000);
    VORTEX_CHECK(str_check.ok() && str_check.value() == "status, \"ok\"");
    auto vec_check = cli.embedded_db()->get_vector(504);
    VORTEX_CHECK(vec_check.ok() && vec_check->size() == 4 && approx_eq((*vec_check)[2], 1.0));

    // 3. Headerless 2-column TSV (`timestamp\tvalue`) with default SERIES override
    ScopedTempFile tsv_file(make_temp_file("headerless.tsv"));
    {
        std::ofstream out(tsv_file.path);
        out << "5000\t12.5\n"
            << "5100\t22.5\n"
            << "5200\t32.5\n";
    }
    auto tsv_res = cli.execute_line(
        "INGEST \"" + tsv_file.path.generic_string() + "\" FORMAT csv SERIES 333 DELIMITER tab NO_HEADER");
    VORTEX_CHECK(tsv_res.status.ok());
    auto v333 = cli.embedded_db()->get_f64(333, 5100);
    VORTEX_CHECK(v333.ok() && approx_eq(v333.value(), 22.5));

    std::cout << "  [PASS] test_streaming_csv_telemetry_ingest_and_error_recovery (5,000 rows in "
              << static_cast<int>(rep->elapsed_ms) << " ms)\n";
}

// ============================================================================
// Test 6: Streaming JSON Array, Wrapped JSON & NDJSON Telemetry Ingestion
// ============================================================================
void test_streaming_json_and_ndjson_telemetry_ingest() {
    using namespace vortex;

    CliReplEngine cli;
    VORTEX_CHECK(cli.open_in_memory().ok());

    // 1. NDJSON stream with extra unknown metadata fields + vector embeddings
    ScopedTempFile ndjson_file(make_temp_file("telemetry.ndjson"));
    {
        std::ofstream out(ndjson_file.path);
        for (int i = 0; i < 40; ++i) {
            out << "{\"series_id\": 70, \"timestamp\": " << (1000 + i * 100)
                << ", \"value\": " << (10.0 + i)
                << ", \"meta\": {\"host\": \"edge-01\", \"flags\": [1, 2, true, null]}"
                << ", \"vector\": [" << (static_cast<double>(i) * 0.1) << ", 0.5, 0.25, 0.1]"
                << ", \"vector_id\": " << (7000 + i) << ", \"tags\": 4}\n";
        }
        out << "{\"series_id\": 71, \"timestamp\": 9000, \"value\": \"event: \\\"boot\\\"\"}\n";
    }

    auto nd_res = cli.execute_line("INGEST \"" + ndjson_file.path.generic_string() + "\" BATCH 16");
    VORTEX_CHECK(nd_res.status.ok());
    VORTEX_CHECK(nd_res.output.find("ndjson") != std::string::npos);

    auto ev = cli.embedded_db()->get(71, 9000);
    VORTEX_CHECK(ev.ok() && ev.value() == "event: \"boot\"");

    auto vh = cli.execute_line("VECTOR SEARCH [1.5, 0.5, 0.25, 0.1] TOP 1 TAGS 4");
    VORTEX_CHECK(vh.status.ok() && vh.output.find("7015") != std::string::npos);

    // 2. Streaming JSON array `[ {...}, ... ]`
    ScopedTempFile arr_file(make_temp_file("array.json"));
    {
        std::ofstream out(arr_file.path);
        out << "[\n";
        for (int i = 0; i < 25; ++i) {
            out << "  {\"timestamp\": " << (20000 + i * 10) << ", \"value\": " << (5.0 + i) << "}";
            if (i + 1 < 25) out << ",";
            out << "\n";
        }
        out << "]\n";
    }
    auto arr_res = cli.execute_line("INGEST \"" + arr_file.path.generic_string() + "\" SERIES 72 BATCH 10");
    VORTEX_CHECK(arr_res.status.ok());
    auto p72 = cli.embedded_db()->get_f64(72, 20240);
    VORTEX_CHECK(p72.ok() && approx_eq(p72.value(), 29.0));

    // 3. Wrapped JSON document `{"source": ..., "points": [...]}`
    ScopedTempFile wrap_file(make_temp_file("wrapped.json"));
    {
        std::ofstream out(wrap_file.path);
        out << "{\n"
            << "  \"source\": \"robot-arm-03\",\n"
            << "  \"calibration\": [1, 2, 3],\n"
            << "  \"points\": [\n"
            << "    {\"series_id\": 73, \"timestamp\": 100, \"value\": 3.14},\n"
            << "    {\"series_id\": 73, \"timestamp\": 200, \"value\": 6.28}\n"
            << "  ]\n"
            << "}\n";
    }
    auto w_res = cli.execute_line("INGEST \"" + wrap_file.path.generic_string() + "\"");
    VORTEX_CHECK(w_res.status.ok());
    auto p73 = cli.embedded_db()->get_f64(73, 200);
    VORTEX_CHECK(p73.ok() && approx_eq(p73.value(), 6.28));

    std::cout << "  [PASS] test_streaming_json_and_ndjson_telemetry_ingest\n";
}

// ============================================================================
// Test 7: Remote REPL & Streaming CSV/NDJSON Ingest Over Live TCP + IPC Server
// ============================================================================
void test_remote_repl_and_streaming_ingest_over_live_async_server() {
    using namespace vortex;

    auto db_res = VortexDB::builder()
                      .in_memory(true)
                      .with_vector_index(4, MetricType::L2Distance, VectorPrecision::FP32)
                      .open();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    // Seed remote vector for remote hybrid search via CLI
    std::vector<float> vref{1.0f, 2.0f, 3.0f, 4.0f};
    VORTEX_CHECK(db->insert_vector(9001, VectorSpan(vref), 5, 5000, 0x1ULL).ok());

    const std::string ipc_ep = make_unique_ipc_endpoint("cli");
    AsyncServerConfig srv_cfg{};
    srv_cfg.enable_tcp = true;
    srv_cfg.tcp_host = "127.0.0.1";
    srv_cfg.tcp_port = 0;
    srv_cfg.enable_ipc = true;
    srv_cfg.ipc_endpoint = ipc_ep;
    srv_cfg.worker_threads = 2;

    AsyncServer server(*db, srv_cfg);
    VORTEX_CHECK(server.start().ok());
    const uint16_t port = server.bound_tcp_port();

    // 1. Connect CLI remotely over TCP
    CliReplEngine cli;
    auto conn_res = cli.execute_line("CONNECT 127.0.0.1:" + std::to_string(port));
    VORTEX_CHECK(conn_res.status.ok());
    VORTEX_CHECK(cli.session_mode() == CliSessionMode::RemoteTcp);
    VORTEX_CHECK(cli.prompt().find("tcp:") != std::string::npos);

    VORTEX_CHECK(cli.execute_line("PING 12345").status.ok());
    VORTEX_CHECK(cli.execute_line("PUT 100 1000 remote_value_ok").status.ok());
    auto rg = cli.execute_line("GET 100 1000");
    VORTEX_CHECK(rg.status.ok() && rg.output.find("remote_value_ok") != std::string::npos);

    // Remote ACID MVCC transaction via CLI
    VORTEX_CHECK(cli.execute_line("BEGIN SNAPSHOT").status.ok());
    VORTEX_CHECK(cli.in_transaction());
    VORTEX_CHECK(cli.execute_line("PUT 100 2000 remote_txn_val").status.ok());
    VORTEX_CHECK(cli.execute_line("COMMIT").status.ok());
    VORTEX_CHECK(!cli.in_transaction());
    VORTEX_CHECK(db->get(100, 2000).value() == "remote_txn_val");

    // Remote Hybrid Vector Search via CLI
    auto rvs = cli.execute_line("VECTOR SEARCH [1.0, 2.0, 3.0, 4.0] TOP 1 TAGS 1");
    VORTEX_CHECK(rvs.status.ok() && rvs.output.find("9001") != std::string::npos);

    // Remote streaming CSV + NDJSON Gorilla-compressed telemetry ingest over TCP
    ScopedTempFile rem_csv(make_temp_file("remote_2k.csv"));
    {
        std::ofstream out(rem_csv.path);
        out << "series_id,timestamp,value\n";
        for (int i = 0; i < 2000; ++i) {
            out << "500," << (10000 + i * 10) << "," << (50.0 + static_cast<double>(i % 20)) << "\n";
        }
    }
    auto ring = cli.execute_line(
        "INGEST \"" + rem_csv.path.generic_string() + "\" BATCH 250 GORILLA");
    VORTEX_CHECK(ring.status.ok());
    VORTEX_CHECK(ring.output.find("2000") != std::string::npos);

    auto rrollup = cli.execute_line("ROLLUP 500 FROM 10000 TO 30000 WINDOW 2000");
    VORTEX_CHECK(rrollup.status.ok());
    VORTEX_CHECK(rrollup.output.find("10 bucket(s)") != std::string::npos);

    auto rstats = cli.execute_line("STATS");
    VORTEX_CHECK(rstats.status.ok());
    VORTEX_CHECK(rstats.output.find("server_frames_routed") != std::string::npos);

    // 2. Switch dynamically inside REPL to local OS IPC transport!
    auto ipc_conn = cli.execute_line("CONNECT IPC \"" + ipc_ep + "\"");
    VORTEX_CHECK(ipc_conn.status.ok());
    VORTEX_CHECK(cli.session_mode() == CliSessionMode::RemoteIpc);
    auto ipc_get = cli.execute_line("GET 100 2000");
    VORTEX_CHECK(ipc_get.status.ok() && ipc_get.output.find("remote_txn_val") != std::string::npos);

    cli.disconnect();
    server.stop();

    std::cout << "  [PASS] test_remote_repl_and_streaming_ingest_over_live_async_server\n";
}

} // namespace

int main() {
    std::cout << "=======================================================\n";
    std::cout << " VortexDB Day 26: Interactive REPL CLI & Ingest Tests\n";
    std::cout << "=======================================================\n";

    test_tokenizer_and_table_formatters();
    test_embedded_repl_crud_scan_rollup_and_stats();
    test_embedded_repl_acid_mvcc_transactions_and_savepoints();
    test_embedded_repl_vector_and_hybrid_explain_search();
    test_streaming_csv_telemetry_ingest_and_error_recovery();
    test_streaming_json_and_ndjson_telemetry_ingest();
    test_remote_repl_and_streaming_ingest_over_live_async_server();

    std::cout << "=======================================================\n";
    std::cout << " [ALL PASSED] Day 26 Interactive REPL CLI Suite (7/7)\n";
    std::cout << "=======================================================\n";
    return 0;
}
