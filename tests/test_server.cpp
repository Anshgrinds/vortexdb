#include "vortex/vortex.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#  include <csignal>
#  include <execinfo.h>
#  include <unistd.h>
#endif

#define VORTEX_CHECK(cond)                                                               \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                        \
                      << " assertion failed: " #cond << std::endl;                       \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

#if defined(__APPLE__) || defined(__linux__)
void crash_signal_handler(int sig) {
    void* frames[64];
    const int n = ::backtrace(frames, 64);
    const char msg[] = "\n[CRASH] Caught fatal signal, backtrace:\n";
    const ssize_t w = ::write(STDERR_FILENO, msg, sizeof(msg) - 1);
    (void)w;
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
    std::_Exit(128 + sig);
}
#endif

bool approx_eq(double a, double b, double tol = 1e-5) {
    return std::abs(a - b) <= tol;
}

template <typename Pred>
bool wait_until(Pred&& pred, uint64_t timeout_ms = 3000) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return pred();
}

std::string make_unique_ipc_endpoint(const std::string& tag) {
    static std::atomic<uint64_t> seq{1};
    const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    const uint64_t now_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
#if defined(_WIN32)
    return "vortexdb_d25_" + tag + "_" + std::to_string(now_us % 100000000ULL) + "_" +
           std::to_string(id);
#else
    // Keep strictly under macOS 104-byte sockaddr_un::sun_path limit
    return "/tmp/vtx25_" + tag + "_" + std::to_string(now_us % 10000000ULL) + "_" +
           std::to_string(id) + ".sock";
#endif
}

// ============================================================================
// Test 1: WorkerThreadPool Parallel Distribution, Backpressure & Graceful Drain
// ============================================================================
void test_worker_thread_pool_distribution_and_backpressure() {
    using namespace vortex;

    WorkerThreadPool pool(4, 8);
    VORTEX_CHECK(pool.is_running());
    VORTEX_CHECK(pool.worker_count() == 4);

    // Reject empty callable
    VORTEX_CHECK(pool.submit(std::function<void()>{}).code() == StatusCode::InvalidArgument);

    // Block all 4 workers on a gate so we can deterministically fill max_queue_size=8
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool gate_open = false;
    std::atomic<int> arrived{0};
    std::atomic<int> completed{0};
    std::mutex tid_mu;
    std::set<std::thread::id> seen_tids;

    for (int i = 0; i < 4; ++i) {
        VORTEX_CHECK(pool.submit([&]() {
            {
                std::lock_guard<std::mutex> lock(tid_mu);
                seen_tids.insert(std::this_thread::get_id());
            }
            arrived.fetch_add(1, std::memory_order_release);
            std::unique_lock<std::mutex> lock(gate_mu);
            gate_cv.wait(lock, [&]() { return gate_open; });
            completed.fetch_add(1, std::memory_order_relaxed);
        }).ok());
    }

    VORTEX_CHECK(wait_until([&]() { return arrived.load(std::memory_order_acquire) == 4; }));

    // Fill the 8-slot bounded queue
    for (int i = 0; i < 8; ++i) {
        VORTEX_CHECK(pool.submit([&]() {
            completed.fetch_add(1, std::memory_order_relaxed);
        }).ok());
    }

    // 9th queued task must trip backpressure rejection
    Status over = pool.submit([&]() { completed.fetch_add(1, std::memory_order_relaxed); });
    VORTEX_CHECK(over.code() == StatusCode::Aborted);

    // Release gate and verify graceful drain
    {
        std::lock_guard<std::mutex> lock(gate_mu);
        gate_open = true;
    }
    gate_cv.notify_all();
    pool.wait_idle();

    VORTEX_CHECK(completed.load() == 12);
    VORTEX_CHECK(seen_tids.size() == 4);

    const ThreadPoolStats st = pool.stats();
    VORTEX_CHECK(st.tasks_submitted == 12);
    VORTEX_CHECK(st.tasks_completed == 12);
    VORTEX_CHECK(st.tasks_rejected == 1);
    VORTEX_CHECK(st.peak_queued_tasks == 8);
    VORTEX_CHECK(st.queued_tasks == 0);
    VORTEX_CHECK(st.active_workers == 0);

    pool.shutdown(true);
    VORTEX_CHECK(!pool.is_running());
    VORTEX_CHECK(pool.submit([]() {}).code() == StatusCode::Aborted);

    std::cout << "  [PASS] test_worker_thread_pool_distribution_and_backpressure" << std::endl;
}

// ============================================================================
// Test 2: Async TCP Server — Full VWP RPC Suite, LZ77, Pipelining & Fragmentation
// ============================================================================
void test_async_tcp_server_full_vwp_rpc_and_pipelining() {
    using namespace vortex;

    auto db_res = VortexDB::builder()
                      .in_memory(true)
                      .with_vector_index(8, MetricType::L2Distance, VectorPrecision::FP32)
                      .open();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    // Seed 20 labeled temporal embeddings for remote hybrid search verification
    for (uint32_t i = 0; i < 20; ++i) {
        std::vector<float> vec(8, static_cast<float>(i) * 0.5f);
        vec[0] = static_cast<float>(i);
        const uint64_t tags = (i % 2 == 0) ? 0x1ULL : 0x2ULL;
        VORTEX_CHECK(db->insert_vector(1000 + i, VectorSpan(vec), 77, 1000 + i * 100, tags).ok());
    }

    AsyncServerConfig srv_cfg{};
    srv_cfg.enable_tcp = true;
    srv_cfg.tcp_host = "127.0.0.1";
    srv_cfg.tcp_port = 0; // ephemeral port
    srv_cfg.worker_threads = 4;
    srv_cfg.response_options.compression = VwpCompression::Lz77;
    srv_cfg.response_options.compression_threshold = 64;

    AsyncServer server(*db, srv_cfg);
    VORTEX_CHECK(server.start().ok());
    VORTEX_CHECK(server.is_running());
    const uint16_t port = server.bound_tcp_port();
    VORTEX_CHECK(port != 0);

    // Verify expected native OS backend
#if defined(_WIN32)
    VORTEX_CHECK(server.backend() == AsyncIoBackend::Win32Iocp);
#elif defined(__linux__)
    VORTEX_CHECK(server.backend() == AsyncIoBackend::LinuxEpoll);
#else
    VORTEX_CHECK(server.backend() == AsyncIoBackend::MacOsKqueue);
#endif

    VwpTransportClient client;
    VwpTransportClientOptions cli_opts{};
    cli_opts.encode_options.compression = VwpCompression::Lz77;
    cli_opts.encode_options.compression_threshold = 64;
    VORTEX_CHECK(client.connect(VwpEndpoint::tcp("127.0.0.1", port), cli_opts).ok());
    VORTEX_CHECK(client.is_connected());

    // 1. Handshake & Ping
    auto hs = client.handshake("day25-tcp-suite");
    VORTEX_CHECK(hs.ok());
    VORTEX_CHECK(hs->server_protocol_version == VWP_PROTOCOL_VERSION);
    VORTEX_CHECK((hs->negotiated_capabilities & VwpCapabilities::Pipelining) != 0);

    auto ping = client.ping(0x123456789ABCDEF0ULL);
    VORTEX_CHECK(ping.ok());
    VORTEX_CHECK(ping->nonce == 0x123456789ABCDEF0ULL);

    // 2. Put / Get / Delete with binary NUL payload + compressible 4KB payload
    const std::string binary_val("abc\0def\0xyz", 11);
    auto put1 = client.put(10, 1000, binary_val);
    VORTEX_CHECK(put1.ok() && put1.value() > 0);

    auto get1 = client.get(10, 1000);
    VORTEX_CHECK(get1.ok() && get1->found);
    VORTEX_CHECK(get1->value == binary_val);

    std::string large_payload;
    for (int i = 0; i < 200; ++i) {
        large_payload += "vortex_telemetry_frame_lz77_";
    }
    VORTEX_CHECK(client.put(10, 2000, large_payload).ok());
    auto get_large = client.get(10, 2000);
    VORTEX_CHECK(get_large.ok() && get_large->found && get_large->value == large_payload);

    VORTEX_CHECK(client.remove(10, 1000).ok());
    auto get_deleted = client.get(10, 1000);
    VORTEX_CHECK(get_deleted.ok() && !get_deleted->found);

    // 3. BatchWrite + Paginated Scan
    std::vector<WriteBatchOp> ops;
    for (uint64_t i = 0; i < 20; ++i) {
        ops.push_back(WriteBatchOp{20, 1000 + i * 10, EntryType::Put, "val_" + std::to_string(i)});
    }
    auto bw = client.batch_write(std::move(ops));
    VORTEX_CHECK(bw.ok() && bw->applied_count == 20);

    VwpScanRequest sreq{};
    sreq.start_key = UserKey{20, 1000};
    sreq.end_key = UserKey{20, 2000};
    sreq.limit = 5;
    sreq.offset = 3;
    auto sresp = client.scan(sreq);
    VORTEX_CHECK(sresp.ok());
    VORTEX_CHECK(sresp->results.size() == 5);
    VORTEX_CHECK(sresp->has_more);
    VORTEX_CHECK(sresp->results[0].key.timestamp == 1030);
    VORTEX_CHECK(sresp->results[0].value == "val_3");

    // 4. Gorilla Telemetry Ingest + Tumbling Rollup Analytics
    std::vector<DataPoint> pts;
    for (uint64_t i = 0; i < 60; ++i) {
        pts.push_back(DataPoint{10000 + i * 100, 10.0 + static_cast<double>(i % 10)});
    }
    auto ting = client.telemetry_ingest(30, std::move(pts), true);
    VORTEX_CHECK(ting.ok() && ting->ingested_count == 60);

    VwpRollupRequest rreq{};
    rreq.series_id = 30;
    rreq.start_ts = 10000;
    rreq.end_ts = 16000;
    rreq.window_size = 1000; // 10 points per window
    auto rresp = client.rollup(rreq);
    VORTEX_CHECK(rresp.ok());
    VORTEX_CHECK(rresp->buckets.size() == 6);
    for (const auto& b : rresp->buckets) {
        VORTEX_CHECK(b.count == 10);
        VORTEX_CHECK(approx_eq(b.sum, 145.0));
        VORTEX_CHECK(approx_eq(b.avg, 14.5));
        VORTEX_CHECK(approx_eq(b.min, 10.0));
        VORTEX_CHECK(approx_eq(b.max, 19.0));
    }

    // 5. Remote Hybrid Vector Search with Temporal + Tag Filter
    VwpVectorSearchRequest vreq{};
    vreq.query_vector = std::vector<float>(8, 5.0f);
    vreq.query_vector[0] = 10.0f; // Exact match for VectorId 1010 (ts=2000, tag=0x1)
    vreq.top_k = 3;
    vreq.has_time_window = true;
    vreq.time_window = TemporalWindow{1500, 2500, true, true};
    vreq.required_tag_mask = 0x1ULL;
    auto vresp = client.vector_search(vreq);
    VORTEX_CHECK(vresp.ok());
    VORTEX_CHECK(!vresp->results.empty());
    VORTEX_CHECK(vresp->results[0].vector_id == 1010);

    // 6. Pipelined 64-frame Coalesced Batch over Real TCP
    std::vector<VwpPipelinedRequest> pipe_reqs;
    pipe_reqs.reserve(64);
    for (uint64_t i = 0; i < 32; ++i) {
        VwpPipelinedRequest pr;
        pr.opcode = VwpOpcode::Put;
        encode_payload(VwpPutRequest{40, 5000 + i, 0, false, "pipe_" + std::to_string(i)},
                       pr.payload);
        pipe_reqs.push_back(std::move(pr));
    }
    for (uint64_t i = 0; i < 32; ++i) {
        VwpPipelinedRequest pr;
        pr.opcode = VwpOpcode::Get;
        encode_payload(VwpGetRequest{40, 5000 + i, (std::numeric_limits<uint64_t>::max)(), 0},
                       pr.payload);
        pipe_reqs.push_back(std::move(pr));
    }
    auto pipe_res = client.call_pipelined(pipe_reqs);
    VORTEX_CHECK(pipe_res.ok());
    VORTEX_CHECK(pipe_res->size() == 64);
    for (size_t i = 0; i < 32; ++i) {
        VwpGetResponse g{};
        VORTEX_CHECK(decode_payload((*pipe_res)[32 + i].payload, g).ok());
        VORTEX_CHECK(g.found && g.value == "pipe_" + std::to_string(i));
    }

    // 7. Fragmented Trickle Delivery (5 bytes per TCP write)
    std::vector<uint8_t> frag_payload;
    encode_payload(VwpPutRequest{41, 9999, 0, false, "trickle_reassembled_ok"}, frag_payload);
    std::vector<uint8_t> frag_frame;
    VORTEX_CHECK(encode_vwp_frame(VwpMessageType::Request,
                                  VwpOpcode::Put,
                                  777777,
                                  StatusCode::OK,
                                  frag_payload,
                                  frag_frame)
                     .ok());
    for (size_t off = 0; off < frag_frame.size(); off += 5) {
        const size_t n = (std::min<size_t>)(5u, frag_frame.size() - off);
        VORTEX_CHECK(client.send_raw(std::span<const uint8_t>(frag_frame.data() + off, n)).ok());
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    VwpDecodedFrame frag_resp;
    VORTEX_CHECK(client.recv_frame(frag_resp).ok());
    VORTEX_CHECK(frag_resp.header.request_id == 777777);
    VORTEX_CHECK(frag_resp.header.status_code == StatusCode::OK);
    auto frag_check = client.get(41, 9999);
    VORTEX_CHECK(frag_check.ok() && frag_check->found &&
                 frag_check->value == "trickle_reassembled_ok");

    auto srv_st = client.server_stats();
    VORTEX_CHECK(srv_st.ok());
    VORTEX_CHECK(srv_st->frames_routed >= 70);

    client.close();
    server.stop();

    const AsyncServerStats final_stats = server.stats();
    VORTEX_CHECK(!final_stats.is_running);
    VORTEX_CHECK(final_stats.tcp_connections_accepted >= 1);
    VORTEX_CHECK(final_stats.frames_processed >= 70);
    VORTEX_CHECK(final_stats.bytes_received > 0 && final_stats.bytes_sent > 0);

    std::cout << "  [PASS] test_async_tcp_server_full_vwp_rpc_and_pipelining ("
              << async_io_backend_name(final_stats.backend) << ")" << std::endl;
}

// ============================================================================
// Test 3: Native OS IPC Transport (Win32 Overlapped Named Pipe / POSIX AF_UNIX)
// ============================================================================
void test_async_ipc_transport_named_pipe_or_unix_socket() {
    using namespace vortex;

    auto db_res = VortexDB::in_memory();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    const std::string ipc_ep = make_unique_ipc_endpoint("dual");

    // Connecting to a non-existent IPC endpoint must return NotFound quickly
    {
        VwpTransportClient missing;
        VwpTransportClientOptions opts{};
        opts.connect_timeout_ms = 300;
        Status mst = missing.connect(VwpEndpoint::ipc(ipc_ep), opts);
        VORTEX_CHECK(!mst.ok() && mst.code() == StatusCode::NotFound);
    }

    // Run dual-transport server (TCP + IPC multiplexed on the exact same reactor!)
    AsyncServerConfig cfg{};
    cfg.enable_tcp = true;
    cfg.tcp_host = "127.0.0.1";
    cfg.tcp_port = 0;
    cfg.enable_ipc = true;
    cfg.ipc_endpoint = ipc_ep;
    cfg.worker_threads = 2;

    AsyncServer server(*db, cfg);
    VORTEX_CHECK(server.start().ok());
    const uint16_t tcp_port = server.bound_tcp_port();
    const std::string bound_ipc = server.bound_ipc_endpoint();
    VORTEX_CHECK(tcp_port != 0 && !bound_ipc.empty());

    // Connect over native IPC
    VwpTransportClient ipc_client;
    VORTEX_CHECK(ipc_client.connect(VwpEndpoint::ipc(ipc_ep)).ok());
    VORTEX_CHECK(ipc_client.handshake("day25-ipc-client").ok());
    auto ipc_ping = ipc_client.ping(4242);
    VORTEX_CHECK(ipc_ping.ok() && ipc_ping->nonce == 4242);

    // Write via IPC, read via TCP on the same server!
    VORTEX_CHECK(ipc_client.put(55, 1000, "written_over_native_ipc").ok());

    VwpTransportClient tcp_client;
    VORTEX_CHECK(tcp_client.connect(VwpEndpoint::tcp("127.0.0.1", tcp_port)).ok());
    auto cross = tcp_client.get(55, 1000);
    VORTEX_CHECK(cross.ok() && cross->found && cross->value == "written_over_native_ipc");

    // Gorilla Telemetry + 32-frame pipelined batch over IPC
    std::vector<DataPoint> pts;
    for (uint64_t i = 0; i < 40; ++i) {
        pts.push_back(DataPoint{50000 + i * 50, 20.0 + static_cast<double>(i)});
    }
    auto ing = ipc_client.telemetry_ingest(56, std::move(pts), true);
    VORTEX_CHECK(ing.ok() && ing->ingested_count == 40);

    std::vector<VwpPipelinedRequest> batch;
    for (uint64_t i = 0; i < 32; ++i) {
        VwpPipelinedRequest req;
        req.opcode = VwpOpcode::Put;
        encode_payload(VwpPutRequest{57, 100 + i, 0, false, "ipc_pipe_" + std::to_string(i)},
                       req.payload);
        batch.push_back(std::move(req));
    }
    auto bres = ipc_client.call_pipelined(batch);
    VORTEX_CHECK(bres.ok() && bres->size() == 32);
    for (const auto& f : *bres) {
        VORTEX_CHECK(f.header.status_code == StatusCode::OK);
    }

    auto verify_ipc = ipc_client.get(57, 131);
    VORTEX_CHECK(verify_ipc.ok() && verify_ipc->found && verify_ipc->value == "ipc_pipe_31");

    ipc_client.close();
    tcp_client.close();

    const AsyncServerStats st = server.stats();
    VORTEX_CHECK(st.ipc_connections_accepted >= 1);
    VORTEX_CHECK(st.tcp_connections_accepted >= 1);

    server.stop();

#if !defined(_WIN32)
    // Verify Unix socket file was cleanly unlinked on server stop()
    std::error_code ec;
    VORTEX_CHECK(!std::filesystem::exists(bound_ipc, ec));
#endif

    std::cout << "  [PASS] test_async_ipc_transport_named_pipe_or_unix_socket (" << bound_ipc
              << ")" << std::endl;
}

// ============================================================================
// Test 4: Stateful ACID MVCC Transactions & Abrupt Disconnect Rollback Cleanup
// ============================================================================
void test_stateful_mvcc_transactions_and_disconnect_cleanup() {
    using namespace vortex;

    auto db_res = VortexDB::in_memory();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    AsyncServerConfig cfg{};
    cfg.tcp_port = 0;
    cfg.worker_threads = 2;
    AsyncServer server(*db, cfg);
    VORTEX_CHECK(server.start().ok());
    const VwpEndpoint ep = VwpEndpoint::tcp("127.0.0.1", server.bound_tcp_port());

    VwpTransportClient client_a;
    VwpTransportClient client_b;
    VORTEX_CHECK(client_a.connect(ep).ok());
    VORTEX_CHECK(client_b.connect(ep).ok());

    // 1. Committed MVCC transaction: RYOW on A, hidden from B until commit
    auto t1 = client_a.txn_begin(VwpTxnBeginRequest{
        IsolationLevel::SnapshotIsolation, ConcurrencyMode::Optimistic, false, 0});
    VORTEX_CHECK(t1.ok() && t1->txn_id != 0);

    VORTEX_CHECK(client_a.put(700, 100, "committed_mvcc_val", t1->txn_id).ok());

    auto ryow = client_a.get(700, 100, t1->txn_id);
    VORTEX_CHECK(ryow.ok() && ryow->found && ryow->value == "committed_mvcc_val");

    auto hidden = client_b.get(700, 100);
    VORTEX_CHECK(hidden.ok() && !hidden->found);

    auto c1 = client_a.txn_commit(t1->txn_id);
    VORTEX_CHECK(c1.ok() && c1->commit_sequence > 0);

    auto visible = client_b.get(700, 100);
    VORTEX_CHECK(visible.ok() && visible->found && visible->value == "committed_mvcc_val");

    // 2. Abandoned Pessimistic Transaction: abrupt socket close must auto-rollback & release lock
    auto t2 = client_a.txn_begin(VwpTxnBeginRequest{
        IsolationLevel::SnapshotIsolation, ConcurrencyMode::Pessimistic, false, 2000});
    VORTEX_CHECK(t2.ok() && t2->txn_id != 0);
    VORTEX_CHECK(client_a.put(700, 200, "abandoned_uncommitted", t2->txn_id).ok());
    VORTEX_CHECK(server.dispatcher()->open_session_txn_count() == 1);

    // Abruptly sever Client A without commit/rollback
    client_a.close();

    VORTEX_CHECK(wait_until([&]() {
        return server.dispatcher()->open_session_txn_count() == 0 &&
               server.stats().sessions_rolled_back_on_disconnect >= 1;
    }));

    // Uncommitted key must NOT exist, and its pessimistic lock must be released
    auto abandoned_check = client_b.get(700, 200);
    VORTEX_CHECK(abandoned_check.ok() && !abandoned_check->found);

    auto t3 = client_b.txn_begin(VwpTxnBeginRequest{
        IsolationLevel::SnapshotIsolation, ConcurrencyMode::Pessimistic, false, 500});
    VORTEX_CHECK(t3.ok());
    VORTEX_CHECK(client_b.put(700, 200, "cleanly_acquired_after_rollback", t3->txn_id).ok());
    VORTEX_CHECK(client_b.txn_commit(t3->txn_id).ok());

    auto after_b = client_b.get(700, 200);
    VORTEX_CHECK(after_b.ok() && after_b->found &&
                 after_b->value == "cleanly_acquired_after_rollback");

    client_b.close();
    server.stop();

    std::cout << "  [PASS] test_stateful_mvcc_transactions_and_disconnect_cleanup" << std::endl;
}

// ============================================================================
// Test 5: ConnectionPool Warm-Up, Reuse, Limits, Timeouts, Invalidation & TTL
// ============================================================================
void test_connection_pool_reuse_limits_health_checks_and_recovery() {
    using namespace vortex;

    auto db_res = VortexDB::in_memory();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    AsyncServerConfig srv_cfg{};
    srv_cfg.tcp_port = 0;
    srv_cfg.worker_threads = 4;
    AsyncServer server(*db, srv_cfg);
    VORTEX_CHECK(server.start().ok());

    ConnectionPoolConfig pcfg{};
    pcfg.endpoint = VwpEndpoint::tcp("127.0.0.1", server.bound_tcp_port());
    pcfg.min_idle = 2;
    pcfg.max_connections = 4;
    pcfg.acquire_timeout_ms = 120;
    pcfg.idle_ttl_ms = 220;
    pcfg.health_check_on_borrow = true;

    ConnectionPool pool(pcfg);
    VORTEX_CHECK(pool.warm_up().ok());

    auto ps = pool.stats();
    VORTEX_CHECK(ps.idle_connections == 2);
    VORTEX_CHECK(ps.connections_created == 2);

    // Borrow & return twice: must reuse warm sockets (pool hits, zero new creates)
    for (int i = 0; i < 2; ++i) {
        auto lease = pool.acquire();
        VORTEX_CHECK(lease.ok() && lease->valid());
        VORTEX_CHECK((*lease)->put(800, 10 + static_cast<uint64_t>(i), "pooled_ok").ok());
    }
    ps = pool.stats();
    VORTEX_CHECK(ps.pool_hits >= 2);
    VORTEX_CHECK(ps.connections_created == 2);
    VORTEX_CHECK(ps.active_connections == 0);

    // Exhaust max_connections=4 and verify 5th acquire times out cleanly
    {
        std::vector<PooledConnection> leases;
        for (int i = 0; i < 4; ++i) {
            auto l = pool.acquire();
            VORTEX_CHECK(l.ok());
            leases.push_back(std::move(l.value()));
        }
        VORTEX_CHECK(pool.stats().active_connections == 4);

        auto fifth = pool.acquire();
        VORTEX_CHECK(!fifth.ok() && fifth.code() == StatusCode::TimedOut);
        VORTEX_CHECK(pool.stats().acquire_timeouts >= 1);

        // Invalidate one lease so it gets destroyed instead of recycled
        leases[0].invalidate();
        leases[0].release();
        VORTEX_CHECK(pool.stats().connections_destroyed >= 1);
        VORTEX_CHECK(pool.stats().active_connections == 3);

        // Replacement slot can immediately be acquired and used
        auto replacement = pool.acquire();
        VORTEX_CHECK(replacement.ok());
        VORTEX_CHECK((*replacement)->ping(99).ok());
    }

    // Idle TTL expiration test
    std::this_thread::sleep_for(std::chrono::milliseconds(260));
    const size_t evicted = pool.evict_expired_idle();
    VORTEX_CHECK(evicted >= 1);
    VORTEX_CHECK(pool.stats().idle_evictions >= evicted);

    // Concurrent multi-thread contention over bounded pool (8 threads sharing 4 sockets)
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < 30; ++i) {
                auto conn_res = pool.acquire(2000);
                if (!conn_res.ok()) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const uint64_t ts = static_cast<uint64_t>(t * 1000 + i);
                const std::string val = "t" + std::to_string(t) + "_" + std::to_string(i);
                auto pst = (*conn_res)->put(801, ts, val);
                auto gst = (*conn_res)->get(801, ts);
                if (!pst.ok() || !gst.ok() || !gst->found || gst->value != val) {
                    conn_res->invalidate();
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }

    VORTEX_CHECK(failures.load() == 0);
    ps = pool.stats();
    VORTEX_CHECK(ps.active_connections == 0);
    VORTEX_CHECK(ps.total_borrows >= 240);

    pool.shutdown();
    VORTEX_CHECK(pool.acquire().code() == StatusCode::Aborted);
    server.stop();

    std::cout << "  [PASS] test_connection_pool_reuse_limits_health_checks_and_recovery" << std::endl;
}

// ============================================================================
// Test 6: Connection Limits, Idle Timeout Reaping & Protocol Corruption Isolation
// ============================================================================
void test_connection_limits_idle_timeout_and_protocol_corruption() {
    using namespace vortex;

    // Part A: max_connections limit enforcement
    {
        auto db_res = VortexDB::in_memory();
        VORTEX_CHECK(db_res.ok());
        auto db = std::move(db_res.value());

        AsyncServerConfig cfg{};
        cfg.tcp_port = 0;
        cfg.max_connections = 2;
        cfg.worker_threads = 2;
        AsyncServer server(*db, cfg);
        VORTEX_CHECK(server.start().ok());
        const VwpEndpoint ep = VwpEndpoint::tcp("127.0.0.1", server.bound_tcp_port());

        VwpTransportClient c1, c2, c3;
        VORTEX_CHECK(c1.connect(ep).ok());
        VORTEX_CHECK(c1.ping(1).ok());
        VORTEX_CHECK(c2.connect(ep).ok());
        VORTEX_CHECK(c2.ping(2).ok());
        VORTEX_CHECK(server.stats().active_connections == 2);

        // 3rd connection exceeds max_connections=2 and must be rejected
        VwpTransportClientOptions opts{};
        opts.io_timeout_ms = 1000;
        Status c3_st = c3.connect(ep, opts);
        if (c3_st.ok()) {
            auto p3 = c3.ping(3);
            VORTEX_CHECK(!p3.ok());
        }
        VORTEX_CHECK(wait_until([&]() {
            return server.stats().connections_rejected_limit >= 1;
        }));

        // Existing 2 clients remain completely healthy
        VORTEX_CHECK(c1.ping(11).ok());
        VORTEX_CHECK(c2.ping(22).ok());

        c1.close();
        c2.close();
        c3.close();
        server.stop();
    }

    // Part B: Idle timeout reaping + abandoned MVCC session cleanup
    {
        auto db_res = VortexDB::in_memory();
        VORTEX_CHECK(db_res.ok());
        auto db = std::move(db_res.value());

        AsyncServerConfig cfg{};
        cfg.tcp_port = 0;
        cfg.idle_timeout_ms = 150;
        cfg.worker_threads = 2;
        AsyncServer server(*db, cfg);
        VORTEX_CHECK(server.start().ok());

        VwpTransportClient idle_client;
        VORTEX_CHECK(idle_client.connect(VwpEndpoint::tcp("127.0.0.1", server.bound_tcp_port())).ok());
        auto tx = idle_client.txn_begin();
        VORTEX_CHECK(tx.ok());
        VORTEX_CHECK(server.dispatcher()->open_session_txn_count() == 1);

        // Stay silent past idle_timeout_ms; reactor must reap connection & roll back txn
        VORTEX_CHECK(wait_until([&]() {
            const auto st = server.stats();
            return st.connections_closed_idle >= 1 &&
                   st.sessions_rolled_back_on_disconnect >= 1 &&
                   server.dispatcher()->open_session_txn_count() == 0;
        }));

        idle_client.close();
        server.stop();
    }

    // Part C: Malformed/corrupted VWP wire stream isolation
    {
        auto db_res = VortexDB::in_memory();
        VORTEX_CHECK(db_res.ok());
        auto db = std::move(db_res.value());

        AsyncServerConfig cfg{};
        cfg.tcp_port = 0;
        cfg.worker_threads = 2;
        AsyncServer server(*db, cfg);
        VORTEX_CHECK(server.start().ok());
        const VwpEndpoint ep = VwpEndpoint::tcp("127.0.0.1", server.bound_tcp_port());

        VwpTransportClient healthy;
        VwpTransportClient bad_client;
        VORTEX_CHECK(healthy.connect(ep).ok());
        VORTEX_CHECK(healthy.ping(100).ok());

        VwpTransportClientOptions bad_opts{};
        bad_opts.io_timeout_ms = 1500;
        VORTEX_CHECK(bad_client.connect(ep, bad_opts).ok());

        // Inject 64 bytes of corrupted non-VWP garbage
        std::vector<uint8_t> garbage(64, 0xDE);
        garbage[0] = 'B';
        garbage[1] = 'A';
        garbage[2] = 'D';
        garbage[3] = '!';
        VORTEX_CHECK(bad_client.send_raw(garbage).ok());

        // Server returns structured Error frame and tears down the corrupted connection
        VwpDecodedFrame err_frame;
        if (bad_client.recv_frame(err_frame).ok()) {
            VORTEX_CHECK(err_frame.header.message_type == VwpMessageType::Error);
            VORTEX_CHECK(err_frame.header.status_code == StatusCode::Corruption);
        }

        VORTEX_CHECK(wait_until([&]() {
            return server.stats().connections_closed_protocol_error >= 1;
        }));

        // Neighboring healthy client is completely unaffected
        VORTEX_CHECK(healthy.put(900, 1, "still_alive").ok());
        auto g = healthy.get(900, 1);
        VORTEX_CHECK(g.ok() && g->found && g->value == "still_alive");

        bad_client.close();
        healthy.close();
        server.stop();
    }

    std::cout << "  [PASS] test_connection_limits_idle_timeout_and_protocol_corruption" << std::endl;
}

// ============================================================================
// Test 7: High-Concurrency Multi-Client TCP + IPC Stress & Throughput Benchmark
// ============================================================================
void test_high_concurrency_async_server_stress_and_throughput() {
    using namespace vortex;

    auto db_res = VortexDB::builder()
                      .in_memory(true)
                      .with_vector_index(16, MetricType::CosineSimilarity, VectorPrecision::FP32)
                      .open();
    VORTEX_CHECK(db_res.ok());
    auto db = std::move(db_res.value());

    for (uint32_t i = 0; i < 40; ++i) {
        std::vector<float> v(16, 0.1f);
        v[i % 16] = 1.0f;
        VORTEX_CHECK(db->insert_vector(5000 + i, VectorSpan(v), 1, 1000 + i).ok());
    }

    const std::string ipc_ep = make_unique_ipc_endpoint("stress");
    AsyncServerConfig srv_cfg{};
    srv_cfg.enable_tcp = true;
    srv_cfg.tcp_host = "127.0.0.1";
    srv_cfg.tcp_port = 0;
    srv_cfg.enable_ipc = true;
    srv_cfg.ipc_endpoint = ipc_ep;
    srv_cfg.worker_threads = 4;
    srv_cfg.max_connections = 64;

    AsyncServer server(*db, srv_cfg);
    VORTEX_CHECK(server.start().ok());

    ConnectionPoolConfig tcp_pool_cfg{};
    tcp_pool_cfg.endpoint = VwpEndpoint::tcp("127.0.0.1", server.bound_tcp_port());
    tcp_pool_cfg.min_idle = 4;
    tcp_pool_cfg.max_connections = 8;
    tcp_pool_cfg.acquire_timeout_ms = 5000;
    tcp_pool_cfg.health_check_on_borrow = false;
    ConnectionPool tcp_pool(tcp_pool_cfg);
    VORTEX_CHECK(tcp_pool.warm_up().ok());

    ConnectionPoolConfig ipc_pool_cfg{};
    ipc_pool_cfg.endpoint = VwpEndpoint::ipc(ipc_ep);
    ipc_pool_cfg.min_idle = 2;
    ipc_pool_cfg.max_connections = 4;
    ipc_pool_cfg.acquire_timeout_ms = 5000;
    ipc_pool_cfg.health_check_on_borrow = false;
    ConnectionPool ipc_pool(ipc_pool_cfg);
    VORTEX_CHECK(ipc_pool.warm_up().ok());

    constexpr int kTcpThreads = 10;
    constexpr int kBatchesPerTcpThread = 12;
    constexpr int kOpsPerBatch = 10; // 10*12*10 = 1200 pipelined puts + 120 vector searches = 1320 ops
    constexpr int kIpcThreads = 2;
    constexpr int kIpcOpsPerThread = 60; // 120 IPC ops

    std::atomic<int> errors{0};
    std::atomic<uint64_t> total_rpcs{0};
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    for (int tid = 0; tid < kTcpThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            for (int b = 0; b < kBatchesPerTcpThread; ++b) {
                auto lease = tcp_pool.acquire();
                if (!lease.ok()) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                std::vector<VwpPipelinedRequest> reqs;
                reqs.reserve(kOpsPerBatch);
                for (int k = 0; k < kOpsPerBatch; ++k) {
                    const uint64_t ts = static_cast<uint64_t>(b * kOpsPerBatch + k);
                    VwpPipelinedRequest pr;
                    pr.opcode = VwpOpcode::Put;
                    encode_payload(
                        VwpPutRequest{static_cast<uint64_t>(2000 + tid),
                                      ts,
                                      0,
                                      false,
                                      "s_" + std::to_string(tid) + "_" + std::to_string(ts)},
                        pr.payload);
                    reqs.push_back(std::move(pr));
                }
                auto pres = (*lease)->call_pipelined(reqs);
                if (!pres.ok() || pres->size() != kOpsPerBatch) {
                    lease->invalidate();
                    errors.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                for (const auto& f : *pres) {
                    if (f.header.status_code != StatusCode::OK) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                total_rpcs.fetch_add(kOpsPerBatch, std::memory_order_relaxed);

                VwpVectorSearchRequest vreq{};
                vreq.query_vector.assign(16, 0.1f);
                vreq.query_vector[static_cast<size_t>(tid % 16)] = 1.0f;
                vreq.top_k = 3;
                auto vres = (*lease)->vector_search(vreq);
                if (!vres.ok() || vres->results.empty()) {
                    lease->invalidate();
                    errors.fetch_add(1, std::memory_order_relaxed);
                } else {
                    total_rpcs.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    for (int tid = 0; tid < kIpcThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            for (int i = 0; i < kIpcOpsPerThread; ++i) {
                auto lease = ipc_pool.acquire();
                if (!lease.ok()) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const uint64_t series = static_cast<uint64_t>(3000 + tid);
                const uint64_t ts = static_cast<uint64_t>(i);
                const std::string val = "ipc_" + std::to_string(tid) + "_" + std::to_string(i);
                auto pst = (*lease)->put(series, ts, val);
                auto gst = (*lease)->get(series, ts);
                if (!pst.ok() || !gst.ok() || !gst->found || gst->value != val) {
                    lease->invalidate();
                    errors.fetch_add(1, std::memory_order_relaxed);
                } else {
                    total_rpcs.fetch_add(2, std::memory_order_relaxed);
                }
            }
        });
    }

    for (auto& w : workers) {
        w.join();
    }

    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    const double secs = elapsed_us > 0 ? static_cast<double>(elapsed_us) / 1'000'000.0 : 0.001;
    const double rps = static_cast<double>(total_rpcs.load()) / secs;

    VORTEX_CHECK(errors.load() == 0);
    VORTEX_CHECK(total_rpcs.load() ==
                 static_cast<uint64_t>(kTcpThreads * kBatchesPerTcpThread * (kOpsPerBatch + 1) +
                                       kIpcThreads * kIpcOpsPerThread * 2));

    // Verify full data durability inside VortexDB across all TCP & IPC series
    for (int tid = 0; tid < kTcpThreads; ++tid) {
        for (int idx = 0; idx < kBatchesPerTcpThread * kOpsPerBatch; idx += 17) {
            auto v = db->get(static_cast<uint64_t>(2000 + tid), static_cast<uint64_t>(idx));
            VORTEX_CHECK(v.ok() &&
                         v.value() == "s_" + std::to_string(tid) + "_" + std::to_string(idx));
        }
    }
    for (int tid = 0; tid < kIpcThreads; ++tid) {
        auto v = db->get(static_cast<uint64_t>(3000 + tid), kIpcOpsPerThread - 1);
        VORTEX_CHECK(v.ok() &&
                     v.value() ==
                         "ipc_" + std::to_string(tid) + "_" + std::to_string(kIpcOpsPerThread - 1));
    }

    const AsyncServerStats st = server.stats();
    VORTEX_CHECK(st.frames_processed >= total_rpcs.load());
    VORTEX_CHECK(st.tcp_connections_accepted >= 4);
    VORTEX_CHECK(st.ipc_connections_accepted >= 2);
    VORTEX_CHECK(st.connections_closed_protocol_error == 0);

    tcp_pool.shutdown();
    ipc_pool.shutdown();
    server.stop();

    std::cout << "  [PASS] test_high_concurrency_async_server_stress_and_throughput ("
              << async_io_backend_name(st.backend) << ": " << total_rpcs.load()
              << " RPCs over TCP+IPC in " << static_cast<int>(elapsed_us / 1000) << " ms, "
              << static_cast<uint64_t>(rps) << " req/s)" << std::endl;
}

} // namespace

int main() {
#if defined(__APPLE__) || defined(__linux__)
    std::signal(SIGSEGV, crash_signal_handler);
    std::signal(SIGBUS, crash_signal_handler);
#endif
    std::cout << "=======================================================\n";
    std::cout << " VortexDB Day 25: Async TCP / IPC Server Daemon Tests\n";
    std::cout << " Native Backend: "
              << vortex::async_io_backend_name(vortex::active_async_io_backend()) << "\n";
    std::cout << "=======================================================" << std::endl;

    test_worker_thread_pool_distribution_and_backpressure();
    test_async_tcp_server_full_vwp_rpc_and_pipelining();
    test_async_ipc_transport_named_pipe_or_unix_socket();
    test_stateful_mvcc_transactions_and_disconnect_cleanup();
    test_connection_pool_reuse_limits_health_checks_and_recovery();
    test_connection_limits_idle_timeout_and_protocol_corruption();
    test_high_concurrency_async_server_stress_and_throughput();

    std::cout << "=======================================================\n";
    std::cout << " [ALL PASSED] Day 25 Async TCP / IPC Server Suite (7/7)\n";
    std::cout << "=======================================================\n";
    return 0;
}
