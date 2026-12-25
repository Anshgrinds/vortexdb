#pragma once

#include "client.hpp"
#include "types.hpp"
#include "wire_protocol.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace vortex {

// ============================================================================
// Day 25: Async TCP / IPC Server Daemon (Win32 IOCP / Linux epoll / macOS kqueue)
// ============================================================================

/// Default TCP listening port for the VortexDB server daemon (`vortexd`).
inline constexpr uint16_t VORTEX_DEFAULT_TCP_PORT = 7420;

/**
 * @brief Native OS asynchronous I/O multiplexing backend compiled for the host platform.
 */
enum class AsyncIoBackend : uint8_t {
    Win32Iocp = 0,   ///< Windows native I/O Completion Ports (IOCP) + Overlapped WSARecv/WSASend/NamedPipe
    LinuxEpoll = 1,  ///< Linux native epoll + eventfd + non-blocking TCP / AF_UNIX sockets
    MacOsKqueue = 2  ///< macOS/BSD native kqueue + EVFILT_USER + non-blocking TCP / AF_UNIX sockets
};

/**
 * @brief Transport medium for VortexDB client/server connections.
 */
enum class TransportKind : uint8_t {
    Tcp = 0, ///< IPv4 TCP stream socket (with optional TCP_NODELAY)
    Ipc = 1  ///< Local OS IPC: Win32 Overlapped Named Pipe (Windows) or AF_UNIX stream socket (POSIX)
};

[[nodiscard]] AsyncIoBackend active_async_io_backend() noexcept;
[[nodiscard]] const char* async_io_backend_name(AsyncIoBackend backend) noexcept;
[[nodiscard]] const char* transport_kind_name(TransportKind kind) noexcept;

/**
 * @brief Normalize an IPC endpoint path for the active platform.
 *
 * - On Windows: ensures a `\\.\pipe\` prefix (converting any non-pipe path or bare name).
 * - On POSIX: returns the Unix domain socket filesystem path unchanged.
 */
[[nodiscard]] std::string normalize_ipc_endpoint(std::string_view endpoint);

// ============================================================================
// Worker Thread Pool (Bounded Backpressure + Telemetry)
// ============================================================================

/**
 * @brief Snapshot of operational statistics for WorkerThreadPool.
 */
struct ThreadPoolStats {
    size_t worker_count{0};
    size_t active_workers{0};
    size_t queued_tasks{0};
    size_t peak_queued_tasks{0};
    uint64_t tasks_submitted{0};
    uint64_t tasks_completed{0};
    uint64_t tasks_rejected{0};
    uint64_t total_exec_time_ns{0};
};

/**
 * @brief Fixed-size work-distributing thread pool with bounded queue backpressure
 *        and graceful drain on shutdown.
 */
class WorkerThreadPool {
public:
    /**
     * @param num_threads    Number of worker threads (0 auto-detects hardware concurrency, min 2).
     * @param max_queue_size Maximum queued tasks before submit() rejects with StatusCode::Aborted
     *                       (0 = unbounded).
     */
    explicit WorkerThreadPool(size_t num_threads = 0, size_t max_queue_size = 16384);
    ~WorkerThreadPool();

    WorkerThreadPool(const WorkerThreadPool&) = delete;
    WorkerThreadPool& operator=(const WorkerThreadPool&) = delete;
    WorkerThreadPool(WorkerThreadPool&&) = delete;
    WorkerThreadPool& operator=(WorkerThreadPool&&) = delete;

    /**
     * @brief Enqueue a callable task for asynchronous execution.
     * @return Status::OK() if accepted;
     *         StatusCode::Aborted if the pool is stopping or max_queue_size is exceeded;
     *         StatusCode::InvalidArgument if task is empty.
     */
    [[nodiscard]] Status submit(std::function<void()> task);

    /**
     * @brief Wait until all currently queued and in-flight tasks have finished.
     */
    void wait_idle();

    /**
     * @brief Stop accepting new tasks, drain queued tasks (when drain == true), and join workers.
     *        Idempotent; automatically invoked by destructor.
     */
    void shutdown(bool drain = true);

    [[nodiscard]] bool is_running() const noexcept;
    [[nodiscard]] size_t worker_count() const noexcept { return workers_.size(); }
    [[nodiscard]] ThreadPoolStats stats() const noexcept;

private:
    void worker_loop();

    size_t max_queue_size_{0};
    mutable std::mutex mutex_;
    std::condition_variable work_cv_;
    std::condition_variable idle_cv_;
    std::deque<std::function<void()>> queue_;
    std::vector<std::thread> workers_;

    bool stopping_{false};
    bool drain_on_stop_{true};
    size_t active_workers_{0};
    size_t peak_queue_depth_{0};

    std::atomic<uint64_t> tasks_submitted_{0};
    std::atomic<uint64_t> tasks_completed_{0};
    std::atomic<uint64_t> tasks_rejected_{0};
    std::atomic<uint64_t> total_exec_time_ns_{0};
};

// ============================================================================
// Asynchronous TCP / IPC Server Daemon Configuration & Telemetry
// ============================================================================

/**
 * @brief Peer connection metadata exposed to lifecycle callbacks.
 */
struct ConnectionInfo {
    uint64_t connection_id{0};
    TransportKind transport{TransportKind::Tcp};
    std::string peer_address;
};

/**
 * @brief Configuration for AsyncServer.
 */
struct AsyncServerConfig {
    // TCP Listener
    bool enable_tcp{true};
    std::string tcp_host{"127.0.0.1"};
    uint16_t tcp_port{VORTEX_DEFAULT_TCP_PORT}; ///< 0 selects an OS-assigned ephemeral port
    int tcp_backlog{128};
    bool tcp_nodelay{true};
    bool reuse_address{true};

    // IPC Listener (Win32 Overlapped Named Pipe or POSIX AF_UNIX socket)
    bool enable_ipc{false};
    std::string ipc_endpoint; ///< Pipe name (Windows) or Unix socket path (POSIX)

    // Concurrency & Resource Bounds
    size_t worker_threads{0};                         ///< 0 = auto (hardware_concurrency, min 2)
    size_t max_worker_queue{16384};                   ///< Worker pool backpressure cap
    size_t max_connections{1024};                     ///< Hard concurrent connection ceiling
    size_t read_buffer_size{16384};                   ///< Per-read socket/pipe I/O chunk size
    size_t max_pending_write_bytes{16u * 1024u * 1024u}; ///< Slow-consumer outbound cap
    uint64_t idle_timeout_ms{0};                      ///< 0 disables idle reaping

    // Wire Protocol Framing Options
    VwpStreamDecoderOptions decoder_options{};
    VwpEncodeOptions response_options{};

    // Optional Lifecycle Hooks (invoked from reactor / cleanup path; keep lightweight)
    std::function<void(const ConnectionInfo&)> on_connect;
    std::function<void(const ConnectionInfo&)> on_disconnect;
};

/**
 * @brief Point-in-time telemetry snapshot for AsyncServer.
 */
struct AsyncServerStats {
    bool is_running{false};
    AsyncIoBackend backend{AsyncIoBackend::LinuxEpoll};
    uint16_t bound_tcp_port{0};
    std::string bound_ipc_endpoint;

    uint64_t active_connections{0};
    uint64_t peak_connections{0};
    uint64_t total_connections_accepted{0};
    uint64_t total_connections_closed{0};
    uint64_t tcp_connections_accepted{0};
    uint64_t ipc_connections_accepted{0};
    uint64_t connections_rejected_limit{0};
    uint64_t connections_closed_idle{0};
    uint64_t connections_closed_protocol_error{0};

    uint64_t frames_processed{0};
    uint64_t requests_dispatched{0};
    uint64_t responses_sent{0};
    uint64_t bytes_received{0};
    uint64_t bytes_sent{0};
    uint64_t sessions_rolled_back_on_disconnect{0};

    ThreadPoolStats worker_pool{};
    VwpRouterStats router{};
};

/**
 * @brief High-throughput native Asynchronous TCP & IPC Server Daemon.
 *
 * Architecture:
 * - Native platform event loop: Win32 IOCP (Windows), epoll + eventfd (Linux),
 *   kqueue + EVFILT_USER (macOS/BSD).
 * - Simultaneously multiplexes TCP sockets and local IPC streams (Win32 Overlapped
 *   Named Pipes or POSIX AF_UNIX sockets) on the same reactor.
 * - Per-connection serialized execution strand scheduled onto a shared WorkerThreadPool:
 *   guarantees strict FIFO execution for pipelined VWP frames and stateful ACID MVCC
 *   transactions on each connection while executing independent connections in parallel.
 * - Automatic disconnect session cleanup calling VwpEngineDispatcher::close_connection_sessions()
 *   so aborted clients never leak open MVCC transactions or key locks.
 */
class AsyncServer {
public:
    /**
     * @brief Bind server directly to a VortexDB instance (creates & owns a VwpEngineDispatcher).
     *        `db` must outlive the AsyncServer.
     */
    AsyncServer(VortexDB& db, AsyncServerConfig config = {});

    /**
     * @brief Bind server to an externally managed VwpEngineDispatcher.
     *        `dispatcher` must outlive the AsyncServer.
     */
    AsyncServer(VwpEngineDispatcher* dispatcher, AsyncServerConfig config = {});

    /**
     * @brief Bind server directly to a custom VwpRouter (no automatic MVCC session table).
     *        `router` must outlive the AsyncServer.
     */
    AsyncServer(VwpRouter* router, AsyncServerConfig config = {});

    ~AsyncServer();

    AsyncServer(const AsyncServer&) = delete;
    AsyncServer& operator=(const AsyncServer&) = delete;
    AsyncServer(AsyncServer&&) = delete;
    AsyncServer& operator=(AsyncServer&&) = delete;

    /**
     * @brief Bind listeners, initialize native IOCP/epoll/kqueue reactor, and start serving.
     */
    [[nodiscard]] Status start();

    /**
     * @brief Gracefully stop accepting connections, drain worker pool, close sockets/pipes,
     *        roll back any open wire sessions, and join the reactor thread. Idempotent.
     */
    void stop();

    [[nodiscard]] bool is_running() const noexcept;
    [[nodiscard]] AsyncIoBackend backend() const noexcept { return active_async_io_backend(); }
    [[nodiscard]] uint16_t bound_tcp_port() const noexcept;
    [[nodiscard]] std::string bound_ipc_endpoint() const;
    [[nodiscard]] const AsyncServerConfig& config() const noexcept;
    [[nodiscard]] AsyncServerStats stats() const;

    [[nodiscard]] VwpRouter* router() noexcept;
    [[nodiscard]] const VwpRouter* router() const noexcept;
    [[nodiscard]] VwpEngineDispatcher* dispatcher() noexcept;
    [[nodiscard]] const VwpEngineDispatcher* dispatcher() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Network / IPC VWP Transport Client & Connection Pool
// ============================================================================

/**
 * @brief Target address descriptor for TCP or local IPC VWP connections.
 */
struct VwpEndpoint {
    TransportKind transport{TransportKind::Tcp};
    std::string host{"127.0.0.1"};
    uint16_t port{VORTEX_DEFAULT_TCP_PORT};
    std::string ipc_path;

    [[nodiscard]] static VwpEndpoint tcp(std::string host, uint16_t port) {
        VwpEndpoint ep;
        ep.transport = TransportKind::Tcp;
        ep.host = std::move(host);
        ep.port = port;
        return ep;
    }

    [[nodiscard]] static VwpEndpoint ipc(std::string path_or_pipe) {
        VwpEndpoint ep;
        ep.transport = TransportKind::Ipc;
        ep.ipc_path = std::move(path_or_pipe);
        return ep;
    }
};

/**
 * @brief Connection & wire framing options for VwpTransportClient.
 */
struct VwpTransportClientOptions {
    uint64_t connect_timeout_ms{5000};
    uint64_t io_timeout_ms{10000};
    bool tcp_nodelay{true};
    bool auto_handshake{false};
    std::string client_name{"vortex-cpp-client"};
    VwpEncodeOptions encode_options{};
    VwpStreamDecoderOptions decoder_options{};
};

/**
 * @brief Descriptor for a single request inside a pipelined batch call.
 */
struct VwpPipelinedRequest {
    VwpOpcode opcode{VwpOpcode::Ping};
    std::vector<uint8_t> payload;
    VwpEncodeOptions encode_options{};
    bool use_custom_encode_options{false};
};

/**
 * @brief Persistent binary VWP RPC client supporting both TCP sockets and local OS IPC
 *        (Win32 Named Pipes on Windows, AF_UNIX sockets on Linux/macOS), including
 *        pipelined multi-frame batching and typed VortexDB RPC helpers.
 */
class VwpTransportClient {
public:
    VwpTransportClient();
    ~VwpTransportClient();

    VwpTransportClient(const VwpTransportClient&) = delete;
    VwpTransportClient& operator=(const VwpTransportClient&) = delete;
    VwpTransportClient(VwpTransportClient&& other) noexcept;
    VwpTransportClient& operator=(VwpTransportClient&& other) noexcept;

    [[nodiscard]] Status connect(const VwpEndpoint& endpoint,
                                 VwpTransportClientOptions options = {});
    void close() noexcept;
    [[nodiscard]] bool is_connected() const noexcept;
    [[nodiscard]] const VwpEndpoint& endpoint() const noexcept;

    /**
     * @brief Send raw bytes directly over the underlying socket/pipe (useful for testing
     *        fragmentation, coalescing, and protocol fault injection).
     */
    [[nodiscard]] Status send_raw(std::span<const uint8_t> bytes);

    /**
     * @brief Receive and decode the next complete VWP frame from the stream.
     */
    [[nodiscard]] Status recv_frame(VwpDecodedFrame& out_frame);

    /**
     * @brief Execute a single request/response VWP roundtrip with automatic request_id matching.
     */
    [[nodiscard]] Status call(VwpOpcode opcode,
                              std::span<const uint8_t> request_payload,
                              VwpDecodedFrame& out_response,
                              const VwpEncodeOptions* override_options = nullptr);

    /**
     * @brief Send all `requests` coalesced into one pipelined wire buffer and collect
     *        all matching response frames in original request order.
     */
    [[nodiscard]] Result<std::vector<VwpDecodedFrame>> call_pipelined(
        std::span<const VwpPipelinedRequest> requests);

    // Typed VortexDB RPC Helpers
    [[nodiscard]] Result<VwpPingResponse> ping(uint64_t nonce = 0);
    [[nodiscard]] Result<VwpHandshakeResponse> handshake(
        std::string_view client_name = "vortex-cpp-client",
        uint32_t capabilities = VwpCapabilities::All);
    [[nodiscard]] Result<VwpStatsResponse> server_stats();

    [[nodiscard]] Result<uint64_t> put(uint64_t series_id,
                                       Timestamp ts,
                                       std::string_view value,
                                       uint64_t txn_id = 0,
                                       bool sync_wal = false);
    [[nodiscard]] Result<VwpGetResponse> get(
        uint64_t series_id,
        Timestamp ts,
        uint64_t txn_id = 0,
        uint64_t snapshot_sequence = (std::numeric_limits<uint64_t>::max)());
    [[nodiscard]] Result<uint64_t> remove(uint64_t series_id,
                                          Timestamp ts,
                                          uint64_t txn_id = 0,
                                          bool sync_wal = false);
    [[nodiscard]] Result<VwpBatchWriteResponse> batch_write(
        std::vector<WriteBatchOp> ops,
        uint64_t txn_id = 0,
        bool sync_wal = false);
    [[nodiscard]] Result<VwpScanResponse> scan(const VwpScanRequest& req);
    [[nodiscard]] Result<VwpRollupResponse> rollup(const VwpRollupRequest& req);
    [[nodiscard]] Result<VwpTelemetryIngestResponse> telemetry_ingest(
        uint64_t series_id,
        std::vector<DataPoint> points,
        bool use_gorilla_compression = true,
        uint64_t txn_id = 0,
        bool sync_wal = false);
    [[nodiscard]] Result<VwpVectorSearchResponse> vector_search(
        const VwpVectorSearchRequest& req);

    [[nodiscard]] Result<VwpTxnBeginResponse> txn_begin(const VwpTxnBeginRequest& req = {});
    [[nodiscard]] Result<VwpTxnCommitResponse> txn_commit(uint64_t txn_id);
    [[nodiscard]] Status txn_rollback(uint64_t txn_id);

    [[nodiscard]] uint64_t bytes_sent() const noexcept;
    [[nodiscard]] uint64_t bytes_received() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Thread-Safe Client Connection Pool
// ============================================================================

/**
 * @brief Configuration for ConnectionPool.
 */
struct ConnectionPoolConfig {
    VwpEndpoint endpoint{};
    VwpTransportClientOptions client_options{};
    size_t min_idle{1};
    size_t max_connections{16};
    uint64_t acquire_timeout_ms{5000};
    uint64_t idle_ttl_ms{60000}; ///< 0 disables idle connection expiration
    bool health_check_on_borrow{true};
};

/**
 * @brief Telemetry snapshot for ConnectionPool.
 */
struct ConnectionPoolStats {
    size_t active_connections{0};
    size_t idle_connections{0};
    size_t max_connections{0};
    uint64_t connections_created{0};
    uint64_t connections_destroyed{0};
    uint64_t total_borrows{0};
    uint64_t total_returns{0};
    uint64_t pool_hits{0};
    uint64_t pool_misses{0};
    uint64_t health_check_failures{0};
    uint64_t idle_evictions{0};
    uint64_t acquire_timeouts{0};
};

class ConnectionPool;

/**
 * @brief Move-only RAII lease over a pooled VwpTransportClient.
 *
 * Automatically returns a healthy connection back to its ConnectionPool on scope exit.
 * Call `invalidate()` if the caller observes a transport/protocol error so the pool
 * discards the broken connection instead of recycling it.
 */
class PooledConnection {
public:
    PooledConnection() noexcept = default;
    ~PooledConnection();

    PooledConnection(const PooledConnection&) = delete;
    PooledConnection& operator=(const PooledConnection&) = delete;
    PooledConnection(PooledConnection&& other) noexcept;
    PooledConnection& operator=(PooledConnection&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept { return client_ != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] VwpTransportClient* get() noexcept { return client_.get(); }
    [[nodiscard]] const VwpTransportClient* get() const noexcept { return client_.get(); }
    [[nodiscard]] VwpTransportClient* operator->() noexcept { return client_.get(); }
    [[nodiscard]] const VwpTransportClient* operator->() const noexcept { return client_.get(); }
    [[nodiscard]] VwpTransportClient& operator*() noexcept { return *client_; }
    [[nodiscard]] const VwpTransportClient& operator*() const noexcept { return *client_; }

    /**
     * @brief Mark this connection broken so it will be destroyed rather than returned to idle.
     */
    void invalidate() noexcept { broken_ = true; }

    /**
     * @brief Explicitly return (or discard, if invalidated) the leased connection now.
     */
    void release() noexcept;

private:
    friend class ConnectionPool;

    PooledConnection(ConnectionPool* pool, std::unique_ptr<VwpTransportClient> client) noexcept;

    ConnectionPool* pool_{nullptr};
    std::unique_ptr<VwpTransportClient> client_;
    bool broken_{false};
};

/**
 * @brief Thread-safe persistent TCP / IPC client connection pool supporting warm-up,
 *        bounded concurrency with timed blocking acquire(), idle TTL reaping, and
 *        automatic VWP Ping health verification.
 */
class ConnectionPool {
public:
    explicit ConnectionPool(ConnectionPoolConfig config);
    ~ConnectionPool();

    ConnectionPool(const ConnectionPool&) = delete;
    ConnectionPool& operator=(const ConnectionPool&) = delete;
    ConnectionPool(ConnectionPool&&) = delete;
    ConnectionPool& operator=(ConnectionPool&&) = delete;

    /**
     * @brief Pre-establish up to `min_idle` connections so initial borrows hit warm sockets.
     */
    [[nodiscard]] Status warm_up();

    /**
     * @brief Borrow a healthy connection from the pool, waiting up to `acquire_timeout_ms`
     *        when `max_connections` are currently checked out.
     */
    [[nodiscard]] Result<PooledConnection> acquire(
        std::optional<uint64_t> timeout_override_ms = std::nullopt);

    /**
     * @brief Proactively close and purge idle connections older than `idle_ttl_ms`.
     * @return Number of expired idle connections evicted.
     */
    size_t evict_expired_idle();

    /**
     * @brief Close all idle connections and reject future acquires.
     */
    void shutdown();

    [[nodiscard]] ConnectionPoolStats stats() const noexcept;
    [[nodiscard]] const ConnectionPoolConfig& config() const noexcept { return config_; }

private:
    friend class PooledConnection;

    struct IdleEntry {
        std::unique_ptr<VwpTransportClient> client;
        std::chrono::steady_clock::time_point last_used;
    };

    void return_connection(std::unique_ptr<VwpTransportClient> client, bool broken) noexcept;
    [[nodiscard]] bool is_expired(const IdleEntry& entry,
                                  std::chrono::steady_clock::time_point now) const noexcept;

    ConnectionPoolConfig config_{};
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<IdleEntry> idle_;

    bool closed_{false};
    size_t active_count_{0};
    size_t creating_count_{0};

    uint64_t connections_created_{0};
    uint64_t connections_destroyed_{0};
    uint64_t total_borrows_{0};
    uint64_t total_returns_{0};
    uint64_t pool_hits_{0};
    uint64_t pool_misses_{0};
    uint64_t health_check_failures_{0};
    uint64_t idle_evictions_{0};
    uint64_t acquire_timeouts_{0};
};

} // namespace vortex
