#include "vortex/server.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <mswsock.h>
#  include <windows.h>
#else
#  include <arpa/inet.h>
#  include <cerrno>
#  include <fcntl.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <sys/types.h>
#  include <sys/un.h>
#  include <unistd.h>
#  if defined(__linux__)
#    include <sys/epoll.h>
#    include <sys/eventfd.h>
#  elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
#    include <sys/event.h>
#  endif
#endif

namespace vortex {

namespace {

inline constexpr size_t kDefaultStrandBatchQuantum = 8;

uint64_t steady_now_ms() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

uint64_t steady_now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

void update_atomic_max(std::atomic<uint64_t>& target, uint64_t candidate) noexcept {
    uint64_t current = target.load(std::memory_order_relaxed);
    while (candidate > current &&
           !target.compare_exchange_weak(current, candidate, std::memory_order_relaxed)) {
    }
}

Status unwrap_vwp_response_status(const VwpDecodedFrame& frame) {
    if (frame.header.message_type == VwpMessageType::Error ||
        frame.header.status_code != StatusCode::OK) {
        VwpErrorPayload err{};
        if (!frame.payload.empty() && decode_payload(frame.payload, err).ok()) {
            const StatusCode code =
                (err.code != StatusCode::OK) ? err.code : frame.header.status_code;
            return Status(code, err.message);
        }
        return Status(frame.header.status_code != StatusCode::OK ? frame.header.status_code
                                                                 : StatusCode::IOError,
                      "Remote VWP server returned error");
    }
    return Status::OK();
}

std::string resolve_ipv4_host(std::string_view host) {
    if (host.empty() || host == "*") {
        return "0.0.0.0";
    }
    if (host == "localhost") {
        return "127.0.0.1";
    }
    return std::string(host);
}

#if defined(_WIN32)

class WinsockInitializer {
public:
    WinsockInitializer() noexcept {
        WSADATA wsa{};
        const int rc = ::WSAStartup(MAKEWORD(2, 2), &wsa);
        ok_ = (rc == 0);
        error_code_ = rc;
    }

    ~WinsockInitializer() {
        if (ok_) {
            ::WSACleanup();
        }
    }

    [[nodiscard]] bool ok() const noexcept { return ok_; }
    [[nodiscard]] int error_code() const noexcept { return error_code_; }

private:
    bool ok_{false};
    int error_code_{0};
};

Status ensure_winsock() {
    static WinsockInitializer init;
    if (!init.ok()) {
        return Status::IOError("WSAStartup failed with code " +
                               std::to_string(init.error_code()));
    }
    return Status::OK();
}

std::wstring utf8_to_wide(std::string_view utf8) {
    if (utf8.empty()) {
        return {};
    }
    const int needed = ::MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) {
        return {};
    }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    ::MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), needed);
    return out;
}

std::string format_peer_ipv4(SOCKET sock) {
    sockaddr_in peer{};
    int len = static_cast<int>(sizeof(peer));
    if (::getpeername(sock, reinterpret_cast<sockaddr*>(&peer), &len) != 0) {
        return "tcp://unknown";
    }
    char ip[INET_ADDRSTRLEN] = {};
    if (::inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof(ip)) == nullptr) {
        return "tcp://unknown";
    }
    return std::string(ip) + ":" + std::to_string(ntohs(peer.sin_port));
}

#else // POSIX

bool set_fd_nonblocking_cloexec(int fd) noexcept {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        return false;
    }
    int fdflags = ::fcntl(fd, F_GETFD, 0);
    if (fdflags >= 0) {
        (void)::fcntl(fd, F_SETFD, fdflags | FD_CLOEXEC);
    }
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    return true;
}

std::string format_peer_ipv4(const sockaddr_in& peer) {
    char ip[INET_ADDRSTRLEN] = {};
    if (::inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof(ip)) == nullptr) {
        return "tcp://unknown";
    }
    return std::string(ip) + ":" + std::to_string(ntohs(peer.sin_port));
}

void set_posix_socket_timeouts(int fd, uint64_t timeout_ms) noexcept {
    struct timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeout_ms / 1000ULL);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000ULL) * 1000ULL);
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

#endif

} // namespace

// ============================================================================
// Platform Helpers
// ============================================================================

AsyncIoBackend active_async_io_backend() noexcept {
#if defined(_WIN32)
    return AsyncIoBackend::Win32Iocp;
#elif defined(__linux__)
    return AsyncIoBackend::LinuxEpoll;
#else
    return AsyncIoBackend::MacOsKqueue;
#endif
}

const char* async_io_backend_name(AsyncIoBackend backend) noexcept {
    switch (backend) {
        case AsyncIoBackend::Win32Iocp:   return "Win32-IOCP";
        case AsyncIoBackend::LinuxEpoll:  return "Linux-epoll";
        case AsyncIoBackend::MacOsKqueue: return "macOS-kqueue";
        default:                          return "Unknown";
    }
}

const char* transport_kind_name(TransportKind kind) noexcept {
    switch (kind) {
        case TransportKind::Tcp: return "TCP";
        case TransportKind::Ipc: return "IPC";
        default:                 return "Unknown";
    }
}

std::string normalize_ipc_endpoint(std::string_view endpoint) {
    if (endpoint.empty()) {
        return {};
    }
#if defined(_WIN32)
    constexpr std::string_view kPipePrefix = R"(\\.\pipe\)";
    if (endpoint.size() >= kPipePrefix.size() &&
        endpoint.substr(0, kPipePrefix.size()) == kPipePrefix) {
        return std::string(endpoint);
    }
    std::string sanitized;
    sanitized.reserve(kPipePrefix.size() + endpoint.size());
    sanitized.append(kPipePrefix);
    for (char ch : endpoint) {
        if (ch == '/' || ch == '\\' || ch == ':') {
            sanitized.push_back('_');
        } else {
            sanitized.push_back(ch);
        }
    }
    return sanitized;
#else
    return std::string(endpoint);
#endif
}

// ============================================================================
// WorkerThreadPool Implementation
// ============================================================================

WorkerThreadPool::WorkerThreadPool(size_t num_threads, size_t max_queue_size)
    : max_queue_size_(max_queue_size) {
    size_t count = num_threads;
    if (count == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        count = hw >= 2 ? static_cast<size_t>(hw) : 2u;
    }
    workers_.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        workers_.emplace_back(&WorkerThreadPool::worker_loop, this);
    }
}

WorkerThreadPool::~WorkerThreadPool() {
    shutdown(true);
}

Status WorkerThreadPool::submit(std::function<void()> task) {
    if (!task) {
        return Status::InvalidArgument("Cannot submit empty task to WorkerThreadPool");
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            tasks_rejected_.fetch_add(1, std::memory_order_relaxed);
            return Status::Aborted("WorkerThreadPool is shutting down");
        }
        if (max_queue_size_ > 0 && queue_.size() >= max_queue_size_) {
            tasks_rejected_.fetch_add(1, std::memory_order_relaxed);
            return Status::Aborted("WorkerThreadPool queue capacity reached");
        }
        queue_.push_back(std::move(task));
        if (queue_.size() > peak_queue_depth_) {
            peak_queue_depth_ = queue_.size();
        }
        tasks_submitted_.fetch_add(1, std::memory_order_relaxed);
    }
    work_cv_.notify_one();
    return Status::OK();
}

void WorkerThreadPool::wait_idle() {
    std::unique_lock<std::mutex> lock(mutex_);
    idle_cv_.wait(lock, [this]() {
        return queue_.empty() && active_workers_ == 0;
    });
}

void WorkerThreadPool::shutdown(bool drain) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_ && workers_.empty()) {
            return;
        }
        stopping_ = true;
        drain_on_stop_ = drain;
        if (!drain) {
            queue_.clear();
        }
    }
    work_cv_.notify_all();

    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers_.clear();
    idle_cv_.notify_all();
}

bool WorkerThreadPool::is_running() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return !stopping_ && !workers_.empty();
}

ThreadPoolStats WorkerThreadPool::stats() const noexcept {
    ThreadPoolStats s{};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        s.worker_count = workers_.size();
        s.active_workers = active_workers_;
        s.queued_tasks = queue_.size();
        s.peak_queued_tasks = peak_queue_depth_;
    }
    s.tasks_submitted = tasks_submitted_.load(std::memory_order_relaxed);
    s.tasks_completed = tasks_completed_.load(std::memory_order_relaxed);
    s.tasks_rejected = tasks_rejected_.load(std::memory_order_relaxed);
    s.total_exec_time_ns = total_exec_time_ns_.load(std::memory_order_relaxed);
    return s;
}

void WorkerThreadPool::worker_loop() {
    for (;;) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait(lock, [this]() {
                return !queue_.empty() || stopping_;
            });
            if (queue_.empty()) {
                if (stopping_) {
                    return;
                }
                continue;
            }
            if (stopping_ && !drain_on_stop_) {
                return;
            }
            task = std::move(queue_.front());
            queue_.pop_front();
            ++active_workers_;
        }

        const uint64_t t0 = steady_now_ns();
        try {
            task();
        } catch (...) {
            // Never let a task exception terminate a pool worker thread.
        }
        const uint64_t elapsed = steady_now_ns() - t0;
        total_exec_time_ns_.fetch_add(elapsed, std::memory_order_relaxed);
        tasks_completed_.fetch_add(1, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            --active_workers_;
            if (queue_.empty() && active_workers_ == 0) {
                idle_cv_.notify_all();
            }
        }
    }
}

// ============================================================================
// AsyncServer::Impl — Native Win32 IOCP / Linux epoll / macOS kqueue Reactor
// ============================================================================

struct AsyncServer::Impl {
    struct Connection {
        uint64_t id{0};
        TransportKind transport{TransportKind::Tcp};
        std::string peer_address;

#if defined(_WIN32)
        SOCKET sock{INVALID_SOCKET};
        HANDLE pipe_handle{INVALID_HANDLE_VALUE};
        bool recv_pending{false};
        bool send_pending{false};
#else
        int fd{-1};
        bool write_armed{false};
#endif

        std::atomic<uint64_t> last_activity_ms{0};

        // Strand & I/O buffer state protected by state_mutex
        std::mutex state_mutex;
        std::deque<std::vector<uint8_t>> inbound_chunks;
        std::vector<uint8_t> outbound_buf;
        size_t outbound_offset{0};
        bool dispatch_in_flight{false};
        bool write_wakeup_queued{false};
        bool close_after_flush{false};
        bool closing{false};
        bool sessions_cleaned{false};
        bool disconnect_notified{false};

        // Owned exclusively by the active serialized strand task
        VwpStreamDecoder decoder;

        explicit Connection(const VwpStreamDecoderOptions& dec_opts)
            : decoder(dec_opts) {}
    };

#if defined(_WIN32)
    enum class IocpOp : uint8_t {
        TcpAccept = 1,
        PipeAccept = 2,
        Recv = 3,
        Send = 4
    };

    struct IocpContext {
        OVERLAPPED ov{};
        IocpOp op{IocpOp::Recv};
        std::shared_ptr<Connection> conn;
        SOCKET accept_sock{INVALID_SOCKET};
        HANDLE accept_pipe{INVALID_HANDLE_VALUE};
        std::vector<uint8_t> buf;
        size_t send_offset{0};
        WSABUF wsabuf{};
        DWORD wsa_bytes{0};
        DWORD wsa_flags{0};
        bool immediate_pipe_connected{false};
    };

    static constexpr ULONG_PTR kIocpKeyWakeup = 1;
    static constexpr size_t kPipeAcceptBacklog = 4;
    static constexpr DWORD kAcceptAddrLen = static_cast<DWORD>(sizeof(sockaddr_storage) + 16);
#endif

#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    static constexpr uintptr_t kKqueueWakeupIdent = 0x56545857ULL; // "VTXW"
#endif

    VortexDB* db_{nullptr};
    std::unique_ptr<VwpEngineDispatcher> owned_dispatcher_;
    VwpEngineDispatcher* dispatcher_{nullptr};
    VwpRouter* router_{nullptr};
    AsyncServerConfig config_{};

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint16_t> bound_tcp_port_{0};
    std::string bound_ipc_endpoint_;
    mutable std::mutex lifecycle_mutex_;

    std::unique_ptr<WorkerThreadPool> worker_pool_;
    std::thread reactor_thread_;

    // Reactor-thread-owned connection registry
    std::unordered_map<uint64_t, std::shared_ptr<Connection>> connections_;
    uint64_t next_conn_id_{1};

    // Cross-thread reactor wakeup queue
    std::mutex wakeup_mutex_;
    std::vector<uint64_t> pending_write_ids_;

    // Platform handles
#if defined(_WIN32)
    HANDLE iocp_{nullptr};
    SOCKET tcp_listen_sock_{INVALID_SOCKET};
    LPFN_ACCEPTEX accept_ex_{nullptr};
    std::wstring pipe_wname_;
    std::vector<HANDLE> pending_pipe_accepts_;
    std::vector<SOCKET> pending_tcp_accepts_;
    size_t pending_iocp_ops_{0};
#elif defined(__linux__)
    int epoll_fd_{-1};
    int wakeup_fd_{-1};
    int tcp_listen_fd_{-1};
    int ipc_listen_fd_{-1};
    bool ipc_socket_created_{false};
#else
    int kqueue_fd_{-1};
    int tcp_listen_fd_{-1};
    int ipc_listen_fd_{-1};
    bool ipc_socket_created_{false};
#endif

    // Telemetry counters
    std::atomic<uint64_t> active_connections_{0};
    std::atomic<uint64_t> peak_connections_{0};
    std::atomic<uint64_t> total_connections_accepted_{0};
    std::atomic<uint64_t> total_connections_closed_{0};
    std::atomic<uint64_t> tcp_connections_accepted_{0};
    std::atomic<uint64_t> ipc_connections_accepted_{0};
    std::atomic<uint64_t> connections_rejected_limit_{0};
    std::atomic<uint64_t> connections_closed_idle_{0};
    std::atomic<uint64_t> connections_closed_protocol_error_{0};

    std::atomic<uint64_t> frames_processed_{0};
    std::atomic<uint64_t> requests_dispatched_{0};
    std::atomic<uint64_t> responses_sent_{0};
    std::atomic<uint64_t> bytes_received_{0};
    std::atomic<uint64_t> bytes_sent_{0};
    std::atomic<uint64_t> sessions_rolled_back_{0};

    Impl(VortexDB* db,
         VwpEngineDispatcher* dispatcher,
         VwpRouter* router,
         AsyncServerConfig cfg)
        : db_(db),
          dispatcher_(dispatcher),
          router_(router),
          config_(std::move(cfg)) {
        if (config_.read_buffer_size == 0) {
            config_.read_buffer_size = 16384;
        }
        if (config_.tcp_backlog <= 0) {
            config_.tcp_backlog = 128;
        }
        if (config_.max_connections == 0) {
            config_.max_connections = 1024;
        }
    }

    ~Impl() {
        stop();
    }

    // ------------------------------------------------------------------------
    // Cross-Platform Strand Dispatch & Session Cleanup
    // ------------------------------------------------------------------------

    void cleanup_connection_sessions(const std::shared_ptr<Connection>& conn) {
        bool should_clean = false;
        {
            std::lock_guard<std::mutex> lock(conn->state_mutex);
            if (!conn->sessions_cleaned) {
                conn->sessions_cleaned = true;
                should_clean = true;
            }
        }
        if (should_clean && dispatcher_ != nullptr) {
            const size_t rolled = dispatcher_->close_connection_sessions(conn->id);
            if (rolled > 0) {
                sessions_rolled_back_.fetch_add(
                    static_cast<uint64_t>(rolled), std::memory_order_relaxed);
            }
        }
    }

    void notify_disconnect_once(const std::shared_ptr<Connection>& conn) {
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> lock(conn->state_mutex);
            if (!conn->disconnect_notified) {
                conn->disconnect_notified = true;
                should_notify = true;
            }
        }
        if (should_notify && config_.on_disconnect) {
            ConnectionInfo info{conn->id, conn->transport, conn->peer_address};
            config_.on_disconnect(info);
        }
    }

    void queue_write_wakeup(const std::shared_ptr<Connection>& conn) {
        // Caller holds conn->state_mutex
        if (!conn->write_wakeup_queued) {
            conn->write_wakeup_queued = true;
            {
                std::lock_guard<std::mutex> wlock(wakeup_mutex_);
                pending_write_ids_.push_back(conn->id);
            }
            signal_wakeup();
        }
    }

    void enqueue_inbound_data(const std::shared_ptr<Connection>& conn,
                              std::vector<uint8_t>&& chunk) {
        if (chunk.empty()) {
            return;
        }
        bool should_schedule = false;
        {
            std::lock_guard<std::mutex> lock(conn->state_mutex);
            if (conn->closing || conn->close_after_flush) {
                return;
            }
            conn->inbound_chunks.push_back(std::move(chunk));
            if (!conn->dispatch_in_flight) {
                conn->dispatch_in_flight = true;
                should_schedule = true;
            }
        }
        if (should_schedule) {
            schedule_strand(conn);
        }
    }

    void schedule_strand(const std::shared_ptr<Connection>& conn) {
        if (!worker_pool_) {
            std::lock_guard<std::mutex> lock(conn->state_mutex);
            conn->dispatch_in_flight = false;
            return;
        }
        Status st = worker_pool_->submit([this, conn]() {
            run_connection_strand(conn);
        });
        if (!st.ok()) {
            bool need_cleanup = false;
            {
                std::lock_guard<std::mutex> lock(conn->state_mutex);
                conn->dispatch_in_flight = false;
                if (conn->closing) {
                    need_cleanup = true;
                } else {
                    conn->close_after_flush = true;
                    queue_write_wakeup(conn);
                }
            }
            if (need_cleanup) {
                cleanup_connection_sessions(conn);
            }
        }
    }

    void run_connection_strand(const std::shared_ptr<Connection>& conn) {
        for (size_t iter = 0; iter < kDefaultStrandBatchQuantum; ++iter) {
            std::deque<std::vector<uint8_t>> local_chunks;
            {
                std::lock_guard<std::mutex> lock(conn->state_mutex);
                if (conn->closing) {
                    conn->dispatch_in_flight = false;
                    break;
                }
                if (conn->inbound_chunks.empty()) {
                    conn->dispatch_in_flight = false;
                    return;
                }
                local_chunks.swap(conn->inbound_chunks);
            }

            std::vector<uint8_t> response_bytes;
            bool protocol_error = false;
            uint64_t total_frames = 0;

            for (const auto& chunk : local_chunks) {
                size_t frames = 0;
                Status st = router_->process_stream_chunk(
                    conn->decoder, chunk, response_bytes, conn->id, &frames);
                total_frames += static_cast<uint64_t>(frames);
                if (!st.ok()) {
                    connections_closed_protocol_error_.fetch_add(
                        1, std::memory_order_relaxed);
                    // Emit a structured VWP error envelope before tearing down the bad stream
                    std::vector<uint8_t> err_payload;
                    encode_payload(VwpErrorPayload{st.code(), std::string(st.message())},
                                   err_payload);
                    (void)encode_vwp_frame(VwpMessageType::Error,
                                           VwpOpcode::Error,
                                           0,
                                           st.code(),
                                           err_payload,
                                           response_bytes,
                                           config_.response_options,
                                           true);
                    protocol_error = true;
                    break;
                }
            }

            if (total_frames > 0) {
                frames_processed_.fetch_add(total_frames, std::memory_order_relaxed);
                requests_dispatched_.fetch_add(total_frames, std::memory_order_relaxed);
                responses_sent_.fetch_add(total_frames, std::memory_order_relaxed);
            }

            bool need_resubmit = false;
            bool need_cleanup = false;
            {
                std::lock_guard<std::mutex> lock(conn->state_mutex);
                if (conn->closing) {
                    conn->dispatch_in_flight = false;
                    need_cleanup = true;
                } else {
                    if (!response_bytes.empty()) {
                        const size_t pending =
                            conn->outbound_buf.size() - conn->outbound_offset;
                        if (config_.max_pending_write_bytes > 0 &&
                            pending + response_bytes.size() >
                                config_.max_pending_write_bytes) {
                            conn->close_after_flush = true;
                        } else {
                            if (conn->outbound_offset > 0 &&
                                conn->outbound_offset == conn->outbound_buf.size()) {
                                conn->outbound_buf.clear();
                                conn->outbound_offset = 0;
                            }
                            conn->outbound_buf.insert(conn->outbound_buf.end(),
                                                      response_bytes.begin(),
                                                      response_bytes.end());
                        }
                    }

                    if (protocol_error) {
                        conn->close_after_flush = true;
                    }

                    if (!response_bytes.empty() || conn->close_after_flush) {
                        conn->last_activity_ms.store(
                            steady_now_ms(), std::memory_order_relaxed);
                        queue_write_wakeup(conn);
                    }

                    if (protocol_error || conn->close_after_flush ||
                        conn->inbound_chunks.empty()) {
                        conn->dispatch_in_flight = false;
                        return;
                    }

                    if (iter + 1 == kDefaultStrandBatchQuantum) {
                        // Yield fairly back to WorkerThreadPool so other connections progress
                        need_resubmit = true;
                    }
                }
            }

            if (need_cleanup) {
                cleanup_connection_sessions(conn);
                return;
            }
            if (need_resubmit) {
                schedule_strand(conn);
                return;
            }
        }

        // Reached here if conn->closing became true at loop start
        cleanup_connection_sessions(conn);
    }

    // ------------------------------------------------------------------------
    // Platform-Specific Reactor Implementations
    // ------------------------------------------------------------------------

#if defined(_WIN32)
    void signal_wakeup() noexcept {
        if (iocp_ != nullptr) {
            ::PostQueuedCompletionStatus(iocp_, 0, kIocpKeyWakeup, nullptr);
        }
    }

    Status init_platform() {
        Status ws = ensure_winsock();
        if (!ws.ok()) {
            return ws;
        }

        iocp_ = ::CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (iocp_ == nullptr) {
            return Status::IOError("CreateIoCompletionPort failed (error " +
                                   std::to_string(::GetLastError()) + ")");
        }

        if (config_.enable_tcp) {
            Status st = init_tcp_listener_win32();
            if (!st.ok()) {
                cleanup_platform_handles();
                return st;
            }
        }

        if (config_.enable_ipc) {
            Status st = init_ipc_listener_win32();
            if (!st.ok()) {
                cleanup_platform_handles();
                return st;
            }
        }

        return Status::OK();
    }

    Status init_tcp_listener_win32() {
        tcp_listen_sock_ = ::WSASocketW(
            AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_OVERLAPPED);
        if (tcp_listen_sock_ == INVALID_SOCKET) {
            return Status::IOError("WSASocketW failed (WSA error " +
                                   std::to_string(::WSAGetLastError()) + ")");
        }

        if (config_.reuse_address) {
            BOOL opt = TRUE;
            ::setsockopt(tcp_listen_sock_,
                         SOL_SOCKET,
                         SO_REUSEADDR,
                         reinterpret_cast<const char*>(&opt),
                         sizeof(opt));
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(config_.tcp_port);
        const std::string resolved = resolve_ipv4_host(config_.tcp_host);
        if (resolved == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, resolved.c_str(), &addr.sin_addr) != 1) {
            return Status::InvalidArgument("Invalid IPv4 tcp_host: " + config_.tcp_host);
        }

        if (::bind(tcp_listen_sock_,
                   reinterpret_cast<const sockaddr*>(&addr),
                   static_cast<int>(sizeof(addr))) == SOCKET_ERROR) {
            return Status::IOError("bind() failed on " + resolved + ":" +
                                   std::to_string(config_.tcp_port) + " (WSA error " +
                                   std::to_string(::WSAGetLastError()) + ")");
        }

        if (::listen(tcp_listen_sock_, config_.tcp_backlog) == SOCKET_ERROR) {
            return Status::IOError("listen() failed (WSA error " +
                                   std::to_string(::WSAGetLastError()) + ")");
        }

        sockaddr_in bound{};
        int bound_len = static_cast<int>(sizeof(bound));
        if (::getsockname(tcp_listen_sock_,
                          reinterpret_cast<sockaddr*>(&bound),
                          &bound_len) == 0) {
            bound_tcp_port_.store(ntohs(bound.sin_port), std::memory_order_release);
        } else {
            bound_tcp_port_.store(config_.tcp_port, std::memory_order_release);
        }

        if (::CreateIoCompletionPort(
                reinterpret_cast<HANDLE>(tcp_listen_sock_), iocp_, 0, 0) == nullptr) {
            return Status::IOError("Failed to bind TCP listen socket to IOCP (error " +
                                   std::to_string(::GetLastError()) + ")");
        }

        GUID accept_guid = WSAID_ACCEPTEX;
        DWORD bytes = 0;
        if (::WSAIoctl(tcp_listen_sock_,
                       SIO_GET_EXTENSION_FUNCTION_POINTER,
                       &accept_guid,
                       sizeof(accept_guid),
                       &accept_ex_,
                       sizeof(accept_ex_),
                       &bytes,
                       nullptr,
                       nullptr) == SOCKET_ERROR ||
            accept_ex_ == nullptr) {
            return Status::IOError("Failed to load AcceptEx function pointer (WSA error " +
                                   std::to_string(::WSAGetLastError()) + ")");
        }

        return post_tcp_accept_win32();
    }

    Status post_tcp_accept_win32() {
        if (tcp_listen_sock_ == INVALID_SOCKET || stop_requested_.load(std::memory_order_acquire)) {
            return Status::OK();
        }
        SOCKET accept_sock = ::WSASocketW(
            AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_OVERLAPPED);
        if (accept_sock == INVALID_SOCKET) {
            return Status::IOError("Failed to create AcceptEx socket (WSA error " +
                                   std::to_string(::WSAGetLastError()) + ")");
        }

        auto* ctx = new IocpContext();
        ctx->op = IocpOp::TcpAccept;
        ctx->accept_sock = accept_sock;
        ctx->buf.resize(static_cast<size_t>(kAcceptAddrLen) * 2u);

        pending_tcp_accepts_.push_back(accept_sock);
        ++pending_iocp_ops_;

        DWORD received = 0;
        const BOOL ok = accept_ex_(tcp_listen_sock_,
                                   accept_sock,
                                   ctx->buf.data(),
                                   0,
                                   kAcceptAddrLen,
                                   kAcceptAddrLen,
                                   &received,
                                   &ctx->ov);
        if (!ok) {
            const int err = ::WSAGetLastError();
            if (err != WSA_IO_PENDING) {
                --pending_iocp_ops_;
                auto it = std::find(
                    pending_tcp_accepts_.begin(), pending_tcp_accepts_.end(), accept_sock);
                if (it != pending_tcp_accepts_.end()) {
                    pending_tcp_accepts_.erase(it);
                }
                ::closesocket(accept_sock);
                delete ctx;
                return Status::IOError("AcceptEx failed (WSA error " + std::to_string(err) + ")");
            }
        }
        return Status::OK();
    }

    Status init_ipc_listener_win32() {
        if (config_.ipc_endpoint.empty()) {
            return Status::InvalidArgument("IPC enabled but ipc_endpoint is empty");
        }
        bound_ipc_endpoint_ = normalize_ipc_endpoint(config_.ipc_endpoint);
        pipe_wname_ = utf8_to_wide(bound_ipc_endpoint_);
        if (pipe_wname_.empty()) {
            return Status::InvalidArgument("Failed to encode IPC pipe name to UTF-16");
        }
        for (size_t i = 0; i < kPipeAcceptBacklog; ++i) {
            Status st = post_pipe_accept_win32();
            if (!st.ok()) {
                return st;
            }
        }
        return Status::OK();
    }

    Status post_pipe_accept_win32() {
        if (pipe_wname_.empty() || stop_requested_.load(std::memory_order_acquire)) {
            return Status::OK();
        }
        HANDLE hPipe = ::CreateNamedPipeW(
            pipe_wname_.c_str(),
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
            PIPE_UNLIMITED_INSTANCES,
            65536,
            65536,
            0,
            nullptr);
        if (hPipe == INVALID_HANDLE_VALUE) {
            return Status::IOError("CreateNamedPipeW failed on " + bound_ipc_endpoint_ +
                                   " (error " + std::to_string(::GetLastError()) + ")");
        }

        if (::CreateIoCompletionPort(hPipe, iocp_, 0, 0) == nullptr) {
            const DWORD err = ::GetLastError();
            ::CloseHandle(hPipe);
            return Status::IOError("Failed to associate Named Pipe with IOCP (error " +
                                   std::to_string(err) + ")");
        }

        auto* ctx = new IocpContext();
        ctx->op = IocpOp::PipeAccept;
        ctx->accept_pipe = hPipe;
        pending_pipe_accepts_.push_back(hPipe);
        ++pending_iocp_ops_;

        const BOOL ok = ::ConnectNamedPipe(hPipe, &ctx->ov);
        if (!ok) {
            const DWORD err = ::GetLastError();
            if (err == ERROR_IO_PENDING) {
                return Status::OK();
            }
            if (err == ERROR_PIPE_CONNECTED) {
                ctx->immediate_pipe_connected = true;
                ::PostQueuedCompletionStatus(iocp_, 0, 0, &ctx->ov);
                return Status::OK();
            }
            --pending_iocp_ops_;
            auto it = std::find(
                pending_pipe_accepts_.begin(), pending_pipe_accepts_.end(), hPipe);
            if (it != pending_pipe_accepts_.end()) {
                pending_pipe_accepts_.erase(it);
            }
            ::CloseHandle(hPipe);
            delete ctx;
            return Status::IOError("ConnectNamedPipe failed (error " +
                                   std::to_string(err) + ")");
        }
        // Overlapped ConnectNamedPipe succeeded synchronously; manually trigger completion
        ctx->immediate_pipe_connected = true;
        ::PostQueuedCompletionStatus(iocp_, 0, 0, &ctx->ov);
        return Status::OK();
    }

    void post_recv_win32(const std::shared_ptr<Connection>& conn) {
        if (conn->recv_pending) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(conn->state_mutex);
            if (conn->closing || conn->close_after_flush) {
                return;
            }
        }

        auto* ctx = new IocpContext();
        ctx->op = IocpOp::Recv;
        ctx->conn = conn;
        ctx->buf.resize(config_.read_buffer_size);

        conn->recv_pending = true;
        ++pending_iocp_ops_;

        if (conn->transport == TransportKind::Tcp) {
            ctx->wsabuf.buf = reinterpret_cast<CHAR*>(ctx->buf.data());
            ctx->wsabuf.len = static_cast<ULONG>(ctx->buf.size());
            ctx->wsa_flags = 0;
            const int rc = ::WSARecv(
                conn->sock, &ctx->wsabuf, 1, &ctx->wsa_bytes, &ctx->wsa_flags, &ctx->ov, nullptr);
            if (rc == SOCKET_ERROR && ::WSAGetLastError() != WSA_IO_PENDING) {
                --pending_iocp_ops_;
                conn->recv_pending = false;
                delete ctx;
                close_connection_win32(conn, false);
            }
        } else {
            const BOOL ok = ::ReadFile(conn->pipe_handle,
                                       ctx->buf.data(),
                                       static_cast<DWORD>(ctx->buf.size()),
                                       nullptr,
                                       &ctx->ov);
            if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
                --pending_iocp_ops_;
                conn->recv_pending = false;
                delete ctx;
                close_connection_win32(conn, false);
            }
        }
    }

    void flush_connection_writes_win32(std::shared_ptr<Connection> conn) {
        if (conn->send_pending) {
            return;
        }

        std::vector<uint8_t> to_send;
        bool should_close = false;
        {
            std::lock_guard<std::mutex> lock(conn->state_mutex);
            conn->write_wakeup_queued = false;
            if (conn->closing) {
                return;
            }
            const size_t avail = conn->outbound_buf.size() - conn->outbound_offset;
            if (avail > 0) {
                to_send.assign(conn->outbound_buf.begin() +
                                   static_cast<std::ptrdiff_t>(conn->outbound_offset),
                               conn->outbound_buf.end());
                conn->outbound_buf.clear();
                conn->outbound_offset = 0;
            } else if (conn->close_after_flush) {
                should_close = true;
            }
        }

        if (should_close) {
            close_connection_win32(conn, false);
            return;
        }
        if (to_send.empty()) {
            return;
        }

        auto* ctx = new IocpContext();
        ctx->op = IocpOp::Send;
        ctx->conn = conn;
        ctx->buf = std::move(to_send);
        ctx->send_offset = 0;
        issue_send_ctx_win32(ctx);
    }

    void issue_send_ctx_win32(IocpContext* ctx) {
        auto conn = ctx->conn;
        const size_t remaining = ctx->buf.size() - ctx->send_offset;
        if (remaining == 0) {
            delete ctx;
            return;
        }
        const size_t slice_len = (std::min<size_t>)(remaining, 1024u * 1024u);

        conn->send_pending = true;
        ++pending_iocp_ops_;

        if (conn->transport == TransportKind::Tcp) {
            ctx->wsabuf.buf = reinterpret_cast<CHAR*>(ctx->buf.data() + ctx->send_offset);
            ctx->wsabuf.len = static_cast<ULONG>(slice_len);
            const int rc = ::WSASend(
                conn->sock, &ctx->wsabuf, 1, &ctx->wsa_bytes, 0, &ctx->ov, nullptr);
            if (rc == SOCKET_ERROR && ::WSAGetLastError() != WSA_IO_PENDING) {
                --pending_iocp_ops_;
                conn->send_pending = false;
                delete ctx;
                close_connection_win32(conn, false);
            }
        } else {
            const BOOL ok = ::WriteFile(conn->pipe_handle,
                                        ctx->buf.data() + ctx->send_offset,
                                        static_cast<DWORD>(slice_len),
                                        nullptr,
                                        &ctx->ov);
            if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
                --pending_iocp_ops_;
                conn->send_pending = false;
                delete ctx;
                close_connection_win32(conn, false);
            }
        }
    }

    void close_connection_win32(std::shared_ptr<Connection> conn, bool idle_timeout) {
        bool first_close = false;
        bool in_flight = false;
        {
            std::lock_guard<std::mutex> lock(conn->state_mutex);
            if (!conn->closing) {
                conn->closing = true;
                first_close = true;
            }
            in_flight = conn->dispatch_in_flight;
        }

        if (!first_close) {
            return;
        }

        if (idle_timeout) {
            connections_closed_idle_.fetch_add(1, std::memory_order_relaxed);
        }

        if (conn->transport == TransportKind::Tcp) {
            if (conn->sock != INVALID_SOCKET) {
                ::CancelIoEx(reinterpret_cast<HANDLE>(conn->sock), nullptr);
                ::shutdown(conn->sock, SD_BOTH);
                ::closesocket(conn->sock);
                conn->sock = INVALID_SOCKET;
            }
        } else {
            if (conn->pipe_handle != INVALID_HANDLE_VALUE) {
                ::CancelIoEx(conn->pipe_handle, nullptr);
                ::DisconnectNamedPipe(conn->pipe_handle);
                ::CloseHandle(conn->pipe_handle);
                conn->pipe_handle = INVALID_HANDLE_VALUE;
            }
        }

        connections_.erase(conn->id);
        active_connections_.fetch_sub(1, std::memory_order_relaxed);
        total_connections_closed_.fetch_add(1, std::memory_order_relaxed);

        if (!in_flight) {
            cleanup_connection_sessions(conn);
        }
        notify_disconnect_once(conn);
    }

    void accept_new_connection_win32(TransportKind transport,
                                     SOCKET sock,
                                     HANDLE pipe_handle,
                                     std::string peer) {
        if (connections_.size() >= config_.max_connections) {
            connections_rejected_limit_.fetch_add(1, std::memory_order_relaxed);
            if (transport == TransportKind::Tcp && sock != INVALID_SOCKET) {
                ::closesocket(sock);
            } else if (transport == TransportKind::Ipc &&
                       pipe_handle != INVALID_HANDLE_VALUE) {
                ::DisconnectNamedPipe(pipe_handle);
                ::CloseHandle(pipe_handle);
            }
            return;
        }

        if (transport == TransportKind::Tcp) {
            if (config_.tcp_nodelay) {
                BOOL one = TRUE;
                ::setsockopt(sock,
                             IPPROTO_TCP,
                             TCP_NODELAY,
                             reinterpret_cast<const char*>(&one),
                             sizeof(one));
            }
            if (::CreateIoCompletionPort(
                    reinterpret_cast<HANDLE>(sock), iocp_, 0, 0) == nullptr) {
                ::closesocket(sock);
                return;
            }
        }

        auto conn = std::make_shared<Connection>(config_.decoder_options);
        conn->id = next_conn_id_++;
        conn->transport = transport;
        conn->peer_address = std::move(peer);
        conn->sock = sock;
        conn->pipe_handle = pipe_handle;
        conn->last_activity_ms.store(steady_now_ms(), std::memory_order_relaxed);

        connections_.emplace(conn->id, conn);
        const uint64_t active =
            active_connections_.fetch_add(1, std::memory_order_relaxed) + 1;
        update_atomic_max(peak_connections_, active);
        total_connections_accepted_.fetch_add(1, std::memory_order_relaxed);
        if (transport == TransportKind::Tcp) {
            tcp_connections_accepted_.fetch_add(1, std::memory_order_relaxed);
        } else {
            ipc_connections_accepted_.fetch_add(1, std::memory_order_relaxed);
        }

        if (config_.on_connect) {
            ConnectionInfo info{conn->id, conn->transport, conn->peer_address};
            config_.on_connect(info);
        }

        post_recv_win32(conn);
    }

    void process_wakeups_win32() {
        std::vector<uint64_t> ids;
        {
            std::lock_guard<std::mutex> lock(wakeup_mutex_);
            ids.swap(pending_write_ids_);
        }
        for (uint64_t id : ids) {
            auto it = connections_.find(id);
            if (it != connections_.end()) {
                auto conn = it->second;
                flush_connection_writes_win32(std::move(conn));
            }
        }
    }

    void sweep_idle_connections_win32(uint64_t now_ms) {
        if (config_.idle_timeout_ms == 0 || connections_.empty()) {
            return;
        }
        std::vector<std::shared_ptr<Connection>> expired;
        for (const auto& [id, conn] : connections_) {
            (void)id;
            const uint64_t last = conn->last_activity_ms.load(std::memory_order_relaxed);
            if (now_ms >= last && (now_ms - last) >= config_.idle_timeout_ms) {
                expired.push_back(conn);
            }
        }
        for (const auto& conn : expired) {
            close_connection_win32(conn, true);
        }
    }

    void reactor_loop() {
        uint64_t last_sweep_ms = steady_now_ms();
        const DWORD poll_ms =
            (config_.idle_timeout_ms > 0)
                ? static_cast<DWORD>((std::min<uint64_t>)(50ULL, config_.idle_timeout_ms / 2 + 1))
                : 100u;

        while (!stop_requested_.load(std::memory_order_acquire)) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED ov = nullptr;
            const BOOL ok = ::GetQueuedCompletionStatus(iocp_, &bytes, &key, &ov, poll_ms);

            if (ov == nullptr) {
                if (key == kIocpKeyWakeup) {
                    process_wakeups_win32();
                }
            } else {
                auto* ctx = reinterpret_cast<IocpContext*>(ov);
                --pending_iocp_ops_;

                switch (ctx->op) {
                    case IocpOp::TcpAccept: {
                        SOCKET accepted = ctx->accept_sock;
                        auto it = std::find(pending_tcp_accepts_.begin(),
                                            pending_tcp_accepts_.end(),
                                            accepted);
                        if (it != pending_tcp_accepts_.end()) {
                            pending_tcp_accepts_.erase(it);
                        }
                        delete ctx;

                        if (ok && tcp_listen_sock_ != INVALID_SOCKET &&
                            !stop_requested_.load(std::memory_order_acquire)) {
                            ::setsockopt(accepted,
                                         SOL_SOCKET,
                                         SO_UPDATE_ACCEPT_CONTEXT,
                                         reinterpret_cast<const char*>(&tcp_listen_sock_),
                                         sizeof(tcp_listen_sock_));
                            accept_new_connection_win32(TransportKind::Tcp,
                                                        accepted,
                                                        INVALID_HANDLE_VALUE,
                                                        format_peer_ipv4(accepted));
                        } else if (accepted != INVALID_SOCKET) {
                            ::closesocket(accepted);
                        }
                        if (!stop_requested_.load(std::memory_order_acquire)) {
                            (void)post_tcp_accept_win32();
                        }
                        break;
                    }

                    case IocpOp::PipeAccept: {
                        HANDLE hPipe = ctx->accept_pipe;
                        const bool connected = (ok != FALSE) || ctx->immediate_pipe_connected;
                        auto it = std::find(pending_pipe_accepts_.begin(),
                                            pending_pipe_accepts_.end(),
                                            hPipe);
                        if (it != pending_pipe_accepts_.end()) {
                            pending_pipe_accepts_.erase(it);
                        }
                        delete ctx;

                        if (connected && !stop_requested_.load(std::memory_order_acquire)) {
                            accept_new_connection_win32(TransportKind::Ipc,
                                                        INVALID_SOCKET,
                                                        hPipe,
                                                        bound_ipc_endpoint_);
                        } else if (hPipe != INVALID_HANDLE_VALUE) {
                            ::CloseHandle(hPipe);
                        }
                        if (!stop_requested_.load(std::memory_order_acquire)) {
                            (void)post_pipe_accept_win32();
                        }
                        break;
                    }

                    case IocpOp::Recv: {
                        auto conn = std::move(ctx->conn);
                        conn->recv_pending = false;
                        if (!ok || bytes == 0 ||
                            stop_requested_.load(std::memory_order_acquire)) {
                            delete ctx;
                            close_connection_win32(conn, false);
                        } else {
                            ctx->buf.resize(static_cast<size_t>(bytes));
                            bytes_received_.fetch_add(
                                static_cast<uint64_t>(bytes), std::memory_order_relaxed);
                            conn->last_activity_ms.store(
                                steady_now_ms(), std::memory_order_relaxed);
                            std::vector<uint8_t> chunk = std::move(ctx->buf);
                            delete ctx;

                            enqueue_inbound_data(conn, std::move(chunk));
                            post_recv_win32(conn);
                        }
                        break;
                    }

                    case IocpOp::Send: {
                        auto conn = ctx->conn;
                        conn->send_pending = false;
                        if (!ok || bytes == 0 ||
                            stop_requested_.load(std::memory_order_acquire)) {
                            delete ctx;
                            close_connection_win32(conn, false);
                        } else {
                            bytes_sent_.fetch_add(
                                static_cast<uint64_t>(bytes), std::memory_order_relaxed);
                            conn->last_activity_ms.store(
                                steady_now_ms(), std::memory_order_relaxed);
                            ctx->send_offset += static_cast<size_t>(bytes);
                            if (ctx->send_offset < ctx->buf.size()) {
                                ::ZeroMemory(&ctx->ov, sizeof(ctx->ov));
                                issue_send_ctx_win32(ctx);
                            } else {
                                delete ctx;
                                flush_connection_writes_win32(conn);
                            }
                        }
                        break;
                    }
                }
            }

            const uint64_t now_ms = steady_now_ms();
            if (config_.idle_timeout_ms > 0 && now_ms - last_sweep_ms >= 25) {
                sweep_idle_connections_win32(now_ms);
                last_sweep_ms = now_ms;
            }
        }

        // Shutdown phase: cancel & close listeners and all active connections, then drain IOCP
        if (tcp_listen_sock_ != INVALID_SOCKET) {
            ::CancelIoEx(reinterpret_cast<HANDLE>(tcp_listen_sock_), nullptr);
            ::closesocket(tcp_listen_sock_);
            tcp_listen_sock_ = INVALID_SOCKET;
        }
        for (SOCKET s : pending_tcp_accepts_) {
            if (s != INVALID_SOCKET) {
                ::closesocket(s);
            }
        }
        pending_tcp_accepts_.clear();

        for (HANDLE h : pending_pipe_accepts_) {
            if (h != INVALID_HANDLE_VALUE) {
                ::CancelIoEx(h, nullptr);
                ::CloseHandle(h);
            }
        }
        pending_pipe_accepts_.clear();

        std::vector<std::shared_ptr<Connection>> active_list;
        active_list.reserve(connections_.size());
        for (const auto& [id, conn] : connections_) {
            (void)id;
            active_list.push_back(conn);
        }
        for (const auto& conn : active_list) {
            close_connection_win32(conn, false);
        }

        // Drain all cancelled overlapped operations so no OVERLAPPED leaks or outlives IOCP
        const uint64_t drain_deadline = steady_now_ms() + 3000ULL;
        while (pending_iocp_ops_ > 0 && steady_now_ms() < drain_deadline) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED ov = nullptr;
            ::GetQueuedCompletionStatus(iocp_, &bytes, &key, &ov, 50);
            if (ov != nullptr) {
                auto* ctx = reinterpret_cast<IocpContext*>(ov);
                --pending_iocp_ops_;
                delete ctx;
            }
        }
    }

    void cleanup_platform_handles() noexcept {
        if (tcp_listen_sock_ != INVALID_SOCKET) {
            ::closesocket(tcp_listen_sock_);
            tcp_listen_sock_ = INVALID_SOCKET;
        }
        for (SOCKET s : pending_tcp_accepts_) {
            if (s != INVALID_SOCKET) {
                ::closesocket(s);
            }
        }
        pending_tcp_accepts_.clear();
        for (HANDLE h : pending_pipe_accepts_) {
            if (h != INVALID_HANDLE_VALUE) {
                ::CloseHandle(h);
            }
        }
        pending_pipe_accepts_.clear();
        if (iocp_ != nullptr) {
            ::CloseHandle(iocp_);
            iocp_ = nullptr;
        }
    }

#elif defined(__linux__)
    void signal_wakeup() noexcept {
        if (wakeup_fd_ >= 0) {
            const uint64_t one = 1;
            const ssize_t n = ::write(wakeup_fd_, &one, sizeof(one));
            (void)n;
        }
    }

    Status init_platform() {
        epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
        if (epoll_fd_ < 0) {
            return Status::IOError("epoll_create1 failed: " + std::string(std::strerror(errno)));
        }

        wakeup_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (wakeup_fd_ < 0) {
            cleanup_platform_handles();
            return Status::IOError("eventfd failed: " + std::string(std::strerror(errno)));
        }

        epoll_event ev{};
        ev.events = EPOLLIN;
        ev.data.fd = wakeup_fd_;
        if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, wakeup_fd_, &ev) != 0) {
            cleanup_platform_handles();
            return Status::IOError("epoll_ctl ADD wakeup_fd failed: " +
                                   std::string(std::strerror(errno)));
        }

        if (config_.enable_tcp) {
            Status st = init_tcp_listener_posix();
            if (!st.ok()) {
                cleanup_platform_handles();
                return st;
            }
            epoll_event tev{};
            tev.events = EPOLLIN;
            tev.data.fd = tcp_listen_fd_;
            if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, tcp_listen_fd_, &tev) != 0) {
                cleanup_platform_handles();
                return Status::IOError("epoll_ctl ADD tcp_listen_fd failed");
            }
        }

        if (config_.enable_ipc) {
            Status st = init_ipc_listener_posix();
            if (!st.ok()) {
                cleanup_platform_handles();
                return st;
            }
            epoll_event iev{};
            iev.events = EPOLLIN;
            iev.data.fd = ipc_listen_fd_;
            if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, ipc_listen_fd_, &iev) != 0) {
                cleanup_platform_handles();
                return Status::IOError("epoll_ctl ADD ipc_listen_fd failed");
            }
        }

        return Status::OK();
    }

    void update_write_interest_posix(const std::shared_ptr<Connection>& conn, bool want_write) {
        if (conn->fd < 0 || conn->write_armed == want_write) {
            return;
        }
        epoll_event ev{};
        ev.events = EPOLLIN | EPOLLRDHUP | (want_write ? EPOLLOUT : 0u);
        ev.data.fd = conn->fd;
        if (::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, conn->fd, &ev) == 0) {
            conn->write_armed = want_write;
        }
    }

    void register_client_fd_posix(int fd) {
        epoll_event ev{};
        ev.events = EPOLLIN | EPOLLRDHUP;
        ev.data.fd = fd;
        (void)::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, fd, &ev);
    }

    void unregister_client_fd_posix(int fd) noexcept {
        if (epoll_fd_ >= 0 && fd >= 0) {
            (void)::epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, fd, nullptr);
        }
    }

    void reactor_loop() {
        std::array<epoll_event, 128> events{};
        std::vector<uint8_t> read_scratch(config_.read_buffer_size);
        std::unordered_map<int, uint64_t> fd_to_conn;
        uint64_t last_sweep_ms = steady_now_ms();
        const int poll_ms =
            (config_.idle_timeout_ms > 0)
                ? static_cast<int>((std::min<uint64_t>)(50ULL, config_.idle_timeout_ms / 2 + 1))
                : 100;

        while (!stop_requested_.load(std::memory_order_acquire)) {
            const int ready = ::epoll_wait(
                epoll_fd_, events.data(), static_cast<int>(events.size()), poll_ms);
            if (ready < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }

            for (int i = 0; i < ready; ++i) {
                const int fd = events[static_cast<size_t>(i)].data.fd;
                const uint32_t mask = events[static_cast<size_t>(i)].events;

                if (fd == wakeup_fd_) {
                    uint64_t drained = 0;
                    const ssize_t n = ::read(wakeup_fd_, &drained, sizeof(drained));
                    (void)n;
                    process_wakeups_posix(fd_to_conn);
                } else if (fd == tcp_listen_fd_) {
                    accept_loop_posix(tcp_listen_fd_, TransportKind::Tcp, fd_to_conn);
                } else if (fd == ipc_listen_fd_) {
                    accept_loop_posix(ipc_listen_fd_, TransportKind::Ipc, fd_to_conn);
                } else {
                    auto fit = fd_to_conn.find(fd);
                    if (fit == fd_to_conn.end()) {
                        continue;
                    }
                    auto cit = connections_.find(fit->second);
                    if (cit == connections_.end()) {
                        fd_to_conn.erase(fit);
                        continue;
                    }
                    auto conn = cit->second;
                    bool closed = false;
                    if ((mask & EPOLLIN) != 0) {
                        closed = !handle_readable_posix(conn, read_scratch, fd_to_conn);
                    }
                    if (!closed && (mask & EPOLLOUT) != 0) {
                        closed = !flush_connection_writes_posix(conn, fd_to_conn);
                    }
                    if (!closed && (mask & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) != 0) {
                        close_connection_posix(conn, fd_to_conn, false);
                    }
                }
            }

            const uint64_t now_ms = steady_now_ms();
            if (config_.idle_timeout_ms > 0 && now_ms - last_sweep_ms >= 25) {
                sweep_idle_connections_posix(now_ms, fd_to_conn);
                last_sweep_ms = now_ms;
            }
        }

        // Clean shutdown: close all active connections
        std::vector<std::shared_ptr<Connection>> active_list;
        active_list.reserve(connections_.size());
        for (const auto& [id, conn] : connections_) {
            (void)id;
            active_list.push_back(conn);
        }
        for (const auto& conn : active_list) {
            close_connection_posix(conn, fd_to_conn, false);
        }
    }

    void cleanup_platform_handles() noexcept {
        if (tcp_listen_fd_ >= 0) {
            ::close(tcp_listen_fd_);
            tcp_listen_fd_ = -1;
        }
        if (ipc_listen_fd_ >= 0) {
            ::close(ipc_listen_fd_);
            ipc_listen_fd_ = -1;
        }
        if (ipc_socket_created_ && !bound_ipc_endpoint_.empty()) {
            ::unlink(bound_ipc_endpoint_.c_str());
            ipc_socket_created_ = false;
        }
        if (wakeup_fd_ >= 0) {
            ::close(wakeup_fd_);
            wakeup_fd_ = -1;
        }
        if (epoll_fd_ >= 0) {
            ::close(epoll_fd_);
            epoll_fd_ = -1;
        }
    }

#else // macOS / BSD kqueue
    void signal_wakeup() noexcept {
        if (kqueue_fd_ >= 0) {
            struct kevent ev{};
            EV_SET(&ev, kKqueueWakeupIdent, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
            (void)::kevent(kqueue_fd_, &ev, 1, nullptr, 0, nullptr);
        }
    }

    Status init_platform() {
        kqueue_fd_ = ::kqueue();
        if (kqueue_fd_ < 0) {
            return Status::IOError("kqueue() failed: " + std::string(std::strerror(errno)));
        }

        struct kevent wkev{};
        EV_SET(&wkev, kKqueueWakeupIdent, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
        if (::kevent(kqueue_fd_, &wkev, 1, nullptr, 0, nullptr) != 0) {
            cleanup_platform_handles();
            return Status::IOError("kevent ADD EVFILT_USER failed");
        }

        if (config_.enable_tcp) {
            Status st = init_tcp_listener_posix();
            if (!st.ok()) {
                cleanup_platform_handles();
                return st;
            }
            struct kevent tev{};
            EV_SET(&tev,
                   static_cast<uintptr_t>(tcp_listen_fd_),
                   EVFILT_READ,
                   EV_ADD | EV_ENABLE,
                   0,
                   0,
                   nullptr);
            if (::kevent(kqueue_fd_, &tev, 1, nullptr, 0, nullptr) != 0) {
                cleanup_platform_handles();
                return Status::IOError("kevent ADD tcp_listen_fd failed");
            }
        }

        if (config_.enable_ipc) {
            Status st = init_ipc_listener_posix();
            if (!st.ok()) {
                cleanup_platform_handles();
                return st;
            }
            struct kevent iev{};
            EV_SET(&iev,
                   static_cast<uintptr_t>(ipc_listen_fd_),
                   EVFILT_READ,
                   EV_ADD | EV_ENABLE,
                   0,
                   0,
                   nullptr);
            if (::kevent(kqueue_fd_, &iev, 1, nullptr, 0, nullptr) != 0) {
                cleanup_platform_handles();
                return Status::IOError("kevent ADD ipc_listen_fd failed");
            }
        }

        return Status::OK();
    }

    void update_write_interest_posix(const std::shared_ptr<Connection>& conn, bool want_write) {
        if (conn->fd < 0 || conn->write_armed == want_write) {
            return;
        }
        struct kevent ev{};
        EV_SET(&ev,
               static_cast<uintptr_t>(conn->fd),
               EVFILT_WRITE,
               EV_ADD | (want_write ? EV_ENABLE : EV_DISABLE),
               0,
               0,
               nullptr);
        if (::kevent(kqueue_fd_, &ev, 1, nullptr, 0, nullptr) == 0) {
            conn->write_armed = want_write;
        }
    }

    void register_client_fd_posix(int fd) {
        struct kevent evs[2];
        EV_SET(&evs[0], static_cast<uintptr_t>(fd), EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
        EV_SET(&evs[1], static_cast<uintptr_t>(fd), EVFILT_WRITE, EV_ADD | EV_DISABLE, 0, 0, nullptr);
        (void)::kevent(kqueue_fd_, evs, 2, nullptr, 0, nullptr);
    }

    void unregister_client_fd_posix(int fd) noexcept {
        if (kqueue_fd_ >= 0 && fd >= 0) {
            struct kevent evs[2];
            EV_SET(&evs[0], static_cast<uintptr_t>(fd), EVFILT_READ, EV_DELETE, 0, 0, nullptr);
            EV_SET(&evs[1], static_cast<uintptr_t>(fd), EVFILT_WRITE, EV_DELETE, 0, 0, nullptr);
            (void)::kevent(kqueue_fd_, evs, 2, nullptr, 0, nullptr);
        }
    }

    void reactor_loop() {
        std::array<struct kevent, 128> events{};
        std::vector<uint8_t> read_scratch(config_.read_buffer_size);
        std::unordered_map<int, uint64_t> fd_to_conn;
        uint64_t last_sweep_ms = steady_now_ms();
        const uint64_t poll_ms =
            (config_.idle_timeout_ms > 0)
                ? (std::min<uint64_t>)(50ULL, config_.idle_timeout_ms / 2 + 1)
                : 100ULL;

        while (!stop_requested_.load(std::memory_order_acquire)) {
            struct timespec ts{};
            ts.tv_sec = static_cast<time_t>(poll_ms / 1000ULL);
            ts.tv_nsec = static_cast<long>((poll_ms % 1000ULL) * 1'000'000ULL);

            const int ready = ::kevent(
                kqueue_fd_, nullptr, 0, events.data(), static_cast<int>(events.size()), &ts);
            if (ready < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }

            for (int i = 0; i < ready; ++i) {
                const auto& ev = events[static_cast<size_t>(i)];
                if (ev.filter == EVFILT_USER && ev.ident == kKqueueWakeupIdent) {
                    process_wakeups_posix(fd_to_conn);
                    continue;
                }

                const int fd = static_cast<int>(ev.ident);
                if (fd == tcp_listen_fd_) {
                    accept_loop_posix(tcp_listen_fd_, TransportKind::Tcp, fd_to_conn);
                } else if (fd == ipc_listen_fd_) {
                    accept_loop_posix(ipc_listen_fd_, TransportKind::Ipc, fd_to_conn);
                } else {
                    auto fit = fd_to_conn.find(fd);
                    if (fit == fd_to_conn.end()) {
                        continue;
                    }
                    auto cit = connections_.find(fit->second);
                    if (cit == connections_.end()) {
                        fd_to_conn.erase(fit);
                        continue;
                    }
                    auto conn = cit->second;
                    bool closed = false;
                    if (ev.filter == EVFILT_READ) {
                        closed = !handle_readable_posix(conn, read_scratch, fd_to_conn);
                    } else if (ev.filter == EVFILT_WRITE) {
                        closed = !flush_connection_writes_posix(conn, fd_to_conn);
                    }
                    if (!closed && ((ev.flags & EV_EOF) != 0 || (ev.flags & EV_ERROR) != 0)) {
                        close_connection_posix(conn, fd_to_conn, false);
                    }
                }
            }

            const uint64_t now_ms = steady_now_ms();
            if (config_.idle_timeout_ms > 0 && now_ms - last_sweep_ms >= 25) {
                sweep_idle_connections_posix(now_ms, fd_to_conn);
                last_sweep_ms = now_ms;
            }
        }

        std::vector<std::shared_ptr<Connection>> active_list;
        active_list.reserve(connections_.size());
        for (const auto& [id, conn] : connections_) {
            (void)id;
            active_list.push_back(conn);
        }
        for (const auto& conn : active_list) {
            close_connection_posix(conn, fd_to_conn, false);
        }
    }

    void cleanup_platform_handles() noexcept {
        if (tcp_listen_fd_ >= 0) {
            ::close(tcp_listen_fd_);
            tcp_listen_fd_ = -1;
        }
        if (ipc_listen_fd_ >= 0) {
            ::close(ipc_listen_fd_);
            ipc_listen_fd_ = -1;
        }
        if (ipc_socket_created_ && !bound_ipc_endpoint_.empty()) {
            ::unlink(bound_ipc_endpoint_.c_str());
            ipc_socket_created_ = false;
        }
        if (kqueue_fd_ >= 0) {
            ::close(kqueue_fd_);
            kqueue_fd_ = -1;
        }
    }
#endif

#if !defined(_WIN32)
    // Shared POSIX helpers used by both Linux epoll and macOS kqueue reactors
    Status init_tcp_listener_posix() {
        tcp_listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (tcp_listen_fd_ < 0) {
            return Status::IOError("socket(AF_INET) failed: " +
                                   std::string(std::strerror(errno)));
        }
        if (!set_fd_nonblocking_cloexec(tcp_listen_fd_)) {
            return Status::IOError("Failed to set TCP listener non-blocking");
        }
        if (config_.reuse_address) {
            int one = 1;
            (void)::setsockopt(tcp_listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(config_.tcp_port);
        const std::string resolved = resolve_ipv4_host(config_.tcp_host);
        if (resolved == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, resolved.c_str(), &addr.sin_addr) != 1) {
            return Status::InvalidArgument("Invalid IPv4 tcp_host: " + config_.tcp_host);
        }

        if (::bind(tcp_listen_fd_,
                   reinterpret_cast<const sockaddr*>(&addr),
                   static_cast<socklen_t>(sizeof(addr))) != 0) {
            return Status::IOError("bind() failed on " + resolved + ":" +
                                   std::to_string(config_.tcp_port) + ": " +
                                   std::string(std::strerror(errno)));
        }

        if (::listen(tcp_listen_fd_, config_.tcp_backlog) != 0) {
            return Status::IOError("listen() failed: " + std::string(std::strerror(errno)));
        }

        sockaddr_in bound{};
        socklen_t bound_len = sizeof(bound);
        if (::getsockname(tcp_listen_fd_,
                          reinterpret_cast<sockaddr*>(&bound),
                          &bound_len) == 0) {
            bound_tcp_port_.store(ntohs(bound.sin_port), std::memory_order_release);
        } else {
            bound_tcp_port_.store(config_.tcp_port, std::memory_order_release);
        }
        return Status::OK();
    }

    Status init_ipc_listener_posix() {
        if (config_.ipc_endpoint.empty()) {
            return Status::InvalidArgument("IPC enabled but ipc_endpoint is empty");
        }
        bound_ipc_endpoint_ = normalize_ipc_endpoint(config_.ipc_endpoint);
        sockaddr_un addr{};
        if (bound_ipc_endpoint_.size() >= sizeof(addr.sun_path)) {
            return Status::InvalidArgument("IPC Unix socket path exceeds sun_path limit (" +
                                           std::to_string(sizeof(addr.sun_path) - 1) + " bytes)");
        }

        ipc_listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (ipc_listen_fd_ < 0) {
            return Status::IOError("socket(AF_UNIX) failed: " +
                                   std::string(std::strerror(errno)));
        }
        if (!set_fd_nonblocking_cloexec(ipc_listen_fd_)) {
            return Status::IOError("Failed to set IPC listener non-blocking");
        }

        (void)::unlink(bound_ipc_endpoint_.c_str());
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, bound_ipc_endpoint_.data(), bound_ipc_endpoint_.size() + 1);

        if (::bind(ipc_listen_fd_,
                   reinterpret_cast<const sockaddr*>(&addr),
                   static_cast<socklen_t>(sizeof(addr))) != 0) {
            return Status::IOError("bind(AF_UNIX) failed on " + bound_ipc_endpoint_ + ": " +
                                   std::string(std::strerror(errno)));
        }
        ipc_socket_created_ = true;

        if (::listen(ipc_listen_fd_, config_.tcp_backlog) != 0) {
            return Status::IOError("listen(AF_UNIX) failed: " +
                                   std::string(std::strerror(errno)));
        }
        return Status::OK();
    }

    void accept_loop_posix(int listen_fd,
                           TransportKind transport,
                           std::unordered_map<int, uint64_t>& fd_to_conn) {
        for (;;) {
            sockaddr_storage ss{};
            socklen_t slen = sizeof(ss);
            const int client_fd =
                ::accept(listen_fd, reinterpret_cast<sockaddr*>(&ss), &slen);
            if (client_fd < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    return;
                }
                return;
            }

            if (connections_.size() >= config_.max_connections) {
                connections_rejected_limit_.fetch_add(1, std::memory_order_relaxed);
                ::close(client_fd);
                continue;
            }

            if (!set_fd_nonblocking_cloexec(client_fd)) {
                ::close(client_fd);
                continue;
            }

            std::string peer;
            if (transport == TransportKind::Tcp) {
                if (config_.tcp_nodelay) {
                    int one = 1;
                    (void)::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                }
                if (ss.ss_family == AF_INET) {
                    sockaddr_in sin{};
                    std::memcpy(&sin, &ss, sizeof(sin));
                    peer = format_peer_ipv4(sin);
                } else {
                    peer = "tcp://peer";
                }
            } else {
                peer = bound_ipc_endpoint_;
            }

            auto conn = std::make_shared<Connection>(config_.decoder_options);
            conn->id = next_conn_id_++;
            conn->transport = transport;
            conn->peer_address = std::move(peer);
            conn->fd = client_fd;
            conn->last_activity_ms.store(steady_now_ms(), std::memory_order_relaxed);

            connections_.emplace(conn->id, conn);
            fd_to_conn.emplace(client_fd, conn->id);
            register_client_fd_posix(client_fd);

            const uint64_t active =
                active_connections_.fetch_add(1, std::memory_order_relaxed) + 1;
            update_atomic_max(peak_connections_, active);
            total_connections_accepted_.fetch_add(1, std::memory_order_relaxed);
            if (transport == TransportKind::Tcp) {
                tcp_connections_accepted_.fetch_add(1, std::memory_order_relaxed);
            } else {
                ipc_connections_accepted_.fetch_add(1, std::memory_order_relaxed);
            }

            if (config_.on_connect) {
                ConnectionInfo info{conn->id, conn->transport, conn->peer_address};
                config_.on_connect(info);
            }
        }
    }

    bool handle_readable_posix(const std::shared_ptr<Connection>& conn,
                               std::vector<uint8_t>& scratch,
                               std::unordered_map<int, uint64_t>& fd_to_conn) {
        for (;;) {
            const ssize_t n = ::recv(conn->fd, scratch.data(), scratch.size(), 0);
            if (n > 0) {
                bytes_received_.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
                conn->last_activity_ms.store(steady_now_ms(), std::memory_order_relaxed);
                std::vector<uint8_t> chunk(scratch.begin(),
                                           scratch.begin() + static_cast<std::ptrdiff_t>(n));
                enqueue_inbound_data(conn, std::move(chunk));
                if (static_cast<size_t>(n) < scratch.size()) {
                    return true;
                }
                continue;
            }
            if (n == 0) {
                close_connection_posix(conn, fd_to_conn, false);
                return false;
            }
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                return true;
            }
            close_connection_posix(conn, fd_to_conn, false);
            return false;
        }
    }

    bool flush_connection_writes_posix(std::shared_ptr<Connection> conn,
                                       std::unordered_map<int, uint64_t>& fd_to_conn) {
        for (;;) {
            std::vector<uint8_t> slice;
            bool should_close = false;
            {
                std::lock_guard<std::mutex> lock(conn->state_mutex);
                conn->write_wakeup_queued = false;
                if (conn->closing) {
                    return false;
                }
                const size_t avail = conn->outbound_buf.size() - conn->outbound_offset;
                if (avail == 0) {
                    if (conn->close_after_flush) {
                        should_close = true;
                    } else {
                        update_write_interest_posix(conn, false);
                        return true;
                    }
                } else {
                    const size_t chunk_len = (std::min<size_t>)(avail, 65536u);
                    slice.assign(conn->outbound_buf.begin() +
                                     static_cast<std::ptrdiff_t>(conn->outbound_offset),
                                 conn->outbound_buf.begin() +
                                     static_cast<std::ptrdiff_t>(conn->outbound_offset + chunk_len));
                }
            }

            if (should_close) {
                close_connection_posix(conn, fd_to_conn, false);
                return false;
            }

#if defined(__linux__)
            constexpr int kSendFlags = MSG_NOSIGNAL;
#else
            constexpr int kSendFlags = 0;
#endif
            const ssize_t sent = ::send(conn->fd, slice.data(), slice.size(), kSendFlags);
            if (sent > 0) {
                bytes_sent_.fetch_add(static_cast<uint64_t>(sent), std::memory_order_relaxed);
                conn->last_activity_ms.store(steady_now_ms(), std::memory_order_relaxed);
                std::lock_guard<std::mutex> lock(conn->state_mutex);
                conn->outbound_offset += static_cast<size_t>(sent);
                if (conn->outbound_offset >= conn->outbound_buf.size()) {
                    conn->outbound_buf.clear();
                    conn->outbound_offset = 0;
                }
                if (static_cast<size_t>(sent) < slice.size()) {
                    update_write_interest_posix(conn, true);
                    return true;
                }
                continue;
            }
            if (sent < 0 && errno == EINTR) {
                continue;
            }
            if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                update_write_interest_posix(conn, true);
                return true;
            }
            close_connection_posix(conn, fd_to_conn, false);
            return false;
        }
    }

    void process_wakeups_posix(std::unordered_map<int, uint64_t>& fd_to_conn) {
        std::vector<uint64_t> ids;
        {
            std::lock_guard<std::mutex> lock(wakeup_mutex_);
            ids.swap(pending_write_ids_);
        }
        for (uint64_t id : ids) {
            auto it = connections_.find(id);
            if (it != connections_.end()) {
                auto conn = it->second;
                (void)flush_connection_writes_posix(std::move(conn), fd_to_conn);
            }
        }
    }

    void sweep_idle_connections_posix(uint64_t now_ms,
                                      std::unordered_map<int, uint64_t>& fd_to_conn) {
        if (config_.idle_timeout_ms == 0 || connections_.empty()) {
            return;
        }
        std::vector<std::shared_ptr<Connection>> expired;
        for (const auto& [id, conn] : connections_) {
            (void)id;
            const uint64_t last = conn->last_activity_ms.load(std::memory_order_relaxed);
            if (now_ms >= last && (now_ms - last) >= config_.idle_timeout_ms) {
                expired.push_back(conn);
            }
        }
        for (const auto& conn : expired) {
            close_connection_posix(conn, fd_to_conn, true);
        }
    }

    void close_connection_posix(std::shared_ptr<Connection> conn,
                                std::unordered_map<int, uint64_t>& fd_to_conn,
                                bool idle_timeout) {
        bool first_close = false;
        bool in_flight = false;
        {
            std::lock_guard<std::mutex> lock(conn->state_mutex);
            if (!conn->closing) {
                conn->closing = true;
                first_close = true;
            }
            in_flight = conn->dispatch_in_flight;
        }
        if (!first_close) {
            return;
        }
        if (idle_timeout) {
            connections_closed_idle_.fetch_add(1, std::memory_order_relaxed);
        }
        if (conn->fd >= 0) {
            unregister_client_fd_posix(conn->fd);
            fd_to_conn.erase(conn->fd);
            ::shutdown(conn->fd, SHUT_RDWR);
            ::close(conn->fd);
            conn->fd = -1;
        }
        connections_.erase(conn->id);
        active_connections_.fetch_sub(1, std::memory_order_relaxed);
        total_connections_closed_.fetch_add(1, std::memory_order_relaxed);

        if (!in_flight) {
            cleanup_connection_sessions(conn);
        }
        notify_disconnect_once(conn);
    }
#endif

    // ------------------------------------------------------------------------
    // Server Lifecycle: start() / stop()
    // ------------------------------------------------------------------------

    Status start() {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        if (running_.load(std::memory_order_acquire)) {
            return Status::AlreadyExists("AsyncServer is already running");
        }
        if (!config_.enable_tcp && !config_.enable_ipc) {
            return Status::InvalidArgument(
                "AsyncServer requires at least one transport (enable_tcp or enable_ipc)");
        }

        if (db_ != nullptr && owned_dispatcher_ == nullptr) {
            auto disp_res = db_->create_wire_dispatcher(config_.response_options);
            if (!disp_res.ok()) {
                return disp_res.status();
            }
            owned_dispatcher_ = std::move(disp_res.value());
            dispatcher_ = owned_dispatcher_.get();
            router_ = &dispatcher_->router();
        } else if (dispatcher_ != nullptr && router_ == nullptr) {
            router_ = &dispatcher_->router();
        }

        if (router_ == nullptr) {
            return Status::InvalidArgument("AsyncServer has no VwpRouter or VortexDB attached");
        }

        stop_requested_.store(false, std::memory_order_release);
        bound_tcp_port_.store(0, std::memory_order_release);
        bound_ipc_endpoint_.clear();

        Status init_st = init_platform();
        if (!init_st.ok()) {
            return init_st;
        }

        worker_pool_ = std::make_unique<WorkerThreadPool>(
            config_.worker_threads, config_.max_worker_queue);

        running_.store(true, std::memory_order_release);
        reactor_thread_ = std::thread(&Impl::reactor_loop, this);
        return Status::OK();
    }

    void stop() {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        if (!running_.exchange(false, std::memory_order_acq_rel)) {
            if (reactor_thread_.joinable()) {
                reactor_thread_.join();
            }
            if (worker_pool_) {
                worker_pool_->shutdown(true);
                worker_pool_.reset();
            }
            cleanup_platform_handles();
            return;
        }

        stop_requested_.store(true, std::memory_order_release);
        signal_wakeup();

        if (reactor_thread_.joinable()) {
            reactor_thread_.join();
        }

        // Wait for any in-flight strand tasks before closing reactor handles
        if (worker_pool_) {
            worker_pool_->shutdown(true);
            worker_pool_.reset();
        }

        cleanup_platform_handles();
        connections_.clear();
        {
            std::lock_guard<std::mutex> wlock(wakeup_mutex_);
            pending_write_ids_.clear();
        }
        bound_tcp_port_.store(0, std::memory_order_release);
    }
};

// ============================================================================
// AsyncServer Public Forwarding Methods
// ============================================================================

AsyncServer::AsyncServer(VortexDB& db, AsyncServerConfig config)
    : impl_(std::make_unique<Impl>(&db, nullptr, nullptr, std::move(config))) {}

AsyncServer::AsyncServer(VwpEngineDispatcher* dispatcher, AsyncServerConfig config)
    : impl_(std::make_unique<Impl>(
          nullptr,
          dispatcher,
          dispatcher != nullptr ? &dispatcher->router() : nullptr,
          std::move(config))) {}

AsyncServer::AsyncServer(VwpRouter* router, AsyncServerConfig config)
    : impl_(std::make_unique<Impl>(nullptr, nullptr, router, std::move(config))) {}

AsyncServer::~AsyncServer() = default;

Status AsyncServer::start() {
    return impl_->start();
}

void AsyncServer::stop() {
    impl_->stop();
}

bool AsyncServer::is_running() const noexcept {
    return impl_->running_.load(std::memory_order_acquire);
}

uint16_t AsyncServer::bound_tcp_port() const noexcept {
    return impl_->bound_tcp_port_.load(std::memory_order_acquire);
}

std::string AsyncServer::bound_ipc_endpoint() const {
    std::lock_guard<std::mutex> lock(impl_->lifecycle_mutex_);
    return impl_->bound_ipc_endpoint_;
}

const AsyncServerConfig& AsyncServer::config() const noexcept {
    return impl_->config_;
}

VwpRouter* AsyncServer::router() noexcept {
    return impl_->router_;
}

const VwpRouter* AsyncServer::router() const noexcept {
    return impl_->router_;
}

VwpEngineDispatcher* AsyncServer::dispatcher() noexcept {
    return impl_->dispatcher_;
}

const VwpEngineDispatcher* AsyncServer::dispatcher() const noexcept {
    return impl_->dispatcher_;
}

AsyncServerStats AsyncServer::stats() const {
    AsyncServerStats s{};
    s.is_running = is_running();
    s.backend = active_async_io_backend();
    s.bound_tcp_port = bound_tcp_port();
    {
        std::lock_guard<std::mutex> lock(impl_->lifecycle_mutex_);
        s.bound_ipc_endpoint = impl_->bound_ipc_endpoint_;
        if (impl_->worker_pool_) {
            s.worker_pool = impl_->worker_pool_->stats();
        }
    }
    s.active_connections = impl_->active_connections_.load(std::memory_order_relaxed);
    s.peak_connections = impl_->peak_connections_.load(std::memory_order_relaxed);
    s.total_connections_accepted =
        impl_->total_connections_accepted_.load(std::memory_order_relaxed);
    s.total_connections_closed =
        impl_->total_connections_closed_.load(std::memory_order_relaxed);
    s.tcp_connections_accepted =
        impl_->tcp_connections_accepted_.load(std::memory_order_relaxed);
    s.ipc_connections_accepted =
        impl_->ipc_connections_accepted_.load(std::memory_order_relaxed);
    s.connections_rejected_limit =
        impl_->connections_rejected_limit_.load(std::memory_order_relaxed);
    s.connections_closed_idle =
        impl_->connections_closed_idle_.load(std::memory_order_relaxed);
    s.connections_closed_protocol_error =
        impl_->connections_closed_protocol_error_.load(std::memory_order_relaxed);
    s.frames_processed = impl_->frames_processed_.load(std::memory_order_relaxed);
    s.requests_dispatched = impl_->requests_dispatched_.load(std::memory_order_relaxed);
    s.responses_sent = impl_->responses_sent_.load(std::memory_order_relaxed);
    s.bytes_received = impl_->bytes_received_.load(std::memory_order_relaxed);
    s.bytes_sent = impl_->bytes_sent_.load(std::memory_order_relaxed);
    s.sessions_rolled_back_on_disconnect =
        impl_->sessions_rolled_back_.load(std::memory_order_relaxed);
    if (impl_->router_ != nullptr) {
        s.router = impl_->router_->stats();
    }
    return s;
}

// ============================================================================
// VwpTransportClient::Impl — Cross-Platform TCP & IPC Binary VWP Client
// ============================================================================

struct VwpTransportClient::Impl {
    VwpEndpoint endpoint{};
    VwpTransportClientOptions options{};
    VwpStreamDecoder decoder{};
    bool connected{false};
    uint64_t next_request_id{1};
    uint64_t total_bytes_sent{0};
    uint64_t total_bytes_received{0};

#if defined(_WIN32)
    SOCKET sock{INVALID_SOCKET};
    HANDLE pipe_handle{INVALID_HANDLE_VALUE};
    HANDLE pipe_event{nullptr};
#else
    int fd{-1};
#endif

    ~Impl() {
        close();
    }

    void close() noexcept {
        connected = false;
        decoder.reset();
#if defined(_WIN32)
        if (sock != INVALID_SOCKET) {
            ::shutdown(sock, SD_BOTH);
            ::closesocket(sock);
            sock = INVALID_SOCKET;
        }
        if (pipe_handle != INVALID_HANDLE_VALUE) {
            ::CloseHandle(pipe_handle);
            pipe_handle = INVALID_HANDLE_VALUE;
        }
        if (pipe_event != nullptr) {
            ::CloseHandle(pipe_event);
            pipe_event = nullptr;
        }
#else
        if (fd >= 0) {
            ::shutdown(fd, SHUT_RDWR);
            ::close(fd);
            fd = -1;
        }
#endif
    }

    Status connect(const VwpEndpoint& ep, VwpTransportClientOptions opts) {
        close();
        endpoint = ep;
        options = std::move(opts);
        decoder = VwpStreamDecoder(options.decoder_options);

        Status st = (ep.transport == TransportKind::Tcp) ? connect_tcp() : connect_ipc();
        if (!st.ok()) {
            close();
            return st;
        }
        connected = true;

        if (options.auto_handshake) {
            VwpHandshakeRequest hreq;
            hreq.client_protocol_version = VWP_PROTOCOL_VERSION;
            hreq.client_capabilities = VwpCapabilities::All;
            hreq.client_name = options.client_name;
            std::vector<uint8_t> req_payload;
            encode_payload(hreq, req_payload);
            VwpDecodedFrame resp_frame;
            Status hst = call(VwpOpcode::Handshake, req_payload, resp_frame, nullptr);
            if (!hst.ok()) {
                close();
                return hst;
            }
            Status unr = unwrap_vwp_response_status(resp_frame);
            if (!unr.ok()) {
                close();
                return unr;
            }
        }
        return Status::OK();
    }

#if defined(_WIN32)
    Status connect_tcp() {
        Status ws = ensure_winsock();
        if (!ws.ok()) {
            return ws;
        }

        sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (sock == INVALID_SOCKET) {
            return Status::IOError("Client socket() failed (WSA error " +
                                   std::to_string(::WSAGetLastError()) + ")");
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(endpoint.port);
        const std::string resolved = resolve_ipv4_host(endpoint.host);
        if (::inet_pton(AF_INET, resolved.c_str(), &addr.sin_addr) != 1) {
            return Status::InvalidArgument("Invalid IPv4 host: " + endpoint.host);
        }

        // Non-blocking connect with connect_timeout_ms
        u_long nonblock = 1;
        ::ioctlsocket(sock, FIONBIO, &nonblock);

        int rc = ::connect(sock,
                           reinterpret_cast<const sockaddr*>(&addr),
                           static_cast<int>(sizeof(addr)));
        if (rc == SOCKET_ERROR) {
            const int err = ::WSAGetLastError();
            if (err != WSAEWOULDBLOCK && err != WSAEINPROGRESS) {
                return Status::IOError("TCP connect failed (WSA error " +
                                       std::to_string(err) + ")");
            }
            fd_set wfds{};
            fd_set efds{};
            FD_ZERO(&wfds);
            FD_ZERO(&efds);
            FD_SET(sock, &wfds);
            FD_SET(sock, &efds);

            timeval tv{};
            tv.tv_sec = static_cast<long>(options.connect_timeout_ms / 1000ULL);
            tv.tv_usec = static_cast<long>((options.connect_timeout_ms % 1000ULL) * 1000ULL);
            const int sel = ::select(0, nullptr, &wfds, &efds, &tv);
            if (sel == 0) {
                return Status::TimedOut("TCP connect timed out");
            }
            if (sel < 0 || FD_ISSET(sock, &efds)) {
                return Status::IOError("TCP connect failed during select");
            }
            int so_err = 0;
            int so_len = static_cast<int>(sizeof(so_err));
            if (::getsockopt(sock,
                             SOL_SOCKET,
                             SO_ERROR,
                             reinterpret_cast<char*>(&so_err),
                             &so_len) != 0 ||
                so_err != 0) {
                return Status::IOError("TCP connect refused (WSA error " +
                                       std::to_string(so_err) + ")");
            }
        }

        nonblock = 0;
        ::ioctlsocket(sock, FIONBIO, &nonblock);

        if (options.tcp_nodelay) {
            BOOL one = TRUE;
            ::setsockopt(sock,
                         IPPROTO_TCP,
                         TCP_NODELAY,
                         reinterpret_cast<const char*>(&one),
                         sizeof(one));
        }

        if (options.io_timeout_ms > 0) {
            const DWORD ms = static_cast<DWORD>(
                (std::min<uint64_t>)(options.io_timeout_ms,
                                     static_cast<uint64_t>((std::numeric_limits<DWORD>::max)())));
            ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
            ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
        }

        return Status::OK();
    }

    Status connect_ipc() {
        if (endpoint.ipc_path.empty()) {
            return Status::InvalidArgument("IPC endpoint path is empty");
        }
        const std::string normalized = normalize_ipc_endpoint(endpoint.ipc_path);
        const std::wstring wname = utf8_to_wide(normalized);
        if (wname.empty()) {
            return Status::InvalidArgument("Failed to encode IPC pipe name");
        }

        pipe_event = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (pipe_event == nullptr) {
            return Status::IOError("CreateEventW failed for IPC client");
        }

        const uint64_t deadline = steady_now_ms() + options.connect_timeout_ms;
        for (;;) {
            pipe_handle = ::CreateFileW(wname.c_str(),
                                        GENERIC_READ | GENERIC_WRITE,
                                        0,
                                        nullptr,
                                        OPEN_EXISTING,
                                        FILE_FLAG_OVERLAPPED,
                                        nullptr);
            if (pipe_handle != INVALID_HANDLE_VALUE) {
                return Status::OK();
            }

            const DWORD err = ::GetLastError();
            const uint64_t now = steady_now_ms();
            if (now >= deadline) {
                return Status::TimedOut("Named Pipe connect timed out on " + normalized +
                                        " (error " + std::to_string(err) + ")");
            }
            if (err == ERROR_PIPE_BUSY) {
                const DWORD wait_ms =
                    static_cast<DWORD>((std::min<uint64_t>)(deadline - now, 250ULL));
                ::WaitNamedPipeW(wname.c_str(), wait_ms);
                continue;
            }
            if (err == ERROR_FILE_NOT_FOUND) {
                return Status::NotFound("Named Pipe not found: " + normalized);
            }
            return Status::IOError("CreateFileW failed on pipe " + normalized + " (error " +
                                   std::to_string(err) + ")");
        }
    }

    Status write_all(std::span<const uint8_t> data) {
        if (!connected) {
            return Status::IOError("Client is not connected");
        }
        size_t offset = 0;
        while (offset < data.size()) {
            if (endpoint.transport == TransportKind::Tcp) {
                const int chunk = static_cast<int>(
                    (std::min<size_t>)(data.size() - offset, 65536u));
                const int sent = ::send(
                    sock, reinterpret_cast<const char*>(data.data() + offset), chunk, 0);
                if (sent <= 0) {
                    const int err = ::WSAGetLastError();
                    close();
                    if (err == WSAETIMEDOUT) {
                        return Status::TimedOut("TCP send timed out");
                    }
                    return Status::IOError("TCP send failed (WSA error " +
                                           std::to_string(err) + ")");
                }
                offset += static_cast<size_t>(sent);
                total_bytes_sent += static_cast<uint64_t>(sent);
            } else {
                ::ResetEvent(pipe_event);
                OVERLAPPED ov{};
                ov.hEvent = pipe_event;
                DWORD written = 0;
                const DWORD chunk = static_cast<DWORD>(
                    (std::min<size_t>)(data.size() - offset, 65536u));
                const BOOL ok = ::WriteFile(
                    pipe_handle, data.data() + offset, chunk, &written, &ov);
                if (!ok) {
                    const DWORD err = ::GetLastError();
                    if (err != ERROR_IO_PENDING) {
                        close();
                        return Status::IOError("Named Pipe WriteFile failed (error " +
                                               std::to_string(err) + ")");
                    }
                    const DWORD wait_ms =
                        options.io_timeout_ms > 0
                            ? static_cast<DWORD>((std::min<uint64_t>)(
                                  options.io_timeout_ms,
                                  static_cast<uint64_t>((std::numeric_limits<DWORD>::max)() - 1)))
                            : INFINITE;
                    const DWORD wr = ::WaitForSingleObject(pipe_event, wait_ms);
                    if (wr == WAIT_TIMEOUT) {
                        ::CancelIoEx(pipe_handle, &ov);
                        if (!::GetOverlappedResult(pipe_handle, &ov, &written, TRUE) ||
                            written == 0) {
                            close();
                            return Status::TimedOut("Named Pipe write timed out");
                        }
                    } else if (!::GetOverlappedResult(pipe_handle, &ov, &written, FALSE)) {
                        const DWORD gerr = ::GetLastError();
                        close();
                        return Status::IOError("Named Pipe write failed (error " +
                                               std::to_string(gerr) + ")");
                    }
                }
                if (written == 0) {
                    close();
                    return Status::IOError("Named Pipe write returned 0 bytes");
                }
                offset += static_cast<size_t>(written);
                total_bytes_sent += static_cast<uint64_t>(written);
            }
        }
        return Status::OK();
    }

    Status read_some(std::vector<uint8_t>& buf, size_t& out_read) {
        if (!connected) {
            return Status::IOError("Client is not connected");
        }
        out_read = 0;
        if (endpoint.transport == TransportKind::Tcp) {
            const int n = ::recv(sock,
                                 reinterpret_cast<char*>(buf.data()),
                                 static_cast<int>(buf.size()),
                                 0);
            if (n > 0) {
                out_read = static_cast<size_t>(n);
                total_bytes_received += static_cast<uint64_t>(n);
                return Status::OK();
            }
            if (n == 0) {
                close();
                return Status::IOError("Remote TCP server closed connection");
            }
            const int err = ::WSAGetLastError();
            if (err == WSAETIMEDOUT) {
                return Status::TimedOut("TCP recv timed out");
            }
            close();
            return Status::IOError("TCP recv failed (WSA error " + std::to_string(err) + ")");
        } else {
            ::ResetEvent(pipe_event);
            OVERLAPPED ov{};
            ov.hEvent = pipe_event;
            DWORD nread = 0;
            const BOOL ok = ::ReadFile(pipe_handle,
                                       buf.data(),
                                       static_cast<DWORD>(buf.size()),
                                       &nread,
                                       &ov);
            if (!ok) {
                const DWORD err = ::GetLastError();
                if (err != ERROR_IO_PENDING) {
                    close();
                    return Status::IOError("Named Pipe ReadFile failed (error " +
                                           std::to_string(err) + ")");
                }
                const DWORD wait_ms =
                    options.io_timeout_ms > 0
                        ? static_cast<DWORD>((std::min<uint64_t>)(
                              options.io_timeout_ms,
                              static_cast<uint64_t>((std::numeric_limits<DWORD>::max)() - 1)))
                        : INFINITE;
                const DWORD wr = ::WaitForSingleObject(pipe_event, wait_ms);
                if (wr == WAIT_TIMEOUT) {
                    ::CancelIoEx(pipe_handle, &ov);
                    if (!::GetOverlappedResult(pipe_handle, &ov, &nread, TRUE) || nread == 0) {
                        return Status::TimedOut("Named Pipe read timed out");
                    }
                } else if (!::GetOverlappedResult(pipe_handle, &ov, &nread, FALSE)) {
                    const DWORD gerr = ::GetLastError();
                    close();
                    return Status::IOError("Named Pipe closed or read error (" +
                                           std::to_string(gerr) + ")");
                }
            }
            if (nread == 0) {
                close();
                return Status::IOError("Named Pipe closed by peer");
            }
            out_read = static_cast<size_t>(nread);
            total_bytes_received += static_cast<uint64_t>(nread);
            return Status::OK();
        }
    }

#else // POSIX Client
    Status connect_tcp() {
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            return Status::IOError("Client socket() failed: " +
                                   std::string(std::strerror(errno)));
        }
        int fdflags = ::fcntl(fd, F_GETFD, 0);
        if (fdflags >= 0) {
            (void)::fcntl(fd, F_SETFD, fdflags | FD_CLOEXEC);
        }
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
        {
            int one = 1;
            (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
        }
#endif

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(endpoint.port);
        const std::string resolved = resolve_ipv4_host(endpoint.host);
        if (::inet_pton(AF_INET, resolved.c_str(), &addr.sin_addr) != 1) {
            return Status::InvalidArgument("Invalid IPv4 host: " + endpoint.host);
        }

        // Timed non-blocking connect
        const int orig_flags = ::fcntl(fd, F_GETFL, 0);
        if (orig_flags >= 0) {
            (void)::fcntl(fd, F_SETFL, orig_flags | O_NONBLOCK);
        }

        int rc = ::connect(fd,
                           reinterpret_cast<const sockaddr*>(&addr),
                           static_cast<socklen_t>(sizeof(addr)));
        if (rc != 0) {
            if (errno != EINPROGRESS) {
                return Status::IOError("TCP connect failed: " +
                                       std::string(std::strerror(errno)));
            }
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            const int poll_timeout = static_cast<int>((std::min<uint64_t>)(
                options.connect_timeout_ms,
                static_cast<uint64_t>((std::numeric_limits<int>::max)())));
            int pr = 0;
            do {
                pr = ::poll(&pfd, 1, poll_timeout);
            } while (pr < 0 && errno == EINTR);
            if (pr == 0) {
                return Status::TimedOut("TCP connect timed out");
            }
            if (pr < 0) {
                return Status::IOError("poll during connect failed: " +
                                       std::string(std::strerror(errno)));
            }
            int so_err = 0;
            socklen_t so_len = sizeof(so_err);
            if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) != 0 ||
                so_err != 0) {
                return Status::IOError("TCP connect refused: " +
                                       std::string(std::strerror(so_err)));
            }
        }

        if (orig_flags >= 0) {
            (void)::fcntl(fd, F_SETFL, orig_flags);
        }

        if (options.tcp_nodelay) {
            int one = 1;
            (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        }
        if (options.io_timeout_ms > 0) {
            set_posix_socket_timeouts(fd, options.io_timeout_ms);
        }
        return Status::OK();
    }

    Status connect_ipc() {
        if (endpoint.ipc_path.empty()) {
            return Status::InvalidArgument("IPC endpoint path is empty");
        }
        sockaddr_un addr{};
        if (endpoint.ipc_path.size() >= sizeof(addr.sun_path)) {
            return Status::InvalidArgument("IPC Unix socket path exceeds sun_path limit");
        }

        fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) {
            return Status::IOError("Client socket(AF_UNIX) failed: " +
                                   std::string(std::strerror(errno)));
        }
        int fdflags = ::fcntl(fd, F_GETFD, 0);
        if (fdflags >= 0) {
            (void)::fcntl(fd, F_SETFD, fdflags | FD_CLOEXEC);
        }
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
        {
            int one = 1;
            (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
        }
#endif

        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, endpoint.ipc_path.data(), endpoint.ipc_path.size() + 1);

        if (::connect(fd,
                      reinterpret_cast<const sockaddr*>(&addr),
                      static_cast<socklen_t>(sizeof(addr))) != 0) {
            const int err = errno;
            if (err == ENOENT) {
                return Status::NotFound("Unix socket not found: " + endpoint.ipc_path);
            }
            return Status::IOError("connect(AF_UNIX) failed: " +
                                   std::string(std::strerror(err)));
        }

        if (options.io_timeout_ms > 0) {
            set_posix_socket_timeouts(fd, options.io_timeout_ms);
        }
        return Status::OK();
    }

    Status write_all(std::span<const uint8_t> data) {
        if (!connected) {
            return Status::IOError("Client is not connected");
        }
#if defined(__linux__)
        constexpr int kSendFlags = MSG_NOSIGNAL;
#else
        constexpr int kSendFlags = 0;
#endif
        size_t offset = 0;
        while (offset < data.size()) {
            const ssize_t sent = ::send(fd, data.data() + offset, data.size() - offset, kSendFlags);
            if (sent > 0) {
                offset += static_cast<size_t>(sent);
                total_bytes_sent += static_cast<uint64_t>(sent);
                continue;
            }
            if (sent < 0 && errno == EINTR) {
                continue;
            }
            const int err = errno;
            if (err == EAGAIN || err == EWOULDBLOCK) {
                close();
                return Status::TimedOut("Socket send timed out");
            }
            close();
            return Status::IOError("Socket send failed: " + std::string(std::strerror(err)));
        }
        return Status::OK();
    }

    Status read_some(std::vector<uint8_t>& buf, size_t& out_read) {
        if (!connected) {
            return Status::IOError("Client is not connected");
        }
        out_read = 0;
        for (;;) {
            const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
            if (n > 0) {
                out_read = static_cast<size_t>(n);
                total_bytes_received += static_cast<uint64_t>(n);
                return Status::OK();
            }
            if (n == 0) {
                close();
                return Status::IOError("Remote server closed connection");
            }
            if (errno == EINTR) {
                continue;
            }
            const int err = errno;
            if (err == EAGAIN || err == EWOULDBLOCK) {
                return Status::TimedOut("Socket recv timed out");
            }
            close();
            return Status::IOError("Socket recv failed: " + std::string(std::strerror(err)));
        }
    }
#endif

    Status recv_frame(VwpDecodedFrame& out_frame) {
        std::vector<uint8_t> scratch(16384);
        for (;;) {
            Status dst = decoder.next_frame(out_frame);
            if (dst.ok()) {
                return Status::OK();
            }
            if (dst.code() != StatusCode::EndOfIteration) {
                close();
                return dst;
            }
            size_t nread = 0;
            Status rst = read_some(scratch, nread);
            if (!rst.ok()) {
                return rst;
            }
            Status ast = decoder.append(std::span<const uint8_t>(scratch.data(), nread));
            if (!ast.ok()) {
                close();
                return ast;
            }
        }
    }

    Status call(VwpOpcode opcode,
                std::span<const uint8_t> req_payload,
                VwpDecodedFrame& out_response,
                const VwpEncodeOptions* override_options) {
        const uint64_t req_id = next_request_id++;
        const VwpEncodeOptions& enc =
            (override_options != nullptr) ? *override_options : options.encode_options;

        std::vector<uint8_t> wire;
        Status est = encode_vwp_frame(VwpMessageType::Request,
                                      opcode,
                                      req_id,
                                      StatusCode::OK,
                                      req_payload,
                                      wire,
                                      enc,
                                      false);
        if (!est.ok()) {
            return est;
        }

        Status wst = write_all(wire);
        if (!wst.ok()) {
            return wst;
        }

        Status rst = recv_frame(out_response);
        if (!rst.ok()) {
            return rst;
        }

        if (out_response.header.request_id != req_id) {
            return Status::Corruption("Mismatched VWP response request_id: expected " +
                                      std::to_string(req_id) + ", got " +
                                      std::to_string(out_response.header.request_id));
        }
        return Status::OK();
    }
};

// ============================================================================
// VwpTransportClient Public API
// ============================================================================

VwpTransportClient::VwpTransportClient() : impl_(std::make_unique<Impl>()) {}
VwpTransportClient::~VwpTransportClient() = default;
VwpTransportClient::VwpTransportClient(VwpTransportClient&&) noexcept = default;
VwpTransportClient& VwpTransportClient::operator=(VwpTransportClient&&) noexcept = default;

Status VwpTransportClient::connect(const VwpEndpoint& endpoint,
                                   VwpTransportClientOptions options) {
    return impl_->connect(endpoint, std::move(options));
}

void VwpTransportClient::close() noexcept {
    if (impl_) {
        impl_->close();
    }
}

bool VwpTransportClient::is_connected() const noexcept {
    return impl_ && impl_->connected;
}

const VwpEndpoint& VwpTransportClient::endpoint() const noexcept {
    return impl_->endpoint;
}

Status VwpTransportClient::send_raw(std::span<const uint8_t> bytes) {
    return impl_->write_all(bytes);
}

Status VwpTransportClient::recv_frame(VwpDecodedFrame& out_frame) {
    return impl_->recv_frame(out_frame);
}

Status VwpTransportClient::call(VwpOpcode opcode,
                                std::span<const uint8_t> request_payload,
                                VwpDecodedFrame& out_response,
                                const VwpEncodeOptions* override_options) {
    return impl_->call(opcode, request_payload, out_response, override_options);
}

Result<std::vector<VwpDecodedFrame>> VwpTransportClient::call_pipelined(
    std::span<const VwpPipelinedRequest> requests) {
    if (requests.empty()) {
        return std::vector<VwpDecodedFrame>{};
    }

    std::vector<uint8_t> batch_wire;
    batch_wire.reserve(requests.size() * 64u);

    std::unordered_map<uint64_t, size_t> id_to_index;
    id_to_index.reserve(requests.size());

    for (size_t i = 0; i < requests.size(); ++i) {
        const uint64_t req_id = impl_->next_request_id++;
        id_to_index.emplace(req_id, i);
        const VwpEncodeOptions& enc = requests[i].use_custom_encode_options
                                          ? requests[i].encode_options
                                          : impl_->options.encode_options;
        Status est = encode_vwp_frame(VwpMessageType::Request,
                                      requests[i].opcode,
                                      req_id,
                                      StatusCode::OK,
                                      requests[i].payload,
                                      batch_wire,
                                      enc,
                                      true);
        if (!est.ok()) {
            return est;
        }
    }

    Status wst = impl_->write_all(batch_wire);
    if (!wst.ok()) {
        return wst;
    }

    std::vector<VwpDecodedFrame> responses(requests.size());
    std::vector<bool> filled(requests.size(), false);
    for (size_t received = 0; received < requests.size(); ++received) {
        VwpDecodedFrame frame;
        Status rst = impl_->recv_frame(frame);
        if (!rst.ok()) {
            return rst;
        }
        auto it = id_to_index.find(frame.header.request_id);
        if (it == id_to_index.end() || filled[it->second]) {
            return Status::Corruption("Unexpected or duplicate pipelined request_id " +
                                      std::to_string(frame.header.request_id));
        }
        filled[it->second] = true;
        responses[it->second] = std::move(frame);
    }
    return responses;
}

Result<VwpPingResponse> VwpTransportClient::ping(uint64_t nonce) {
    VwpPingRequest req{nonce, steady_now_ns()};
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::Ping, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpPingResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<VwpHandshakeResponse> VwpTransportClient::handshake(std::string_view client_name,
                                                           uint32_t capabilities) {
    VwpHandshakeRequest req;
    req.client_protocol_version = VWP_PROTOCOL_VERSION;
    req.client_capabilities = capabilities;
    req.client_name = std::string(client_name);
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::Handshake, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpHandshakeResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<VwpStatsResponse> VwpTransportClient::server_stats() {
    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::Stats, {}, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpStatsResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<uint64_t> VwpTransportClient::put(uint64_t series_id,
                                         Timestamp ts,
                                         std::string_view value,
                                         uint64_t txn_id,
                                         bool sync_wal) {
    VwpPutRequestView req{series_id, ts, txn_id, sync_wal, value};
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::Put, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpPutResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp.commit_sequence;
}

Result<VwpGetResponse> VwpTransportClient::get(uint64_t series_id,
                                               Timestamp ts,
                                               uint64_t txn_id,
                                               uint64_t snapshot_sequence) {
    VwpGetRequest req{series_id, ts, snapshot_sequence, txn_id};
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::Get, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpGetResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<uint64_t> VwpTransportClient::remove(uint64_t series_id,
                                            Timestamp ts,
                                            uint64_t txn_id,
                                            bool sync_wal) {
    VwpDeleteRequest req{series_id, ts, txn_id, sync_wal};
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::Delete, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpPutResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp.commit_sequence;
}

Result<VwpBatchWriteResponse> VwpTransportClient::batch_write(std::vector<WriteBatchOp> ops,
                                                              uint64_t txn_id,
                                                              bool sync_wal) {
    VwpBatchWriteRequest req;
    req.txn_id = txn_id;
    req.sync_wal = sync_wal;
    req.ops = std::move(ops);
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::BatchWrite, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpBatchWriteResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<VwpScanResponse> VwpTransportClient::scan(const VwpScanRequest& req) {
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::Scan, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpScanResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<VwpRollupResponse> VwpTransportClient::rollup(const VwpRollupRequest& req) {
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::Rollup, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpRollupResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<VwpTelemetryIngestResponse> VwpTransportClient::telemetry_ingest(
    uint64_t series_id,
    std::vector<DataPoint> points,
    bool use_gorilla_compression,
    uint64_t txn_id,
    bool sync_wal) {
    VwpTelemetryIngestRequest req;
    req.series_id = series_id;
    req.txn_id = txn_id;
    req.sync_wal = sync_wal;
    req.use_gorilla_compression = use_gorilla_compression;
    req.points = std::move(points);

    std::vector<uint8_t> payload;
    Status st = encode_payload(req, payload);
    if (!st.ok()) {
        return st;
    }

    VwpDecodedFrame frame;
    st = call(VwpOpcode::TelemetryIngest, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpTelemetryIngestResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<VwpVectorSearchResponse> VwpTransportClient::vector_search(
    const VwpVectorSearchRequest& req) {
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::VectorSearch, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpVectorSearchResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<VwpTxnBeginResponse> VwpTransportClient::txn_begin(const VwpTxnBeginRequest& req) {
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::TxnBegin, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpTxnBeginResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Result<VwpTxnCommitResponse> VwpTransportClient::txn_commit(uint64_t txn_id) {
    VwpTxnControlRequest req{txn_id};
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::TxnCommit, payload, frame);
    if (!st.ok()) {
        return st;
    }
    st = unwrap_vwp_response_status(frame);
    if (!st.ok()) {
        return st;
    }
    VwpTxnCommitResponse resp{};
    st = decode_payload(frame.payload, resp);
    if (!st.ok()) {
        return st;
    }
    return resp;
}

Status VwpTransportClient::txn_rollback(uint64_t txn_id) {
    VwpTxnControlRequest req{txn_id};
    std::vector<uint8_t> payload;
    encode_payload(req, payload);

    VwpDecodedFrame frame;
    Status st = call(VwpOpcode::TxnRollback, payload, frame);
    if (!st.ok()) {
        return st;
    }
    return unwrap_vwp_response_status(frame);
}

uint64_t VwpTransportClient::bytes_sent() const noexcept {
    return impl_ ? impl_->total_bytes_sent : 0;
}

uint64_t VwpTransportClient::bytes_received() const noexcept {
    return impl_ ? impl_->total_bytes_received : 0;
}

// ============================================================================
// PooledConnection & ConnectionPool Implementation
// ============================================================================

PooledConnection::PooledConnection(ConnectionPool* pool,
                                   std::unique_ptr<VwpTransportClient> client) noexcept
    : pool_(pool), client_(std::move(client)), broken_(false) {}

PooledConnection::~PooledConnection() {
    release();
}

PooledConnection::PooledConnection(PooledConnection&& other) noexcept
    : pool_(other.pool_), client_(std::move(other.client_)), broken_(other.broken_) {
    other.pool_ = nullptr;
    other.broken_ = false;
}

PooledConnection& PooledConnection::operator=(PooledConnection&& other) noexcept {
    if (this != &other) {
        release();
        pool_ = other.pool_;
        client_ = std::move(other.client_);
        broken_ = other.broken_;
        other.pool_ = nullptr;
        other.broken_ = false;
    }
    return *this;
}

void PooledConnection::release() noexcept {
    if (pool_ != nullptr && client_ != nullptr) {
        pool_->return_connection(std::move(client_), broken_);
    }
    pool_ = nullptr;
    client_.reset();
    broken_ = false;
}

ConnectionPool::ConnectionPool(ConnectionPoolConfig config) : config_(std::move(config)) {
    if (config_.max_connections == 0) {
        config_.max_connections = 1;
    }
    if (config_.min_idle > config_.max_connections) {
        config_.min_idle = config_.max_connections;
    }
}

ConnectionPool::~ConnectionPool() {
    shutdown();
}

bool ConnectionPool::is_expired(const IdleEntry& entry,
                                std::chrono::steady_clock::time_point now) const noexcept {
    if (config_.idle_ttl_ms == 0) {
        return false;
    }
    const auto age_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - entry.last_used).count();
    return age_ms >= static_cast<int64_t>(config_.idle_ttl_ms);
}

Status ConnectionPool::warm_up() {
    while (true) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (closed_) {
                return Status::Aborted("ConnectionPool is shut down");
            }
            if (idle_.size() >= config_.min_idle ||
                (idle_.size() + active_count_ + creating_count_) >= config_.max_connections) {
                return Status::OK();
            }
            ++creating_count_;
        }

        auto client = std::make_unique<VwpTransportClient>();
        Status cst = client->connect(config_.endpoint, config_.client_options);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            --creating_count_;
            if (!cst.ok()) {
                cv_.notify_one();
                return cst;
            }
            ++connections_created_;
            if (closed_) {
                client->close();
                ++connections_destroyed_;
                cv_.notify_all();
                return Status::Aborted("ConnectionPool shut down during warm_up");
            }
            idle_.push_back(IdleEntry{std::move(client), std::chrono::steady_clock::now()});
        }
        cv_.notify_one();
    }
}

Result<PooledConnection> ConnectionPool::acquire(std::optional<uint64_t> timeout_override_ms) {
    const uint64_t timeout_ms = timeout_override_ms.value_or(config_.acquire_timeout_ms);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    for (;;) {
        std::unique_ptr<VwpTransportClient> candidate;
        bool should_create = false;

        {
            std::unique_lock<std::mutex> lock(mutex_);
            for (;;) {
                if (closed_) {
                    return Status::Aborted("ConnectionPool is shut down");
                }

                // Purge expired idle entries from the oldest end
                const auto now = std::chrono::steady_clock::now();
                while (!idle_.empty() && is_expired(idle_.front(), now)) {
                    idle_.front().client->close();
                    idle_.pop_front();
                    ++connections_destroyed_;
                    ++idle_evictions_;
                }

                if (!idle_.empty()) {
                    // LIFO reuse maximizes socket/CPU cache locality
                    candidate = std::move(idle_.back().client);
                    idle_.pop_back();
                    ++active_count_;
                    ++total_borrows_;
                    ++pool_hits_;
                    break;
                }

                if (active_count_ + creating_count_ < config_.max_connections) {
                    ++creating_count_;
                    ++pool_misses_;
                    should_create = true;
                    break;
                }

                if (timeout_ms == 0 || std::chrono::steady_clock::now() >= deadline) {
                    ++acquire_timeouts_;
                    return Status::TimedOut(
                        "ConnectionPool acquire timed out (max_connections=" +
                        std::to_string(config_.max_connections) + ")");
                }

                if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) {
                    if (idle_.empty() &&
                        (active_count_ + creating_count_) >= config_.max_connections) {
                        ++acquire_timeouts_;
                        return Status::TimedOut(
                            "ConnectionPool acquire timed out (max_connections=" +
                            std::to_string(config_.max_connections) + ")");
                    }
                }
            }
        }

        if (should_create) {
            auto fresh = std::make_unique<VwpTransportClient>();
            Status cst = fresh->connect(config_.endpoint, config_.client_options);
            std::lock_guard<std::mutex> lock(mutex_);
            --creating_count_;
            if (!cst.ok()) {
                cv_.notify_one();
                return cst;
            }
            ++connections_created_;
            if (closed_) {
                fresh->close();
                ++connections_destroyed_;
                cv_.notify_all();
                return Status::Aborted("ConnectionPool shut down during connect");
            }
            ++active_count_;
            ++total_borrows_;
            return PooledConnection(this, std::move(fresh));
        }

        // Validate borrowed idle connection outside the pool lock
        if (!candidate->is_connected()) {
            std::lock_guard<std::mutex> lock(mutex_);
            --active_count_;
            ++connections_destroyed_;
            ++health_check_failures_;
            cv_.notify_one();
            continue;
        }

        if (config_.health_check_on_borrow) {
            auto ping_res = candidate->ping(0x56545850ULL);
            if (!ping_res.ok()) {
                candidate->close();
                std::lock_guard<std::mutex> lock(mutex_);
                --active_count_;
                ++connections_destroyed_;
                ++health_check_failures_;
                cv_.notify_one();
                continue;
            }
        }

        return PooledConnection(this, std::move(candidate));
    }
}

void ConnectionPool::return_connection(std::unique_ptr<VwpTransportClient> client,
                                       bool broken) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_count_ > 0) {
            --active_count_;
        }
        ++total_returns_;

        if (closed_ || broken || !client || !client->is_connected() ||
            (idle_.size() + active_count_ + creating_count_) >= config_.max_connections) {
            if (client) {
                client->close();
            }
            ++connections_destroyed_;
        } else {
            idle_.push_back(IdleEntry{std::move(client), std::chrono::steady_clock::now()});
        }
    }
    cv_.notify_one();
}

size_t ConnectionPool::evict_expired_idle() {
    size_t evicted = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    for (auto it = idle_.begin(); it != idle_.end();) {
        if (is_expired(*it, now)) {
            it->client->close();
            it = idle_.erase(it);
            ++connections_destroyed_;
            ++idle_evictions_;
            ++evicted;
        } else {
            ++it;
        }
    }
    return evicted;
}

void ConnectionPool::shutdown() {
    std::deque<IdleEntry> to_close;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        to_close.swap(idle_);
        connections_destroyed_ += static_cast<uint64_t>(to_close.size());
    }
    cv_.notify_all();
    for (auto& entry : to_close) {
        if (entry.client) {
            entry.client->close();
        }
    }
}

ConnectionPoolStats ConnectionPool::stats() const noexcept {
    ConnectionPoolStats s{};
    std::lock_guard<std::mutex> lock(mutex_);
    s.active_connections = active_count_;
    s.idle_connections = idle_.size();
    s.max_connections = config_.max_connections;
    s.connections_created = connections_created_;
    s.connections_destroyed = connections_destroyed_;
    s.total_borrows = total_borrows_;
    s.total_returns = total_returns_;
    s.pool_hits = pool_hits_;
    s.pool_misses = pool_misses_;
    s.health_check_failures = health_check_failures_;
    s.idle_evictions = idle_evictions_;
    s.acquire_timeouts = acquire_timeouts_;
    return s;
}

} // namespace vortex
