#include "vortex/vortex.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace {

std::atomic<bool> g_shutdown_requested{false};

#if defined(_WIN32)
BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
        ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
        g_shutdown_requested.store(true, std::memory_order_release);
        return TRUE;
    }
    return FALSE;
}
#else
void posix_signal_handler(int) {
    g_shutdown_requested.store(true, std::memory_order_release);
}
#endif

void print_usage(const char* argv0) {
    std::cout
        << "VortexDB Async TCP / IPC Server Daemon (vortexd " << vortex::VORTEX_VERSION << ")\n"
        << "Native Async I/O Backend: "
        << vortex::async_io_backend_name(vortex::active_async_io_backend()) << "\n\n"
        << "Usage: " << argv0 << " [options]\n\n"
        << "Storage Options:\n"
        << "  --data-dir <path>         Persistent database directory\n"
        << "  --in-memory               Run ephemeral in-memory database (default if no --data-dir)\n"
        << "  --sync-wal                Force hardware WAL fsync on every commit\n"
        << "  --vector-dims <N>         Enable HNSW vector index with N dimensions\n"
        << "  --vector-metric <m>       Vector metric: l2 | cosine | dot (default: l2)\n"
        << "  --vector-fp16             Store HNSW vectors in IEEE-754 FP16 (50% RAM savings)\n\n"
        << "Network & IPC Options:\n"
        << "  --host <ipv4>             TCP bind address (default: 127.0.0.1)\n"
        << "  --port <port>             TCP port, 0 for ephemeral (default: "
        << vortex::VORTEX_DEFAULT_TCP_PORT << ")\n"
        << "  --no-tcp                  Disable TCP listener (IPC-only daemon)\n"
        << "  --ipc <path_or_pipe>      Enable local IPC (Unix socket path or Windows pipe name)\n"
        << "  --workers <N>             Worker thread-pool size (default: auto)\n"
        << "  --max-connections <N>     Maximum concurrent connections (default: 1024)\n"
        << "  --idle-timeout-ms <ms>    Close idle connections after ms (default: 0 = disabled)\n"
        << "  --lz77                    Enable built-in LZ77 wire compression for responses\n\n"
        << "General:\n"
        << "  --version                 Print version and exit\n"
        << "  -h, --help                Show this help message\n";
}

bool parse_u64(std::string_view text, uint64_t& out) {
    if (text.empty()) {
        return false;
    }
    try {
        size_t pos = 0;
        const std::string s(text);
        const unsigned long long v = std::stoull(s, &pos, 10);
        if (pos != s.size()) {
            return false;
        }
        out = static_cast<uint64_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace

int main(int argc, char* argv[]) {
    using namespace vortex;

    std::string data_dir;
    bool in_memory = false;
    bool sync_wal = false;
    uint32_t vector_dims = 0;
    MetricType vector_metric = MetricType::L2Distance;
    VectorPrecision vector_precision = VectorPrecision::FP32;

    AsyncServerConfig server_cfg{};
    server_cfg.enable_tcp = true;
    server_cfg.tcp_host = "127.0.0.1";
    server_cfg.tcp_port = VORTEX_DEFAULT_TCP_PORT;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto next_val = [&](std::string_view flag, std::string_view& out) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "[vortexd] Missing argument for " << flag << "\n";
                return false;
            }
            out = argv[++i];
            return true;
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        if (arg == "--version") {
            std::cout << "vortexd " << VORTEX_VERSION << " ("
                      << async_io_backend_name(active_async_io_backend()) << ")\n";
            return 0;
        }
        if (arg == "--in-memory") {
            in_memory = true;
        } else if (arg == "--sync-wal") {
            sync_wal = true;
        } else if (arg == "--no-tcp") {
            server_cfg.enable_tcp = false;
        } else if (arg == "--vector-fp16") {
            vector_precision = VectorPrecision::FP16;
        } else if (arg == "--lz77") {
            server_cfg.response_options.compression = VwpCompression::Lz77;
        } else if (arg == "--data-dir") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            data_dir = std::string(v);
        } else if (arg == "--host") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            server_cfg.tcp_host = std::string(v);
        } else if (arg == "--port") {
            std::string_view v;
            uint64_t p = 0;
            if (!next_val(arg, v) || !parse_u64(v, p) || p > 65535ULL) {
                std::cerr << "[vortexd] Invalid --port value\n";
                return 1;
            }
            server_cfg.tcp_port = static_cast<uint16_t>(p);
        } else if (arg == "--ipc") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            server_cfg.enable_ipc = true;
            server_cfg.ipc_endpoint = std::string(v);
        } else if (arg == "--workers") {
            std::string_view v;
            uint64_t n = 0;
            if (!next_val(arg, v) || !parse_u64(v, n)) {
                std::cerr << "[vortexd] Invalid --workers value\n";
                return 1;
            }
            server_cfg.worker_threads = static_cast<size_t>(n);
        } else if (arg == "--max-connections") {
            std::string_view v;
            uint64_t n = 0;
            if (!next_val(arg, v) || !parse_u64(v, n) || n == 0) {
                std::cerr << "[vortexd] Invalid --max-connections value\n";
                return 1;
            }
            server_cfg.max_connections = static_cast<size_t>(n);
        } else if (arg == "--idle-timeout-ms") {
            std::string_view v;
            uint64_t n = 0;
            if (!next_val(arg, v) || !parse_u64(v, n)) {
                std::cerr << "[vortexd] Invalid --idle-timeout-ms value\n";
                return 1;
            }
            server_cfg.idle_timeout_ms = n;
        } else if (arg == "--vector-dims") {
            std::string_view v;
            uint64_t n = 0;
            if (!next_val(arg, v) || !parse_u64(v, n) || n == 0 || n > 65536ULL) {
                std::cerr << "[vortexd] Invalid --vector-dims value\n";
                return 1;
            }
            vector_dims = static_cast<uint32_t>(n);
        } else if (arg == "--vector-metric") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            if (v == "l2") {
                vector_metric = MetricType::L2Distance;
            } else if (v == "cosine") {
                vector_metric = MetricType::CosineSimilarity;
            } else if (v == "dot") {
                vector_metric = MetricType::DotProduct;
            } else {
                std::cerr << "[vortexd] Unknown --vector-metric: " << v << "\n";
                return 1;
            }
        } else {
            std::cerr << "[vortexd] Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_dir.empty()) {
        in_memory = true;
    }

    VortexDBBuilder builder = VortexDB::builder();
    if (in_memory) {
        builder.in_memory(true);
    } else {
        builder.data_dir(data_dir).sync_wal_on_commit(sync_wal);
    }
    if (vector_dims > 0) {
        builder.with_vector_index(vector_dims, vector_metric, vector_precision);
    }

    auto db_res = builder.open();
    if (!db_res.ok()) {
        std::cerr << "[vortexd] Failed to open VortexDB: " << db_res.status().to_string() << "\n";
        return 1;
    }
    auto db = std::move(db_res.value());

    AsyncServer server(*db, server_cfg);
    Status start_st = server.start();
    if (!start_st.ok()) {
        std::cerr << "[vortexd] Failed to start AsyncServer: " << start_st.to_string() << "\n";
        return 1;
    }

#if defined(_WIN32)
    ::SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
    std::signal(SIGINT, posix_signal_handler);
    std::signal(SIGTERM, posix_signal_handler);
    std::signal(SIGPIPE, SIG_IGN);
#endif

    const AsyncServerStats init_stats = server.stats();
    std::cout << "[vortexd] VortexDB " << VORTEX_VERSION << " listening via "
              << async_io_backend_name(init_stats.backend)
              << " (workers=" << init_stats.worker_pool.worker_count
              << ", max_conns=" << server_cfg.max_connections << ")\n";
    if (server_cfg.enable_tcp) {
        std::cout << "[vortexd]   TCP: " << server_cfg.tcp_host << ":"
                  << server.bound_tcp_port() << "\n";
    }
    if (server_cfg.enable_ipc) {
        std::cout << "[vortexd]   IPC: " << server.bound_ipc_endpoint() << "\n";
    }
    std::cout << "[vortexd]   Storage: " << (in_memory ? "in-memory" : data_dir) << "\n"
              << std::flush;

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    const AsyncServerStats final_stats = server.stats();
    std::cout << "\n[vortexd] Shutting down (accepted=" << final_stats.total_connections_accepted
              << ", frames=" << final_stats.frames_processed
              << ", rx=" << final_stats.bytes_received
              << "B, tx=" << final_stats.bytes_sent << "B)...\n";
    server.stop();
    if (!in_memory) {
        Status cp = db->checkpoint();
        if (!cp.ok()) {
            std::cerr << "[vortexd] Checkpoint warning: " << cp.to_string() << "\n";
        }
    }
    (void)db->close();
    std::cout << "[vortexd] Clean shutdown complete.\n";
    return 0;
}
