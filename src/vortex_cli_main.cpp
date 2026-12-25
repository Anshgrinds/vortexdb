#include "vortex/vortex.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#  include <io.h>
#else
#  include <unistd.h>
#endif

namespace {

bool stdin_is_tty() noexcept {
#if defined(_WIN32)
    return ::_isatty(::_fileno(stdin)) != 0;
#else
    return ::isatty(STDIN_FILENO) != 0;
#endif
}

bool stdout_is_tty() noexcept {
#if defined(_WIN32)
    return ::_isatty(::_fileno(stdout)) != 0;
#else
    return ::isatty(STDOUT_FILENO) != 0;
#endif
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

void print_usage(const char* argv0) {
    std::cout
        << "VortexDB Interactive REPL CLI (vortex-cli " << vortex::VORTEX_VERSION << ")\n\n"
        << "Usage: " << argv0 << " [options]\n\n"
        << "Connection / Storage Mode:\n"
        << "  --in-memory               Open ephemeral embedded in-memory DB (default)\n"
        << "  --data-dir <path>         Open persistent embedded VortexDB directory\n"
        << "  --connect <host:port>     Connect to remote vortexd server via TCP\n"
        << "  --ipc <path_or_pipe>      Connect to local vortexd server via IPC\n"
        << "  --vector-dims <N>         Initialize HNSW vector index (embedded mode)\n"
        << "  --vector-metric <m>       l2 | cosine | dot (default: l2)\n"
        << "  --vector-fp16             Store vectors in FP16 (50% RAM savings)\n\n"
        << "Formatting & REPL Options:\n"
        << "  --format <fmt>            Output format: table | compact | csv | json (default: table)\n"
        << "  --color                   Enable ANSI colored table headers\n"
        << "  --no-color                Disable ANSI colors\n"
        << "  --no-timing               Hide per-query execution timing footer\n"
        << "  --no-banner               Suppress startup banner\n\n"
        << "Scripting & Streaming Ingest:\n"
        << "  -e, --exec <cmd>          Execute a single REPL command (repeatable) and exit\n"
        << "  --script <file>           Execute a command script file and exit\n"
        << "  --ingest <file>           Stream-ingest CSV / JSON / NDJSON telemetry file\n"
        << "  --ingest-format <fmt>     auto | csv | json | ndjson (default: auto)\n"
        << "  --series <id>             Default series_id when omitted in telemetry file\n"
        << "  --batch-size <N>          Points per ingest commit batch (default: 4096)\n"
        << "  --delimiter <ch>          CSV delimiter character or 'tab' (default: ',')\n"
        << "  --no-header               Treat CSV input as headerless\n"
        << "  --skip-errors             Skip malformed rows during ingest and report count\n"
        << "  --sync-wal                Force hardware WAL fsync on ingested batches\n\n"
        << "General:\n"
        << "  -v, --version             Print version and exit\n"
        << "  -h, --help                Show this help message\n";
}

} // namespace

int main(int argc, char* argv[]) {
    using namespace vortex;

    std::string data_dir;
    std::string connect_tcp;
    std::string connect_ipc;
    bool in_memory = false;

    uint32_t vector_dims = 0;
    MetricType vector_metric = MetricType::L2Distance;
    VectorPrecision vector_precision = VectorPrecision::FP32;

    CliConfig cli_cfg{};
    cli_cfg.ansi_colors = stdout_is_tty();

    std::vector<std::string> exec_commands;
    std::string script_file;
    std::string ingest_file;
    TelemetryIngestOptions ingest_opts{};

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto next_val = [&](std::string_view flag, std::string_view& out) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "[vortex-cli] Missing value for " << flag << "\n";
                return false;
            }
            out = argv[++i];
            return true;
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        if (arg == "-v" || arg == "--version") {
            std::cout << "vortex-cli " << VORTEX_VERSION << "\n";
            return 0;
        }
        if (arg == "--in-memory") {
            in_memory = true;
        } else if (arg == "--data-dir") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            data_dir = std::string(v);
        } else if (arg == "--connect") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            connect_tcp = std::string(v);
        } else if (arg == "--ipc") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            connect_ipc = std::string(v);
        } else if (arg == "--vector-dims") {
            std::string_view v;
            uint64_t n = 0;
            if (!next_val(arg, v) || !parse_u64(v, n) || n == 0 || n > 65536ULL) {
                std::cerr << "[vortex-cli] Invalid --vector-dims\n";
                return 1;
            }
            vector_dims = static_cast<uint32_t>(n);
        } else if (arg == "--vector-metric") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            if (v == "l2") vector_metric = MetricType::L2Distance;
            else if (v == "cosine") vector_metric = MetricType::CosineSimilarity;
            else if (v == "dot") vector_metric = MetricType::DotProduct;
            else {
                std::cerr << "[vortex-cli] Invalid --vector-metric: " << v << "\n";
                return 1;
            }
        } else if (arg == "--vector-fp16") {
            vector_precision = VectorPrecision::FP16;
        } else if (arg == "--format") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            if (v == "table") cli_cfg.output_format = CliOutputFormat::Table;
            else if (v == "compact") cli_cfg.output_format = CliOutputFormat::Compact;
            else if (v == "csv") cli_cfg.output_format = CliOutputFormat::Csv;
            else if (v == "json") cli_cfg.output_format = CliOutputFormat::Json;
            else {
                std::cerr << "[vortex-cli] Invalid --format: " << v << "\n";
                return 1;
            }
        } else if (arg == "--color") {
            cli_cfg.ansi_colors = true;
        } else if (arg == "--no-color") {
            cli_cfg.ansi_colors = false;
        } else if (arg == "--no-timing") {
            cli_cfg.show_timing = false;
        } else if (arg == "--no-banner") {
            cli_cfg.show_banner = false;
        } else if (arg == "-e" || arg == "--exec") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            exec_commands.emplace_back(v);
        } else if (arg == "--script") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            script_file = std::string(v);
        } else if (arg == "--ingest") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            ingest_file = std::string(v);
        } else if (arg == "--ingest-format") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            if (v == "auto") ingest_opts.format = IngestFileFormat::Auto;
            else if (v == "csv") ingest_opts.format = IngestFileFormat::Csv;
            else if (v == "json") ingest_opts.format = IngestFileFormat::Json;
            else if (v == "ndjson" || v == "jsonl") ingest_opts.format = IngestFileFormat::Ndjson;
            else {
                std::cerr << "[vortex-cli] Invalid --ingest-format: " << v << "\n";
                return 1;
            }
        } else if (arg == "--series") {
            std::string_view v;
            uint64_t sid = 0;
            if (!next_val(arg, v) || !parse_u64(v, sid)) {
                std::cerr << "[vortex-cli] Invalid --series\n";
                return 1;
            }
            ingest_opts.default_series_id = sid;
        } else if (arg == "--batch-size") {
            std::string_view v;
            uint64_t n = 0;
            if (!next_val(arg, v) || !parse_u64(v, n) || n == 0) {
                std::cerr << "[vortex-cli] Invalid --batch-size\n";
                return 1;
            }
            ingest_opts.batch_size = static_cast<size_t>(n);
        } else if (arg == "--delimiter") {
            std::string_view v;
            if (!next_val(arg, v)) return 1;
            if (v == "tab" || v == "\\t") ingest_opts.csv_delimiter = '\t';
            else if (v.size() == 1) ingest_opts.csv_delimiter = v[0];
            else {
                std::cerr << "[vortex-cli] Invalid --delimiter\n";
                return 1;
            }
        } else if (arg == "--no-header") {
            ingest_opts.csv_has_header = false;
        } else if (arg == "--skip-errors") {
            ingest_opts.skip_parse_errors = true;
        } else if (arg == "--sync-wal") {
            ingest_opts.sync_wal = true;
        } else {
            std::cerr << "[vortex-cli] Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    CliReplEngine cli(cli_cfg);

    // Establish initial embedded or remote session
    Status conn_st = Status::OK();
    if (!connect_tcp.empty()) {
        std::string host = "127.0.0.1";
        uint16_t port = VORTEX_DEFAULT_TCP_PORT;
        const size_t colon = connect_tcp.rfind(':');
        if (colon != std::string::npos) {
            host = connect_tcp.substr(0, colon);
            uint64_t p = 0;
            if (!parse_u64(connect_tcp.substr(colon + 1), p) || p == 0 || p > 65535ULL) {
                std::cerr << "[vortex-cli] Invalid --connect port\n";
                return 1;
            }
            port = static_cast<uint16_t>(p);
        } else {
            host = connect_tcp;
        }
        conn_st = cli.connect_remote(VwpEndpoint::tcp(host, port));
    } else if (!connect_ipc.empty()) {
        conn_st = cli.connect_remote(VwpEndpoint::ipc(connect_ipc));
    } else if (!data_dir.empty() && !in_memory) {
        VortexDBOptions opts{};
        if (vector_dims > 0) {
            opts.enable_vector_index = true;
            opts.vector_config.dimensions = vector_dims;
            opts.vector_config.metric = vector_metric;
            opts.vector_config.storage_precision = vector_precision;
        }
        conn_st = cli.open_disk(data_dir, opts);
    } else {
        VortexDBOptions opts{};
        if (vector_dims > 0) {
            opts.enable_vector_index = true;
            opts.vector_config.dimensions = vector_dims;
            opts.vector_config.metric = vector_metric;
            opts.vector_config.storage_precision = vector_precision;
        }
        conn_st = cli.open_in_memory(opts);
    }

    if (!conn_st.ok()) {
        std::cerr << "[vortex-cli] Failed to initialize session: " << conn_st.to_string() << "\n";
        return 1;
    }

    // 1. Direct CLI streaming ingest mode (`--ingest <file>`)
    if (!ingest_file.empty()) {
        auto progress_cb = [&](const IngestReport& r) {
            if (stdout_is_tty()) {
                std::cerr << "\r[ingest] lines=" << r.lines_read
                          << " points=" << r.points_ingested
                          << " vectors=" << r.vectors_ingested
                          << " batches=" << r.batches_committed
                          << " errors=" << r.parse_errors << std::flush;
            }
        };
        auto res = cli.embedded_db() != nullptr
                       ? TelemetryStreamIngestor::ingest_file(
                             *cli.embedded_db(), ingest_file, ingest_opts, progress_cb)
                       : TelemetryStreamIngestor::ingest_file_remote(
                             *cli.remote_client(), ingest_file, ingest_opts, progress_cb);
        if (stdout_is_tty()) {
            std::cerr << "\n";
        }
        if (!res.ok()) {
            std::cerr << "[vortex-cli] Ingest failed: " << res.status().to_string() << "\n";
            return 1;
        }
        TableFormatter tf({"metric", "value"}, {ColumnAlign::Left, ColumnAlign::Right});
        tf.set_ansi_colors(cli_cfg.ansi_colors);
        tf.add_row({"file", ingest_file});
        tf.add_row({"format", ingest_file_format_name(res->detected_format)});
        tf.add_row({"points_ingested", std::to_string(res->points_ingested)});
        tf.add_row({"string_kv_ingested", std::to_string(res->string_kv_ingested)});
        tf.add_row({"vectors_ingested", std::to_string(res->vectors_ingested)});
        tf.add_row({"batches_committed", std::to_string(res->batches_committed)});
        tf.add_row({"parse_errors", std::to_string(res->parse_errors)});
        tf.add_row({"elapsed_ms", std::to_string(static_cast<uint64_t>(res->elapsed_ms))});
        std::cout << tf.render(cli_cfg.output_format);
        if (exec_commands.empty() && script_file.empty()) {
            return 0;
        }
    }

    // 2. Script execution mode (`--script <file>`)
    if (!script_file.empty()) {
        CliCommandResult sr = cli.execute_script_file(script_file);
        if (!sr.output.empty()) {
            std::cout << sr.output;
        }
        if (!sr.status.ok()) {
            std::cerr << "[vortex-cli] " << sr.status.to_string() << "\n";
            return 1;
        }
        if (exec_commands.empty()) {
            return 0;
        }
    }

    // 3. One-shot command mode (`-e / --exec`)
    if (!exec_commands.empty()) {
        for (const auto& cmd : exec_commands) {
            CliCommandResult cr = cli.execute_line(cmd);
            if (!cr.output.empty()) {
                std::cout << cr.output;
            }
            if (!cr.status.ok() && cr.status.code() != StatusCode::NotFound) {
                std::cerr << "[vortex-cli] " << cr.status.to_string() << "\n";
                return 1;
            }
            if (cr.exit_requested) {
                break;
            }
        }
        return 0;
    }

    // 4. Interactive / Piped REPL Loop
    return cli.run_loop(std::cin, std::cout, std::cerr, stdin_is_tty());
}
