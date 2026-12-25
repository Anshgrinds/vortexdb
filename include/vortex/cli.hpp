#pragma once

#include "client.hpp"
#include "server.hpp"
#include "types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

// ============================================================================
// Day 26: Interactive REPL CLI (`vortex-cli`), Tabular Formatter & Streaming Ingest
// ============================================================================

/**
 * @brief Output serialization format for CLI query results and statistics.
 */
enum class CliOutputFormat : uint8_t {
    Table = 0,   ///< Box-bordered ASCII table with auto-sized aligned columns
    Compact = 1, ///< Borderless space-aligned columns
    Csv = 2,     ///< RFC 4180 escaped comma-separated values
    Json = 3     ///< Structured JSON array of row objects
};

/**
 * @brief Supported streaming telemetry file formats for `INGEST`.
 */
enum class IngestFileFormat : uint8_t {
    Auto = 0,   ///< Infer format from file extension or leading non-whitespace byte
    Csv = 1,    ///< RFC 4180 CSV / TSV delimited telemetry rows
    Json = 2,   ///< JSON array `[ {...}, ... ]` or `{"points":[...]}` telemetry document
    Ndjson = 3  ///< Newline-delimited JSON objects (JSON Lines), streamed line-by-line
};

/**
 * @brief Connection target mode for CliReplEngine.
 */
enum class CliSessionMode : uint8_t {
    Disconnected = 0,
    EmbeddedMemory = 1,
    EmbeddedDisk = 2,
    RemoteTcp = 3,
    RemoteIpc = 4
};

[[nodiscard]] const char* cli_output_format_name(CliOutputFormat fmt) noexcept;
[[nodiscard]] const char* ingest_file_format_name(IngestFileFormat fmt) noexcept;
[[nodiscard]] const char* cli_session_mode_name(CliSessionMode mode) noexcept;

// ============================================================================
// Command Lexer & Tabular Result Formatter
// ============================================================================

/**
 * @brief Tokenize a REPL command line supporting single/double quotes, backslash
 *        escapes, inline `#` / `--` comments, and bracketed `[v1, v2, ...]` vectors.
 */
[[nodiscard]] Status tokenize_cli_line(std::string_view line,
                                       std::vector<std::string>& out_tokens);

/**
 * @brief Column alignment hint for TableFormatter.
 */
enum class ColumnAlign : uint8_t {
    Left = 0,
    Right = 1
};

/**
 * @brief Zero-dependency tabular result renderer supporting Table, Compact, CSV, and JSON.
 */
class TableFormatter {
public:
    TableFormatter() = default;
    explicit TableFormatter(std::vector<std::string> headers,
                            std::vector<ColumnAlign> alignments = {});

    void set_headers(std::vector<std::string> headers,
                     std::vector<ColumnAlign> alignments = {});
    void add_row(std::vector<std::string> cells);
    void set_max_column_width(size_t max_width) noexcept { max_col_width_ = max_width; }
    void set_ansi_colors(bool enable) noexcept { ansi_colors_ = enable; }

    [[nodiscard]] size_t row_count() const noexcept { return rows_.size(); }
    [[nodiscard]] size_t column_count() const noexcept { return headers_.size(); }
    [[nodiscard]] bool empty() const noexcept { return rows_.empty(); }

    [[nodiscard]] std::string render(CliOutputFormat format = CliOutputFormat::Table) const;

private:
    [[nodiscard]] std::string render_table(bool bordered) const;
    [[nodiscard]] std::string render_csv() const;
    [[nodiscard]] std::string render_json() const;

    std::vector<std::string> headers_;
    std::vector<ColumnAlign> alignments_;
    std::vector<std::vector<std::string>> rows_;
    size_t max_col_width_{72};
    bool ansi_colors_{false};
};

// ============================================================================
// Streaming CSV / JSON / NDJSON Telemetry Ingest Engine
// ============================================================================

/**
 * @brief Configuration for streaming CSV, JSON, and NDJSON telemetry file ingestion.
 */
struct TelemetryIngestOptions {
    IngestFileFormat format{IngestFileFormat::Auto};
    std::optional<uint64_t> default_series_id{std::nullopt}; ///< Used when input omits series_id
    size_t batch_size{4096};                                 ///< Points per atomic write / RPC batch
    char csv_delimiter{','};                                 ///< CSV field delimiter (e.g. ',' or '\t')
    bool csv_has_header{true};                               ///< Expect header row in CSV input
    bool use_gorilla_wire{true};                             ///< Gorilla-compress remote TCP/IPC batches
    bool sync_wal{false};                                    ///< Hardware WAL fsync per batch
    bool skip_parse_errors{false};                           ///< Continue past malformed rows & count errors
    size_t max_error_samples{5};                             ///< Error messages preserved in IngestReport
};

/**
 * @brief Telemetry ingestion summary and real-time throughput metrics.
 */
struct IngestReport {
    IngestFileFormat detected_format{IngestFileFormat::Auto};
    uint64_t lines_read{0};
    uint64_t records_parsed{0};
    uint64_t points_ingested{0};
    uint64_t string_kv_ingested{0};
    uint64_t vectors_ingested{0};
    uint64_t batches_committed{0};
    uint64_t parse_errors{0};
    uint64_t bytes_read{0};
    double elapsed_ms{0.0};
    std::vector<std::string> error_samples;

    [[nodiscard]] uint64_t total_items_ingested() const noexcept {
        return points_ingested + string_kv_ingested + vectors_ingested;
    }

    [[nodiscard]] double points_per_sec() const noexcept {
        if (elapsed_ms <= 0.0) {
            return 0.0;
        }
        return static_cast<double>(total_items_ingested()) / (elapsed_ms / 1000.0);
    }

    [[nodiscard]] double mb_per_sec() const noexcept {
        if (elapsed_ms <= 0.0) {
            return 0.0;
        }
        return (static_cast<double>(bytes_read) / (1024.0 * 1024.0)) / (elapsed_ms / 1000.0);
    }
};

using IngestProgressCallback = std::function<void(const IngestReport& progress)>;

/**
 * @brief Constant-memory streaming CSV / JSON / NDJSON telemetry file ingestor.
 *
 * Streams files chunk-by-chunk into either an embedded VortexDB instance or a remote
 * AsyncServer / `vortexd` daemon via VwpTransportClient (with optional Gorilla wire compression).
 */
class TelemetryStreamIngestor {
public:
    /**
     * @brief Stream a CSV, JSON, or NDJSON file into an embedded VortexDB instance.
     */
    [[nodiscard]] static Result<IngestReport> ingest_file(
        VortexDB& db,
        const std::filesystem::path& file_path,
        const TelemetryIngestOptions& options = {},
        const IngestProgressCallback& on_progress = nullptr);

    /**
     * @brief Stream telemetry from any std::istream into an embedded VortexDB instance.
     */
    [[nodiscard]] static Result<IngestReport> ingest_stream(
        VortexDB& db,
        std::istream& input,
        const TelemetryIngestOptions& options = {},
        const IngestProgressCallback& on_progress = nullptr);

    /**
     * @brief Stream a CSV, JSON, or NDJSON file into a remote VortexDB server over TCP/IPC.
     */
    [[nodiscard]] static Result<IngestReport> ingest_file_remote(
        VwpTransportClient& client,
        const std::filesystem::path& file_path,
        const TelemetryIngestOptions& options = {},
        const IngestProgressCallback& on_progress = nullptr);

    /**
     * @brief Stream telemetry from any std::istream into a remote VortexDB server over TCP/IPC.
     */
    [[nodiscard]] static Result<IngestReport> ingest_stream_remote(
        VwpTransportClient& client,
        std::istream& input,
        const TelemetryIngestOptions& options = {},
        const IngestProgressCallback& on_progress = nullptr);

    /**
     * @brief Auto-detect CSV vs JSON vs NDJSON from extension and leading bytes.
     */
    [[nodiscard]] static IngestFileFormat detect_format(
        const std::filesystem::path& file_path,
        std::string_view sample_prefix = {});
};

// ============================================================================
// Interactive REPL Engine (`CliReplEngine`)
// ============================================================================

/**
 * @brief Configuration for CliReplEngine.
 */
struct CliConfig {
    CliOutputFormat output_format{CliOutputFormat::Table};
    bool show_timing{true};
    bool ansi_colors{false};
    bool show_banner{true};
    size_t max_column_width{72};
    size_t max_history{500};
    VwpTransportClientOptions remote_client_options{};
};

/**
 * @brief Result returned by executing a single CLI command line.
 */
struct CliCommandResult {
    Status status{Status::OK()};
    std::string output;
    double elapsed_ms{0.0};
    bool exit_requested{false};
};

/**
 * @brief Full-featured interactive REPL & query execution engine for `vortex-cli`.
 *
 * Supports:
 * - Embedded in-memory & persistent disk databases (`VortexDB`)
 * - Remote TCP & local OS IPC connections (`VwpTransportClient` -> `vortexd`)
 * - KV CRUD, bounded range scans, tumbling/sliding rollups, HNSW hybrid vector search + EXPLAIN
 * - Stateful ACID MVCC transactions (`BEGIN`/`SAVEPOINT`/`COMMIT`/`ROLLBACK`)
 * - Real-time engine & daemon statistics (`STATS`, `WATCH STATS`)
 * - Streaming CSV / JSON / NDJSON telemetry file ingestion (`INGEST`)
 * - Tabular, Compact, CSV, and JSON output formatting
 */
class CliReplEngine {
public:
    explicit CliReplEngine(CliConfig config = {});
    ~CliReplEngine();

    CliReplEngine(const CliReplEngine&) = delete;
    CliReplEngine& operator=(const CliReplEngine&) = delete;
    CliReplEngine(CliReplEngine&&) = delete;
    CliReplEngine& operator=(CliReplEngine&&) = delete;

    // ------------------------------------------------------------------------
    // Session Attachment & Connection Lifecycle
    // ------------------------------------------------------------------------

    /**
     * @brief Attach to an externally owned embedded VortexDB instance (does not take ownership).
     */
    Status attach_embedded(VortexDB* db);

    /**
     * @brief Open and own a new embedded in-memory VortexDB instance.
     */
    Status open_in_memory(const VortexDBOptions& options = {});

    /**
     * @brief Open and own a persistent embedded VortexDB directory.
     */
    Status open_disk(const std::filesystem::path& data_dir, const VortexDBOptions& options = {});

    /**
     * @brief Connect to a remote AsyncServer / `vortexd` over TCP or local IPC.
     */
    Status connect_remote(const VwpEndpoint& endpoint);

    /**
     * @brief Close active embedded DB or remote connection cleanly (rolling back open txn).
     */
    void disconnect();

    [[nodiscard]] CliSessionMode session_mode() const noexcept;
    [[nodiscard]] bool is_connected() const noexcept;
    [[nodiscard]] bool in_transaction() const noexcept;
    [[nodiscard]] std::string prompt() const;
    [[nodiscard]] std::string banner() const;

    // ------------------------------------------------------------------------
    // Command & Interactive Stream Execution
    // ------------------------------------------------------------------------

    /**
     * @brief Parse and execute a single CLI command line.
     */
    [[nodiscard]] CliCommandResult execute_line(std::string_view line);

    /**
     * @brief Execute commands from a script file line-by-line.
     */
    [[nodiscard]] CliCommandResult execute_script_file(const std::filesystem::path& script_path);

    /**
     * @brief Run an interactive or piped REPL loop over `in` / `out` / `err`.
     * @param interactive Print banner and prompts when true (TTY); silent scripting when false.
     * @return Process exit code (0 on clean exit, non-zero on fatal non-interactive error).
     */
    int run_loop(std::istream& in, std::ostream& out, std::ostream& err, bool interactive = true);

    // ------------------------------------------------------------------------
    // Configuration & Introspection
    // ------------------------------------------------------------------------

    [[nodiscard]] CliOutputFormat output_format() const noexcept { return config_.output_format; }
    void set_output_format(CliOutputFormat fmt) noexcept { config_.output_format = fmt; }
    [[nodiscard]] bool show_timing() const noexcept { return config_.show_timing; }
    void set_show_timing(bool enable) noexcept { config_.show_timing = enable; }
    [[nodiscard]] const std::vector<std::string>& history() const noexcept { return history_; }
    [[nodiscard]] VortexDB* embedded_db() noexcept;
    [[nodiscard]] VwpTransportClient* remote_client() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    CliConfig config_{};
    std::vector<std::string> history_;
};

} // namespace vortex
