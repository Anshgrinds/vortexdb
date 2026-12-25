#include "vortex/cli.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>

namespace vortex {

namespace {

inline constexpr const char* kCliVersion = "0.26.0";

std::string to_upper(std::string_view sv) {
    std::string out(sv);
    for (char& ch : out) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string to_lower(std::string_view sv) {
    std::string out(sv);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string trim_copy(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) {
        ++b;
    }
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) {
        --e;
    }
    return std::string(sv.substr(b, e - b));
}

bool parse_u64_strict(std::string_view sv, uint64_t& out) {
    std::string s = trim_copy(sv);
    if (s.empty() || s[0] == '-') {
        return false;
    }
    int base = 10;
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        base = 16;
    }
    char* endptr = nullptr;
    errno = 0;
    const unsigned long long val = std::strtoull(s.c_str(), &endptr, base);
    if (errno != 0 || endptr == s.c_str() || *endptr != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
}

bool parse_f64_strict(std::string_view sv, double& out) {
    std::string s = trim_copy(sv);
    if (s.empty()) {
        return false;
    }
    char* endptr = nullptr;
    errno = 0;
    const double val = std::strtod(s.c_str(), &endptr);
    if (errno != 0 || endptr == s.c_str() || *endptr != '\0' || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

Status parse_float_vector_literal(std::string_view text, std::vector<float>& out) {
    out.clear();
    std::string s = trim_copy(text);
    if (s.size() < 2 || s.front() != '[' || s.back() != ']') {
        return Status::InvalidArgument("Vector literal must be enclosed in '[' and ']'");
    }
    std::string inner = trim_copy(std::string_view(s).substr(1, s.size() - 2));
    if (inner.empty()) {
        return Status::InvalidArgument("Vector literal cannot be empty");
    }

    size_t pos = 0;
    while (pos < inner.size()) {
        while (pos < inner.size() &&
               (std::isspace(static_cast<unsigned char>(inner[pos])) || inner[pos] == ',')) {
            ++pos;
        }
        if (pos >= inner.size()) {
            break;
        }
        size_t end = pos;
        while (end < inner.size() && inner[end] != ',' &&
               !std::isspace(static_cast<unsigned char>(inner[end]))) {
            ++end;
        }
        double v = 0.0;
        if (!parse_f64_strict(std::string_view(inner).substr(pos, end - pos), v)) {
            return Status::InvalidArgument("Invalid float element in vector literal: " +
                                           inner.substr(pos, end - pos));
        }
        out.push_back(static_cast<float>(v));
        pos = end;
    }

    if (out.empty()) {
        return Status::InvalidArgument("Vector literal contains no numeric elements");
    }
    return Status::OK();
}

std::string format_double(double v, int precision = 6) {
    if (!std::isfinite(v)) {
        if (std::isnan(v)) return "NaN";
        return v > 0 ? "Inf" : "-Inf";
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    std::string s = oss.str();
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') {
            s.pop_back();
        }
        if (!s.empty() && s.back() == '.') {
            s.pop_back();
        }
    }
    if (s == "-0") {
        s = "0";
    }
    return s;
}

std::string format_bytes_human(uint64_t bytes) {
    const char* units[] = {"B", "KB", "MB", "GB", "TB"};
    double val = static_cast<double>(bytes);
    size_t idx = 0;
    while (val >= 1024.0 && idx < 4) {
        val /= 1024.0;
        ++idx;
    }
    if (idx == 0) {
        return std::to_string(bytes) + " B";
    }
    return format_double(val, 2) + " " + units[idx];
}

std::string format_hex(std::string_view raw) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(raw.size() * 2 + 2);
    out += "0x";
    for (unsigned char c : raw) {
        out.push_back(kHex[(c >> 4) & 0x0Fu]);
        out.push_back(kHex[c & 0x0Fu]);
    }
    return out;
}

bool is_printable_text(std::string_view raw) {
    for (unsigned char c : raw) {
        if (c == '\0') {
            return false;
        }
        if (c < 0x20u && c != '\t' && c != '\n' && c != '\r') {
            return false;
        }
    }
    return true;
}

std::string format_value_display(std::string_view raw, std::string_view mode) {
    if (mode == "f64" || mode == "double") {
        double v = 0.0;
        if (decode_float64_le(raw, v)) {
            return format_double(v, 6);
        }
        return "<non-f64:" + std::to_string(raw.size()) + "B>";
    }
    if (mode == "hex") {
        return format_hex(raw);
    }
    if (mode == "str" || mode == "string") {
        return std::string(raw);
    }
    // Auto mode: prefer printable UTF-8 text, else decode 8-byte Float64LE, else hex preview
    if (!raw.empty() && is_printable_text(raw)) {
        return std::string(raw);
    }
    double v = 0.0;
    if (raw.size() == 8 && decode_float64_le(raw, v) && std::isfinite(v)) {
        return format_double(v, 6);
    }
    return format_hex(raw);
}

std::string escape_json_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string escape_csv_cell(std::string_view s) {
    bool need_quotes = false;
    for (char c : s) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            need_quotes = true;
            break;
        }
    }
    if (!need_quotes) {
        return std::string(s);
    }
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') {
            out += "\"\"";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

std::string truncate_cell(std::string_view s, size_t max_w) {
    if (max_w == 0 || s.size() <= max_w) {
        return std::string(s);
    }
    if (max_w <= 3) {
        return std::string(s.substr(0, max_w));
    }
    return std::string(s.substr(0, max_w - 3)) + "...";
}

// ============================================================================
// Streaming Telemetry Record & Dual-Mode Batched Sink
// ============================================================================

struct ParsedTelemetryRecord {
    bool has_series{false};
    uint64_t series_id{0};
    bool has_timestamp{false};
    Timestamp timestamp{0};

    bool has_numeric_value{false};
    double numeric_value{0.0};
    bool has_string_value{false};
    std::string string_value;

    bool has_vector{false};
    std::vector<float> vector_values;
    bool has_vector_id{false};
    VectorId vector_id{0};
    uint64_t tag_bits{0};
};

class IngestSink {
public:
    IngestSink(VortexDB* db,
               VwpTransportClient* remote,
               const TelemetryIngestOptions& options,
               IngestReport& report,
               const IngestProgressCallback& progress_cb)
        : db_(db),
          remote_(remote),
          options_(options),
          report_(report),
          progress_cb_(progress_cb) {
        effective_batch_ = options_.batch_size > 0 ? options_.batch_size : 4096u;
    }

    Status push(ParsedTelemetryRecord&& rec) {
        if (!rec.has_series) {
            if (!options_.default_series_id.has_value()) {
                return Status::InvalidArgument(
                    "Record missing series_id and no default SERIES specified");
            }
            rec.series_id = *options_.default_series_id;
            rec.has_series = true;
        }
        if (!rec.has_timestamp) {
            return Status::InvalidArgument("Record missing timestamp");
        }
        if (!rec.has_numeric_value && !rec.has_string_value && !rec.has_vector) {
            return Status::InvalidArgument("Record has neither value nor vector field");
        }

        ++report_.records_parsed;

        if (rec.has_vector) {
            if (db_ == nullptr) {
                return Status::NotSupported(
                    "Vector column ingestion requires embedded mode (VWP v1 has no VectorPut)");
            }
            if (!db_->has_vector_index()) {
                HnswConfig hcfg{};
                hcfg.dimensions = static_cast<uint32_t>(rec.vector_values.size());
                hcfg.metric = MetricType::L2Distance;
                hcfg.storage_precision = VectorPrecision::FP32;
                Status en_st = db_->enable_vector_index(hcfg);
                if (!en_st.ok()) {
                    return en_st;
                }
            }
            const VectorId vid = rec.has_vector_id ? rec.vector_id : next_auto_vector_id_++;
            Status vst = db_->upsert_vector(
                vid, VectorSpan(rec.vector_values), rec.series_id, rec.timestamp, rec.tag_bits);
            if (!vst.ok()) {
                return vst;
            }
            ++report_.vectors_ingested;
        }

        if (rec.has_numeric_value) {
            numeric_batches_[rec.series_id].push_back(
                DataPoint{rec.timestamp, rec.numeric_value});
            ++pending_count_;
        } else if (rec.has_string_value) {
            string_ops_.push_back(
                WriteBatchOp{rec.series_id, rec.timestamp, EntryType::Put, std::move(rec.string_value)});
            ++pending_count_;
        }

        if (pending_count_ >= effective_batch_) {
            return flush();
        }
        return Status::OK();
    }

    Status flush() {
        if (numeric_batches_.empty() && string_ops_.empty()) {
            return Status::OK();
        }

        for (auto& [sid, pts] : numeric_batches_) {
            if (pts.empty()) {
                continue;
            }
            if (db_ != nullptr) {
                auto res = db_->ingest_telemetry(sid)
                               .points(pts)
                               .sync_wal(options_.sync_wal)
                               .commit();
                if (!res.ok()) {
                    return res.status();
                }
                report_.points_ingested += static_cast<uint64_t>(res->ingested_count);
                ++report_.batches_committed;
            } else if (remote_ != nullptr) {
                auto res = remote_->telemetry_ingest(
                    sid, std::move(pts), options_.use_gorilla_wire, 0, options_.sync_wal);
                if (!res.ok()) {
                    return res.status();
                }
                report_.points_ingested += static_cast<uint64_t>(res->ingested_count);
                ++report_.batches_committed;
            }
        }
        numeric_batches_.clear();

        if (!string_ops_.empty()) {
            const uint64_t count = static_cast<uint64_t>(string_ops_.size());
            if (db_ != nullptr) {
                auto wb = db_->write_batch();
                wb.sync_wal(options_.sync_wal);
                for (const auto& op : string_ops_) {
                    wb.put(op.series_id, op.timestamp, op.value);
                }
                auto res = wb.commit();
                if (!res.ok()) {
                    return res.status();
                }
            } else if (remote_ != nullptr) {
                auto res = remote_->batch_write(std::move(string_ops_), 0, options_.sync_wal);
                if (!res.ok()) {
                    return res.status();
                }
            }
            string_ops_.clear();
            report_.string_kv_ingested += count;
            ++report_.batches_committed;
        }

        pending_count_ = 0;
        if (progress_cb_) {
            progress_cb_(report_);
        }
        return Status::OK();
    }

private:
    VortexDB* db_{nullptr};
    VwpTransportClient* remote_{nullptr};
    TelemetryIngestOptions options_{};
    IngestReport& report_;
    IngestProgressCallback progress_cb_;
    size_t effective_batch_{4096};
    size_t pending_count_{0};
    VectorId next_auto_vector_id_{1};

    std::unordered_map<uint64_t, std::vector<DataPoint>> numeric_batches_;
    std::vector<WriteBatchOp> string_ops_;
};

// ============================================================================
// RFC 4180 CSV Row Parser
// ============================================================================

Status parse_csv_fields(std::string_view line, char delim, std::vector<std::string>& out_fields) {
    out_fields.clear();
    if (!line.empty() && line.back() == '\r') {
        line.remove_suffix(1);
    }

    size_t i = 0;
    const size_t n = line.size();
    for (;;) {
        std::string field;
        if (i < n && line[i] == '"') {
            ++i; // consume opening quote
            bool closed = false;
            while (i < n) {
                if (line[i] == '"') {
                    if (i + 1 < n && line[i + 1] == '"') {
                        field.push_back('"');
                        i += 2;
                    } else {
                        ++i;
                        closed = true;
                        break;
                    }
                } else {
                    field.push_back(line[i++]);
                }
            }
            if (!closed) {
                return Status::InvalidArgument("Unterminated quoted CSV field");
            }
            while (i < n && line[i] == ' ') {
                ++i;
            }
            if (i < n && line[i] != delim) {
                return Status::InvalidArgument("Unexpected trailing characters after CSV quote");
            }
        } else {
            const size_t start = i;
            while (i < n && line[i] != delim) {
                ++i;
            }
            field.assign(line.substr(start, i - start));
        }

        out_fields.push_back(std::move(field));
        if (i >= n) {
            break;
        }
        ++i; // consume delimiter
    }
    return Status::OK();
}

// ============================================================================
// Zero-Dependency RFC 8259 JSON Object Parser (For NDJSON & Streaming Arrays)
// ============================================================================

class JsonParser {
public:
    explicit JsonParser(std::string_view text) noexcept : text_(text), pos_(0) {}

    void skip_ws() noexcept {
        while (pos_ < text_.size() &&
               (text_[pos_] == ' ' || text_[pos_] == '\t' ||
                text_[pos_] == '\r' || text_[pos_] == '\n')) {
            ++pos_;
        }
    }

    [[nodiscard]] bool eof() const noexcept { return pos_ >= text_.size(); }

    Status parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= text_.size() || text_[pos_] != '"') {
            return Status::InvalidArgument("Expected JSON string opening quote");
        }
        ++pos_;
        out.clear();
        while (pos_ < text_.size()) {
            const char c = text_[pos_++];
            if (c == '"') {
                return Status::OK();
            }
            if (c == '\\') {
                if (pos_ >= text_.size()) {
                    return Status::InvalidArgument("Truncated JSON escape sequence");
                }
                const char esc = text_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > text_.size()) {
                            return Status::InvalidArgument("Truncated JSON \\uXXXX escape");
                        }
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = text_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                            else return Status::InvalidArgument("Invalid hex digit in \\uXXXX");
                        }
                        if (code <= 0x7Fu) {
                            out.push_back(static_cast<char>(code));
                        } else if (code <= 0x7FFu) {
                            out.push_back(static_cast<char>(0xC0u | (code >> 6)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (code >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        return Status::InvalidArgument("Unknown JSON escape character");
                }
            } else {
                out.push_back(c);
            }
        }
        return Status::InvalidArgument("Unterminated JSON string");
    }

    Status parse_number_token(std::string& out_token) {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < text_.size() && text_[pos_] == '-') {
            ++pos_;
        }
        while (pos_ < text_.size() &&
               (std::isdigit(static_cast<unsigned char>(text_[pos_])) ||
                text_[pos_] == '.' || text_[pos_] == 'e' || text_[pos_] == 'E' ||
                text_[pos_] == '+' || text_[pos_] == '-')) {
            ++pos_;
        }
        if (pos_ == start) {
            return Status::InvalidArgument("Expected JSON number");
        }
        out_token.assign(text_.substr(start, pos_ - start));
        return Status::OK();
    }

    Status skip_value(int depth = 0) {
        if (depth > 64) {
            return Status::InvalidArgument("JSON nesting depth exceeded");
        }
        skip_ws();
        if (pos_ >= text_.size()) {
            return Status::InvalidArgument("Unexpected EOF in JSON value");
        }
        const char c = text_[pos_];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (pos_ < text_.size() && text_[pos_] == '}') {
                ++pos_;
                return Status::OK();
            }
            for (;;) {
                std::string k;
                Status st = parse_string(k);
                if (!st.ok()) return st;
                skip_ws();
                if (pos_ >= text_.size() || text_[pos_] != ':') {
                    return Status::InvalidArgument("Expected ':' in JSON object");
                }
                ++pos_;
                st = skip_value(depth + 1);
                if (!st.ok()) return st;
                skip_ws();
                if (pos_ < text_.size() && text_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < text_.size() && text_[pos_] == '}') {
                    ++pos_;
                    return Status::OK();
                }
                return Status::InvalidArgument("Expected ',' or '}' in JSON object");
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (pos_ < text_.size() && text_[pos_] == ']') {
                ++pos_;
                return Status::OK();
            }
            for (;;) {
                Status st = skip_value(depth + 1);
                if (!st.ok()) return st;
                skip_ws();
                if (pos_ < text_.size() && text_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < text_.size() && text_[pos_] == ']') {
                    ++pos_;
                    return Status::OK();
                }
                return Status::InvalidArgument("Expected ',' or ']' in JSON array");
            }
        }
        if (text_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return Status::OK();
        }
        if (text_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return Status::OK();
        }
        if (text_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return Status::OK();
        }
        std::string num;
        double d = 0.0;
        Status st = parse_number_token(num);
        if (!st.ok() || !parse_f64_strict(num, d)) {
            return Status::InvalidArgument("Invalid JSON token");
        }
        return Status::OK();
    }

    Status parse_float_array(std::vector<float>& out) {
        out.clear();
        skip_ws();
        if (pos_ >= text_.size() || text_[pos_] != '[') {
            return Status::InvalidArgument("Expected '[' for JSON vector array");
        }
        ++pos_;
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            ++pos_;
            return Status::InvalidArgument("JSON vector array cannot be empty");
        }
        for (;;) {
            std::string tok;
            Status st = parse_number_token(tok);
            if (!st.ok()) return st;
            double v = 0.0;
            if (!parse_f64_strict(tok, v)) {
                return Status::InvalidArgument("Invalid float in JSON vector array: " + tok);
            }
            out.push_back(static_cast<float>(v));
            skip_ws();
            if (pos_ < text_.size() && text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < text_.size() && text_[pos_] == ']') {
                ++pos_;
                return Status::OK();
            }
            return Status::InvalidArgument("Expected ',' or ']' in JSON vector array");
        }
    }

    Status parse_telemetry_object(ParsedTelemetryRecord& out) {
        out = ParsedTelemetryRecord{};
        skip_ws();
        if (pos_ >= text_.size() || text_[pos_] != '{') {
            return Status::InvalidArgument("Expected '{' for JSON telemetry object");
        }
        ++pos_;
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
            return Status::InvalidArgument("Empty JSON telemetry object");
        }

        for (;;) {
            std::string key;
            Status st = parse_string(key);
            if (!st.ok()) return st;
            skip_ws();
            if (pos_ >= text_.size() || text_[pos_] != ':') {
                return Status::InvalidArgument("Expected ':' after JSON key '" + key + "'");
            }
            ++pos_;
            skip_ws();

            const std::string lkey = to_lower(key);
            if (lkey == "series_id" || lkey == "series" || lkey == "sid" || lkey == "metric_id") {
                uint64_t val = 0;
                if (pos_ < text_.size() && text_[pos_] == '"') {
                    std::string s;
                    st = parse_string(s);
                    if (!st.ok() || !parse_u64_strict(s, val)) {
                        return Status::InvalidArgument("Invalid series_id value");
                    }
                } else {
                    std::string num;
                    st = parse_number_token(num);
                    if (!st.ok() || !parse_u64_strict(num, val)) {
                        return Status::InvalidArgument("Invalid series_id integer: " + num);
                    }
                }
                out.series_id = val;
                out.has_series = true;
            } else if (lkey == "timestamp" || lkey == "ts" || lkey == "time" || lkey == "time_ns") {
                uint64_t val = 0;
                if (pos_ < text_.size() && text_[pos_] == '"') {
                    std::string s;
                    st = parse_string(s);
                    if (!st.ok() || !parse_u64_strict(s, val)) {
                        return Status::InvalidArgument("Invalid timestamp value");
                    }
                } else {
                    std::string num;
                    st = parse_number_token(num);
                    if (!st.ok() || !parse_u64_strict(num, val)) {
                        return Status::InvalidArgument("Invalid timestamp integer: " + num);
                    }
                }
                out.timestamp = val;
                out.has_timestamp = true;
            } else if (lkey == "value" || lkey == "val" || lkey == "v" || lkey == "metric") {
                if (pos_ < text_.size() && text_[pos_] == '"') {
                    st = parse_string(out.string_value);
                    if (!st.ok()) return st;
                    out.has_string_value = true;
                } else {
                    std::string num;
                    st = parse_number_token(num);
                    double d = 0.0;
                    if (!st.ok() || !parse_f64_strict(num, d)) {
                        return Status::InvalidArgument("Invalid numeric value: " + num);
                    }
                    out.numeric_value = d;
                    out.has_numeric_value = true;
                }
            } else if (lkey == "vector" || lkey == "embedding" || lkey == "vec") {
                st = parse_float_array(out.vector_values);
                if (!st.ok()) return st;
                out.has_vector = true;
            } else if (lkey == "vector_id" || lkey == "vec_id" || lkey == "id") {
                std::string num;
                st = parse_number_token(num);
                uint64_t vid = 0;
                if (!st.ok() || !parse_u64_strict(num, vid)) {
                    return Status::InvalidArgument("Invalid vector_id integer");
                }
                out.vector_id = vid;
                out.has_vector_id = true;
            } else if (lkey == "tags" || lkey == "tag_bits" || lkey == "tag_mask") {
                std::string num;
                st = parse_number_token(num);
                uint64_t tags = 0;
                if (!st.ok() || !parse_u64_strict(num, tags)) {
                    return Status::InvalidArgument("Invalid tags integer");
                }
                out.tag_bits = tags;
            } else {
                st = skip_value();
                if (!st.ok()) return st;
            }

            skip_ws();
            if (pos_ < text_.size() && text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < text_.size() && text_[pos_] == '}') {
                ++pos_;
                return Status::OK();
            }
            return Status::InvalidArgument("Expected ',' or '}' in JSON object");
        }
    }

private:
    std::string_view text_;
    size_t pos_{0};
};

// Stream a single balanced JSON `{ ... }` object slice directly from std::istream
Status read_balanced_json_object(std::istream& in, std::string& out_obj, uint64_t& bytes_read) {
    out_obj.clear();
    char ch = '\0';
    int depth = 0;
    bool in_string = false;
    bool escaped = false;

    while (in.get(ch)) {
        ++bytes_read;
        out_obj.push_back(ch);
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_string = false;
            }
        } else {
            if (ch == '"') {
                in_string = true;
            } else if (ch == '{') {
                ++depth;
            } else if (ch == '}') {
                --depth;
                if (depth == 0) {
                    return Status::OK();
                }
            }
        }
    }
    return Status::InvalidArgument("Unexpected EOF while reading JSON object");
}

Status ingest_csv_stream(std::istream& input,
                         const TelemetryIngestOptions& options,
                         IngestSink& sink,
                         IngestReport& report) {
    int col_series = -1;
    int col_ts = -1;
    int col_value = -1;
    int col_vector = -1;
    int col_vec_id = -1;
    int col_tags = -1;

    bool header_processed = !options.csv_has_header;
    std::string line;
    std::vector<std::string> fields;

    while (std::getline(input, line)) {
        ++report.lines_read;
        report.bytes_read += static_cast<uint64_t>(line.size() + 1);
        const std::string trimmed = trim_copy(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }

        Status pst = parse_csv_fields(line, options.csv_delimiter, fields);
        if (!pst.ok()) {
            ++report.parse_errors;
            if (report.error_samples.size() < options.max_error_samples) {
                report.error_samples.push_back("line " + std::to_string(report.lines_read) +
                                               ": " + pst.to_string());
            }
            if (!options.skip_parse_errors) {
                return Status::InvalidArgument("CSV parse error at line " +
                                               std::to_string(report.lines_read) + ": " +
                                               std::string(pst.message()));
            }
            continue;
        }

        if (!header_processed) {
            for (size_t c = 0; c < fields.size(); ++c) {
                const std::string h = to_lower(trim_copy(fields[c]));
                if (h == "series_id" || h == "series" || h == "sid" || h == "metric_id") {
                    col_series = static_cast<int>(c);
                } else if (h == "timestamp" || h == "ts" || h == "time" || h == "time_ns") {
                    col_ts = static_cast<int>(c);
                } else if (h == "value" || h == "val" || h == "v" || h == "metric") {
                    col_value = static_cast<int>(c);
                } else if (h == "vector" || h == "embedding" || h == "vec") {
                    col_vector = static_cast<int>(c);
                } else if (h == "vector_id" || h == "vec_id" || h == "id") {
                    col_vec_id = static_cast<int>(c);
                } else if (h == "tags" || h == "tag_bits" || h == "tag_mask") {
                    col_tags = static_cast<int>(c);
                }
            }
            if (col_ts < 0 || (col_value < 0 && col_vector < 0)) {
                return Status::InvalidArgument(
                    "CSV header must include at least 'timestamp' and 'value' (or 'vector')");
            }
            header_processed = true;
            continue;
        }

        // Positional mapping when headerless
        int eff_series = col_series;
        int eff_ts = col_ts;
        int eff_val = col_value;
        int eff_vec = col_vector;
        int eff_vid = col_vec_id;
        int eff_tags = col_tags;

        if (!options.csv_has_header) {
            if (fields.size() == 2 && options.default_series_id.has_value()) {
                eff_ts = 0;
                eff_val = 1;
            } else if (fields.size() >= 3) {
                eff_series = 0;
                eff_ts = 1;
                eff_val = 2;
                if (fields.size() >= 4) eff_vec = 3;
                if (fields.size() >= 5) eff_vid = 4;
                if (fields.size() >= 6) eff_tags = 5;
            }
        }

        ParsedTelemetryRecord rec{};
        Status row_err = Status::OK();

        if (eff_series >= 0 && static_cast<size_t>(eff_series) < fields.size()) {
            const std::string s = trim_copy(fields[static_cast<size_t>(eff_series)]);
            if (!s.empty()) {
                if (!parse_u64_strict(s, rec.series_id)) {
                    row_err = Status::InvalidArgument("Invalid series_id: '" + s + "'");
                } else {
                    rec.has_series = true;
                }
            }
        }
        if (row_err.ok()) {
            if (eff_ts < 0 || static_cast<size_t>(eff_ts) >= fields.size() ||
                !parse_u64_strict(fields[static_cast<size_t>(eff_ts)], rec.timestamp)) {
                row_err = Status::InvalidArgument("Missing or invalid timestamp");
            } else {
                rec.has_timestamp = true;
            }
        }
        if (row_err.ok() && eff_val >= 0 && static_cast<size_t>(eff_val) < fields.size()) {
            const std::string& raw_val = fields[static_cast<size_t>(eff_val)];
            if (!raw_val.empty()) {
                double d = 0.0;
                if (parse_f64_strict(raw_val, d)) {
                    rec.numeric_value = d;
                    rec.has_numeric_value = true;
                } else {
                    rec.string_value = raw_val;
                    rec.has_string_value = true;
                }
            }
        }
        if (row_err.ok() && eff_vec >= 0 && static_cast<size_t>(eff_vec) < fields.size()) {
            const std::string vstr = trim_copy(fields[static_cast<size_t>(eff_vec)]);
            if (!vstr.empty()) {
                row_err = parse_float_vector_literal(vstr, rec.vector_values);
                if (row_err.ok()) {
                    rec.has_vector = true;
                }
            }
        }
        if (row_err.ok() && eff_vid >= 0 && static_cast<size_t>(eff_vid) < fields.size()) {
            const std::string s = trim_copy(fields[static_cast<size_t>(eff_vid)]);
            if (!s.empty()) {
                if (!parse_u64_strict(s, rec.vector_id)) {
                    row_err = Status::InvalidArgument("Invalid vector_id: '" + s + "'");
                } else {
                    rec.has_vector_id = true;
                }
            }
        }
        if (row_err.ok() && eff_tags >= 0 && static_cast<size_t>(eff_tags) < fields.size()) {
            const std::string s = trim_copy(fields[static_cast<size_t>(eff_tags)]);
            if (!s.empty() && !parse_u64_strict(s, rec.tag_bits)) {
                row_err = Status::InvalidArgument("Invalid tags value: '" + s + "'");
            }
        }

        if (row_err.ok()) {
            row_err = sink.push(std::move(rec));
        }
        if (!row_err.ok()) {
            ++report.parse_errors;
            if (report.error_samples.size() < options.max_error_samples) {
                report.error_samples.push_back("line " + std::to_string(report.lines_read) +
                                               ": " + row_err.to_string());
            }
            if (!options.skip_parse_errors) {
                return Status::InvalidArgument("CSV ingest error at line " +
                                               std::to_string(report.lines_read) + ": " +
                                               std::string(row_err.message()));
            }
        }
    }

    return sink.flush();
}

Status ingest_ndjson_stream(std::istream& input,
                            const TelemetryIngestOptions& options,
                            IngestSink& sink,
                            IngestReport& report) {
    std::string line;
    while (std::getline(input, line)) {
        ++report.lines_read;
        report.bytes_read += static_cast<uint64_t>(line.size() + 1);
        const std::string trimmed = trim_copy(line);
        if (trimmed.empty()) {
            continue;
        }

        JsonParser parser(trimmed);
        ParsedTelemetryRecord rec{};
        Status st = parser.parse_telemetry_object(rec);
        if (st.ok()) {
            st = sink.push(std::move(rec));
        }
        if (!st.ok()) {
            ++report.parse_errors;
            if (report.error_samples.size() < options.max_error_samples) {
                report.error_samples.push_back("line " + std::to_string(report.lines_read) +
                                               ": " + st.to_string());
            }
            if (!options.skip_parse_errors) {
                return Status::InvalidArgument("NDJSON ingest error at line " +
                                               std::to_string(report.lines_read) + ": " +
                                               std::string(st.message()));
            }
        }
    }
    return sink.flush();
}

Status ingest_json_array_or_object_stream(std::istream& input,
                                          const TelemetryIngestOptions& options,
                                          IngestSink& sink,
                                          IngestReport& report) {
    auto skip_stream_ws = [&]() -> int {
        for (;;) {
            const int pk = input.peek();
            if (pk == std::char_traits<char>::eof()) {
                return pk;
            }
            const char c = static_cast<char>(pk);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                input.get();
                ++report.bytes_read;
                if (c == '\n') {
                    ++report.lines_read;
                }
                continue;
            }
            return pk;
        }
    };

    const int first = skip_stream_ws();
    if (first == std::char_traits<char>::eof()) {
        return Status::OK();
    }

    bool streaming_array = false;
    if (first == '[') {
        input.get();
        ++report.bytes_read;
        streaming_array = true;
    } else if (first == '{') {
        // Peek ahead: could be wrapped {"points": [...]} or a single object / NDJSON
        std::string obj_buf;
        Status rst = read_balanced_json_object(input, obj_buf, report.bytes_read);
        if (!rst.ok()) {
            return rst;
        }
        ++report.lines_read;

        // Check if this top-level object wraps an array under "points"/"data"/"records"
        bool handled_wrapper = false;
        const std::string lower_obj = to_lower(obj_buf);
        size_t wrap_key_pos = std::string::npos;
        for (const char* key_lit : {"\"points\"", "\"data\"", "\"records\""}) {
            const size_t pos = lower_obj.find(key_lit);
            if (pos != std::string::npos) {
                wrap_key_pos = pos;
                break;
            }
        }
        if (wrap_key_pos != std::string::npos) {
            const size_t array_pos = obj_buf.find('[', wrap_key_pos);
            if (array_pos != std::string::npos) {
                std::istringstream sub(obj_buf.substr(array_pos));
                Status sub_st = ingest_json_array_or_object_stream(sub, options, sink, report);
                if (!sub_st.ok()) {
                    return sub_st;
                }
                handled_wrapper = true;
            }
        }

        if (!handled_wrapper) {
            JsonParser parser(obj_buf);
            ParsedTelemetryRecord rec{};
            Status pst = parser.parse_telemetry_object(rec);
            if (pst.ok()) {
                pst = sink.push(std::move(rec));
            }
            if (!pst.ok()) {
                ++report.parse_errors;
                if (report.error_samples.size() < options.max_error_samples) {
                    report.error_samples.push_back(pst.to_string());
                }
                if (!options.skip_parse_errors) {
                    return pst;
                }
            }
            // If more JSON objects follow (NDJSON passed with format=json), keep streaming!
            while (skip_stream_ws() == '{') {
                std::string next_obj;
                Status nst = read_balanced_json_object(input, next_obj, report.bytes_read);
                if (!nst.ok()) {
                    if (!options.skip_parse_errors) return nst;
                    ++report.parse_errors;
                    break;
                }
                ++report.lines_read;
                JsonParser p2(next_obj);
                ParsedTelemetryRecord r2{};
                Status p2st = p2.parse_telemetry_object(r2);
                if (p2st.ok()) {
                    p2st = sink.push(std::move(r2));
                }
                if (!p2st.ok()) {
                    ++report.parse_errors;
                    if (report.error_samples.size() < options.max_error_samples) {
                        report.error_samples.push_back(p2st.to_string());
                    }
                    if (!options.skip_parse_errors) {
                        return p2st;
                    }
                }
            }
        }
        return sink.flush();
    } else {
        return Status::InvalidArgument("JSON input must start with '[' or '{'");
    }

    if (streaming_array) {
        size_t elem_idx = 0;
        for (;;) {
            const int pk = skip_stream_ws();
            if (pk == std::char_traits<char>::eof()) {
                return Status::InvalidArgument("Unterminated JSON array (expected ']')");
            }
            if (pk == ']') {
                input.get();
                ++report.bytes_read;
                break;
            }
            if (pk != '{') {
                return Status::InvalidArgument("Expected '{' for JSON array element #" +
                                               std::to_string(elem_idx));
            }
            std::string obj_str;
            Status rst = read_balanced_json_object(input, obj_str, report.bytes_read);
            if (!rst.ok()) {
                return rst;
            }
            ++elem_idx;
            ++report.lines_read;

            JsonParser parser(obj_str);
            ParsedTelemetryRecord rec{};
            Status st = parser.parse_telemetry_object(rec);
            if (st.ok()) {
                st = sink.push(std::move(rec));
            }
            if (!st.ok()) {
                ++report.parse_errors;
                if (report.error_samples.size() < options.max_error_samples) {
                    report.error_samples.push_back("element #" + std::to_string(elem_idx) +
                                                   ": " + st.to_string());
                }
                if (!options.skip_parse_errors) {
                    return Status::InvalidArgument("JSON array error at element #" +
                                                   std::to_string(elem_idx) + ": " +
                                                   std::string(st.message()));
                }
            }

            const int after = skip_stream_ws();
            if (after == ',') {
                input.get();
                ++report.bytes_read;
                continue;
            }
            if (after == ']') {
                input.get();
                ++report.bytes_read;
                break;
            }
            return Status::InvalidArgument("Expected ',' or ']' after JSON array element #" +
                                           std::to_string(elem_idx));
        }
    }

    return sink.flush();
}

Result<IngestReport> run_ingest_stream(VortexDB* db,
                                       VwpTransportClient* remote,
                                       std::istream& input,
                                       const std::filesystem::path& hint_path,
                                       const TelemetryIngestOptions& options,
                                       const IngestProgressCallback& on_progress) {
    const auto t0 = std::chrono::steady_clock::now();

    IngestFileFormat fmt = options.format;
    std::string prefetched;
    if (fmt == IngestFileFormat::Auto) {
        // Peek initial characters without losing them
        std::array<char, 256> probe{};
        input.read(probe.data(), static_cast<std::streamsize>(probe.size()));
        const auto got = static_cast<size_t>(input.gcount());
        prefetched.assign(probe.data(), got);
        fmt = TelemetryStreamIngestor::detect_format(hint_path, prefetched);
    }

    // Reconstruct a single combined stream if we prefetched bytes
    std::istream* active_stream = &input;

    // Custom streambuf that prepends prefetched bytes before `input` with ZERO full-file buffering
    class PrefixedStreamBuf : public std::streambuf {
    public:
        PrefixedStreamBuf(std::string prefix, std::istream& tail)
            : prefix_(std::move(prefix)), tail_(tail) {}

    protected:
        int_type underflow() override {
            if (gptr() < egptr()) {
                return traits_type::to_int_type(*gptr());
            }
            if (prefix_pos_ < prefix_.size()) {
                char* start = prefix_.data() + prefix_pos_;
                char* end = prefix_.data() + prefix_.size();
                prefix_pos_ = prefix_.size();
                setg(start, start, end);
                return traits_type::to_int_type(*gptr());
            }
            tail_.read(buf_.data(), static_cast<std::streamsize>(buf_.size()));
            const std::streamsize n = tail_.gcount();
            if (n <= 0) {
                return traits_type::eof();
            }
            setg(buf_.data(), buf_.data(), buf_.data() + n);
            return traits_type::to_int_type(*gptr());
        }

    private:
        std::string prefix_;
        size_t prefix_pos_{0};
        std::istream& tail_;
        std::array<char, 16384> buf_{};
    };

    std::unique_ptr<PrefixedStreamBuf> prefix_buf;
    std::unique_ptr<std::istream> prefix_stream;
    if (!prefetched.empty()) {
        prefix_buf = std::make_unique<PrefixedStreamBuf>(std::move(prefetched), input);
        prefix_stream = std::make_unique<std::istream>(prefix_buf.get());
        active_stream = prefix_stream.get();
    }

    IngestReport report{};
    report.detected_format = fmt;

    IngestSink sink(db, remote, options, report, on_progress);
    Status st = Status::OK();
    switch (fmt) {
        case IngestFileFormat::Csv:
            st = ingest_csv_stream(*active_stream, options, sink, report);
            break;
        case IngestFileFormat::Ndjson:
            st = ingest_ndjson_stream(*active_stream, options, sink, report);
            break;
        case IngestFileFormat::Json:
            st = ingest_json_array_or_object_stream(*active_stream, options, sink, report);
            break;
        default:
            st = ingest_csv_stream(*active_stream, options, sink, report);
            break;
    }

    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    report.elapsed_ms = static_cast<double>(elapsed_us) / 1000.0;

    if (!st.ok()) {
        return st;
    }
    return report;
}

} // namespace

// ============================================================================
// Enum Name Helpers
// ============================================================================

const char* cli_output_format_name(CliOutputFormat fmt) noexcept {
    switch (fmt) {
        case CliOutputFormat::Table:   return "table";
        case CliOutputFormat::Compact: return "compact";
        case CliOutputFormat::Csv:     return "csv";
        case CliOutputFormat::Json:    return "json";
        default:                       return "table";
    }
}

const char* ingest_file_format_name(IngestFileFormat fmt) noexcept {
    switch (fmt) {
        case IngestFileFormat::Auto:   return "auto";
        case IngestFileFormat::Csv:    return "csv";
        case IngestFileFormat::Json:   return "json";
        case IngestFileFormat::Ndjson: return "ndjson";
        default:                       return "auto";
    }
}

const char* cli_session_mode_name(CliSessionMode mode) noexcept {
    switch (mode) {
        case CliSessionMode::Disconnected:   return "disconnected";
        case CliSessionMode::EmbeddedMemory: return "embedded-memory";
        case CliSessionMode::EmbeddedDisk:   return "embedded-disk";
        case CliSessionMode::RemoteTcp:      return "remote-tcp";
        case CliSessionMode::RemoteIpc:      return "remote-ipc";
        default:                             return "unknown";
    }
}

// ============================================================================
// Command Tokenizer
// ============================================================================

Status tokenize_cli_line(std::string_view line, std::vector<std::string>& out_tokens) {
    out_tokens.clear();
    size_t i = 0;
    const size_t n = line.size();

    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(line[i]))) {
            ++i;
        }
        if (i >= n) {
            break;
        }
        // Comments outside quotes
        if (line[i] == '#' || (line[i] == '-' && i + 1 < n && line[i + 1] == '-')) {
            break;
        }
        // Skip standalone statement terminator
        if (line[i] == ';') {
            ++i;
            continue;
        }

        // Quoted string token ('...' is raw literal; "..." supports backslash escapes)
        if (line[i] == '"' || line[i] == '\'') {
            const char quote = line[i++];
            std::string tok;
            bool closed = false;
            while (i < n) {
                const char c = line[i++];
                if (c == quote) {
                    closed = true;
                    break;
                }
                if (quote == '"' && c == '\\' && i < n) {
                    const char esc = line[i++];
                    switch (esc) {
                        case 'n':  tok.push_back('\n'); break;
                        case 'r':  tok.push_back('\r'); break;
                        case 't':  tok.push_back('\t'); break;
                        case '\\': tok.push_back('\\'); break;
                        case '"':  tok.push_back('"'); break;
                        default:   tok.push_back(esc); break;
                    }
                } else {
                    tok.push_back(c);
                }
            }
            if (!closed) {
                return Status::InvalidArgument("Unterminated quoted string literal");
            }
            out_tokens.push_back(std::move(tok));
            continue;
        }

        // Bracketed vector literal `[1.0, 2.5, -0.3]` kept as a single token
        if (line[i] == '[') {
            const size_t start = i++;
            bool closed = false;
            while (i < n) {
                if (line[i++] == ']') {
                    closed = true;
                    break;
                }
            }
            if (!closed) {
                return Status::InvalidArgument("Unterminated '[' vector literal");
            }
            out_tokens.emplace_back(line.substr(start, i - start));
            continue;
        }

        // Unquoted word token
        std::string tok;
        while (i < n && !std::isspace(static_cast<unsigned char>(line[i])) &&
               line[i] != ';') {
            if (line[i] == '#' || (line[i] == '-' && i + 1 < n && line[i + 1] == '-')) {
                break;
            }
            tok.push_back(line[i++]);
        }
        if (!tok.empty()) {
            out_tokens.push_back(std::move(tok));
        }
    }
    return Status::OK();
}

// ============================================================================
// TableFormatter Implementation
// ============================================================================

TableFormatter::TableFormatter(std::vector<std::string> headers,
                               std::vector<ColumnAlign> alignments)
    : headers_(std::move(headers)), alignments_(std::move(alignments)) {
    if (alignments_.size() < headers_.size()) {
        alignments_.resize(headers_.size(), ColumnAlign::Left);
    }
}

void TableFormatter::set_headers(std::vector<std::string> headers,
                                 std::vector<ColumnAlign> alignments) {
    headers_ = std::move(headers);
    alignments_ = std::move(alignments);
    if (alignments_.size() < headers_.size()) {
        alignments_.resize(headers_.size(), ColumnAlign::Left);
    }
}

void TableFormatter::add_row(std::vector<std::string> cells) {
    if (cells.size() < headers_.size()) {
        cells.resize(headers_.size());
    }
    rows_.push_back(std::move(cells));
}

std::string TableFormatter::render(CliOutputFormat format) const {
    switch (format) {
        case CliOutputFormat::Table:   return render_table(true);
        case CliOutputFormat::Compact: return render_table(false);
        case CliOutputFormat::Csv:     return render_csv();
        case CliOutputFormat::Json:    return render_json();
        default:                       return render_table(true);
    }
}

std::string TableFormatter::render_table(bool bordered) const {
    const size_t cols = headers_.size();
    if (cols == 0) {
        return {};
    }

    std::vector<size_t> widths(cols, 0);
    for (size_t c = 0; c < cols; ++c) {
        widths[c] = truncate_cell(headers_[c], max_col_width_).size();
    }
    for (const auto& row : rows_) {
        for (size_t c = 0; c < cols && c < row.size(); ++c) {
            const size_t w = truncate_cell(row[c], max_col_width_).size();
            if (w > widths[c]) {
                widths[c] = w;
            }
        }
    }

    auto append_padded = [&](std::string& out, std::string_view cell, size_t width, ColumnAlign align) {
        const std::string t = truncate_cell(cell, max_col_width_);
        const size_t pad = (width > t.size()) ? (width - t.size()) : 0;
        if (align == ColumnAlign::Right) {
            out.append(pad, ' ');
            out.append(t);
        } else {
            out.append(t);
            out.append(pad, ' ');
        }
    };

    std::string out;
    if (bordered) {
        std::string rule = "+";
        for (size_t c = 0; c < cols; ++c) {
            rule.append(widths[c] + 2, '-');
            rule.push_back('+');
        }
        rule.push_back('\n');

        out += rule;
        out.push_back('|');
        for (size_t c = 0; c < cols; ++c) {
            out.push_back(' ');
            if (ansi_colors_) out += "\033[1;36m";
            append_padded(out, headers_[c], widths[c], ColumnAlign::Left);
            if (ansi_colors_) out += "\033[0m";
            out += " |";
        }
        out.push_back('\n');
        out += rule;

        for (const auto& row : rows_) {
            out.push_back('|');
            for (size_t c = 0; c < cols; ++c) {
                out.push_back(' ');
                const std::string_view cell = (c < row.size()) ? std::string_view(row[c]) : "";
                append_padded(out, cell, widths[c], alignments_[c]);
                out += " |";
            }
            out.push_back('\n');
        }
        out += rule;
    } else {
        for (size_t c = 0; c < cols; ++c) {
            if (c > 0) out += "  ";
            if (ansi_colors_) out += "\033[1;36m";
            append_padded(out, headers_[c], widths[c], ColumnAlign::Left);
            if (ansi_colors_) out += "\033[0m";
        }
        out.push_back('\n');
        for (size_t c = 0; c < cols; ++c) {
            if (c > 0) out += "  ";
            out.append(widths[c], '-');
        }
        out.push_back('\n');
        for (const auto& row : rows_) {
            for (size_t c = 0; c < cols; ++c) {
                if (c > 0) out += "  ";
                const std::string_view cell = (c < row.size()) ? std::string_view(row[c]) : "";
                append_padded(out, cell, widths[c], alignments_[c]);
            }
            out.push_back('\n');
        }
    }
    return out;
}

std::string TableFormatter::render_csv() const {
    std::string out;
    for (size_t c = 0; c < headers_.size(); ++c) {
        if (c > 0) out.push_back(',');
        out += escape_csv_cell(headers_[c]);
    }
    out.push_back('\n');
    for (const auto& row : rows_) {
        for (size_t c = 0; c < headers_.size(); ++c) {
            if (c > 0) out.push_back(',');
            const std::string_view cell = (c < row.size()) ? std::string_view(row[c]) : "";
            out += escape_csv_cell(cell);
        }
        out.push_back('\n');
    }
    return out;
}

std::string TableFormatter::render_json() const {
    if (rows_.empty()) {
        return "[]\n";
    }
    std::string out = "[\n";
    for (size_t r = 0; r < rows_.size(); ++r) {
        out += "  {";
        for (size_t c = 0; c < headers_.size(); ++c) {
            if (c > 0) out += ", ";
            out += escape_json_string(headers_[c]);
            out += ": ";
            const std::string_view cell = (c < rows_[r].size()) ? std::string_view(rows_[r][c]) : "";
            out += escape_json_string(cell);
        }
        out.push_back('}');
        if (r + 1 < rows_.size()) {
            out.push_back(',');
        }
        out.push_back('\n');
    }
    out += "]\n";
    return out;
}

// ============================================================================
// TelemetryStreamIngestor Implementation
// ============================================================================

IngestFileFormat TelemetryStreamIngestor::detect_format(const std::filesystem::path& file_path,
                                                        std::string_view sample_prefix) {
    const std::string ext = to_lower(file_path.extension().string());
    if (ext == ".ndjson" || ext == ".jsonl") {
        return IngestFileFormat::Ndjson;
    }
    if (ext == ".json") {
        // Distinguish JSON array `[` vs NDJSON `{ ... }\n{ ... }`
        const std::string trimmed = trim_copy(sample_prefix);
        if (!trimmed.empty() && trimmed.front() == '{') {
            const size_t nl = trimmed.find('\n');
            if (nl != std::string::npos) {
                const std::string after = trim_copy(std::string_view(trimmed).substr(nl + 1));
                if (!after.empty() && after.front() == '{') {
                    return IngestFileFormat::Ndjson;
                }
            }
        }
        return IngestFileFormat::Json;
    }
    if (ext == ".csv" || ext == ".tsv" || ext == ".txt") {
        return IngestFileFormat::Csv;
    }

    const std::string trimmed = trim_copy(sample_prefix);
    if (!trimmed.empty()) {
        if (trimmed.front() == '[') {
            return IngestFileFormat::Json;
        }
        if (trimmed.front() == '{') {
            const size_t nl = trimmed.find('\n');
            if (nl != std::string::npos) {
                const std::string after = trim_copy(std::string_view(trimmed).substr(nl + 1));
                if (!after.empty() && after.front() == '{') {
                    return IngestFileFormat::Ndjson;
                }
            }
            return IngestFileFormat::Json;
        }
    }
    return IngestFileFormat::Csv;
}

Result<IngestReport> TelemetryStreamIngestor::ingest_file(
    VortexDB& db,
    const std::filesystem::path& file_path,
    const TelemetryIngestOptions& options,
    const IngestProgressCallback& on_progress) {
    std::ifstream in(file_path, std::ios::binary);
    if (!in.is_open()) {
        return Status::NotFound("Cannot open telemetry ingest file: " + file_path.string());
    }
    return run_ingest_stream(&db, nullptr, in, file_path, options, on_progress);
}

Result<IngestReport> TelemetryStreamIngestor::ingest_stream(
    VortexDB& db,
    std::istream& input,
    const TelemetryIngestOptions& options,
    const IngestProgressCallback& on_progress) {
    return run_ingest_stream(&db, nullptr, input, {}, options, on_progress);
}

Result<IngestReport> TelemetryStreamIngestor::ingest_file_remote(
    VwpTransportClient& client,
    const std::filesystem::path& file_path,
    const TelemetryIngestOptions& options,
    const IngestProgressCallback& on_progress) {
    std::ifstream in(file_path, std::ios::binary);
    if (!in.is_open()) {
        return Status::NotFound("Cannot open telemetry ingest file: " + file_path.string());
    }
    return run_ingest_stream(nullptr, &client, in, file_path, options, on_progress);
}

Result<IngestReport> TelemetryStreamIngestor::ingest_stream_remote(
    VwpTransportClient& client,
    std::istream& input,
    const TelemetryIngestOptions& options,
    const IngestProgressCallback& on_progress) {
    return run_ingest_stream(nullptr, &client, input, {}, options, on_progress);
}

// ============================================================================
// CliReplEngine::Impl — Full Interactive Query & Admin Engine
// ============================================================================

struct CliReplEngine::Impl {
    CliSessionMode mode{CliSessionMode::Disconnected};
    std::unique_ptr<VortexDB> owned_db;
    VortexDB* db{nullptr};
    std::unique_ptr<VwpTransportClient> remote;
    std::string target_label;

    // Active ACID MVCC Transaction state
    std::unique_ptr<Transaction> active_embedded_txn;
    uint64_t active_remote_txn_id{0};

    void clear_txn() {
        if (active_embedded_txn) {
            if (active_embedded_txn->is_active()) {
                (void)active_embedded_txn->rollback();
            }
            active_embedded_txn.reset();
        }
        if (active_remote_txn_id != 0) {
            if (remote && remote->is_connected()) {
                (void)remote->txn_rollback(active_remote_txn_id);
            }
            active_remote_txn_id = 0;
        }
    }

    void disconnect() {
        clear_txn();
        if (remote) {
            remote->close();
            remote.reset();
        }
        if (owned_db) {
            (void)owned_db->close();
            owned_db.reset();
        }
        db = nullptr;
        target_label.clear();
        mode = CliSessionMode::Disconnected;
    }

    [[nodiscard]] bool is_embedded() const noexcept {
        return db != nullptr &&
               (mode == CliSessionMode::EmbeddedMemory || mode == CliSessionMode::EmbeddedDisk);
    }

    [[nodiscard]] bool is_remote() const noexcept {
        return remote != nullptr && remote->is_connected() &&
               (mode == CliSessionMode::RemoteTcp || mode == CliSessionMode::RemoteIpc);
    }

    [[nodiscard]] bool in_txn() const noexcept {
        return (active_embedded_txn != nullptr && active_embedded_txn->is_active()) ||
               active_remote_txn_id != 0;
    }

    [[nodiscard]] uint64_t current_txn_id() const noexcept {
        if (active_embedded_txn && active_embedded_txn->is_active()) {
            return active_embedded_txn->txn_id();
        }
        return active_remote_txn_id;
    }
};

CliReplEngine::CliReplEngine(CliConfig config)
    : impl_(std::make_unique<Impl>()), config_(std::move(config)) {}

CliReplEngine::~CliReplEngine() {
    disconnect();
}

Status CliReplEngine::attach_embedded(VortexDB* db) {
    if (db == nullptr || !db->is_open()) {
        return Status::InvalidArgument("Cannot attach null or closed VortexDB instance");
    }
    disconnect();
    impl_->db = db;
    impl_->mode = db->is_in_memory() ? CliSessionMode::EmbeddedMemory
                                     : CliSessionMode::EmbeddedDisk;
    impl_->target_label = db->is_in_memory() ? "mem" : db->data_dir().filename().string();
    if (impl_->target_label.empty()) {
        impl_->target_label = "db";
    }
    return Status::OK();
}

Status CliReplEngine::open_in_memory(const VortexDBOptions& options) {
    VortexDBOptions opts = options;
    opts.in_memory = true;
    auto res = VortexDB::open(opts);
    if (!res.ok()) {
        return res.status();
    }
    disconnect();
    impl_->owned_db = std::move(res.value());
    impl_->db = impl_->owned_db.get();
    impl_->mode = CliSessionMode::EmbeddedMemory;
    impl_->target_label = "mem";
    return Status::OK();
}

Status CliReplEngine::open_disk(const std::filesystem::path& data_dir,
                                const VortexDBOptions& options) {
    VortexDBOptions opts = options;
    opts.in_memory = false;
    opts.data_dir = data_dir;
    auto res = VortexDB::open(opts);
    if (!res.ok()) {
        return res.status();
    }
    disconnect();
    impl_->owned_db = std::move(res.value());
    impl_->db = impl_->owned_db.get();
    impl_->mode = CliSessionMode::EmbeddedDisk;
    impl_->target_label = data_dir.filename().string();
    if (impl_->target_label.empty()) {
        impl_->target_label = data_dir.string();
    }
    return Status::OK();
}

Status CliReplEngine::connect_remote(const VwpEndpoint& endpoint) {
    auto client = std::make_unique<VwpTransportClient>();
    VwpTransportClientOptions opts = config_.remote_client_options;
    opts.auto_handshake = true;
    opts.client_name = std::string("vortex-cli-") + kCliVersion;
    Status st = client->connect(endpoint, opts);
    if (!st.ok()) {
        return st;
    }
    disconnect();
    impl_->remote = std::move(client);
    if (endpoint.transport == TransportKind::Tcp) {
        impl_->mode = CliSessionMode::RemoteTcp;
        impl_->target_label = "tcp:" + std::to_string(endpoint.port);
    } else {
        impl_->mode = CliSessionMode::RemoteIpc;
        impl_->target_label = "ipc";
    }
    return Status::OK();
}

void CliReplEngine::disconnect() {
    if (impl_) {
        impl_->disconnect();
    }
}

CliSessionMode CliReplEngine::session_mode() const noexcept {
    return impl_->mode;
}

bool CliReplEngine::is_connected() const noexcept {
    return impl_->is_embedded() || impl_->is_remote();
}

bool CliReplEngine::in_transaction() const noexcept {
    return impl_->in_txn();
}

VortexDB* CliReplEngine::embedded_db() noexcept {
    return impl_->db;
}

VwpTransportClient* CliReplEngine::remote_client() noexcept {
    return impl_->remote.get();
}

std::string CliReplEngine::prompt() const {
    std::string p = "vortex";
    if (!impl_->target_label.empty()) {
        p += "[" + impl_->target_label + "]";
    }
    if (impl_->in_txn()) {
        p += "(txn#" + std::to_string(impl_->current_txn_id()) + ")";
    }
    p += "> ";
    return p;
}

std::string CliReplEngine::banner() const {
    std::ostringstream oss;
    oss << "===============================================================\n"
        << "  VortexDB Interactive REPL CLI (vortex-cli " << kCliVersion << ")\n"
        << "  Mode: " << cli_session_mode_name(impl_->mode);
    if (!impl_->target_label.empty()) {
        oss << " (" << impl_->target_label << ")";
    }
    oss << " | Output: " << cli_output_format_name(config_.output_format) << "\n"
        << "  Type 'HELP' for commands, 'STATS' for live metrics, 'QUIT' to exit.\n"
        << "===============================================================\n";
    return oss.str();
}

namespace {

std::string build_help_text(std::string_view topic) {
    const std::string t = to_upper(topic);
    if (t == "INGEST") {
        return
            "Streaming Telemetry File Ingestion:\n"
            "  INGEST <file> [FORMAT auto|csv|json|ndjson] [SERIES <id>] [BATCH <N>]\n"
            "                [DELIMITER <ch>] [NO_HEADER] [GORILLA|RAW] [SYNC] [SKIP_ERRORS]\n\n"
            "  CSV columns:  series_id,timestamp,value[,vector,vector_id,tags]\n"
            "  JSON/NDJSON:  {\"series_id\":1,\"timestamp\":1000,\"value\":42.5}\n"
            "                or [ {...}, ... ] or {\"points\": [...]}\n";
    }
    if (t == "VECTOR") {
        return
            "High-Dimensional Vector & Hybrid Time-Series Commands:\n"
            "  VECTOR INIT <dims> [l2|cosine|dot] [fp32|fp16]\n"
            "  VECTOR PUT <id> [v1, v2, ...] [SERIES <sid>] [TS <ts>] [TAGS <mask>] [METRIC <f64>]\n"
            "  VECTOR GET <id>\n"
            "  VECTOR DEL <id>\n"
            "  VECTOR SEARCH [v1, v2, ...] TOP <k> [FROM <ts> TO <ts>] [SERIES <id>]\n"
            "                [TAGS <mask>] [EXCLUDE_TAGS <mask>] [METRIC_MIN <v>] [METRIC_MAX <v>]\n"
            "                [EF <n>] [EXPLAIN]\n";
    }
    if (t == "TXN" || t == "TRANSACTION") {
        return
            "ACID MVCC Transaction Commands:\n"
            "  BEGIN [READ_COMMITTED|SNAPSHOT|SERIALIZABLE] [OPTIMISTIC|PESSIMISTIC]\n"
            "  SAVEPOINT <name>           (embedded mode)\n"
            "  ROLLBACK TO <name>         (embedded mode)\n"
            "  RELEASE <name>             (embedded mode)\n"
            "  COMMIT\n"
            "  ROLLBACK\n";
    }

    return
        "VortexDB CLI Command Reference:\n"
        "  KV & Time-Series:\n"
        "    PUT <series_id> <ts> <value> [SYNC]\n"
        "    PUT_F64 <series_id> <ts> <double> [SYNC]\n"
        "    GET <series_id> <ts> [AS auto|f64|str|hex] [SNAPSHOT <seq>]\n"
        "    DEL <series_id> <ts> [SYNC]\n"
        "    SCAN [SERIES <id>] [FROM <ts>] [TO <ts>] [OFFSET <n>] [LIMIT <n>] [AS auto|f64|str]\n"
        "    ROLLUP <series_id> FROM <ts1> TO <ts2> WINDOW <ns> [SLIDE <ns>] [FILL skip|zero|nan|carry]\n\n"
        "  Vectors & Hybrid Search (HELP VECTOR):\n"
        "    VECTOR INIT | PUT | GET | DEL | SEARCH ... [EXPLAIN]\n\n"
        "  ACID MVCC Transactions (HELP TXN):\n"
        "    BEGIN | SAVEPOINT | ROLLBACK TO | RELEASE | COMMIT | ROLLBACK\n\n"
        "  Streaming File Ingestion (HELP INGEST):\n"
        "    INGEST <file> [FORMAT auto|csv|json|ndjson] [SERIES <id>] [BATCH <N>] [SKIP_ERRORS]\n\n"
        "  Session, Diagnostics & Maintenance:\n"
        "    OPEN <dir> | OPEN MEMORY | CONNECT <host:port> | CONNECT IPC <path> | DISCONNECT\n"
        "    STATS | WATCH STATS [interval_ms] [count] | PING [nonce]\n"
        "    FLUSH | COMPACT | CHECKPOINT | SOURCE <script_file>\n"
        "    FORMAT <table|compact|csv|json> | TIMING <on|off> | HISTORY [N] | QUIT\n";
}

} // namespace

CliCommandResult CliReplEngine::execute_line(std::string_view line) {
    CliCommandResult res{};
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::string> tokens;
    Status tok_st = tokenize_cli_line(line, tokens);
    if (!tok_st.ok()) {
        res.status = tok_st;
        return res;
    }
    if (tokens.empty()) {
        return res;
    }

    // Record command history
    const std::string raw_trimmed = trim_copy(line);
    if (!raw_trimmed.empty() && config_.max_history > 0) {
        if (history_.size() >= config_.max_history) {
            history_.erase(history_.begin());
        }
        history_.push_back(raw_trimmed);
    }

    auto make_table = [&](std::vector<std::string> headers,
                          std::vector<ColumnAlign> aligns = {}) {
        TableFormatter tf(std::move(headers), std::move(aligns));
        tf.set_max_column_width(config_.max_column_width);
        tf.set_ansi_colors(config_.ansi_colors);
        return tf;
    };

    auto finish = [&](Status st, std::string out, bool exit_req = false) -> CliCommandResult {
        const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
        res.status = std::move(st);
        res.output = std::move(out);
        res.elapsed_ms = static_cast<double>(elapsed_us) / 1000.0;
        res.exit_requested = exit_req;
        if (res.status.ok() && config_.show_timing && !res.output.empty() &&
            config_.output_format != CliOutputFormat::Csv &&
            config_.output_format != CliOutputFormat::Json && !exit_req) {
            res.output += "(" + format_double(res.elapsed_ms, 3) + " ms)\n";
        }
        return res;
    };

    const std::string cmd = to_upper(tokens[0]);

    // ------------------------------------------------------------------------
    // Meta & Control Commands (work even when disconnected)
    // ------------------------------------------------------------------------

    if (cmd == "QUIT" || cmd == "EXIT" || cmd == "\\Q") {
        return finish(Status::OK(), "Bye.\n", true);
    }

    if (cmd == "HELP" || cmd == "?") {
        const std::string_view topic = tokens.size() >= 2 ? std::string_view(tokens[1]) : "";
        return finish(Status::OK(), build_help_text(topic));
    }

    if (cmd == "CLEAR") {
        return finish(Status::OK(), config_.ansi_colors ? "\033[2J\033[H" : "\n");
    }

    if (cmd == "FORMAT") {
        if (tokens.size() < 2) {
            return finish(Status::OK(),
                          std::string("Current output format: ") +
                              cli_output_format_name(config_.output_format) + "\n");
        }
        const std::string f = to_lower(tokens[1]);
        if (f == "table") config_.output_format = CliOutputFormat::Table;
        else if (f == "compact") config_.output_format = CliOutputFormat::Compact;
        else if (f == "csv") config_.output_format = CliOutputFormat::Csv;
        else if (f == "json") config_.output_format = CliOutputFormat::Json;
        else {
            return finish(Status::InvalidArgument(
                "Unknown format '" + tokens[1] + "' (expected table|compact|csv|json)"), "");
        }
        return finish(Status::OK(),
                      std::string("Output format set to ") +
                          cli_output_format_name(config_.output_format) + ".\n");
    }

    if (cmd == "TIMING") {
        if (tokens.size() < 2) {
            return finish(Status::OK(),
                          std::string("Timing is ") + (config_.show_timing ? "ON" : "OFF") + "\n");
        }
        const std::string v = to_upper(tokens[1]);
        if (v == "ON" || v == "1" || v == "TRUE") {
            config_.show_timing = true;
        } else if (v == "OFF" || v == "0" || v == "FALSE") {
            config_.show_timing = false;
        } else {
            return finish(Status::InvalidArgument("Usage: TIMING <on|off>"), "");
        }
        return finish(Status::OK(),
                      std::string("Timing ") + (config_.show_timing ? "enabled" : "disabled") + ".\n");
    }

    if (cmd == "HISTORY") {
        size_t limit = history_.size();
        if (tokens.size() >= 2) {
            uint64_t n = 0;
            if (!parse_u64_strict(tokens[1], n)) {
                return finish(Status::InvalidArgument("Usage: HISTORY [count]"), "");
            }
            limit = (std::min<size_t>)(static_cast<size_t>(n), history_.size());
        }
        auto tf = make_table({"#", "command"}, {ColumnAlign::Right, ColumnAlign::Left});
        const size_t start = history_.size() - limit;
        for (size_t i = start; i < history_.size(); ++i) {
            tf.add_row({std::to_string(i + 1), history_[i]});
        }
        return finish(Status::OK(), tf.render(config_.output_format));
    }

    if (cmd == "OPEN") {
        if (tokens.size() < 2) {
            return finish(Status::InvalidArgument("Usage: OPEN <data_dir | MEMORY>"), "");
        }
        if (to_upper(tokens[1]) == "MEMORY") {
            Status st = open_in_memory();
            if (!st.ok()) return finish(st, "");
            return finish(Status::OK(), "Opened embedded in-memory VortexDB.\n");
        }
        Status st = open_disk(tokens[1]);
        if (!st.ok()) return finish(st, "");
        return finish(Status::OK(), "Opened embedded VortexDB at '" + tokens[1] + "'.\n");
    }

    if (cmd == "CONNECT") {
        if (tokens.size() < 2) {
            return finish(Status::InvalidArgument(
                "Usage: CONNECT <host:port> | CONNECT IPC <path_or_pipe>"), "");
        }
        if (to_upper(tokens[1]) == "IPC") {
            if (tokens.size() < 3) {
                return finish(Status::InvalidArgument("Usage: CONNECT IPC <path_or_pipe>"), "");
            }
            Status st = connect_remote(VwpEndpoint::ipc(tokens[2]));
            if (!st.ok()) return finish(st, "");
            return finish(Status::OK(), "Connected via IPC to '" + tokens[2] + "'.\n");
        }
        std::string host = "127.0.0.1";
        uint16_t port = VORTEX_DEFAULT_TCP_PORT;
        const std::string& target = tokens[1];
        const size_t colon = target.rfind(':');
        if (colon != std::string::npos) {
            host = target.substr(0, colon);
            uint64_t p = 0;
            if (!parse_u64_strict(target.substr(colon + 1), p) || p == 0 || p > 65535ULL) {
                return finish(Status::InvalidArgument("Invalid port in '" + target + "'"), "");
            }
            port = static_cast<uint16_t>(p);
        } else {
            host = target;
            if (tokens.size() >= 3) {
                uint64_t p = 0;
                if (!parse_u64_strict(tokens[2], p) || p == 0 || p > 65535ULL) {
                    return finish(Status::InvalidArgument("Invalid port '" + tokens[2] + "'"), "");
                }
                port = static_cast<uint16_t>(p);
            }
        }
        Status st = connect_remote(VwpEndpoint::tcp(host, port));
        if (!st.ok()) return finish(st, "");
        return finish(Status::OK(),
                      "Connected via TCP to " + host + ":" + std::to_string(port) + ".\n");
    }

    if (cmd == "DISCONNECT") {
        disconnect();
        return finish(Status::OK(), "Disconnected.\n");
    }

    if (cmd == "SOURCE") {
        if (tokens.size() < 2) {
            return finish(Status::InvalidArgument("Usage: SOURCE <script_file>"), "");
        }
        return execute_script_file(tokens[1]);
    }

    // All subsequent commands require an active embedded or remote session
    if (!is_connected()) {
        return finish(
            Status::InvalidArgument(
                "Not connected. Run 'OPEN MEMORY', 'OPEN <dir>', or 'CONNECT <host:port>'."),
            "");
    }

    // ------------------------------------------------------------------------
    // Diagnostics: PING, STATS / STATUS / INFO, WATCH STATS
    // ------------------------------------------------------------------------

    if (cmd == "PING") {
        uint64_t nonce = 0x565458ULL;
        if (tokens.size() >= 2 && !parse_u64_strict(tokens[1], nonce)) {
            return finish(Status::InvalidArgument("Invalid PING nonce"), "");
        }
        if (impl_->is_remote()) {
            auto r = impl_->remote->ping(nonce);
            if (!r.ok()) return finish(r.status(), "");
            return finish(Status::OK(),
                          "PONG (nonce=" + std::to_string(r->nonce) + ")\n");
        }
        return finish(Status::OK(), "PONG (embedded, nonce=" + std::to_string(nonce) + ")\n");
    }

    auto render_stats_snapshot = [&]() -> Result<std::string> {
        auto tf = make_table({"metric", "value"}, {ColumnAlign::Left, ColumnAlign::Right});
        tf.add_row({"session_mode", cli_session_mode_name(impl_->mode)});
        tf.add_row({"active_txn",
                    impl_->in_txn() ? ("txn#" + std::to_string(impl_->current_txn_id())) : "none"});

        if (impl_->is_embedded()) {
            const VortexDBStats st = impl_->db->stats();
            const uint64_t cache_total = st.block_cache.hits + st.block_cache.misses;
            const double cache_hit_pct =
                cache_total == 0
                    ? 0.0
                    : (100.0 * static_cast<double>(st.block_cache.hits) /
                       static_cast<double>(cache_total));

            tf.add_row({"published_sequence", std::to_string(st.published_sequence)});
            tf.add_row({"active_memtable_entries", std::to_string(st.active_memtable_entries)});
            tf.add_row({"active_memtable_bytes", format_bytes_human(st.active_memtable_bytes)});
            tf.add_row({"pending_flush_snapshots", std::to_string(st.pending_flush_snapshots)});
            tf.add_row({"lsm_sstables", std::to_string(st.lsm_total_sstables)});
            tf.add_row({"lsm_disk_bytes", format_bytes_human(st.lsm_total_bytes)});
            tf.add_row({"block_cache_usage",
                        format_bytes_human(st.block_cache.usage_bytes) + " / " +
                            format_bytes_human(st.block_cache.capacity_bytes)});
            tf.add_row({"block_cache_hit_rate", format_double(cache_hit_pct, 2) + "%"});
            tf.add_row({"compactions_completed", std::to_string(st.compaction.compactions_completed)});
            tf.add_row({"point_queries", std::to_string(st.query.point_queries)});
            tf.add_row({"rollup_queries", std::to_string(st.rollup.rollup_queries)});
            tf.add_row({"rollup_points_aggregated", std::to_string(st.rollup.points_aggregated)});
            tf.add_row({"txns_committed", std::to_string(st.transactions.total_committed)});
            tf.add_row({"txns_rolled_back", std::to_string(st.transactions.total_rolled_back)});
            tf.add_row({"active_transactions", std::to_string(st.transactions.active_transactions)});
            tf.add_row({"vector_index", st.vector_index_enabled ? "enabled" : "disabled"});
            if (st.vector_index_enabled) {
                tf.add_row({"vector_count", std::to_string(st.vector_count)});
                tf.add_row({"vector_dimensions", std::to_string(st.vector_dimensions)});
                tf.add_row({"hybrid_queries", std::to_string(st.hybrid.queries_executed)});
            }
        } else {
            auto rst = impl_->remote->server_stats();
            if (!rst.ok()) {
                return rst.status();
            }
            tf.add_row({"published_sequence", std::to_string(rst->published_sequence)});
            tf.add_row({"active_transactions", std::to_string(rst->active_transactions)});
            tf.add_row({"active_snapshots", std::to_string(rst->active_snapshots)});
            tf.add_row({"server_frames_routed", std::to_string(rst->frames_routed)});
            tf.add_row({"server_wire_bytes_in", format_bytes_human(rst->wire_bytes_in)});
            tf.add_row({"server_wire_bytes_out", format_bytes_human(rst->wire_bytes_out)});
            tf.add_row({"client_bytes_sent", format_bytes_human(impl_->remote->bytes_sent())});
            tf.add_row({"client_bytes_received",
                        format_bytes_human(impl_->remote->bytes_received())});
        }
        return tf.render(config_.output_format);
    };

    if (cmd == "STATS" || cmd == "STATUS" || cmd == "INFO") {
        auto rendered = render_stats_snapshot();
        if (!rendered.ok()) return finish(rendered.status(), "");
        return finish(Status::OK(), std::move(rendered.value()));
    }

    if (cmd == "WATCH") {
        if (tokens.size() < 2 || to_upper(tokens[1]) != "STATS") {
            return finish(Status::InvalidArgument(
                "Usage: WATCH STATS [interval_ms] [iterations]"), "");
        }
        uint64_t interval_ms = 500;
        uint64_t iterations = 3;
        if (tokens.size() >= 3 && !parse_u64_strict(tokens[2], interval_ms)) {
            return finish(Status::InvalidArgument("Invalid interval_ms"), "");
        }
        if (tokens.size() >= 4 && !parse_u64_strict(tokens[3], iterations)) {
            return finish(Status::InvalidArgument("Invalid iterations count"), "");
        }
        if (iterations == 0 || iterations > 1000) {
            return finish(Status::InvalidArgument("iterations must be in [1, 1000]"), "");
        }
        std::string combined;
        for (uint64_t i = 0; i < iterations; ++i) {
            auto snap = render_stats_snapshot();
            if (!snap.ok()) return finish(snap.status(), "");
            combined += "[Snapshot " + std::to_string(i + 1) + "/" +
                        std::to_string(iterations) + "]\n";
            combined += snap.value();
            if (i + 1 < iterations && interval_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
            }
        }
        return finish(Status::OK(), std::move(combined));
    }

    // ------------------------------------------------------------------------
    // ACID MVCC Transaction Commands
    // ------------------------------------------------------------------------

    if (cmd == "BEGIN") {
        if (impl_->in_txn()) {
            return finish(Status::Conflict(
                "Transaction already active (txn#" + std::to_string(impl_->current_txn_id()) +
                "). Run COMMIT or ROLLBACK first."), "");
        }
        IsolationLevel iso = IsolationLevel::SnapshotIsolation;
        ConcurrencyMode conc = ConcurrencyMode::Optimistic;
        bool read_only = false;

        for (size_t i = 1; i < tokens.size(); ++i) {
            const std::string opt = to_upper(tokens[i]);
            if (opt == "READ_COMMITTED" || opt == "RC") iso = IsolationLevel::ReadCommitted;
            else if (opt == "SNAPSHOT" || opt == "SI") iso = IsolationLevel::SnapshotIsolation;
            else if (opt == "SERIALIZABLE" || opt == "SSI") iso = IsolationLevel::Serializable;
            else if (opt == "OPTIMISTIC" || opt == "OCC") conc = ConcurrencyMode::Optimistic;
            else if (opt == "PESSIMISTIC" || opt == "2PL") conc = ConcurrencyMode::Pessimistic;
            else if (opt == "READ_ONLY" || opt == "RO") read_only = true;
            else {
                return finish(Status::InvalidArgument("Unknown BEGIN option: " + tokens[i]), "");
            }
        }

        if (impl_->is_embedded()) {
            auto tx_res = impl_->db->transaction()
                              .isolation(iso)
                              .concurrency(conc)
                              .read_only(read_only)
                              .begin();
            if (!tx_res.ok()) return finish(tx_res.status(), "");
            impl_->active_embedded_txn = std::make_unique<Transaction>(std::move(tx_res.value()));
            return finish(Status::OK(),
                          "Transaction started (txn_id=" +
                              std::to_string(impl_->active_embedded_txn->txn_id()) +
                              ", start_seq=" +
                              std::to_string(impl_->active_embedded_txn->start_sequence()) +
                              ").\n");
        }

        VwpTxnBeginRequest breq{iso, conc, read_only, 5000};
        auto r = impl_->remote->txn_begin(breq);
        if (!r.ok()) return finish(r.status(), "");
        impl_->active_remote_txn_id = r->txn_id;
        return finish(Status::OK(),
                      "Remote transaction started (txn_id=" + std::to_string(r->txn_id) +
                          ", start_seq=" + std::to_string(r->start_sequence) + ").\n");
    }

    if (cmd == "SAVEPOINT") {
        if (tokens.size() < 2) {
            return finish(Status::InvalidArgument("Usage: SAVEPOINT <name>"), "");
        }
        if (!impl_->is_embedded() || !impl_->active_embedded_txn) {
            return finish(Status::NotSupported("SAVEPOINT requires an active embedded transaction"),
                          "");
        }
        Status st = impl_->active_embedded_txn->set_savepoint(tokens[1]);
        if (!st.ok()) return finish(st, "");
        return finish(Status::OK(), "Savepoint '" + tokens[1] + "' created.\n");
    }

    if (cmd == "RELEASE") {
        if (tokens.size() < 2) {
            return finish(Status::InvalidArgument("Usage: RELEASE [SAVEPOINT] <name>"), "");
        }
        const std::string& name =
            (tokens.size() >= 3 && to_upper(tokens[1]) == "SAVEPOINT") ? tokens[2] : tokens[1];
        if (!impl_->is_embedded() || !impl_->active_embedded_txn) {
            return finish(Status::NotSupported("RELEASE requires an active embedded transaction"),
                          "");
        }
        Status st = impl_->active_embedded_txn->release_savepoint(name);
        if (!st.ok()) return finish(st, "");
        return finish(Status::OK(), "Savepoint '" + name + "' released.\n");
    }

    if (cmd == "COMMIT") {
        if (!impl_->in_txn()) {
            return finish(Status::InvalidArgument("No active transaction to commit"), "");
        }
        if (impl_->is_embedded()) {
            Status st = impl_->active_embedded_txn->commit();
            const uint64_t cseq = impl_->active_embedded_txn->commit_sequence();
            impl_->active_embedded_txn.reset();
            if (!st.ok()) return finish(st, "");
            return finish(Status::OK(),
                          "Committed (commit_sequence=" + std::to_string(cseq) + ").\n");
        }
        const uint64_t tid = impl_->active_remote_txn_id;
        impl_->active_remote_txn_id = 0;
        auto r = impl_->remote->txn_commit(tid);
        if (!r.ok()) return finish(r.status(), "");
        return finish(Status::OK(),
                      "Committed (commit_sequence=" + std::to_string(r->commit_sequence) + ").\n");
    }

    if (cmd == "ROLLBACK") {
        if (!impl_->in_txn()) {
            return finish(Status::InvalidArgument("No active transaction to rollback"), "");
        }
        // Handle `ROLLBACK TO [SAVEPOINT] <name>`
        if (tokens.size() >= 3 && to_upper(tokens[1]) == "TO") {
            const std::string& sp =
                (tokens.size() >= 4 && to_upper(tokens[2]) == "SAVEPOINT") ? tokens[3] : tokens[2];
            if (!impl_->is_embedded() || !impl_->active_embedded_txn) {
                return finish(Status::NotSupported("ROLLBACK TO requires an embedded transaction"),
                              "");
            }
            Status st = impl_->active_embedded_txn->rollback_to_savepoint(sp);
            if (!st.ok()) return finish(st, "");
            return finish(Status::OK(), "Rolled back to savepoint '" + sp + "'.\n");
        }
        if (impl_->is_embedded()) {
            Status st = impl_->active_embedded_txn->rollback();
            impl_->active_embedded_txn.reset();
            if (!st.ok()) return finish(st, "");
            return finish(Status::OK(), "Transaction rolled back.\n");
        }
        const uint64_t tid = impl_->active_remote_txn_id;
        impl_->active_remote_txn_id = 0;
        Status st = impl_->remote->txn_rollback(tid);
        if (!st.ok()) return finish(st, "");
        return finish(Status::OK(), "Remote transaction rolled back.\n");
    }

    // ------------------------------------------------------------------------
    // Time-Series KV CRUD: PUT, PUT_F64, GET, DEL / DELETE, SCAN
    // ------------------------------------------------------------------------

    if (cmd == "PUT" || cmd == "PUT_F64") {
        if (tokens.size() < 4) {
            return finish(
                Status::InvalidArgument("Usage: " + cmd + " <series_id> <timestamp> <value> [SYNC]"),
                "");
        }
        uint64_t sid = 0;
        Timestamp ts = 0;
        if (!parse_u64_strict(tokens[1], sid) || !parse_u64_strict(tokens[2], ts)) {
            return finish(Status::InvalidArgument("series_id and timestamp must be uint64"), "");
        }
        std::string payload;
        if (cmd == "PUT_F64") {
            double v = 0.0;
            if (!parse_f64_strict(tokens[3], v)) {
                return finish(Status::InvalidArgument("PUT_F64 value must be a finite double"), "");
            }
            payload = encode_float64_le(v);
        } else {
            payload = tokens[3];
        }
        bool sync_wal = false;
        for (size_t i = 4; i < tokens.size(); ++i) {
            if (to_upper(tokens[i]) == "SYNC") sync_wal = true;
            else return finish(Status::InvalidArgument("Unknown PUT option: " + tokens[i]), "");
        }

        if (impl_->is_embedded()) {
            if (impl_->active_embedded_txn) {
                Status st = impl_->active_embedded_txn->put(sid, ts, payload);
                if (!st.ok()) return finish(st, "");
                return finish(Status::OK(),
                              "OK (buffered in txn#" +
                                  std::to_string(impl_->active_embedded_txn->txn_id()) + ")\n");
            }
            auto r = impl_->db->put(sid, ts, payload, sync_wal);
            if (!r.ok()) return finish(r.status(), "");
            return finish(Status::OK(),
                          "OK (commit_sequence=" + std::to_string(r.value()) + ")\n");
        }

        auto r = impl_->remote->put(sid, ts, payload, impl_->active_remote_txn_id, sync_wal);
        if (!r.ok()) return finish(r.status(), "");
        if (impl_->active_remote_txn_id != 0) {
            return finish(Status::OK(),
                          "OK (buffered in txn#" +
                              std::to_string(impl_->active_remote_txn_id) + ")\n");
        }
        return finish(Status::OK(), "OK (commit_sequence=" + std::to_string(r.value()) + ")\n");
    }

    if (cmd == "DEL" || cmd == "DELETE") {
        if (tokens.size() < 3) {
            return finish(Status::InvalidArgument("Usage: DEL <series_id> <timestamp> [SYNC]"), "");
        }
        uint64_t sid = 0;
        Timestamp ts = 0;
        if (!parse_u64_strict(tokens[1], sid) || !parse_u64_strict(tokens[2], ts)) {
            return finish(Status::InvalidArgument("series_id and timestamp must be uint64"), "");
        }
        bool sync_wal = false;
        if (tokens.size() >= 4 && to_upper(tokens[3]) == "SYNC") {
            sync_wal = true;
        }
        if (impl_->is_embedded()) {
            if (impl_->active_embedded_txn) {
                Status st = impl_->active_embedded_txn->remove(sid, ts);
                if (!st.ok()) return finish(st, "");
                return finish(Status::OK(), "OK (delete buffered in txn)\n");
            }
            auto r = impl_->db->remove(sid, ts, sync_wal);
            if (!r.ok()) return finish(r.status(), "");
            return finish(Status::OK(),
                          "OK (commit_sequence=" + std::to_string(r.value()) + ")\n");
        }
        auto r = impl_->remote->remove(sid, ts, impl_->active_remote_txn_id, sync_wal);
        if (!r.ok()) return finish(r.status(), "");
        return finish(Status::OK(), "OK (commit_sequence=" + std::to_string(r.value()) + ")\n");
    }

    if (cmd == "GET") {
        if (tokens.size() < 3) {
            return finish(
                Status::InvalidArgument(
                    "Usage: GET <series_id> <timestamp> [AS auto|f64|str|hex] [SNAPSHOT <seq>]"),
                "");
        }
        uint64_t sid = 0;
        Timestamp ts = 0;
        if (!parse_u64_strict(tokens[1], sid) || !parse_u64_strict(tokens[2], ts)) {
            return finish(Status::InvalidArgument("series_id and timestamp must be uint64"), "");
        }
        std::string display_as = "auto";
        uint64_t snap_seq = (std::numeric_limits<uint64_t>::max)();
        for (size_t i = 3; i < tokens.size(); ++i) {
            const std::string opt = to_upper(tokens[i]);
            if (opt == "AS" && i + 1 < tokens.size()) {
                display_as = to_lower(tokens[++i]);
            } else if (opt == "SNAPSHOT" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], snap_seq)) {
                    return finish(Status::InvalidArgument("Invalid SNAPSHOT sequence"), "");
                }
            } else {
                return finish(Status::InvalidArgument("Unknown GET option: " + tokens[i]), "");
            }
        }

        bool found = false;
        std::string raw_val;
        uint64_t resolved_seq = 0;

        if (impl_->is_embedded()) {
            ReadOptions ro{};
            ro.snapshot_sequence = snap_seq;
            if (impl_->active_embedded_txn) {
                PointQueryTrace trace{};
                Status gst = impl_->active_embedded_txn->get(sid, ts, raw_val, ro, &trace);
                if (gst.ok()) {
                    found = true;
                    resolved_seq = trace.resolved_sequence;
                } else if (gst.code() != StatusCode::NotFound) {
                    return finish(gst, "");
                }
            } else {
                auto r = impl_->db->get(sid, ts, ro);
                if (r.ok()) {
                    found = true;
                    raw_val = std::move(r.value());
                    resolved_seq = impl_->db->published_sequence();
                } else if (r.code() != StatusCode::NotFound) {
                    return finish(r.status(), "");
                }
            }
        } else {
            auto r = impl_->remote->get(sid, ts, impl_->active_remote_txn_id, snap_seq);
            if (!r.ok()) return finish(r.status(), "");
            found = r->found;
            raw_val = std::move(r->value);
            resolved_seq = r->sequence;
        }

        if (!found) {
            return finish(Status::NotFound("Key not found"), "(not found)\n");
        }

        auto tf = make_table(
            {"series_id", "timestamp", "value", "bytes", "sequence"},
            {ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Left, ColumnAlign::Right,
             ColumnAlign::Right});
        tf.add_row({std::to_string(sid),
                    std::to_string(ts),
                    format_value_display(raw_val, display_as),
                    std::to_string(raw_val.size()),
                    std::to_string(resolved_seq)});
        return finish(Status::OK(), tf.render(config_.output_format));
    }

    if (cmd == "SCAN") {
        std::optional<uint64_t> single_series;
        Timestamp from_ts = 0;
        Timestamp to_ts = (std::numeric_limits<Timestamp>::max)();
        uint64_t offset = 0;
        uint64_t limit = 100;
        uint64_t snap_seq = (std::numeric_limits<uint64_t>::max)();
        std::string display_as = "auto";

        for (size_t i = 1; i < tokens.size(); ++i) {
            const std::string opt = to_upper(tokens[i]);
            if (opt == "SERIES" && i + 1 < tokens.size()) {
                uint64_t sid = 0;
                if (!parse_u64_strict(tokens[++i], sid)) {
                    return finish(Status::InvalidArgument("Invalid SERIES id"), "");
                }
                single_series = sid;
            } else if (opt == "FROM" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], from_ts)) {
                    return finish(Status::InvalidArgument("Invalid FROM timestamp"), "");
                }
            } else if (opt == "TO" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], to_ts)) {
                    return finish(Status::InvalidArgument("Invalid TO timestamp"), "");
                }
            } else if (opt == "OFFSET" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], offset)) {
                    return finish(Status::InvalidArgument("Invalid OFFSET"), "");
                }
            } else if (opt == "LIMIT" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], limit)) {
                    return finish(Status::InvalidArgument("Invalid LIMIT"), "");
                }
            } else if (opt == "SNAPSHOT" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], snap_seq)) {
                    return finish(Status::InvalidArgument("Invalid SNAPSHOT sequence"), "");
                }
            } else if (opt == "AS" && i + 1 < tokens.size()) {
                display_as = to_lower(tokens[++i]);
            } else {
                return finish(Status::InvalidArgument("Unknown SCAN option: " + tokens[i]), "");
            }
        }

        const UserKey start_key{single_series.value_or(0ULL), from_ts};
        const UserKey end_key{
            single_series.value_or((std::numeric_limits<uint64_t>::max)()), to_ts};

        std::vector<QueryResult> rows;
        bool has_more = false;

        if (impl_->is_embedded()) {
            if (impl_->active_embedded_txn) {
                ScanOptions sopts{};
                sopts.offset = static_cast<size_t>(offset);
                sopts.limit = limit > 0 ? static_cast<size_t>(limit) + 1 : 0;
                sopts.read_options.snapshot_sequence = snap_seq;
                Status sst = impl_->active_embedded_txn->scan(start_key, end_key, rows, sopts);
                if (!sst.ok()) return finish(sst, "");
                if (limit > 0 && rows.size() > static_cast<size_t>(limit)) {
                    rows.resize(static_cast<size_t>(limit));
                    has_more = true;
                }
            } else {
                auto sb = impl_->db->scan();
                if (single_series.has_value()) {
                    sb.series(*single_series).between(from_ts, to_ts);
                } else {
                    sb.range(start_key, end_key);
                }
                sb.offset(static_cast<size_t>(offset));
                if (limit > 0) {
                    sb.limit(static_cast<size_t>(limit) + 1);
                }
                if (snap_seq != (std::numeric_limits<uint64_t>::max)()) {
                    sb.at_snapshot(snap_seq);
                }
                auto sres = sb.execute();
                if (!sres.ok()) return finish(sres.status(), "");
                rows = std::move(sres.value());
                if (limit > 0 && rows.size() > static_cast<size_t>(limit)) {
                    rows.resize(static_cast<size_t>(limit));
                    has_more = true;
                }
            }
        } else {
            VwpScanRequest req{};
            req.start_key = start_key;
            req.end_key = end_key;
            req.offset = static_cast<uint32_t>(offset);
            req.limit = static_cast<uint32_t>(limit);
            req.snapshot_sequence = snap_seq;
            req.txn_id = impl_->active_remote_txn_id;
            auto sres = impl_->remote->scan(req);
            if (!sres.ok()) return finish(sres.status(), "");
            rows = std::move(sres->results);
            has_more = sres->has_more;
        }

        auto tf = make_table(
            {"series_id", "timestamp", "value", "sequence"},
            {ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Left, ColumnAlign::Right});
        for (const auto& r : rows) {
            tf.add_row({std::to_string(r.key.series_id),
                        std::to_string(r.key.timestamp),
                        format_value_display(r.value, display_as),
                        std::to_string(r.sequence)});
        }
        std::string out = tf.render(config_.output_format);
        if (config_.output_format == CliOutputFormat::Table ||
            config_.output_format == CliOutputFormat::Compact) {
            out += std::to_string(rows.size()) + " row(s)";
            if (has_more) {
                out += " (more available; increase LIMIT or advance OFFSET)";
            }
            out.push_back('\n');
        }
        return finish(Status::OK(), std::move(out));
    }

    // ------------------------------------------------------------------------
    // Time-Series Rollup Analytics
    // ------------------------------------------------------------------------

    if (cmd == "ROLLUP") {
        if (tokens.size() < 2) {
            return finish(
                Status::InvalidArgument(
                    "Usage: ROLLUP <series_id> FROM <ts1> TO <ts2> WINDOW <ns> [SLIDE <ns>] [FILL skip|zero|nan|carry]"),
                "");
        }
        uint64_t sid = 0;
        if (!parse_u64_strict(tokens[1], sid)) {
            return finish(Status::InvalidArgument("Invalid series_id for ROLLUP"), "");
        }
        Timestamp start_ts = 0;
        Timestamp end_ts = (std::numeric_limits<Timestamp>::max)();
        Timestamp window_ns = 0;
        Timestamp slide_ns = 0;
        FillPolicy fill = FillPolicy::Skip;
        RateMode rate_mode = RateMode::LinearSlope;

        for (size_t i = 2; i < tokens.size(); ++i) {
            const std::string opt = to_upper(tokens[i]);
            if (opt == "FROM" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], start_ts)) {
                    return finish(Status::InvalidArgument("Invalid FROM timestamp"), "");
                }
            } else if (opt == "TO" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], end_ts)) {
                    return finish(Status::InvalidArgument("Invalid TO timestamp"), "");
                }
            } else if (opt == "WINDOW" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], window_ns) || window_ns == 0) {
                    return finish(Status::InvalidArgument("WINDOW must be > 0"), "");
                }
            } else if (opt == "SLIDE" && i + 1 < tokens.size()) {
                if (!parse_u64_strict(tokens[++i], slide_ns)) {
                    return finish(Status::InvalidArgument("Invalid SLIDE interval"), "");
                }
            } else if (opt == "FILL" && i + 1 < tokens.size()) {
                const std::string fp = to_lower(tokens[++i]);
                if (fp == "skip") fill = FillPolicy::Skip;
                else if (fp == "zero") fill = FillPolicy::Zero;
                else if (fp == "nan") fill = FillPolicy::NaN;
                else if (fp == "carry" || fp == "locf") fill = FillPolicy::CarryForward;
                else return finish(Status::InvalidArgument("Unknown FILL policy: " + fp), "");
            } else if (opt == "RATE" && i + 1 < tokens.size()) {
                const std::string rm = to_lower(tokens[++i]);
                if (rm == "linear") rate_mode = RateMode::LinearSlope;
                else if (rm == "counter") rate_mode = RateMode::CounterResetAware;
                else return finish(Status::InvalidArgument("Unknown RATE mode: " + rm), "");
            } else {
                return finish(Status::InvalidArgument("Unknown ROLLUP option: " + tokens[i]), "");
            }
        }
        if (window_ns == 0) {
            return finish(Status::InvalidArgument("ROLLUP requires WINDOW <ns>"), "");
        }

        std::vector<RollupBucket> buckets;
        if (impl_->is_embedded()) {
            auto rb = impl_->db->rollup(sid).between(start_ts, end_ts).fill(fill).rate_mode(rate_mode);
            if (slide_ns > 0) {
                rb.sliding(window_ns, slide_ns);
            } else {
                rb.tumbling(window_ns);
            }
            auto rres = rb.execute();
            if (!rres.ok()) return finish(rres.status(), "");
            buckets = std::move(rres.value());
        } else {
            VwpRollupRequest req{};
            req.series_id = sid;
            req.start_ts = start_ts;
            req.end_ts = end_ts;
            req.window_size = window_ns;
            req.slide_interval = slide_ns;
            req.fill_policy = fill;
            req.rate_mode = rate_mode;
            auto rres = impl_->remote->rollup(req);
            if (!rres.ok()) return finish(rres.status(), "");
            buckets = std::move(rres->buckets);
        }

        auto tf = make_table(
            {"window_start", "window_end", "count", "sum", "avg", "min", "max", "rate"},
            {ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right,
             ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right});
        for (const auto& b : buckets) {
            tf.add_row({std::to_string(b.window_start),
                        std::to_string(b.window_end),
                        std::to_string(b.count),
                        format_double(b.sum, 4),
                        format_double(b.avg, 4),
                        format_double(b.min, 4),
                        format_double(b.max, 4),
                        b.has_rate ? format_double(b.rate, 4) : "-"});
        }
        std::string out = tf.render(config_.output_format);
        if (config_.output_format == CliOutputFormat::Table ||
            config_.output_format == CliOutputFormat::Compact) {
            out += std::to_string(buckets.size()) + " bucket(s)\n";
        }
        return finish(Status::OK(), std::move(out));
    }

    // ------------------------------------------------------------------------
    // High-Dimensional Vector & Hybrid Search Commands
    // ------------------------------------------------------------------------

    if (cmd == "VECTOR") {
        if (tokens.size() < 2) {
            return finish(Status::InvalidArgument(
                "Usage: VECTOR <INIT|PUT|GET|DEL|SEARCH> ... (see HELP VECTOR)"), "");
        }
        const std::string sub = to_upper(tokens[1]);

        if (sub == "INIT") {
            if (!impl_->is_embedded()) {
                return finish(Status::NotSupported("VECTOR INIT requires embedded mode"), "");
            }
            if (tokens.size() < 3) {
                return finish(
                    Status::InvalidArgument("Usage: VECTOR INIT <dims> [l2|cosine|dot] [fp32|fp16]"),
                    "");
            }
            uint64_t dims = 0;
            if (!parse_u64_strict(tokens[2], dims) || dims == 0 || dims > 65536ULL) {
                return finish(Status::InvalidArgument("Invalid vector dimensions"), "");
            }
            HnswConfig hcfg{};
            hcfg.dimensions = static_cast<uint32_t>(dims);
            for (size_t i = 3; i < tokens.size(); ++i) {
                const std::string opt = to_lower(tokens[i]);
                if (opt == "l2") hcfg.metric = MetricType::L2Distance;
                else if (opt == "cosine") hcfg.metric = MetricType::CosineSimilarity;
                else if (opt == "dot") hcfg.metric = MetricType::DotProduct;
                else if (opt == "fp32") hcfg.storage_precision = VectorPrecision::FP32;
                else if (opt == "fp16") hcfg.storage_precision = VectorPrecision::FP16;
                else return finish(Status::InvalidArgument("Unknown VECTOR INIT option: " + opt), "");
            }
            Status st = impl_->db->enable_vector_index(hcfg);
            if (!st.ok()) return finish(st, "");
            return finish(Status::OK(),
                          "HNSW vector index initialized (dims=" + std::to_string(dims) + ").\n");
        }

        if (sub == "PUT") {
            if (!impl_->is_embedded()) {
                return finish(Status::NotSupported("VECTOR PUT requires embedded mode"), "");
            }
            if (tokens.size() < 4) {
                return finish(
                    Status::InvalidArgument(
                        "Usage: VECTOR PUT <id> [v1, v2, ...] [SERIES <sid>] [TS <ts>] [TAGS <mask>] [METRIC <f64>]"),
                    "");
            }
            uint64_t vid = 0;
            if (!parse_u64_strict(tokens[2], vid)) {
                return finish(Status::InvalidArgument("Invalid vector_id"), "");
            }
            std::vector<float> vec;
            Status pst = parse_float_vector_literal(tokens[3], vec);
            if (!pst.ok()) return finish(pst, "");

            auto vb = impl_->db->vector(vid).embedding(vec);
            for (size_t i = 4; i < tokens.size(); ++i) {
                const std::string opt = to_upper(tokens[i]);
                if (opt == "SERIES" && i + 1 < tokens.size()) {
                    uint64_t sid = 0;
                    if (!parse_u64_strict(tokens[++i], sid)) {
                        return finish(Status::InvalidArgument("Invalid SERIES id"), "");
                    }
                    vb.series(sid);
                } else if (opt == "TS" && i + 1 < tokens.size()) {
                    Timestamp ts = 0;
                    if (!parse_u64_strict(tokens[++i], ts)) {
                        return finish(Status::InvalidArgument("Invalid TS value"), "");
                    }
                    vb.timestamp(ts);
                } else if (opt == "TAGS" && i + 1 < tokens.size()) {
                    uint64_t tags = 0;
                    if (!parse_u64_strict(tokens[++i], tags)) {
                        return finish(Status::InvalidArgument("Invalid TAGS mask"), "");
                    }
                    vb.tags(tags);
                } else if (opt == "METRIC" && i + 1 < tokens.size()) {
                    double m = 0.0;
                    if (!parse_f64_strict(tokens[++i], m)) {
                        return finish(Status::InvalidArgument("Invalid METRIC double"), "");
                    }
                    vb.also_store_metric(m);
                } else {
                    return finish(Status::InvalidArgument("Unknown VECTOR PUT option: " + tokens[i]),
                                  "");
                }
            }
            Status st = vb.upsert();
            if (!st.ok()) return finish(st, "");
            return finish(Status::OK(), "Vector " + std::to_string(vid) + " upserted.\n");
        }

        if (sub == "GET") {
            if (!impl_->is_embedded()) {
                return finish(Status::NotSupported("VECTOR GET requires embedded mode"), "");
            }
            if (tokens.size() < 3) {
                return finish(Status::InvalidArgument("Usage: VECTOR GET <vector_id>"), "");
            }
            uint64_t vid = 0;
            if (!parse_u64_strict(tokens[2], vid)) {
                return finish(Status::InvalidArgument("Invalid vector_id"), "");
            }
            auto vres = impl_->db->get_vector(vid);
            if (!vres.ok()) return finish(vres.status(), "");
            auto mres = impl_->db->get_vector_metadata(vid);

            std::string preview = "[";
            for (size_t i = 0; i < vres->size(); ++i) {
                if (i > 0) preview += ", ";
                preview += format_double(static_cast<double>((*vres)[i]), 4);
            }
            preview += "]";

            auto tf = make_table(
                {"vector_id", "dims", "series_id", "timestamp", "tags", "embedding"},
                {ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right,
                 ColumnAlign::Right, ColumnAlign::Left});
            tf.add_row({std::to_string(vid),
                        std::to_string(vres->size()),
                        mres.ok() ? std::to_string(mres->series_id) : "-",
                        mres.ok() ? std::to_string(mres->timestamp) : "-",
                        mres.ok() ? std::to_string(mres->tag_bits) : "-",
                        preview});
            return finish(Status::OK(), tf.render(config_.output_format));
        }

        if (sub == "DEL" || sub == "DELETE") {
            if (!impl_->is_embedded()) {
                return finish(Status::NotSupported("VECTOR DEL requires embedded mode"), "");
            }
            if (tokens.size() < 3) {
                return finish(Status::InvalidArgument("Usage: VECTOR DEL <vector_id>"), "");
            }
            uint64_t vid = 0;
            if (!parse_u64_strict(tokens[2], vid)) {
                return finish(Status::InvalidArgument("Invalid vector_id"), "");
            }
            Status st = impl_->db->remove_vector(vid);
            if (!st.ok()) return finish(st, "");
            return finish(Status::OK(), "Vector " + std::to_string(vid) + " removed.\n");
        }

        if (sub == "SEARCH") {
            if (tokens.size() < 3) {
                return finish(
                    Status::InvalidArgument(
                        "Usage: VECTOR SEARCH [v1, v2, ...] [TOP <k>] [FROM <ts> TO <ts>] [SERIES <id>] [TAGS <mask>] [EXPLAIN]"),
                    "");
            }
            std::vector<float> qvec;
            Status pst = parse_float_vector_literal(tokens[2], qvec);
            if (!pst.ok()) return finish(pst, "");

            uint64_t top_k = 10;
            bool has_window = false;
            Timestamp from_ts = 0;
            Timestamp to_ts = (std::numeric_limits<Timestamp>::max)();
            std::vector<uint64_t> series_ids;
            uint64_t req_tags = 0;
            uint64_t excl_tags = 0;
            uint64_t ef_search = 0;
            std::optional<double> metric_min;
            std::optional<double> metric_max;
            bool do_explain = false;

            for (size_t i = 3; i < tokens.size(); ++i) {
                const std::string opt = to_upper(tokens[i]);
                if ((opt == "TOP" || opt == "K") && i + 1 < tokens.size()) {
                    if (!parse_u64_strict(tokens[++i], top_k) || top_k == 0) {
                        return finish(Status::InvalidArgument("TOP k must be > 0"), "");
                    }
                } else if (opt == "FROM" && i + 1 < tokens.size()) {
                    if (!parse_u64_strict(tokens[++i], from_ts)) {
                        return finish(Status::InvalidArgument("Invalid FROM timestamp"), "");
                    }
                    has_window = true;
                } else if (opt == "TO" && i + 1 < tokens.size()) {
                    if (!parse_u64_strict(tokens[++i], to_ts)) {
                        return finish(Status::InvalidArgument("Invalid TO timestamp"), "");
                    }
                    has_window = true;
                } else if (opt == "SERIES" && i + 1 < tokens.size()) {
                    uint64_t sid = 0;
                    if (!parse_u64_strict(tokens[++i], sid)) {
                        return finish(Status::InvalidArgument("Invalid SERIES id"), "");
                    }
                    series_ids.push_back(sid);
                } else if (opt == "TAGS" && i + 1 < tokens.size()) {
                    if (!parse_u64_strict(tokens[++i], req_tags)) {
                        return finish(Status::InvalidArgument("Invalid TAGS mask"), "");
                    }
                } else if (opt == "EXCLUDE_TAGS" && i + 1 < tokens.size()) {
                    if (!parse_u64_strict(tokens[++i], excl_tags)) {
                        return finish(Status::InvalidArgument("Invalid EXCLUDE_TAGS mask"), "");
                    }
                } else if (opt == "EF" && i + 1 < tokens.size()) {
                    if (!parse_u64_strict(tokens[++i], ef_search)) {
                        return finish(Status::InvalidArgument("Invalid EF value"), "");
                    }
                } else if (opt == "METRIC_MIN" && i + 1 < tokens.size()) {
                    double v = 0.0;
                    if (!parse_f64_strict(tokens[++i], v)) {
                        return finish(Status::InvalidArgument("Invalid METRIC_MIN"), "");
                    }
                    metric_min = v;
                } else if (opt == "METRIC_MAX" && i + 1 < tokens.size()) {
                    double v = 0.0;
                    if (!parse_f64_strict(tokens[++i], v)) {
                        return finish(Status::InvalidArgument("Invalid METRIC_MAX"), "");
                    }
                    metric_max = v;
                } else if (opt == "EXPLAIN") {
                    do_explain = true;
                } else {
                    return finish(Status::InvalidArgument("Unknown VECTOR SEARCH option: " + tokens[i]),
                                  "");
                }
            }

            std::string explain_out;
            std::vector<HybridSearchResult> hits;

            if (impl_->is_embedded()) {
                auto hb = impl_->db->hybrid_search(qvec).top_k(static_cast<size_t>(top_k));
                if (has_window) hb.time_window(from_ts, to_ts);
                if (!series_ids.empty()) hb.series(series_ids);
                if (req_tags != 0) hb.require_tags(req_tags);
                if (excl_tags != 0) hb.exclude_tags(excl_tags);
                if (ef_search != 0) hb.ef_search(static_cast<uint32_t>(ef_search));
                if (metric_min.has_value() && metric_max.has_value()) {
                    hb.where_metric_between(*metric_min, *metric_max);
                } else if (metric_min.has_value()) {
                    hb.where_metric_min(*metric_min);
                } else if (metric_max.has_value()) {
                    hb.where_metric_max(*metric_max);
                }

                if (do_explain) {
                    auto exp = hb.explain_text();
                    if (!exp.ok()) return finish(exp.status(), "");
                    explain_out = exp.value() + "\n";
                }
                auto hres = hb.execute();
                if (!hres.ok()) return finish(hres.status(), "");
                hits = std::move(hres.value());
            } else {
                VwpVectorSearchRequest req{};
                req.query_vector = std::move(qvec);
                req.top_k = static_cast<uint32_t>(top_k);
                req.ef_search = static_cast<uint32_t>(ef_search);
                req.has_time_window = has_window;
                req.time_window = TemporalWindow{from_ts, to_ts, true, true};
                req.series_ids = std::move(series_ids);
                req.required_tag_mask = req_tags;
                req.excluded_tag_mask = excl_tags;
                auto hres = impl_->remote->vector_search(req);
                if (!hres.ok()) return finish(hres.status(), "");
                hits = std::move(hres->results);
            }

            auto tf = make_table(
                {"rank", "vector_id", "distance", "hybrid_score", "series_id", "timestamp",
                 "tags", "metric"},
                {ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right,
                 ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right, ColumnAlign::Right});
            for (size_t i = 0; i < hits.size(); ++i) {
                const auto& h = hits[i];
                tf.add_row({std::to_string(i + 1),
                            std::to_string(h.vector_id),
                            format_double(static_cast<double>(h.vector_distance), 6),
                            format_double(h.hybrid_score, 6),
                            std::to_string(h.series_id),
                            std::to_string(h.timestamp),
                            std::to_string(h.tag_bits),
                            h.has_metric_value ? format_double(h.metric_value, 4) : "-"});
            }
            return finish(Status::OK(), explain_out + tf.render(config_.output_format));
        }

        return finish(Status::InvalidArgument("Unknown VECTOR subcommand: " + tokens[1]), "");
    }

    // ------------------------------------------------------------------------
    // Streaming Telemetry File Ingest (CSV / JSON / NDJSON)
    // ------------------------------------------------------------------------

    if (cmd == "INGEST") {
        if (tokens.size() < 2) {
            return finish(
                Status::InvalidArgument(
                    "Usage: INGEST <file> [FORMAT auto|csv|json|ndjson] [SERIES <id>] [BATCH <N>] [SKIP_ERRORS]"),
                "");
        }
        const std::filesystem::path file_path(tokens[1]);
        TelemetryIngestOptions iopts{};

        for (size_t i = 2; i < tokens.size(); ++i) {
            const std::string opt = to_upper(tokens[i]);
            if (opt == "FORMAT" && i + 1 < tokens.size()) {
                const std::string f = to_lower(tokens[++i]);
                if (f == "auto") iopts.format = IngestFileFormat::Auto;
                else if (f == "csv") iopts.format = IngestFileFormat::Csv;
                else if (f == "json") iopts.format = IngestFileFormat::Json;
                else if (f == "ndjson" || f == "jsonl") iopts.format = IngestFileFormat::Ndjson;
                else return finish(Status::InvalidArgument("Unknown INGEST format: " + f), "");
            } else if (opt == "SERIES" && i + 1 < tokens.size()) {
                uint64_t sid = 0;
                if (!parse_u64_strict(tokens[++i], sid)) {
                    return finish(Status::InvalidArgument("Invalid SERIES id"), "");
                }
                iopts.default_series_id = sid;
            } else if (opt == "BATCH" && i + 1 < tokens.size()) {
                uint64_t b = 0;
                if (!parse_u64_strict(tokens[++i], b) || b == 0) {
                    return finish(Status::InvalidArgument("BATCH size must be > 0"), "");
                }
                iopts.batch_size = static_cast<size_t>(b);
            } else if (opt == "DELIMITER" && i + 1 < tokens.size()) {
                const std::string& d = tokens[++i];
                if (d == "\\t" || to_lower(d) == "tab") {
                    iopts.csv_delimiter = '\t';
                } else if (d.size() == 1) {
                    iopts.csv_delimiter = d[0];
                } else {
                    return finish(Status::InvalidArgument("DELIMITER must be 1 char or 'tab'"), "");
                }
            } else if (opt == "NO_HEADER") {
                iopts.csv_has_header = false;
            } else if (opt == "GORILLA") {
                iopts.use_gorilla_wire = true;
            } else if (opt == "RAW") {
                iopts.use_gorilla_wire = false;
            } else if (opt == "SYNC") {
                iopts.sync_wal = true;
            } else if (opt == "SKIP_ERRORS") {
                iopts.skip_parse_errors = true;
            } else {
                return finish(Status::InvalidArgument("Unknown INGEST option: " + tokens[i]), "");
            }
        }

        auto ires = impl_->is_embedded()
                        ? TelemetryStreamIngestor::ingest_file(*impl_->db, file_path, iopts)
                        : TelemetryStreamIngestor::ingest_file_remote(
                              *impl_->remote, file_path, iopts);
        if (!ires.ok()) {
            return finish(ires.status(), "");
        }

        const IngestReport& r = ires.value();
        auto tf = make_table({"metric", "value"}, {ColumnAlign::Left, ColumnAlign::Right});
        tf.add_row({"file", file_path.filename().string()});
        tf.add_row({"detected_format", ingest_file_format_name(r.detected_format)});
        tf.add_row({"lines_read", std::to_string(r.lines_read)});
        tf.add_row({"points_ingested", std::to_string(r.points_ingested)});
        tf.add_row({"string_kv_ingested", std::to_string(r.string_kv_ingested)});
        tf.add_row({"vectors_ingested", std::to_string(r.vectors_ingested)});
        tf.add_row({"batches_committed", std::to_string(r.batches_committed)});
        tf.add_row({"parse_errors", std::to_string(r.parse_errors)});
        tf.add_row({"bytes_read", format_bytes_human(r.bytes_read)});
        tf.add_row({"elapsed_ms", format_double(r.elapsed_ms, 3)});
        tf.add_row({"throughput_pts_sec", format_double(r.points_per_sec(), 1)});
        return finish(Status::OK(), tf.render(config_.output_format));
    }

    // ------------------------------------------------------------------------
    // Embedded Maintenance Commands: FLUSH, COMPACT, CHECKPOINT
    // ------------------------------------------------------------------------

    if (cmd == "FLUSH") {
        if (!impl_->is_embedded()) {
            return finish(Status::NotSupported("FLUSH requires embedded mode"), "");
        }
        Status st = impl_->db->flush(true);
        if (!st.ok()) return finish(st, "");
        return finish(Status::OK(), "MemTable flushed.\n");
    }

    if (cmd == "COMPACT") {
        if (!impl_->is_embedded()) {
            return finish(Status::NotSupported("COMPACT requires embedded mode"), "");
        }
        Status st = impl_->db->compact();
        if (!st.ok()) return finish(st, "");
        return finish(Status::OK(), "LSM compaction complete.\n");
    }

    if (cmd == "CHECKPOINT") {
        if (!impl_->is_embedded()) {
            return finish(Status::NotSupported("CHECKPOINT requires embedded mode"), "");
        }
        Status st = impl_->db->checkpoint();
        if (!st.ok()) return finish(st, "");
        return finish(Status::OK(), "Checkpoint persisted.\n");
    }

    return finish(
        Status::InvalidArgument("Unknown command '" + tokens[0] + "'. Type 'HELP' for commands."),
        "");
}

CliCommandResult CliReplEngine::execute_script_file(const std::filesystem::path& script_path) {
    CliCommandResult agg{};
    std::ifstream in(script_path);
    if (!in.is_open()) {
        agg.status = Status::NotFound("Cannot open script file: " + script_path.string());
        return agg;
    }

    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        CliCommandResult step = execute_line(line);
        agg.elapsed_ms += step.elapsed_ms;
        if (!step.output.empty()) {
            agg.output += step.output;
        }
        if (!step.status.ok()) {
            agg.status = Status(step.status.code(),
                                "Script line " + std::to_string(line_no) + ": " +
                                    step.status.to_string());
            return agg;
        }
        if (step.exit_requested) {
            agg.exit_requested = true;
            break;
        }
    }
    return agg;
}

int CliReplEngine::run_loop(std::istream& in,
                            std::ostream& out,
                            std::ostream& err,
                            bool interactive) {
    if (interactive && config_.show_banner) {
        out << banner() << std::flush;
    }

    std::string line;
    int exit_code = 0;
    for (;;) {
        if (interactive) {
            out << prompt() << std::flush;
        }
        if (!std::getline(in, line)) {
            if (interactive) {
                out << "\n";
            }
            break;
        }

        CliCommandResult r = execute_line(line);
        if (!r.output.empty()) {
            out << r.output << std::flush;
        }
        if (!r.status.ok() && r.status.code() != StatusCode::NotFound) {
            err << "[ERROR] " << r.status.to_string() << "\n" << std::flush;
            if (!interactive) {
                exit_code = 1;
            }
        }
        if (r.exit_requested) {
            break;
        }
    }
    return exit_code;
}

} // namespace vortex
