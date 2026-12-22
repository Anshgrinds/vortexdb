#pragma once

#include <cstdint>
#include <cstddef>
#include <string_view>
#include <string>

namespace vortex {

// Standard cache line size for modern x86_64 / ARM64 architectures
constexpr size_t CACHE_LINE_SIZE = 64;

// Default chunk size for arena allocations (64 KB)
constexpr size_t DEFAULT_ARENA_CHUNK_SIZE = 64 * 1024;

// Status codes for all Vortex operations
enum class StatusCode : uint8_t {
    OK = 0,
    NotFound,
    AlreadyExists,
    InvalidArgument,
    Corruption,
    IOError,
    OutOfMemory,
    EndOfIteration,
    NotSupported,
    Conflict,
    Aborted,
    TimedOut
};

class Status {
public:
    constexpr Status() noexcept : code_(StatusCode::OK) {}
    constexpr Status(StatusCode code) noexcept : code_(code) {}
    Status(StatusCode code, std::string msg) : code_(code), message_(std::move(msg)) {}

    [[nodiscard]] constexpr bool ok() const noexcept { return code_ == StatusCode::OK; }
    [[nodiscard]] constexpr StatusCode code() const noexcept { return code_; }
    [[nodiscard]] std::string_view message() const noexcept { return message_; }

    static Status OK() noexcept { return Status(StatusCode::OK); }
    static Status NotFound(std::string msg = "") { return Status(StatusCode::NotFound, std::move(msg)); }
    static Status AlreadyExists(std::string msg = "") { return Status(StatusCode::AlreadyExists, std::move(msg)); }
    static Status InvalidArgument(std::string msg = "") { return Status(StatusCode::InvalidArgument, std::move(msg)); }
    static Status Corruption(std::string msg = "") { return Status(StatusCode::Corruption, std::move(msg)); }
    static Status IOError(std::string msg = "") { return Status(StatusCode::IOError, std::move(msg)); }
    static Status OutOfMemory(std::string msg = "") { return Status(StatusCode::OutOfMemory, std::move(msg)); }
    static Status NotSupported(std::string msg = "") { return Status(StatusCode::NotSupported, std::move(msg)); }
    static Status Conflict(std::string msg = "") { return Status(StatusCode::Conflict, std::move(msg)); }
    static Status Aborted(std::string msg = "") { return Status(StatusCode::Aborted, std::move(msg)); }
    static Status TimedOut(std::string msg = "") { return Status(StatusCode::TimedOut, std::move(msg)); }

    std::string to_string() const {
        if (code_ == StatusCode::OK) return "OK";
        std::string s;
        switch (code_) {
            case StatusCode::NotFound: s = "NotFound"; break;
            case StatusCode::AlreadyExists: s = "AlreadyExists"; break;
            case StatusCode::InvalidArgument: s = "InvalidArgument"; break;
            case StatusCode::Corruption: s = "Corruption"; break;
            case StatusCode::IOError: s = "IOError"; break;
            case StatusCode::OutOfMemory: s = "OutOfMemory"; break;
            case StatusCode::EndOfIteration: s = "EndOfIteration"; break;
            case StatusCode::NotSupported: s = "NotSupported"; break;
            case StatusCode::Conflict: s = "Conflict"; break;
            case StatusCode::Aborted: s = "Aborted"; break;
            case StatusCode::TimedOut: s = "TimedOut"; break;
            default: s = "UnknownError"; break;
        }
        if (!message_.empty()) {
            s += ": " + message_;
        }
        return s;
    }

private:
    StatusCode code_;
    std::string message_;
};

// High-resolution timestamp (nanoseconds since UNIX epoch)
using Timestamp = uint64_t;

// Distance metrics for vector search
enum class MetricType : uint8_t {
    L2Distance = 0,
    CosineSimilarity,
    DotProduct
};

} // namespace vortex
