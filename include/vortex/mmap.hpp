#pragma once

#include "types.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace vortex {

/**
 * @brief Memory-mapping access permissions.
 */
enum class MMapAccess : uint8_t {
    ReadOnly = 0,       ///< Read-only access to existing file.
    ReadWrite,          ///< Read-write access (opens existing or creates if missing).
    CreateOrTruncate    ///< Creates new or truncates existing file to specified size.
};

/**
 * @brief Kernel paging and read-ahead optimization hints.
 */
enum class MMapAdvice : uint8_t {
    Normal = 0,         ///< Default kernel paging behavior.
    Sequential,         ///< Sequential read-ahead optimization.
    Random,             ///< Random access pattern (disable aggressive read-ahead).
    WillNeed,           ///< Expect access in near future (page-in prefetch).
    DontNeed            ///< Do not expect access in near future (evict from cache).
};

/**
 * @brief Cross-platform zero-copy memory-mapped file wrapper.
 *
 * Implements high-throughput memory-mapped I/O using native Win32 API on Windows
 * (`CreateFileMappingW` / `MapViewOfFile`) and POSIX (`mmap` / `msync` / `madvise`)
 * on Linux and macOS.
 *
 * Thread-safety: Individual MMapFile instances are not thread-safe for concurrent
 * resize/close operations, but multiple readers can safely access memory concurrently.
 */
class MMapFile {
public:
    MMapFile() noexcept;
    ~MMapFile();

    // Non-copyable
    MMapFile(const MMapFile&) = delete;
    MMapFile& operator=(const MMapFile&) = delete;

    // Moveable
    MMapFile(MMapFile&& other) noexcept;
    MMapFile& operator=(MMapFile&& other) noexcept;

    /**
     * @brief Open and map a file into virtual memory.
     * @param path Filesystem path to the target file.
     * @param access Access mode (ReadOnly, ReadWrite, CreateOrTruncate).
     * @param initial_size Required size for CreateOrTruncate or extension (bytes).
     * @return Status indicating success or failure.
     */
    Status open(const std::filesystem::path& path, MMapAccess access, size_t initial_size = 0);

    /**
     * @brief Unmap memory and close all underlying OS file handles.
     */
    void close() noexcept;

    /**
     * @brief Check whether the file is currently mapped.
     */
    [[nodiscard]] bool is_open() const noexcept { return data_ != nullptr; }

    /**
     * @brief Get the mapped size in bytes.
     */
    [[nodiscard]] size_t size() const noexcept { return size_; }

    /**
     * @brief Get the active access permissions.
     */
    [[nodiscard]] MMapAccess access() const noexcept { return access_; }

    /**
     * @brief Get the path to the mapped file.
     */
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

    /**
     * @brief Raw pointer to mapped memory.
     */
    [[nodiscard]] uint8_t* data() noexcept { return data_; }
    [[nodiscard]] const uint8_t* data() const noexcept { return data_; }

    /**
     * @brief Typed access to mapped memory.
     */
    template <typename T>
    [[nodiscard]] T* data_as() noexcept {
        return reinterpret_cast<T*>(data_);
    }

    template <typename T>
    [[nodiscard]] const T* data_as() const noexcept {
        return reinterpret_cast<const T*>(data_);
    }

    /**
     * @brief Flush dirty memory-mapped pages back to physical disk.
     * @param offset Byte offset from start of mapped region.
     * @param length Number of bytes to flush (0 means until end of mapped file).
     * @param synchronous If true, blocks until disk cache buffers are committed.
     * @return Status indicating success or error.
     */
    Status flush(size_t offset = 0, size_t length = 0, bool synchronous = true);

    /**
     * @brief Dynamically resize the underlying file and remap into virtual memory.
     * @param new_size New file size in bytes (must be > 0).
     * @return Status indicating success or failure.
     */
    Status resize(size_t new_size);

    /**
     * @brief Give kernel paging advice for the specified memory region.
     * @param advice Optimization hint (Sequential, Random, WillNeed, etc.).
     * @param offset Byte offset within mapped region.
     * @param length Byte length (0 means entire file).
     * @return Status indicating success or failure.
     */
    Status advise(MMapAdvice advice, size_t offset = 0, size_t length = 0);

private:
    std::filesystem::path path_;
    MMapAccess access_{MMapAccess::ReadOnly};
    uint8_t* data_{nullptr};
    size_t size_{0};

#if defined(_WIN32)
    void* file_handle_{nullptr};    // HANDLE
    void* mapping_handle_{nullptr}; // HANDLE
#else
    int fd_{-1};
#endif

    Status map_internal();
    void unmap_internal() noexcept;
};

} // namespace vortex
