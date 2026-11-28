#include "vortex/mmap.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#endif

namespace vortex {

MMapFile::MMapFile() noexcept
#if defined(_WIN32)
    : file_handle_(INVALID_HANDLE_VALUE), mapping_handle_(nullptr)
#else
    : fd_(-1)
#endif
{
}

MMapFile::~MMapFile() {
    close();
}

MMapFile::MMapFile(MMapFile&& other) noexcept
    : path_(std::move(other.path_)),
      access_(other.access_),
      data_(other.data_),
      size_(other.size_)
#if defined(_WIN32)
    , file_handle_(other.file_handle_),
      mapping_handle_(other.mapping_handle_)
#else
    , fd_(other.fd_)
#endif
{
    other.data_ = nullptr;
    other.size_ = 0;
#if defined(_WIN32)
    other.file_handle_ = INVALID_HANDLE_VALUE;
    other.mapping_handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
}

MMapFile& MMapFile::operator=(MMapFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        access_ = other.access_;
        data_ = other.data_;
        size_ = other.size_;
#if defined(_WIN32)
        file_handle_ = other.file_handle_;
        mapping_handle_ = other.mapping_handle_;
        other.file_handle_ = INVALID_HANDLE_VALUE;
        other.mapping_handle_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

#if defined(_WIN32)

Status MMapFile::open(const std::filesystem::path& path, MMapAccess access, size_t initial_size) {
    close();
    path_ = path;
    access_ = access;

    DWORD desired_access = 0;
    DWORD share_mode = 0;
    DWORD creation_disp = 0;

    switch (access) {
        case MMapAccess::ReadOnly:
            desired_access = GENERIC_READ;
            share_mode = FILE_SHARE_READ | FILE_SHARE_WRITE;
            creation_disp = OPEN_EXISTING;
            break;
        case MMapAccess::ReadWrite:
            desired_access = GENERIC_READ | GENERIC_WRITE;
            share_mode = FILE_SHARE_READ;
            creation_disp = OPEN_ALWAYS;
            break;
        case MMapAccess::CreateOrTruncate:
            desired_access = GENERIC_READ | GENERIC_WRITE;
            share_mode = FILE_SHARE_READ;
            creation_disp = CREATE_ALWAYS;
            break;
    }

    HANDLE hFile = CreateFileW(
        path_.c_str(),
        desired_access,
        share_mode,
        NULL,
        creation_disp,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );

    if (hFile == INVALID_HANDLE_VALUE) {
        DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            return Status::NotFound("File not found: " + path_.string());
        }
        return Status::IOError("CreateFile failed (error " + std::to_string(err) + "): " + path_.string());
    }

    file_handle_ = hFile;

    LARGE_INTEGER file_size;
    if (!GetFileSizeEx(hFile, &file_size)) {
        DWORD err = GetLastError();
        CloseHandle(hFile);
        file_handle_ = INVALID_HANDLE_VALUE;
        return Status::IOError("GetFileSizeEx failed (error " + std::to_string(err) + ")");
    }

    if (access == MMapAccess::CreateOrTruncate ||
        (access == MMapAccess::ReadWrite && initial_size > 0 && static_cast<size_t>(file_size.QuadPart) < initial_size)) {
        if (initial_size == 0) {
            CloseHandle(hFile);
            file_handle_ = INVALID_HANDLE_VALUE;
            return Status::InvalidArgument("initial_size must be > 0 when creating or truncating file: " + path_.string());
        }
        LARGE_INTEGER li;
        li.QuadPart = static_cast<LONGLONG>(initial_size);
        if (!SetFilePointerEx(hFile, li, NULL, FILE_BEGIN) || !SetEndOfFile(hFile)) {
            DWORD err = GetLastError();
            CloseHandle(hFile);
            file_handle_ = INVALID_HANDLE_VALUE;
            return Status::IOError("Failed to set file size to " + std::to_string(initial_size) + " (error " + std::to_string(err) + ")");
        }
        size_ = initial_size;
    } else {
        size_ = static_cast<size_t>(file_size.QuadPart);
    }

    if (size_ == 0) {
        CloseHandle(hFile);
        file_handle_ = INVALID_HANDLE_VALUE;
        return Status::InvalidArgument("Cannot memory-map an empty (0-byte) file: " + path_.string());
    }

    return map_internal();
}

Status MMapFile::map_internal() {
    DWORD flProtect = (access_ == MMapAccess::ReadOnly) ? PAGE_READONLY : PAGE_READWRITE;
    ULARGE_INTEGER uli;
    uli.QuadPart = size_;

    HANDLE hMap = CreateFileMappingW(
        file_handle_,
        NULL,
        flProtect,
        uli.HighPart,
        uli.LowPart,
        NULL
    );

    if (!hMap) {
        DWORD err = GetLastError();
        return Status::IOError("CreateFileMapping failed (error " + std::to_string(err) + "): " + path_.string());
    }
    mapping_handle_ = hMap;

    DWORD dwDesiredAccess = (access_ == MMapAccess::ReadOnly) ? FILE_MAP_READ : FILE_MAP_ALL_ACCESS;
    void* ptr = MapViewOfFile(
        hMap,
        dwDesiredAccess,
        0,
        0,
        size_
    );

    if (!ptr) {
        DWORD err = GetLastError();
        CloseHandle(mapping_handle_);
        mapping_handle_ = nullptr;
        return Status::IOError("MapViewOfFile failed (error " + std::to_string(err) + "): " + path_.string());
    }

    data_ = static_cast<uint8_t*>(ptr);
    return Status::OK();
}

void MMapFile::unmap_internal() noexcept {
    if (data_) {
        UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(mapping_handle_);
        mapping_handle_ = nullptr;
    }
}

void MMapFile::close() noexcept {
    unmap_internal();
    if (file_handle_ != INVALID_HANDLE_VALUE && file_handle_ != nullptr) {
        CloseHandle(file_handle_);
        file_handle_ = INVALID_HANDLE_VALUE;
    }
    size_ = 0;
    path_.clear();
}

Status MMapFile::flush(size_t offset, size_t length, bool synchronous) {
    if (!is_open()) {
        return Status::IOError("MMapFile is not open");
    }
    if (offset >= size_) {
        return Status::InvalidArgument("Flush offset " + std::to_string(offset) + " exceeds mapped size " + std::to_string(size_));
    }
    size_t bytes_to_flush = length;
    if (bytes_to_flush == 0 || offset + bytes_to_flush > size_) {
        bytes_to_flush = size_ - offset;
    }

    if (!FlushViewOfFile(data_ + offset, bytes_to_flush)) {
        DWORD err = GetLastError();
        return Status::IOError("FlushViewOfFile failed (error " + std::to_string(err) + ")");
    }
    if (synchronous && file_handle_ != INVALID_HANDLE_VALUE) {
        if (!FlushFileBuffers(file_handle_)) {
            DWORD err = GetLastError();
            return Status::IOError("FlushFileBuffers failed (error " + std::to_string(err) + ")");
        }
    }
    return Status::OK();
}

Status MMapFile::resize(size_t new_size) {
    if (!is_open()) {
        return Status::IOError("Cannot resize unopened MMapFile");
    }
    if (access_ == MMapAccess::ReadOnly) {
        return Status::InvalidArgument("Cannot resize a read-only memory-mapped file");
    }
    if (new_size == 0) {
        return Status::InvalidArgument("Cannot resize memory-mapped file to 0 bytes");
    }
    if (new_size == size_) {
        return Status::OK();
    }

    // Flush pending changes before unmapping
    Status flush_status = flush(0, 0, true);
    if (!flush_status.ok()) {
        return flush_status;
    }

    unmap_internal();

    LARGE_INTEGER li;
    li.QuadPart = static_cast<LONGLONG>(new_size);
    if (!SetFilePointerEx(file_handle_, li, NULL, FILE_BEGIN) || !SetEndOfFile(file_handle_)) {
        DWORD err = GetLastError();
        // Attempt recovery mapping
        map_internal();
        return Status::IOError("Failed to resize file to " + std::to_string(new_size) + " bytes (error " + std::to_string(err) + ")");
    }

    size_ = new_size;
    return map_internal();
}

Status MMapFile::advise(MMapAdvice advice, size_t offset, size_t length) {
    if (!is_open()) {
        return Status::IOError("MMapFile is not open");
    }
    if (offset >= size_) {
        return Status::InvalidArgument("Offset exceeds mapped file size");
    }
    (void)advice;
    (void)length;
    // On Windows, the OS paging system manages working sets automatically;
    // PrefetchVirtualMemory is supported on modern versions, but returning OK
    // ensures broad compatibility without requiring specific SDK headers.
    return Status::OK();
}

#else // POSIX (Linux / macOS)

Status MMapFile::open(const std::filesystem::path& path, MMapAccess access, size_t initial_size) {
    close();
    path_ = path;
    access_ = access;

    int flags = 0;
    mode_t mode = 0644;
    switch (access) {
        case MMapAccess::ReadOnly:
            flags = O_RDONLY;
            break;
        case MMapAccess::ReadWrite:
            flags = O_RDWR | O_CREAT;
            break;
        case MMapAccess::CreateOrTruncate:
            flags = O_RDWR | O_CREAT | O_TRUNC;
            break;
    }

    fd_ = ::open(path_.c_str(), flags, mode);
    if (fd_ < 0) {
        int err = errno;
        if (err == ENOENT) {
            return Status::NotFound("File not found: " + path_.string());
        }
        return Status::IOError("open failed: " + std::string(strerror(err)));
    }

    struct stat st;
    if (::fstat(fd_, &st) != 0) {
        int err = errno;
        ::close(fd_);
        fd_ = -1;
        return Status::IOError("fstat failed: " + std::string(strerror(err)));
    }

    if (access == MMapAccess::CreateOrTruncate ||
        (access == MMapAccess::ReadWrite && initial_size > 0 && static_cast<size_t>(st.st_size) < initial_size)) {
        if (initial_size == 0) {
            ::close(fd_);
            fd_ = -1;
            return Status::InvalidArgument("initial_size must be > 0 when creating or truncating: " + path_.string());
        }
        if (::ftruncate(fd_, static_cast<off_t>(initial_size)) != 0) {
            int err = errno;
            ::close(fd_);
            fd_ = -1;
            return Status::IOError("ftruncate failed: " + std::string(strerror(err)));
        }
        size_ = initial_size;
    } else {
        size_ = static_cast<size_t>(st.st_size);
    }

    if (size_ == 0) {
        ::close(fd_);
        fd_ = -1;
        return Status::InvalidArgument("Cannot memory-map an empty (0-byte) file: " + path_.string());
    }

    return map_internal();
}

Status MMapFile::map_internal() {
    int prot = (access_ == MMapAccess::ReadOnly) ? PROT_READ : (PROT_READ | PROT_WRITE);
    void* ptr = ::mmap(nullptr, size_, prot, MAP_SHARED, fd_, 0);
    if (ptr == MAP_FAILED) {
        int err = errno;
        return Status::IOError("mmap failed: " + std::string(strerror(err)));
    }
    data_ = static_cast<uint8_t*>(ptr);
    return Status::OK();
}

void MMapFile::unmap_internal() noexcept {
    if (data_ && size_ > 0) {
        ::munmap(data_, size_);
        data_ = nullptr;
    }
}

void MMapFile::close() noexcept {
    unmap_internal();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    size_ = 0;
    path_.clear();
}

Status MMapFile::flush(size_t offset, size_t length, bool synchronous) {
    if (!is_open()) {
        return Status::IOError("MMapFile is not open");
    }
    if (offset >= size_) {
        return Status::InvalidArgument("Flush offset " + std::to_string(offset) + " exceeds mapped size " + std::to_string(size_));
    }
    size_t bytes_to_flush = length;
    if (bytes_to_flush == 0 || offset + bytes_to_flush > size_) {
        bytes_to_flush = size_ - offset;
    }

    int flags = synchronous ? MS_SYNC : MS_ASYNC;
    if (::msync(data_ + offset, bytes_to_flush, flags) != 0) {
        return Status::IOError("msync failed: " + std::string(strerror(errno)));
    }
    return Status::OK();
}

Status MMapFile::resize(size_t new_size) {
    if (!is_open()) {
        return Status::IOError("Cannot resize unopened MMapFile");
    }
    if (access_ == MMapAccess::ReadOnly) {
        return Status::InvalidArgument("Cannot resize a read-only memory-mapped file");
    }
    if (new_size == 0) {
        return Status::InvalidArgument("Cannot resize memory-mapped file to 0 bytes");
    }
    if (new_size == size_) {
        return Status::OK();
    }

    Status flush_status = flush(0, 0, true);
    if (!flush_status.ok()) {
        return flush_status;
    }

    unmap_internal();

    if (::ftruncate(fd_, static_cast<off_t>(new_size)) != 0) {
        int err = errno;
        map_internal();
        return Status::IOError("ftruncate failed: " + std::string(strerror(err)));
    }

    size_ = new_size;
    return map_internal();
}

Status MMapFile::advise(MMapAdvice advice, size_t offset, size_t length) {
    if (!is_open()) {
        return Status::IOError("MMapFile is not open");
    }
    if (offset >= size_) {
        return Status::InvalidArgument("Offset exceeds mapped file size");
    }
    size_t len = (length == 0 || offset + length > size_) ? (size_ - offset) : length;

    int posix_advice = POSIX_MADV_NORMAL;
    switch (advice) {
        case MMapAdvice::Normal: posix_advice = POSIX_MADV_NORMAL; break;
        case MMapAdvice::Sequential: posix_advice = POSIX_MADV_SEQUENTIAL; break;
        case MMapAdvice::Random: posix_advice = POSIX_MADV_RANDOM; break;
        case MMapAdvice::WillNeed: posix_advice = POSIX_MADV_WILLNEED; break;
        case MMapAdvice::DontNeed: posix_advice = POSIX_MADV_DONTNEED; break;
    }

    if (::posix_madvise(data_ + offset, len, posix_advice) != 0) {
        return Status::IOError("posix_madvise failed: " + std::string(strerror(errno)));
    }
    return Status::OK();
}

#endif

} // namespace vortex
