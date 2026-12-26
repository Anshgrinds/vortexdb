#include "vortex/wal.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace vortex {

// ============================================================================
// WalEntry Serialization & Deserialization
// ============================================================================

std::vector<uint8_t> WalEntry::serialize() const {
    const uint8_t raw_type = static_cast<uint8_t>(type);
    const uint32_t key_len = static_cast<uint32_t>(key.size());
    const uint64_t ts = timestamp;
    const uint32_t val_len = static_cast<uint32_t>(value.size());

    const size_t total_size =
        sizeof(uint8_t) + sizeof(uint32_t) + key_len + sizeof(uint64_t) + sizeof(uint32_t) + val_len;
    std::vector<uint8_t> buf(total_size);

    uint8_t* ptr = buf.data();

    // 0. Record Type (1B)
    *ptr++ = raw_type;

    // 1. Key Length (4B)
    std::memcpy(ptr, &key_len, sizeof(uint32_t));
    ptr += sizeof(uint32_t);

    // 2. Key Data (KeyLen B)
    if (key_len > 0) {
        std::memcpy(ptr, key.data(), key_len);
        ptr += key_len;
    }

    // 3. Timestamp (8B)
    std::memcpy(ptr, &ts, sizeof(uint64_t));
    ptr += sizeof(uint64_t);

    // 4. Value Length (4B)
    std::memcpy(ptr, &val_len, sizeof(uint32_t));
    ptr += sizeof(uint32_t);

    // 5. Value Data (ValLen B)
    if (val_len > 0) {
        std::memcpy(ptr, value.data(), val_len);
    }

    return buf;
}

Status WalEntry::deserialize(const void* data, size_t length, WalEntry& entry) {
    if (!data || length < (sizeof(uint8_t) + sizeof(uint32_t) + sizeof(uint64_t) + sizeof(uint32_t))) {
        return Status::Corruption("Payload too small for valid WalEntry");
    }

    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    const uint8_t* end = ptr + length;

    // 0. Record Type (1B)
    entry.type = static_cast<WalRecordType>(*ptr++);

    // 1. Key Length
    uint32_t key_len = 0;
    std::memcpy(&key_len, ptr, sizeof(uint32_t));
    ptr += sizeof(uint32_t);

    if (ptr + key_len + sizeof(uint64_t) + sizeof(uint32_t) > end) {
        return Status::Corruption("WalEntry key length overflows payload boundary");
    }

    // 2. Key Data
    entry.key.assign(reinterpret_cast<const char*>(ptr), key_len);
    ptr += key_len;

    // 3. Timestamp
    std::memcpy(&entry.timestamp, ptr, sizeof(uint64_t));
    ptr += sizeof(uint64_t);

    // 4. Value Length
    uint32_t val_len = 0;
    std::memcpy(&val_len, ptr, sizeof(uint32_t));
    ptr += sizeof(uint32_t);

    if (ptr + val_len > end) {
        return Status::Corruption("WalEntry value length overflows payload boundary");
    }

    // 5. Value Data
    entry.value.assign(reinterpret_cast<const char*>(ptr), val_len);

    return Status::OK();
}

// ============================================================================
// WalWriter Implementation
// ============================================================================

struct WalWriter::Impl {
#if defined(_WIN32)
    HANDLE handle{INVALID_HANDLE_VALUE};
#else
    int fd{-1};
#endif
    uint64_t logical_size{0};
    uint64_t physical_size{0};
    std::vector<uint8_t> buffer;
    size_t buffer_used{0};

    bool is_open() const noexcept {
#if defined(_WIN32)
        return handle != INVALID_HANDLE_VALUE;
#else
        return fd >= 0;
#endif
    }

    Status write_os(const void* data, size_t bytes) {
        if (bytes == 0) return Status::OK();

#if defined(_WIN32)
        const uint8_t* ptr = static_cast<const uint8_t*>(data);
        size_t remaining = bytes;
        while (remaining > 0) {
            DWORD to_write = static_cast<DWORD>(std::min<size_t>(remaining, 0xFFFFFFFFUL));
            DWORD written = 0;
            if (!WriteFile(handle, ptr, to_write, &written, NULL) || written == 0) {
                return Status::IOError("WriteFile failed with code " + std::to_string(GetLastError()));
            }
            ptr += written;
            remaining -= written;
            physical_size += written;
        }
        return Status::OK();
#else
        const uint8_t* ptr = static_cast<const uint8_t*>(data);
        size_t remaining = bytes;
        while (remaining > 0) {
            ssize_t written = ::write(fd, ptr, remaining);
            if (written < 0) {
                if (errno == EINTR) continue;
                return Status::IOError("write() failed: " + std::string(strerror(errno)));
            }
            ptr += written;
            remaining -= written;
            physical_size += written;
        }
        return Status::OK();
#endif
    }

    Status flush_buffer() {
        if (buffer_used == 0) return Status::OK();
        Status st = write_os(buffer.data(), buffer_used);
        buffer_used = 0;
        return st;
    }

    Status sync_os() {
        Status st = flush_buffer();
        if (!st.ok()) return st;

#if defined(_WIN32)
        if (handle != INVALID_HANDLE_VALUE) {
            if (!FlushFileBuffers(handle)) {
                return Status::IOError("FlushFileBuffers failed with code " + std::to_string(GetLastError()));
            }
        }
#else
        if (fd >= 0) {
#if defined(__APPLE__)
            if (::fcntl(fd, F_FULLFSYNC) < 0) {
                ::fsync(fd);
            }
#else
            if (::fdatasync(fd) < 0) {
                return Status::IOError("fdatasync() failed: " + std::string(strerror(errno)));
            }
#endif
        }
#endif
        return Status::OK();
    }
};

WalWriter::WalWriter() noexcept : impl_(std::make_unique<Impl>()) {}

WalWriter::~WalWriter() {
    close();
}

WalWriter::WalWriter(WalWriter&& other) noexcept
    : impl_(std::move(other.impl_)),
      path_(std::move(other.path_)),
      options_(other.options_),
      record_count_(other.record_count_) {
    other.record_count_ = 0;
}

WalWriter& WalWriter::operator=(WalWriter&& other) noexcept {
    if (this != &other) {
        close();
        impl_ = std::move(other.impl_);
        path_ = std::move(other.path_);
        options_ = other.options_;
        record_count_ = other.record_count_;
        other.record_count_ = 0;
    }
    return *this;
}

Status WalWriter::open(const std::filesystem::path& path, const WalWriterOptions& options) {
    std::lock_guard<std::mutex> lock(mutex_);
    close();

    path_ = path;
    options_ = options;
    record_count_ = 0;

    // Create parent directory if missing
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

#if defined(_WIN32)
    DWORD creation = options.append_existing ? OPEN_ALWAYS : CREATE_ALWAYS;
    HANDLE h = CreateFileW(
        path.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ,
        NULL,
        creation,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );

    if (h == INVALID_HANDLE_VALUE) {
        return Status::IOError("Failed to open WAL file: " + path.string() + " (Win32 Error " + std::to_string(GetLastError()) + ")");
    }

    LARGE_INTEGER cur_size{};
    if (!GetFileSizeEx(h, &cur_size)) {
        CloseHandle(h);
        return Status::IOError("Failed to query file size for: " + path.string());
    }

    // Move write pointer to end of file
    LARGE_INTEGER zero{};
    if (!SetFilePointerEx(h, zero, NULL, FILE_END)) {
        CloseHandle(h);
        return Status::IOError("Failed to seek to end of WAL file: " + path.string());
    }

    impl_->handle = h;
    impl_->logical_size = cur_size.QuadPart;
    impl_->physical_size = cur_size.QuadPart;
#else
    int flags = O_RDWR | O_CREAT;
    if (!options.append_existing) {
        flags |= O_TRUNC;
    }
    int fd = ::open(path.c_str(), flags, 0644);
    if (fd < 0) {
        return Status::IOError("Failed to open WAL file: " + path.string() + " (" + strerror(errno) + ")");
    }

    off_t cur_size = ::lseek(fd, 0, SEEK_END);
    if (cur_size < 0) {
        ::close(fd);
        return Status::IOError("Failed to seek to end of WAL file: " + path.string());
    }

    impl_->fd = fd;
    impl_->logical_size = static_cast<uint64_t>(cur_size);
    impl_->physical_size = static_cast<uint64_t>(cur_size);
#endif

    if (options.buffer_size > 0) {
        impl_->buffer.resize(options.buffer_size);
        impl_->buffer_used = 0;
    } else {
        impl_->buffer.clear();
        impl_->buffer_used = 0;
    }

    return Status::OK();
}

Status WalWriter::append(WalRecordType type, const void* data, size_t length, uint64_t* written_offset) {
    if (!impl_ || !impl_->is_open()) {
        return Status::IOError("WalWriter is not open");
    }

    if (length > 0xFFFFFFFFUL) {
        return Status::InvalidArgument("Record payload exceeds 4 GB limit");
    }

    std::lock_guard<std::mutex> lock(mutex_);

    // 1. Record starting file offset
    const uint64_t rec_offset = impl_->logical_size;
    if (written_offset) {
        *written_offset = rec_offset;
    }

    // 2. Compute CRC32-C over [RecordType (1B) | Payload (NB)]
    const uint8_t type_byte = static_cast<uint8_t>(type);
    uint32_t crc = CRC32C::calculate(&type_byte, 1);
    if (data && length > 0) {
        crc = CRC32C::calculate(data, length, crc);
    }

    // 3. Frame exact 9-byte header
    WalRecordHeader header;
    header.length = static_cast<uint32_t>(length);
    header.checksum = crc;
    header.type = type_byte;

    const size_t total_record_size = sizeof(WalRecordHeader) + length;

    // 4. Write through user-space buffer or direct OS write
    if (impl_->buffer.empty()) {
        // Direct write
        Status st = impl_->write_os(&header, sizeof(WalRecordHeader));
        if (!st.ok()) return st;
        if (data && length > 0) {
            st = impl_->write_os(data, length);
            if (!st.ok()) return st;
        }
    } else {
        // Buffered write
        if (impl_->buffer_used + total_record_size <= impl_->buffer.size()) {
            std::memcpy(impl_->buffer.data() + impl_->buffer_used, &header, sizeof(WalRecordHeader));
            impl_->buffer_used += sizeof(WalRecordHeader);
            if (data && length > 0) {
                std::memcpy(impl_->buffer.data() + impl_->buffer_used, data, length);
                impl_->buffer_used += length;
            }
        } else {
            // Buffer does not fit: flush existing buffer first
            Status st = impl_->flush_buffer();
            if (!st.ok()) return st;

            if (total_record_size >= impl_->buffer.size()) {
                // Large record: write directly to OS to avoid excessive buffer resizing
                st = impl_->write_os(&header, sizeof(WalRecordHeader));
                if (!st.ok()) return st;
                if (data && length > 0) {
                    st = impl_->write_os(data, length);
                    if (!st.ok()) return st;
                }
            } else {
                std::memcpy(impl_->buffer.data() + impl_->buffer_used, &header, sizeof(WalRecordHeader));
                impl_->buffer_used += sizeof(WalRecordHeader);
                if (data && length > 0) {
                    std::memcpy(impl_->buffer.data() + impl_->buffer_used, data, length);
                    impl_->buffer_used += length;
                }
            }
        }
    }

    impl_->logical_size += total_record_size;
    ++record_count_;

    if (options_.sync_on_write) {
        return impl_->sync_os();
    }

    return Status::OK();
}

Status WalWriter::append_entry(const WalEntry& entry, uint64_t* written_offset) {
    std::vector<uint8_t> payload = entry.serialize();
    return append(entry.type, payload.data(), payload.size(), written_offset);
}

Status WalWriter::append_put(std::string_view key, std::string_view value, Timestamp ts, uint64_t* written_offset) {
    WalEntry entry;
    entry.type = WalRecordType::Put;
    entry.key = std::string(key);
    entry.value = std::string(value);
    entry.timestamp = ts;
    return append_entry(entry, written_offset);
}

Status WalWriter::append_delete(std::string_view key, Timestamp ts, uint64_t* written_offset) {
    WalEntry entry;
    entry.type = WalRecordType::Delete;
    entry.key = std::string(key);
    entry.value.clear();
    entry.timestamp = ts;
    return append_entry(entry, written_offset);
}

Status WalWriter::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!impl_ || !impl_->is_open()) return Status::OK();
    return impl_->flush_buffer();
}

Status WalWriter::sync() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!impl_ || !impl_->is_open()) return Status::OK();
    return impl_->sync_os();
}

void WalWriter::close() noexcept {
    if (!impl_ || !impl_->is_open()) return;

    impl_->sync_os();

#if defined(_WIN32)
    if (impl_->handle != INVALID_HANDLE_VALUE) {
        CloseHandle(impl_->handle);
        impl_->handle = INVALID_HANDLE_VALUE;
    }
#else
    if (impl_->fd >= 0) {
        ::close(impl_->fd);
        impl_->fd = -1;
    }
#endif
    impl_->logical_size = 0;
    impl_->physical_size = 0;
    impl_->buffer_used = 0;
}

bool WalWriter::is_open() const noexcept {
    return impl_ && impl_->is_open();
}

uint64_t WalWriter::file_size() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return impl_ ? impl_->logical_size : 0;
}

// ============================================================================
// WalReader & Crash-Recovery Scanner Implementation
// ============================================================================

struct WalReader::Impl {
#if defined(_WIN32)
    HANDLE handle{INVALID_HANDLE_VALUE};
#else
    int fd{-1};
#endif
    uint64_t file_size{0};
    uint64_t current_offset{0};

    bool is_open() const noexcept {
#if defined(_WIN32)
        return handle != INVALID_HANDLE_VALUE;
#else
        return fd >= 0;
#endif
    }

    Status read_exact(void* dest, size_t bytes, size_t* bytes_read_out = nullptr) {
        if (bytes_read_out) *bytes_read_out = 0;
        if (bytes == 0) return Status::OK();

#if defined(_WIN32)
        uint8_t* ptr = static_cast<uint8_t*>(dest);
        size_t total_read = 0;
        while (total_read < bytes) {
            DWORD to_read = static_cast<DWORD>(std::min<size_t>(bytes - total_read, 0xFFFFFFFFUL));
            DWORD read_now = 0;
            if (!ReadFile(handle, ptr + total_read, to_read, &read_now, NULL)) {
                return Status::IOError("ReadFile failed with code " + std::to_string(GetLastError()));
            }
            if (read_now == 0) {
                // End of file reached
                break;
            }
            total_read += read_now;
        }
        if (bytes_read_out) *bytes_read_out = total_read;
        return Status::OK();
#else
        uint8_t* ptr = static_cast<uint8_t*>(dest);
        size_t total_read = 0;
        while (total_read < bytes) {
            ssize_t read_now = ::read(fd, ptr + total_read, bytes - total_read);
            if (read_now < 0) {
                if (errno == EINTR) continue;
                return Status::IOError("read() failed: " + std::string(strerror(errno)));
            }
            if (read_now == 0) {
                break;
            }
            total_read += read_now;
        }
        if (bytes_read_out) *bytes_read_out = total_read;
        return Status::OK();
#endif
    }

    Status seek(uint64_t offset) {
#if defined(_WIN32)
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(offset);
        if (!SetFilePointerEx(handle, li, NULL, FILE_BEGIN)) {
            return Status::IOError("SetFilePointerEx failed with code " + std::to_string(GetLastError()));
        }
#else
        if (::lseek(fd, static_cast<off_t>(offset), SEEK_SET) < 0) {
            return Status::IOError("lseek() failed: " + std::string(strerror(errno)));
        }
#endif
        current_offset = offset;
        return Status::OK();
    }

    Status truncate_at(uint64_t target_offset) {
        Status st = seek(target_offset);
        if (!st.ok()) return st;

#if defined(_WIN32)
        if (!SetEndOfFile(handle)) {
            return Status::IOError("SetEndOfFile failed with code " + std::to_string(GetLastError()));
        }
        FlushFileBuffers(handle);
#else
        if (::ftruncate(fd, static_cast<off_t>(target_offset)) < 0) {
            return Status::IOError("ftruncate() failed: " + std::string(strerror(errno)));
        }
        ::fsync(fd);
#endif
        file_size = target_offset;
        current_offset = target_offset;
        return Status::OK();
    }
};

WalReader::WalReader() noexcept : impl_(std::make_unique<Impl>()) {}

WalReader::~WalReader() {
    close();
}

WalReader::WalReader(WalReader&& other) noexcept = default;
WalReader& WalReader::operator=(WalReader&& other) noexcept = default;

Status WalReader::open(const std::filesystem::path& path, const WalReaderOptions& options) {
    close();
    path_ = path;
    options_ = options;

    if (!std::filesystem::exists(path)) {
        return Status::NotFound("WAL file does not exist: " + path.string());
    }

#if defined(_WIN32)
    // Open with ReadWrite access so truncation/recovery can be performed if requested
    DWORD access = (options.recovery_mode == WalRecoveryMode::TruncateCorrupted)
        ? (GENERIC_READ | GENERIC_WRITE)
        : GENERIC_READ;

    HANDLE h = CreateFileW(
        path.c_str(),
        access,
        FILE_SHARE_READ,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );

    if (h == INVALID_HANDLE_VALUE) {
        return Status::IOError("Failed to open WAL file for reading: " + path.string() + " (Win32 " + std::to_string(GetLastError()) + ")");
    }

    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(h, &fsize)) {
        CloseHandle(h);
        return Status::IOError("Failed to query file size for: " + path.string());
    }

    impl_->handle = h;
    impl_->file_size = static_cast<uint64_t>(fsize.QuadPart);
    impl_->current_offset = 0;
#else
    int flags = (options.recovery_mode == WalRecoveryMode::TruncateCorrupted) ? O_RDWR : O_RDONLY;
    int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        return Status::IOError("Failed to open WAL file for reading: " + path.string() + " (" + strerror(errno) + ")");
    }

    off_t fsize = ::lseek(fd, 0, SEEK_END);
    ::lseek(fd, 0, SEEK_SET);

    impl_->fd = fd;
    impl_->file_size = static_cast<uint64_t>(fsize);
    impl_->current_offset = 0;
#endif

    return Status::OK();
}

Status WalReader::next_record(WalRecord& record) {
    if (!impl_ || !impl_->is_open()) {
        return Status::IOError("WalReader is not open");
    }

    while (impl_->current_offset < impl_->file_size) {
        const uint64_t rec_start = impl_->current_offset;
        const uint64_t remaining_in_file = impl_->file_size - rec_start;

        // 1. Check for torn header
        if (remaining_in_file < sizeof(WalRecordHeader)) {
            // Partial header at EOF (crash during header write)
            if (options_.recovery_mode == WalRecoveryMode::TruncateCorrupted) {
                Status tr_st = impl_->truncate_at(rec_start);
                if (!tr_st.ok()) return tr_st;
                return Status(StatusCode::EndOfIteration, "Truncated torn header at end of log");
            } else if (options_.recovery_mode == WalRecoveryMode::SkipCorrupted) {
                impl_->current_offset = impl_->file_size;
                return Status(StatusCode::EndOfIteration, "Skipped torn header at end of log");
            }
            return Status::Corruption("Torn WAL record header at offset " + std::to_string(rec_start) + " (" + std::to_string(remaining_in_file) + " bytes remaining)");
        }

        // 2. Read 9-byte header
        WalRecordHeader header;
        size_t bytes_read = 0;
        Status st = impl_->read_exact(&header, sizeof(WalRecordHeader), &bytes_read);
        if (!st.ok()) return st;

        if (bytes_read < sizeof(WalRecordHeader)) {
            // Premature EOF during header read
            if (options_.recovery_mode == WalRecoveryMode::TruncateCorrupted) {
                Status tr_st = impl_->truncate_at(rec_start);
                if (!tr_st.ok()) return tr_st;
                return Status(StatusCode::EndOfIteration, "Truncated incomplete header");
            }
            return Status::Corruption("Premature EOF while reading record header at offset " + std::to_string(rec_start));
        }

        // 3. Validate length boundary sanity
        if (header.length > options_.max_record_size) {
            if (options_.recovery_mode == WalRecoveryMode::TruncateCorrupted) {
                Status tr_st = impl_->truncate_at(rec_start);
                if (!tr_st.ok()) return tr_st;
                return Status(StatusCode::EndOfIteration, "Truncated corrupt record with oversized length header");
            } else if (options_.recovery_mode == WalRecoveryMode::SkipCorrupted) {
                impl_->seek(rec_start + 1);
                continue;
            }
            return Status::Corruption("Record length " + std::to_string(header.length) + " exceeds maximum allowed limit " + std::to_string(options_.max_record_size));
        }

        // 4. Check for torn payload
        if (rec_start + sizeof(WalRecordHeader) + header.length > impl_->file_size) {
            // Premature EOF during payload write (crash during payload write)
            if (options_.recovery_mode == WalRecoveryMode::TruncateCorrupted) {
                Status tr_st = impl_->truncate_at(rec_start);
                if (!tr_st.ok()) return tr_st;
                return Status(StatusCode::EndOfIteration, "Truncated torn payload at end of log");
            } else if (options_.recovery_mode == WalRecoveryMode::SkipCorrupted) {
                impl_->current_offset = impl_->file_size;
                return Status(StatusCode::EndOfIteration, "Skipped torn payload at end of log");
            }
            return Status::Corruption("Torn payload: expected " + std::to_string(header.length) + " bytes but only " + std::to_string(impl_->file_size - (rec_start + sizeof(WalRecordHeader))) + " remain");
        }

        // 5. Read Payload
        std::vector<uint8_t> payload_bytes(header.length);
        if (header.length > 0) {
            st = impl_->read_exact(payload_bytes.data(), header.length, &bytes_read);
            if (!st.ok()) return st;

            if (bytes_read < header.length) {
                if (options_.recovery_mode == WalRecoveryMode::TruncateCorrupted) {
                    Status tr_st = impl_->truncate_at(rec_start);
                    if (!tr_st.ok()) return tr_st;
                    return Status(StatusCode::EndOfIteration, "Truncated incomplete payload");
                }
                return Status::Corruption("Failed to read full payload at offset " + std::to_string(rec_start));
            }
        }

        // 6. Verify CRC32-C Checksum
        if (options_.verify_checksums) {
            const uint8_t type_byte = header.type;
            uint32_t expected_crc = CRC32C::calculate(&type_byte, 1);
            if (header.length > 0) {
                expected_crc = CRC32C::calculate(payload_bytes.data(), header.length, expected_crc);
            }

            if (expected_crc != header.checksum) {
                if (options_.recovery_mode == WalRecoveryMode::TruncateCorrupted) {
                    Status tr_st = impl_->truncate_at(rec_start);
                    if (!tr_st.ok()) return tr_st;
                    return Status(StatusCode::EndOfIteration, "Truncated record with CRC32-C checksum mismatch");
                } else if (options_.recovery_mode == WalRecoveryMode::SkipCorrupted) {
                    impl_->seek(rec_start + 1);
                    continue;
                }
                return Status::Corruption("CRC32-C mismatch at offset " + std::to_string(rec_start) + ": expected 0x" + std::to_string(expected_crc) + ", got 0x" + std::to_string(header.checksum));
            }
        }

        // Valid Record verified!
        record.type = static_cast<WalRecordType>(header.type);
        record.payload = std::move(payload_bytes);
        record.log_offset = rec_start;
        record.next_offset = rec_start + sizeof(WalRecordHeader) + header.length;
        record.checksum = header.checksum;

        impl_->current_offset = record.next_offset;
        return Status::OK();
    }

    return Status(StatusCode::EndOfIteration, "Clean EOF reached");
}

Status WalReader::read_all(std::vector<WalRecord>& records, WalRecoveryReport* report) {
    records.clear();

    if (report) {
        report->valid_records_read = 0;
        report->corrupted_records_found = 0;
        report->last_valid_offset = 0;
        report->original_file_size = impl_ ? impl_->file_size : 0;
        report->recovered_file_size = impl_ ? impl_->file_size : 0;
        report->truncated = false;
        report->corruption_reason.clear();
    }

    WalRecord rec;
    while (true) {
        Status st = next_record(rec);
        if (st.code() == StatusCode::EndOfIteration) {
            if (report) {
                report->last_valid_offset = impl_->current_offset;
                report->recovered_file_size = impl_->file_size;
                if (report->original_file_size > report->recovered_file_size) {
                    report->truncated = true;
                    report->corrupted_records_found++;
                    report->corruption_reason = std::string(st.message());
                }
            }
            break;
        }

        if (!st.ok()) {
            if (report) {
                report->corrupted_records_found++;
                report->corruption_reason = st.to_string();
            }
            return st;
        }

        records.push_back(std::move(rec));
        if (report) {
            report->valid_records_read++;
            report->last_valid_offset = records.back().next_offset;
        }
    }

    return Status::OK();
}

Status WalReader::recover_and_repair(const std::filesystem::path& path,
                                    const WalReaderOptions& options,
                                    WalRecoveryReport& report) {
    WalReaderOptions repair_opts = options;
    repair_opts.recovery_mode = WalRecoveryMode::TruncateCorrupted;

    WalReader reader;
    Status st = reader.open(path, repair_opts);
    if (!st.ok()) return st;

    std::vector<WalRecord> records;
    st = reader.read_all(records, &report);
    reader.close();

    return st;
}

void WalReader::close() noexcept {
    if (!impl_ || !impl_->is_open()) return;

#if defined(_WIN32)
    if (impl_->handle != INVALID_HANDLE_VALUE) {
        CloseHandle(impl_->handle);
        impl_->handle = INVALID_HANDLE_VALUE;
    }
#else
    if (impl_->fd >= 0) {
        ::close(impl_->fd);
        impl_->fd = -1;
    }
#endif
    impl_->file_size = 0;
    impl_->current_offset = 0;
}

bool WalReader::is_open() const noexcept {
    return impl_ && impl_->is_open();
}

uint64_t WalReader::current_offset() const noexcept {
    return impl_ ? impl_->current_offset : 0;
}

} // namespace vortex
