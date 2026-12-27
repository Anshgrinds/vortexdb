"""Typed exception hierarchy mapped 1:1 from VortexDB C ABI status codes."""

from __future__ import annotations

from enum import IntEnum


class StatusCode(IntEnum):
    """Fixed-width C ABI status codes from ``vortexdb.h``."""

    OK = 0
    NOT_FOUND = 1
    ALREADY_EXISTS = 2
    INVALID_ARGUMENT = 3
    CORRUPTION = 4
    IO = 5
    OUT_OF_MEMORY = 6
    END_OF_ITERATION = 7
    NOT_SUPPORTED = 8
    CONFLICT = 9
    ABORTED = 10
    TIMED_OUT = 11
    INTERNAL = 255


class VortexError(Exception):
    """Base exception for all VortexDB errors raised across the C-FFI boundary."""

    def __init__(self, status: int, message: str = "") -> None:
        try:
            self.status: int = StatusCode(status)
            status_name = self.status.name
        except ValueError:
            self.status = int(status)
            status_name = f"STATUS_{status}"
        self.detail = message.strip()
        full_msg = f"[{status_name}] {self.detail}" if self.detail else f"[{status_name}]"
        super().__init__(full_msg)


class VortexNotFoundError(VortexError, KeyError):
    """Raised when a requested key, series point, or vector ID does not exist."""


class VortexAlreadyExistsError(VortexError):
    """Raised when creating a resource that already exists."""


class VortexInvalidArgumentError(VortexError, ValueError):
    """Raised on invalid parameters, mismatched dimensions, or ABI struct size errors."""


class VortexCorruptionError(VortexError):
    """Raised on CRC32-C checksum mismatch or corrupted WAL/SSTable/vector payload."""


class VortexIOError(VortexError, OSError):
    """Raised on underlying filesystem or OS memory-mapping I/O failures."""


class VortexOutOfMemoryError(VortexError, MemoryError):
    """Raised when the native allocator fails to allocate memory."""


class VortexNotSupportedError(VortexError, NotImplementedError):
    """Raised when invoking an unsupported operation or disabled subsystem."""


class VortexConflictError(VortexError):
    """Raised on MVCC First-Committer-Wins, SSI write-skew, or lock conflicts."""


class VortexAbortedError(VortexError):
    """Raised when a transaction or operation is aborted (e.g., deadlock victim)."""


class VortexTimeoutError(VortexError, TimeoutError):
    """Raised when acquiring a pessimistic lock times out."""


class VortexLibraryNotFoundError(RuntimeError):
    """Raised when the native ``vortexdb_c`` shared library cannot be located."""


_STATUS_TO_EXCEPTION: dict[int, type[VortexError]] = {
    StatusCode.NOT_FOUND: VortexNotFoundError,
    StatusCode.ALREADY_EXISTS: VortexAlreadyExistsError,
    StatusCode.INVALID_ARGUMENT: VortexInvalidArgumentError,
    StatusCode.CORRUPTION: VortexCorruptionError,
    StatusCode.IO: VortexIOError,
    StatusCode.OUT_OF_MEMORY: VortexOutOfMemoryError,
    StatusCode.NOT_SUPPORTED: VortexNotSupportedError,
    StatusCode.CONFLICT: VortexConflictError,
    StatusCode.ABORTED: VortexAbortedError,
    StatusCode.TIMED_OUT: VortexTimeoutError,
}


def exception_for_status(status: int, message: str = "") -> VortexError:
    """Construct the most specific ``VortexError`` subclass for a C status code."""
    exc_cls = _STATUS_TO_EXCEPTION.get(int(status), VortexError)
    return exc_cls(status, message)
