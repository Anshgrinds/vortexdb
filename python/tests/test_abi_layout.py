"""Offline ABI layout, struct-size, and exception-mapping verification for vortexdb-py."""

from __future__ import annotations

import ctypes
import sys
import unittest

from vortexdb import (
    DatabaseOptions,
    HybridQuery,
    IsolationLevel,
    Metric,
    RollupOptions,
    ScanEntry,
    StatusCode,
    VortexAbortedError,
    VortexAlreadyExistsError,
    VortexConflictError,
    VortexCorruptionError,
    VortexError,
    VortexIOError,
    VortexInvalidArgumentError,
    VortexNotFoundError,
    VortexNotSupportedError,
    VortexOutOfMemoryError,
    VortexTimeoutError,
)
from vortexdb._ffi import (
    VortexBytes,
    VortexDatapoint,
    VortexDbStats,
    VortexHybridHit,
    VortexHybridQuery,
    VortexHybridResult,
    VortexOptions,
    VortexRollupBucket,
    VortexRollupOptions,
    VortexRollupResult,
    VortexScanEntryView,
    VortexScanOptions,
    VortexTxnOptions,
    discover_library_candidates,
    to_byte_buffer,
)
from vortexdb.exceptions import exception_for_status


class TestCAbiLayout(unittest.TestCase):
    """Ensure every ctypes.Structure matches include/vortex/vortexdb.h byte-for-byte."""

    def test_64bit_struct_sizes_have_no_hidden_padding(self) -> None:
        if ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest("Expected sizes are defined for 64-bit LP64/LLP64 ABIs")

        self.assertEqual(ctypes.sizeof(VortexBytes), 16)
        self.assertEqual(ctypes.sizeof(VortexDatapoint), 16)
        self.assertEqual(ctypes.sizeof(VortexScanEntryView), 48)
        self.assertEqual(ctypes.sizeof(VortexRollupBucket), 112)
        self.assertEqual(ctypes.sizeof(VortexRollupResult), 16)
        self.assertEqual(ctypes.sizeof(VortexHybridHit), 72)
        self.assertEqual(ctypes.sizeof(VortexHybridResult), 32)
        self.assertEqual(ctypes.sizeof(VortexOptions), 128)
        self.assertEqual(ctypes.sizeof(VortexScanOptions), 40)
        self.assertEqual(ctypes.sizeof(VortexRollupOptions), 80)
        self.assertEqual(ctypes.sizeof(VortexTxnOptions), 24)
        self.assertEqual(ctypes.sizeof(VortexHybridQuery), 176)
        self.assertEqual(ctypes.sizeof(VortexDbStats), 168)

    def test_versioned_structs_begin_with_struct_size_at_offset_zero(self) -> None:
        for struct_cls in (
            VortexOptions,
            VortexScanOptions,
            VortexRollupOptions,
            VortexTxnOptions,
            VortexHybridQuery,
            VortexDbStats,
        ):
            self.assertEqual(struct_cls.struct_size.offset, 0, struct_cls.__name__)
            self.assertEqual(struct_cls.struct_size.size, 4, struct_cls.__name__)

    def test_status_code_exception_mapping(self) -> None:
        expected = [
            (StatusCode.NOT_FOUND, VortexNotFoundError),
            (StatusCode.ALREADY_EXISTS, VortexAlreadyExistsError),
            (StatusCode.INVALID_ARGUMENT, VortexInvalidArgumentError),
            (StatusCode.CORRUPTION, VortexCorruptionError),
            (StatusCode.IO, VortexIOError),
            (StatusCode.OUT_OF_MEMORY, VortexOutOfMemoryError),
            (StatusCode.NOT_SUPPORTED, VortexNotSupportedError),
            (StatusCode.CONFLICT, VortexConflictError),
            (StatusCode.ABORTED, VortexAbortedError),
            (StatusCode.TIMED_OUT, VortexTimeoutError),
            (StatusCode.INTERNAL, VortexError),
        ]
        for code, exc_cls in expected:
            exc = exception_for_status(code, "sample detail")
            self.assertIsInstance(exc, exc_cls)
            self.assertEqual(exc.status, code)
            self.assertIn("sample detail", str(exc))

    def test_byte_buffer_conversion_preserves_embedded_nuls(self) -> None:
        raw = b"\x00hello\x00world\xff\x00"
        buf, length = to_byte_buffer(raw)
        self.assertEqual(length, len(raw))
        self.assertEqual(bytes(buf), raw)

        s_buf, s_len = to_byte_buffer("telemetry-αβγ")
        self.assertEqual(bytes(s_buf[:s_len]).decode("utf-8"), "telemetry-αβγ")

        empty_buf, empty_len = to_byte_buffer(b"")
        self.assertEqual(empty_len, 0)
        self.assertEqual(len(empty_buf), 1)

    def test_scan_entry_float64_decoding(self) -> None:
        import struct

        val = 42.625
        entry = ScanEntry(
            series_id=7,
            timestamp=1000,
            sequence=1,
            value=struct.pack("<d", val),
            is_tombstone=False,
        )
        self.assertAlmostEqual(entry.as_float64(), val, places=12)

        bad_entry = ScanEntry(series_id=7, timestamp=1000, sequence=1, value=b"abc", is_tombstone=False)
        with self.assertRaises(ValueError):
            bad_entry.as_float64()

    def test_library_discovery_returns_deduplicated_candidates(self) -> None:
        candidates = discover_library_candidates()
        self.assertGreater(len(candidates), 0)
        self.assertEqual(len(candidates), len({str(p) for p in candidates}))
        if sys.platform.startswith("win"):
            self.assertTrue(any(p.name == "vortexdb_c.dll" for p in candidates))
        elif sys.platform == "darwin":
            self.assertTrue(any(p.name == "libvortexdb_c.dylib" for p in candidates))
        else:
            self.assertTrue(any(p.name == "libvortexdb_c.so" for p in candidates))

    def test_dataclass_defaults(self) -> None:
        opts = DatabaseOptions()
        self.assertTrue(opts.in_memory)
        self.assertFalse(opts.enable_vector_index)
        self.assertEqual(opts.vector_metric, Metric.L2)
        q = HybridQuery(query_vector=[1.0, 0.0], top_k=5)
        self.assertEqual(q.top_k, 5)
        self.assertEqual(IsolationLevel.SNAPSHOT, 1)
        self.assertEqual(RollupOptions().window_size, 1000)


if __name__ == "__main__":
    unittest.main()
