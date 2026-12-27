# VortexDB C11 ABI & C++20 Embedded API Reference

> **Headers:** `include/vortex/vortexdb.h` (Pure C11 ABI) · `include/vortex/client.hpp` (C++20 Fluent Facade) · `include/vortex/vortex.hpp` (Umbrella Header)

This manual documents both the **zero-exception C11 Application Binary Interface** (designed for pure C and foreign language FFI) and the **modern C++20 Fluent Builder API** (with monadic `Result<T>` error handling and zero-copy spans).

---

## Part I: Pure C11 ABI (`#include "vortexdb.h"`)

### ABI Stability Guarantees

1. **Fixed-width enums:** Every enum uses an explicit fixed-width typedef (`int32_t`, `uint32_t`, or `uint8_t`).
2. **Versioned structs:** Every extensible struct (`vortex_options_t`, `vortex_scan_options_t`, `vortex_rollup_options_t`, `vortex_txn_options_t`, `vortex_hybrid_query_t`, `vortex_db_stats_t`) begins with `uint32_t struct_size` and **must** be initialized via its `vortex_*_default()` constructor (or set `struct_size = sizeof(...)` for output structs like `vortex_db_stats_t`).
3. **Zero C++ exceptions across FFI:** Every function catches internal errors, returns a `vortex_status_t` code (`VORTEX_OK == 0`), and stores diagnostic text in thread-local `vortex_last_error_message()`.
4. **Explicit ownership & deallocation:** Every heap object returned by VortexDB has a paired destructor/free function:

| Resource / Handle | Acquisition Function | Required Cleanup Function |
| :--- | :--- | :--- |
| `vortex_db_t*` | `vortex_open()` | `vortex_close()` |
| `vortex_bytes_t` | `vortex_get()`, `vortex_txn_get()`, `vortex_snapshot_get()` | `vortex_bytes_free()` |
| `char*` | `vortex_hybrid_explain()` | `vortex_string_free()` |
| `vortex_write_batch_t*` | `vortex_write_batch_create()` | `vortex_write_batch_destroy()` |
| `vortex_scan_iter_t*` | `vortex_scan_open()`, `vortex_scan_series_open()` | `vortex_scan_iter_destroy()` |
| `vortex_rollup_result_t` | `vortex_rollup_series()`, `vortex_rollup_multi_series()` | `vortex_rollup_result_free()` |
| `vortex_hybrid_result_t` | `vortex_hybrid_search()` | `vortex_hybrid_result_free()` |
| `vortex_txn_t*` | `vortex_txn_begin()` | `vortex_txn_destroy()` |
| `vortex_snapshot_t*` | `vortex_snapshot_acquire()` | `vortex_snapshot_destroy()` |

### Minimal Pure C11 Example

```c
#include "vortexdb.h"
#include <stdio.h>

int main(void) {
    vortex_options_t opts;
    vortex_options_default(&opts);
    opts.in_memory = 1;

    vortex_db_t* db = NULL;
    if (vortex_open(&opts, &db) != VORTEX_OK) {
        fprintf(stderr, "open failed: %s\n", vortex_last_error_message());
        return 1;
    }

    uint64_t seq = 0;
    vortex_put_f64(db, /*series_id=*/101, /*timestamp=*/1000, 42.5, 0, &seq);

    double value = 0.0;
    if (vortex_get_f64(db, 101, 1000, &value) == VORTEX_OK) {
        printf("series 101 @ 1000 = %.2f (seq=%llu)\n", value, (unsigned long long)seq);
    }

    vortex_close(db);
    return 0;
}
```

### Shared vs. Static Linkage

- **Static library (`vortexdb`):** Link directly via CMake `target_link_libraries(my_app PRIVATE vortexdb)`. No preprocessor define required.
- **Shared library (`vortexdb_shared` / `vortexdb_c.dll` / `libvortexdb_c.so` / `libvortexdb_c.dylib`):** Define `VORTEX_USE_SHARED` on Windows when compiling C/C++ consumers against the import library.

---

## Part II: Modern C++20 Fluent Builder API (`#include "vortex/client.hpp"`)

All C++20 APIs live in `namespace vortex` and return `Result<T>` (value or `Status`) without throwing exceptions on operational errors.

### Opening a Database (`VortexDBBuilder`)

```cpp
#include "vortex/client.hpp"

auto db_res = vortex::VortexDBBuilder()
    .data_dir("./vortex_data")
    .memtable_bytes(16 * 1024 * 1024)
    .block_cache_bytes(64 * 1024 * 1024)
    .block_cache_policy(vortex::EvictionPolicy::TwoQ)
    .compaction_strategy(vortex::CompactionStrategy::Levelled)
    .enable_vectors(128, vortex::MetricType::CosineSimilarity, vortex::VectorPrecision::FP16)
    .open();

if (!db_res.ok()) {
    // Handle db_res.status()
}
auto db = std::move(db_res).value();
```

### Fluent Query & Write Builders

| Builder | Entry Point | Key Methods |
| :--- | :--- | :--- |
| `WriteBatchBuilder` | `db->write_batch()` | `.put()`, `.put_f64()`, `.del()`, `.sync_wal()`, `.commit()` |
| `TelemetryIngestBuilder` | `db->ingest_telemetry(series_id)` | `.add(ts, val)`, `.add_range(...)`, `.sync_wal()`, `.commit()` |
| `ScanQueryBuilder` | `db->scan()` | `.series()`, `.range()`, `.offset()`, `.limit()`, `.snapshot()`, `.execute()` / `.open_cursor()` |
| `RollupQueryBuilder` | `db->rollup()` | `.series()`, `.multi_series()`, `.window()`, `.slide()`, `.fill_policy()`, `.execute()` |
| `VectorUpsertBuilder` | `db->vectors()` | `.insert()`, `.upsert()`, `.del()`, `.get()` |
| `HybridQueryBuilder` | `db->hybrid_query(vec)` | `.top_k()`, `.time_window()`, `.series()`, `.require_tags()`, `.metric_range()`, `.strategy()`, `.score_mode()`, `.explain()`, `.execute()` |
| `TransactionBuilder` | `db->transaction()` | `.isolation()`, `.concurrency()`, `.read_only()`, `.lock_timeout_ms()`, `.begin()` |

### Network Daemon & Interactive CLI Binaries

- **Async Server (`vortexd`):** Exposes any `VortexDB` instance over high-throughput native Win32 IOCP / Linux `epoll` / macOS `kqueue` TCP & IPC sockets speaking the binary **Vortex Wire Protocol (VWP)** (`include/vortex/server.hpp`).
- **Interactive CLI (`vortex-cli`):** Connects to either local embedded databases (`OPEN`) or live `vortexd` daemons (`CONNECT` / `CONNECT IPC`) with tabular/CSV/JSON formatting and streaming CSV/NDJSON/JSON ingestion (`include/vortex/cli.hpp`).
- **Disaster Recovery & Verification (`include/vortex/fault_injection.hpp`):** Provides read-only `IntegrityVerifier::verify_directory()` and automated `DisasterRecoveryManager::recover()` with block-level SSTable salvage and lossless WAL backfill.
