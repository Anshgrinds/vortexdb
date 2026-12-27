# `vortexdb-py` — Zero-Dependency Python C-FFI Bindings for VortexDB

`vortexdb-py` exposes the full **VortexDB** C++20 embedded Time-Series & High-Dimensional Vector Search Engine directly to Python via the standard library `ctypes` module — **zero third-party runtime dependencies**, zero wheel compilation overhead, and full 1:1 coverage of the stable C11 ABI (`include/vortex/vortexdb.h`).

---

## Build the Native Shared Library

```bash
# From the VortexDB repository root
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target vortexdb_shared --parallel
```

This produces:
- **Windows:** `build/Release/vortexdb_c.dll`
- **Linux:** `build/libvortexdb_c.so`
- **macOS:** `build/libvortexdb_c.dylib`

`vortexdb-py` automatically discovers the shared library from `build/Release`, `build/Debug`, `build/`, `bin/`, or an explicit `VORTEXDB_LIB_PATH` environment variable.

---

## Install Locally (Editable or Wheel)

```bash
pip install -e ./python
```

Or run directly without installing by setting `PYTHONPATH=python`.

---

## Quickstart

```python
from vortexdb import (
    HybridQuery,
    IsolationLevel,
    Metric,
    RollupOptions,
    TransactionOptions,
    VortexDB,
)

with VortexDB.open_in_memory(vector_dimensions=4, vector_metric=Metric.COSINE) as db:
    # 1. Bulk time-series telemetry ingest
    db.ingest_points(
        series_id=101,
        points=[(1000, 21.5), (2000, 23.0), (3000, 24.5), (4000, 26.0)],
    )

    # 2. Tumbling window rollup
    buckets = db.rollup_series(101, 1000, 5000, RollupOptions(window_size=2000))
    for b in buckets:
        print(f"[{b.window_start}, {b.window_end}) count={b.count} avg={b.avg:.2f}")

    # 3. HNSW vector upsert + temporal-window hybrid search
    db.vector_upsert(1, [1.0, 0.0, 0.0, 0.0], series_id=101, timestamp=1000, tag_bits=0b01)
    db.vector_upsert(2, [0.95, 0.05, 0.0, 0.0], series_id=101, timestamp=3000, tag_bits=0b11)

    res = db.hybrid_search(
        HybridQuery(
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
            start_ts=2000,
            end_ts=4000,
            required_tag_mask=0b10,
            attach_metric_value=True,
        )
    )
    print(res.strategy_used.name, res.hits)

    # 4. ACID MVCC transaction with nested savepoint
    with db.transaction(TransactionOptions(isolation=IsolationLevel.SNAPSHOT)) as txn:
        txn.put_f64(101, 5000, 28.0)
        try:
            with txn.savepoint("speculative"):
                txn.put_f64(101, 6000, 999.0)
                raise RuntimeError("abort speculative write")
        except RuntimeError:
            pass
```

---

## Run Tests

```bash
# Via CTest (automatically runs alongside all 28 C++20/C11 suites)
ctest --test-dir build -C Release -R PythonCffiBindingsTest --output-on-failure

# Or directly via unittest
VORTEXDB_LIB_PATH=./build/libvortexdb_c.so PYTHONPATH=python python -m unittest discover -s python/tests -v
```

See the full reference manual in [docs/API_REFERENCE_PYTHON.md](../docs/API_REFERENCE_PYTHON.md).
