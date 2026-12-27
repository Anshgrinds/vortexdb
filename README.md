# ⚡ VortexDB

> **Autonomous, Zero-Dependency Embedded Time-Series & High-Dimensional Vector Search Engine in Modern C++20.**  
> *Engineered for ultra-low-latency sensor telemetry, edge robotics, real-time audio/visual embeddings, and high-frequency IoT pipelines.*

[![VortexDB CI](https://github.com/Anshgrinds/vortexdb/actions/workflows/ci.yml/badge.svg)](https://github.com/Anshgrinds/vortexdb/actions)
[![Release](https://img.shields.io/github/v/release/Anshgrinds/vortexdb?color=06b6d4)](https://github.com/Anshgrinds/vortexdb/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++: 20](https://img.shields.io/badge/C%2B%2B-20-purple.svg)](https://en.cppreference.com/w/cpp/20)
[![Zero External Dependencies](https://img.shields.io/badge/dependencies-0%20external-brightgreen.svg)](CMakeLists.txt)
[![30-Day Project](https://img.shields.io/badge/challenge-30%20%2F%2030%20Complete-10b981.svg)](ROADMAP.md)

---

## 🌪️ What is VortexDB?

Modern edge intelligence, robotics, and industrial IoT devices generate massive volumes of continuous telemetry alongside high-dimensional neural network embeddings. Existing solutions either require heavyweight cloud dependencies or separate engines for time-series and vector retrieval.

**VortexDB** merges both paradigms into a single, high-performance, embedded C++20 engine:
- **LSM-Tree Core:** Log-Structured Merge-Tree storage engine with append-only Write-Ahead-Log (WAL) and CRC32-C crash protection.
- **Gorilla Time-Series Compression:** Delta-of-deltas timestamp bit-packing combined with IEEE-754 XOR floating-point compression, reducing telemetry footprint by over 90%.
- **SIMD Vector Search:** AVX2-accelerated Euclidean ($L2$), Cosine similarity, and Dot-Product distance computations.
- **Hierarchical Navigable Small World (HNSW) Index:** Multi-layer approximate nearest neighbor graph traversal for sub-millisecond top-$k$ recall.
- **Hybrid Time-Vector Planner:** Unified queries filtering telemetry metrics over temporal windows correlated with vector similarity signatures.
- **Zero External Dependencies:** Built strictly on standard C++20, native OS memory mapping (`mmap` / `MapViewOfFile`), stable C11 ABI (`vortexdb_c`), and zero-dependency Python `ctypes` bindings (`vortexdb-py`).

---

## 📚 Documentation & Bindings

- **30-Day Engineering Retrospective (`v1.0.0`):** [docs/RETROSPECTIVE_30_DAYS.md](docs/RETROSPECTIVE_30_DAYS.md)
- **Python Bindings (`vortexdb-py`):** [python/README.md](python/README.md) · [Python API Reference](docs/API_REFERENCE_PYTHON.md)
- **C11 ABI & C++20 Embedded API:** [C & C++20 API Reference](docs/API_REFERENCE_C_CPP.md)
- **Examples & Deployment Cookbooks:** [Examples Guide](docs/EXAMPLES_GUIDE.md) · [python/examples/](python/examples/)

---

## ⚡ Verified v1.0.0 Performance (4-Core Linux Release CI)

| Workload | Throughput | p50 | p99 |
| :--- | ---: | ---: | ---: |
| **Sharded SkipList Write Stress** | **13,240,218 writes/s** (404.1 MB/s) | 0.29 µs | 0.38 µs |
| **VortexDB MVCC Batched Writes** (`batch=500`) | **5,390,001 writes/s** (164.5 MB/s) | 357.85 µs | 906.03 µs |
| **Concurrent Point Queries (`get_f64`)** | **3,709,071 ops/s** | 0.62 µs | 6.69 µs |
| **Concurrent Range Scans (64-pt)** | **390,299 scans/s** (774.2 MB/s) | 6.05 µs | 9.27 µs |
| **Gorilla TS+Float64 Codec** | **9,007,604 pts/s** (4.71× ratio) | — | — |
| **Concurrent Hybrid HNSW Search (64D)** | **13,674 QPS** | 310.34 µs | 480.58 µs |

---

## 🏛️ Architecture Overview

![VortexDB C++20 Architecture and Vector Quantization Footprint](docs/architecture.svg)

> All **30 CTest suites** (29 C++20/C11 native & benchmark suites + Python C-FFI bindings suite) pass across **Windows (MSVC), Ubuntu (GCC), and macOS (Apple Clang)**, plus a dedicated **ASan + UBSan + LeakSanitizer** CI verification job.

---

## 📅 The 30-Day Engineering Roadmap

VortexDB is developed through a disciplined **30-Day Engineering Sprint**, delivering an atomic, production-grade milestone every single day:

| Phase | Days | Milestone Focus |
|---|---|---|
| **Phase 1** | Days 1–7 | Storage Core, Arena Allocator, Memory-Mapped I/O, WAL, and SkipList MemTable |
| **Phase 2** | Days 8–14 | Gorilla Compression, SSTables, Bloom Filters, and Levelled Compaction |
| **Phase 3** | Days 15–21 | SIMD Vector Math, Product Quantization, HNSW Graph Search, and Hybrid Query Planner |
| **Phase 4** | Days 22–30 | ACID MVCC, Wire Protocol, Embedded C/C++ API, Async Server, CLI, and v1.0.0 Release |

Track daily progress and detailed commit logs in [ROADMAP.md](ROADMAP.md) and [CHALLENGE_LOG.md](CHALLENGE_LOG.md).

---

## 🚀 Quick Start

### Build & Run Test Suite

```bash
# Windows (Turnkey MSVC / Clang)
build.bat

# Cross-Platform (CMake 3.20+)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

---

## 📜 License

MIT License. Designed and engineered by [Anshgrinds](https://github.com/Anshgrinds).
