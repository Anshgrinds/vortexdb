# ⚡ VortexDB

> **Autonomous, Zero-Dependency Embedded Time-Series & High-Dimensional Vector Search Engine in Modern C++20.**  
> *Engineered for ultra-low-latency sensor telemetry, edge robotics, real-time audio/visual embeddings, and high-frequency IoT pipelines.*

[![VortexDB CI](https://github.com/Anshgrinds/vortexdb/actions/workflows/ci.yml/badge.svg)](https://github.com/Anshgrinds/vortexdb/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++: 20](https://img.shields.io/badge/C%2B%2B-20-purple.svg)](https://en.cppreference.com/w/cpp/20)
[![Zero External Dependencies](https://img.shields.io/badge/dependencies-0%20external-brightgreen.svg)](CMakeLists.txt)
[![30-Day Project](https://img.shields.io/badge/challenge-30%20Days%20Engineering-orange.svg)](ROADMAP.md)

---

## 🌪️ What is VortexDB?

Modern edge intelligence, robotics, and industrial IoT devices generate massive volumes of continuous telemetry alongside high-dimensional neural network embeddings. Existing solutions either require heavyweight cloud dependencies or separate engines for time-series and vector retrieval.

**VortexDB** merges both paradigms into a single, high-performance, embedded C++20 engine:
- **LSM-Tree Core:** Log-Structured Merge-Tree storage engine with append-only Write-Ahead-Log (WAL) and CRC32-C crash protection.
- **Gorilla Time-Series Compression:** Delta-of-deltas timestamp bit-packing combined with IEEE-754 XOR floating-point compression, reducing telemetry footprint by over 90%.
- **SIMD Vector Search:** AVX2-accelerated Euclidean ($L2$), Cosine similarity, and Dot-Product distance computations.
- **Hierarchical Navigable Small World (HNSW) Index:** Multi-layer approximate nearest neighbor graph traversal for sub-millisecond top-$k$ recall.
- **Hybrid Time-Vector Planner:** Unified queries filtering telemetry metrics over temporal windows correlated with vector similarity signatures.
- **Zero External Dependencies:** Built strictly on standard C++20 and native OS memory mapping (`mmap` / `MapViewOfFile`).

---

## 🏛️ Architecture Overview

```
+-------------------------------------------------------------------------+
|                           VortexDB Query API                           |
|       (Point Lookups, Range Scans, Metric Rollups, Vector k-NN)        |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                        Hybrid Query Execution Planner                   |
+-------------------+---------------------------------+-------------------+
                    |                                 |
                    v                                 v
+---------------------------------------+ +-------------------------------+
|         Time-Series Engine            | |      Vector Search Engine     |
| - Gorilla Timestamp Bit-Packing       | | - HNSW Proximity Graph        |
| - IEEE-754 XOR Float Compression      | | - Product Quantization (PQ)   |
| - Sliding Window Rollups (Avg/Max/Min)| | - SIMD Distance (AVX2/NEON)   |
+-------------------+-------------------+ +---------------+---------------+
                    |                                     |
                    +------------------+------------------+
                                       |
                                       v
+-------------------------------------------------------------------------+
|                       Memory & Storage Layer                            |
| +---------------------------------------------------------------------+ |
| | Arena Allocator: 64-byte aligned O(1) contiguous bump allocation   | |
| +---------------------------------------------------------------------+ |
| | MemTable: Lock-free SkipList with concurrent epoch reclamation       | |
| +---------------------------------------------------------------------+ |
| | WAL: Append-Only Write-Ahead-Log with CRC32-C integrity             | |
| +---------------------------------------------------------------------+ |
| | SSTables: Multi-level persistent blocks with 2-level Bloom filter   | |
| +---------------------------------------------------------------------+ |
+-------------------------------------------------------------------------+
```

---

## 📅 The 30-Day Engineering Roadmap

VortexDB is developed through a disciplined **30-Day Engineering Sprint**, delivering an atomic, production-grade milestone every single day:

| Phase | Days | Milestone Focus |
|---|---|---|
| **Phase 1** | Days 1–7 | Storage Core, Arena Allocator, Memory-Mapped I/O, WAL, and SkipList MemTable |
| **Phase 2** | Days 8–14 | Gorilla Compression, SSTables, Bloom Filters, and Levelled Compaction |
| **Phase 3** | Days 15–21 | SIMD Vector Math, Product Quantization, and HNSW Graph Search |
| **Phase 4** | Days 22–30 | Hybrid Query Planner, ACID MVCC, Wire Protocol, CLI, and v1.0.0 Release |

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
