cmake_minimum_required(VERSION 3.20)
project(vortexdb VERSION 0.29.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter)

option(VORTEX_ENABLE_SANITIZERS "Enable AddressSanitizer + UndefinedBehaviorSanitizer (GCC/Clang)" OFF)
if(VORTEX_ENABLE_SANITIZERS AND NOT MSVC)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

# Core Engine Library (compiled with PIC so both static and shared C-ABI libraries reuse it cleanly)
add_library(vortexdb_core STATIC
    src/arena.cpp
    src/mmap.cpp
    src/crc32c.cpp
    src/wal.cpp
    src/memtable.cpp
    src/flush_coordinator.cpp
    src/bloom_filter.cpp
    src/sstable.cpp
    src/block_cache.cpp
    src/merge_iterator.cpp
    src/compaction.cpp
    src/query_engine.cpp
    src/rollup.cpp
    src/bitstream.cpp
    src/gorilla_timestamp.cpp
    src/gorilla_value.cpp
    src/vector_storage.cpp
    src/simd_distance.cpp
    src/quantization.cpp
    src/ivf_pq.cpp
    src/hnsw.cpp
    src/hnsw_search.cpp
    src/hybrid_planner.cpp
    src/transaction.cpp
    src/wire_protocol.cpp
    src/client.cpp
    src/server.cpp
    src/cli.cpp
    src/fault_injection.cpp
    src/benchmark.cpp
)

set_target_properties(vortexdb_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(vortexdb_core PUBLIC Threads::Threads)
if(WIN32)
    target_link_libraries(vortexdb_core PUBLIC ws2_32)
endif()
target_include_directories(vortexdb_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
if(MSVC)
    target_compile_options(vortexdb_core PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(vortexdb_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Static Library (Full Engine + C11 ABI)
add_library(vortexdb STATIC src/c_api.cpp)
set_target_properties(vortexdb PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(vortexdb PUBLIC vortexdb_core)
if(MSVC)
    target_compile_options(vortexdb PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(vortexdb PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Shared C-ABI Library for Foreign Language Bindings (Python ctypes, Rust, Go, C#)
add_library(vortexdb_shared SHARED src/c_api.cpp)
target_compile_definitions(vortexdb_shared PRIVATE VORTEX_BUILD_SHARED)
target_link_libraries(vortexdb_shared PRIVATE vortexdb_core)
set_target_properties(vortexdb_shared PROPERTIES
    OUTPUT_NAME "vortexdb_c"
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
if(MSVC)
    target_compile_options(vortexdb_shared PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(vortexdb_shared PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Test Suite
enable_testing()

# 1. Arena Allocator Test (Day 1)
add_executable(test_arena tests/test_arena.cpp)
target_link_libraries(test_arena PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_arena PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_arena PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ArenaAllocatorTest COMMAND test_arena)

# 2. Memory-Mapped File Test (Day 2)
add_executable(test_mmap tests/test_mmap.cpp)
target_link_libraries(test_mmap PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_mmap PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_mmap PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME MMapFileTest COMMAND test_mmap)

# 3. WAL & CRC32-C Test (Day 3)
add_executable(test_wal tests/test_wal.cpp)
target_link_libraries(test_wal PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_wal PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_wal PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME WALTest COMMAND test_wal)

# 4. SkipList MemTable Test (Day 4)
add_executable(test_memtable tests/test_memtable.cpp)
target_link_libraries(test_memtable PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_memtable PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_memtable PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME MemTableTest COMMAND test_memtable)

# 5. Flush Coordinator Test (Day 5)
add_executable(test_flush_coordinator tests/test_flush_coordinator.cpp)
target_link_libraries(test_flush_coordinator PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_flush_coordinator PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_flush_coordinator PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME FlushCoordinatorTest COMMAND test_flush_coordinator)

# 6. SSTable v1 Test (Day 6)
add_executable(test_sstable tests/test_sstable.cpp)
target_link_libraries(test_sstable PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_sstable PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_sstable PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME SSTableTest COMMAND test_sstable)

# 7. Bloom Filter & Two-Level Block Index Test (Day 7)
add_executable(test_bloom_and_two_level_index tests/test_bloom_and_two_level_index.cpp)
target_link_libraries(test_bloom_and_two_level_index PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_bloom_and_two_level_index PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_bloom_and_two_level_index PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME BloomAndTwoLevelIndexTest COMMAND test_bloom_and_two_level_index)

# 8. BitStream & Gorilla Timestamp Compression Test (Day 8)
add_executable(test_gorilla_timestamp tests/test_gorilla_timestamp.cpp)
target_link_libraries(test_gorilla_timestamp PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_gorilla_timestamp PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_gorilla_timestamp PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME GorillaTimestampTest COMMAND test_gorilla_timestamp)

# 9. Gorilla IEEE-754 XOR Floating-Point Value Compression Test (Day 9)
add_executable(test_gorilla_value tests/test_gorilla_value.cpp)
target_link_libraries(test_gorilla_value PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_gorilla_value PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_gorilla_value PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME GorillaValueTest COMMAND test_gorilla_value)

# 10. SSTable Block Cache (LRU / 2Q) Test (Day 10)
add_executable(test_block_cache tests/test_block_cache.cpp)
target_link_libraries(test_block_cache PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_block_cache PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_block_cache PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME BlockCacheTest COMMAND test_block_cache)

# 11. Multi-Way SSTable Merge Iterator Test (Day 11)
add_executable(test_merge_iterator tests/test_merge_iterator.cpp)
target_link_libraries(test_merge_iterator PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_merge_iterator PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_merge_iterator PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME MergeIteratorTest COMMAND test_merge_iterator)

# 12. Levelled & Size-Tiered Compaction Engine Test (Day 12)
add_executable(test_compaction tests/test_compaction.cpp)
target_link_libraries(test_compaction PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_compaction PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_compaction PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME CompactionEngineTest COMMAND test_compaction)

# 13. Point Query & Range Scan Pipeline Test (Day 13)
add_executable(test_query_engine tests/test_query_engine.cpp)
target_link_libraries(test_query_engine PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_query_engine PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_query_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME QueryEngineTest COMMAND test_query_engine)

# 14. Time-Series Rollup & Downsampling Aggregators Test (Day 14)
add_executable(test_rollup tests/test_rollup.cpp)
target_link_libraries(test_rollup PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_rollup PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_rollup PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME RollupTest COMMAND test_rollup)

# 15. Vector Embedding Storage Format & FP16 Test (Day 15)
add_executable(test_vector_storage tests/test_vector_storage.cpp)
target_link_libraries(test_vector_storage PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_vector_storage PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_vector_storage PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME VectorStorageTest COMMAND test_vector_storage)

# 16. SIMD-Accelerated Distance Metrics Test (Day 16)
add_executable(test_simd_distance tests/test_simd_distance.cpp)
target_link_libraries(test_simd_distance PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_simd_distance PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_simd_distance PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME SimdDistanceTest COMMAND test_simd_distance)

# 17. Product Quantization (PQ) & Scalar Quantization (SQ8) Test (Day 17)
add_executable(test_quantization tests/test_quantization.cpp)
target_link_libraries(test_quantization PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_quantization PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_quantization PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME QuantizationTest COMMAND test_quantization)

# 18. Inverted File Index (IVF-PQ) Test (Day 18)
add_executable(test_ivf_pq tests/test_ivf_pq.cpp)
target_link_libraries(test_ivf_pq PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_ivf_pq PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_ivf_pq PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME IvfPqTest COMMAND test_ivf_pq)

# 19. HNSW Multi-Layer Proximity Graph v1 Test (Day 19)
add_executable(test_hnsw tests/test_hnsw.cpp)
target_link_libraries(test_hnsw PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_hnsw PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_hnsw PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME HnswGraphTest COMMAND test_hnsw)

# 20. HNSW Greedy Beam Search & SIFT/GloVe Benchmark Suite Test (Day 20)
add_executable(test_hnsw_beam_search tests/test_hnsw_beam_search.cpp)
target_link_libraries(test_hnsw_beam_search PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_hnsw_beam_search PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_hnsw_beam_search PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME HnswBeamSearchTest COMMAND test_hnsw_beam_search)

# 21. Hybrid Query Planner Test (Day 21)
add_executable(test_hybrid_planner tests/test_hybrid_planner.cpp)
target_link_libraries(test_hybrid_planner PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_hybrid_planner PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_hybrid_planner PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME HybridQueryPlannerTest COMMAND test_hybrid_planner)

# 22. ACID Transaction Manager (MVCC) Test (Day 22)
add_executable(test_transaction tests/test_transaction.cpp)
target_link_libraries(test_transaction PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_transaction PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_transaction PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME TransactionManagerTest COMMAND test_transaction)

# 23. Vortex Wire Protocol (VWP) Test (Day 23)
add_executable(test_wire_protocol tests/test_wire_protocol.cpp)
target_link_libraries(test_wire_protocol PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_wire_protocol PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_wire_protocol PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME WireProtocolTest COMMAND test_wire_protocol)

# 24. Embedded C++20 Fluent Client Builder Test (Day 24)
add_executable(test_client_builder tests/test_client_builder.cpp)
target_link_libraries(test_client_builder PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_client_builder PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_client_builder PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME ClientBuilderTest COMMAND test_client_builder)

# 25. Stable Pure C11 ABI Test (Day 24)
add_executable(test_c_api tests/test_c_api.c)
target_link_libraries(test_c_api PRIVATE vortexdb)
set_target_properties(test_c_api PROPERTIES LINKER_LANGUAGE CXX)
if(MSVC)
    target_compile_options(test_c_api PRIVATE /W4 /utf-8)
else()
    target_compile_options(test_c_api PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME CApiTest COMMAND test_c_api)

# Standalone Async TCP / IPC Server Daemon Binary (Day 25)
add_executable(vortexd src/vortexd_main.cpp)
target_link_libraries(vortexd PRIVATE vortexdb)
if(MSVC)
    target_compile_options(vortexd PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(vortexd PRIVATE -Wall -Wextra -Wpedantic)
endif()

# 26. Async TCP / IPC Server Daemon & Connection Pool Test (Day 25)
add_executable(test_server tests/test_server.cpp)
target_link_libraries(test_server PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_server PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_server PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME AsyncServerTest COMMAND test_server)

# Standalone Interactive REPL CLI Binary (Day 26)
add_executable(vortex-cli src/vortex_cli_main.cpp)
target_link_libraries(vortex-cli PRIVATE vortexdb)
if(MSVC)
    target_compile_options(vortex-cli PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(vortex-cli PRIVATE -Wall -Wextra -Wpedantic)
endif()

# 27. Interactive REPL CLI, Tabular Formatter & Streaming Ingest Test (Day 26)
add_executable(test_cli tests/test_cli.cpp)
target_link_libraries(test_cli PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_cli PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_cli PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME CliReplTest COMMAND test_cli)

# 28. Fault-Injection, Deep Integrity Scrubber & Disaster Recovery Test (Day 27)
add_executable(test_fault_injection tests/test_fault_injection.cpp)
target_link_libraries(test_fault_injection PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_fault_injection PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_fault_injection PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME FaultInjectionTest COMMAND test_fault_injection)

# 29. Zero-Dependency Python C-FFI Bindings Test Suite (Day 29)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME PythonCffiBindingsTest
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/python/tests" -v
    )
    set_tests_properties(PythonCffiBindingsTest PROPERTIES
        ENVIRONMENT "VORTEXDB_LIB_PATH=$<TARGET_FILE:vortexdb_shared>;PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python"
    )
endif()

# Standalone 1M Writes/Sec Benchmark & Flamegraph Harness Binary (Day 28)
add_executable(vortex-bench src/vortex_bench_main.cpp)
target_link_libraries(vortex-bench PRIVATE vortexdb)
if(MSVC)
    target_compile_options(vortex-bench PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(vortex-bench PRIVATE -Wall -Wextra -Wpedantic)
endif()

# 30. Multi-Threaded Benchmark, Latency Histogram & Flamegraph Test (Day 28)
add_executable(test_benchmark tests/test_benchmark.cpp)
target_link_libraries(test_benchmark PRIVATE vortexdb)
if(MSVC)
    target_compile_options(test_benchmark PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(test_benchmark PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME BenchmarkSuiteTest COMMAND test_benchmark)
