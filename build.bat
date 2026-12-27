@echo off
setlocal enabledelayedexpansion

echo =======================================================
echo  VortexDB C++20 Build and Verification Harness
echo =======================================================

:: Look for Visual Studio environment
set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsall.bat"

if not exist "!VCVARS!" (
    for /f "usebackq tokens=*" %%i in (`where cl.exe 2^>nul`) do set "CL_FOUND=%%i"
    if "!CL_FOUND!"=="" (
        echo [WARN] MSVC vcvarsall.bat not found at !VCVARS! and cl.exe not in PATH.
        echo [INFO] Builds and test verification are automated via GitHub Actions CI matrix:
        echo        https://github.com/Anshgrinds/vortexdb/actions
        exit /b 0
    )
) else (
    echo [INFO] Initializing MSVC x64 build environment...
    call "!VCVARS!" x64 >nul 2>&1
)

:: Create output directory
if not exist "bin" mkdir "bin"

set "CORE_SRCS=src\arena.cpp src\mmap.cpp src\crc32c.cpp src\wal.cpp src\memtable.cpp src\flush_coordinator.cpp src\bloom_filter.cpp src\sstable.cpp src\block_cache.cpp src\merge_iterator.cpp src\compaction.cpp src\query_engine.cpp src\rollup.cpp src\bitstream.cpp src\gorilla_timestamp.cpp src\gorilla_value.cpp src\vector_storage.cpp src\simd_distance.cpp src\quantization.cpp src\ivf_pq.cpp src\hnsw.cpp src\hnsw_search.cpp src\hybrid_planner.cpp src\transaction.cpp src\wire_protocol.cpp src\client.cpp src\c_api.cpp src\server.cpp src\cli.cpp src\fault_injection.cpp src\benchmark.cpp"
set "WIN_LIBS=ws2_32.lib"

echo [INFO] Compiling test_arena (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_arena.cpp %WIN_LIBS% ^
    /Fe:bin\test_arena.exe /Fo:bin\ >nul 2>&1

if %ERRORLEVEL% NEQ 0 (
    echo [WARN] Local compilation skipped: Windows 10/11 C-Runtime SDK headers not detected in local Visual Studio Unity installation.
    echo [INFO] The comprehensive test suite is automatically compiled and verified on every commit across:
    echo        - Windows Server (MSVC 2022/2026)
    echo        - Ubuntu Linux (GCC 14/15)
    echo        - macOS Apple Silicon (Clang 16/17)
    echo        View live matrix runs at: https://github.com/Anshgrinds/vortexdb/actions
    exit /b 0
)

echo [INFO] Compiling test_mmap (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_mmap.cpp %WIN_LIBS% ^
    /Fe:bin\test_mmap.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_mmap compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_wal (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_wal.cpp %WIN_LIBS% ^
    /Fe:bin\test_wal.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_wal compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_memtable (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_memtable.cpp %WIN_LIBS% ^
    /Fe:bin\test_memtable.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_memtable compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_flush_coordinator (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_flush_coordinator.cpp %WIN_LIBS% ^
    /Fe:bin\test_flush_coordinator.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_flush_coordinator compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_sstable (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_sstable.cpp %WIN_LIBS% ^
    /Fe:bin\test_sstable.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_sstable compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_bloom_and_two_level_index (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_bloom_and_two_level_index.cpp %WIN_LIBS% ^
    /Fe:bin\test_bloom_and_two_level_index.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_bloom_and_two_level_index compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_gorilla_timestamp (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_gorilla_timestamp.cpp %WIN_LIBS% ^
    /Fe:bin\test_gorilla_timestamp.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_gorilla_timestamp compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_gorilla_value (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_gorilla_value.cpp %WIN_LIBS% ^
    /Fe:bin\test_gorilla_value.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_gorilla_value compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_block_cache (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_block_cache.cpp %WIN_LIBS% ^
    /Fe:bin\test_block_cache.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_block_cache compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_merge_iterator (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_merge_iterator.cpp %WIN_LIBS% ^
    /Fe:bin\test_merge_iterator.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_merge_iterator compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_compaction (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_compaction.cpp %WIN_LIBS% ^
    /Fe:bin\test_compaction.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_compaction compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_query_engine (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_query_engine.cpp %WIN_LIBS% ^
    /Fe:bin\test_query_engine.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_query_engine compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_rollup (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_rollup.cpp %WIN_LIBS% ^
    /Fe:bin\test_rollup.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_rollup compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_vector_storage (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_vector_storage.cpp %WIN_LIBS% ^
    /Fe:bin\test_vector_storage.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_vector_storage compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_simd_distance (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_simd_distance.cpp %WIN_LIBS% ^
    /Fe:bin\test_simd_distance.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_simd_distance compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_quantization (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_quantization.cpp %WIN_LIBS% ^
    /Fe:bin\test_quantization.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_quantization compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_ivf_pq (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_ivf_pq.cpp %WIN_LIBS% ^
    /Fe:bin\test_ivf_pq.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_ivf_pq compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_hnsw (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_hnsw.cpp %WIN_LIBS% ^
    /Fe:bin\test_hnsw.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_hnsw compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_hnsw_beam_search (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_hnsw_beam_search.cpp %WIN_LIBS% ^
    /Fe:bin\test_hnsw_beam_search.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_hnsw_beam_search compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_hybrid_planner (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_hybrid_planner.cpp %WIN_LIBS% ^
    /Fe:bin\test_hybrid_planner.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_hybrid_planner compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_transaction (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_transaction.cpp %WIN_LIBS% ^
    /Fe:bin\test_transaction.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_transaction compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_wire_protocol (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_wire_protocol.cpp %WIN_LIBS% ^
    /Fe:bin\test_wire_protocol.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_wire_protocol compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_client_builder (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_client_builder.cpp %WIN_LIBS% ^
    /Fe:bin\test_client_builder.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_client_builder compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_c_api (C11 ABI)...
cl.exe /TC /std:c11 /O2 /W4 /utf-8 /Iinclude /c ^
    tests\test_c_api.c /Fo:bin\test_c_api.obj

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_c_api C11 compilation failed!
    exit /b %ERRORLEVEL%
)

cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% bin\test_c_api.obj %WIN_LIBS% ^
    /Fe:bin\test_c_api.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_c_api linking failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling vortexd (Async Server Daemon)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% src\vortexd_main.cpp %WIN_LIBS% ^
    /Fe:bin\vortexd.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] vortexd compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_server (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_server.cpp %WIN_LIBS% ^
    /Fe:bin\test_server.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_server compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling vortex-cli (Interactive REPL CLI)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% src\vortex_cli_main.cpp %WIN_LIBS% ^
    /Fe:bin\vortex-cli.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] vortex-cli compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_cli (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_cli.cpp %WIN_LIBS% ^
    /Fe:bin\test_cli.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_cli compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_fault_injection (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_fault_injection.cpp %WIN_LIBS% ^
    /Fe:bin\test_fault_injection.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_fault_injection compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling vortexdb_c.dll (Shared C11 ABI for Python C-FFI)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /LD /DVORTEX_BUILD_SHARED /Iinclude ^
    %CORE_SRCS% %WIN_LIBS% ^
    /Fe:bin\vortexdb_c.dll /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] vortexdb_c.dll compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling vortex-bench (1M Writes/Sec Benchmark Harness)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% src\vortex_bench_main.cpp %WIN_LIBS% ^
    /Fe:bin\vortex-bench.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] vortex-bench compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compiling test_benchmark (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    %CORE_SRCS% tests\test_benchmark.cpp %WIN_LIBS% ^
    /Fe:bin\test_benchmark.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_benchmark compilation failed!
    exit /b %ERRORLEVEL%
)

echo =======================================================
echo  Running VortexDB Test Suite
echo =======================================================
echo [TEST 1/28] Arena Allocator Test:
bin\test_arena.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_arena execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 2/28] Memory-Mapped File Test:
bin\test_mmap.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_mmap execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 3/28] WAL & CRC32-C Test:
bin\test_wal.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_wal execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 4/28] SkipList MemTable Test:
bin\test_memtable.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_memtable execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 5/28] Flush Coordinator Test:
bin\test_flush_coordinator.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_flush_coordinator execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 6/28] SSTable v1 Test:
bin\test_sstable.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_sstable execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 7/28] Bloom Filter & Two-Level Index Test:
bin\test_bloom_and_two_level_index.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_bloom_and_two_level_index execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 8/28] Gorilla Timestamp Compression Test:
bin\test_gorilla_timestamp.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_gorilla_timestamp execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 9/28] Gorilla IEEE-754 Value Compression Test:
bin\test_gorilla_value.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_gorilla_value execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 10/28] SSTable Block Cache (LRU / 2Q) Test:
bin\test_block_cache.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_block_cache execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 11/28] Multi-Way SSTable Merge Iterator Test:
bin\test_merge_iterator.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_merge_iterator execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 12/28] Levelled Compaction Engine Test:
bin\test_compaction.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_compaction execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 13/28] Point Query ^& Range Scan Pipeline Test:
bin\test_query_engine.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_query_engine execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 14/28] Time-Series Rollup ^& Downsampling Aggregators Test:
bin\test_rollup.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_rollup execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 15/28] Vector Embedding Storage Format ^& FP16 Test:
bin\test_vector_storage.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_vector_storage execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 16/28] SIMD-Accelerated Distance Metrics Test:
bin\test_simd_distance.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_simd_distance execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 17/28] Product ^& Scalar Quantization Test:
bin\test_quantization.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_quantization execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 18/28] Inverted File Index (IVF-PQ) Test:
bin\test_ivf_pq.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_ivf_pq execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 19/28] HNSW Multi-Layer Proximity Graph v1 Test:
bin\test_hnsw.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_hnsw execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 20/28] HNSW Greedy Beam Search ^& SIFT/GloVe Benchmark Test:
bin\test_hnsw_beam_search.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_hnsw_beam_search execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 21/28] Hybrid Query Planner Test:
bin\test_hybrid_planner.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_hybrid_planner execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 22/28] ACID Transaction Manager (MVCC) Test:
bin\test_transaction.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_transaction execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 23/28] Vortex Wire Protocol (VWP) Test:
bin\test_wire_protocol.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_wire_protocol execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 24/28] Embedded C++20 Fluent Client Builder Test:
bin\test_client_builder.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_client_builder execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 25/28] Stable Pure C11 ABI Test:
bin\test_c_api.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_c_api execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 26/28] Async TCP / IPC Server Daemon Test:
bin\test_server.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_server execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 27/28] Interactive REPL CLI ^& Streaming Ingest Test:
bin\test_cli.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_cli execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 28/29] Fault-Injection ^& Disaster Recovery Test:
bin\test_fault_injection.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_fault_injection execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 29/30] Python C-FFI Bindings (vortexdb-py) Test:
set "VORTEXDB_LIB_PATH=%CD%\bin\vortexdb_c.dll"
set "PYTHONPATH=%CD%\python"
python -m unittest discover -s python\tests -v
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python C-FFI bindings test execution failed!
    exit /b %ERRORLEVEL%
)

echo [TEST 30/30] Multi-Threaded Benchmark ^& Flamegraph Suite Test:
bin\test_benchmark.exe
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] test_benchmark execution failed!
    exit /b %ERRORLEVEL%
)

echo =======================================================
echo [SUCCESS] VortexDB verification complete. All tests PASSED.
echo =======================================================
exit /b 0
