#!/usr/bin/env bash
# VortexDB Day 28 — Flamegraph Profiling & Memory Leak Verification Helper
# Supports:
#   1. Built-in zero-dependency SVG/folded flamegraphs via `vortex-bench`
#   2. Linux `perf record -g` + Brendan Gregg FlameGraph scripts
#   3. AddressSanitizer + LeakSanitizer + UndefinedBehaviorSanitizer
#   4. Valgrind memcheck (`--leak-check=full --error-exitcode=1`)
set -euo pipefail

MODE="${1:-builtin}"
OUT_DIR="${2:-build/profiles}"
mkdir -p "${OUT_DIR}"

case "${MODE}" in
  builtin)
    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --target vortex-bench --parallel
    ./build/vortex-bench --full \
      --json "${OUT_DIR}/benchmark_report.json" \
      --flamegraph "${OUT_DIR}/vortex.folded" \
      --flamegraph-svg "${OUT_DIR}/vortex_flamegraph.svg"
    echo "[OK] Built-in flamegraph written to ${OUT_DIR}/vortex_flamegraph.svg"
    ;;

  asan)
    cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVORTEX_ENABLE_SANITIZERS=ON
    cmake --build build-asan --target test_benchmark test_transaction test_fault_injection --parallel
    ASAN_OPTIONS="detect_leaks=1:halt_on_error=1" \
    UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" \
    ctest --test-dir build-asan -R "BenchmarkSuiteTest|TransactionManagerTest|FaultInjectionTest" --output-on-failure
    echo "[OK] ASan + LSan + UBSan passed with zero leaks and zero UB."
    ;;

  valgrind)
    cmake -B build-dbg -DCMAKE_BUILD_TYPE=RelWithDebInfo
    cmake --build build-dbg --target test_benchmark --parallel
    valgrind --leak-check=full --show-leak-kinds=all --track-origins=yes --error-exitcode=1 \
      ./build-dbg/test_benchmark
    echo "[OK] Valgrind memcheck passed with 0 bytes definitely lost."
    ;;

  perf)
    cmake -B build-perf -DCMAKE_BUILD_TYPE=RelWithDebInfo
    cmake --build build-perf --target vortex-bench --parallel
    perf record -F 999 -g --call-graph dwarf -o "${OUT_DIR}/perf.data" -- \
      ./build-perf/vortex-bench --full
    perf script -i "${OUT_DIR}/perf.data" > "${OUT_DIR}/out.perf"
    echo "[OK] Captured perf script to ${OUT_DIR}/out.perf"
    echo "     Pipe through stackcollapse-perf.pl | flamegraph.pl > ${OUT_DIR}/perf_flamegraph.svg"
    ;;

  *)
    echo "Usage: $0 [builtin|asan|valgrind|perf] [out_dir]"
    exit 2
    ;;
esac
