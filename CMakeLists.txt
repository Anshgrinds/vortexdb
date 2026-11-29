cmake_minimum_required(VERSION 3.20)
project(vortexdb VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Core Library
add_library(vortexdb
    src/arena.cpp
    src/mmap.cpp
    src/crc32c.cpp
    src/wal.cpp
)

target_include_directories(vortexdb PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(vortexdb PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(vortexdb PRIVATE -Wall -Wextra -Wpedantic)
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
