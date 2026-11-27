cmake_minimum_required(VERSION 3.20)
project(vortexdb VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler flags
if(MSVC)
    add_compile_options(/W4 /WX /permissive- /utf-8 /Zc:preprocessor)
    add_compile_options($<$<CONFIG:Release>:/O2 /Oi /Ot /GL>)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Werror)
    add_compile_options($<$<CONFIG:Release>:-O3 -march=native>)
endif()

# Core Library
add_library(vortexdb
    src/arena.cpp
)

target_include_directories(vortexdb PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Test Suite
enable_testing()
add_executable(test_arena tests/test_arena.cpp)
target_link_libraries(test_arena PRIVATE vortexdb)
add_test(NAME ArenaAllocatorTest COMMAND test_arena)
