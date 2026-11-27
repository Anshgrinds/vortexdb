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
        echo [ERROR] MSVC vcvarsall.bat not found at !VCVARS! and cl.exe not in PATH.
        exit /b 1
    )
) else (
    echo [INFO] Initializing MSVC x64 build environment...
    call "!VCVARS!" x64 >nul 2>&1
)

:: Create output directory
if not exist "bin" mkdir "bin"

echo [INFO] Compiling VortexDB Core and Test Suite (C++20)...
cl.exe /std:c++20 /O2 /W4 /EHsc /utf-8 /Iinclude ^
    src\arena.cpp tests\test_arena.cpp ^
    /Fe:bin\test_arena.exe /Fo:bin\

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Compilation failed!
    exit /b %ERRORLEVEL%
)

echo [INFO] Compilation successful! Output: bin\test_arena.exe
echo =======================================================
echo  Running VortexDB Test Suite
echo =======================================================
bin\test_arena.exe

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Test suite execution failed!
    exit /b %ERRORLEVEL%
)

echo =======================================================
echo [SUCCESS] VortexDB verification complete.
echo =======================================================
exit /b 0
