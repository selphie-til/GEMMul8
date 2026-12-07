@echo off
setlocal

REM Windows 11 + ROCm HIP (TheRock / ROCm SDK) build script for GEMMul8
REM Usage:
REM   build_windows_hip.bat                           (defaults: gfx1201, OPS=gemm)
REM   build_windows_hip.bat gfx1201 all               (build all 12 BLAS-3 operations)
REM   build_windows_hip.bat gfx1201 gemm C:\path\rocm (explicit ROCm SDK path)

set "GPU_ARCH=%~1"
if "%GPU_ARCH%"=="" set "GPU_ARCH=gfx1201"
set "GEMMUL8_OPS=%~2"
if "%GEMMUL8_OPS%"=="" set "GEMMUL8_OPS=gemm"
set "ROCM_ARG=%~3"

REM Locate Visual Studio C++ Build Tools (avoid parentheses blocks around (x86) paths)
set "VCVARS="
if exist "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if "%VCVARS%"=="" if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if "%VCVARS%"=="" if exist "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if "%VCVARS%"=="" if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if "%VCVARS%"=="" (
    echo [ERROR] Visual Studio C++ Build Tools vcvars64.bat not found.
    exit /b 1
)

call "%VCVARS%" >nul || exit /b 1

REM Locate ROCm SDK with Clang HIP compiler (prefer explicit arg / GEMMUL8_ROCM_PATH / TheRock SDK / ROCM_PATH)
set "SDK_ROOT="
if not "%ROCM_ARG%"=="" set "SDK_ROOT=%ROCM_ARG%"
if "%SDK_ROOT%"=="" if not "%GEMMUL8_ROCM_PATH%"=="" set "SDK_ROOT=%GEMMUL8_ROCM_PATH%"
if "%SDK_ROOT%"=="" if exist "D:\Strata-data\rocm-win\Lib\site-packages\_rocm_sdk_devel\lib\llvm\bin\clang++.exe" set "SDK_ROOT=D:\Strata-data\rocm-win\Lib\site-packages\_rocm_sdk_devel"
if "%SDK_ROOT%"=="" if not "%ROCM_PATH%"=="" set "SDK_ROOT=%ROCM_PATH%"
if "%SDK_ROOT%"=="" if not "%HIP_PATH%"=="" set "SDK_ROOT=%HIP_PATH%"

if "%SDK_ROOT%"=="" (
    echo [ERROR] ROCm SDK not found. Pass it as arg 3 or set GEMMUL8_ROCM_PATH / ROCM_PATH.
    exit /b 1
)

REM Strip any trailing backslash
if "%SDK_ROOT:~-1%"=="\" set "SDK_ROOT=%SDK_ROOT:~0,-1%"

if not exist "%SDK_ROOT%\lib\llvm\bin\clang++.exe" (
    echo [ERROR] Clang HIP compiler not found at "%SDK_ROOT%\lib\llvm\bin\clang++.exe".
    echo         Set GEMMUL8_ROCM_PATH to your ROCm Windows SDK ^(e.g. ...\_rocm_sdk_devel^).
    exit /b 1
)

set "ROCM_CMAKE=%SDK_ROOT:\=/%"
set "HIP_PLATFORM=amd"
set "HIP_PATH=%SDK_ROOT%"
set "ROCM_PATH=%SDK_ROOT%"
set "PATH=%SDK_ROOT%\bin;%SDK_ROOT%\lib\llvm\bin;%PATH%"
if exist "%SDK_ROOT%\..\..\..\Scripts" set "PATH=%SDK_ROOT%\..\..\..\Scripts;%PATH%"

set "BUILD_DIR=%~dp0build-win-hip-%GPU_ARCH%-%GEMMUL8_OPS%"

echo [GEMMul8] ROCM_PATH  = %SDK_ROOT%
echo [GEMMul8] GPU_ARCH   = %GPU_ARCH%
echo [GEMMul8] OPS        = %GEMMUL8_OPS%
echo [GEMMul8] BUILD_DIR  = %BUILD_DIR%

cmake -G Ninja -S "%~dp0." -B "%BUILD_DIR%" ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DGEMMUL8_BACKEND=HIP ^
    -DGEMMUL8_GPU_ARCH=%GPU_ARCH% ^
    -DGEMMUL8_OPS=%GEMMUL8_OPS% ^
    -DGEMMUL8_BUILD_INT8=ON ^
    -DGEMMUL8_BUILD_FP8=ON ^
    -DGEMMUL8_BUILD_SAMPLES=ON ^
    -DGEMMUL8_BUILD_BENCHMARK=ON ^
    "-DCMAKE_C_COMPILER=%ROCM_CMAKE%/lib/llvm/bin/clang.exe" ^
    "-DCMAKE_CXX_COMPILER=%ROCM_CMAKE%/lib/llvm/bin/clang++.exe" ^
    "-DCMAKE_HIP_COMPILER=%ROCM_CMAKE%/lib/llvm/bin/clang++.exe" ^
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_CMAKE%" ^
    "-DCMAKE_PREFIX_PATH=%ROCM_CMAKE%" ^
    "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_CMAKE% --rocm-device-lib-path=%ROCM_CMAKE%/lib/llvm/amdgcn/bitcode" || exit /b 1

cmake --build "%BUILD_DIR%" -j 12 || exit /b 1

echo.
echo [GEMMul8] Build succeeded! Output directory: %BUILD_DIR%
endlocal
