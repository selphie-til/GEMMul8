# GEMMul8 — Windows Build Guide (ROCm HIP / CUDA)

This fork adds native **Windows 11 CMake + Ninja** build support for [`RIKEN-RCCS/GEMMul8`](https://github.com/RIKEN-RCCS/GEMMul8) (Ozaki Scheme II FP64/FP32 GEMM emulation using INT8 and FP8 matrix engines), verified on **AMD Radeon RX 9070 (`gfx1201`)** with Windows ROCm SDK (TheRock ROCm 10.2).

## What Changed for Windows Support

1. **Pure-CMake build & instantiation generator** ([`CMakeLists.txt`](CMakeLists.txt), [`cmake/gemmul8_instantiations.cmake`](cmake/gemmul8_instantiations.cmake)):
   - Mirrors `make/selection.mk` and `src/**/cu_recipe/instantiations.mk` without GNU Make or POSIX shell utilities.
   - Supports both **HIP (ROCm on Windows/Linux)** and **CUDA**, with selectable `-DGEMMUL8_OPS=gemm` (fast build, 104 TUs) or `-DGEMMUL8_OPS=all` (all 12 BLAS-3 operations), and both `INT8` and `FP8` Ozaki-II backends.
   - Builds `gemmul8.lib` (static library) cleanly without Linux-only `LD_PRELOAD` hooks (`dlopen`/`dlsym`) or `amd_smi`.
2. **MSVC C++ ABI symbol-mangling fix** ([`src/oz2/undo_scaling/undo_scaling.hpp`](src/oz2/undo_scaling/undo_scaling.hpp)):
   - Matched top-level `const` pointer qualifiers on `gemmul8::undo_scaling::undo_scaling(...)` between `undo_scaling_declaration.hpp` and `undo_scaling.hpp` (MSVC ABI encodes top-level `const` on pointer parameters in mangled names, unlike Itanium ABI on Linux).
3. **Windows header guard for `amd_smi` / `hiprand`** ([`test/common/self_hipify.hpp`](test/common/self_hipify.hpp)):
   - Guards `#include <amd_smi/amdsmi.h>` and `getWatt` helpers behind `!defined(_WIN32) && __has_include(<amd_smi/amdsmi.h>)` so samples and benchmarks build out of the box on Windows.
4. **One-command Windows HIP build script & RX 9070 benchmark**:
   - [`build_windows_hip.bat`](build_windows_hip.bat)
   - [`benchmarks/bench_rx9070.cu`](benchmarks/bench_rx9070.cu) and measured results in [`benchmarks/results_rx9070_win_rocm102.json`](benchmarks/results_rx9070_win_rocm102.json).

---

## Prerequisites (Windows 11 + AMD ROCm HIP)

- **Visual Studio 2022 or 2026 Build Tools** (`Desktop development with C++`)
- **CMake >= 3.24** and **Ninja**
- **AMD ROCm Windows SDK** (e.g., TheRock ROCm 10.2 `_rocm_sdk_devel` containing `lib\llvm\bin\clang++.exe`, `amdhip64.lib`, `hipblas.lib`, and `libhipblaslt.dll.a`)

> **Note:** On RDNA 4 (RX 9070 / RX 9070 XT), target `gfx1201` (not `gfx1200`). Avoid legacy ROCm 7.2 Windows installs whose VMM/hipBLASLt libraries are incomplete; use a ROCm SDK with `lib/llvm/bin/clang++.exe` and `lib/cmake/hipblaslt`.

---

## Quick Build (Windows PowerShell / CMD)

```bat
REM Fast GEMM-only build (INT8 + FP8, 104 TUs)
set GEMMUL8_ROCM_PATH=D:\path\to\_rocm_sdk_devel
build_windows_hip.bat gfx1201 gemm

REM Full library build (all 12 BLAS-3 ops: gemm, symm, syrk, syr2k, syrkx, hemm, herk, her2k, herkx, trmm, trsm, trtrmm)
build_windows_hip.bat gfx1201 all
```

### Run Samples & Benchmark

Ensure `%GEMMUL8_ROCM_PATH%\bin` is first on `PATH` so the matching `amdhip64.dll` / `hipblas.dll` / `libhipblaslt.dll` are loaded:

```powershell
$env:PATH = "$env:GEMMUL8_ROCM_PATH\bin;" + $env:PATH
.\build-win-hip-gfx1201-gemm\sample_dgemm_int8.exe
.\build-win-hip-gfx1201-gemm\sample_dgemm_fp8.exe
.\build-win-hip-gfx1201-gemm\bench_rx9070.exe --json results.json
```

Both official samples produce **`error = 0.000000e+00`** on Windows 11 + RX 9070 (`gfx1201`).

---

## Measured Benchmark Results: AMD Radeon RX 9070 (`gfx1201`)

Measured on **AMD Radeon RX 9070 16 GB (`gfx1201`, 28 CUs)**, Ryzen 7 9800X3D, Windows 11, TheRock ROCm 10.2 (`hipBLAS` + `hipBLASLt`, 64 MiB BLAS workspace, median of repeated GPU-event timings). Inputs use realistic varied-exponent Gaussian data `(N(0,1) * exp(0.5 * N(0,1)))`.

### 1. Native `hipBLAS` / `hipBLASLt` Throughput Baseline

| Shape (`M×N×K`) | Native FP64 (`DGEMM`) | Native FP32 (`SGEMM`) | Native FP16 (`WMMA`) | Native FP8 E4M3 (`WMMA`) | Native INT8 (`hipBLASLt`) | Native INT8 (`hipBLAS`) |
|---|---:|---:|---:|---:|---:|---:|
| `1024×1024×1024` | 0.26 TFLOPS | 6.36 TFLOPS | 27.71 TFLOPS | 49.68 TFLOPS | 38.76 TOPS | 39.19 TOPS |
| `2048×2048×2048` | 0.47 TFLOPS | 12.95 TFLOPS | 108.36 TFLOPS | 197.02 TFLOPS | 186.33 TOPS | 186.13 TOPS |
| `4096×4096×4096` | 0.61 TFLOPS | 12.44 TFLOPS | 136.76 TFLOPS | 268.69 TFLOPS | 265.58 TOPS | **273.98 TOPS** |
| `8192×8192×8192` | 0.65 TFLOPS | 13.92 TFLOPS | 87.68 TFLOPS | 231.30 TFLOPS | **235.37 TOPS** | 234.85 TOPS |
| `512×4096×4096` (Prefill) | 0.50 TFLOPS | 14.05 TFLOPS | 72.39 TFLOPS | 138.98 TFLOPS | **140.47 TOPS** | 133.38 TOPS |
| `2048×4096×4096` (Prefill) | 0.62 TFLOPS | 15.38 TFLOPS | 128.60 TFLOPS | 240.66 TFLOPS | **246.17 TOPS** | 239.76 TOPS |

### 2. GEMMul8 `DGEMM` (FP64 Emulation) — `4096×4096×4096` & `8192×8192×8192`

Native FP64 on RX 9070 is **0.61 TFLOPS** (`4096³`) / **0.65 TFLOPS** (`8192³`).

| Method | `num_moduli` | `fastmode` | `4096³` TFLOPS (Speedup vs FP64) | `4096³` Frob Rel Err | `8192³` TFLOPS (Speedup vs FP64) | `8192³` Frob Rel Err |
|---|---:|---:|---:|---:|---:|---:|
| `gemmLt_INT8` | 10 | `false` | 9.03 TF (**14.8×**) | `1.71e-10` | 10.82 TF (**16.6×**) | `2.16e-10` |
| `gemmLt_INT8` | 12 | `false` | 8.87 TF (**14.5×**) | `7.02e-13` | 9.36 TF (**14.4×**) | `8.45e-13` |
| `gemmLt_INT8` | 14 | `false` | 7.49 TF (**12.3×**) | `3.38e-15` | 7.85 TF (**12.1×**) | `6.10e-15` |
| `gemmLt_INT8` | 15 | `false` | 7.07 TF (**11.6×**) | `2.14e-15` | 7.36 TF (**11.3×**) | `3.03e-15` |
| **`gemmLt_INT8`** | **15** | **`true`** | **7.54 TF (12.3×)** | **`2.14e-15`** | **8.00 TF (12.3×)** | **`3.02e-15`** |
| `gemmLt_FP8` | 12 | `false` | 3.58 TF (5.9×) | `2.13e-15` | 3.02 TF (4.7×) | `3.02e-15` |
| `gemmLt_FP8` | 15 | `true` | 2.86 TF (4.7×) | `2.13e-15` | 2.54 TF (3.9×) | `3.02e-15` |

### 3. GEMMul8 `SGEMM` (FP32 Emulation) — Break-Even vs Native FP32

Native FP32 on RX 9070 is **12.44 TFLOPS** (`4096³`) / **15.38 TFLOPS** (`2048×4096×4096`).

| Method | `num_moduli` | `fastmode` | `4096³` TFLOPS (vs FP32) | `4096³` Frob Rel Err | `2048×4096×4096` TFLOPS (vs FP32) | `2048×4096×4096` Frob Rel Err |
|---|---:|---:|---:|---:|---:|---:|
| `gemmLt_INT8` | 4 | `true` | 28.24 TF (**2.27×**) | `1.45e-3` | 28.71 TF (**1.87×**) | `1.45e-3` |
| `gemmLt_INT8` | 5 | `true` | 24.48 TF (**1.97×**) | `9.12e-5` | 24.68 TF (**1.60×**) | `9.12e-5` |
| `gemmLt_INT8` | 6 | `true` | 20.86 TF (**1.68×**) | `6.25e-6` | 20.84 TF (**1.35×**) | `6.25e-6` |
| **`gemmLt_INT8`** | **7** | **`true`** | **18.07 TF (1.45×)** | **`1.25e-6`** | **18.18 TF (1.18×)** | **`1.26e-6`** |
| `gemmLt_INT8` | 7 | `false` | 15.64 TF (**1.26×**) | `1.30e-6` | 15.47 TF (**1.01×**) | `1.30e-6` |
| `gemmLt_INT8` | 8 | `false` | 13.92 TF (**1.12×**) | `1.14e-6` | 13.98 TF (0.91×) | `1.14e-6` |
| `gemmLt_INT8` | 9 | `false` | 11.94 TF (0.96×) | `1.14e-6` | 11.78 TF (0.77×) | `1.14e-6` |
| `gemmLt_FP8` | 5 | `true` | 11.58 TF (0.93×) | `1.18e-6` | 11.61 TF (0.75×) | `1.18e-6` |

### Key Takeaways on RX 9070 (`gfx1201`)

- **Full-precision `DGEMM` emulation is 12.3× faster than native FP64** (`8.00 TFLOPS` vs `0.65 TFLOPS` at `8192³`, `frob_rel_err = 3.02e-15`).
- **Full-precision `SGEMM` emulation beats native FP32** (`18.1–20.9 TFLOPS` vs `12.4–15.4 TFLOPS` at `m=6..7, fastmode=true`, `frob_rel_err ~ 1e-6`). Break-even vs native FP32 (`fastmode=false`) is **`num_moduli = 8`** at `4096³`/`8192³` and **`num_moduli = 7`** at `2048×4096×4096`.
- **`INT8` Ozaki-II is 2×–2.8× faster than `FP8` Ozaki-II on RDNA 4**, even though raw `hipBLASLt FP8` (268.7 TFLOPS) and `hipBLASLt INT8` (265.6–274.0 TOPS) have nearly identical peak throughput, because INT8 provides 7-bit mantissa + exact 31-bit INT32 accumulation (far fewer k-blocking reductions and bit-planes).
