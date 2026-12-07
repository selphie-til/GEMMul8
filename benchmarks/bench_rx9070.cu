// Phase 1 RX 9070 (gfx1201) Benchmark: Native hipBLAS/hipBLASLt vs GEMMul8 (INT8 & FP8 Ozaki-II)
// Builds on Windows 11 + ROCm HIP (TheRock / ROCm SDK) and Linux HIP/CUDA via CMake.

#include "include/gemmul8.hpp"
#include "test/common/self_hipify.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(__HIPCC__)
    #include <hip/hip_fp16.h>
    #include <hip/hip_fp8.h>
#else
    #include <cuda_fp16.h>
    #include <cuda_fp8.h>
#endif

namespace {

#define CHECK_GPU(expr)                                                                                 \
    do {                                                                                                \
        auto _st = (expr);                                                                              \
        if (_st != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "GPU error at %s:%d: %s (%d)\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(_st), int(_st));                                            \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

#define CHECK_BLAS(expr)                                                                                \
    do {                                                                                                \
        auto _st = (expr);                                                                              \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                             \
            std::fprintf(stderr, "BLAS error at %s:%d: status=%d\n", __FILE__, __LINE__, int(_st));     \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

struct Shape {
    std::string label;
    std::string group;
    int m;
    int n;
    int k;
};

struct BenchRow {
    std::string shape_label;
    std::string group;
    int m = 0, n = 0, k = 0;
    std::string category;     // "native" | "gemmul8_dgemm" | "gemmul8_sgemm"
    std::string method;       // e.g. "hipBLAS_FP64", "hipBLASLt_INT8", "gemmLt_FP8"
    int num_moduli = 0;
    bool fastmode  = false;
    bool supported = true;
    double median_ms = 0.0;
    double min_ms    = 0.0;
    double tflops    = 0.0;
    double frob_rel_err = 0.0;
    double max_rel_err  = 0.0;
};

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

template <typename Fn>
void time_kernel(cudaStream_t stream, int warmup, int iters, Fn &&fn, double &out_median_ms, double &out_min_ms) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    CHECK_GPU(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CHECK_GPU(cudaEventCreate(&ev0));
    CHECK_GPU(cudaEventCreate(&ev1));

    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_GPU(cudaEventRecord(ev0, stream));
        fn();
        CHECK_GPU(cudaEventRecord(ev1, stream));
        CHECK_GPU(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_GPU(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(double(ms));
    }

    CHECK_GPU(cudaEventDestroy(ev0));
    CHECK_GPU(cudaEventDestroy(ev1));

    out_median_ms = median_vec(times);
    out_min_ms    = *std::min_element(times.begin(), times.end());
}

void compute_errors_f64(const std::vector<double> &ref, const std::vector<double> &got,
                        double &frob_rel, double &max_rel) {
    double diff_sq = 0.0;
    double ref_sq  = 0.0;
    double mrel    = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i];
        double d = got[i] - r;
        diff_sq += d * d;
        ref_sq  += r * r;
        double denom = std::max(std::abs(r), 1e-30);
        double rel   = std::abs(d) / denom;
        if (rel > mrel) mrel = rel;
    }
    frob_rel = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : 0.0;
    max_rel  = mrel;
}

void compute_errors_f32(const std::vector<float> &ref, const std::vector<float> &got,
                        double &frob_rel, double &max_rel) {
    double diff_sq = 0.0;
    double ref_sq  = 0.0;
    double mrel    = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = double(ref[i]);
        double d = double(got[i]) - r;
        diff_sq += d * d;
        ref_sq  += r * r;
        double denom = std::max(std::abs(r), 1e-12);
        double rel   = std::abs(d) / denom;
        if (rel > mrel) mrel = rel;
    }
    frob_rel = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : 0.0;
    max_rel  = mrel;
}

// Run a raw hipBLASLt/cuBLASLt TN matmul benchmark (A: KxM transposed, B: KxN, C: MxN)
bool bench_raw_lt_tn(
    cublasLtHandle_t lt,
    cudaStream_t stream,
    void *dWs, size_t wsBytes,
    int m, int n, int k,
    cudaDataType_t typeAB,
    cudaDataType_t typeCD,
    cublasComputeType_t compType,
    bool isFP8,
    const void *dA, const void *dB, void *dC,
    int warmup, int iters,
    double &out_median_ms, double &out_min_ms)
{
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    auto cleanup = [&]() {
        if (pref)  cublasLtMatmulPreferenceDestroy(pref);
        if (cDesc) cublasLtMatrixLayoutDestroy(cDesc);
        if (bDesc) cublasLtMatrixLayoutDestroy(bDesc);
        if (aDesc) cublasLtMatrixLayoutDestroy(aDesc);
        if (opDesc) cublasLtMatmulDescDestroy(opDesc);
    };

    if (cublasLtMatmulDescCreate(&opDesc, compType, typeCD) != CUBLAS_STATUS_SUCCESS) {
        cleanup(); return false;
    }
    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    if (isFP8) {
#if defined(__HIPCC__)
        int32_t smode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
        cublasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
#endif
    }

    if (cublasLtMatrixLayoutCreate(&aDesc, typeAB, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&bDesc, typeAB, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&cDesc, typeCD, m, n, m) != CUBLAS_STATUS_SUCCESS) {
        cleanup(); return false;
    }

    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        cleanup(); return false;
    }
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes));

    constexpr int kMaxCand = 8;
    cublasLtMatmulHeuristicResult_t cands[kMaxCand]{};
    int returned = 0;
    auto qst = cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, kMaxCand, cands, &returned);
    if (qst != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        cleanup(); return false;
    }

    int chosen = -1;
    for (int i = 0; i < std::min(returned, kMaxCand); ++i) {
        if (cands[i].state == CUBLAS_STATUS_SUCCESS && cands[i].workspaceSize <= wsBytes) {
            chosen = i;
            break;
        }
    }
    if (chosen < 0) {
        cleanup(); return false;
    }

    float alphaF = 1.0f, betaF = 0.0f;
    int32_t alphaI = 1, betaI = 0;
    const void *pAlpha = (typeCD == CUDA_R_32I) ? static_cast<const void *>(&alphaI) : static_cast<const void *>(&alphaF);
    const void *pBeta  = (typeCD == CUDA_R_32I) ? static_cast<const void *>(&betaI)  : static_cast<const void *>(&betaF);

    // Dry-run once to ensure execution succeeds
    auto st0 = cublasLtMatmul(lt, opDesc, pAlpha, dA, aDesc, dB, bDesc, pBeta, dC, cDesc, dC, cDesc,
                              &cands[chosen].algo, dWs, cands[chosen].workspaceSize, stream);
    if (st0 != CUBLAS_STATUS_SUCCESS) {
        cleanup(); return false;
    }
    CHECK_GPU(cudaStreamSynchronize(stream));

    time_kernel(stream, warmup, iters, [&]() {
        CHECK_BLAS(cublasLtMatmul(lt, opDesc, pAlpha, dA, aDesc, dB, bDesc, pBeta, dC, cDesc, dC, cDesc,
                                  &cands[chosen].algo, dWs, cands[chosen].workspaceSize, stream));
    }, out_median_ms, out_min_ms);

    cleanup();
    return true;
}

void write_json(const std::string &path,
                const std::string &gpu_name,
                const std::string &arch_name,
                int cu_count,
                size_t vram_bytes,
                int hip_runtime_ver,
                const std::vector<BenchRow> &rows) {
    std::ofstream ofs(path);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open JSON output path: %s\n", path.c_str());
        return;
    }
    ofs << std::setprecision(8);
    ofs << "{\n";
    ofs << "  \"device\": {\n";
    ofs << "    \"name\": \"" << gpu_name << "\",\n";
    ofs << "    \"arch\": \"" << arch_name << "\",\n";
    ofs << "    \"cu_count\": " << cu_count << ",\n";
    ofs << "    \"vram_bytes\": " << vram_bytes << ",\n";
    ofs << "    \"runtime_version\": " << hip_runtime_ver << "\n";
    ofs << "  },\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto &r = rows[i];
        ofs << "    {"
            << "\"shape\": \"" << r.shape_label << "\", "
            << "\"group\": \"" << r.group << "\", "
            << "\"m\": " << r.m << ", \"n\": " << r.n << ", \"k\": " << r.k << ", "
            << "\"category\": \"" << r.category << "\", "
            << "\"method\": \"" << r.method << "\", "
            << "\"num_moduli\": " << r.num_moduli << ", "
            << "\"fastmode\": " << (r.fastmode ? "true" : "false") << ", "
            << "\"supported\": " << (r.supported ? "true" : "false") << ", "
            << "\"median_ms\": " << r.median_ms << ", "
            << "\"min_ms\": " << r.min_ms << ", "
            << "\"tflops\": " << r.tflops << ", "
            << "\"frob_rel_err\": " << r.frob_rel_err << ", "
            << "\"max_rel_err\": " << r.max_rel_err
            << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
}

} // namespace

int main(int argc, char **argv) {
    std::string json_path;
    bool quick_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else if (std::strcmp(argv[i], "--quick") == 0) {
            quick_mode = true;
        }
    }

    CHECK_GPU(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_GPU(cudaGetDeviceProperties(&prop, 0));
    int rt_ver = 0;
    CHECK_GPU(cudaRuntimeGetVersion(&rt_ver));

#if defined(__HIPCC__)
    std::string arch_name = prop.gcnArchName;
#else
    std::string arch_name = "sm_" + std::to_string(prop.major * 10 + prop.minor);
#endif

    std::printf("================================================================================\n");
    std::printf(" GEMMul8 Windows Benchmark (RX 9070 / HIP-ROCm)\n");
    std::printf(" Device : %s (%s), CUs=%d, VRAM=%.2f GiB, Runtime=%d\n",
                prop.name, arch_name.c_str(), prop.multiProcessorCount,
                double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0), rt_ver);
    std::printf("================================================================================\n\n");

    cudaStream_t stream = nullptr;
    CHECK_GPU(cudaStreamCreate(&stream));

    cublasHandle_t blas = nullptr;
    CHECK_BLAS(cublasCreate(&blas));
    CHECK_BLAS(cublasSetStream(blas, stream));

    cublasLtHandle_t lt = nullptr;
    CHECK_BLAS(cublasLtCreate(&lt));

    // Allocate 64 MiB BLAS/Lt scratch workspace (GEMMul8 recommends >= 32 MiB)
    const size_t blas_ws_bytes = size_t(64) << 20;
    void *dBlasWs = nullptr;
    CHECK_GPU(cudaMalloc(&dBlasWs, blas_ws_bytes));
    CHECK_BLAS(cublasSetWorkspace(blas, dBlasWs, blas_ws_bytes));

    std::vector<Shape> shapes;
    if (quick_mode) {
        shapes = {
            {"1024x1024x1024", "square", 1024, 1024, 1024},
            {"4096x4096x4096", "square", 4096, 4096, 4096},
            {"512x4096x4096",  "llm_prefill", 512, 4096, 4096},
        };
    } else {
        shapes = {
            {"1024x1024x1024", "square",      1024, 1024, 1024},
            {"2048x2048x2048", "square",      2048, 2048, 2048},
            {"4096x4096x4096", "square",      4096, 4096, 4096},
            {"8192x8192x8192", "square",      8192, 8192, 8192},
            {"512x4096x4096",  "llm_prefill",  512, 4096, 4096},
            {"2048x4096x4096", "llm_prefill", 2048, 4096, 4096},
            {"2048x2048x8192", "llm_prefill", 2048, 2048, 8192},
            {"512x8192x2048",  "llm_prefill",  512, 8192, 2048},
        };
    }

    const std::vector<int> dgemm_moduli_full = {8, 10, 12, 14, 15, 16, 18};
    const std::vector<int> sgemm_moduli_full = {2, 3, 4, 5, 6, 7, 8, 9};

    std::vector<BenchRow> all_rows;
    std::mt19937_64 rng(42);
    std::normal_distribution<double> normal01(0.0, 1.0);

    for (const auto &sh : shapes) {
        const int m = sh.m, n = sh.n, k = sh.k;
        const double flops = 2.0 * double(m) * double(n) * double(k);
        const int warmup = (flops >= 1e11) ? 2 : 5;
        const int iters  = (flops >= 5e11) ? 5 : ((flops >= 1e11) ? 8 : 15);

        std::printf("--- Shape %s (%s, M=%d, N=%d, K=%d, iters=%d) ---\n",
                    sh.label.c_str(), sh.group.c_str(), m, n, k, iters);

        // Generate realistic host data with moderate dynamic range: (U - 0.5) * exp(0.5 * N(0,1))
        const size_t szA = size_t(m) * k;
        const size_t szB = size_t(k) * n;
        const size_t szC = size_t(m) * n;

        std::vector<double> hAd(szA), hBd(szB), hCd_ref(szC), hCd_got(szC);
        std::vector<float>  hAf(szA), hBf(szB), hCf_ref(szC), hCf_got(szC);
        const double inv_sqrt_k = 1.0 / std::sqrt(double(k));
        for (size_t i = 0; i < szA; ++i) {
            double v = normal01(rng) * std::exp(0.5 * normal01(rng)) * inv_sqrt_k;
            hAd[i] = v;
            hAf[i] = float(v);
        }
        for (size_t i = 0; i < szB; ++i) {
            double v = normal01(rng) * std::exp(0.5 * normal01(rng));
            hBd[i] = v;
            hBf[i] = float(v);
        }

        // Allocate device buffers
        double *dAd = nullptr, *dBd = nullptr, *dCd = nullptr;
        float  *dAf = nullptr, *dBf = nullptr, *dCf = nullptr;
        CHECK_GPU(cudaMalloc(&dAd, szA * sizeof(double)));
        CHECK_GPU(cudaMalloc(&dBd, szB * sizeof(double)));
        CHECK_GPU(cudaMalloc(&dCd, szC * sizeof(double)));
        CHECK_GPU(cudaMalloc(&dAf, szA * sizeof(float)));
        CHECK_GPU(cudaMalloc(&dBf, szB * sizeof(float)));
        CHECK_GPU(cudaMalloc(&dCf, szC * sizeof(float)));

        CHECK_GPU(cudaMemcpy(dAd, hAd.data(), szA * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_GPU(cudaMemcpy(dBd, hBd.data(), szB * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_GPU(cudaMemcpy(dAf, hAf.data(), szA * sizeof(float),  cudaMemcpyHostToDevice));
        CHECK_GPU(cudaMemcpy(dBf, hBf.data(), szB * sizeof(float),  cudaMemcpyHostToDevice));

        // 1) Native hipBLAS FP64 (DGEMM)
        {
            const double alpha = 1.0, beta = 0.0;
            double med = 0.0, mn = 0.0;
            // For 8192^3 on 1.13 TFLOPS FP64 (~970 ms per iter), keep iters modest so total bench stays fast
            int fp64_warmup = (flops >= 5e11) ? 1 : warmup;
            int fp64_iters  = (flops >= 5e11) ? 2 : ((flops >= 1e11) ? 3 : iters);
            time_kernel(stream, fp64_warmup, fp64_iters, [&]() {
                CHECK_BLAS(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                                       &alpha, dAd, m, dBd, k, &beta, dCd, m));
            }, med, mn);
            CHECK_GPU(cudaMemcpy(hCd_ref.data(), dCd, szC * sizeof(double), cudaMemcpyDeviceToHost));
            double tflops = (flops / (med * 1e-3)) * 1e-12;
            std::printf("  [Native] hipBLAS FP64 (DGEMM)      : %8.3f ms  | %7.2f TFLOPS\n", med, tflops);
            all_rows.push_back({sh.label, sh.group, m, n, k, "native", "hipBLAS_FP64", 0, false, true, med, mn, tflops, 0.0, 0.0});
        }

        // 2) Native hipBLAS FP32 (SGEMM)
        double native_fp32_tflops = 0.0;
        {
            const float alpha = 1.0f, beta = 0.0f;
            double med = 0.0, mn = 0.0;
            time_kernel(stream, warmup, iters, [&]() {
                CHECK_BLAS(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                                       &alpha, dAf, m, dBf, k, &beta, dCf, m));
            }, med, mn);
            CHECK_GPU(cudaMemcpy(hCf_ref.data(), dCf, szC * sizeof(float), cudaMemcpyDeviceToHost));
            double tflops = (flops / (med * 1e-3)) * 1e-12;
            native_fp32_tflops = tflops;
            std::printf("  [Native] hipBLAS FP32 (SGEMM)      : %8.3f ms  | %7.2f TFLOPS\n", med, tflops);
            all_rows.push_back({sh.label, sh.group, m, n, k, "native", "hipBLAS_FP32", 0, false, true, med, mn, tflops, 0.0, 0.0});
        }

        // 3) Native hipBLASLt FP16 (FP16 inputs -> FP32 accum/out, TN)
        {
            void *dAh = nullptr, *dBh = nullptr;
            CHECK_GPU(cudaMalloc(&dAh, szA * 2));
            CHECK_GPU(cudaMalloc(&dBh, szB * 2));
            CHECK_GPU(cudaMemsetAsync(dAh, 0x3C, szA * 2, stream));
            CHECK_GPU(cudaMemsetAsync(dBh, 0x3C, szB * 2, stream));
            double med = 0.0, mn = 0.0;
#if defined(__HIPCC__)
            auto fp16_type = HIP_R_16F;
#else
            auto fp16_type = CUDA_R_16F;
#endif
            bool ok = bench_raw_lt_tn(lt, stream, dBlasWs, blas_ws_bytes, m, n, k,
                                      fp16_type, CUDA_R_32F, CUBLAS_COMPUTE_32F, false,
                                      dAh, dBh, dCf, warmup, iters, med, mn);
            double tflops = ok ? (flops / (med * 1e-3)) * 1e-12 : 0.0;
            std::printf("  [Native] hipBLASLt FP16 (WMMA)     : %8.3f ms  | %7.2f TFLOPS%s\n",
                        med, tflops, ok ? "" : " [UNSUPPORTED]");
            all_rows.push_back({sh.label, sh.group, m, n, k, "native", "hipBLASLt_FP16", 0, false, ok, med, mn, tflops, 0.0, 0.0});
            CHECK_GPU(cudaFree(dBh));
            CHECK_GPU(cudaFree(dAh));
        }

        // 4) Native hipBLASLt FP8 E4M3 (FP8 -> FP32 accum/out, TN)
        {
            void *dA8 = nullptr, *dB8 = nullptr;
            CHECK_GPU(cudaMalloc(&dA8, szA));
            CHECK_GPU(cudaMalloc(&dB8, szB));
            CHECK_GPU(cudaMemsetAsync(dA8, 0x38, szA, stream));
            CHECK_GPU(cudaMemsetAsync(dB8, 0x38, szB, stream));
            double med = 0.0, mn = 0.0;
#if defined(__HIPCC__)
            auto fp8_type = HIP_R_8F_E4M3;
#else
            auto fp8_type = CUDA_R_8F_E4M3;
#endif
            bool ok = bench_raw_lt_tn(lt, stream, dBlasWs, blas_ws_bytes, m, n, k,
                                      fp8_type, CUDA_R_32F, CUBLAS_COMPUTE_32F, true,
                                      dA8, dB8, dCf, warmup, iters, med, mn);
            double tflops = ok ? (flops / (med * 1e-3)) * 1e-12 : 0.0;
            std::printf("  [Native] hipBLASLt FP8 E4M3 (WMMA) : %8.3f ms  | %7.2f TFLOPS%s\n",
                        med, tflops, ok ? "" : " [UNSUPPORTED]");
            all_rows.push_back({sh.label, sh.group, m, n, k, "native", "hipBLASLt_FP8", 0, false, ok, med, mn, tflops, 0.0, 0.0});
            CHECK_GPU(cudaFree(dB8));
            CHECK_GPU(cudaFree(dA8));
        }

        // 5) Native hipBLASLt INT8 (I8 -> I32 accum/out, TN) + hipBLAS INT8 (TN)
        {
            void *dA8 = nullptr, *dB8 = nullptr, *dCi = nullptr;
            CHECK_GPU(cudaMalloc(&dA8, szA));
            CHECK_GPU(cudaMalloc(&dB8, szB));
            CHECK_GPU(cudaMalloc(&dCi, szC * sizeof(int32_t)));
            CHECK_GPU(cudaMemsetAsync(dA8, 1, szA, stream));
            CHECK_GPU(cudaMemsetAsync(dB8, 1, szB, stream));

            double med = 0.0, mn = 0.0;
            bool ok = bench_raw_lt_tn(lt, stream, dBlasWs, blas_ws_bytes, m, n, k,
                                      CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, false,
                                      dA8, dB8, dCi, warmup, iters, med, mn);
            double tops = ok ? (flops / (med * 1e-3)) * 1e-12 : 0.0;
            std::printf("  [Native] hipBLASLt INT8 (WMMA)     : %8.3f ms  | %7.2f TOPS%s\n",
                        med, tops, ok ? "" : " [UNSUPPORTED]");
            all_rows.push_back({sh.label, sh.group, m, n, k, "native", "hipBLASLt_INT8", 0, false, ok, med, mn, tops, 0.0, 0.0});

            // Also measure hipBLAS GemmEx INT8 TN (what gemmul8::gemm uses)
            int32_t alphaI = 1, betaI = 0;
            double med_b = 0.0, mn_b = 0.0;
            auto st_b = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
                                     &alphaI, dA8, CUDA_R_8I, k, dB8, CUDA_R_8I, k,
                                     &betaI, dCi, CUDA_R_32I, m, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
            bool ok_b = (st_b == CUBLAS_STATUS_SUCCESS);
            if (ok_b) {
                CHECK_GPU(cudaStreamSynchronize(stream));
                time_kernel(stream, warmup, iters, [&]() {
                    CHECK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
                                            &alphaI, dA8, CUDA_R_8I, k, dB8, CUDA_R_8I, k,
                                            &betaI, dCi, CUDA_R_32I, m, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
                }, med_b, mn_b);
            }
            double tops_b = ok_b ? (flops / (med_b * 1e-3)) * 1e-12 : 0.0;
            std::printf("  [Native] hipBLAS   INT8 (GemmEx)   : %8.3f ms  | %7.2f TOPS%s\n",
                        med_b, tops_b, ok_b ? "" : " [UNSUPPORTED]");
            all_rows.push_back({sh.label, sh.group, m, n, k, "native", "hipBLAS_INT8", 0, false, ok_b, med_b, mn_b, tops_b, 0.0, 0.0});

            CHECK_GPU(cudaFree(dCi));
            CHECK_GPU(cudaFree(dB8));
            CHECK_GPU(cudaFree(dA8));
        }

        // Helper for GEMMul8 workspace allocation with memory-saving cap if needed (RX 9070 has 16 GiB VRAM)
        const size_t max_ws_budget = size_t(8) << 30; // 8 GiB max workspace to avoid WDDM spill
        gemmul8::set_max_worksize(blas, max_ws_budget);
        gemmul8::set_max_worksizeLt(lt, max_ws_budget);

        // 6) GEMMul8 DGEMM Emulation
        const auto &dmod_list = (sh.label == "8192x8192x8192")
            ? std::vector<int>{10, 12, 14, 15, 16, 18}
            : dgemm_moduli_full;

        auto run_dgemm = [&](const std::string &method_name, int backend_kind, int num_moduli, bool fastmode) {
            const double alpha = 1.0, beta = 0.0;
            size_t lwork = 0;
            if (backend_kind == 0) {
                auto r = gemmul8::gemm<gemmul8::Backend::INT8>(
                    blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAd, m, dBd, k, &beta, dCd, m,
                    num_moduli, fastmode, nullptr);
                lwork = size_t(r[0]);
            } else if (backend_kind == 1) {
                auto r = gemmul8::gemmLt<gemmul8::Backend::INT8>(
                    lt, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAd, m, dBd, k, &beta, dCd, m,
                    num_moduli, fastmode, nullptr, nullptr, nullptr, false, false, false, false, stream);
                lwork = size_t(r[0]);
            } else {
                auto r = gemmul8::gemmLt<gemmul8::Backend::FP8>(
                    lt, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAd, m, dBd, k, &beta, dCd, m,
                    num_moduli, fastmode, nullptr, nullptr, nullptr, false, false, false, false, stream);
                lwork = size_t(r[0]);
            }

            bool mem_save = (lwork > max_ws_budget);
            gemmul8::set_memory_saving(blas, mem_save);
            gemmul8::set_memory_savingLt(lt, mem_save);
            size_t alloc_ws = mem_save ? max_ws_budget : lwork;

            void *dWork = nullptr;
            if (cudaMalloc(&dWork, alloc_ws) != cudaSuccess) {
                std::printf("  [DGEMM]  %-18s m=%2d fast=%d : OOM (req %.1f MiB)\n",
                            method_name.c_str(), num_moduli, int(fastmode), double(alloc_ws) / 1048576.0);
                all_rows.push_back({sh.label, sh.group, m, n, k, "gemmul8_dgemm", method_name, num_moduli, fastmode, false, 0, 0, 0, 0, 0});
                return;
            }

            double med = 0.0, mn = 0.0;
            time_kernel(stream, warmup, iters, [&]() {
                if (backend_kind == 0) {
                    gemmul8::gemm<gemmul8::Backend::INT8>(
                        blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAd, m, dBd, k, &beta, dCd, m,
                        num_moduli, fastmode, dWork);
                } else if (backend_kind == 1) {
                    gemmul8::gemmLt<gemmul8::Backend::INT8>(
                        lt, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAd, m, dBd, k, &beta, dCd, m,
                        num_moduli, fastmode, dWork, nullptr, nullptr, false, false, false, false, stream);
                } else {
                    gemmul8::gemmLt<gemmul8::Backend::FP8>(
                        lt, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAd, m, dBd, k, &beta, dCd, m,
                        num_moduli, fastmode, dWork, nullptr, nullptr, false, false, false, false, stream);
                }
            }, med, mn);

            CHECK_GPU(cudaMemcpy(hCd_got.data(), dCd, szC * sizeof(double), cudaMemcpyDeviceToHost));
            CHECK_GPU(cudaFree(dWork));

            double frob_rel = 0.0, max_rel = 0.0;
            compute_errors_f64(hCd_ref, hCd_got, frob_rel, max_rel);
            double tflops = (flops / (med * 1e-3)) * 1e-12;
            std::printf("  [DGEMM]  %-18s m=%2d fast=%d : %8.3f ms  | %7.2f TFLOPS | frob=%.2e max=%.2e\n",
                        method_name.c_str(), num_moduli, int(fastmode), med, tflops, frob_rel, max_rel);
            all_rows.push_back({sh.label, sh.group, m, n, k, "gemmul8_dgemm", method_name, num_moduli, fastmode, true, med, mn, tflops, frob_rel, max_rel});
        };

        // Run DGEMM sweep on square shapes (and 2048x4096x4096)
        if (sh.group == "square" || sh.label == "2048x4096x4096") {
            for (int mod : dmod_list) {
                run_dgemm("gemmLt_INT8", 1, mod, false);
                run_dgemm("gemmLt_FP8",  2, mod, false);
            }
            // Also check gemm (hipBLAS) INT8 and fastmode=true at m=14,15
            run_dgemm("gemm_INT8",   0, 15, false);
            run_dgemm("gemmLt_INT8", 1, 15, true);
            run_dgemm("gemmLt_FP8",  2, 15, true);
        }

        // 7) GEMMul8 SGEMM Emulation
        auto run_sgemm = [&](const std::string &method_name, int backend_kind, int num_moduli, bool fastmode) {
            const float alpha = 1.0f, beta = 0.0f;
            size_t lwork = 0;
            if (backend_kind == 0) {
                auto r = gemmul8::gemm<gemmul8::Backend::INT8>(
                    blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAf, m, dBf, k, &beta, dCf, m,
                    num_moduli, fastmode, nullptr);
                lwork = size_t(r[0]);
            } else if (backend_kind == 1) {
                auto r = gemmul8::gemmLt<gemmul8::Backend::INT8>(
                    lt, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAf, m, dBf, k, &beta, dCf, m,
                    num_moduli, fastmode, nullptr, nullptr, nullptr, false, false, false, false, stream);
                lwork = size_t(r[0]);
            } else {
                auto r = gemmul8::gemmLt<gemmul8::Backend::FP8>(
                    lt, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAf, m, dBf, k, &beta, dCf, m,
                    num_moduli, fastmode, nullptr, nullptr, nullptr, false, false, false, false, stream);
                lwork = size_t(r[0]);
            }

            bool mem_save = (lwork > max_ws_budget);
            gemmul8::set_memory_saving(blas, mem_save);
            gemmul8::set_memory_savingLt(lt, mem_save);
            size_t alloc_ws = mem_save ? max_ws_budget : lwork;

            void *dWork = nullptr;
            if (cudaMalloc(&dWork, alloc_ws) != cudaSuccess) {
                std::printf("  [SGEMM]  %-18s m=%2d fast=%d : OOM (req %.1f MiB)\n",
                            method_name.c_str(), num_moduli, int(fastmode), double(alloc_ws) / 1048576.0);
                all_rows.push_back({sh.label, sh.group, m, n, k, "gemmul8_sgemm", method_name, num_moduli, fastmode, false, 0, 0, 0, 0, 0});
                return;
            }

            double med = 0.0, mn = 0.0;
            time_kernel(stream, warmup, iters, [&]() {
                if (backend_kind == 0) {
                    gemmul8::gemm<gemmul8::Backend::INT8>(
                        blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAf, m, dBf, k, &beta, dCf, m,
                        num_moduli, fastmode, dWork);
                } else if (backend_kind == 1) {
                    gemmul8::gemmLt<gemmul8::Backend::INT8>(
                        lt, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAf, m, dBf, k, &beta, dCf, m,
                        num_moduli, fastmode, dWork, nullptr, nullptr, false, false, false, false, stream);
                } else {
                    gemmul8::gemmLt<gemmul8::Backend::FP8>(
                        lt, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dAf, m, dBf, k, &beta, dCf, m,
                        num_moduli, fastmode, dWork, nullptr, nullptr, false, false, false, false, stream);
                }
            }, med, mn);

            CHECK_GPU(cudaMemcpy(hCf_got.data(), dCf, szC * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_GPU(cudaFree(dWork));

            double frob_rel = 0.0, max_rel = 0.0;
            compute_errors_f32(hCf_ref, hCf_got, frob_rel, max_rel);
            double tflops = (flops / (med * 1e-3)) * 1e-12;
            const char *tag = (tflops >= native_fp32_tflops) ? " [FASTER than FP32]" : "";
            std::printf("  [SGEMM]  %-18s m=%2d fast=%d : %8.3f ms  | %7.2f TFLOPS | frob=%.2e max=%.2e%s\n",
                        method_name.c_str(), num_moduli, int(fastmode), med, tflops, frob_rel, max_rel, tag);
            all_rows.push_back({sh.label, sh.group, m, n, k, "gemmul8_sgemm", method_name, num_moduli, fastmode, true, med, mn, tflops, frob_rel, max_rel});
        };

        for (int mod : sgemm_moduli_full) {
            run_sgemm("gemmLt_INT8", 1, mod, false);
            run_sgemm("gemmLt_FP8",  2, mod, false);
        }
        // Also compare fastmode=true at m=4,5,6,7 (key FP32 range for LLM prefill) and hipBLAS INT8
        for (int mod : {4, 5, 6, 7}) {
            run_sgemm("gemmLt_INT8", 1, mod, true);
            run_sgemm("gemmLt_FP8",  2, mod, true);
        }
        run_sgemm("gemm_INT8", 0, 6, false);

        std::printf("\n");

        CHECK_GPU(cudaFree(dCf));
        CHECK_GPU(cudaFree(dBf));
        CHECK_GPU(cudaFree(dAf));
        CHECK_GPU(cudaFree(dCd));
        CHECK_GPU(cudaFree(dBd));
        CHECK_GPU(cudaFree(dAd));
    }

    gemmul8::clear_config(blas);
    gemmul8::clear_configLt(lt);
    CHECK_GPU(cudaFree(dBlasWs));
    CHECK_BLAS(cublasLtDestroy(lt));
    CHECK_BLAS(cublasDestroy(blas));
    CHECK_GPU(cudaStreamDestroy(stream));

    if (!json_path.empty()) {
        write_json(json_path, prop.name, arch_name, prop.multiProcessorCount, prop.totalGlobalMem, rt_ver, all_rows);
        std::printf("Wrote JSON results to %s\n", json_path.c_str());
    }

    return 0;
}
