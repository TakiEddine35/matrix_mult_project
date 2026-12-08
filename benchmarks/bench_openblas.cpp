#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cblas.h>
#include <iomanip>
#include <omp.h>
#include "matrix_mult.h"

// Computes median of timings. Pass-by-value is intentional: std::sort mutates the copy.
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 0)
        return (v[n / 2 - 1] + v[n / 2]) / 2.0;
    else
        return v[n / 2];
}

int main() {
    const size_t M = 2050, N = 2050, K = 2050;
    const int NUM_RUNS = 10;
    // Useful FLOPs calculated on raw matrix dimensions (not padded dimensions)
    const double gflops_total = 2.0 * M * N * K / 1e9;
    const int num_threads = omp_get_max_threads();

    size_t M_pad = roundUpToMultiple(M, 32);
    size_t N_pad = roundUpToMultiple(N, 32);
    size_t K_pad = roundUpToMultiple(K, 32);

    std::cout << "========================================================================\n";
    std::cout << " HEAD-TO-HEAD: New 2D Register-Tiled Kernel vs OpenBLAS (cblas_dgemm)\n";
    std::cout << " Matrix: " << M << " x " << N << " x " << K
              << " (" << NUM_RUNS << " runs, MEDIAN reported)\n";
    std::cout << " OpenMP Threads Available: " << num_threads << "\n";
    std::cout << "========================================================================\n\n";

    // Allocate buffers
    std::vector<double> A_pad(M_pad * K_pad, 0.0);
    std::vector<double> B_pad(K_pad * N_pad, 0.0);
    std::vector<double> C_2d(M_pad * N_pad, 0.0);
    std::vector<double> C_blas(M * N, 0.0);

    std::vector<double> A_raw(M * K);
    std::vector<double> B_raw(K * N);

    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            double v = dist(gen);
            A_pad[i * K_pad + k] = v;
            A_raw[i * K + k] = v;
        }
    }
    for (size_t k = 0; k < K; ++k) {
        for (size_t j = 0; j < N; ++j) {
            double v = dist(gen);
            B_pad[k * N_pad + j] = v;
            B_raw[k * N + j] = v;
        }
    }

    std::vector<double> times_2d_omp(NUM_RUNS);
    std::vector<double> times_blas_omp(NUM_RUNS);
    std::vector<double> times_2d_1c(NUM_RUNS);
    std::vector<double> times_blas_1c(NUM_RUNS);

    // =========================================================================
    // 1. MULTI-THREADED
    // =========================================================================
    std::cout << ">>> Running MULTI-THREADED (" << num_threads << " Threads)...\n";

    // Warmup: trigger demand paging, cache population, and OpenMP thread pool ramp-up
    multiplyTiledAVX256OMP_2DReg_KernelPadded(
        A_pad.data(), B_pad.data(), C_2d.data(), M_pad, N_pad, K_pad);

    std::cout << "  [1/2] 2D Register-Tiled + OMP Kernel (" << NUM_RUNS << " runs)...\n";
    for (int r = 0; r < NUM_RUNS; ++r) {
        std::fill(C_2d.begin(), C_2d.end(), 0.0);
        auto t0 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256OMP_2DReg_KernelPadded(
            A_pad.data(), B_pad.data(), C_2d.data(), M_pad, N_pad, K_pad);
        auto t1 = std::chrono::high_resolution_clock::now();
        times_2d_omp[r] = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "    Run " << (r + 1) << ": " << times_2d_omp[r] * 1000.0 << " ms  ("
                  << gflops_total / times_2d_omp[r] << " GFLOPS)\n";
    }

    openblas_set_num_threads(num_threads);
    // Warmup: trigger OpenBLAS thread pool spawn and internal workspace allocation
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, 1.0, A_raw.data(), K, B_raw.data(), N, 0.0, C_blas.data(), N);

    std::cout << "  [2/2] OpenBLAS cblas_dgemm (" << num_threads
              << " threads, " << NUM_RUNS << " runs)...\n";
    for (int r = 0; r < NUM_RUNS; ++r) {
        std::fill(C_blas.begin(), C_blas.end(), 0.0);
        auto t0 = std::chrono::high_resolution_clock::now();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    M, N, K, 1.0, A_raw.data(), K, B_raw.data(), N, 0.0, C_blas.data(), N);
        auto t1 = std::chrono::high_resolution_clock::now();
        times_blas_omp[r] = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "    Run " << (r + 1) << ": " << times_blas_omp[r] * 1000.0 << " ms  ("
                  << gflops_total / times_blas_omp[r] << " GFLOPS)\n";
    }

    // Verify multi-threaded result
    std::vector<double> C_unpad(M * N, 0.0);
    for (size_t i = 0; i < M; ++i)
        std::memcpy(&C_unpad[i * N], &C_2d[i * N_pad], sizeof(double) * N);
    bool ok_omp = verifyResult(C_blas.data(), C_unpad.data(), M * N, 1e-6);

    // =========================================================================
    // 2. SINGLE-THREADED (1 THREAD)
    // =========================================================================
    std::cout << "\n>>> Running SINGLE-THREADED (1 Thread)...\n";

    // Warmup: ensure L1/L2 cache population and single-core frequency ramp
    multiplyTiledAVX256_2DReg_KernelPadded(
        A_pad.data(), B_pad.data(), C_2d.data(), M_pad, N_pad, K_pad);

    std::cout << "  [1/2] 2D Register-Tiled Kernel (1 core, " << NUM_RUNS << " runs)...\n";
    for (int r = 0; r < NUM_RUNS; ++r) {
        std::fill(C_2d.begin(), C_2d.end(), 0.0);
        auto t0 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256_2DReg_KernelPadded(
            A_pad.data(), B_pad.data(), C_2d.data(), M_pad, N_pad, K_pad);
        auto t1 = std::chrono::high_resolution_clock::now();
        times_2d_1c[r] = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "    Run " << (r + 1) << ": " << times_2d_1c[r] * 1000.0 << " ms  ("
                  << gflops_total / times_2d_1c[r] << " GFLOPS)\n";
    }

    openblas_set_num_threads(1);
    // Warmup: configure OpenBLAS internal single-thread state
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, 1.0, A_raw.data(), K, B_raw.data(), N, 0.0, C_blas.data(), N);

    std::cout << "  [2/2] OpenBLAS cblas_dgemm (1 thread, " << NUM_RUNS << " runs)...\n";
    for (int r = 0; r < NUM_RUNS; ++r) {
        std::fill(C_blas.begin(), C_blas.end(), 0.0);
        auto t0 = std::chrono::high_resolution_clock::now();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    M, N, K, 1.0, A_raw.data(), K, B_raw.data(), N, 0.0, C_blas.data(), N);
        auto t1 = std::chrono::high_resolution_clock::now();
        times_blas_1c[r] = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "    Run " << (r + 1) << ": " << times_blas_1c[r] * 1000.0 << " ms  ("
                  << gflops_total / times_blas_1c[r] << " GFLOPS)\n";
    }

    // Verify single-threaded result
    for (size_t i = 0; i < M; ++i)
        std::memcpy(&C_unpad[i * N], &C_2d[i * N_pad], sizeof(double) * N);
    bool ok_1c = verifyResult(C_blas.data(), C_unpad.data(), M * N, 1e-6);

    // =========================================================================
    // STATISTICAL SUMMARY
    // =========================================================================
    double med_2d_omp = median(times_2d_omp);
    double med_blas_omp = median(times_blas_omp);
    double med_2d_1c = median(times_2d_1c);
    double med_blas_1c = median(times_blas_1c);

    std::cout << "\n========================================================================\n";
    std::cout << " FINAL RESULTS SUMMARY (" << NUM_RUNS << "-run Median)\n";
    std::cout << "========================================================================\n\n";

    std::cout << "1. MULTI-THREADED (" << num_threads << " Threads):\n";
    std::cout << "   - New 2D Register Kernel: " << std::fixed << std::setprecision(2)
              << med_2d_omp * 1000.0 << " ms  |  " << gflops_total / med_2d_omp << " GFLOPS\n";
    std::cout << "   - OpenBLAS (cblas_dgemm): "
              << med_blas_omp * 1000.0 << " ms  |  " << gflops_total / med_blas_omp << " GFLOPS\n";
    std::cout << "   - OpenBLAS Speedup:       " << med_2d_omp / med_blas_omp << "x\n";
    std::cout << "   - Verification:           " << (ok_omp ? "PASSED" : "FAILED") << "\n\n";

    std::cout << "2. SINGLE-THREADED (1 Thread):\n";
    std::cout << "   - New 2D Register Kernel: "
              << med_2d_1c * 1000.0 << " ms  |  " << gflops_total / med_2d_1c << " GFLOPS\n";
    std::cout << "   - OpenBLAS (1 thread):    "
              << med_blas_1c * 1000.0 << " ms  |  " << gflops_total / med_blas_1c << " GFLOPS\n";
    std::cout << "   - OpenBLAS Speedup:       " << med_2d_1c / med_blas_1c << "x\n";
    std::cout << "   - Verification:           " << (ok_1c ? "PASSED" : "FAILED") << "\n\n";

    std::cout << "3. THREADING EFFICIENCY:\n";
    std::cout << "   - Custom 2D Kernel Scaling: " << med_2d_1c / med_2d_omp
              << "x (1 -> " << num_threads << " threads)\n";
    std::cout << "   - OpenBLAS Scaling:         " << med_blas_1c / med_blas_omp
              << "x (1 -> " << num_threads << " threads)\n";
    std::cout << "========================================================================\n";

    if (!ok_omp || !ok_1c) {
        std::cerr << "\n[ERROR] Numerical verification against OpenBLAS failed!\n";
        if (!ok_omp) {
            std::cerr << "  - Multi-threaded kernel output differs from cblas_dgemm (tol: 1e-6).\n";
        }
        if (!ok_1c) {
            std::cerr << "  - Single-threaded kernel output differs from cblas_dgemm"
                      << " (tol: 1e-6).\n";
        }
        return 1;
    }

    return 0;
}

