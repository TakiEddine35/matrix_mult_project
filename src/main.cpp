/**
 * @file main.cpp
 * @brief Benchmark driver and CLI harness for matrix multiplication variants.
 *
 * Memory Optimization:
 *   Reuses a single `C_test` buffer across all benchmark runs, verifying immediately
 *   against `C_ref` (computed by the naive baseline).
 *
 * Usage:
 *   ./bin/matrix_mult                       Run all 13 benchmark steps (default: 2050x2050)
 *   ./bin/matrix_mult <mode>                Run a single variant (useful for perf stat profiling)
 *   ./bin/matrix_mult <mode> <M> [N] [K]    Run with custom dimensions (N, K default to M)
 *
 * Valid modes:
 *   all, naive, avx, avx_omp, tiled, tiled_2x, tiled_4x,
 *   tiled_omp, tiled_omp_2x, tiled_omp_4x,
 *   padded, padded_omp, padded_2d, padded_2d_omp
 */

#include <iostream>
#include <chrono>
#include <iomanip>
#include <string>
#include <cstring>
#include <memory>
#include <omp.h>
#include "matrix_mult.h"

int main(int argc, char** argv) {
    // Dimensions chosen to exceed L3 cache (~33.6MB per matrix vs 4MB L3)
    // and test non-multiple boundary cleanups (2050 is not a multiple of 32)
    size_t M = (argc > 2) ? std::stoul(argv[2]) : 2050;
    size_t N = (argc > 3) ? std::stoul(argv[3]) : M;
    size_t K = (argc > 4) ? std::stoul(argv[4]) : M;
    const double total_ops = 2.0 * static_cast<double>(M) * N * K;

    std::string mode = (argc > 1) ? argv[1] : "all";

    std::cout << "===================================================================\n";
    std::cout << " Matrix Multiplication (" << M << "x" << K << " * " << K << "x" << N << ")\n";
    std::cout << " Total Operations: " << total_ops / 1e9 << " GFLOP\n";
    std::cout << " Mode: " << mode << "\n";
    std::cout << "===================================================================\n\n";

    // Default-initialized (new double[N] without ()) to avoid ~50-100ms zero-init
    // overhead before the initialization loops immediately overwrite every element.
    auto A = std::unique_ptr<double[]>(new double[M * K]);
    auto B = std::unique_ptr<double[]>(new double[K * N]);

    for (size_t i = 0; i < M * K; ++i) {
        A[i] = static_cast<double>((i % 100) + 1) * 0.05;
    }
    for (size_t i = 0; i < K * N; ++i) {
        B[i] = static_cast<double>((i % 50) + 1) * 0.1;
    }

    // Spins up the OpenMP thread pool upfront so timed OMP kernels do not pay pthread creation.
    auto warm_omp_pool = []() {
        #pragma omp parallel
        {
            volatile int tid = omp_get_thread_num();
            (void)tid;
        }
    };

    if (mode == "all") {
        // Run full benchmark suite: C_ref holds the baseline, C_test is reused for other variants.
        // make_unique<double[]> faults output pages upfront so Step 1/2 skip demand-paging traps.
        auto C_ref = std::make_unique<double[]>(M * N);
        auto C_test = std::make_unique<double[]>(M * N);

        // Layer 1 system warmup: pre-warm OMP pool; Steps 1-9 skip kernel warmup to avoid ~50 s
        // of slow-kernel runtime and mobile CPU thermal throttling before Phase 4.
        warm_omp_pool();

        // 1. Naive sequential baseline (writes C_ref)
        std::cout << "1. Running Naive Sequential (i-j-k scalar baseline)...\n";
        auto t0 = std::chrono::high_resolution_clock::now();
        multiplyNaive(A.get(), B.get(), C_ref.get(), M, N, K);
        auto t1 = std::chrono::high_resolution_clock::now();
        double time_naive = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 2. Vectorized AVX-256 (writes C_test, verify immediately)
        std::cout << "2. Running AVX-256 (i-k-j SIMD)...\n";
        auto t2 = std::chrono::high_resolution_clock::now();
        multiplyAVX256(A.get(), B.get(), C_test.get(), M, N, K);
        auto t3 = std::chrono::high_resolution_clock::now();
        double time_avx = std::chrono::duration<double, std::milli>(t3 - t2).count();
        bool p1 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 3. Multi-threaded non-tiled AVX (reuses C_test, verify immediately)
        std::cout << "3. Running AVX-256 + OpenMP (Non-tiled)...\n";
        auto t4 = std::chrono::high_resolution_clock::now();
        multiplyAVX256OMP(A.get(), B.get(), C_test.get(), M, N, K);
        auto t5 = std::chrono::high_resolution_clock::now();
        double time_avx_omp = std::chrono::duration<double, std::milli>(t5 - t4).count();
        bool p2 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 4. Single-threaded 32x32 cache-tiled AVX (2x unrolled)
        std::cout << "4. Running 32x32 Tiled AVX-256 (2x unrolled)...\n";
        auto t6 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256(A.get(), B.get(), C_test.get(), M, N, K);
        auto t7 = std::chrono::high_resolution_clock::now();
        double time_tiled_2x = std::chrono::duration<double, std::milli>(t7 - t6).count();
        bool p3 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 5. Single-threaded 32x32 cache-tiled AVX (4x unrolled)
        std::cout << "5. Running 32x32 Tiled AVX-256 (4x unrolled)...\n";
        auto t8 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256_4x(A.get(), B.get(), C_test.get(), M, N, K);
        auto t9 = std::chrono::high_resolution_clock::now();
        double time_tiled_4x = std::chrono::duration<double, std::milli>(t9 - t8).count();
        bool p4 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 6. Multi-threaded 32x32 cache-tiled AVX (2x unrolled)
        std::cout << "6. Running 32x32 Tiled AVX-256 + OpenMP (2x unrolled)...\n";
        auto t10 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256OMP(A.get(), B.get(), C_test.get(), M, N, K);
        auto t11 = std::chrono::high_resolution_clock::now();
        double time_tiled_omp_2x = std::chrono::duration<double, std::milli>(t11 - t10).count();
        bool p5 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 7. Multi-threaded 32x32 cache-tiled AVX (4x unrolled)
        std::cout << "7. Running 32x32 Tiled AVX-256 + OpenMP (4x unrolled)...\n";
        auto t12 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256OMP_4x(A.get(), B.get(), C_test.get(), M, N, K);
        auto t13 = std::chrono::high_resolution_clock::now();
        double time_tiled_omp_4x = std::chrono::duration<double, std::milli>(t13 - t12).count();
        bool p6 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 8. Single-threaded 32x32 cache-tiled AVX (Padded End-to-End)
        std::cout << "8. Running 32x32 Tiled AVX-256 (Padded End-to-End)...\n";
        auto t14 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256Padded(A.get(), B.get(), C_test.get(), M, N, K);
        auto t15 = std::chrono::high_resolution_clock::now();
        double time_padded_e2e = std::chrono::duration<double, std::milli>(t15 - t14).count();
        bool p7 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // Prepare pre-padded buffers for pure compute-only benchmark
        size_t M_pad = roundUpToMultiple(M, 32);
        size_t N_pad = roundUpToMultiple(N, 32);
        size_t K_pad = roundUpToMultiple(K, 32);
        // make_unique<double[]> value-initializes (zeros) the padding regions
        auto A_pad = std::make_unique<double[]>(M_pad * K_pad);
        auto B_pad = std::make_unique<double[]>(K_pad * N_pad);
        auto C_pad = std::make_unique<double[]>(M_pad * N_pad);

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < M; ++i) {
            std::memcpy(&A_pad[i * K_pad], &A[i * K], sizeof(double) * K);
        }
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < K; ++k) {
            std::memcpy(&B_pad[k * N_pad], &B[k * N], sizeof(double) * N);
        }

        // 9. Single-threaded 32x32 cache-tiled AVX (Padded Compute-Only)
        std::cout << "9. Running 32x32 Tiled AVX-256 (Padded Compute-Only)...\n";
        auto t16 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256_KernelPadded(
            A_pad.get(), B_pad.get(), C_pad.get(), M_pad, N_pad, K_pad);
        auto t17 = std::chrono::high_resolution_clock::now();
        double time_padded_comp = std::chrono::duration<double, std::milli>(t17 - t16).count();
        for (size_t i = 0; i < M; ++i) {
            std::memcpy(&C_test[i * N], &C_pad[i * N_pad], sizeof(double) * N);
        }
        bool p8 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 10. Multi-threaded 32x32 cache-tiled AVX + OpenMP (Padded End-to-End)
        // Layer 2 warmup for sub-second Phase 3-4 kernels (I-cache, OMP scheduling, boost clocks)
        std::cout << "10. Running 32x32 Tiled AVX-256 + OpenMP (Padded End-to-End)...\n";
        multiplyTiledAVX256PaddedOMP(A.get(), B.get(), C_test.get(), M, N, K);
        auto t18 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256PaddedOMP(A.get(), B.get(), C_test.get(), M, N, K);
        auto t19 = std::chrono::high_resolution_clock::now();
        double time_padded_omp_e2e = std::chrono::duration<double, std::milli>(t19 - t18).count();
        bool p9 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 11. Multi-threaded 32x32 cache-tiled AVX + OpenMP (Padded Compute-Only)
        std::cout << "11. Running 32x32 Tiled AVX-256 + OpenMP (Padded Compute-Only)...\n";
        multiplyTiledAVX256OMP_KernelPadded(
            A_pad.get(), B_pad.get(), C_pad.get(), M_pad, N_pad, K_pad);
        auto t20 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256OMP_KernelPadded(
            A_pad.get(), B_pad.get(), C_pad.get(), M_pad, N_pad, K_pad);
        auto t21 = std::chrono::high_resolution_clock::now();
        double time_padded_omp_comp = std::chrono::duration<double, std::milli>(t21 - t20).count();
        for (size_t i = 0; i < M; ++i) {
            std::memcpy(&C_test[i * N], &C_pad[i * N_pad], sizeof(double) * N);
        }
        bool p10 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 12. Multi-threaded 32x32 2D Register-Tiled AVX + OpenMP (Padded End-to-End)
        std::cout << "12. Running 32x32 Tiled AVX-256 + OMP (2D Reg-Tiled E2E)...\n";
        multiplyTiledAVX256PaddedOMP_2DReg(A.get(), B.get(), C_test.get(), M, N, K);
        auto t22 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256PaddedOMP_2DReg(A.get(), B.get(), C_test.get(), M, N, K);
        auto t23 = std::chrono::high_resolution_clock::now();
        double time_2d_e2e = std::chrono::duration<double, std::milli>(t23 - t22).count();
        bool p11 = verifyResult(C_ref.get(), C_test.get(), M * N);

        // 13. Multi-threaded 32x32 2D Register-Tiled AVX + OpenMP (Padded Compute-Only)
        std::cout << "13. Running 32x32 Tiled AVX-256 + OMP (2D Reg-Tiled Comp)...\n";
        multiplyTiledAVX256OMP_2DReg_KernelPadded(
            A_pad.get(), B_pad.get(), C_pad.get(), M_pad, N_pad, K_pad);
        auto t24 = std::chrono::high_resolution_clock::now();
        multiplyTiledAVX256OMP_2DReg_KernelPadded(
            A_pad.get(), B_pad.get(), C_pad.get(), M_pad, N_pad, K_pad);
        auto t25 = std::chrono::high_resolution_clock::now();
        double time_2d_comp = std::chrono::duration<double, std::milli>(t25 - t24).count();
        for (size_t i = 0; i < M; ++i) {
            std::memcpy(&C_test[i * N], &C_pad[i * N_pad], sizeof(double) * N);
        }
        bool p12 = verifyResult(C_ref.get(), C_test.get(), M * N);

        std::cout << "\n----------------------- VERIFICATION --------------------------\n";
        std::cout << "AVX-256:                         " << (p1 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "AVX-256 + OpenMP:                " << (p2 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 Tiled AVX (2x unroll):     " << (p3 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 Tiled AVX (4x unroll):     " << (p4 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 Tiled + OMP (2x unroll):   " << (p5 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 Tiled + OMP (4x unroll):   " << (p6 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 Tiled AVX (Padded E2E):    " << (p7 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 Tiled AVX (Padded Compute):" << (p8 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 Tiled + OMP (Padded E2E):  " << (p9 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 Tiled + OMP (Padded Comp): " << (p10 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 2D Reg + OMP (Padded E2E): " << (p11 ? "[PASSED]" : "[FAILED]") << "\n";
        std::cout << "32x32 2D Reg + OMP (Padded Comp):"
                  << (p12 ? "[PASSED]" : "[FAILED]") << "\n\n";

        // Summary table
        std::cout << "----------------------- BENCHMARK RESULTS -----------------------\n";
        std::cout << std::left << std::setw(38) << "Implementation" 
                  << std::setw(15) << "Time (ms)" 
                  << std::setw(15) << "GFLOPS" 
                  << std::setw(14) << "Speedup" << "\n";
        std::cout << std::string(82, '-') << "\n";

        auto print_row = [&](const std::string& name, double ms) {
            double gflops = (total_ops / (ms * 1e-3)) / 1e9;
            double speedup = time_naive / ms;
            std::cout << std::left << std::setw(38) << name 
                      << std::setw(15) << std::fixed << std::setprecision(3) << ms 
                      << std::setw(15) << std::fixed << std::setprecision(2) << gflops 
                      << std::setw(14) << std::fixed << std::setprecision(2) << speedup << "x\n";
        };

        print_row("1. Naive (i-j-k scalar)", time_naive);
        print_row("2. AVX-256 (i-k-j SIMD)", time_avx);
        print_row("3. AVX-256 + OpenMP", time_avx_omp);
        print_row("4. 32x32 Tiled AVX (2x unroll)", time_tiled_2x);
        print_row("5. 32x32 Tiled AVX (4x unroll)", time_tiled_4x);
        print_row("6. 32x32 Tiled + OMP (2x unroll)", time_tiled_omp_2x);
        print_row("7. 32x32 Tiled + OMP (4x unroll)", time_tiled_omp_4x);
        print_row("8. 32x32 Tiled AVX (Padded E2E)", time_padded_e2e);
        print_row("9. 32x32 Tiled AVX (Padded Compute)", time_padded_comp);
        print_row("10. 32x32 Tiled + OMP (Padded E2E)", time_padded_omp_e2e);
        print_row("11. 32x32 Tiled + OMP (Padded Comp)", time_padded_omp_comp);
        print_row("12. 32x32 2D Reg + OMP (Padded E2E)", time_2d_e2e);
        print_row("13. 32x32 2D Reg + OMP (Padded Comp)", time_2d_comp);
        std::cout << std::string(82, '-') << "\n";
    } else {
        // Single-variant modes (1 pre-faulted output buffer; single kernel run for perf stat).
        auto C_out = std::make_unique<double[]>(M * N);
        if (mode.find("omp") != std::string::npos) {
            warm_omp_pool();
        }
        auto report_single = [&](auto t0, auto t1) {
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double gflops = (total_ops / (ms * 1e-3)) / 1e9;
            std::cout << "Time: " << ms << " ms | GFLOPS: " << gflops << "\n";
        };

        if (mode == "naive") {
            std::cout << "Running Naive Sequential (i-j-k scalar)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyNaive(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "avx") {
            std::cout << "Running AVX-256 (i-k-j SIMD)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyAVX256(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "avx_omp") {
            std::cout << "Running AVX-256 + OpenMP (Non-tiled)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyAVX256OMP(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "tiled" || mode == "tiled_2x") {
            std::cout << "Running 32x32 Tiled AVX-256 (2x unrolled)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyTiledAVX256(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "tiled_4x") {
            std::cout << "Running 32x32 Tiled AVX-256 (4x unrolled)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyTiledAVX256_4x(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "tiled_omp" || mode == "tiled_omp_2x") {
            std::cout << "Running 32x32 Tiled AVX-256 + OpenMP (2x unrolled)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyTiledAVX256OMP(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "tiled_omp_4x") {
            std::cout << "Running 32x32 Tiled AVX-256 + OpenMP (4x unrolled)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyTiledAVX256OMP_4x(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "padded") {
            std::cout << "Running 32x32 Tiled AVX-256 (Padded End-to-End)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyTiledAVX256Padded(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "padded_omp") {
            std::cout << "Running 32x32 Tiled AVX-256 + OpenMP (Padded End-to-End)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyTiledAVX256PaddedOMP(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "padded_2d") {
            std::cout << "Running 32x32 Tiled AVX-256 (2D Reg-Tiled Padded End-to-End)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyTiledAVX256Padded_2DReg(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else if (mode == "padded_2d_omp") {
            std::cout << "Running 32x32 Tiled AVX-256 + OpenMP (2D Reg-Tiled E2E)...\n";
            auto t0 = std::chrono::high_resolution_clock::now();
            multiplyTiledAVX256PaddedOMP_2DReg(A.get(), B.get(), C_out.get(), M, N, K);
            report_single(t0, std::chrono::high_resolution_clock::now());
        } else {
            std::cerr << "Unknown mode: " << mode << "\n";
            std::cerr << "Valid modes: all, naive, avx, avx_omp, tiled, tiled_2x, tiled_4x,\n"
                      << "             tiled_omp, tiled_omp_2x, tiled_omp_4x,\n"
                      << "             padded, padded_omp, padded_2d, padded_2d_omp\n";
            return 1;
        }
    }

    return 0;
}
