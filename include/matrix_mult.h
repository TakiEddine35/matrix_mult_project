#ifndef MATRIX_MULT_H
#define MATRIX_MULT_H

#include <iostream>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstddef>
#include <immintrin.h>
#include <omp.h>
#include <stdexcept>
#include <memory>
#include <cassert>

/**
 * @file matrix_mult.h
 * @brief Dense matrix multiplication routines comparing scalar, AVX-256, and tiled OpenMP variants.
 *
 * Matrices are stored in standard row-major order:
 *   A is M x K, B is K x N, and C is M x N.
 */

/**
 * @brief Validates input matrix arguments before execution.
 *
 * Checks that pointers are non-null and handles zero dimensions.
 *
 * @param A Pointer to matrix A.
 * @param B Pointer to matrix B.
 * @param C Pointer to matrix C.
 * @param M Row count of A and C.
 * @param N Column count of B and C.
 * @param K Column count of A and row count of B.
 * @return true if multiplication should proceed, false if early return is needed.
 * @throws std::invalid_argument if any pointer is null.
 */
inline bool validateMatrixArgs(const double* A, const double* B, double* C,
                               size_t M, size_t N, size_t K) {
    if (!A || !B || !C) {
        throw std::invalid_argument("Matrix pointers must not be null.");
    }
    if (M == 0 || N == 0) {
        return false;
    }
    if (K == 0) {
        std::memset(C, 0, sizeof(double) * M * N);
        return false;
    }
    return true;
}

/**
 * @brief Standard scalar i-j-k multiplication.
 *
 * Kept as an unoptimized baseline. Accessing B column-wise with a stride
 * of N produces heavy cache misses on larger matrices.
 */
// 'inline' satisfies ODR for header-only definitions;
// '__attribute__((noinline))' preserves symbol boundaries for perf/VTune profiling.
__attribute__((noinline))
inline void multiplyNaive(const double* A, const double* B, double* C,
                          size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

/**
 * @brief AVX-256 vectorized multiplication with loop interchange (i-k-j).
 *
 * Reordering loops to i-k-j turns memory accesses on B and C into unit-stride
 * sweeps. Broadcasts A[i,k] across a 256-bit register and accumulates 4 doubles
 * per FMA instruction.
 */
__attribute__((noinline))
inline void multiplyAVX256(const double* A, const double* B, double* C,
                           size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    std::memset(C, 0, sizeof(double) * M * N);

    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            __m256d a_val = _mm256_set1_pd(A[i * K + k]);

            size_t j = 0;
            for (; j + 4 <= N; j += 4) {
                __m256d c_val = _mm256_loadu_pd(&C[i * N + j]);
                __m256d b_val = _mm256_loadu_pd(&B[k * N + j]);
                c_val = _mm256_fmadd_pd(a_val, b_val, c_val);
                _mm256_storeu_pd(&C[i * N + j], c_val);
            }

            // Remainder loop when N is not a multiple of 4
            for (; j < N; ++j) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}

/**
 * @brief Multi-threaded AVX-256 multiplication over row chunks.
 *
 * Slices the outer loop across threads using static scheduling. Since each thread
 * writes to separate rows of C, there is no lock contention or false sharing.
 */
__attribute__((noinline))
inline void multiplyAVX256OMP(const double* A, const double* B, double* C,
                              size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    std::memset(C, 0, sizeof(double) * M * N);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            __m256d a_val = _mm256_set1_pd(A[i * K + k]);

            size_t j = 0;
            for (; j + 4 <= N; j += 4) {
                __m256d c_val = _mm256_loadu_pd(&C[i * N + j]);
                __m256d b_val = _mm256_loadu_pd(&B[k * N + j]);
                c_val = _mm256_fmadd_pd(a_val, b_val, c_val);
                _mm256_storeu_pd(&C[i * N + j], c_val);
            }

            for (; j < N; ++j) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}

/**
 * @brief Cache-blocked (32x32) AVX-256 multiplication with 2x register unrolling.
 *
 * Partitions matrices into 32x32 tiles so working sets stay in L1 cache (~8KB per tile).
 * Unrolls the inner loop across two accumulator registers (c0, c1) to keep the FPU
 * pipelines saturated while waiting for 4-cycle FMA latencies.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256(const double* A, const double* B, double* C,
                                size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    constexpr size_t BLOCK = 32;

    std::memset(C, 0, sizeof(double) * M * N);

    for (size_t i0 = 0; i0 < M; i0 += BLOCK) {
        size_t i_max = std::min(i0 + BLOCK, M);
        for (size_t k0 = 0; k0 < K; k0 += BLOCK) {
            size_t k_max = std::min(k0 + BLOCK, K);
            for (size_t j0 = 0; j0 < N; j0 += BLOCK) {
                size_t j_max = std::min(j0 + BLOCK, N);

                for (size_t i = i0; i < i_max; ++i) {
                    for (size_t k = k0; k < k_max; ++k) {
                        __m256d a_val = _mm256_set1_pd(A[i * K + k]);

                        size_t j = j0;
                        // 2x unrolled vector loop (8 doubles per iteration)
                        for (; j + 8 <= j_max; j += 8) {
                            __m256d c0 = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d c1 = _mm256_loadu_pd(&C[i * N + j + 4]);

                            __m256d b0 = _mm256_loadu_pd(&B[k * N + j]);
                            __m256d b1 = _mm256_loadu_pd(&B[k * N + j + 4]);

                            c0 = _mm256_fmadd_pd(a_val, b0, c0);
                            c1 = _mm256_fmadd_pd(a_val, b1, c1);

                            _mm256_storeu_pd(&C[i * N + j], c0);
                            _mm256_storeu_pd(&C[i * N + j + 4], c1);
                        }

                        // 4-double vector cleanup
                        for (; j + 4 <= j_max; j += 4) {
                            __m256d c_val = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d b_val = _mm256_loadu_pd(&B[k * N + j]);
                            c_val = _mm256_fmadd_pd(a_val, b_val, c_val);
                            _mm256_storeu_pd(&C[i * N + j], c_val);
                        }

                        // Scalar remainder for non-multiples of 4
                        for (; j < j_max; ++j) {
                            C[i * N + j] += A[i * K + k] * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

/**
 * @brief Parallel 32x32 tiled AVX-256 multiplication.
 *
 * Uses collapse(2) to turn the 2D tile grid into a single work queue for OpenMP,
 * keeping all cores saturated with dynamic scheduling.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256OMP(const double* A, const double* B, double* C,
                                   size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    constexpr size_t BLOCK = 32;

    std::memset(C, 0, sizeof(double) * M * N);

    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (size_t i0 = 0; i0 < M; i0 += BLOCK) {
        for (size_t j0 = 0; j0 < N; j0 += BLOCK) {
            size_t i_max = std::min(i0 + BLOCK, M);
            size_t j_max = std::min(j0 + BLOCK, N);

            for (size_t k0 = 0; k0 < K; k0 += BLOCK) {
                size_t k_max = std::min(k0 + BLOCK, K);

                for (size_t i = i0; i < i_max; ++i) {
                    for (size_t k = k0; k < k_max; ++k) {
                        __m256d a_val = _mm256_set1_pd(A[i * K + k]);

                        size_t j = j0;
                        for (; j + 8 <= j_max; j += 8) {
                            __m256d c0 = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d c1 = _mm256_loadu_pd(&C[i * N + j + 4]);

                            __m256d b0 = _mm256_loadu_pd(&B[k * N + j]);
                            __m256d b1 = _mm256_loadu_pd(&B[k * N + j + 4]);

                            c0 = _mm256_fmadd_pd(a_val, b0, c0);
                            c1 = _mm256_fmadd_pd(a_val, b1, c1);

                            _mm256_storeu_pd(&C[i * N + j], c0);
                            _mm256_storeu_pd(&C[i * N + j + 4], c1);
                        }

                        for (; j + 4 <= j_max; j += 4) {
                            __m256d c_val = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d b_val = _mm256_loadu_pd(&B[k * N + j]);
                            c_val = _mm256_fmadd_pd(a_val, b_val, c_val);
                            _mm256_storeu_pd(&C[i * N + j], c_val);
                        }

                        for (; j < j_max; ++j) {
                            C[i * N + j] += A[i * K + k] * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

/**
 * @brief Cache-blocked AVX-256 multiplication with 4x vector unrolling.
 *
 * Unrolls the inner j loop by 4 vectors (16 doubles per step), perfectly halving
 * the 32-element row per iteration. Uses 4 accumulators to saturate dual FMA ports.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256_4x(const double* A, const double* B, double* C,
                                   size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    constexpr size_t BLOCK = 32;

    std::memset(C, 0, sizeof(double) * M * N);

    for (size_t i0 = 0; i0 < M; i0 += BLOCK) {
        size_t i_max = std::min(i0 + BLOCK, M);
        for (size_t k0 = 0; k0 < K; k0 += BLOCK) {
            size_t k_max = std::min(k0 + BLOCK, K);
            for (size_t j0 = 0; j0 < N; j0 += BLOCK) {
                size_t j_max = std::min(j0 + BLOCK, N);

                for (size_t i = i0; i < i_max; ++i) {
                    for (size_t k = k0; k < k_max; ++k) {
                        __m256d a_val = _mm256_set1_pd(A[i * K + k]);

                        size_t j = j0;
                        // 4x unrolled vector loop (16 doubles per iteration)
                        for (; j + 16 <= j_max; j += 16) {
                            __m256d c0 = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d c1 = _mm256_loadu_pd(&C[i * N + j + 4]);
                            __m256d c2 = _mm256_loadu_pd(&C[i * N + j + 8]);
                            __m256d c3 = _mm256_loadu_pd(&C[i * N + j + 12]);

                            __m256d b0 = _mm256_loadu_pd(&B[k * N + j]);
                            __m256d b1 = _mm256_loadu_pd(&B[k * N + j + 4]);
                            __m256d b2 = _mm256_loadu_pd(&B[k * N + j + 8]);
                            __m256d b3 = _mm256_loadu_pd(&B[k * N + j + 12]);

                            c0 = _mm256_fmadd_pd(a_val, b0, c0);
                            c1 = _mm256_fmadd_pd(a_val, b1, c1);
                            c2 = _mm256_fmadd_pd(a_val, b2, c2);
                            c3 = _mm256_fmadd_pd(a_val, b3, c3);

                            _mm256_storeu_pd(&C[i * N + j], c0);
                            _mm256_storeu_pd(&C[i * N + j + 4], c1);
                            _mm256_storeu_pd(&C[i * N + j + 8], c2);
                            _mm256_storeu_pd(&C[i * N + j + 12], c3);
                        }

                        // 8-double (2-vector) cleanup
                        for (; j + 8 <= j_max; j += 8) {
                            __m256d c0 = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d c1 = _mm256_loadu_pd(&C[i * N + j + 4]);
                            __m256d b0 = _mm256_loadu_pd(&B[k * N + j]);
                            __m256d b1 = _mm256_loadu_pd(&B[k * N + j + 4]);

                            c0 = _mm256_fmadd_pd(a_val, b0, c0);
                            c1 = _mm256_fmadd_pd(a_val, b1, c1);

                            _mm256_storeu_pd(&C[i * N + j], c0);
                            _mm256_storeu_pd(&C[i * N + j + 4], c1);
                        }

                        // 4-double vector cleanup
                        for (; j + 4 <= j_max; j += 4) {
                            __m256d c_val = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d b_val = _mm256_loadu_pd(&B[k * N + j]);
                            c_val = _mm256_fmadd_pd(a_val, b_val, c_val);
                            _mm256_storeu_pd(&C[i * N + j], c_val);
                        }

                        // Scalar remainder for non-multiples of 4
                        for (; j < j_max; ++j) {
                            C[i * N + j] += A[i * K + k] * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

/**
 * @brief Parallel 32x32 tiled AVX-256 multiplication with 4x vector unrolling.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256OMP_4x(const double* A, const double* B, double* C,
                                      size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    constexpr size_t BLOCK = 32;

    std::memset(C, 0, sizeof(double) * M * N);

    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (size_t i0 = 0; i0 < M; i0 += BLOCK) {
        for (size_t j0 = 0; j0 < N; j0 += BLOCK) {
            size_t i_max = std::min(i0 + BLOCK, M);
            size_t j_max = std::min(j0 + BLOCK, N);

            for (size_t k0 = 0; k0 < K; k0 += BLOCK) {
                size_t k_max = std::min(k0 + BLOCK, K);

                for (size_t i = i0; i < i_max; ++i) {
                    for (size_t k = k0; k < k_max; ++k) {
                        __m256d a_val = _mm256_set1_pd(A[i * K + k]);

                        size_t j = j0;
                        for (; j + 16 <= j_max; j += 16) {
                            __m256d c0 = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d c1 = _mm256_loadu_pd(&C[i * N + j + 4]);
                            __m256d c2 = _mm256_loadu_pd(&C[i * N + j + 8]);
                            __m256d c3 = _mm256_loadu_pd(&C[i * N + j + 12]);

                            __m256d b0 = _mm256_loadu_pd(&B[k * N + j]);
                            __m256d b1 = _mm256_loadu_pd(&B[k * N + j + 4]);
                            __m256d b2 = _mm256_loadu_pd(&B[k * N + j + 8]);
                            __m256d b3 = _mm256_loadu_pd(&B[k * N + j + 12]);

                            c0 = _mm256_fmadd_pd(a_val, b0, c0);
                            c1 = _mm256_fmadd_pd(a_val, b1, c1);
                            c2 = _mm256_fmadd_pd(a_val, b2, c2);
                            c3 = _mm256_fmadd_pd(a_val, b3, c3);

                            _mm256_storeu_pd(&C[i * N + j], c0);
                            _mm256_storeu_pd(&C[i * N + j + 4], c1);
                            _mm256_storeu_pd(&C[i * N + j + 8], c2);
                            _mm256_storeu_pd(&C[i * N + j + 12], c3);
                        }

                        for (; j + 8 <= j_max; j += 8) {
                            __m256d c0 = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d c1 = _mm256_loadu_pd(&C[i * N + j + 4]);
                            __m256d b0 = _mm256_loadu_pd(&B[k * N + j]);
                            __m256d b1 = _mm256_loadu_pd(&B[k * N + j + 4]);

                            c0 = _mm256_fmadd_pd(a_val, b0, c0);
                            c1 = _mm256_fmadd_pd(a_val, b1, c1);

                            _mm256_storeu_pd(&C[i * N + j], c0);
                            _mm256_storeu_pd(&C[i * N + j + 4], c1);
                        }

                        for (; j + 4 <= j_max; j += 4) {
                            __m256d c_val = _mm256_loadu_pd(&C[i * N + j]);
                            __m256d b_val = _mm256_loadu_pd(&B[k * N + j]);
                            c_val = _mm256_fmadd_pd(a_val, b_val, c_val);
                            _mm256_storeu_pd(&C[i * N + j], c_val);
                        }

                        for (; j < j_max; ++j) {
                            C[i * N + j] += A[i * K + k] * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

/**
 * @brief Rounds a dimension up to the nearest multiple of a given block size.
 */
inline size_t roundUpToMultiple(size_t dim, size_t multiple) {
    assert(multiple > 0 && "roundUpToMultiple: multiple must be > 0");
    if (dim == 0) return 0;
    return ((dim + multiple - 1) / multiple) * multiple;
}

/**
 * @brief Pure straight-line 32x32 cache-tiled AVX-256 kernel on padded matrices.
 *
 * Assumes M_pad, N_pad, and K_pad are guaranteed multiples of 32.
 * Eliminates all edge boundary checks, min() operations, and remainder cleanup loops.
 * @pre A_pad, B_pad, C_pad are non-null; M_pad, N_pad, K_pad are multiples of 32.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256_KernelPadded(const double* A_pad, const double* B_pad,
                                             double* C_pad,
                                             size_t M_pad, size_t N_pad, size_t K_pad) {
    constexpr size_t BLOCK = 32;
    std::memset(C_pad, 0, sizeof(double) * M_pad * N_pad);

    for (size_t i0 = 0; i0 < M_pad; i0 += BLOCK) {
        for (size_t k0 = 0; k0 < K_pad; k0 += BLOCK) {
            for (size_t j0 = 0; j0 < N_pad; j0 += BLOCK) {

                for (size_t i = i0; i < i0 + BLOCK; ++i) {
                    for (size_t k = k0; k < k0 + BLOCK; ++k) {
                        __m256d a_val = _mm256_set1_pd(A_pad[i * K_pad + k]);

                        // Exactly two 16-double iterations per 32-element row. Zero cleanups!
                        for (size_t j = j0; j < j0 + BLOCK; j += 16) {
                            __m256d c0 = _mm256_loadu_pd(&C_pad[i * N_pad + j]);
                            __m256d c1 = _mm256_loadu_pd(&C_pad[i * N_pad + j + 4]);
                            __m256d c2 = _mm256_loadu_pd(&C_pad[i * N_pad + j + 8]);
                            __m256d c3 = _mm256_loadu_pd(&C_pad[i * N_pad + j + 12]);

                            __m256d b0 = _mm256_loadu_pd(&B_pad[k * N_pad + j]);
                            __m256d b1 = _mm256_loadu_pd(&B_pad[k * N_pad + j + 4]);
                            __m256d b2 = _mm256_loadu_pd(&B_pad[k * N_pad + j + 8]);
                            __m256d b3 = _mm256_loadu_pd(&B_pad[k * N_pad + j + 12]);

                            c0 = _mm256_fmadd_pd(a_val, b0, c0);
                            c1 = _mm256_fmadd_pd(a_val, b1, c1);
                            c2 = _mm256_fmadd_pd(a_val, b2, c2);
                            c3 = _mm256_fmadd_pd(a_val, b3, c3);

                            _mm256_storeu_pd(&C_pad[i * N_pad + j], c0);
                            _mm256_storeu_pd(&C_pad[i * N_pad + j + 4], c1);
                            _mm256_storeu_pd(&C_pad[i * N_pad + j + 8], c2);
                            _mm256_storeu_pd(&C_pad[i * N_pad + j + 12], c3);
                        }
                    }
                }
            }
        }
    }
}

/**
 * @brief Pure straight-line parallel 32x32 cache-tiled AVX-256 kernel on padded matrices.
 * @pre A_pad, B_pad, C_pad are non-null; M_pad, N_pad, K_pad are multiples of 32.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256OMP_KernelPadded(const double* A_pad, const double* B_pad,
                                                double* C_pad,
                                                size_t M_pad, size_t N_pad, size_t K_pad) {
    constexpr size_t BLOCK = 32;
    std::memset(C_pad, 0, sizeof(double) * M_pad * N_pad);

    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t i0 = 0; i0 < M_pad; i0 += BLOCK) {
        for (size_t j0 = 0; j0 < N_pad; j0 += BLOCK) {
            for (size_t k0 = 0; k0 < K_pad; k0 += BLOCK) {

                for (size_t i = i0; i < i0 + BLOCK; ++i) {
                    for (size_t k = k0; k < k0 + BLOCK; ++k) {
                        __m256d a_val = _mm256_set1_pd(A_pad[i * K_pad + k]);

                        for (size_t j = j0; j < j0 + BLOCK; j += 16) {
                            __m256d c0 = _mm256_loadu_pd(&C_pad[i * N_pad + j]);
                            __m256d c1 = _mm256_loadu_pd(&C_pad[i * N_pad + j + 4]);
                            __m256d c2 = _mm256_loadu_pd(&C_pad[i * N_pad + j + 8]);
                            __m256d c3 = _mm256_loadu_pd(&C_pad[i * N_pad + j + 12]);

                            __m256d b0 = _mm256_loadu_pd(&B_pad[k * N_pad + j]);
                            __m256d b1 = _mm256_loadu_pd(&B_pad[k * N_pad + j + 4]);
                            __m256d b2 = _mm256_loadu_pd(&B_pad[k * N_pad + j + 8]);
                            __m256d b3 = _mm256_loadu_pd(&B_pad[k * N_pad + j + 12]);

                            c0 = _mm256_fmadd_pd(a_val, b0, c0);
                            c1 = _mm256_fmadd_pd(a_val, b1, c1);
                            c2 = _mm256_fmadd_pd(a_val, b2, c2);
                            c3 = _mm256_fmadd_pd(a_val, b3, c3);

                            _mm256_storeu_pd(&C_pad[i * N_pad + j], c0);
                            _mm256_storeu_pd(&C_pad[i * N_pad + j + 4], c1);
                            _mm256_storeu_pd(&C_pad[i * N_pad + j + 8], c2);
                            _mm256_storeu_pd(&C_pad[i * N_pad + j + 12], c3);
                        }
                    }
                }
            }
        }
    }
}

/**
 * @brief Zero-padded 32x32 cache-tiled AVX-256 multiplication (End-to-End).
 *
 * Pads matrix dimensions to multiples of 32, executes the branchless SIMD kernel,
 * and extracts the result back into matrix C.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256Padded(const double* A, const double* B, double* C,
                                      size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    if (M % 32 == 0 && N % 32 == 0 && K % 32 == 0) {
        multiplyTiledAVX256_KernelPadded(A, B, C, M, N, K);
        return;
    }

    size_t M_pad = roundUpToMultiple(M, 32);
    size_t N_pad = roundUpToMultiple(N, 32);
    size_t K_pad = roundUpToMultiple(K, 32);

    // make_unique<double[]> zeroes padding edges required by A_pad/B_pad (C_pad is memset).
    auto A_pad = std::make_unique<double[]>(M_pad * K_pad);
    auto B_pad = std::make_unique<double[]>(K_pad * N_pad);
    auto C_pad = std::make_unique<double[]>(M_pad * N_pad);

    for (size_t i = 0; i < M; ++i) {
        std::memcpy(&A_pad[i * K_pad], &A[i * K], sizeof(double) * K);
    }
    for (size_t k = 0; k < K; ++k) {
        std::memcpy(&B_pad[k * N_pad], &B[k * N], sizeof(double) * N);
    }

    multiplyTiledAVX256_KernelPadded(A_pad.get(), B_pad.get(), C_pad.get(), M_pad, N_pad, K_pad);

    for (size_t i = 0; i < M; ++i) {
        std::memcpy(&C[i * N], &C_pad[i * N_pad], sizeof(double) * N);
    }
}

/**
 * @brief Parallel zero-padded 32x32 cache-tiled AVX-256 multiplication (End-to-End).
 */
__attribute__((noinline))
inline void multiplyTiledAVX256PaddedOMP(const double* A, const double* B, double* C,
                                         size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    if (M % 32 == 0 && N % 32 == 0 && K % 32 == 0) {
        multiplyTiledAVX256OMP_KernelPadded(A, B, C, M, N, K);
        return;
    }

    size_t M_pad = roundUpToMultiple(M, 32);
    size_t N_pad = roundUpToMultiple(N, 32);
    size_t K_pad = roundUpToMultiple(K, 32);

    // make_unique<double[]> zeroes padding edges required by A_pad/B_pad (C_pad is memset).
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

    multiplyTiledAVX256OMP_KernelPadded(A_pad.get(), B_pad.get(), C_pad.get(), M_pad, N_pad, K_pad);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < M; ++i) {
        std::memcpy(&C[i * N], &C_pad[i * N_pad], sizeof(double) * N);
    }
}

/**
 * @brief 2D Register-Tiled (4x8) AVX-256 micro-kernel on padded matrices.
 *
 * Keeps a 4x8 submatrix of C resident in 8 YMM accumulator registers across the K loop,
 * unrolling K by 2 to pipeline Zen 2's dual FMA execution ports. Zero stores to C in inner loop.
 * @pre A_pad, B_pad, C_pad are non-null; M_pad, N_pad, K_pad are multiples of 32.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256_2DReg_KernelPadded(const double* A_pad, const double* B_pad,
                                                   double* C_pad,
                                                   size_t M_pad, size_t N_pad, size_t K_pad) {
    constexpr size_t BLOCK = 32;
    std::memset(C_pad, 0, sizeof(double) * M_pad * N_pad);

    for (size_t i0 = 0; i0 < M_pad; i0 += BLOCK) {
        for (size_t j0 = 0; j0 < N_pad; j0 += BLOCK) {
            for (size_t k0 = 0; k0 < K_pad; k0 += BLOCK) {
                for (size_t i = i0; i < i0 + BLOCK; i += 4) {
                    for (size_t j = j0; j < j0 + BLOCK; j += 8) {
                        __m256d c00 = _mm256_loadu_pd(&C_pad[(i + 0) * N_pad + j + 0]);
                        __m256d c01 = _mm256_loadu_pd(&C_pad[(i + 0) * N_pad + j + 4]);
                        __m256d c10 = _mm256_loadu_pd(&C_pad[(i + 1) * N_pad + j + 0]);
                        __m256d c11 = _mm256_loadu_pd(&C_pad[(i + 1) * N_pad + j + 4]);
                        __m256d c20 = _mm256_loadu_pd(&C_pad[(i + 2) * N_pad + j + 0]);
                        __m256d c21 = _mm256_loadu_pd(&C_pad[(i + 2) * N_pad + j + 4]);
                        __m256d c30 = _mm256_loadu_pd(&C_pad[(i + 3) * N_pad + j + 0]);
                        __m256d c31 = _mm256_loadu_pd(&C_pad[(i + 3) * N_pad + j + 4]);

                        for (size_t k = k0; k < k0 + BLOCK; k += 2) {
                            __m256d b0_0 = _mm256_loadu_pd(&B_pad[(k + 0) * N_pad + j + 0]);
                            __m256d b0_1 = _mm256_loadu_pd(&B_pad[(k + 0) * N_pad + j + 4]);

                            __m256d a0_0 = _mm256_set1_pd(A_pad[(i + 0) * K_pad + k + 0]);
                            c00 = _mm256_fmadd_pd(a0_0, b0_0, c00);
                            c01 = _mm256_fmadd_pd(a0_0, b0_1, c01);

                            __m256d a1_0 = _mm256_set1_pd(A_pad[(i + 1) * K_pad + k + 0]);
                            c10 = _mm256_fmadd_pd(a1_0, b0_0, c10);
                            c11 = _mm256_fmadd_pd(a1_0, b0_1, c11);

                            __m256d a2_0 = _mm256_set1_pd(A_pad[(i + 2) * K_pad + k + 0]);
                            c20 = _mm256_fmadd_pd(a2_0, b0_0, c20);
                            c21 = _mm256_fmadd_pd(a2_0, b0_1, c21);

                            __m256d a3_0 = _mm256_set1_pd(A_pad[(i + 3) * K_pad + k + 0]);
                            c30 = _mm256_fmadd_pd(a3_0, b0_0, c30);
                            c31 = _mm256_fmadd_pd(a3_0, b0_1, c31);

                            __m256d b1_0 = _mm256_loadu_pd(&B_pad[(k + 1) * N_pad + j + 0]);
                            __m256d b1_1 = _mm256_loadu_pd(&B_pad[(k + 1) * N_pad + j + 4]);

                            __m256d a0_1 = _mm256_set1_pd(A_pad[(i + 0) * K_pad + k + 1]);
                            c00 = _mm256_fmadd_pd(a0_1, b1_0, c00);
                            c01 = _mm256_fmadd_pd(a0_1, b1_1, c01);

                            __m256d a1_1 = _mm256_set1_pd(A_pad[(i + 1) * K_pad + k + 1]);
                            c10 = _mm256_fmadd_pd(a1_1, b1_0, c10);
                            c11 = _mm256_fmadd_pd(a1_1, b1_1, c11);

                            __m256d a2_1 = _mm256_set1_pd(A_pad[(i + 2) * K_pad + k + 1]);
                            c20 = _mm256_fmadd_pd(a2_1, b1_0, c20);
                            c21 = _mm256_fmadd_pd(a2_1, b1_1, c21);

                            __m256d a3_1 = _mm256_set1_pd(A_pad[(i + 3) * K_pad + k + 1]);
                            c30 = _mm256_fmadd_pd(a3_1, b1_0, c30);
                            c31 = _mm256_fmadd_pd(a3_1, b1_1, c31);
                        }

                        _mm256_storeu_pd(&C_pad[(i + 0) * N_pad + j + 0], c00);
                        _mm256_storeu_pd(&C_pad[(i + 0) * N_pad + j + 4], c01);
                        _mm256_storeu_pd(&C_pad[(i + 1) * N_pad + j + 0], c10);
                        _mm256_storeu_pd(&C_pad[(i + 1) * N_pad + j + 4], c11);
                        _mm256_storeu_pd(&C_pad[(i + 2) * N_pad + j + 0], c20);
                        _mm256_storeu_pd(&C_pad[(i + 2) * N_pad + j + 4], c21);
                        _mm256_storeu_pd(&C_pad[(i + 3) * N_pad + j + 0], c30);
                        _mm256_storeu_pd(&C_pad[(i + 3) * N_pad + j + 4], c31);
                    }
                }
            }
        }
    }
}

/**
 * @brief Multi-threaded 2D Register-Tiled (4x8) AVX-256 micro-kernel on padded matrices.
 * @pre A_pad, B_pad, C_pad are non-null; M_pad, N_pad, K_pad are multiples of 32.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256OMP_2DReg_KernelPadded(const double* A_pad, const double* B_pad,
                                                      double* C_pad,
                                                      size_t M_pad, size_t N_pad, size_t K_pad) {
    constexpr size_t BLOCK = 32;
    std::memset(C_pad, 0, sizeof(double) * M_pad * N_pad);

    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t i0 = 0; i0 < M_pad; i0 += BLOCK) {
        for (size_t j0 = 0; j0 < N_pad; j0 += BLOCK) {
            for (size_t k0 = 0; k0 < K_pad; k0 += BLOCK) {
                for (size_t i = i0; i < i0 + BLOCK; i += 4) {
                    for (size_t j = j0; j < j0 + BLOCK; j += 8) {
                        __m256d c00 = _mm256_loadu_pd(&C_pad[(i + 0) * N_pad + j + 0]);
                        __m256d c01 = _mm256_loadu_pd(&C_pad[(i + 0) * N_pad + j + 4]);
                        __m256d c10 = _mm256_loadu_pd(&C_pad[(i + 1) * N_pad + j + 0]);
                        __m256d c11 = _mm256_loadu_pd(&C_pad[(i + 1) * N_pad + j + 4]);
                        __m256d c20 = _mm256_loadu_pd(&C_pad[(i + 2) * N_pad + j + 0]);
                        __m256d c21 = _mm256_loadu_pd(&C_pad[(i + 2) * N_pad + j + 4]);
                        __m256d c30 = _mm256_loadu_pd(&C_pad[(i + 3) * N_pad + j + 0]);
                        __m256d c31 = _mm256_loadu_pd(&C_pad[(i + 3) * N_pad + j + 4]);

                        for (size_t k = k0; k < k0 + BLOCK; k += 2) {
                            __m256d b0_0 = _mm256_loadu_pd(&B_pad[(k + 0) * N_pad + j + 0]);
                            __m256d b0_1 = _mm256_loadu_pd(&B_pad[(k + 0) * N_pad + j + 4]);

                            __m256d a0_0 = _mm256_set1_pd(A_pad[(i + 0) * K_pad + k + 0]);
                            c00 = _mm256_fmadd_pd(a0_0, b0_0, c00);
                            c01 = _mm256_fmadd_pd(a0_0, b0_1, c01);

                            __m256d a1_0 = _mm256_set1_pd(A_pad[(i + 1) * K_pad + k + 0]);
                            c10 = _mm256_fmadd_pd(a1_0, b0_0, c10);
                            c11 = _mm256_fmadd_pd(a1_0, b0_1, c11);

                            __m256d a2_0 = _mm256_set1_pd(A_pad[(i + 2) * K_pad + k + 0]);
                            c20 = _mm256_fmadd_pd(a2_0, b0_0, c20);
                            c21 = _mm256_fmadd_pd(a2_0, b0_1, c21);

                            __m256d a3_0 = _mm256_set1_pd(A_pad[(i + 3) * K_pad + k + 0]);
                            c30 = _mm256_fmadd_pd(a3_0, b0_0, c30);
                            c31 = _mm256_fmadd_pd(a3_0, b0_1, c31);

                            __m256d b1_0 = _mm256_loadu_pd(&B_pad[(k + 1) * N_pad + j + 0]);
                            __m256d b1_1 = _mm256_loadu_pd(&B_pad[(k + 1) * N_pad + j + 4]);

                            __m256d a0_1 = _mm256_set1_pd(A_pad[(i + 0) * K_pad + k + 1]);
                            c00 = _mm256_fmadd_pd(a0_1, b1_0, c00);
                            c01 = _mm256_fmadd_pd(a0_1, b1_1, c01);

                            __m256d a1_1 = _mm256_set1_pd(A_pad[(i + 1) * K_pad + k + 1]);
                            c10 = _mm256_fmadd_pd(a1_1, b1_0, c10);
                            c11 = _mm256_fmadd_pd(a1_1, b1_1, c11);

                            __m256d a2_1 = _mm256_set1_pd(A_pad[(i + 2) * K_pad + k + 1]);
                            c20 = _mm256_fmadd_pd(a2_1, b1_0, c20);
                            c21 = _mm256_fmadd_pd(a2_1, b1_1, c21);

                            __m256d a3_1 = _mm256_set1_pd(A_pad[(i + 3) * K_pad + k + 1]);
                            c30 = _mm256_fmadd_pd(a3_1, b1_0, c30);
                            c31 = _mm256_fmadd_pd(a3_1, b1_1, c31);
                        }

                        _mm256_storeu_pd(&C_pad[(i + 0) * N_pad + j + 0], c00);
                        _mm256_storeu_pd(&C_pad[(i + 0) * N_pad + j + 4], c01);
                        _mm256_storeu_pd(&C_pad[(i + 1) * N_pad + j + 0], c10);
                        _mm256_storeu_pd(&C_pad[(i + 1) * N_pad + j + 4], c11);
                        _mm256_storeu_pd(&C_pad[(i + 2) * N_pad + j + 0], c20);
                        _mm256_storeu_pd(&C_pad[(i + 2) * N_pad + j + 4], c21);
                        _mm256_storeu_pd(&C_pad[(i + 3) * N_pad + j + 0], c30);
                        _mm256_storeu_pd(&C_pad[(i + 3) * N_pad + j + 4], c31);
                    }
                }
            }
        }
    }
}

/**
 * @brief End-to-End single-threaded 2D Register-Tiled AVX-256 multiplication with zero-padding.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256Padded_2DReg(const double* A, const double* B, double* C,
                                            size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    if (M % 32 == 0 && N % 32 == 0 && K % 32 == 0) {
        multiplyTiledAVX256_2DReg_KernelPadded(A, B, C, M, N, K);
        return;
    }

    size_t M_pad = roundUpToMultiple(M, 32);
    size_t N_pad = roundUpToMultiple(N, 32);
    size_t K_pad = roundUpToMultiple(K, 32);

    // make_unique<double[]> zeroes padding edges required by A_pad/B_pad (C_pad is memset).
    auto A_pad = std::make_unique<double[]>(M_pad * K_pad);
    auto B_pad = std::make_unique<double[]>(K_pad * N_pad);
    auto C_pad = std::make_unique<double[]>(M_pad * N_pad);

    for (size_t i = 0; i < M; ++i) {
        std::memcpy(&A_pad[i * K_pad], &A[i * K], sizeof(double) * K);
    }

    for (size_t k = 0; k < K; ++k) {
        std::memcpy(&B_pad[k * N_pad], &B[k * N], sizeof(double) * N);
    }

    multiplyTiledAVX256_2DReg_KernelPadded(
        A_pad.get(), B_pad.get(), C_pad.get(), M_pad, N_pad, K_pad);

    for (size_t i = 0; i < M; ++i) {
        std::memcpy(&C[i * N], &C_pad[i * N_pad], sizeof(double) * N);
    }
}

/**
 * @brief End-to-End parallel 2D Register-Tiled AVX-256 multiplication with zero-padding.
 */
__attribute__((noinline))
inline void multiplyTiledAVX256PaddedOMP_2DReg(const double* A, const double* B, double* C,
                                              size_t M, size_t N, size_t K) {
    if (!validateMatrixArgs(A, B, C, M, N, K)) {
        return;
    }

    if (M % 32 == 0 && N % 32 == 0 && K % 32 == 0) {
        multiplyTiledAVX256OMP_2DReg_KernelPadded(A, B, C, M, N, K);
        return;
    }

    size_t M_pad = roundUpToMultiple(M, 32);
    size_t N_pad = roundUpToMultiple(N, 32);
    size_t K_pad = roundUpToMultiple(K, 32);

    // make_unique<double[]> zeroes padding edges required by A_pad/B_pad (C_pad is memset).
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

    multiplyTiledAVX256OMP_2DReg_KernelPadded(
        A_pad.get(), B_pad.get(), C_pad.get(), M_pad, N_pad, K_pad);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < M; ++i) {
        std::memcpy(&C[i * N], &C_pad[i * N_pad], sizeof(double) * N);
    }
}

/**
 * @brief Compares two matrices element-wise within a floating-point tolerance.
 *
 * @param ref Expected matrix data.
 * @param test Computed matrix data.
 * @param size Total number of elements (M * N).
 * @param tolerance Max allowed absolute difference per element.
 * @return true if all elements match, false otherwise.
 */
inline bool verifyResult(const double* ref, const double* test,
                         size_t size, double tolerance = 1e-9) {
    if (!ref || !test) {
        std::cerr << "verifyResult: null pointer provided.\n";
        return false;
    }
    if (size == 0) {
        return true;
    }
    for (size_t i = 0; i < size; ++i) {
        if (std::fabs(ref[i] - test[i]) > tolerance) {
            std::cerr << "Mismatch at index " << i 
                      << ": expected " << ref[i] << ", got " << test[i] << "\n";
            return false;
        }
    }
    return true;
}

#endif // MATRIX_MULT_H
