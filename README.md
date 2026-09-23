# High-Performance C++ Matrix Multiplication

This repository explores the step-by-step performance optimization of dense Matrix Multiplication ($C = A \times B$) in C++. 
Starting from a textbook $O(N^3)$ implementation, it progressively applies parallelization, cache-blocking (tiling), SIMD vectorization (AVX-256), loop unrolling, and memory-padding techniques to achieve near-peak hardware performance.

## 🚀 Optimization Journey & Benchmarks

The project highlights five key implementations to demonstrate different optimization paradigms.

*Benchmarks run on 2050x2050 matrices (GCC 11, `-O3 -march=native -mavx2 -fopenmp`).*

| Implementation | Description | Performance (GFLOPS) | Speedup vs Naive |
| :--- | :--- | :--- | :--- |
| **Naive** | Textbook 3-nested loop | ~1.5 GFLOPS | 1.0x |
| **Multi-Core (OMP)** | Simple `#pragma omp parallel for` | ~6.0 GFLOPS | 4.0x |
| **Hardware-Aware** | Tiled + AVX-256 + OMP + 4x Unrolled. Includes complex "binary waterfall" boundary handling for non-multiple dimensions. | ~21.0 GFLOPS | 14.0x |
| **Padded (End-to-End)** | Allocates larger memory to pad matrices with zeros to multiples of 32, avoiding boundary checks. Includes allocation and copy overhead. | ~27.3 GFLOPS | 18.2x |
| **Padded (Compute-Only)** | The core kernel of the padded matrices, simulating native tensor framework behavior where data is already aligned. | **~31.5 GFLOPS** | **21.0x** |

## 🧠 Key Pedagogical Concepts Covered

1. **Cache Locality (Tiling):** Breaking matrices into 32x32 tiles to ensure data fits cleanly within the L1/L2 cache, preventing costly RAM fetches.
2. **SIMD Vectorization (AVX-256):** Using `_mm256_loadu_pd`, `_mm256_fmadd_pd`, and `_mm256_storeu_pd` intrinsics to process 4 double-precision floats in a single CPU cycle.
3. **Loop Unrolling:** Unrolling the inner AVX loops 4x to process 16 doubles per step, maximizing CPU instruction pipelining and hiding latency.
4. **The "Binary Waterfall" vs. Zero-Padding:** 
   - **The Waterfall:** The non-padded kernels demonstrate rigorous boundary handling using cascading scalar cleanup loops to safely process edge cases (e.g., matrices of size 2050x2050 with 32x32 tiles).
   - **Zero-Padding:** The padded kernels demonstrate the ultimate performance optimization: trading a tiny amount of memory (~2.9% overhead for 2050x2050) to pad matrix dimensions with zeros. This eliminates branch mispredictions and loop overhead entirely, unlocking peak compute.

## 🛡️ Engineering Rigor & Memory Safety

Writing high-performance C++ using raw pointers, dynamic memory allocation, and SIMD intrinsics is notoriously prone to memory leaks and out-of-bounds (OOB) errors. 

This repository guarantees memory safety:
- **Comprehensive Test Suite:** Includes 129 `assert()`-based tests checking `nullptr`, $0 \times 0$ dimension edge cases, and odd boundary shapes (e.g., 31x31, 33x33).
- **Valgrind Verified:** All implementations, including the memory-intensive padded variants, have been rigorously tested with Valgrind and report **0 memory leaks and 0 invalid reads/writes**.
- **Defensive Arguments:** Inputs are validated via `validateMatrixArgs` throwing `std::invalid_argument` where appropriate.
## 🔬 Context & Comparison with Production BLAS (OpenBLAS)

To benchmark against the industry "speed-of-light" ceiling, the custom padded kernel was evaluated alongside **OpenBLAS (`cblas_dgemm`)** on the same hardware (AMD Ryzen 5 PRO 4650U, $2050 \times 2050$ doubles):

| Implementation | Execution Time | Throughput (GFLOPS) | Architectural Focus |
| :--- | :--- | :--- | :--- |
| **Custom AVX-256 (Compute)** | ~0.47 s | ~36.0 GFLOPS | Single-level L1/L2 tiling, 4x AVX unrolling, zero-padded |
| **OpenBLAS (`cblas_dgemm`)** | ~0.16 – 0.24 s | ~75 – 105 GFLOPS | GotoBLAS 3-level caching, assembly micro-kernels, TLB packing |

*Numerical consistency between the custom implementation and OpenBLAS was verified within floating-point tolerance ($10^{-6}$).*

### Why Production BLAS is ~2.5x Faster:
1. **Multi-Level Hierarchical Blocking (Goto's Algorithm):** While our implementation uses single-level spatial tiling ($32 \times 32$), OpenBLAS partitions matrices across all three cache tiers (L1, L2, and L3) to maximize data reuse.
2. **Memory Packing (TLB Optimization):** OpenBLAS copies sub-matrix panels into contiguous memory buffers prior to multiplication, completely eliminating cache bank conflicts and Translation Lookaside Buffer (TLB) page thrashing.
3. **Hand-Coded Assembly Micro-Kernels:** Utilizing an outer-product register formulation ($M_r \times N_r$), OpenBLAS keeps 12–14 of the CPU's 16 YMM registers active as accumulators, saturating Zen 2's dual FMA execution ports on every cycle.
4. **Low-Latency Thread Pool:** Uses a dedicated, hardware-pinned pthread pool that avoids OpenMP runtime barrier synchronization overhead.

## 🛠️ Build and Run

### Prerequisites
- C++17 compatible compiler (GCC 9+ or Clang 10+ recommended)
- Make
- CPU supporting AVX-256 (`-mavx2`)
- OpenMP

### Compilation

```bash
# Build the main benchmarking executable
make

# Build and run the test suite
make test
```

### Execution

By default, the benchmark runs on `2050x2050` matrices.
```bash
./matrix_mult
```

You can pass custom dimensions via the CLI (e.g., M=1024, N=512, K=256):
```bash
./matrix_mult 1024 512 256
```

---
*Note: Developed as a demonstration of systematic low-level C++ performance engineering—focusing on CPU microarchitecture, SIMD pipelining, cache-aware data layouts, and memory safety.*
