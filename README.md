# High-Performance C++ Matrix Multiplication

This repository explores the step-by-step performance optimization of dense matrix multiplication ($C = A \times B$) in C++.
Starting from a textbook $O(N^3)$ implementation, it progressively applies parallelization, cache-blocking (tiling), SIMD vectorization (AVX-256), loop unrolling, memory padding, and **2D register tiling** to achieve near-peak hardware performance.

The project comprises ~1,710 lines of C++ across 4 source files, implementing **15 kernel functions** benchmarked in a **13-step progression**, with correctness verified by an **18-test GoogleTest** harness across 5 test suites.

## 📁 Project Structure

```
matrix_mult_project/
├── CMakeLists.txt              # CMake build config + GoogleTest via FetchContent
├── Makefile                    # Lightweight standalone build + CTest integration
├── LICENSE                     # MIT License
├── README.md
├── .gitignore
├── include/
│   └── matrix_mult.h           # Header-only library: 15 GEMM kernels + 3 utilities (906 lines)
├── src/
│   └── main.cpp                # 13-step benchmark harness + CLI single-mode runner (339 lines)
├── tests/
│   └── test_matrix_mult.cpp    # GoogleTest suite: 18 test cases across 5 suites (255 lines)
└── benchmarks/
    └── bench_openblas.cpp      # Standalone head-to-head OpenBLAS benchmark harness (209 lines)
```

## 🖥️ Target Hardware Profile

All benchmarks were collected on the following system:

| Component | Specification |
| :--- | :--- |
| **CPU** | AMD Ryzen 5 PRO 4650U (Zen 2 microarchitecture) |
| **Cores / Threads** | 6 cores / 12 threads |
| **Base / Boost Clock** | 2.1 GHz / 4.0 GHz (sustained ~3.0 GHz all-core) |
| **L1 Data Cache** | 32 KB per core (8-way, 64-byte cache lines) |
| **L2 Cache** | 512 KB per core |
| **L3 Cache** | 4 MB shared |
| **SIMD Width** | 256-bit (AVX2 + FMA3) — 4 doubles per vector |
| **FMA Execution Ports** | 2 independent 256-bit FMA units (Port 0 and Port 1) |
| **Theoretical Single-Core Peak** | $2 \text{ FMA units} \times 4 \text{ doubles} \times 2 \text{ ops} \times 4.0 \text{ GHz} = 64.0 \text{ GFLOPS (boost)}$ |
| **Theoretical All-Core Peak** | $6 \text{ cores} \times 16 \text{ FLOPs/cycle} \times 2.1\text{--}3.0 \text{ GHz} = 201.6\text{--}288.0 \text{ GFLOPS}$ |
| **Compiler** | GCC 11, flags: `-O3 -mavx2 -mfma -fopenmp` |

## 🚀 Optimization Journey & Benchmarks

The project benchmarks implementations progressing from naive scalar loops up to production-grade register-tiled micro-kernels. The 13 steps are grouped into 4 optimization phases.

*Benchmarks run on $2050 \times 2050$ matrices (double precision, $\sim$17.2 GFLOP per multiply).*

### Phase 1: Baseline & Vectorization

| Step | Implementation | Optimization Technique | GFLOPS | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Naive Sequential | Textbook $i$-$j$-$k$ scalar loop | ~0.5 | 1.0x |
| 2 | AVX-256 | Loop reordering ($i$-$k$-$j$) + 256-bit SIMD vectorization | ~3.5 | 7x |
| 3 | AVX-256 + OpenMP | Multi-threaded SIMD across row chunks | ~7.5 | 15x |

### Phase 2: Cache Tiling & Loop Unrolling

| Step | Implementation | Optimization Technique | GFLOPS | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| 4 | Tiled AVX (2x unroll) | $32 \times 32$ cache tiling + 2-way SIMD unrolling + Binary Waterfall | ~4.5 | 9x |
| 5 | Tiled AVX (4x unroll) | $32 \times 32$ cache tiling + 4-way SIMD unrolling + Binary Waterfall | ~5.0 | 10x |
| 6 | Tiled AVX + OMP (2x) | Multi-threaded tiled kernel (2x unroll) | ~13.0 | 26x |
| 7 | Tiled AVX + OMP (4x) | Multi-threaded tiled kernel (4x unroll) | ~15.0 | 30x |

### Phase 3: Zero-Padding (Branchless Inner Loops)

| Step | Implementation | Optimization Technique | GFLOPS | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| 8 | Padded (E2E) | Zero-pad to multiples of 32 + 4x unroll (single-threaded, includes copy) | ~11.0 | 22x |
| 9 | Padded (Compute) | Pure padded kernel only (no copy overhead) | ~11.5 | 23x |
| 10 | Padded + OMP (E2E) | Multi-threaded padded kernel (includes copy overhead) | ~29.0 | 58x |
| 11 | Padded + OMP (Compute) | Pure padded kernel only (multi-threaded, no copy) | ~35.0 | 70x |

### Phase 4: 2D Register Tiling ($4 \times 8$ Micro-Kernel)

| Step | Implementation | Optimization Technique | GFLOPS | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| 12 | 2D Reg Tiled + OMP (E2E) | $4 \times 8$ register tile + 2x K-unroll + OMP (includes padding/copy) | ~44.0 | 88x |
| 13 | **2D Reg Tiled + OMP (Compute)** | **Core micro-kernel: 8 YMM accumulators, dual FMA pipelining** | **~55–66** | **110–133x** |

> **E2E** = End-to-End timing (includes zero-padding allocation and copy-back).
> **Compute** = Pure kernel timing on pre-padded buffers (isolates arithmetic throughput).
>
> *Note on Phase 4:* The 13-step suite benchmarks multi-core scaling for the 2D micro-kernel. The single-threaded 2D register baseline (~24.7–30.9 GFLOPS) is benchmarked separately via `./bin/matrix_mult padded_2d`.

## 🧠 Key Pedagogical Concepts Covered

1. **Cache Locality (Spatial Tiling):** Breaking matrices into $32 \times 32$ tiles ($24 \text{ KB}$ for $A, B, C$) so working sets fit entirely inside the core's private $32 \text{ KB}$ L1D cache, eliminating DRAM stalls.
2. **SIMD Vectorization (AVX-256):** Using `_mm256_loadu_pd`, `_mm256_fmadd_pd`, and `_mm256_storeu_pd` intrinsics to compute 4 double-precision fused multiply-adds per CPU cycle.
3. **The "Binary Waterfall" vs. Zero-Padding:**
   - **The Waterfall:** Handles non-multiple dimensions ($2050 \pmod{32} \neq 0$) using cascading power-of-2 cleanup loops ($16 \to 8 \to 4 \to 1$).
   - **Zero-Padding:** Trades minimal memory (~2.9% for $2050 \times 2050$) to align strides to 32, eliminating all boundary branches and remainder loops.
4. **2D Register Tiling (Outer-Product Micro-Kernel):**
   - Accumulates a $4 \times 8$ submatrix of $C$ directly within **8 YMM registers** across the entire $K$ loop.
   - **Eliminates intermediate loads and stores of $C$** in the inner loop, boosting arithmetic intensity to 8 FMAs per 2 vector loads.
   - Unrolls the $K$ loop $2\times$ to keep Zen 2's dual hardware FMA execution ports (Port 0 and Port 1) saturated every cycle.

   ```
   Matrix C Tile (4 rows x 8 cols in 8 YMM registers):

         Col 0..3 (ymm0)     Col 4..7 (ymm1)
   Row 0: [   c00   ]        [   c01   ]   <- 2x 256-bit YMM registers
   Row 1: [   c10   ]        [   c11   ]   <- 2x 256-bit YMM registers
   Row 2: [   c20   ]        [   c21   ]   <- 2x 256-bit YMM registers
   Row 3: [   c30   ]        [   c31   ]   <- 2x 256-bit YMM registers

   Register File Budget (11 / 16 YMM registers used):
   - 8 Accumulators : c00, c01, c10, c11, c20, c21, c30, c31 (hold 4x8 of C)
   - 2 Streaming B  : b0_0, b0_1 (stream 1x8 elements of B per K step)
   - 1 Broadcast A  : a0_0 (broadcast 1 scalar of A across 4 vector lanes)
   ```

## 🗺️ Implementation Map

The header-only library `include/matrix_mult.h` contains all 15 kernel functions. This table maps each function to its optimization technique and source location:

### Utility Functions

| Function | Purpose | Lines |
| :--- | :--- | :--- |
| `validateMatrixArgs` | Null-pointer checks, zero-dimension handling | 37–50 |
| `roundUpToMultiple` | Rounds dimensions to nearest multiple of $N$ | 443–447 |
| `verifyResult` | Element-wise numerical comparison within tolerance | 887–904 |

### End-to-End GEMM Implementations

These functions accept raw user matrices and handle all boundary logic internally:

| Function | Technique | Threading | Lines |
| :--- | :--- | :--- | :--- |
| `multiplyNaive` | Textbook $i$-$j$-$k$ scalar | Single | 61–76 |
| `multiplyAVX256` | AVX-256 $i$-$k$-$j$ + scalar remainder | Single | 86–112 |
| `multiplyAVX256OMP` | AVX-256 + OpenMP row partitioning | Multi | 121–147 |
| `multiplyTiledAVX256` | $32 \times 32$ tiling + Binary Waterfall (2x unroll) | Single | 157–211 |
| `multiplyTiledAVX256OMP` | $32 \times 32$ tiling + Binary Waterfall (2x unroll) + OMP | Multi | 220–273 |
| `multiplyTiledAVX256_4x` | $32 \times 32$ tiling + Binary Waterfall (4x unroll) | Single | 282–358 |
| `multiplyTiledAVX256OMP_4x` | $32 \times 32$ tiling + Binary Waterfall (4x unroll) + OMP | Multi | 364–438 |
| `multiplyTiledAVX256Padded` | Zero-padded 4x unroll (E2E wrapper) | Single | 555–587 |
| `multiplyTiledAVX256PaddedOMP` | Zero-padded 4x unroll (E2E wrapper) | Multi | 593–629 |
| `multiplyTiledAVX256Padded_2DReg` | $4 \times 8$ register-tiled (E2E wrapper) | Single | 799–833 |
| `multiplyTiledAVX256PaddedOMP_2DReg` | $4 \times 8$ register-tiled (E2E wrapper) | Multi | 839–876 |

### Core Padded Kernels (Compute-Only)

These operate directly on pre-padded buffers with dimensions guaranteed to be multiples of 32:

| Function | Technique | Threading | Lines |
| :--- | :--- | :--- | :--- |
| `multiplyTiledAVX256_KernelPadded` | 1D SIMD 4x unrolled on padded data | Single | 457–498 |
| `multiplyTiledAVX256OMP_KernelPadded` | 1D SIMD 4x unrolled on padded data + OMP | Multi | 505–546 |
| `multiplyTiledAVX256_2DReg_KernelPadded` | $4 \times 8$ register tile, 2x K-unroll | Single | 639–712 |
| `multiplyTiledAVX256OMP_2DReg_KernelPadded` | $4 \times 8$ register tile, 2x K-unroll + OMP | Multi | 719–793 |

## 🛡️ Engineering Rigor & Memory Safety

Writing high-performance C++ using raw pointers, dynamic memory allocation, and SIMD intrinsics is notoriously prone to memory leaks and out-of-bounds (OOB) errors.

This repository guarantees memory safety:
- **GoogleTest Suite:** 18 test cases across 5 suites covering `nullptr` injection, a standalone 2x2 hand-computed `multiplyNaive` oracle test, utility functions (`roundUpToMultiple`), $0 \times 0$ dimension edge cases, 10 architectural boundary shapes (e.g., 31x31, 33x33, 65x35x40, 128x128), and 4 strictly aligned padded kernel shapes verified against the textbook baseline.
- **Valgrind Verified:** All implementations report **0 memory leaks and 0 invalid reads/writes**.
- **Modern C++ Memory Management:** All dynamic matrix allocations across the header library and benchmark driver use `std::unique_ptr<double[]>` (and `std::vector<double>` in the OpenBLAS and test harnesses) for zero-cost, exception-safe RAII lifetime management with no manual `delete[]`.
- **Defensive Arguments:** Inputs are validated via `validateMatrixArgs` throwing `std::invalid_argument` where appropriate.

## 🔬 Context & Comparison with Production BLAS (OpenBLAS)

To benchmark against the industry "speed-of-light" ceiling, our implementations were evaluated alongside **OpenBLAS (`cblas_dgemm`)** on the same hardware ($2050 \times 2050$ doubles, 10-run median with per-section warmup):

### Multi-Threaded Comparison (12 threads)

> *Note: Thread count shown reflects the reference hardware (6C/12T); the benchmark harness dynamically detects and scales across available cores via `omp_get_max_threads()`.*

| Implementation | Throughput (GFLOPS) | Gap vs OpenBLAS |
| :--- | :--- | :--- |
| **Custom 1D Unrolled Kernel** | ~35.0 GFLOPS | 2.6x slower |
| **Custom 2D Register-Tiled Kernel** | **~60.5 GFLOPS** | **Only ~1.5x slower** |
| **OpenBLAS (`cblas_dgemm`)** | ~91.3 GFLOPS | Baseline (Hand-tuned ASM) |

### Single-Threaded Comparison (1 thread)

| Implementation | Throughput (GFLOPS) | Gap vs OpenBLAS |
| :--- | :--- | :--- |
| **Custom 1D Unrolled Kernel** | ~10.8 GFLOPS | 4.3x slower |
| **Custom 2D Register-Tiled Kernel** | **~24.7 GFLOPS** | **Only ~1.9x slower** |
| **OpenBLAS (`cblas_dgemm`)** | ~46.9 GFLOPS | Baseline (Hand-tuned ASM) |

*By introducing 2D register tiling, our pure C++ implementation jumped from 10.8 $\to$ 24.7 GFLOPS on a single core (with cold burst runs reaching 30.9–31.6 GFLOPS) and 35.0 $\to$ 60.5 GFLOPS across 12 threads (with cold burst runs reaching 74.3–77.3 GFLOPS), closing the gap with hand-tuned assembly OpenBLAS to within 1.5x.*

*Numerical consistency with OpenBLAS was verified within floating-point tolerance ($10^{-6}$).*

### Remaining Advantages of Production BLAS

1. **GotoBLAS 3-Tier Cache Blocking:** Partitions matrices hierarchically across L3, L2, L1, and registers simultaneously.
2. **Contiguous Memory Packing:** Packs sub-panels of matrix $B$ into temporary contiguous scratchpads, eliminating TLB page misses and cache bank conflicts.
3. **Assembly-Level Register Allocation:** OpenBLAS uses an $M_r \times N_r = 6 \times 8$ or $8 \times 6$ micro-kernel written in raw assembly, keeping 12–14 YMM registers active as accumulators.
4. **Low-Latency Pthread Pool:** Bypasses OpenMP runtime barrier synchronization overhead with a dedicated thread pool.

## 🛠️ Build and Run

### Prerequisites
- C++17 compatible compiler (GCC 9+ or Clang 10+ recommended)
- CMake 3.14+
- CPU supporting AVX-256 (`-mavx2`, `-mfma`)
- OpenMP

### Compilation (CMake)

```bash
# Configure the project (automatically downloads GoogleTest via FetchContent)
cmake -B build

# Build the benchmark executable and test suite
cmake --build build

# Run the GoogleTest test suite via CTest
ctest --test-dir build --output-on-failure
```

### Compilation (Makefile)

```bash
make                 # Build bin/matrix_mult
make test            # Build and run GoogleTest suite via CMake/CTest
make bench_openblas  # Build standalone OpenBLAS benchmark harness
make clean           # Remove bin/ directory
make clean-all       # Remove bin/ and build/ directories
```

### Execution

```bash
# Run all 13 benchmark steps (default: 2050x2050)
./bin/matrix_mult

# Run all benchmarks with custom dimensions (M=1024, N=512, K=256)
./bin/matrix_mult all 1024 512 256

# Run a single variant in isolation (useful for perf stat profiling)
./bin/matrix_mult padded_2d_omp 2048 2048 2048

# Run head-to-head OpenBLAS benchmark (requires libopenblas-dev)
make bench_openblas && ./bin/bench_openblas

# Verify memory safety with Valgrind
valgrind --leak-check=full ./bin/matrix_mult padded_2d 256 256 256
```

**Available single-variant modes:**

| Mode | Implementation |
| :--- | :--- |
| `naive` | Textbook $i$-$j$-$k$ scalar |
| `avx` | AVX-256 vectorized ($i$-$k$-$j$) |
| `avx_omp` | AVX-256 + OpenMP |
| `tiled` | $32 \times 32$ tiled AVX (2x unroll; alias: `tiled_2x`) |
| `tiled_4x` | $32 \times 32$ tiled AVX (4x unroll) |
| `tiled_omp` | $32 \times 32$ tiled AVX + OMP (2x unroll; alias: `tiled_omp_2x`) |
| `tiled_omp_4x` | $32 \times 32$ tiled AVX + OMP (4x unroll) |
| `padded` | Zero-padded 4x unroll (single-threaded E2E) |
| `padded_omp` | Zero-padded 4x unroll + OMP (E2E) |
| `padded_2d` | $4 \times 8$ register-tiled (single-threaded E2E) |
| `padded_2d_omp` | $4 \times 8$ register-tiled + OMP (E2E) |

## 🔭 Future Optimizations

The remaining ~1.5x gap with OpenBLAS exists entirely within the AVX2 regime (both implementations use 256-bit vectors on this hardware). The gap could be narrowed with the following techniques, listed in order of expected impact:

### Feasible on Current Hardware (AVX2 / Zen 2)

1. **GotoBLAS Panel Packing:** Copy sub-panels of $B$ into contiguous temporary buffers to eliminate TLB misses and cache set conflicts during the inner micro-kernel loop. With `N_pad = 2080`, consecutive row loads of $B$ are ~16.6 KB apart, causing L1 DTLB thrashing and cache set aliasing on every tile iteration. Packing into sequential memory eliminates both. Expected gain: ~15–25% single-threaded, ~25–40% multi-threaded (where strided access contention across threads amplifies the penalty).

2. **Larger Micro-Kernel ($6 \times 8$) via Inline Assembly:** Expanding from $4 \times 8$ (8 YMM accumulators) to $6 \times 8$ (12 YMM accumulators) increases $B$-vector reuse from 4 to 6 rows per load pair, raising arithmetic intensity by ~50%. This requires $12 + 2 + 2 = 16$ YMM registers with zero spills — **inline assembly is a prerequisite**, not a nice-to-have; GCC/Clang will almost certainly spill registers at this saturation level when using C++ intrinsics alone, negating the throughput gain.

3. **Hierarchical Cache Blocking (L3 → L2 → L1 → Registers):** Our current implementation uses single-level $32 \times 32$ L1 tiling. OpenBLAS partitions matrices into $M_c \times K_c$ panels sized for L2 (~512 KB on Zen 2), then further into $K_c \times N_r$ micro-panels for L1. This multi-level blocking keeps the L2→L1 refill pipeline continuously fed and reduces L3/DRAM stalls on large matrices.

### Hardware Expansion (Beyond Current System)

4. **AVX-512 for Zen 4+ / Intel Xeon:** On CPUs supporting 512-bit SIMD, the micro-kernel can process 8 doubles per vector instruction. Combined with the expanded 32 ZMM register file, an $8 \times 16$ or $6 \times 32$ tile becomes feasible. *Note: This does not close the current measured gap, since OpenBLAS would also leverage AVX-512 on such hardware. The relative benefit depends on how well our cache blocking and packing compete at the wider vector width.*

---
*Developed as a demonstration of systematic low-level C++ performance engineering — focusing on CPU microarchitecture, SIMD pipelining, cache-aware data layouts, 2D register tiling, and memory safety.*
