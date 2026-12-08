/**
 * @file test_matrix_mult.cpp
 * @brief GoogleTest unit and boundary verification suite for all matrix multiplication kernels.
 */

#include <gtest/gtest.h>
#include "matrix_mult.h"
#include <vector>
#include <string>
#include <functional>

// Signature for all GEMM implementations
using GemmFunc = std::function<void(const double*, const double*, double*, size_t, size_t, size_t)>;

struct Variant {
    std::string name;
    GemmFunc func;
};

// All implementations to test
static const std::vector<Variant> g_variants = {
    {"multiplyNaive",               multiplyNaive},
    {"multiplyAVX256",              multiplyAVX256},
    {"multiplyAVX256OMP",           multiplyAVX256OMP},
    {"multiplyTiledAVX256",         multiplyTiledAVX256},
    {"multiplyTiledAVX256OMP",      multiplyTiledAVX256OMP},
    {"multiplyTiledAVX256_4x",      multiplyTiledAVX256_4x},
    {"multiplyTiledAVX256OMP_4x",   multiplyTiledAVX256OMP_4x},
    {"multiplyTiledAVX256Padded",       multiplyTiledAVX256Padded},
    {"multiplyTiledAVX256PaddedOMP",    multiplyTiledAVX256PaddedOMP},
    {"multiplyTiledAVX256Padded_2D",    multiplyTiledAVX256Padded_2DReg},
    {"multiplyTiledAVX256PaddedOMP_2D", multiplyTiledAVX256PaddedOMP_2DReg}
};

// Compute-only padded kernels (require M, N, K to be strict multiples of 32)
static const std::vector<Variant> g_paddedKernels = {
    {"multiplyTiledAVX256_KernelPadded",          multiplyTiledAVX256_KernelPadded},
    {"multiplyTiledAVX256OMP_KernelPadded",       multiplyTiledAVX256OMP_KernelPadded},
    {"multiplyTiledAVX256_2DReg_KernelPadded",    multiplyTiledAVX256_2DReg_KernelPadded},
    {"multiplyTiledAVX256OMP_2DReg_KernelPadded", multiplyTiledAVX256OMP_2DReg_KernelPadded}
};

// ============================================================================
// Suite 1: Defensive Programming & Null Pointer Checks
// ============================================================================
TEST(MatrixMultSafety, NullPointerThrowsInvalidArgument) {
    double dummy = 1.0;

    for (const auto& v : g_variants) {
        // Null A
        EXPECT_THROW(v.func(nullptr, &dummy, &dummy, 1, 1, 1), std::invalid_argument)
            << v.name << " failed to throw for null A";

        // Null B
        EXPECT_THROW(v.func(&dummy, nullptr, &dummy, 1, 1, 1), std::invalid_argument)
            << v.name << " failed to throw for null B";

        // Null C
        EXPECT_THROW(v.func(&dummy, &dummy, nullptr, 1, 1, 1), std::invalid_argument)
            << v.name << " failed to throw for null C";
    }

    // verifyResult safety and correctness checks
    EXPECT_FALSE(verifyResult(nullptr, &dummy, 1));
    EXPECT_FALSE(verifyResult(&dummy, nullptr, 1));
    EXPECT_TRUE(verifyResult(&dummy, &dummy, 0));
    double a = 1.0, b = 2.0;
    EXPECT_FALSE(verifyResult(&a, &b, 1, 1e-9));
    EXPECT_TRUE(verifyResult(&a, &a, 1, 1e-9));
}

TEST(MatrixMultSafety, NaiveHandComputedOracle) {
    // A = [1 2; 3 4], B = [5 6; 7 8] -> C = [19 22; 43 50]
    const double A[] = {1.0, 2.0, 3.0, 4.0};
    const double B[] = {5.0, 6.0, 7.0, 8.0};
    double C[4] = {};
    multiplyNaive(A, B, C, 2, 2, 2);
    EXPECT_DOUBLE_EQ(C[0], 19.0);
    EXPECT_DOUBLE_EQ(C[1], 22.0);
    EXPECT_DOUBLE_EQ(C[2], 43.0);
    EXPECT_DOUBLE_EQ(C[3], 50.0);
}

// ============================================================================
// Suite 2: Utility Functions
// ============================================================================
TEST(MatrixMultUtility, RoundUpToMultiple) {
    EXPECT_EQ(roundUpToMultiple(0, 32), 0u);
    EXPECT_EQ(roundUpToMultiple(1, 32), 32u);
    EXPECT_EQ(roundUpToMultiple(15, 32), 32u);
    EXPECT_EQ(roundUpToMultiple(31, 32), 32u);
    EXPECT_EQ(roundUpToMultiple(32, 32), 32u);
    EXPECT_EQ(roundUpToMultiple(33, 32), 64u);
    EXPECT_EQ(roundUpToMultiple(63, 32), 64u);
    EXPECT_EQ(roundUpToMultiple(64, 32), 64u);
    EXPECT_EQ(roundUpToMultiple(100, 32), 128u);
}

// ============================================================================
// Suite 3: Zero Dimension Handling
// ============================================================================
TEST(MatrixMultSafety, ZeroDimensionsHandling) {
    std::vector<double> A(16, 1.0);
    std::vector<double> B(16, 2.0);
    std::vector<double> C(16, 99.0);

    for (const auto& v : g_variants) {
        // M = 0: Should return safely without modifying output buffer
        C.assign(16, 99.0);
        EXPECT_NO_THROW(v.func(A.data(), B.data(), C.data(), 0, 4, 4))
            << v.name << " threw an unexpected exception for M=0";
        EXPECT_DOUBLE_EQ(C[0], 99.0)
            << v.name << " modified memory when M=0";

        // N = 0: Should return safely without modifying output buffer
        C.assign(16, 99.0);
        EXPECT_NO_THROW(v.func(A.data(), B.data(), C.data(), 4, 0, 4))
            << v.name << " threw an unexpected exception for N=0";
        EXPECT_DOUBLE_EQ(C[0], 99.0)
            << v.name << " modified memory when N=0";

        // K = 0: Mathematical product is an M x N zero matrix
        C.assign(16, 99.0);
        EXPECT_NO_THROW(v.func(A.data(), B.data(), C.data(), 4, 4, 0))
            << v.name << " threw an unexpected exception for K=0";
        for (size_t i = 0; i < C.size(); ++i) {
            EXPECT_DOUBLE_EQ(C[i], 0.0)
                << v.name << " failed to zero C[" << i << "] when K=0";
        }
    }
}

// ============================================================================
// Suite 4: Parameterized Tests for Matrix Shapes & Architectural Boundaries
// ============================================================================
struct ShapeParam {
    size_t M;
    size_t N;
    size_t K;
    std::string description;
};

class MatrixShapeTest : public ::testing::TestWithParam<ShapeParam> {};

TEST_P(MatrixShapeTest, CorrectnessAcrossAllVariants) {
    const ShapeParam& param = GetParam();  
    size_t M = param.M;
    size_t N = param.N;
    size_t K = param.K;

    std::vector<double> A(M * K);
    std::vector<double> B(K * N);
    std::vector<double> C_ref(M * N, 0.0);
    std::vector<double> C_test(M * N, 0.0);

    // Initialize deterministic test inputs
    for (size_t i = 0; i < M * K; ++i) {
        A[i] = static_cast<double>((i % 17) + 1) * 0.25;
    }
    for (size_t i = 0; i < K * N; ++i) {
        B[i] = static_cast<double>((i % 23) + 1) * 0.5;
    }

    // Baseline calculation via textbook multiplyNaive
    multiplyNaive(A.data(), B.data(), C_ref.data(), M, N, K);

    // Verify all other variants match Naive within floating-point tolerance
    for (size_t idx = 1; idx < g_variants.size(); ++idx) {
        std::fill(C_test.begin(), C_test.end(), -1.0);
        g_variants[idx].func(A.data(), B.data(), C_test.data(), M, N, K);

        for (size_t i = 0; i < M * N; ++i) {
            ASSERT_NEAR(C_test[i], C_ref[i], 1e-9)
                << g_variants[idx].name << " produced incorrect result at index " << i
                << " for shape: " << param.description
                << " (M=" << M << ", N=" << N << ", K=" << K << ")";
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    ArchitecturalBoundaries,
    MatrixShapeTest,
    ::testing::Values(
        ShapeParam{1, 1, 1, "MinimalScalar_1x1x1"},
        ShapeParam{2, 3, 2, "SubVectorWidth_2x3x2"},
        ShapeParam{4, 4, 4, "ExactOneVector_4x4x4"},
        ShapeParam{7, 5, 9, "OddNonMultiples_7x5x9"},
        ShapeParam{16, 16, 16, "ExactFourVectorUnroll_16x16x16"},
        ShapeParam{31, 31, 31, "BinaryWaterfallCleanup_31x31x31"},
        ShapeParam{32, 32, 32, "ExactOneCacheTile_32x32x32"},
        ShapeParam{33, 33, 33, "TileCrossing_33x33x33"},
        ShapeParam{65, 35, 40, "AsymmetricBoundaryTiles_65x35x40"},
        ShapeParam{128, 128, 128, "MultiTileOMP_128x128x128"}
    ),
    [](const ::testing::TestParamInfo<MatrixShapeTest::ParamType>& info) {
        return info.param.description;
    }
);

// ============================================================================
// Suite 5: Compute-Only Padded Kernels on Strictly Aligned Dimensions (Multiples of 32)
// ============================================================================
class PaddedKernelShapeTest : public ::testing::TestWithParam<ShapeParam> {};

TEST_P(PaddedKernelShapeTest, CorrectnessAcrossPaddedComputeKernels) {
    const ShapeParam& param = GetParam();
    size_t M = param.M;
    size_t N = param.N;
    size_t K = param.K;

    std::vector<double> A(M * K);
    std::vector<double> B(K * N);
    std::vector<double> C_ref(M * N, 0.0);
    std::vector<double> C_test(M * N, -1.0);

    // Initialize deterministic test inputs
    for (size_t i = 0; i < M * K; ++i) {
        A[i] = static_cast<double>((i % 17) + 1) * 0.25;
    }
    for (size_t i = 0; i < K * N; ++i) {
        B[i] = static_cast<double>((i % 23) + 1) * 0.5;
    }

    // Baseline calculation via multiplyNaive
    multiplyNaive(A.data(), B.data(), C_ref.data(), M, N, K);

    // Verify all compute-only padded kernels against reference
    for (const auto& k : g_paddedKernels) {
        // Poison output buffer to verify dirty memory overwrite and complete write coverage
        std::fill(C_test.begin(), C_test.end(), -1.0);
        k.func(A.data(), B.data(), C_test.data(), M, N, K);

        for (size_t i = 0; i < M * N; ++i) {
            ASSERT_NEAR(C_test[i], C_ref[i], 1e-9)
                << k.name << " produced incorrect result at index " << i
                << " for aligned shape: " << param.description
                << " (M=" << M << ", N=" << N << ", K=" << K << ")";
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    AlignedPaddedBoundaries,
    PaddedKernelShapeTest,
    ::testing::Values(
        ShapeParam{32, 32, 32, "ExactOneTile_32x32x32"},
        ShapeParam{32, 64, 32, "Rectangular_32x64x32"},
        ShapeParam{64, 32, 96, "Rectangular_64x32x96"},
        ShapeParam{128, 128, 128, "MultiTileOMP_128x128x128"}
    ),
    [](const ::testing::TestParamInfo<PaddedKernelShapeTest::ParamType>& info) {
        return info.param.description;
    }
);
