#include "matrix_mult.h"
#include <iostream>
#include <vector>
#include <functional>
#include <string>
#include <cassert>

// Test counters
static int g_tests_run = 0;
static int g_tests_passed = 0;

#define TEST_ASSERT(cond, msg) do { \
    g_tests_run++; \
    if (cond) { \
        g_tests_passed++; \
    } else { \
        std::cerr << "  [FAIL] " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
    } \
} while (0)

using GemmFunc = std::function<void(const double*, const double*, double*, size_t, size_t, size_t)>;

struct Variant {
    std::string name;
    GemmFunc func;
};

static const std::vector<Variant> g_variants = {
    {"multiplyNaive",               multiplyNaive},
    {"multiplyAVX256",              multiplyAVX256},
    {"multiplyAVX256OMP",           multiplyAVX256OMP},
    {"multiplyTiledAVX256",         multiplyTiledAVX256},
    {"multiplyTiledAVX256OMP",      multiplyTiledAVX256OMP},
    {"multiplyTiledAVX256_4x",      multiplyTiledAVX256_4x},
    {"multiplyTiledAVX256OMP_4x",   multiplyTiledAVX256OMP_4x},
    {"multiplyTiledAVX256Padded",    multiplyTiledAVX256Padded},
    {"multiplyTiledAVX256PaddedOMP", multiplyTiledAVX256PaddedOMP}
};

void testNullPointers() {
    std::cout << "[TEST] Null pointer validation...\n";
    double dummy = 1.0;

    for (const auto& v : g_variants) {
        // Null A
        bool threw_A = false;
        try {
            v.func(nullptr, &dummy, &dummy, 1, 1, 1);
        } catch (const std::invalid_argument&) {
            threw_A = true;
        }
        TEST_ASSERT(threw_A, v.name + ": expected std::invalid_argument for null A");

        // Null B
        bool threw_B = false;
        try {
            v.func(&dummy, nullptr, &dummy, 1, 1, 1);
        } catch (const std::invalid_argument&) {
            threw_B = true;
        }
        TEST_ASSERT(threw_B, v.name + ": expected std::invalid_argument for null B");

        // Null C
        bool threw_C = false;
        try {
            v.func(&dummy, &dummy, nullptr, 1, 1, 1);
        } catch (const std::invalid_argument&) {
            threw_C = true;
        }
        TEST_ASSERT(threw_C, v.name + ": expected std::invalid_argument for null C");
    }

    // verifyResult null checks
    TEST_ASSERT(!verifyResult(nullptr, &dummy, 1), "verifyResult should fail on null ref");
    TEST_ASSERT(!verifyResult(&dummy, nullptr, 1), "verifyResult should fail on null test");
    TEST_ASSERT(verifyResult(&dummy, &dummy, 0),   "verifyResult should pass on size 0");
}

void testZeroDimensions() {
    std::cout << "[TEST] Zero dimension handling (M=0, N=0, K=0)...\n";
    std::vector<double> A(16, 1.0);
    std::vector<double> B(16, 2.0);
    std::vector<double> C(16, 99.0);

    for (const auto& v : g_variants) {
        // M = 0: Should return safely without modifying memory
        C.assign(16, 99.0);
        v.func(A.data(), B.data(), C.data(), 0, 4, 4);
        TEST_ASSERT(C[0] == 99.0, v.name + ": M=0 should not touch output buffer");

        // N = 0: Should return safely without modifying memory
        C.assign(16, 99.0);
        v.func(A.data(), B.data(), C.data(), 4, 0, 4);
        TEST_ASSERT(C[0] == 99.0, v.name + ": N=0 should not touch output buffer");

        // K = 0: Mathematical result is an M x N zero matrix
        C.assign(16, 99.0);
        v.func(A.data(), B.data(), C.data(), 4, 4, 0);
        bool all_zero = true;
        for (double val : C) {
            if (val != 0.0) { all_zero = false; break; }
        }
        TEST_ASSERT(all_zero, v.name + ": K=0 should zero output buffer");
    }
}

void testMatrixShape(size_t M, size_t N, size_t K, const std::string& shape_name) {
    std::cout << "  Testing " << shape_name << " (" << M << "x" << K << " * " << K << "x" << N << ")...\n";

    std::vector<double> A(M * K);
    std::vector<double> B(K * N);
    std::vector<double> C_ref(M * N, 0.0);
    std::vector<double> C_test(M * N, 0.0);

    for (size_t i = 0; i < M * K; ++i) {
        A[i] = static_cast<double>((i % 17) + 1) * 0.25;
    }
    for (size_t i = 0; i < K * N; ++i) {
        B[i] = static_cast<double>((i % 23) + 1) * 0.5;
    }

    // Baseline calculation
    multiplyNaive(A.data(), B.data(), C_ref.data(), M, N, K);

    // Verify all other 6 variants
    for (size_t idx = 1; idx < g_variants.size(); ++idx) {
        std::fill(C_test.begin(), C_test.end(), -1.0);
        g_variants[idx].func(A.data(), B.data(), C_test.data(), M, N, K);
        bool match = verifyResult(C_ref.data(), C_test.data(), M * N);
        TEST_ASSERT(match, g_variants[idx].name + " failed on shape " + shape_name);
    }
}

void testVariousShapes() {
    std::cout << "[TEST] Non-standard and boundary matrix shapes...\n";
    testMatrixShape(1, 1, 1, "1x1x1 (Minimal scalar)");
    testMatrixShape(2, 3, 2, "2x3x2 (Sub-vector width)");
    testMatrixShape(4, 4, 4, "4x4x4 (Exact 1 vector width)");
    testMatrixShape(7, 5, 9, "7x5x9 (Odd non-multiples)");
    testMatrixShape(16, 16, 16, "16x16x16 (Exact 4-vector unroll)");
    testMatrixShape(31, 31, 31, "31x31x31 (Binary waterfall cleanup: 16+8+4+3)");
    testMatrixShape(32, 32, 32, "32x32x32 (Exact 1 cache tile)");
    testMatrixShape(33, 33, 33, "33x33x33 (Tile crossing: 32+1)");
    testMatrixShape(65, 35, 40, "65x35x40 (Asymmetric boundary tiles)");
}

int main() {
    std::cout << "========================================================\n";
    std::cout << " MATRIX MULTIPLICATION BOUNDARY & EDGE-CASE TEST SUITE  \n";
    std::cout << "========================================================\n";

    testNullPointers();
    testZeroDimensions();
    testVariousShapes();

    std::cout << "\n--------------------------------------------------------\n";
    std::cout << "Test Summary: " << g_tests_passed << " / " << g_tests_run << " assertions passed.\n";

    if (g_tests_passed == g_tests_run) {
        std::cout << "Result: ALL TESTS PASSED!\n";
        std::cout << "--------------------------------------------------------\n";
        return 0;
    } else {
        std::cerr << "Result: SOME TESTS FAILED!\n";
        std::cout << "--------------------------------------------------------\n";
        return 1;
    }
}
