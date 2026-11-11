cmake_minimum_required(VERSION 3.14)
project(MatrixMultProject LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

set(PROJECT_COMPILE_OPTIONS
    -O3
    -Wall
    -Wextra
    -mavx2
    -mfma
)

# -------------------------------------------------------------
# Main Benchmarking Executable
# -------------------------------------------------------------
add_executable(matrix_mult src/main.cpp)
target_include_directories(matrix_mult PRIVATE include)
target_compile_options(matrix_mult PRIVATE ${PROJECT_COMPILE_OPTIONS})
target_link_libraries(matrix_mult PRIVATE OpenMP::OpenMP_CXX)

# -------------------------------------------------------------
# GoogleTest Integration via FetchContent (Zero manual install)
# -------------------------------------------------------------
enable_testing()
include(FetchContent)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)
# For Windows: Prevent overriding parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(test_matrix_mult tests/test_matrix_mult.cpp)
target_include_directories(test_matrix_mult PRIVATE include)
target_compile_options(test_matrix_mult PRIVATE ${PROJECT_COMPILE_OPTIONS})
target_link_libraries(test_matrix_mult PRIVATE
    OpenMP::OpenMP_CXX
    GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(test_matrix_mult)
