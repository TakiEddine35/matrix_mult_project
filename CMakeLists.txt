cmake_minimum_required(VERSION 3.14)
project(MatrixMultProject LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(matrix_mult src/main.cpp)

target_include_directories(matrix_mult PRIVATE include)

target_compile_options(matrix_mult PRIVATE
    -O3
    -Wall
    -Wextra
    -mavx2
    -mfma
)

target_link_libraries(matrix_mult PRIVATE OpenMP::OpenMP_CXX)

