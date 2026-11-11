CXX = g++
CXXFLAGS = -O3 -Wall -Wextra -mavx2 -mfma -fopenmp -Iinclude -std=c++17

TARGET = bin/matrix_mult
SRC = src/main.cpp

all: $(TARGET)

$(TARGET): $(SRC) include/matrix_mult.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

test:
	@cmake -B build
	@cmake --build build --target test_matrix_mult
	@ctest --test-dir build --output-on-failure

run: $(TARGET)
	./$(TARGET)

bench_openblas: benchmarks/bench_openblas.cpp include/matrix_mult.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) benchmarks/bench_openblas.cpp -lopenblas -o bin/bench_openblas

clean:
	rm -rf bin

clean-all: clean
	rm -rf build

.PHONY: all run test clean clean-all bench_openblas
