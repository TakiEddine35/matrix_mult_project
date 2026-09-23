CXX = g++
CXXFLAGS = -O3 -Wall -Wextra -mavx2 -mfma -fopenmp -Iinclude -std=c++17

TARGET = bin/matrix_mult
SRC = src/main.cpp

TEST_TARGET = bin/test_matrix_mult
TEST_SRC = tests/test_matrix_mult.cpp

all: $(TARGET)

$(TARGET): $(SRC) include/matrix_mult.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

test: $(TEST_TARGET)
	./$(TEST_TARGET)

$(TEST_TARGET): $(TEST_SRC) include/matrix_mult.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(TEST_SRC) -o $(TEST_TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf bin

.PHONY: all run test clean

