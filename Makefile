.PHONY: native test-native benchmark-native
native: runs/native/hindi

runs/native/hindi: runtime/main.cpp
	mkdir -p runs/native
	$(CXX) -std=c++17 -Wall -Wextra -O3 -march=native -fopenmp-simd $< -o $@

test-native: native
	python native.py test

benchmark-native: native
	python native.py benchmark
