CC      ?= cc
CFLAGS  := -O3 -std=c17 -Wall -Wextra -Wpedantic
INCLUDE := -Isrc

SRC   := src/kernels.c
TEST  := build/test_kernels
BENCH := build/bench

.PHONY: all test bench check clean hip

all: $(TEST) $(BENCH)

$(TEST): tests/test_kernels.c $(SRC) src/kernels.h
	@mkdir -p build
	$(CC) $(CFLAGS) $(INCLUDE) -o $@ tests/test_kernels.c $(SRC)

$(BENCH): bench/bench.c $(SRC) src/kernels.h
	@mkdir -p build
	$(CC) $(CFLAGS) $(INCLUDE) -o $@ bench/bench.c $(SRC)

test: $(TEST)
	./$(TEST)

bench: $(BENCH)
	./$(BENCH)

check: test bench

clean:
	rm -rf build

# HIP port of the GPU twins, benchmarked on the local ROCm device.
hip:
	nix-shell -p rocmPackages.clr rocmPackages.hipcc --run \
	  'hipcc -O3 cuda/gemv_hip.cpp -o build/gemv_hip && ./build/gemv_hip'
