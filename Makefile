CC      ?= cc
CFLAGS  := -O3 -std=c17 -Wall -Wextra -Wpedantic
INCLUDE := -Isrc

SRC   := src/kernels.c
TEST  := build/test_kernels
BENCH := build/bench

.PHONY: all test bench check clean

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
