/*
 * Benchmark harness: scalar vs AVX2+FMA GEMV.
 *
 * Reports p50/p99 latency per call and achieved GFLOP/s, plus the spread over
 * repeats so a claimed difference can be judged against noise — the lesson from
 * the tokenizers project.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "kernels.h"

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pct(double *v, int n, double p)
{
    int idx = (int)(p * (n - 1));
    return v[idx];
}

static void bench(int m, int n, int iters, void (*fn)(const float *, const float *, float *, int, int),
                  const char *name)
{
    float *A = malloc(sizeof(float) * (size_t)m * n);
    float *x = malloc(sizeof(float) * n);
    float *y = malloc(sizeof(float) * m);
    for (size_t i = 0; i < (size_t)m * n; i++) A[i] = (float)((i * 7919) % 1000) / 1000.0f;
    for (int i = 0; i < n; i++) x[i] = (float)(i % 17) / 17.0f;

    double *t = malloc(sizeof(double) * iters);
    for (int i = 0; i < iters; i++) {
        double a = now_s();
        fn(A, x, y, m, n);
        t[i] = now_s() - a;
    }
    qsort(t, iters, sizeof(double), cmp_double);

    double p50 = pct(t, iters, 0.50);
    double p99 = pct(t, iters, 0.99);
    double flops = 2.0 * (double)m * n; /* one FMA counted as 2 ops */
    double gflops = flops / p50 / 1e9;
    /* Bytes moved: the matrix dominates at batch 1. */
    double bytes = (double)m * n * sizeof(float);
    double gbps = bytes / p50 / 1e9;

    printf("  %-10s m=%-5d n=%-5d  p50 %8.2f us  p99 %8.2f us  %7.1f GFLOP/s  %6.1f GB/s\n",
           name, m, n, p50 * 1e6, p99 * 1e6, gflops, gbps);

    free(A); free(x); free(y); free(t);
}

int main(int argc, char **argv)
{
    int iters = 300;
    if (argc > 1) iters = atoi(argv[1]);

    printf("impl: %s\n", __builtin_cpu_supports("avx2") ? "avx2 available" : "scalar only");
    printf("iters per shape: %d\n\n", iters);

    int shapes[][2] = {
        {256, 256}, {512, 512}, {1024, 1024},
        {2048, 2048}, {1024, 4096}, {4096, 1024},
    };
    int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));

    for (int i = 0; i < n_shapes; i++) {
        int m = shapes[i][0], n = shapes[i][1];
        printf("shape %d x %d\n", m, n);
        bench(m, n, iters, gemv_force_scalar, "scalar");
        bench(m, n, iters, gemv, "avx2+fma");
        printf("\n");
    }
    return 0;
}
