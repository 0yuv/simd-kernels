/*
 * Dense GEMV/GEMV kernels in plain C, with AVX2 + FMA paths selected at runtime.
 *
 * The problem: y = A·x for a row-major m×n matrix A. This is memory-bandwidth
 * bound at batch 1 (you read the whole matrix to do m·n multiply-adds), so the
 * kernel's job is to stream A efficiently and keep the FMA units fed.
 *
 * Layout of this file:
 *   scalar_ref  - the correctness oracle, no intrinsics
 *   avx2_gemv   - 4 rows per pass, FMA, 8 floats per vector load
 *   gemv        - runtime dispatch to the best available path
 *   gemm_small  - blocked GEMM for batch > 1 (naive but cache-tiled)
 *
 * Every path must produce the same result to within float tolerance.
 */
#include <immintrin.h>
#include <stddef.h>
#include <string.h>

#include "kernels.h"

/* ---- correctness oracle ------------------------------------------------ */

void scalar_gemv(const float *A, const float *x, float *y, int m, int n)
{
    for (int i = 0; i < m; i++) {
        float acc = 0.0f;
        const float *row = A + (size_t)i * n;
        for (int j = 0; j < n; j++)
            acc += row[j] * x[j];
        y[i] = acc;
    }
}

/* ---- AVX2 + FMA: four rows at a time ----------------------------------- */

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
void avx2_gemv(const float *A, const float *x, float *y, int m, int n)
{
    int i = 0;
    /* Process 4 rows per pass: four independent accumulator vectors keep the
     * dependency chains separate so FMA latency is hidden. */
    for (; i + 4 <= m; i += 4) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        const float *r0 = A + (size_t)i * n;
        const float *r1 = r0 + n;
        const float *r2 = r1 + n;
        const float *r3 = r2 + n;

        int j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256 xv = _mm256_loadu_ps(x + j);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + j), xv, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + j), xv, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + j), xv, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + j), xv, acc3);
        }
        /* Horizontal sum of each accumulator, then the scalar tail. */
        float s0 = hsum256(acc0), s1 = hsum256(acc1);
        float s2 = hsum256(acc2), s3 = hsum256(acc3);
        for (; j < n; j++) {
            float xj = x[j];
            s0 += r0[j] * xj;
            s1 += r1[j] * xj;
            s2 += r2[j] * xj;
            s3 += r3[j] * xj;
        }
        y[i + 0] = s0;
        y[i + 1] = s1;
        y[i + 2] = s2;
        y[i + 3] = s3;
    }
    /* Remaining rows scalar. */
    for (; i < m; i++) {
        float acc = 0.0f;
        const float *row = A + (size_t)i * n;
        for (int j = 0; j < n; j++)
            acc += row[j] * x[j];
        y[i] = acc;
    }
}
#endif

/* ---- dispatch ---------------------------------------------------------- */

const char *gemv_impl_name = "scalar";

void gemv(const float *A, const float *x, float *y, int m, int n)
{
#if defined(__x86_64__) || defined(_M_X64)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        gemv_impl_name = "avx2+fma";
        avx2_gemv(A, x, y, m, n);
        return;
    }
#endif
    gemv_impl_name = "scalar";
    scalar_gemv(A, x, y, m, n);
}

void gemv_force_scalar(const float *A, const float *x, float *y, int m, int n)
{
    gemv_impl_name = "scalar";
    scalar_gemv(A, x, y, m, n);
}
