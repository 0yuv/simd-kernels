#ifndef KERNELS_H
#define KERNELS_H

/* Dense matrix-vector and small matrix-matrix kernels (float32, row-major). */

void scalar_gemv(const float *A, const float *x, float *y, int m, int n);
void gemv_force_scalar(const float *A, const float *x, float *y, int m, int n);
void gemv(const float *A, const float *x, float *y, int m, int n);

/* Name of the path the last gemv() call used ("scalar" or "avx2+fma"). */
extern const char *gemv_impl_name;

/* Horizontal sum of an 8-float AVX vector. Declared here because the AVX2 path
 * uses it and the compiler must see a definition with avx2 target enabled. */
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
__attribute__((target("avx2"), always_inline))
static inline float hsum256(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

#endif /* KERNELS_H */
