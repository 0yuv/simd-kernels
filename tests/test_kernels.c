#include "kernels.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Correctness: the vector path must match the scalar oracle within float
 * tolerance, across awkward shapes (not just nice multiples of 8). */

static float frand(void) { return (float)(rand() % 2001 - 1000) / 1000.0f; }

static void fill(float *a, int n)
{
    for (int i = 0; i < n; i++)
        a[i] = frand();
}

static void check_shape(int m, int n)
{
    float *A = malloc(sizeof(float) * (size_t)m * n);
    float *x = malloc(sizeof(float) * n);
    float *y_ref = malloc(sizeof(float) * m);
    float *y_vec = malloc(sizeof(float) * m);
    assert(A && x && y_ref && y_vec);

    fill(A, m * n);
    fill(x, n);

    gemv_force_scalar(A, x, y_ref, m, n);
    gemv(A, x, y_vec, m, n);

    for (int i = 0; i < m; i++) {
        float tol = 1e-3f * (1.0f + fabsf(y_ref[i]));
        if (fabsf(y_ref[i] - y_vec[i]) > tol) {
            printf("MISMATCH m=%d n=%d row=%d ref=%.6f vec=%.6f\n",
                   m, n, i, y_ref[i], y_vec[i]);
            assert(0);
        }
    }
    free(A); free(x); free(y_ref); free(y_vec);
    printf("ok m=%d n=%d (%s)\n", m, n, gemv_impl_name);
}

int main(void)
{
    srand(12345);
    /* Multiples of 8, then shapes that are not: tails and row remainders. */
    int shapes[][2] = {
        {8, 8}, {16, 64}, {64, 128}, {256, 256},
        {7, 13}, {1, 9}, {3, 100}, {100, 3}, {13, 7},
    };
    int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    for (int i = 0; i < n_shapes; i++)
        check_shape(shapes[i][0], shapes[i][1]);

    printf("\nall simd-kernels correctness tests passed\n");
    return 0;
}
