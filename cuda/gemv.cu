/*
 * CUDA twins of the CPU GEMV kernels.
 *
 * STATUS: not measured. This machine has no GPU (no /dev/nvidia*, no driver).
 * These kernels are written to compile and are kept in the repo as the GPU
 * counterpart to the measured AVX2 path. Do not quote any GPU timing until it
 * has been produced by bench/gpu_bench.py on a real device; see
 * vault/notes/gpu-options.md for the planned Kaggle/Modal route.
 *
 * Kernels:
 *   gemv_naive   - one thread per output, row-major reads
 *   gemv_tiled   - one warp per output row; lanes stride over n, warp-shuffle
 *                  reduction. Coalesced reads.
 */
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

__global__ void gemv_naive(const float *A, const float *x, float *y, int m, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    float acc = 0.0f;
    const float *row = A + (size_t)i * n;
    for (int j = 0; j < n; j++)
        acc += row[j] * x[j];
    y[i] = acc;
}

__global__ void gemv_warp(const float *A, const float *x, float *y, int m, int n)
{
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= m) return;

    const float *row = A + (size_t)warp * n;
    float acc = 0.0f;
    for (int j = lane; j < n; j += 32)
        acc += row[j] * x[j];

    /* Warp-shuffle reduction. */
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);

    if (lane == 0)
        y[warp] = acc;
}

void launch_gemv(const float *A, const float *x, float *y, int m, int n,
                 bool warp_kernel)
{
    int threads = 256;
    int blocks = (m + threads - 1) / threads;
    if (warp_kernel)
        gemv_warp<<<blocks, threads>>>(A, x, y, m, n);
    else
        gemv_naive<<<blocks, threads>>>(A, x, y, m, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("kernel launch failed: ") +
                                 cudaGetErrorString(err));
}
