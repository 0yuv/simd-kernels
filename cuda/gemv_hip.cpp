/*
 * HIP twins of the CUDA GEMV kernels: same two kernels, ported to HIP so they
 * run on any ROCm device. On this machine that is a Radeon 610M (gfx1036),
 * reached through the ROCm runtime, which is why a runtime can be measured here
 * where a CUDA runtime could not.
 *
 * Kernels:
 *   gemv_naive - one thread per output row
 *   gemv_warp  - one warp per output row, coalesced lanes, warp-shuffle reduce
 */
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <string>

#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); \
    exit(1); } } while (0)

/* HIP names warp shuffles without the _sync suffix that CUDA added; map the
 * CUDA spelling onto HIP so the kernel body stays identical to gemv.cu. */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
  #define __shfl_down_sync(mask, var, delta) __shfl_down(var, delta)
#endif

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
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0)
        y[warp] = acc;
}

static float bench(void (*launch)(const float*, const float*, float*, int, int),
                   const float *dA, const float *dx, float *dy,
                   int m, int n, int iters)
{
    // warm-up
    launch(dA, dx, dy, m, n);
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t a, b;
    HIP_CHECK(hipEventCreate(&a));
    HIP_CHECK(hipEventCreate(&b));
    HIP_CHECK(hipEventRecord(a));
    for (int k = 0; k < iters; k++) launch(dA, dx, dy, m, n);
    HIP_CHECK(hipEventRecord(b));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    HIP_CHECK(hipEventDestroy(a));
    HIP_CHECK(hipEventDestroy(b));
    return ms / iters;
}

static void launch_naive(const float *A, const float *x, float *y, int m, int n)
{
    int threads = 256, blocks = (m + threads - 1) / threads;
    gemv_naive<<<blocks, threads>>>(A, x, y, m, n);
}
static void launch_warp(const float *A, const float *x, float *y, int m, int n)
{
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int blocks = (m + warps_per_block - 1) / warps_per_block;
    gemv_warp<<<blocks, threads>>>(A, x, y, m, n);
}

int main()
{
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("device: %s  arch %s  CUs %d  clock %d MHz\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount,
           prop.clockRate / 1000);

    struct Shape { int m, n; };
    Shape shapes[] = {{256,256},{512,512},{1024,1024},{2048,2048}};
    int iters = 50;

    printf("%-12s %12s %12s %10s %10s %10s\n",
           "shape", "naive_ms", "warp_ms", "naive_GF", "warp_GF", "speedup");
    for (auto s : shapes) {
        size_t nA = (size_t)s.m * s.n;
        std::vector<float> hA(nA), hx(s.n);
        for (size_t i = 0; i < nA; i++) hA[i] = (float)((int)(i % 17) - 8) * 0.01f;
        for (int i = 0; i < s.n; i++) hx[i] = (float)((i % 13) - 6) * 0.01f;

        float *dA, *dx, *dy;
        HIP_CHECK(hipMalloc(&dA, nA * sizeof(float)));
        HIP_CHECK(hipMalloc(&dx, s.n * sizeof(float)));
        HIP_CHECK(hipMalloc(&dy, s.m * sizeof(float)));
        HIP_CHECK(hipMemcpy(dA, hA.data(), nA * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dx, hx.data(), s.n * sizeof(float), hipMemcpyHostToDevice));

        float tn = bench(launch_naive, dA, dx, dy, s.m, s.n, iters);
        float tw = bench(launch_warp, dA, dx, dy, s.m, s.n, iters);

        // Verify: one fresh warp-kernel launch, fully synchronised, compared to a
        // host double-precision reference for row 0.
        HIP_CHECK(hipMemset(dy, 0, s.m * sizeof(float)));
        launch_warp(dA, dx, dy, s.m, s.n);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> hy(s.m, 0.0f);
        HIP_CHECK(hipMemcpy(hy.data(), dy, s.m * sizeof(float), hipMemcpyDeviceToHost));
        double ref = 0.0;
        for (int j = 0; j < s.n; j++) ref += (double)hA[(size_t)0*s.n + j] * hx[j];
        double err = std::abs((double)hy[0] - ref);

        double flops = 2.0 * s.m * s.n;
        printf("%4dx%-7d %12.4f %12.4f %10.2f %10.2f %9.2fx  err=%.2e\n",
               s.m, s.n, tn, tw, flops/(tn*1e-3)/1e9, flops/(tw*1e-3)/1e9, tn/tw, err);

        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dy));
    }
    return 0;
}
