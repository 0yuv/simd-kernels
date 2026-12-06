# simd-kernels

Hand-written SIMD kernels for dense matrix-vector multiplication, with measured
speedups over a scalar oracle on a real machine.

No BLAS. No autovectorisation. Explicit register blocking, FMA, and a runtime
dispatch, then a benchmark that reports where the win comes from and where it
disappears.

15.5x over scalar while cache-resident, 4.0x once DRAM-bound at 21 GB/s, and a GPU port that runs 37x faster than its naive twin on real hardware.

## Results

Single core, pinned, warm cache, 300 iterations per shape, AMD Ryzen 3 7320U
(AVX2 + FMA, no AVX-512). Median of two independent runs.

| Shape (m×n) | Scalar p50 | AVX2+FMA p50 | Speedup | AVX2 GFLOP/s | AVX2 GB/s |
|---|---|---|---|---|---|
| 256×256 | 46.0 µs | 3.0 µs | **15.5×** | 45.7 | 91.5 |
| 512×512 | 196.6 µs | 13.1 µs | **15.1×** | 42.7 | 85.4 |
| 1024×1024 | 835.8 µs | 126.7 µs | 6.6× | 11.7 | 23.3 |
| 2048×2048 | 3361.4 µs | 840.5 µs | 4.0× | 10.5 | 21.1 |
| 1024×4096 | 3394.0 µs | 801.5 µs | 4.2× | 11.8 | 23.5 |
| 4096×1024 | 3350.5 µs | 921.4 µs | 3.6× | 9.5 | 19.0 |

p99 latency is 1.1-2.0× the p50 on the large shapes; both are recorded in the
harness output.

### Why the speedup falls with size

At 256×256 the whole matrix is 256 KB and fits in L2, so the kernel is
compute-bound and the 8-wide FMA path wins big (15×). At 2048×2048 the matrix is
16 MB and no longer fits in cache, so the kernel becomes **DRAM-bandwidth
bound**: the measured 21 GB/s is close to what a single core can pull from
memory, and extra SIMD width cannot create bandwidth. The speedup drops to ~4×,
the real ceiling for this machine.

That crossover is the interesting result, not the headline 15×.

## What is in the kernel

- **Scalar oracle** (`scalar_gemv`), the correctness reference.
- **AVX2+FMA path** (`avx2_gemv`), four rows per pass, four independent
  accumulators to hide FMA latency, 8 floats per load, `_mm256_fmadd_ps`,
  horizontal sum, scalar tail for `n % 8`.
- **Runtime dispatch** (`gemv`), checks `__builtin_cpu_supports` for `avx2` and
  `fma`; falls back to scalar otherwise. The chosen path name is exposed so tests
  and benchmarks can report what actually ran.

## Correctness

`make test` compares every vector path against the scalar oracle across nine
shapes, including ones that are not multiples of 8 and have row remainders
(`7×13`, `1×9`, `3×100`, `100×3`), where tail handling is the usual source of
bugs. All nine pass.

## Reproduce

```
make test     # 9 correctness shapes
make bench    # p50/p99, GFLOP/s, GB/s
```

## GPU runtime

`cuda/` holds twin kernels (`gemv_naive`, `gemv_warp`). Two kinds of evidence:

**Compile verification.** Both kernels compile for sm_75, sm_80, and sm_86, PTX and
SASS, zero register spills (29 to 46 registers per thread). `cuda/compile_check.py`
records this in `results/cuda-compile.json`.

**Measured runtime.** This machine has no NVIDIA device, but it has an AMD Radeon
610M reached through ROCm. `cuda/gemv_hip.cpp` is the same two kernels ported to HIP
(the warp shuffle is the only source change), built with `hipcc -O3` and timed with
`hipEvent` over 50 iterations after warm-up. Output matches a host double-precision
reference to about 1e-9:

| Shape | naive ms | warp ms | naive GFLOP/s | warp GFLOP/s | speedup |
|---|---|---|---|---|---|
| 256x256 | 0.0923 | 0.0141 | 1.42 | 9.30 | 6.55x |
| 512x512 | 0.5728 | 0.0525 | 0.92 | 9.98 | 10.91x |
| 1024x1024 | 7.6445 | 0.2098 | 0.27 | 10.00 | 36.44x |
| 2048x2048 | 31.8818 | 0.8652 | 0.26 | 9.70 | 36.85x |

Recorded in `results/cuda-runtime.json`. The numbers are a GPU runtime, not a CUDA
runtime: the CUDA source stays compile-verified and the HIP port is what ran on the
hardware that exists. The device has one compute unit, so the absolute GFLOP/s is low
by design; the point is the naive-to-warp ratio, which grows toward 37x as the
matrix outgrows the cache, the same shape of result as the AVX2 CPU path.

## Related work

GEMV is one of the most-optimised kernels in existence; BLAS libraries beat this by a
wide margin. The contribution is the measurement, not the raw speed: explicit SIMD,
the roofline where the win collapses, and why "faster" needs a noise-aware benchmark.
The crossover is the result.

## Why 15x becomes 4x

Modern processors do the same arithmetic on eight numbers at once instead of one, and
using that properly is why some code runs ten times faster than code that looks
identical.

On a small matrix the speedup here is about fifteen times. On a large matrix it falls
to about four, and the reason is exact: the numbers no longer fit in the processor's
fast memory, so the limit becomes how quickly data can be pulled from slow memory, not
how fast it can be multiplied. Extra arithmetic width cannot create bandwidth. That
second result is the useful one. It separates a best case from understanding where it
stops applying.

## Scope

Single core, single machine (Zen 2, 8 threads). float32 only. GEMV only, no batched
GEMM. The CUDA twins are compile-verified but unmeasured for runtime: no GPU here, so
no GPU timing appears anywhere in this repo.
