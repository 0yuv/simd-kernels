# CUDA kernels — status: NOT MEASURED

This directory holds CUDA twins of the CPU GEMV kernels in `src/kernels.c`.

**No GPU numbers exist, and the kernels have not been compiled.** The development
machine has no GPU (verified: no `/dev/nvidia*`, no driver), and the Nix CUDA
toolkit is unfree and blocked, so there is no `nvcc` here either. This directory
is source only — written carefully, but neither built nor run. Treat it as
unverified until the first real compile on a GPU host.

The measured results in the top-level README are CPU-only (AVX2 + FMA).

Two kernels:
- `gemv_naive` — one thread per output row, row-major reads.
- `gemv_warp` — one warp per output row, lane-strided coalesced reads with a
  warp-shuffle reduction.

## How to measure (when GPU access is available)

Free options, both no credit card: Kaggle Notebooks (~30 GPU-h/week, T4) or
Modal ($30/month free credits). The rule is that every number comes from a
committed script, is labelled with its device name, and is never typed by hand.

The benchmark must print one JSON blob per run: kernel, m, n, p50, p99, GFLOP/s,
device name, driver version.
