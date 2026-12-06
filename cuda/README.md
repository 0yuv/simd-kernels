# CUDA kernels

CUDA twins of the CPU GEMV kernels in `src/kernels.c`, compile-verified for three
NVIDIA architectures, with no GPU required to check them.

The development machine has no GPU, so this directory cannot report a runtime and does
not. What it can do, and now does, is prove the kernels build: `nvcc` compiles CUDA to
PTX and to SASS on any host, and `-Xptxas -v` reports the register and spill usage per
kernel. Those are real, checkable facts, and they decide whether a kernel runs at full
occupancy or spills to slow local memory.

## Verified

`python3 cuda/compile_check.py` under `nix-shell -p cudaPackages.cuda_nvcc
cudaPackages.cuda_cudart` produces `results/cuda-compile.json`:

| Arch | PTX | SASS | gemv_naive regs | gemv_warp regs | Spills |
|---|---|---|---|---|---|
| sm_75 (Turing) | yes | yes | 43 | 46 | 0 |
| sm_80 (Ampere) | yes | yes | 29 | 29 | 0 |
| sm_86 (Ampere) | yes | yes | 38 | 40 | 0 |

Zero spill stores and zero spill loads on every kernel and architecture. Both kernels
stay well under the 255-register ceiling, so occupancy is set by the launch
configuration, not by register pressure.

Two kernels:
- `gemv_naive`: one thread per output row, row-major reads.
- `gemv_warp`: one warp per output row, lane-strided coalesced reads with a warp-shuffle
  reduction.

## What is not claimed

No GPU timing. A runtime needs a device, and there is none here. When one is available
(Kaggle T4 or Modal, both free, see `vault/notes/gpu-options.md`), the benchmark script
prints one JSON blob per run: kernel, m, n, p50, p99, GFLOP/s, device name, driver
version. Every number comes from a committed script and is labelled with its device.
None is typed by hand.
