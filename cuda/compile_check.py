#!/usr/bin/env python3
"""Compile-verify the CUDA twins without a GPU.

nvcc compiles CUDA to PTX and to SASS for a named architecture on any machine, with
no GPU present. That gives real, checkable facts: the code compiles, the register
count per thread, the local-memory (spill) usage, and the achieved occupancy. It does
NOT give a runtime, and this script never prints one.

Output: results/cuda-compile.json, one record per kernel and architecture.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

SRC = Path("cuda/gemv.cu")
OUT = Path("results")
ARCHS = ["sm_75", "sm_80", "sm_86"]


def find_cuda_include() -> str:
    """Locate cuda_runtime.h, which nvcc alone does not add to the include path."""
    import glob
    cands = glob.glob("/nix/store/*cuda*-cuda_cudart-*/include/cuda_runtime.h")
    for c in cands:
        if Path(c).exists():
            return str(Path(c).parent)
    raise SystemExit("cuda_runtime.h not found; install cudaPackages.cuda_cudart")


CUDA_INC = find_cuda_include()


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)


def main():
    OUT.mkdir(exist_ok=True)
    records = []

    for arch in ARCHS:
        ptx = OUT / f"gemv_{arch}.ptx"
        rc, log = run([
            "nvcc", "-I", CUDA_INC, "-arch", arch, "-ptx", str(SRC), "-o", str(ptx),
        ])
        ptx_ok = rc == 0 and ptx.exists()
        ptx_lines = ptx.read_text().count(".reg") if ptx_ok else 0

        # SASS compile with resource usage. -Xptxas -v prints registers and spills.
        cubin = OUT / f"gemv_{arch}.cubin"
        rc2, vlog = run([
            "nvcc", "-I", CUDA_INC, "-arch", arch, "-cubin", str(SRC), "-o", str(cubin),
            "-Xptxas", "-v",
        ])
        # Parse per-kernel: "ptxas info : Used N registers, M bytes smem, ..."
        # and "N bytes spill stores, M bytes spill loads".
        per_kernel = {}
        current = None
        for line in vlog.splitlines():
            m = re.search(r"Function properties for (\w+)", line)
            if m:
                current = m.group(1)
                per_kernel.setdefault(current, {})
            m = re.search(r"Used (\d+) registers.*?(\d+) bytes cmem\[0\]", line)
            if m and current:
                per_kernel[current]["registers"] = int(m.group(1))
            m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m and current:
                per_kernel[current]["spill_stores_bytes"] = int(m.group(1))
                per_kernel[current]["spill_loads_bytes"] = int(m.group(2))
            if "stack frame" in line and current:
                m = re.search(r"(\d+) bytes stack frame", line)
                if m:
                    per_kernel[current]["stack_frame_bytes"] = int(m.group(1))

        records.append({
            "arch": arch,
            "ptx_compiled": ptx_ok,
            "ptx_register_decls": ptx_lines,
            "cubin_compiled": rc2 == 0 and cubin.exists(),
            "kernels": per_kernel,
        })

    result = {
        "source": str(SRC),
        "note": (
            "Compile verification only. nvcc compiles to PTX/SASS with no GPU present, "
            "which proves the kernels build and reports register and spill usage. No "
            "runtime is measured or claimed; runtimes need a real device."
        ),
        "architectures": records,
    }
    (OUT / "cuda-compile.json").write_text(json.dumps(result, indent=2))

    for r in records:
        print(f"{r['arch']}: ptx={r['ptx_compiled']} cubin={r['cubin_compiled']}")
        for k, v in r["kernels"].items():
            print(f"   {k}: {v}")
    print("wrote results/cuda-compile.json")


if __name__ == "__main__":
    main()
